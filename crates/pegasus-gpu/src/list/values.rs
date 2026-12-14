//! Values in memory: the GPU's waits for them, its bottom-of-pipe writes
//! of them, and query results.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{host_list, split};
use crate::host::HostList;
use crate::object::This;
use crate::queue::Written;
use crate::queues::{
    WRITE_GPU_CLOCK, WRITE_SYSTEM_CLOCK, WRITE_WAITED, WRITE_WORD32, WRITE_WORD64, write as tally,
};

/// A GPU wait for a memory value: the commands after it run once the
/// value at `at` compares with `against` as `test` asks. Only 32-bit waits
/// mask the word they read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    at: u64,
    /// The comparison code the title passes.
    test: u32,
    against: u64,
    /// The mask of a 32-bit wait; none for a 64-bit one.
    low_mask: Option<u32>,
}

impl ValueWait {
    /// A wait built by hand, for tests of the queues that hold it.
    #[cfg(test)]
    pub(crate) fn pinned(at: u64, test: u32, against: u64, low_mask: Option<u32>) -> Self {
        Self {
            at,
            test,
            against,
            low_mask,
        }
    }

    /// Whether memory holds what is waited for now.
    ///
    /// shortcut: the comparison codes are taken to be D3D12's comparison
    /// functions (1 never through 8 always, value against reference); an
    /// unknown code counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as copies of title memory are read,
    /// `crate::host::copy_mapped`). Asking Windows first whether the memory
    /// is committed (`VirtualQuery`) walks the page tables to the end of the
    /// region. The title keeps these values in a 1.1 GB allocation
    /// (0xd00000000), where one such question took about 8 ms, and a queue
    /// asks at every submission and every signal for each of its waits (the
    /// title has five queues): 1.0-2.2 s of every cutscene frame on the
    /// submitting thread over several runs, and 47 of 110 samples of that
    /// thread in one run found it there.
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let since = std::time::Instant::now();
        let met = self.met_now();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, since.elapsed().as_nanos() as u64);
        }
        met
    }

    fn met_now(&self) -> bool {
        match self.read_word() {
            Some(value) => self.holds_for(value),
            // Nothing at the address, or no address: nothing to wait for.
            None => true,
        }
    }

    /// The word at the wait's address now (its low 4 bytes for a 32-bit
    /// wait), if there is memory there; for the stall report.
    pub(crate) fn current_word(&self) -> Option<u64> {
        self.read_word()
    }

    fn read_word(&self) -> Option<u64> {
        let (at, len) = self.place();
        if at == 0 {
            return None;
        }
        let mut word = [0u8; 8];
        crate::host::read_into(at as *const u8, &mut word[..len]).then(|| u64::from_le_bytes(word))
    }

    /// The address waited at and how many bytes are read there.
    pub(crate) fn place(&self) -> (usize, usize) {
        let len = self.low_mask.map_or(8, |_| 4);
        (self.at as usize, len)
    }

    /// Whether the wait is met with `value` in memory.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let seen = match self.low_mask {
            Some(mask) => u64::from(value as u32 & mask),
            None => value,
        };
        let order = seen.cmp(&self.against);
        match self.test {
            1 => false,
            2 => order == Ordering::Less,
            3 => order == Ordering::Equal,
            4 => order != Ordering::Greater,
            5 => order == Ordering::Greater,
            6 => order != Ordering::Equal,
            7 => order != Ordering::Less,
            _ => true,
        }
    }
}

/// The list stands at a wait for a memory value: it is cut there, and the
/// wait stands in front of what follows (`split`).
fn stand_at(this: This, at: u64, test: u32, against: u64, low_mask: Option<u32>) {
    let _span = pegasus_tracy::zone_fine!("list: wait for a memory value");
    let wait = ValueWait {
        at,
        test,
        against,
        low_mask,
    };
    static TOLD: AtomicU64 = AtomicU64::new(0);
    if TOLD.fetch_add(1, Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{at:#x}"),
            test,
            against,
            ?low_mask,
            met = wait.met(),
            "command lists: a wait for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {at:#x} comparison {test} reference {against:#x} mask {low_mask:#x?} \
                 met {}",
                wait.met()
            )
        });
    }
    split::cut(this, wait);
}

/// `WaitOnMemoryValue`, 32 bits, masked.
pub(super) extern "system" fn wait32(
    this: This,
    at: u64,
    test: u32,
    against: u32,
    mask: u32,
    _flags: u32,
) {
    stand_at(this, at, test, u64::from(against), Some(mask));
}

/// `WaitOnMemoryValue64`.
pub(super) extern "system" fn wait64(this: This, at: u64, test: u32, against: u64, _flags: u32) {
    stand_at(this, at, test, against, None);
}

/// The bottom-of-pipe writes `(address, value, flush, flags)`, 32 and 64
/// bits: they happen once the work recorded before them has run. In the
/// 64-bit form flag 1 writes the GPU timestamp instead and flag 2 the
/// system's.
///
/// A write into memory a wait has read ends its host list there
/// (`split::end_at_write`), so a queue waiting for it goes on once the work
/// before it has run. Every write lands in title memory when its
/// submission has run, later than its place and never earlier; for every
/// other write that is all there is, and none of their readers can tell:
/// no queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the watchdog's
/// location markers at a crash).
pub(super) extern "system" fn write32(this: This, at: u64, value: u32, _flush: u32, _flags: u32) {
    tally(WRITE_WORD32);
    note_value(this, at, u64::from(value));
    write_at_place(this, at, Written::Value(u64::from(value)), 4);
}

pub(super) extern "system" fn write64(this: This, at: u64, value: u64, _flush: u32, mode: u32) {
    match mode {
        1 => {
            tally(WRITE_GPU_CLOCK);
            write_later(this, at, Written::GpuClock, 8);
        }
        2 => {
            tally(WRITE_SYSTEM_CLOCK);
            write_later(this, at, Written::CpuClock, 8);
        }
        _ => {
            tally(WRITE_WORD64);
            note_value(this, at, value);
            write_at_place(this, at, Written::Value(value), 8);
        }
    }
}

/// A bottom-of-pipe write: at its place in the list if a wait has read its
/// memory (`split::end_at_write`), else once its submission has run. The
/// first only when submissions are sent ahead (`crate::host::sending_ahead`): one
/// that runs at once leaves nothing in flight for a queue to wait behind.
fn write_at_place(this: This, at: u64, what: Written, len: usize) {
    let at_place = at != 0
        && crate::host::sending_ahead()
        && host_list(this).is_some()
        && split::is_waited(at, len);
    if at_place {
        tally(WRITE_WAITED);
        split::end_at_write(this, at, what, len);
    } else {
        write_later(this, at, what, len);
    }
}

/// The title wrote a plain value at the bottom of the pipe (not a clock,
/// not a query's result): listed in the capture (diagnostics).
fn note_value(this: This, at: u64, value: u64) {
    let _span = pegasus_tracy::zone_fine!("list: write a value");
    if at == 0 || this.is_null() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = value;
    #[cfg(feature = "diagnostics")]
    if let Some(host) = super::host_list_raw(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!("WRITE VALUE at {at:#x} value {value:#x}")
        });
    }
}

/// Writes `what` at `at` once list `this` has run; with no host GPU,
/// nothing runs later, so now.
pub(super) fn write_later(this: This, at: u64, what: Written, len: usize) {
    if at == 0 {
        return;
    }
    match host_list(this) {
        Some(host) => write_later_on(host, at, what, len),
        None => what.write(at as *mut u8, len),
    }
}

/// [`write_later`] into host list `host`.
pub(super) fn write_later_on(host: &HostList, at: u64, what: Written, len: usize) {
    let wide = len as u64;
    // A piece's address (`crate::pieces`) is not memory: refused (counted).
    if crate::pieces::holds(at, wide) {
        crate::pieces::refused(crate::pieces::RefusedWrite::ListWrite, at, wide);
        return;
    }
    let start = at as usize;
    // A write into a buffer object of `crate::bufobj`'s class takes it out
    // of the class: it lands in title memory.
    crate::bufobj::destination(start, len);
    // Memory the GPU owns: its host copy will not see the write (said once,
    // counted).
    if crate::regions::touches_owned(start, len) {
        crate::regions::refused(crate::regions::FellBack::PipeWrites, start, len);
    }
    host.defer_write(start as *mut u8, what, len);
}

/// `BeginQuery(heap, type, slot)`. Occlusion queries are run on the host,
/// by `crate::query`.
pub(super) extern "system" fn begin_query(this: This, heap: This, query_type: u32, slot: u32) {
    if let Some(recording) = host_list(this) {
        crate::query::begin(recording, heap, query_type, slot);
    }
}

/// `EndQuery(heap, type, slot)`, the same way.
pub(super) extern "system" fn end_query(this: This, heap: This, query_type: u32, slot: u32) {
    if let Some(recording) = host_list(this) {
        crate::query::end(recording, heap, query_type, slot);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: each
/// query's result is written into the buffer once the list has run.
/// Occlusion counts (type 0) of a heap the layer answers are what the host
/// counted (`crate::query`), each as it stands when this list has run, by
/// which time the lists that counted them have run. For any other heap,
/// timestamps (type 2) are the GPU clock then, occlusion counts say a
/// million samples passed and binary occlusion (1) says visible, so no
/// query culls anything.
///
/// shortcut: the host GPU runs no timestamp, binary occlusion or pipeline
/// statistics query; their results are plausible rather than measured
/// (time spans come out as the submission's length). The title resolves
/// none of them.
pub(super) extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    use crate::query::{BINARY_OCCLUSION, OCCLUSION, PIPELINE_STATISTICS, TIMESTAMP};
    let _span = pegasus_tracy::zone_fine!("list: resolve queries");
    let Some((base, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    // SAFETY (for both users): `at` is inside the buffer, as checked
    // against `size` by the caller.
    let slot = |at: u64| unsafe { base.add(at as usize) } as u64;
    if let Some((answers, queries)) = crate::query::resolved(heap, kind, first, count) {
        if offset + queries.len() as u64 * 8 > size {
            return;
        }
        if let Some(host) = host_list(this) {
            host.queries().hold(answers);
        }
        for (k, &query) in queries.iter().enumerate() {
            write_later(
                this,
                slot(offset + k as u64 * 8),
                Written::QueryAnswer(query),
                8,
            );
        }
        return;
    }
    // What each result starts with, and how wide it is: wider results are
    // written as 8-byte pieces, the rest of them zero.
    let (head, stride) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY_OCCLUSION => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuClock, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if offset + u64::from(count) * stride > size {
        return;
    }
    for nth in 0..u64::from(count) {
        let start = offset + nth * stride;
        write_later(this, slot(start), head, 8);
        for piece in 1..stride / 8 {
            write_later(this, slot(start + piece * 8), Written::Value(0), 8);
        }
    }
}
