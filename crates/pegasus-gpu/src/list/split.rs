//! A recording cut into parts.
//!
//! On the console a queue runs a list up to a wait for a memory value,
//! stands there until the value is in memory, and runs on. Work recorded
//! before the wait has finished by then, including its bottom-of-pipe
//! writes, and other queues may be waiting for exactly those. A host list
//! cannot stop in the middle, so the recording is cut at the wait: the host
//! list so far is closed and kept as a [`Part`], the title's calls go on in
//! a new host list, and the wait stands in front of that one. A submission
//! later hands the queue the parts in order (`handoff::detach_parts`).
//!
//! A wait before any work (the first call after a reset, or straight after
//! another wait) cuts nothing; it joins the waits in front of the current
//! host list.
//!
//! The host list after a wait starts without a barrier: what another queue
//! wrote before the value, ordered on the console by the signal and the
//! wait alone, ran in an earlier `ExecuteCommandLists` call, and that call's
//! completion orders it (`crate::barriers`, the module header).
//!
//! The other side of that: a bottom-of-pipe value write into memory a wait
//! has read ends its host list ([`end_at_write`]), so that a queue waiting
//! for it goes after what was recorded before the write and nothing
//! recorded after it.

use std::collections::HashSet;
use std::sync::{Mutex, Once};

use super::{TitleList, ValueWait, handoff, markers, values};
use crate::host::HostList;
use crate::object::This;
use crate::queue::Written;

/// One closed piece of a cut recording: the waits the queue stands at,
/// then the host list it runs once they are met.
pub(super) struct Part {
    pub(super) waits: Vec<ValueWait>,
    pub(super) host: HostList,
}

/// How a title list's recording is cut so far.
pub(super) struct Split {
    /// The closed parts, in order.
    pub(super) closed: Vec<Part>,
    /// The waits recorded before the current host list's first work: the
    /// queue stands at them before it runs that list.
    pub(super) gate: Vec<ValueWait>,
}

impl Split {
    pub(super) fn uncut() -> Self {
        let (closed, gate) = (Vec::new(), Vec::new());
        Self { closed, gate }
    }

    pub(super) fn clear(&mut self) {
        self.closed.clear();
        self.gate.clear();
    }

    /// Whether the recording holds a wait for a memory value anywhere.
    pub(super) fn has_waits(&self) -> bool {
        !self.gate.is_empty() || self.closed.iter().any(|part| !part.waits.is_empty())
    }

    pub(super) fn hosts(&self) -> impl Iterator<Item = &HostList> {
        self.closed.iter().map(|part| &part.host)
    }
}

/// The 8-byte words of memory that waits for values have read. A
/// bottom-of-pipe write into one of them ends its host list. The title
/// keeps its cross-queue values in slots set aside for them and writes them
/// every frame, so the first frame's waits name every slot; a write into a
/// slot not named yet lands when its submission has run: later than its
/// place in the list, never earlier.
struct WaitedWords(Mutex<Option<HashSet<u64>>>);

static WAITED: WaitedWords = WaitedWords(Mutex::new(None));

impl WaitedWords {
    fn note(&self, start: u64, len: u64) {
        let mut set = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let seen = set.get_or_insert_with(HashSet::default);
        for word in (start & !7..start + len).step_by(8) {
            seen.insert(word);
        }
    }

    fn any(&self, start: u64, len: u64) -> bool {
        let set = self.0.lock().unwrap_or_else(|e| e.into_inner());
        set.as_ref().is_some_and(|words| {
            (start & !7..start + len)
                .step_by(8)
                .any(|word| words.contains(&word))
        })
    }
}

/// Adds the words `wait` reads to [`WAITED`].
pub(super) fn note_waited(wait: &ValueWait) {
    let (start, len) = wait.place();
    if start != 0 {
        WAITED.note(start as u64, len as u64);
    }
}

/// Whether a wait has read any of the `len` bytes at `at` ([`WAITED`]).
pub(super) fn is_waited(at: u64, len: usize) -> bool {
    WAITED.any(at, len as u64)
}

/// The title recorded a wait for a memory value into list `this`, which
/// is cut there (see the module header).
pub(super) fn cut(this: This, wait: ValueWait) {
    let forward = crate::pix::forward_enabled();
    cut_using(this, wait, forward, handoff::fresh_list);
}

/// [`cut`], with the PIX forwarding switch and the source of the next host
/// list given (tests pass their own).
pub(super) fn cut_using(
    this: This,
    stand: ValueWait,
    pix_forward: bool,
    next_list: impl FnOnce(bool) -> Option<HostList>,
) {
    note_waited(&stand);
    if this.is_null() {
        return;
    }
    super::flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::CopyOrOther);
    // SAFETY: one of our lists; one thread records it at a time, and it is
    // not submitted while it records.
    let list = unsafe { TitleList::at_mut(this) };
    let Some(recording) = list.host.as_ref() else {
        return;
    };
    if recording.untouched() {
        list.split.gate.push(stand);
        return;
    }
    let Some(next) = next_list(list.on_compute()) else {
        // shortcut: with no host list to go on in, the wait stands in
        // front of the part it was recorded in.
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "command lists: no host list to go on in after a wait for a value; the wait moves \
                 to the start of its part (said once)"
            )
        });
        list.split.gate.push(stand);
        return;
    };
    go_on_in(list, next, false, Some(stand), pix_forward, |parts| {
        static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::debug!(
                parts,
                "command lists: a wait for a memory value cuts a list"
            );
        }
    });
}

/// A bottom-of-pipe value write into memory a wait has read, recorded into
/// list `this`. On the console it happens once the work before it in the
/// queue has run; a queue waiting for it goes on from there while the work
/// after it runs on. So the current host list takes the write as its last
/// command and is closed as a part with no wait in front of the part after
/// it, and the recording goes on in a new host list that takes what the
/// title has set, as at a wait. The submission sends the lists in groups,
/// with a fence signal after each list that ends at such a write
/// (`crate::host::Host::submit`), and a queue waiting for the value goes
/// after that signal.
///
/// If nothing was recorded since a part that ended at a write, and no wait
/// came between, the write joins that part: nothing lies between the two
/// places. With no new host list to be had the write stays where it was
/// recorded and lands when that list has run (said once, counted).
pub(super) fn end_at_write(this: This, at: u64, what: Written, len: usize) {
    let forward = crate::pix::forward_enabled();
    write_ends_part(this, at, what, len, forward, handoff::fresh_list);
}

/// [`end_at_write`], with the PIX forwarding switch and the source of the
/// next host list given.
pub(super) fn write_ends_part(
    this: This,
    at: u64,
    value: Written,
    len: usize,
    pix_forward: bool,
    next_list: impl FnOnce(bool) -> Option<HostList>,
) {
    use crate::queues::{WRITE_ENDED, WRITE_JOINED, WRITE_NO_LIST, write as tally};
    super::flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::CopyOrOther);
    // SAFETY: one of our lists (the caller has its host list); one thread
    // records it at a time, and it is not submitted while it records.
    let list = unsafe { TitleList::at_mut(this) };
    let Some(recording) = list.host.as_ref() else {
        return;
    };
    if list.split.gate.is_empty()
        && recording.untouched()
        && let Some(previous) = list.split.closed.last()
        && previous.host.closes_at_write()
    {
        values::write_later_on(&previous.host, at, value, len);
        tally(WRITE_JOINED);
        return;
    }
    values::write_later_on(recording, at, value, len);
    let Some(next) = next_list(list.on_compute()) else {
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "command lists: no host list to go on in after a write a queue may wait for; it \
                 lands when its list has run (said once)"
            )
        });
        tally(WRITE_NO_LIST);
        return;
    };
    go_on_in(list, next, true, None, pix_forward, |parts| {
        static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::debug!(
                parts,
                address = format_args!("{at:#x}"),
                "command lists: a write a queue may wait for ends a host list"
            );
        }
    });
    tally(WRITE_ENDED);
}

/// Cuts `this` into a fresh `HostList` right before recording host-side
/// async-compute RT work when the current `HostList` already recorded direct
/// GPU commands on `MAIN`. This guarantees every command in `hl.async_rt`
/// strictly precedes any command in `hl.list` with zero intra-list cycles.
pub(crate) fn split_before_async_rt(this: This) {
    if this.is_null() {
        return;
    }
    // SAFETY: check the vtable matches one of our `TitleList` tables first
    // (same check as `crate::list::with_recording`).
    if !super::is_our_list(this) {
        return;
    }
    super::flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::RtOther);
    // SAFETY: verified to be one of our lists; recorded by one thread at a time.
    let list = unsafe { TitleList::at_mut(this) };
    if list.on_compute() {
        return;
    }
    let Some(recording) = list.host.as_ref() else {
        return;
    };
    if recording.is_direct_gpu_empty() {
        return;
    }
    let Some(next) = handoff::fresh_list(false) else {
        return;
    };
    let forward = crate::pix::forward_enabled();
    go_on_in(list, next, false, None, forward, |_| {});
    crate::pegasus_async::note_split();
}

/// Closes the current host list of `list` as a part and goes on recording
/// in `next`. The part ends at a bottom-of-pipe write if `at_write`. The
/// waits in front of the closed part go with it; in front of `next` stands
/// `then_wait`, if any. `next` starts with what the title has set so far,
/// the queries open on the old list, and (with `pix_forward`) the PIX
/// events open on it. `say` is told how many parts the list has now.
fn go_on_in(
    list: &mut TitleList,
    next: HostList,
    at_write: bool,
    then_wait: Option<ValueWait>,
    pix_forward: bool,
    say: impl FnOnce(usize),
) {
    let Some(ending) = list.host.as_ref() else {
        return;
    };
    if ending.has_pending_indirect() {
        list.draw_state().flush_pending_indirect(ending);
    }
    list.draw_state().transfer_counts_to_host(ending);
    // Queries the title has open carry on into the next part.
    let open_queries = crate::query::hand_over(ending);
    if at_write {
        ending.close_at_write();
    }
    ending.close_immediate();
    say(list.split.closed.len() + 2);
    if let Some(finished) = list.host.replace(next) {
        let gate = &mut list.split.gate;
        let waits = match then_wait {
            Some(wait) => std::mem::replace(gate, vec![wait]),
            None => std::mem::take(gate),
        };
        list.split.closed.push(Part {
            waits,
            host: finished,
        });
    }
    let list: &TitleList = list;
    if let Some(next) = list.host.as_ref() {
        list.draw_state().replay(next);
        crate::query::take_over(next, open_queries);
        markers::reopen(list, next, pix_forward);
    }
}
