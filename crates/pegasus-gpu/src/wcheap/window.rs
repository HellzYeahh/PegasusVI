//! The title's lock windows over the heap: `tex_lock` opens one,
//! `tex_unlock` closes it.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::finals::{self, EndReason, FinalKind};

use super::{TAKEN_READ_LOCKS, TitleLock, TitleResource, gpu_owned};

/// Lock modes the hooks care about.
const MODE_READ: u8 = 1;
const MODE_WRITE: u8 = 2;

/// A window opened by locks that may write, keyed by the lock pointer.
pub(super) struct Window {
    /// The farthest end any of its locks reached.
    pub(super) end: usize,
    /// Locks opened at this pointer and not yet closed.
    pub(super) holders: u32,
}

/// What closing a window at a pointer found.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Closed {
    /// No window was open there (its lock failed, or opened before us).
    Unseen,
    /// Another lock still holds it.
    Shared,
    /// This was its last holder.
    Last,
}

pub(super) struct OpenWindows {
    by_ptr: BTreeMap<usize, Window>,
}

impl OpenWindows {
    fn open(&mut self, ptr: usize, end: usize) {
        let window = self.by_ptr.entry(ptr).or_insert(Window { end, holders: 0 });
        if end > window.end {
            window.end = end;
        }
        window.holders += 1;
    }

    fn close(&mut self, ptr: usize) -> Closed {
        let Some(window) = self.by_ptr.get_mut(&ptr) else {
            return Closed::Unseen;
        };
        if window.holders > 1 {
            window.holders -= 1;
            return Closed::Shared;
        }
        self.by_ptr.remove(&ptr);
        Closed::Last
    }

    #[cfg(test)]
    pub(super) fn at(&self, ptr: usize) -> Option<&Window> {
        self.by_ptr.get(&ptr)
    }

    /// How many windows are open.
    #[cfg(feature = "diagnostics")]
    pub(super) fn count(&self) -> usize {
        self.by_ptr.len()
    }

    /// Bytes of `[lo, hi)` inside open windows.
    #[cfg(feature = "diagnostics")]
    pub(super) fn bytes_in(&self, lo: usize, hi: usize) -> usize {
        super::tally::covered(&self.by_ptr, (lo, hi), |w| w.end)
    }
}

static WINDOWS: Mutex<OpenWindows> = Mutex::new(OpenWindows {
    by_ptr: BTreeMap::new(),
});

pub(super) fn windows() -> MutexGuard<'static, OpenWindows> {
    WINDOWS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Why an unlock in the heap left nothing final (counted in diagnostics
/// builds), in the order the reasons are tried.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(super) enum Refused {
    /// No window was open at the pointer.
    NoWindow,
    /// Another lock still holds the window.
    Shared,
    /// Mode other than 2.
    NotAWrite,
    IsTexture,
    /// The memory is not this heap's allocation for the buffer, or the
    /// locked part of the buffer is empty or leaves the heap.
    NotHeapMemory,
}

#[cfg(feature = "diagnostics")]
pub(super) const REFUSALS: usize = 5;

/// A lock record with no pointer or no size says nothing.
fn blank(record: &TitleLock) -> bool {
    record.address == 0 || record.bytes == 0
}

/// The readback object at the lock's resource, if it is one.
fn readback_of(record: &TitleLock) -> Option<Arc<crate::copyback::readbacks::TrackedReadback>> {
    let memory = record.locked_resource?.address;
    crate::copyback::readbacks::at(memory)
}

/// The `crate::bufobj` object in its class that the lock is on: the one at
/// the resource's memory, failing that the one holding the pointer.
fn object_of(record: &TitleLock) -> Option<Arc<crate::bufobj::BufferObject>> {
    let by_resource = record
        .locked_resource
        .and_then(|r| crate::bufobj::at(r.address));
    let found = by_resource.or_else(|| crate::bufobj::holding(record.address))?;
    found.still_in_class().then_some(found)
}

/// `tex_lock` returned true for `record`. A lock that may write (any mode
/// but read) over the heap ends what is final there before the title gets
/// the pointer, and opens a window.
pub fn locked(record: TitleLock) {
    if blank(&record) {
        return;
    }
    let reading = record.mode == MODE_READ;
    // A readback object counts a read by what it finds there.
    if let Some(readback) = readback_of(&record) {
        crate::copyback::readbacks::locked(&readback, reading);
        return;
    }
    // A buffer object keeps its own windows; a read lock means the CPU
    // reads GPU output there, so it leaves the class. Nothing is final in
    // an object.
    if let Some(object) = object_of(&record) {
        match reading {
            true => object.leave(crate::bufobj::Demotion::ReadLock),
            false => crate::bufobj::lock_opened(&object),
        }
        return;
    }
    if reading {
        if let Some(buffer) = record.locked_resource.filter(gpu_owned) {
            read_of_taken(&buffer);
        }
        return;
    }
    let (ptr, size) = (record.address, record.bytes);
    let Some(reach) = ptr.checked_add(size) else {
        return;
    };
    if !crate::regions::meets_wc_heap(ptr, size) {
        return;
    }
    finals::end(ptr, reach, EndReason::TitleLockOpened);
    #[cfg(feature = "diagnostics")]
    {
        super::tally::TALLY.locks.fetch_add(1, Relaxed);
        super::tally::forget_ended(ptr, reach);
        let named = record.locked_resource.map(|r| r.address);
        if let Some(memory) = named
            && let Some(buf) = super::registry().get_mut(&memory)
        {
            buf.write_lock_count += 1;
            if buf.gpu_owned {
                super::tally::TALLY.taken_locks.fetch_add(1, Relaxed);
            }
        }
    }
    windows().open(ptr, reach);
}

/// A read lock on a buffer the GPU owns: the title wants GPU output that
/// title memory does not have. Counted; warned about the first time.
fn read_of_taken(buffer: &TitleResource) {
    const TEXT: &str = concat!(
        "a read lock on a buffer the GPU owns: the title reads GPU output ",
        "that title memory does not hold (said once; counted)",
    );
    if TAKEN_READ_LOCKS.fetch_add(1, Relaxed) > 0 {
        return;
    }
    tracing::warn!(
        memory = format_args!("{:#x}", buffer.address),
        len = buffer.bytes,
        bind = format_args!("{:#x}", buffer.bind_flags),
        "{TEXT}"
    );
}

/// `tex_unlock(record)` is about to run: a write window ends. Unless a
/// [`Refused`] reason applies, the locked part of the buffer turns final
/// under a new generation.
pub fn unlocking(record: TitleLock) {
    if blank(&record) {
        return;
    }
    // Readback object: if the CPU wrote it, all of it goes up.
    if let Some(readback) = readback_of(&record) {
        crate::copyback::readbacks::closing(&readback);
        return;
    }
    // A buffer object goes up whole from title memory, whether or not its
    // lock was seen opening; before its first use nothing is sent.
    if record.mode != MODE_READ
        && let Some(in_class) = object_of(&record)
    {
        crate::bufobj::lock_closing(&in_class);
        let sent = crate::shadow::object_written(&in_class);
        crate::bufobj::closed(&in_class, sent);
        return;
    }
    let Some(buffer) = record.locked_resource else {
        return;
    };
    let (ptr, size) = (record.address, record.bytes);
    if !crate::regions::meets_wc_heap(ptr, size) {
        return;
    }
    let closed = windows().close(ptr);
    // A taken buffer has no final ranges: the whole of it goes up to its
    // card copy before the next submission, at every close.
    if closed != Closed::Unseen && record.mode != MODE_READ && gpu_owned(&buffer) {
        taken_closed(buffer.address);
        return;
    }
    let lock_end = ptr.saturating_add(size);
    let buffer_end = buffer.address.saturating_add(buffer.bytes);
    let (from, to) = (ptr.max(buffer.address), lock_end.min(buffer_end));
    let refused = match closed {
        Closed::Unseen => Some(Refused::NoWindow),
        Closed::Shared => Some(Refused::Shared),
        Closed::Last => last_close_refused(record.mode, &buffer, from, to),
    };
    match refused {
        None => {
            finals::make(
                FinalKind::WriteCombined,
                from,
                to,
                buffer.address,
                "an unlock",
            );
            #[cfg(feature = "diagnostics")]
            {
                let [made, made_bytes] = &super::tally::TALLY.made_by_unlock;
                made.fetch_add(1, Relaxed);
                made_bytes.fetch_add((to - from) as u64, Relaxed);
                super::tally::forget_ended(from, to);
            }
        }
        #[cfg(feature = "diagnostics")]
        Some(reason) => {
            super::tally::TALLY.refused[reason as usize].fetch_add(1, Relaxed);
        }
        #[cfg(not(feature = "diagnostics"))]
        Some(_) => {}
    }
}

/// The reasons that remain once a window's last holder closes it.
fn last_close_refused(mode: u8, buffer: &TitleResource, from: usize, to: usize) -> Option<Refused> {
    if mode != MODE_WRITE {
        return Some(Refused::NotAWrite);
    }
    if buffer.is_texture() {
        return Some(Refused::IsTexture);
    }
    let inside =
        buffer.from_this_heap() && from < to && crate::regions::in_wc_heap(from, to - from);
    (!inside).then_some(Refused::NotHeapMemory)
}

/// A write window on a taken buffer closed: its bytes go up from title
/// memory.
fn taken_closed(base: usize) {
    let sent = crate::shadow::taken_written(base as u64);
    #[cfg(feature = "diagnostics")]
    {
        if let Some(buf) = super::registry().get_mut(&base) {
            buf.close_uploads_sent += 1;
        }
        // The bytes as this close leaves them.
        super::check::hash_now(base);
        let slot = usize::from(sent.is_none());
        super::tally::TALLY.taken_unlocks[slot].fetch_add(1, Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _unused = sent;
    }
}
