//! Raising a compile thread to normal priority while a title thread waits
//! on the pipeline it builds.
//!
//! Compile threads run below normal so the title's own loading and
//! recording threads come first. When a title thread blocks on one of
//! their pipelines that is a priority inversion, so the waiter lifts the
//! builder to normal for the rest of that pipeline. The rules:
//!
//! - Only waiters raise; only the compile thread lowers itself, and only
//!   between pipelines.
//! - A raise happens at most once per pipeline and is never retried.
//! - A raise never lands on a thread that has already moved on: the waiter
//!   checks, under the thread's gate, that it still builds the pipeline.
//! - The thread never lowers itself over a raise it has not seen.
//!
//! Each thread has a [`Gate`]: a mutex that orders every priority change
//! on it, and a state byte that says whether a waiter raised it. The
//! intermediate `CHECKING` state exists so a waiter that is still checking
//! a pipeline the thread already finished cannot make another waiter skip
//! the raise through the lock-free early exit, which only trusts `RAISED`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

use super::Pending;

/// Compile threads a waiter can raise; any beyond keep their priority.
pub(super) const RAISABLE: usize = 64;

const CLEAR: u8 = 0;
const CHECKING: u8 = 1;
const RAISED: u8 = 2;

/// One compile thread's priority gate.
pub(super) struct Gate {
    lock: Mutex<()>,
    status: AtomicU8,
}

impl Gate {
    pub(super) const fn new() -> Self {
        Gate {
            lock: Mutex::new(()),
            status: AtomicU8::new(CLEAR),
        }
    }

    fn enter(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Waiter side: raise the thread (`raise`) if no waiter has yet and it
    /// still builds the pipeline (`still_building`, checked under the
    /// gate). Returns whether this call raised it; a failed `raise` leaves
    /// the gate clear.
    ///
    /// `CHECKING` is published before `still_building` reads the builder
    /// tag, and the thread clears its tag before reading the state (both
    /// sequentially consistent). So either the thread sees a non-clear state
    /// and waits for the gate, or the check sees the tag gone and no raise
    /// happens.
    pub(super) fn raise_once(
        &self,
        still_building: impl FnOnce() -> bool,
        lift: impl FnOnce() -> bool,
    ) -> bool {
        if self.status.load(Ordering::Acquire) == RAISED {
            return false;
        }
        let _gate = self.enter();
        if self.status.load(Ordering::Relaxed) == RAISED {
            return false;
        }
        self.status.store(CHECKING, Ordering::SeqCst);
        let lifted = still_building() && lift();
        self.status
            .store(if lifted { RAISED } else { CLEAR }, Ordering::SeqCst);
        lifted
    }

    /// Compile-thread side, after a pipeline: the priority it believes it
    /// has (`known`), or `None` if a waiter raised it, so that the next
    /// [`Gate::choose`] sets it again. Takes the gate only when the state
    /// is not clear.
    pub(super) fn settle(&self, known: Option<bool>) -> Option<bool> {
        if self.status.load(Ordering::SeqCst) == CLEAR {
            return known;
        }
        let _gate = self.enter();
        match self.status.swap(CLEAR, Ordering::SeqCst) {
            RAISED => None,
            _ => known,
        }
    }

    /// Compile-thread side, before a pipeline: apply `want` (normal if
    /// true) through `apply`, unless it is already the known priority or a
    /// waiter has raised the thread, which holds until [`Gate::settle`].
    /// Returns the priority now known. The change is made under the gate so
    /// no raise slips between reading the state and applying.
    pub(super) fn choose(
        &self,
        known: Option<bool>,
        wanted: bool,
        apply: impl FnOnce(bool),
    ) -> Option<bool> {
        if known == Some(wanted) {
            return known;
        }
        let _gate = self.enter();
        if self.status.load(Ordering::Relaxed) == RAISED {
            return known;
        }
        apply(wanted);
        Some(wanted)
    }

    /// Compile-thread side, right after taking `p`: if a draw asked for it
    /// before it was taken, a waiter may have found no builder to raise, so
    /// the thread raises itself through the same protocol.
    pub(super) fn raise_on_take(&self, p: &Pending, raise: impl FnOnce() -> bool) -> bool {
        p.asked_in_frame().is_some() && self.raise_once(|| true, raise)
    }
}

/// Every raisable compile thread's gate, by index.
pub(super) static GATES: [Gate; RAISABLE] = [const { Gate::new() }; RAISABLE];

/// Each compile thread's handle, duplicated with only the rights to read
/// and set its priority; 0 before the thread starts or if duplication
/// failed. Never closed: a waiter may hold a value it just read, and a
/// closed handle's value can be reused for another object.
static HANDLES: [AtomicUsize; RAISABLE] = [const { AtomicUsize::new(0) }; RAISABLE];

/// The tag a compile thread leaves in [`Pending`]'s builder field: its
/// index plus one, so 0 means no thread.
pub(super) fn tag_of(index: usize) -> u32 {
    u32::try_from(index + 1).unwrap_or(u32::MAX)
}

/// The compile thread a waiter should raise for a builder tag: none for
/// tag 0, for a built pipeline, or past [`RAISABLE`].
pub(super) fn raisable(tag: u32, built: bool) -> Option<usize> {
    if built {
        return None;
    }
    let index = (tag as usize).checked_sub(1)?;
    (index < RAISABLE).then_some(index)
}

/// Raise the thread building `p` through `gates`, re-reading the builder
/// under its gate so a thread that finished `p`, or handed it to another,
/// is left alone. `raise` gets the thread's index.
pub(super) fn raise_builder_in(
    p: &Pending,
    gates: &[Gate],
    raise: impl FnOnce(usize) -> bool,
) -> bool {
    let current = || raisable(p.builder.load(Ordering::SeqCst), p.built.get().is_some());
    let Some(index) = current() else { return false };
    let Some(gate) = gates.get(index) else {
        return false;
    };
    gate.raise_once(|| current() == Some(index), || raise(index))
}

/// Lift the thread building `p` to normal priority for a waiting title
/// thread. Returns whether it was raised by this call.
pub(super) fn raise_builder(p: &Pending) -> bool {
    let lifted = raise_builder_in(p, &GATES, |index| {
        let handle = HANDLES[index].load(Ordering::Acquire);
        if handle == 0 {
            return false;
        }
        use windows_sys::Win32::System::Threading as threading;
        // SAFETY: our own handle with the set-information right; never closed.
        unsafe { threading::SetThreadPriority(handle as _, threading::THREAD_PRIORITY_NORMAL) != 0 }
    });
    if lifted {
        super::TALLY.raises.fetch_add(1, Ordering::Relaxed);
    }
    lifted
}

/// Set the calling thread to normal or below-normal priority.
pub(super) fn set_current_priority(normal: bool) -> bool {
    use windows_sys::Win32::System::Threading as threading;
    let level = if normal {
        threading::THREAD_PRIORITY_NORMAL
    } else {
        threading::THREAD_PRIORITY_BELOW_NORMAL
    };
    // SAFETY: the pseudo handle of the calling thread.
    unsafe { threading::SetThreadPriority(threading::GetCurrentThread(), level) != 0 }
}

/// Record the calling compile thread's handle so waiters can raise it.
pub(super) fn publish_current_thread(index: usize) {
    use windows_sys::Win32::Foundation as foundation;
    use windows_sys::Win32::System::Threading as threading;
    let Some(cell) = HANDLES.get(index) else {
        return;
    };
    let rights =
        threading::THREAD_SET_LIMITED_INFORMATION | threading::THREAD_QUERY_LIMITED_INFORMATION;
    let mut real: foundation::HANDLE = std::ptr::null_mut();
    // SAFETY: turns this thread's pseudo handle into a real one within our
    // own process; no handle inheritance, no options.
    let duplicated_ok = unsafe {
        let process = threading::GetCurrentProcess();
        foundation::DuplicateHandle(
            process,
            threading::GetCurrentThread(),
            process,
            &mut real,
            rights,
            0,
            0,
        ) != 0
    };
    if duplicated_ok {
        cell.store(real as usize, Ordering::Release);
    } else {
        tracing::debug!(
            thread = index,
            "pipeline compile thread: no handle kept, waits will not raise it"
        );
    }
}

/// Holds a compile thread's tag in a pipeline's builder field and clears
/// it however the build ends, panics included. It clears only its own tag:
/// a pipeline released unasked can be asked for, queued and taken by
/// another thread before this one gets here.
pub(super) struct Building<'a> {
    cell: &'a AtomicU32,
    tag: u32,
}

impl<'a> Building<'a> {
    pub(super) fn new(cell: &'a AtomicU32, tag: u32) -> Self {
        Building { cell, tag }
    }
}

impl Drop for Building<'_> {
    fn drop(&mut self) {
        // Sequentially consistent: ordered before the thread reads its
        // gate state in `Gate::settle`.
        let _ = self
            .cell
            .compare_exchange(self.tag, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(super) const CLEAR_FOR_TESTS: u8 = CLEAR;
#[cfg(test)]
pub(super) const RAISED_FOR_TESTS: u8 = RAISED;

#[cfg(test)]
impl Gate {
    pub(super) fn state_for_tests(&self) -> u8 {
        self.status.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod cases;
