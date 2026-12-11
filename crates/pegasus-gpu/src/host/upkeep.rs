//! Housekeeping between submissions: counting the references on a host
//! object, and the once-a-second sweep of what nothing names any more.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::core::{IUnknown_Vtbl, Interface};

use super::{finished_through, now_ms, tick};

/// The least time between two sweeps, in milliseconds.
const SWEEP_EVERY_MS: u64 = 1000;

/// The least time between two sweeps, in milliseconds, while submissions
/// are sent ahead of the present (`super::late`) and flights stay in the
/// air. Such a sweep first waits for every flight to settle, the card's
/// work and the copy-back included. Settling at the plain sweep rate cost
/// one run 0.2 settles a frame at 3.6 frames a second, 15 ms of waiting a
/// frame. The price of a longer time: idle host objects (copies of title
/// windows) are held that much longer before they go.
pub(super) const SWEEP_SETTLE_MS: u64 = 5_000;

/// The COM reference count of a host object. Every reference is ours: the
/// host's views and commands hold none. So a buffer or texture with one
/// reference has its owner alone, and no descriptor slot (`HostHeap::kept`)
/// nor list (`HostList::keep`) keeps it.
pub(crate) fn references(object: &impl Interface) -> u32 {
    let this = object.as_raw();
    // SAFETY: `this` is a live COM object, and every COM table begins with
    // `IUnknown`'s. Adding a reference and releasing it leaves the count as
    // it was; the release says what it is.
    unsafe {
        let table = &**this.cast::<*const IUnknown_Vtbl>();
        (table.AddRef)(this);
        (table.Release)(this)
    }
}

/// Whether the host sweeps ([`sweep`]) before a submission starts: always
/// when nothing is in flight before it, and when `behind` flights only once
/// [`SWEEP_SETTLE_MS`] passed since the last sweep, at `last_swept`.
#[inline]
pub(super) fn should_sweep_before_submit(behind: bool, now: u64, last_swept: u64) -> bool {
    !behind || now.saturating_sub(last_swept) > SWEEP_SETTLE_MS
}

/// Before a submission starts: moves the clock on and sweeps staged views
/// (every few frames, `crate::descriptor::stage`); then at most once a
/// second lets go of what nothing names any more, the copies of windows of
/// title memory first, and saves the pipeline lists soon.
pub(super) fn sweep() {
    tick();
    crate::descriptor::stage::sweep_idle();
    static SWEPT_AT: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let before = SWEPT_AT.load(Ordering::Relaxed);
    let due = now >= before + SWEEP_EVERY_MS;
    // Of two threads that find it due, the one that moves the time on sweeps.
    if !due
        || SWEPT_AT
            .compare_exchange(before, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::schedule_catalog_save();
    crate::shadow::let_go_idle();
    let ran = finished_through();
    crate::shadow::trim_uploads(ran, now);
    crate::heapfeed::trim_uploads(ran, now);
}

#[cfg(test)]
mod tests {
    use super::{SWEEP_SETTLE_MS, should_sweep_before_submit};

    /// The texture keys `Host::execute_own` hands on: the shown texture,
    /// then whatever is drawn over it, in order.
    fn shown_then_over(shown: usize, over: &[usize]) -> Vec<usize> {
        std::iter::once(shown).chain(over.iter().copied()).collect()
    }

    #[test]
    fn the_texture_chain_and_the_sweep_gate() {
        assert_eq!(shown_then_over(0x1000, &[]), [0x1000]);
        assert_eq!(
            shown_then_over(0x1000, &[0x2000, 0x3000]),
            [0x1000, 0x2000, 0x3000]
        );

        // Nothing in flight (a present alone, or drained): always swept.
        assert!(
            should_sweep_before_submit(false, 100, 100),
            "nothing in flight"
        );
        // Behind flights: only once the settle time is over.
        assert!(!should_sweep_before_submit(
            true,
            100 + SWEEP_SETTLE_MS,
            100
        ));
        assert!(should_sweep_before_submit(true, 101 + SWEEP_SETTLE_MS, 100));
    }
}
