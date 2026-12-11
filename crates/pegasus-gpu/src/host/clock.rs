//! Time and identity for the host's bookkeeping: a millisecond clock, a
//! cheap coarse copy of it for the bind path, packed "moments" that say how
//! many frames and tenths of a second have passed since something was last
//! used, and numbers that are never handed out twice.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Milliseconds since this was first asked.
pub(crate) fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_millis() as u64
}

/// The clock as last brought forward by [`tick`], or 0 before the first
/// tick. Ticks come with each submission, each frame begun and every tenth
/// of a second from the stall watcher (`crate::stall`), which is close
/// enough for idle times counted in seconds. Reading this instead of the
/// clock matters: objects are stamped at every bind, and asking the system
/// clock there showed up in profiles of the recording threads.
static COARSE_CLOCK: AtomicU64 = AtomicU64::new(0);

/// Brings the coarse clock up to now. Several threads may tick at once;
/// the value only ever grows.
pub(crate) fn tick() {
    let now = now_ms();
    COARSE_CLOCK.fetch_max(now, Ordering::Relaxed);
}

/// Bit position of the frame count inside a moment; the tenths of a second
/// take the bits below it.
const FRAME_SHIFT: u32 = 32;
const TENTHS_MASK: u64 = (1 << FRAME_SHIFT) - 1;

/// A moment as one number: frames begun so far (`crate::frame::frame_index`)
/// in the high half, tenths of a second on the coarse clock in the low
/// half. Before the first tick the real clock stands in. Title memory
/// copies and host textures stamp their last use with this.
pub(crate) fn moment() -> u64 {
    let coarse = COARSE_CLOCK.load(Ordering::Relaxed);
    let ms = if coarse == 0 { now_ms() } else { coarse };
    let tenths = (ms / 100) & TENTHS_MASK;
    (crate::frame::frame_index() << FRAME_SHIFT) | tenths
}

/// Whether `then` is at least `ms` milliseconds and `frames` frames before
/// `now`, both moments. Requiring both keeps a slow title (seconds per
/// frame) from aging its every-frame objects out, and a fast one from
/// aging out what it used a few milliseconds ago. A title that never waits
/// for frames stays at frame 0, so nothing of it ever ages.
fn aged(now: u64, then: u64, ms: u64, frames: u64) -> bool {
    let frames_between = (now >> FRAME_SHIFT).saturating_sub(then >> FRAME_SHIFT);
    let tenths_between = (now & TENTHS_MASK).saturating_sub(then & TENTHS_MASK);
    frames_between >= frames && tenths_between * 100 >= ms
}

/// [`aged`] measured from this [`moment`].
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    aged(self::moment(), moment, ms, frames)
}

/// Stamps `used` with this [`moment`]. The store is skipped when the stamp
/// is already current, so threads binding the same object within the same
/// tenth of a second only read its cache line.
pub(crate) fn note_used(used: &AtomicU64) {
    let stamp = moment();
    if used.load(Ordering::Relaxed) == stamp {
        return;
    }
    used.store(stamp, Ordering::Relaxed);
}

/// A number no call has returned before, and never 0. Containers on the
/// bind path take one each time they are emptied (a host list's id at its
/// reset), so a note holding the number means "this container, unemptied
/// since", whichever pooled list or state it is.
pub(crate) fn next_unique_id() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed) + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(frames: u64, tenths: u64) -> u64 {
        (frames << FRAME_SHIFT) | tenths
    }

    #[test]
    fn age_needs_both_the_frames_and_the_time() {
        let then = at(10, 50);
        assert!(aged(at(13, 80), then, 3000, 3));
        assert!(!aged(at(12, 80), then, 3000, 3));
        assert!(!aged(at(13, 79), then, 3000, 3));
        assert!(aged(at(10, 50), then, 0, 0));
    }

    #[test]
    fn a_stamp_from_the_future_is_not_old() {
        assert!(!aged(at(1, 1), at(5, 9), 100, 1));
        assert!(aged(at(1, 1), at(5, 9), 0, 0));
    }

    #[test]
    fn ids_are_never_zero_and_never_repeat() {
        let first = next_unique_id();
        let second = next_unique_id();
        assert_ne!(first, 0);
        assert!(second > first);
    }

    #[test]
    fn a_stamp_is_moved_to_the_present_moment() {
        let used = AtomicU64::new(u64::MAX);
        note_used(&used);
        let stamped = used.load(Ordering::Relaxed);
        assert_ne!(stamped, u64::MAX);
        assert!(stamped <= moment());
    }
}
