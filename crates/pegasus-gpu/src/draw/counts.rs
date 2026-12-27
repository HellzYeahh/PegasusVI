//! Counts of draws and dispatches, and the report lines built on them.
//!
//! Up to eight threads record at once, several thousand commands a frame.
//! Bumping one shared atomic per command would bounce its cache line
//! between cores, so each list counts in plain fields ([`ListCounts`]) and
//! adds them to the shared totals when it closes, is reset or goes away.
//! Commands that could not run on the host are rarer and counted directly.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Totals {
    /// Since the start: draws and dispatches recorded on the host.
    draws: AtomicU64,
    dispatches: AtomicU64,
    /// Draws, mesh dispatches and dispatches the host could not run (no
    /// host pipeline), since the last [`take_dropped`].
    not_run: AtomicU64,
}

static TOTALS: Totals = Totals {
    draws: AtomicU64::new(0),
    dispatches: AtomicU64::new(0),
    not_run: AtomicU64::new(0),
};

pub(crate) fn drawn() -> u64 {
    TOTALS.draws.load(Relaxed)
}

pub(crate) fn dispatched() -> u64 {
    TOTALS.dispatches.load(Relaxed)
}

/// Attributes `draws` and `dispatches` from one submitted `HostList` into the shared frame-ordered
/// totals inside `Host::gather()` (eliminating async worker record-ahead sawtooth attribution).
#[inline]
pub(crate) fn record_submitted_counts(draws: u64, dispatches: u64) {
    if draws != 0 {
        TOTALS.draws.fetch_add(draws, Relaxed);
    }
    if dispatches != 0 {
        TOTALS.dispatches.fetch_add(dispatches, Relaxed);
    }
}

/// Commands not run since the last call; starts the next count at zero.
pub(crate) fn take_dropped() -> u64 {
    TOTALS.not_run.swap(0, Relaxed)
}

/// Commands not run since the last [`take_dropped`], leaving the count.
pub(crate) fn drops_so_far() -> u64 {
    TOTALS.not_run.load(Relaxed)
}

/// A command could not run on the host.
pub(super) fn not_run() {
    TOTALS.not_run.fetch_add(1, Relaxed);
    crate::sentinel::note_draw_dropped();
    crate::inquisitor_bridge::note_draw_dropped();
}

/// One list's counts not yet added to the totals.
#[derive(Default)]
pub(super) struct ListCounts {
    pub(super) draws: u64,
    pub(super) dispatches: u64,
    /// Constant views of a fed heap read in place
    /// (`crate::host::CONSTANTS_IN_PLACE`).
    pub(super) constants_in_place: u64,
}

impl ListCounts {
    /// Transfers draw/dispatch counts onto `host` so they are attributed strictly when `host` is
    /// submitted in frame order (`Host::gather`), while flushing `constants_in_place` immediately.
    #[inline]
    pub(super) fn transfer_to_host(&mut self, host: &crate::host::HostList) {
        let draws = std::mem::take(&mut self.draws);
        let dispatches = std::mem::take(&mut self.dispatches);
        host.add_recorded_counts(draws, dispatches);
        let in_place = std::mem::take(&mut self.constants_in_place);
        if in_place != 0 {
            crate::host::CONSTANTS_IN_PLACE.fetch_add(in_place, Relaxed);
        }
    }

    /// Flushes non-draw recording counters and clears any unsubmitted draw/dispatch counts
    /// (called on `TitleList::reset()` / `Drop` after `close()` already transferred submitted
    /// counts onto `HostList`, so aborted/unsubmitted lists never skew submitted frame totals).
    #[inline]
    pub(super) fn flush(&mut self) {
        self.draws = 0;
        self.dispatches = 0;
        let in_place = std::mem::take(&mut self.constants_in_place);
        if in_place != 0 {
            crate::host::CONSTANTS_IN_PLACE.fetch_add(in_place, Relaxed);
        }
    }
}

impl super::State {
    /// Transfers this list's draw/dispatch counts onto `host` for frame-ordered submit attribution.
    #[inline]
    pub(crate) fn transfer_counts_to_host(&mut self, host: &crate::host::HostList) {
        self.counts.transfer_to_host(host);
    }

    /// Flushes non-draw counters and clears any unsubmitted counts on reset/drop.
    #[inline]
    pub(crate) fn flush_counts(&mut self) {
        self.counts.flush();
    }
}

/// Diagnostics: the draws traced since the last present, kept to be logged
/// when a frame comes out black.
#[cfg(feature = "diagnostics")]
static TRACED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Diagnostics: the traced lines, whatever a panicking holder left.
#[cfg(feature = "diagnostics")]
fn traced_lines() -> std::sync::MutexGuard<'static, Vec<String>> {
    TRACED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Diagnostics: keeps a traced draw's line, at most 256 a frame.
#[cfg(feature = "diagnostics")]
pub(super) fn trace(line: String) {
    let mut traced = traced_lines();
    if traced.len() < 256 {
        traced.push(line);
    }
}

/// Diagnostics: the draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *traced_lines())
}

/// Diagnostics: the last traced draw, of `pipeline`, did not run on the host.
#[cfg(feature = "diagnostics")]
pub(super) fn traced_not_run(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as crate::object::This);
    let mut traced = traced_lines();
    if let Some(line) = traced.last_mut() {
        line.push_str(" DROPPED");
    }
}

/// Diagnostics: draws that recorded their vertex or index buffers on the
/// host list ([0]), and draws that found both already recorded ([1]).
#[cfg(feature = "diagnostics")]
static INPUTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(super) fn input_buffers_seen(already_recorded: bool) {
    INPUTS[usize::from(already_recorded)].fetch_add(1, Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frame_count: f64) {
    let [recorded, found] = INPUTS
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frame_count);
    tracing::debug!(
        "vertex and index buffers per frame: {recorded:.0} draws recorded them on their host list, {found:.0} found \
         them already recorded"
    );
}

/// Diagnostics: root views shown from a block of the list's own upload
/// memory, and the bytes of those blocks, since the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_SHOWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(super) fn upload_view_shown(bytes: u64) {
    UPLOAD_SHOWN[0].fetch_add(1, Relaxed);
    UPLOAD_SHOWN[1].fetch_add(bytes, Relaxed);
}

/// Diagnostics: the indirect-execution, quad-mask and upload-view lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frame_count: f64) {
    super::split_report(frame_count);
    super::quad::quad_report(frame_count);
    let [views, bytes] = UPLOAD_SHOWN.each_ref().map(|c| c.swap(0, Relaxed));
    if views == 0 {
        return;
    }
    tracing::debug!(
        "  root views inside blocks their list handed out (its allocation method): {:.1} a frame, {:.3} MB a \
         frame of those blocks shown straight from the list's upload memory, no copy of title memory",
        views as f64 / frame_count,
        bytes as f64 / 1e6 / frame_count,
    );
}

#[cfg(test)]
mod tests {
    use super::{ListCounts, dispatched, drawn, record_submitted_counts};

    #[test]
    fn unsubmitted_worker_list_counts_do_not_bleed_into_frame_totals() {
        let draws_before = drawn();
        let dispatches_before = dispatched();

        // Worker closes/resets a list without submitting -> `flush()` drops unsubmitted counts
        // so Frame N's draw attribution is never polluted by unsubmitted or aborted work.
        let mut unsubmitted = ListCounts {
            draws: 8_400,
            dispatches: 120,
            constants_in_place: 0,
        };
        unsubmitted.flush();
        assert_eq!(unsubmitted.draws, 0);
        assert_eq!(unsubmitted.dispatches, 0);
        assert_eq!(drawn(), draws_before);
        assert_eq!(dispatched(), dispatches_before);

        // Submitting in `Host::gather()` attributes exact draws & dispatches once.
        record_submitted_counts(9_123, 456);
        assert_eq!(drawn(), draws_before + 9_123);
        assert_eq!(dispatched(), dispatches_before + 456);
    }
}
