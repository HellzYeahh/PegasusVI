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
    /// Adds the counts to the totals and starts again from zero. A count
    /// of zero costs no atomic operation.
    #[inline]
    pub(super) fn flush(&mut self) {
        let pending = [
            (&TOTALS.draws, std::mem::take(&mut self.draws)),
            (&TOTALS.dispatches, std::mem::take(&mut self.dispatches)),
            (
                &crate::host::CONSTANTS_IN_PLACE,
                std::mem::take(&mut self.constants_in_place),
            ),
        ];
        for (total, add) in pending {
            if add != 0 {
                total.fetch_add(add, Relaxed);
            }
        }
    }
}

impl super::State {
    /// Adds this list's counts to the totals now.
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
