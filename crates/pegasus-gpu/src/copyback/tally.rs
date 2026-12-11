//! Event counters shared by the copy-back modules: a fixed row of relaxed
//! atomic cells per module, and (diagnostics builds) the change in each
//! cell since the previous report, plus a small builder for report lines.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `CELLS` counters that only ever grow, read without ordering.
pub(super) struct Tally<const CELLS: usize> {
    cells: [AtomicU64; CELLS],
    /// Each cell's value when the last report read it.
    #[cfg(feature = "diagnostics")]
    at_last_report: std::sync::Mutex<[u64; CELLS]>,
}

impl<const CELLS: usize> Tally<CELLS> {
    pub(super) const fn new() -> Self {
        Tally {
            cells: [const { AtomicU64::new(0) }; CELLS],
            #[cfg(feature = "diagnostics")]
            at_last_report: std::sync::Mutex::new([0; CELLS]),
        }
    }

    pub(super) fn bump(&self, cell: usize) {
        self.cells[cell].fetch_add(1, Relaxed);
    }

    pub(super) fn bump_by(&self, cell: usize, amount: u64) {
        self.cells[cell].fetch_add(amount, Relaxed);
    }

    /// Keeps the largest value ever offered to `cell`.
    pub(super) fn keep_most(&self, cell: usize, value: u64) {
        self.cells[cell].fetch_max(value, Relaxed);
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn get(&self, cell: usize) -> u64 {
        self.cells[cell].load(Relaxed)
    }

    /// Totals now, and how much each grew since the previous call.
    #[cfg(feature = "diagnostics")]
    pub(super) fn window(&self) -> Window<CELLS> {
        let totals: [u64; CELLS] = std::array::from_fn(|cell| self.get(cell));
        let mut previous = self
            .at_last_report
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let grown = std::array::from_fn(|cell| totals[cell] - previous[cell]);
        *previous = totals;
        Window { totals, grown }
    }
}

/// One report's view of a [`Tally`].
#[cfg(feature = "diagnostics")]
pub(super) struct Window<const CELLS: usize> {
    pub(super) totals: [u64; CELLS],
    pub(super) grown: [u64; CELLS],
}

#[cfg(feature = "diagnostics")]
impl<const CELLS: usize> Window<CELLS> {
    /// Growth of `cell` per frame over `frames`.
    pub(super) fn per_frame(&self, cell: usize, frames: f64) -> f64 {
        self.grown[cell] as f64 / frames
    }

    /// Growth of a byte count `cell` in megabytes per frame.
    pub(super) fn mb_per_frame(&self, cell: usize, frames: f64) -> f64 {
        self.grown[cell] as f64 / 1e6 / frames
    }
}

/// A report line put together piece by piece.
#[cfg(feature = "diagnostics")]
pub(super) struct Line(String);

#[cfg(feature = "diagnostics")]
impl Line {
    pub(super) fn new(opening: &str) -> Line {
        Line(opening.to_owned())
    }

    /// Plain words.
    pub(super) fn say(mut self, words: &str) -> Line {
        self.0.push_str(words);
        self
    }

    /// A whole number.
    pub(super) fn count(mut self, value: u64) -> Line {
        use std::fmt::Write;
        let _ = write!(self.0, "{value}");
        self
    }

    /// A number with `places` decimals.
    pub(super) fn real(mut self, value: f64, places: usize) -> Line {
        use std::fmt::Write;
        let _ = write!(self.0, "{value:.places$}");
        self
    }

    /// The finished line, for the caller to log at its own call site (so
    /// the event keeps the caller's target and is only built when enabled).
    pub(super) fn finish(self) -> String {
        self.0
    }
}
