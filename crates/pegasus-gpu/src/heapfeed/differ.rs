//! The arithmetic of the heap check that needs neither the title nor a
//! card: how differing bytes group into runs, which settled outcome a
//! followed range gets, and how many differing ranges are logged in full.
//! Built for the check (diagnostics) and for the tests.

use super::FeedEvent;

/// Differing bytes closer together than this belong to one run.
pub(super) const RUN_GAP: usize = 16;
/// Only a differing range's first this many runs are logged and followed.
pub(super) const RUNS: usize = 8;

/// Over one differing range: its first [`RUNS`] runs as offsets
/// `[from, to)`, the count of runs past those, and every differing byte.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Runs {
    pub(super) kept: Vec<(usize, usize)>,
    pub(super) more: u32,
    pub(super) differing: u64,
}

/// Groups the bytes where `now` and `went` differ into runs: a byte less
/// than [`RUN_GAP`] past the end of the current run extends it, any other
/// starts a new one. A run beyond the first [`RUNS`] is only counted, and
/// so are the bytes that extend it.
pub(super) fn runs_of(now: &[u8], went: &[u8]) -> Runs {
    let mut out = Runs::default();
    // The end of the run in progress, and whether it is one of the kept.
    let mut open: Option<(usize, bool)> = None;
    let differs = now.iter().zip(went).map(|(x, y)| x != y);
    for i in differs
        .enumerate()
        .filter_map(|(i, differs)| differs.then_some(i))
    {
        out.differing += 1;
        match open {
            Some((end, kept)) if i < end + RUN_GAP => {
                if kept && let Some(last) = out.kept.last_mut() {
                    last.1 = i + 1;
                }
                open = Some((i + 1, kept));
            }
            _ => {
                let kept = out.kept.len() < RUNS;
                if kept {
                    out.kept.push((i, i + 1));
                } else {
                    out.more += 1;
                }
                open = Some((i + 1, kept));
            }
        }
    }
    out
}

/// The first announcement after a list's submission to cover a run's
/// first byte.
#[derive(Clone, Copy)]
pub(super) struct Stated {
    pub(super) event: FeedEvent,
    /// Whether the list's flight had landed by then (`crate::host::finished`).
    pub(super) landed: bool,
    /// How many flips came between the submission and this announcement.
    pub(super) flips: u64,
    /// Whether the bytes it carried from the run's start equal those title
    /// memory held when the list was submitted: if so, the list was sent
    /// beside exactly the bytes the title later declared final.
    pub(super) same: bool,
}

/// Settled outcomes, by a range's first run: stated before its list's
/// flight landed (same bytes, other bytes), after it landed but before the
/// next flip (same, other), within the followed flips (same, other), or
/// never stated.
pub(super) const OUTCOMES: usize = 7;

/// A settled range's outcome slot, from its first run's statement.
pub(super) fn outcome(stated: Option<Stated>) -> usize {
    let Some(s) = stated else { return OUTCOMES - 1 };
    let base = if !s.landed {
        0
    } else if s.flips == 0 {
        2
    } else {
        4
    };
    base + usize::from(!s.same)
}

/// Differing ranges logged in full between two reports, at most this many
/// per part of the heap, and none twice (so the first moments of a run do
/// not use up everyone's share).
pub(super) const FULL_PER_PART: u32 = 8;
/// And at most this many in the whole run.
pub(super) const FULL_IN_RUN: usize = 1024;

/// Which differing ranges have been logged in full.
pub(super) struct Said {
    /// Every range logged so far: its first address and its bytes.
    pub(super) ranges: Vec<(usize, usize)>,
    /// Per part of the heap, how many since the last report.
    pub(super) per_part: Vec<(&'static str, u32)>,
}

impl Said {
    pub(super) const fn new() -> Said {
        Said {
            ranges: Vec::new(),
            per_part: Vec::new(),
        }
    }

    /// Whether the differing range `[a, b)` in `part` is to be logged in
    /// full, noting it if so: not logged before, the run's limit not
    /// reached, and its part's share for this report not used up.
    pub(super) fn admit(&mut self, a: usize, b: usize, part: &'static str) -> bool {
        let entry = (a, b - a);
        if self.ranges.len() >= FULL_IN_RUN || self.ranges.contains(&entry) {
            return false;
        }
        let slot = match self.per_part.iter().position(|(name, _)| *name == part) {
            Some(slot) => slot,
            None => {
                self.per_part.push((part, 0));
                self.per_part.len() - 1
            }
        };
        let count = &mut self.per_part[slot].1;
        if *count >= FULL_PER_PART {
            return false;
        }
        *count += 1;
        self.ranges.push(entry);
        true
    }
}
