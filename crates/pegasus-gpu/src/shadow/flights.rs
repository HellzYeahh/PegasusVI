//! Book-keeping of the ranges shaders may be writing in a copy.
//!
//! A range declared written by a submission stays closed to refreshes until
//! that submission's results are merged back. Several submissions in the
//! air may declare the same range; it reopens only when the last of them is
//! done, otherwise a refresh would put title bytes over what a later
//! submission's shaders are still writing.

use crate::host::{FastMap, FastSet};

/// A copy's declared ranges, in the order first declared, with a set for
/// the membership question every declaration asks. A range declared only to
/// keep refreshes away, with no snapshot taken (`Shadow::closing`), is also
/// in `closed_only`.
#[derive(Default)]
pub(super) struct Pending {
    order: Vec<(usize, usize)>,
    members: FastSet<(usize, usize)>,
    pub(super) closed_only: FastSet<(usize, usize)>,
}

impl Pending {
    pub(super) fn contains(&self, range: &(usize, usize)) -> bool {
        self.members.contains(range)
    }

    /// Adds `range` at the end unless it is already declared.
    pub(super) fn push(&mut self, range: (usize, usize)) {
        if !self.members.contains(&range) {
            self.members.insert(range);
            self.order.push(range);
        }
    }

    /// Drops every range `keep` refuses, with its closed-only mark.
    pub(super) fn retain(&mut self, mut keep: impl FnMut(&(usize, usize)) -> bool) {
        let mut dropped: Vec<(usize, usize)> = Vec::new();
        self.order.retain(|range| {
            let stays = keep(range);
            if !stays {
                dropped.push(*range);
            }
            stays
        });
        for range in &dropped {
            self.members.remove(range);
            self.closed_only.remove(range);
        }
    }

    /// The declared ranges, oldest declaration first.
    pub(super) fn ranges(&self) -> &[(usize, usize)] {
        &self.order
    }

    /// Whether no range is declared.
    pub(super) fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Whether `range` is declared only as closed.
    pub(super) fn closed(&self, range: &(usize, usize)) -> bool {
        !self.closed_only.is_empty() && self.closed_only.contains(range)
    }
}

/// Per declared range: how many submissions not yet merged back declared
/// it, and the number of the latest one that did.
#[derive(Default)]
pub(super) struct Flights {
    holders: FastMap<(usize, usize), (u32, u64)>,
}

impl Flights {
    /// How many ranges are counted (diagnostics).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn counted_ranges(&self) -> usize {
        self.holders.len()
    }

    /// Submission `number` declares `range`. Repeated declarations by the
    /// same submission count once.
    pub(super) fn declare(&mut self, range: (usize, usize), number: u64) {
        let (count, latest) = self.holders.entry(range).or_insert((0, 0));
        let fresh = *count == 0 || *latest != number;
        if fresh {
            *count += 1;
            *latest = number;
        }
    }

    /// One submission that declared each of `ranges` once has been merged
    /// back. Returns the ranges no other submission still holds; a range
    /// that was never counted is free at once.
    pub(super) fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for &range in ranges {
            // Another submission still holds it when more than one counted it.
            let still_held = match self.holders.get_mut(&range) {
                Some((count, _)) if *count > 1 => {
                    *count -= 1;
                    true
                }
                _ => false,
            };
            if !still_held {
                self.holders.remove(&range);
                free.push(range);
            }
        }
        free
    }
}
