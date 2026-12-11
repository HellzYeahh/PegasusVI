//! What [`Host::card_before`](super::Host) decides from plain values: what
//! the compute flights in the air use, whether a send ahead of a submission
//! touches it, which pieces get hashed again, where a declared range's
//! compare results go, and the root constants of the three passes.

use std::sync::Arc;

use super::card_order::CardCopy;
use super::{FastSet, QueueReach};
use crate::shadow::{CardSpan, HeldBatch, Shadow};

/// The host copies the compute flights in the air use other than by a
/// fill: keys of their own, and shared batches of held copies (each once).
pub(super) struct AirNamed {
    pub(super) keys: FastSet<usize>,
    pub(super) batches: Vec<Arc<HeldBatch>>,
}

impl AirNamed {
    /// Whether copy `key` is among them, alone or in a batch.
    #[inline]
    pub(super) fn contains(&self, key: &usize) -> bool {
        if self.keys.contains(key) {
            return true;
        }
        self.batches
            .iter()
            .any(|batch| batch.held_keys.contains(key))
    }
}

/// Of the flights in `in_air` (fence value, what it uses), those above
/// `below`: the newest one's value, and what they use together (`None` when
/// one of them does not say). `None` if no flight is above `below`.
pub(super) fn air_named(
    in_air: &[(u64, Option<&QueueReach>)],
    below: u64,
) -> Option<(u64, Option<AirNamed>)> {
    let mut newest = None;
    let mut union = Some(AirNamed {
        keys: FastSet::default(),
        batches: Vec::new(),
    });
    for &(fence, usage) in in_air.iter().filter(|entry| entry.0 > below) {
        newest = Some(fence);
        let (Some(usage), Some(gathered)) = (usage, union.as_mut()) else {
            union = None;
            continue;
        };
        gathered.keys.extend(usage.named_beside_fills());
        for batch in &usage.batches {
            if !gathered.batches.iter().any(|seen| Arc::ptr_eq(seen, batch)) {
                gathered.batches.push(Arc::clone(batch));
            }
        }
    }
    newest.map(|fence| (fence, union))
}

/// Whether sends to the copies in `dirty` and copies between the copies of
/// `copies` touch what the flights in the air use (`named`); an unknown use
/// counts as touched.
pub(super) fn air_touches(
    named: &Option<AirNamed>,
    dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)],
    copies: &[CardCopy],
) -> bool {
    let Some(used) = named else {
        return true;
    };
    let used_copy = |copy: &Arc<Shadow>| used.contains(&(Arc::as_ptr(copy) as usize));
    dirty.iter().any(|(copy, _)| used_copy(copy))
        || copies
            .iter()
            .any(|step| used_copy(&step.src) || used_copy(&step.dst))
}

/// The runs of pieces the send-up hashes again for `copy`: all of it when
/// its hashes were only just made (it is in `fresh`), else those holding
/// each `changed` range.
pub(super) fn hash_runs(
    copy: &Arc<Shadow>,
    changed: &[(usize, usize)],
    fresh: &[Arc<Shadow>],
) -> Vec<CardSpan> {
    if fresh.iter().any(|made| Arc::ptr_eq(made, copy)) {
        let everything = copy.card_run(0, usize::MAX);
        return vec![everything];
    }
    changed
        .iter()
        .map(|&(lo, hi)| copy.card_run(lo, hi))
        .collect()
}

/// Root constants of a hash pass over `run` of a copy of `bytes` bytes.
pub(super) fn hash_constants(run: &CardSpan, bytes: u64) -> [u32; 6] {
    let low_bytes = bytes as u32;
    [run.first, run.skew, low_bytes, run.pieces, 0, 0]
}

/// The declared ranges of one copy, sorted, with those that overlap or
/// meet made one.
pub(super) fn join_declared(declared: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut by_start = declared.to_vec();
    by_start.sort_unstable();
    let mut together: Vec<(usize, usize)> = Vec::with_capacity(by_start.len());
    for (lo, hi) in by_start {
        match together.last_mut() {
            Some(open) if lo <= open.1 => open.1 = open.1.max(hi),
            _ => together.push((lo, hi)),
        }
    }
    together
}

/// A declared range of `span.pieces` pieces asks for result dwords from
/// `next` on, in a result area of `bytes` bytes: where its results start,
/// and whether it is compared at all (only with hashes from before, and
/// only while the area has room; then `next` moves past it).
pub(super) fn allot(next: &mut u32, twin: bool, span: &CardSpan, bytes: u64) -> (u32, bool) {
    let start = *next;
    let has_room = twin && u64::from(start + span.pieces) * 4 <= bytes;
    if has_room {
        *next = start + span.pieces;
    }
    (start, has_room)
}

/// Root constants of a compare pass over `span` of a copy of `bytes`
/// bytes, its results from dword `at` on. A flight's compare also stores
/// the hashes it makes (mode 2); otherwise it only flags (mode 1).
pub(super) fn compare_constants(span: &CardSpan, bytes: u64, at: u32, flown: bool) -> [u32; 6] {
    let mode = if flown { 2 } else { 1 };
    let low_bytes = bytes as u32;
    [span.first, span.skew, low_bytes, span.pieces, at * 4, mode]
}

/// Root constants of the fetch inside a flight over `span`: as the
/// compare's, then the landed ticket mark, the ring's slots, and the
/// groups dispatched (one per piece, at least one and at most 65,535).
pub(super) fn fetch_constants(
    span: &CardSpan,
    bytes: u64,
    at: u32,
    landed: u32,
    slots: u32,
) -> [u32; 8] {
    let groups = span.pieces.clamp(1, 65535);
    let low_bytes = bytes as u32;
    [
        span.first,
        span.skew,
        low_bytes,
        span.pieces,
        at * 4,
        landed,
        slots,
        groups,
    ]
}
