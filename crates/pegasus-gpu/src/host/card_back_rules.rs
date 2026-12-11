//! What the card-back path decides from plain values: which pieces of
//! landed plans are fetched and where each lands in the fetch buffer,
//! which are taken from the slots of the fetch inside flights (or that a
//! landing cannot take them from there), and what a landing gathers of the
//! flights' declared writes.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use super::card_plan::{CardPlan, CardRange};
use super::{
    Declared, INFLIGHT_NONE, INFLIGHT_SLOT, INFLIGHT_STATS, flagged_pieces, inflight_gets_slot,
    inflight_piece_from,
};
use crate::shadow::{CARD_STATS, Shadow};

/// A piece to fetch the ordinary way: the copy, its offsets `[lo, hi)`,
/// and where its bytes go in the fetch buffer.
pub(super) type RelayPiece = (Arc<Shadow>, usize, usize, u64);

/// A piece to merge from a slot: the copy, its offsets `[lo, hi)`, the
/// address its bytes are at, and the send they were fetched after.
pub(super) type Piece = (Arc<Shadow>, usize, usize, usize, u64);

/// The key a copy is known by: its address.
fn copy_key(copy: &Arc<Shadow>) -> usize {
    Arc::as_ptr(copy) as usize
}

/// Whether piece `piece` of `range` is to be fetched by its results: every
/// piece of a range not compared, and one whose result is missing.
fn changed_at(differs: &[u32], range: &CardRange, piece: u32) -> bool {
    if !range.compared {
        return true;
    }
    match differs.get((range.at + piece) as usize) {
        Some(&word) => word != 0,
        None => true,
    }
}

/// For plans the relay lands the ordinary way: the pieces to fetch (a
/// piece flagged under one range of a plan is fetched under all of them,
/// each offset span once over all plans), packed one after another in the
/// fetch buffer, and the buffer's bytes in all.
pub(super) fn relay_pieces(plans: &[&CardPlan], differs: &[u32]) -> (Vec<RelayPiece>, u64) {
    let mut out: Vec<RelayPiece> = Vec::new();
    let mut end = 0u64;
    let mut taken = HashSet::new();
    for plan in plans {
        let plan_ranges = &plan.ranges;
        let marks: Vec<(usize, u32, bool)> = plan_ranges
            .iter()
            .flat_map(|range| {
                let id = copy_key(&range.shadow);
                (0..range.span.pieces).map(move |piece| {
                    (
                        id,
                        range.span.first + piece,
                        changed_at(differs, range, piece),
                    )
                })
            })
            .collect();
        let wanted = flagged_pieces(&marks);
        for range in plan_ranges {
            let id = copy_key(&range.shadow);
            for piece in 0..range.span.pieces {
                if !wanted.contains(&(id, range.span.first + piece)) {
                    continue;
                }
                let (lo, hi) = range.shadow.card_piece(&range.span, piece);
                if lo < hi && taken.insert((id, lo, hi)) {
                    out.push((Arc::clone(&range.shadow), lo, hi, end));
                    end += (hi - lo) as u64;
                }
            }
            CARD_STATS[2].fetch_add(u64::from(range.span.pieces), Relaxed);
        }
    }
    (out, end)
}

/// For plans landed with the fetch inside flights: the pieces their
/// compares flagged, at their slots in the ring (`slots` slots from
/// address `ring_base`), with what an ordinary fetch `brought` since the
/// plan's flight ran cut out. `None` when a plan cannot land so: it did
/// not fetch, a range of it was not compared, its results or tickets fall
/// short, a flagged piece drew no ticket or one with no slot, or a piece
/// does not fit its slot.
pub(super) fn inflight_pieces(
    plans: &[&CardPlan],
    differs: &[u32],
    table: &[u32],
    slots: u32,
    ring_base: usize,
    brought: &[(Arc<Shadow>, usize, usize, u64)],
) -> Option<Vec<Piece>> {
    let mut out: Vec<Piece> = Vec::new();
    for plan in plans {
        if plan.ranges.is_empty() {
            continue;
        }
        if !plan.fetches_itself || plan.ranges.iter().any(|range| !range.compared) {
            return None;
        }
        // Flagged pieces by (copy, number), with the ticket each drew.
        let mut drawn: HashMap<(usize, u32), u32> = HashMap::new();
        let mut marks: Vec<(usize, u32, bool)> = Vec::new();
        for range in &plan.ranges {
            let id = copy_key(&range.shadow);
            for piece in 0..range.span.pieces {
                let dword = (range.at + piece) as usize;
                let (Some(&flag), Some(&ticket)) = (differs.get(dword), table.get(dword)) else {
                    return None;
                };
                if flag != 0 {
                    if ticket == INFLIGHT_NONE {
                        return None;
                    }
                    if !inflight_gets_slot(ticket, plan.landed_mark, slots) {
                        INFLIGHT_STATS[2].fetch_add(1, Relaxed);
                        return None;
                    }
                }
                // Numbered only once the ticket passed, as the slots go.
                let number = range.span.first + piece;
                if flag != 0 {
                    drawn.insert((id, number), ticket);
                }
                marks.push((id, number, flag != 0));
            }
        }
        let wanted = flagged_pieces(&marks);
        let mut taken = HashSet::new();
        for range in &plan.ranges {
            let id = copy_key(&range.shadow);
            for piece in 0..range.span.pieces {
                let number = range.span.first + piece;
                if !wanted.contains(&(id, number)) {
                    continue;
                }
                let (lo, hi) = range.shadow.card_piece(&range.span, piece);
                if lo >= hi || !taken.insert((id, lo, hi)) {
                    continue;
                }
                let slot_from = inflight_piece_from(&range.span, piece);
                let &ticket = drawn.get(&(id, number))?;
                if lo < slot_from || (hi - slot_from) as u64 > INFLIGHT_SLOT {
                    return None;
                }
                let slot = ring_base + (ticket % slots) as usize * INFLIGHT_SLOT as usize;
                // What an ordinary fetch brought after this flight ran.
                let later: Vec<(usize, usize)> = brought
                    .iter()
                    .filter(|(copy, from, to, after)| {
                        *after >= plan.sent_as
                            && Arc::ptr_eq(copy, &range.shadow)
                            && *from < hi
                            && *to > lo
                    })
                    .map(|&(_, from, to, _)| (from, to))
                    .collect();
                for (keep_lo, keep_hi) in crate::shadow::outside(lo, hi, later) {
                    let at = slot + (keep_lo - slot_from);
                    out.push((
                        Arc::clone(&range.shadow),
                        keep_lo,
                        keep_hi,
                        at,
                        plan.sent_as,
                    ));
                }
            }
        }
    }
    Some(out)
}

/// For a plan whose submission was waited for: the pieces to fetch (those
/// the compare flagged, every piece of a range not compared), each offset
/// span once since `seen` was cleared, as (range index, `lo`, `hi`, place
/// in the fetch buffer); and the buffer's bytes in all.
pub(super) fn back_pieces(
    plan: &CardPlan,
    differs: &[u32],
    seen: &mut HashSet<(usize, usize, usize)>,
) -> (Vec<(usize, usize, usize, u64)>, u64) {
    let mut out = Vec::new();
    let mut end = 0u64;
    for (index, range) in plan.ranges.iter().enumerate() {
        for piece in 0..range.span.pieces {
            let unchanged = range.compared && differs[(range.at + piece) as usize] == 0;
            if unchanged {
                continue;
            }
            let (lo, hi) = range.shadow.card_piece(&range.span, piece);
            if lo < hi && seen.insert((copy_key(&range.shadow), lo, hi)) {
                out.push((index, lo, hi, end));
                end += (hi - lo) as u64;
            }
        }
        CARD_STATS[2].fetch_add(u64::from(range.span.pieces), Relaxed);
    }
    (out, end)
}

/// The declared writes of landing flights, one entry per copy in the order
/// first met, each range once.
pub(super) fn gather_back<'a>(each: impl Iterator<Item = &'a [Declared]>) -> Vec<Declared> {
    let mut gathered: Vec<Declared> = Vec::new();
    for declared in each.flatten() {
        let (copy, spans) = declared;
        let Some(entry) = gathered
            .iter_mut()
            .find(|(known, _)| Arc::ptr_eq(known, copy))
        else {
            gathered.push(declared.clone());
            continue;
        };
        for span in spans {
            if !entry.1.contains(span) {
                entry.1.push(*span);
            }
        }
    }
    gathered
}

/// Adds what one flight still in the air may write to the line's ranges:
/// its declared ranges (by copy), its bottom-of-pipe writes (copy 0) and
/// the ranges it closed (by the copy they came from).
pub(super) fn add_in_air(
    back: &[Declared],
    backs: &[(usize, usize)],
    closed: impl Iterator<Item = (usize, usize, usize)>,
    ranges: &mut Vec<(usize, usize)>,
    copy_ranges: &mut Vec<(usize, usize, usize)>,
) {
    // Whole slices at a time, so each vector grows once per slice.
    for (copy, spans) in back {
        let id = copy_key(copy);
        ranges.extend_from_slice(spans);
        copy_ranges.extend(spans.iter().map(|&(lo, hi)| (id, lo, hi)));
    }
    ranges.extend_from_slice(backs);
    copy_ranges.extend(backs.iter().map(|&(lo, hi)| (0, lo, hi)));
    for (id, lo, hi) in closed {
        ranges.push((lo, hi));
        copy_ranges.push((id, lo, hi));
    }
}
