//! Counters and the diagnostics report of the staging code.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering::Relaxed;

/// Counter slots, numbered in declaration order. Runs that the code indexes
/// by offset (`Tally::KeptTableBuffer as usize + kind`) are declared
/// together: four kinds of kept view, six refused kinds
/// (`super::bind::refused_kind`) and three memory classes each for kept and
/// carried views (`super::bind::memory_class`).
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) enum Tally {
    KeptTableBuffer,
    KeptTableTexture,
    KeptPlacedBuffer,
    KeptPlacedTexture,
    KeptNull,
    /// No free staging slot: made at a list's own slot.
    NoFreeSlot,
    RefusedShaderTexture,
    RefusedShaderBuffer,
    RefusedUnorderedTexture,
    RefusedUnorderedBuffer,
    RefusedPlacedBuffer,
    RefusedPlacedTexture,
    /// The record has no view; a kept-by-address view found flagged at a use.
    NoView,
    FoundFlagged,
    /// Releases told; keys and owners cleared; views met while made.
    ReleasesTold,
    KeysCleared,
    MetWhileMade,
    /// Let go by the sweep: entry-table views; placed entry and by-address views.
    IdleTableViews,
    IdlePlacedViews,
    /// Per-frame views made at the title's write (slot carried); found and
    /// made at a bind; sets started.
    CarriedMade,
    AtBindFound,
    AtBindMade,
    SetsStarted,
    KeptInTransient,
    KeptInGraphics,
    KeptElsewhere,
    CarriedInTransient,
    CarriedInGraphics,
    CarriedElsewhere,
    /// What changes looked at, and changes outside all per-frame memory.
    LookedTable,
    LookedFramed,
    ChangesPastFrames,
    LookedPlaced,
    ClassesSearched,
    /// Placed entries: handed out, asked again, ended, found ended at a bind,
    /// and of the first two those for pieces of streamed buffers.
    EntriesGiven,
    EntriesAskedAgain,
    EntriesEnded,
    EntriesFoundEnded,
    EntriesOfPieces,
    /// Ended and queued: kept views, per-frame sets.
    EndedViews,
    EndedSets,
    /// Kept-by-address views a change flagged at its event.
    FlaggedByAddress,
    Total,
}

const _: () = assert!(Tally::Total as usize == 42 && Tally::LookedTable as usize == 29);

impl From<Tally> for usize {
    fn from(t: Tally) -> usize {
        t as usize
    }
}

#[cfg(feature = "diagnostics")]
static TALLIES: [AtomicU64; Tally::Total as usize] =
    [const { AtomicU64::new(0) }; Tally::Total as usize];

/// Adds one to counter `slot` (diagnostics builds only).
pub(super) fn tally(slot: impl Into<usize>) {
    tally_by(slot, 1);
}

/// Adds `n` to counter `slot` (diagnostics builds only).
#[cfg_attr(not(feature = "diagnostics"), expect(unused_variables))]
pub(super) fn tally_by(slot: impl Into<usize>, n: u64) {
    #[cfg(feature = "diagnostics")]
    TALLIES[slot.into()].fetch_add(n, Relaxed);
}

/// What `super::carry` did with a placed buffer view named whole in its
/// record.
#[derive(Clone, Copy)]
pub(crate) enum CarryOutcome {
    /// The record carries the bytes' position in the fed heap; no view is
    /// built.
    FedBytes,
    /// A real view is built instead, because the view is typed, is an
    /// unordered view, or its bytes are not entirely in the fed heap (they
    /// lie outside the graphics heap, or nothing is fed yet).
    Typed,
    AsUav,
    NotFed,
}

/// Counts of [`Way`]. Recording threads write tens of thousands of these
/// views a frame, so each thread counts locally and flushes to the totals
/// every [`carry_ways::FLUSH_EVERY`] adds (a report misses what threads still hold).
/// Counted only where a report is printed: diagnostics builds, or with the
/// card times on (`crate::cardzones::times`), as `crate::tablefill` does.
pub(crate) mod carry_ways {
    use std::cell::Cell;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering::Relaxed;

    use super::CarryOutcome;

    const CARRY_KINDS: usize = CarryOutcome::NotFed as usize + 1;
    static TOTALS: [AtomicU64; CARRY_KINDS] = [const { AtomicU64::new(0) }; CARRY_KINDS];

    struct Unflushed {
        counts: [Cell<u64>; CARRY_KINDS],
        since_flush: Cell<u32>,
    }

    thread_local! {
        static PENDING: Unflushed =
            const { Unflushed { counts: [const { Cell::new(0) }; CARRY_KINDS], since_flush: Cell::new(0) } };
    }

    /// Adds per thread before flushing to the totals.
    pub(crate) const FLUSH_EVERY: u32 = 256;

    pub(crate) fn add(way: CarryOutcome) {
        if !cfg!(feature = "diagnostics") && !crate::cardzones::times() {
            return;
        }
        PENDING.with(|p| {
            let slot = &p.counts[way as usize];
            slot.set(slot.get() + 1);
            let adds = p.since_flush.get() + 1;
            if adds < FLUSH_EVERY {
                p.since_flush.set(adds);
                return;
            }
            p.since_flush.set(0);
            for (total, pending) in TOTALS.iter().zip(&p.counts) {
                let held = pending.replace(0);
                if held > 0 {
                    total.fetch_add(held, Relaxed);
                }
            }
        });
    }

    /// Per-frame counts since the previous call with the same `last`.
    fn summary(last: &Mutex<[u64; CARRY_KINDS]>, frame_count: f64) -> String {
        let per_frame: [f64; CARRY_KINDS] = {
            let mut last = super::super::lock(last);
            std::array::from_fn(|k| {
                let total = TOTALS[k].load(Relaxed);
                let delta = total.wrapping_sub(last[k]);
                last[k] = total;
                delta as f64 / frame_count.max(1.0)
            })
        };
        let of = |way: CarryOutcome| per_frame[way as usize];
        format!(
            "{:.0} read fed-heap bytes in place (no view made); {:.0} typed, {:.0} unordered and {:.0} outside the \
             fed heap were made as views",
            of(CarryOutcome::FedBytes),
            of(CarryOutcome::Typed),
            of(CarryOutcome::AsUav),
            of(CarryOutcome::NotFed),
        )
    }

    /// The diagnostics report line.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn line(frame_count: f64) {
        static LAST: Mutex<[u64; CARRY_KINDS]> = Mutex::new([0; CARRY_KINDS]);
        tracing::debug!(
            "  placed buffer views written by the title, per frame: {}",
            summary(&LAST, frame_count)
        );
    }

    /// Part of the card-time report (`PEGASUS_CARD_TIMES`): counts since
    /// the previous report over its `frame_count` frames.
    pub(crate) fn report(frame_count: f64) {
        static LAST: Mutex<[u64; CARRY_KINDS]> = Mutex::new([0; CARRY_KINDS]);
        tracing::info!(
            "placed buffer views written by the title (PEGASUS_CARD_TIMES), per frame over {frame_count:.0} frames: {}",
            summary(&LAST, frame_count)
        );
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) use diag::line;

#[cfg(feature = "diagnostics")]
mod diag {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering::Relaxed;

    use super::super::bind::SHARDS;
    use super::super::entries::{EntryPages, NAMING, PLACED_TABLE, RANGED};
    use super::super::frames::{OPEN, SET_COUNTS, ThreadSet};
    use super::super::lists::ORDER;
    use super::super::ranges::RangeIndex;
    use super::super::region::region;
    use super::super::{IDLE_FRAMES, lock};
    use super::{TALLIES, Tally};
    use crate::descriptor::View;

    fn answering(table: &EntryPages) -> usize {
        table
            .pages()
            .map(|(_, page)| page.iter().filter(|e| e.key.load(Relaxed) != 0).count())
            .sum()
    }

    /// Writes the staging lines of the diagnostics report.
    pub(crate) fn line(frame_count: f64) {
        super::super::super::host::shifts_line(frame_count);
        super::super::super::shapes_line(frame_count);
        super::super::super::records_line(frame_count);
        let counts: Vec<u64> = TALLIES.iter().map(|c| c.swap(0, Relaxed)).collect();
        let rate = |slot: usize| counts[slot] as f64 / frame_count;
        let of = |t: Tally| rate(t as usize);
        static CHANGES_SEEN: AtomicU64 = AtomicU64::new(0);
        let told = super::super::changes::told_relaxed();
        let changes = told - CHANGES_SEEN.swap(told, Relaxed);
        let kept = answering(&super::super::entries::TABLE);
        let kept_named = answering(&PLACED_TABLE);
        let named = lock(&NAMING).as_ref().map_or(0, |n| n.by_record.len());
        tracing::debug!(
            "  placed entries (placed textures, mip handles, streamed-buffer pieces) per frame: {:.1} handed out, \
             {:.1} asked for again ({:.1} of both for pieces), {:.1} ended when their memory went, {:.1} binds found \
             theirs ended and went by the record's words; now {named} entries, {kept_named} holding a view",
            of(Tally::EntriesGiven),
            of(Tally::EntriesAskedAgain),
            of(Tally::EntriesOfPieces),
            of(Tally::EntriesEnded),
            of(Tally::EntriesFoundEnded),
        );
        kept_by_address_line();
        let ranged = lock(&RANGED).as_ref().map_or(0, RangeIndex::filed);
        let ranged_placed = lock(&super::super::bind::RANGED_PLACED)
            .as_ref()
            .map_or(0, RangeIndex::filed);
        let by_address: usize = SHARDS
            .iter()
            .map(|s| lock(s).as_ref().map_or(0, HashMap::len))
            .sum();
        let (handed, returned, slots) = region().map_or((0, 0, 0), |r| {
            (r.high_water.load(Relaxed), lock(&r.returned).len(), r.len)
        });
        let made = Tally::KeptTableBuffer as usize;
        let refused = Tally::RefusedShaderTexture as usize;
        let refused_all: u64 = counts[refused..refused + 6].iter().sum();
        tracing::debug!(
            "  staged views per frame: {:.0} kept views made (table buffer {:.0}, table texture {:.0}, placed buffer \
             {:.0}, placed texture {:.0}, title null views {:.0}); {:.0} at a list's own slot for want of a staging \
             slot; {:.0} refused (shader views of textures {:.0} / buffers {:.0}, unordered views of textures {:.0} / \
             buffers {:.0}, placed buffer {:.0}, placed texture {:.0}); {:.0} records with no view. {:.1} copy changes \
             and {:.1} resource releases told ({:.1} changes outside all per-frame memory; {:.1} size classes \
             searched; looked at {:.1} table views, {:.1} placed views and {:.1} per-frame views); {:.1} staged views \
             cleared and {:.1} kept-by-address views flagged at the event, {:.1} met while made, {:.1} found flagged \
             at a use. Let go: {:.1} table views and {:.1} placed views (idle {IDLE_FRAMES} frames or cleared). Now \
             {kept} table views ({ranged} with a range), {by_address} kept by address ({ranged_placed} with a range); \
             {handed} of {slots} staging slots handed out, {returned} returned",
            rate(made) + rate(made + 1) + rate(made + 2) + rate(made + 3) + of(Tally::KeptNull),
            rate(made),
            rate(made + 1),
            rate(made + 2),
            rate(made + 3),
            of(Tally::KeptNull),
            of(Tally::NoFreeSlot),
            refused_all as f64 / frame_count,
            rate(refused),
            rate(refused + 1),
            rate(refused + 2),
            rate(refused + 3),
            rate(refused + 4),
            rate(refused + 5),
            of(Tally::NoView),
            changes as f64 / frame_count,
            of(Tally::ReleasesTold),
            of(Tally::ChangesPastFrames),
            of(Tally::ClassesSearched),
            of(Tally::LookedTable),
            of(Tally::LookedPlaced),
            of(Tally::LookedFramed),
            of(Tally::KeysCleared),
            of(Tally::FlaggedByAddress),
            of(Tally::MetWhileMade),
            of(Tally::FoundFlagged),
            of(Tally::IdleTableViews),
            of(Tally::IdlePlacedViews),
        );
        let [open, _, sets_back, slots_back] = SET_COUNTS.each_ref().map(|n| n.load(Relaxed));
        let open_slots: usize = {
            let sets: Vec<Arc<ThreadSet>> = lock(&OPEN)
                .iter()
                .filter_map(std::sync::Weak::upgrade)
                .collect();
            sets.iter().map(|set| set.slot_count()).sum()
        };
        let carried = Tally::CarriedInTransient as usize;
        let placed = Tally::KeptInTransient as usize;
        tracing::debug!(
            "  per-frame views per frame (placed buffer views over the graphics heap, in a thread's set): {:.0} made \
             at the title's write with the slot carried (transient pool {:.0}, rest of the graphics heap {:.0}); \
             {:.0} made at a bind (no live slot carried) and {:.0} found again there; placed buffer views kept by \
             address by memory: transient pool {:.0}, rest of the graphics heap {:.0}, elsewhere {:.0}; {:.1} sets \
             started. Now {open} open sets holding {open_slots} slots; since start {sets_back} sets returned with \
             {slots_back} slots",
            of(Tally::CarriedMade),
            rate(carried),
            rate(carried + 1),
            of(Tally::AtBindMade),
            of(Tally::AtBindFound),
            rate(placed),
            rate(placed + 1),
            rate(placed + 2),
            of(Tally::SetsStarted),
        );
        let (waiting, live, oldest, newest) = {
            let order = lock(&ORDER);
            (
                order.ended.len(),
                order.live.len(),
                order.live.first().copied(),
                order.serial,
            )
        };
        let oldest = match oldest {
            Some(first) => format!("live since {} lists ago", newest - first),
            None => "none".to_owned(),
        };
        static SERIALS_SEEN: AtomicU64 = AtomicU64::new(0);
        let made_live = newest - SERIALS_SEEN.swap(newest, Relaxed);
        tracing::debug!(
            "  list order (staged views are reused only once no list that may name them is live) per frame: {:.0} \
             lists made live, {:.0} kept views and {:.1} per-frame sets ended; now {waiting} waiting, {live} lists \
             live, oldest {oldest}",
            made_live as f64 / frame_count,
            of(Tally::EndedViews),
            of(Tally::EndedSets),
        );
        super::carry_ways::line(frame_count);
    }

    /// The kept-by-address views by what they show and where; these are the
    /// ones a bind still has to look up by key.
    fn kept_by_address_line() {
        let mut kept_views: Vec<(bool, bool, Option<u64>, [bool; 3])> = Vec::new();
        for shard in &SHARDS {
            if let Some(map) = lock(shard).as_ref() {
                kept_views.extend(map.values().map(|k| {
                    let texture = super::super::super::host::is_texture_view(&k.view);
                    let is_uav = matches!(k.view, View::Placed(true, ..));
                    let copy = k
                        .resolved
                        .as_ref()
                        .map(|(copy, ..)| [copy.window(), copy.owned(), copy.fed()]);
                    (
                        texture,
                        is_uav,
                        k.range.map(|r| r.0),
                        copy.unwrap_or([false; 3]),
                    )
                }));
            }
        }
        let mut n = [0u32; 8];
        for &(texture, unordered, start, [in_window, owned, fed]) in &kept_views {
            let bits = [
                texture,
                unordered,
                start.is_some_and(|at| crate::shadow::extent(at).is_some()),
                start.is_some_and(|at| crate::pieces::holds(at, 1)),
                in_window,
                owned,
                fed,
                !(in_window || owned || fed) && !texture,
            ];
            for (count, bit) in n.iter_mut().zip(bits) {
                *count += u32::from(bit);
            }
        }
        let [
            texture_count,
            unordered,
            in_buffer,
            in_pieces,
            in_window,
            owned,
            fed,
            unresolved,
        ] = n;
        tracing::debug!(
            "  kept by address now (each looked up by key at a bind): {} total, {texture_count} textures, {unordered} \
             unordered; {in_buffer} start inside a registered title buffer, {in_pieces} inside the streamed pieces' \
             range; by host copy: {in_window} memory windows outside buffers, {owned} GPU-owned buffers, {fed} fed \
             heap, {unresolved} buffers with another copy or none",
            kept_views.len()
        );
    }
}
