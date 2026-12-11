//! The texture events' per-frame counts and their report lines.
//!
//! Counts are slots of one flat array of atomics, kept in diagnostics
//! builds only (other builds compile `add` to nothing). Groups of related
//! counts (by event kind, by reader, by what a slot showed) take several
//! consecutive slots: a group's name is its first slot and members are
//! reached by adding their index.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Lays the counts out one after another: `NAME` or `NAME * width`.
macro_rules! lay_out {
    (@next $at:expr ;) => {
        /// Slots in all.
        pub(in crate::texevents) const COUNTS: usize = $at;
    };
    (@next $at:expr ; $name:ident * $width:literal $(, $($rest:tt)*)?) => {
        pub(in crate::texevents) const $name: usize = $at;
        lay_out!(@next $at + $width ; $($($rest)*)?);
    };
    (@next $at:expr ; $name:ident $(, $($rest:tt)*)?) => {
        pub(in crate::texevents) const $name: usize = $at;
        lay_out!(@next $at + 1 ; $($($rest)*)?);
    };
    ($($all:tt)*) => {
        lay_out!(@next 0 ; $($all)*);
    };
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod slot {
    lay_out!(
        // Placed-view events by how they found the registry (new address,
        // other levels, another texture, the same again).
        PLACED_BY_KIND * 4,
        // Views left to a texture object at their address: one the host
        // writes, one the title created.
        LEFT_TO_HOST_TARGET,
        LEFT_TO_TITLE_OBJECT,
        UNKNOWN_LAYOUT,
        HOST_REFUSED,
        THREAD_READ_BYTES,
        DRAIN_READ_BYTES,
        DRAIN_READS,
        // Reads of an entry with bytes of its shown levels absent.
        PARTIAL_READS,
        PARTIAL_BYTES,
        DETILE_FAILED,
        DRAINS_TAKEN,
        SUBRESOURCE_COPIES,
        MISS_OTHER_DESC,
        MISS_NO_ENTRY,
        LEVEL_CLAMPED,
        EVENTS_OVERLAPPING,
        SELF_WRITES,
        CHUNK_RELEASES,
        PAGER_UNMAPS,
        ENTRIES_GONE,
        GONE_REACHING_IN,
        UPLOADS_DROPPED,
        SLOTS_NULLED,
        CHECK_HASHED,
        EVENT_MICROS,
        DRAIN_MICROS,
        CHECK_MICROS,
        ADDRESS_ZERO,
        // Records of a mip handle with no texture yet; handle releases.
        HANDLE_UNFILLED,
        HANDLES_RELEASED,
        VIDEO_SETS,
        VIDEO_REPEAT_SET,
        VIDEO_PLANES_FED,
        // Pairs: textures placed views show, the title's own objects.
        VIDEO_FED * 2,
        VIDEO_FED_BYTES * 2,
        VIDEO_SKIPPED * 2,
        VIDEO_NOWHERE,
        VIDEO_IDLE_NO_PLANES,
        VIDEO_IDLE_STOPPED,
        VIDEO_IDLE_BAD_SET,
        FED_USES,
        VIDEO_MICROS,
        VIDEO_CHECKS,
        VIDEO_DRIFT,
        // By `crate::resource::MadeBy`: title-filled objects created,
        // host copies made and filled.
        OBJECTS_BORN * 4,
        OBJECT_COPIES_FILLED * 4,
        MAKE_FED * 2,
        MAKE_FED_BYTES * 2,
        MAKE_SKIPPED * 2,
        MAKE_HOST_OWNED,
        UNMAPS_ALL,
        UNMAPS_READ_LOCK,
        // Unmaps with no lock mode: of title-filled textures, of host ones.
        UNMAPS_MODELESS * 2,
        UNMAPS_STILL_OPEN,
        UNMAPS_HOST_OWNED,
        UNMAPS_NOT_FOLLOWED,
        UNMAPS_WRITING,
        UNMAPS_NO_COPY,
        UNMAP_FED * 2,
        UNMAP_FED_BYTES * 2,
        UNMAP_SKIPPED * 2,
        OBJECT_CHECKS,
        OBJECT_DRIFT,
        CHECK_SKIP_MAPPED,
        CHECK_SKIP_BUDGET,
        UNMAPS_PAST_KEPT,
        FED_MISSED,
        // Mip handles' textures: queued behind the entry, made the entry
        // by their drain, passed over, makings judged while one waited.
        HANDLE_QUEUED_BEHIND,
        HANDLE_PROMOTED,
        HANDLE_SKIPPED,
        HANDLE_JUDGED_OLD,
        VOLUME_RESIDENCY,
        LOCK_FED * 2,
        LOCK_FED_BYTES * 2,
        LOCK_SKIPPED * 2,
        LOCK_NO_COPY,
        LOCK_EXCLUDED_KIND,
        LOCK_AFTER_HOST_COPY,
        LOCK_AFTER_GPU_WRITE,
        // By what the slot showed (six classes).
        SLOT_MADE_FROM * 6,
        MADE_EARLY * 6,
        MADE_EARLY_IDLE * 6,
        HOLD_RENEWED,
        HOLD_FLIPS,
        HOLD_SUBMISSIONS,
        HOLD_FRAMES,
        // Six reasons a hold was given up.
        HOLD_ABANDONED * 6,
        HOLD_BINDS,
        FLIP_MICROS,
        // By reader: the texture thread, a drain, a host copy, the check.
        UNREADABLE_BY * 4,
        READ_DISCARDED,
        THREAD_MICROS,
        DRAIN_READ_MICROS,
        LINGER_STARTED,
        // Lingering slots made from a record: at once, held.
        LINGER_REMADE * 2,
        LINGER_STAYED,
        FREED_WHILE_SHOWING,
        FREED_WHILE_HELD,
        FREED_KEEPS,
        FREED_TWICE,
        FREED_RETURNED,
        KEEP_SUBMISSIONS,
        KEEP_FRAMES,
        FREED_WRITTEN_OVER,
        KEEP_BINDS,
        NULLED_LIVE_HANDLE,
    );
}
pub(super) use slot::*;

static PER_FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Adds `n` to count `which` (diagnostics builds; nothing otherwise).
#[inline]
pub(super) fn add(which: usize, n: u64) {
    if cfg!(feature = "diagnostics") {
        PER_FRAME[which].fetch_add(n, Relaxed);
    }
}

/// The counts since the last report, zeroed.
#[cfg(feature = "diagnostics")]
fn take_counts() -> [u64; COUNTS] {
    std::array::from_fn(|i| PER_FRAME[i].swap(0, Relaxed))
}

/// `Host::texture_send` nulled a slot that showed a released texture.
pub(crate) fn count_slot_nulled() {
    add(SLOTS_NULLED, 1);
}

/// Diagnostics: a slot made null at the end of its linger has a record
/// naming `view`; counted when that is a view of a mip handle the registry
/// still has a texture of its description for. Expected never: a making
/// notes its slot under the handle's texture while it judges
/// (`super::hold`), so a slot can only linger after the handle's release,
/// and a released handle index returns under a new generation.
#[cfg(feature = "diagnostics")]
pub(crate) fn nulled_naming(view: Option<&crate::descriptor::View>) {
    let Some(crate::descriptor::View::Placed(false, _, words)) = view else {
        return;
    };
    if crate::mips::is_handle(super::registry::address(words))
        && super::registry::peek_ready(view.unwrap()).is_some()
    {
        add(NULLED_LIVE_HANDLE, 1);
    }
}

/// Diagnostics: drains by how many frames after their event they came (0,
/// 1, 2, 3-4, 5-8, more), for an entry's first copy and for later ones; the
/// most frames since the last line; stage binds that picked a registry
/// texture whose copy was queued (first copy, later), and all such picks.
#[cfg(feature = "diagnostics")]
mod waits {
    use super::*;

    static BY_AGE: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
    static OLDEST: AtomicU64 = AtomicU64::new(0);
    static BIND_PICKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    fn age_bucket(frames: u64) -> usize {
        match frames {
            0 | 1 | 2 => frames as usize,
            3 | 4 => 3,
            5 | 6 | 7 | 8 => 4,
            _ => 5,
        }
    }

    /// A copy drained `frames` after its event; `refill`: the entry had
    /// been drained before.
    pub(in super::super) fn waited(frames: u64, refill: bool) {
        BY_AGE[usize::from(refill)][age_bucket(frames)].fetch_add(1, Relaxed);
        OLDEST.fetch_max(frames, Relaxed);
    }

    /// A stage bind picked a registry texture: `pending` copies queued,
    /// `ready` whether it was drained before.
    pub(in super::super) fn pick(pending: u32, ready: bool) {
        BIND_PICKS[2].fetch_add(1, Relaxed);
        if pending > 0 {
            BIND_PICKS[usize::from(ready)].fetch_add(1, Relaxed);
        }
    }

    pub(super) fn report(span: f64) {
        let ages = BY_AGE
            .each_ref()
            .map(|row| row.each_ref().map(|n| n.swap(0, Relaxed) as f64 / span));
        let oldest = OLDEST.swap(0, Relaxed);
        let [first, later, all] = BIND_PICKS
            .each_ref()
            .map(|n| n.swap(0, Relaxed) as f64 / span);
        let row = |r: &[f64; 6]| {
            r.iter()
                .map(|v| format!("{v:.1}"))
                .collect::<Vec<_>>()
                .join("/")
        };
        tracing::debug!(
            "  texture events, copies a frame by frames from event to drain (0/1/2/3-4/5-8/more): first copies {}, \
             refills {}; oldest {oldest} frames; stage binds picking a registry texture {all:.1}, with its copy still \
             queued: first copy {first:.1}, refill {later:.1}",
            row(&ages[0]),
            row(&ages[1]),
        );
    }
}
#[cfg(feature = "diagnostics")]
pub(super) use waits::{pick, waited};

/// The frame's report lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(span: f64) {
    super::mips::report(span);
    waits::report(span);
    crate::texlevels::report(span);
    let counts = take_counts();
    let rate = |i: usize| counts[i] as f64 / span;
    let megabytes = |i: usize| counts[i] as f64 / 1e6 / span;
    let ms = |i: usize| counts[i] as f64 / 1e3 / span;
    let row = |first: usize, n: usize| {
        (first..first + n)
            .map(|i| format!("{:.1}", rate(i)))
            .collect::<Vec<_>>()
            .join("/")
    };
    report_placements(&rate, &megabytes, &ms);
    report_holds(&counts, &rate, &ms, &row);
    report_handles_and_lingers(&rate);
    report_freed(&counts, &rate);
    report_releases(&rate);
    report_video(&rate, &megabytes, &ms);
    report_objects(&rate, &megabytes, &row);
    if super::hash_checks_on() {
        report_check(&rate, &megabytes, &ms);
    }
    super::doubts::doubts_report();
}

#[cfg(feature = "diagnostics")]
fn report_placements(
    rate: &dyn Fn(usize) -> f64,
    megabytes: &dyn Fn(usize) -> f64,
    ms: &dyn Fn(usize) -> f64,
) {
    use super::registry::{AGAIN, LEVELS, NEW, OTHER};
    tracing::debug!(
        "  texture events a frame, placed views: {:.1} at a new address, {:.1} the same address at other levels, \
         {:.1} another texture there, {:.1} the same texture again; detiled {:.2} MB on the texture thread in {:.2} \
         ms and {:.2} MB at drains in {:.2} ms ({:.1} uploads a drain got to first or that were over the bound); \
         {:.2} reads discarded (memory released meanwhile); {:.2} ms inside the events; left to the object at their \
         address: {:.1} host-written textures, {:.1} title objects; {:.2} with no console layout, {:.2} host textures \
         refused, {:.2} not detiled; reads with pieces absent by the texture thread {:.2}, a drain {:.2}, an object \
         copy {:.2}, the check {:.2}; entries read with shown levels absent {:.2} ({:.3} MB, zeros until a later \
         event, followed below); views of address 0 (a mip slot before its first levels, slot null) {:.2}",
        rate(PLACED_BY_KIND + NEW),
        rate(PLACED_BY_KIND + LEVELS),
        rate(PLACED_BY_KIND + OTHER),
        rate(PLACED_BY_KIND + AGAIN),
        megabytes(THREAD_READ_BYTES),
        ms(THREAD_MICROS),
        megabytes(DRAIN_READ_BYTES),
        ms(DRAIN_READ_MICROS),
        rate(DRAIN_READS),
        rate(READ_DISCARDED),
        ms(EVENT_MICROS),
        rate(LEFT_TO_HOST_TARGET),
        rate(LEFT_TO_TITLE_OBJECT),
        rate(UNKNOWN_LAYOUT),
        rate(HOST_REFUSED),
        rate(DETILE_FAILED),
        rate(UNREADABLE_BY),
        rate(UNREADABLE_BY + 1),
        rate(UNREADABLE_BY + 2),
        rate(UNREADABLE_BY + 3),
        rate(PARTIAL_READS),
        megabytes(PARTIAL_BYTES),
        rate(ADDRESS_ZERO),
    );
    tracing::debug!(
        "  texture events a frame: {:.2} drains ({:.1} subresource copies, {:.2} ms); records made without a host \
         texture: {:.1} of another description, {:.1} with no entry (0 when settled), {:.1} mip handles not filled \
         yet (null by design); {:.1} views of another first level clamped to the held levels; {:.2} events in memory \
         another entry holds, {:.2} of our own writes inside an entry (both followed below)",
        rate(DRAINS_TAKEN),
        rate(SUBRESOURCE_COPIES),
        ms(DRAIN_MICROS),
        rate(MISS_OTHER_DESC),
        rate(MISS_NO_ENTRY),
        rate(HANDLE_UNFILLED),
        rate(LEVEL_CLAMPED),
        rate(EVENTS_OVERLAPPING),
        rate(SELF_WRITES),
    );
}

#[cfg(feature = "diagnostics")]
fn report_holds(
    counts: &[u64; COUNTS],
    rate: &dyn Fn(usize) -> f64,
    ms: &dyn Fn(usize) -> f64,
    row: &dyn Fn(usize, usize) -> String,
) {
    use super::slots::{
        GAVE_UP_NO_TEXTURE, GAVE_UP_NOT_MADE, GAVE_UP_NOTHING, GAVE_UP_OTHER, GAVE_UP_OTHER_VIEW,
        GAVE_UP_REVERTED, SHOWED,
    };
    let flips = counts[HOLD_FLIPS].max(1) as f64;
    let (most_submissions, most_frames, holding) = super::slots::hold_summary();
    tracing::debug!(
        "  texture events a frame, slots made from a registry record, by what the slot showed (same texture/nothing/\
         a copied record/another texture/the same one in place, other levels or reloaded/the same one moved to a \
         fresh range): {}; of those and of holds begun, written while a list that may run before the new copy was \
         unfinished (no holds would mean exposure; the last two are held): {}; written with the copy unsent and the \
         card idle: {}; holds renewed for a newer texture {:.2}; flips {:.1} after {:.1} submissions (most \
         {most_submissions}) and {:.2} frames (most {most_frames}) on average; binds finding their slot held {:.1}; \
         holds given up: slot made null {:.2}, record copied or another texture {:.2}, a view not the registry's \
         {:.2}, texture left the registry {:.2}, record written back to the shown view {:.2}, nothing made at the \
         drain {:.2} (expected 0); {holding} held now; {:.3} ms of the drain's flips",
        row(SLOT_MADE_FROM, SHOWED),
        row(MADE_EARLY, SHOWED),
        row(MADE_EARLY_IDLE, SHOWED),
        rate(HOLD_RENEWED),
        rate(HOLD_FLIPS),
        counts[HOLD_SUBMISSIONS] as f64 / flips,
        counts[HOLD_FRAMES] as f64 / flips,
        rate(HOLD_BINDS),
        rate(HOLD_ABANDONED + GAVE_UP_NOTHING),
        rate(HOLD_ABANDONED + GAVE_UP_OTHER),
        rate(HOLD_ABANDONED + GAVE_UP_OTHER_VIEW),
        rate(HOLD_ABANDONED + GAVE_UP_NO_TEXTURE),
        rate(HOLD_ABANDONED + GAVE_UP_REVERTED),
        rate(HOLD_ABANDONED + GAVE_UP_NOT_MADE),
        ms(FLIP_MICROS),
    );
}

#[cfg(feature = "diagnostics")]
fn report_handles_and_lingers(rate: &dyn Fn(usize) -> f64) {
    let waiting = super::registry::handles_waiting();
    tracing::debug!(
        "  texture events a frame, mip handle textures exchanged before a drain sent them (queued behind the entry, \
         which makings keep showing) {:.2}: promoted by their drain {:.2}, passed over for a newer one {:.2}; \
         makings judged on the entry while one waited {:.2}; {waiting} waiting now; volume views judged one texture \
         at two residencies {:.2}",
        rate(HANDLE_QUEUED_BEHIND),
        rate(HANDLE_PROMOTED),
        rate(HANDLE_SKIPPED),
        rate(HANDLE_JUDGED_OLD),
        rate(VOLUME_RESIDENCY),
    );
    tracing::debug!(
        "  texture events a frame, slots showing a texture whose memory was released (the console's slot names it \
         until rewritten): kept at the drain {:.2}; made from a record with a texture at once (another texture) \
         {:.2}, held until the new copy runs first (the same texture) {:.2}; left on it by a record with no texture \
         yet {:.2}; nulled once its lists finished and two frames passed {:.2}, of them naming a mip handle the \
         registry has a texture for {:.2} (expected 0); {} showing one now",
        rate(LINGER_STARTED),
        rate(LINGER_REMADE),
        rate(LINGER_REMADE + 1),
        rate(LINGER_STAYED),
        rate(SLOTS_NULLED),
        rate(NULLED_LIVE_HANDLE),
        super::slots::lingering_now(),
    );
}

#[cfg(feature = "diagnostics")]
fn report_freed(counts: &[u64; COUNTS], rate: &dyn Fn(usize) -> f64) {
    let returned = counts[FREED_RETURNED].max(1) as f64;
    let (most_submissions, most_frames, held_now) = super::slots::freed_summary();
    tracing::debug!(
        "  texture events a frame, view slots freed by the title while showing a registry or released texture (no \
         longer shown from there: the next record is another view's) {:.2}; freed while held for a record {:.2}; \
         freed slots kept on what they showed until the pool has them back: begun {:.2}, freed twice {:.2} \
         (expected 0), ended null as the slot went back {:.2} after {:.1} submissions (most {most_submissions}) and \
         {:.2} frames (most {most_frames}) on average; ended by a view written there {:.2} (expected 0); binds \
         finding a slot so kept {:.2}; {held_now} kept now",
        rate(FREED_WHILE_SHOWING),
        rate(FREED_WHILE_HELD),
        rate(FREED_KEEPS),
        rate(FREED_TWICE),
        rate(FREED_RETURNED),
        counts[KEEP_SUBMISSIONS] as f64 / returned,
        counts[KEEP_FRAMES] as f64 / returned,
        rate(FREED_WRITTEN_OVER),
        rate(KEEP_BINDS),
    );
}

#[cfg(feature = "diagnostics")]
fn report_releases(rate: &dyn Fn(usize) -> f64) {
    let (entries, slots) = super::registry::registry_size();
    let (uploads, upload_mb) = super::upload::queue_size();
    tracing::debug!(
        "  texture events a frame, releases: {:.1} chunks, {:.1} pager unmaps, {:.1} mip handles; entries removed \
         {:.2}, entries from before a released range reaching into it {:.2}, queued uploads dropped {:.2}, slots \
         nulled {:.2}; now {entries} entries (handles included), {slots} slots showing them, {uploads} uploads \
         waiting ({upload_mb:.1} MB); {}",
        rate(CHUNK_RELEASES),
        rate(PAGER_UNMAPS),
        rate(HANDLES_RELEASED),
        rate(ENTRIES_GONE),
        rate(GONE_REACHING_IN),
        rate(UPLOADS_DROPPED),
        rate(SLOTS_NULLED),
        super::hosted::hosted_summary(),
    );
}

#[cfg(feature = "diagnostics")]
fn report_video(
    rate: &dyn Fn(usize) -> f64,
    megabytes: &dyn Fn(usize) -> f64,
    ms: &dyn Fn(usize) -> f64,
) {
    tracing::debug!(
        "  texture events a frame, video planes (tex_bink_writeback_frame_planes): {:.2} write-backs, {:.2} of the \
         player's last set again; {:.2} planes uploaded, into placed views' textures {:.2} ({:.2} MB) and the \
         title's objects {:.2} ({:.2} MB), {:.2} ms in write-backs; {:.2} planes with no texture at their address \
         (expected 0); textures at a plane not uploaded (no host copy yet, no layout, host-written): placed views' \
         {:.2}, the title's {:.2}; write-backs that did nothing: no plane textures (player+408) {:.2}, not playing \
         (player+452) {:.2}, set index out of range {:.2}",
        rate(VIDEO_SETS),
        rate(VIDEO_REPEAT_SET),
        rate(VIDEO_PLANES_FED),
        rate(VIDEO_FED),
        megabytes(VIDEO_FED_BYTES),
        rate(VIDEO_FED + 1),
        megabytes(VIDEO_FED_BYTES + 1),
        ms(VIDEO_MICROS),
        rate(VIDEO_NOWHERE),
        rate(VIDEO_SKIPPED),
        rate(VIDEO_SKIPPED + 1),
        rate(VIDEO_IDLE_NO_PLANES),
        rate(VIDEO_IDLE_STOPPED),
        rate(VIDEO_IDLE_BAD_SET),
    );
}

#[cfg(feature = "diagnostics")]
fn report_objects(
    rate: &dyn Fn(usize) -> f64,
    megabytes: &dyn Fn(usize) -> f64,
    row: &dyn Fn(usize, usize) -> String,
) {
    let lock_writes = rate(UNMAPS_WRITING) + rate(UNMAPS_HOST_OWNED) + rate(UNMAPS_NOT_FOLLOWED);
    tracing::debug!(
        "  texture events a frame, texture objects the title fills (at an address/committed/in a heap/placed views \
         over an object): created {}; host copies made and filled from memory {} (title objects {:.2}, {:.2} MB; \
         placed views {:.2}, {:.2} MB; unfilled: title {:.2}, placed {:.2}; host-written {:.2}); unmaps {:.2}: read \
         locks {:.2}, no lock mode (not via tex_unlock) on title-filled textures {:.2} (taken as writes) and on \
         host ones {:.2} (expected 0), not the last open map {:.2}; last unmaps after a writing lock {lock_writes:.2} \
         (older maps kept open {:.2}): of host-owned textures {:.2} (uploaded into their own copy {:.2}, {:.2} MB; \
         no copy yet {:.2}; skipped for no layout or upload memory {:.2}, depth or multisampled {:.2}; after a host \
         copy {:.2}, after a list wrote it {:.2}: a GPU writer's bytes the lock left alone are replaced), not \
         following events {:.2}, uploaded {:.2} into title objects ({:.2} MB) and {:.2} into placed views' \
         textures ({:.2} MB), no host copy {:.2}; textures there not uploaded: title {:.2}, placed {:.2}; uses of a \
         fed texture {:.1}; events a fed texture missed {:.2} (expected 0)",
        row(OBJECTS_BORN, 4),
        row(OBJECT_COPIES_FILLED, 4),
        rate(MAKE_FED + 1),
        megabytes(MAKE_FED_BYTES + 1),
        rate(MAKE_FED),
        megabytes(MAKE_FED_BYTES),
        rate(MAKE_SKIPPED + 1),
        rate(MAKE_SKIPPED),
        rate(MAKE_HOST_OWNED),
        rate(UNMAPS_ALL),
        rate(UNMAPS_READ_LOCK),
        rate(UNMAPS_MODELESS),
        rate(UNMAPS_MODELESS + 1),
        rate(UNMAPS_STILL_OPEN),
        rate(UNMAPS_PAST_KEPT),
        rate(UNMAPS_HOST_OWNED),
        rate(LOCK_FED + 1),
        megabytes(LOCK_FED_BYTES + 1),
        rate(LOCK_NO_COPY),
        rate(LOCK_SKIPPED + 1),
        rate(LOCK_EXCLUDED_KIND),
        rate(LOCK_AFTER_HOST_COPY),
        rate(LOCK_AFTER_GPU_WRITE),
        rate(UNMAPS_NOT_FOLLOWED),
        rate(UNMAP_FED + 1),
        megabytes(UNMAP_FED_BYTES + 1),
        rate(UNMAP_FED),
        megabytes(UNMAP_FED_BYTES),
        rate(UNMAPS_NO_COPY),
        rate(UNMAP_SKIPPED + 1),
        rate(UNMAP_SKIPPED),
        rate(FED_USES),
        rate(FED_MISSED),
    );
}

#[cfg(feature = "diagnostics")]
fn report_check(
    rate: &dyn Fn(usize) -> f64,
    megabytes: &dyn Fn(usize) -> f64,
    ms: &dyn Fn(usize) -> f64,
) {
    let (video_ever, object_ever) = super::objects::changed_since_start();
    tracing::debug!(
        "  texture events checked a frame: {:.1} MB hashed again in {:.2} ms (the check's own cost); video planes \
         checked at a use {:.2}, changed after their event {:.2} (expected 0; {video_ever} since the start, first 16 \
         named); other objects checked {:.2}, changed after their event {:.2} (expected 0; {object_ever} since the \
         start, first 16 named); skipped with a map open {:.2}, over the frame's bytes {:.2}",
        megabytes(CHECK_HASHED),
        ms(CHECK_MICROS),
        rate(VIDEO_CHECKS),
        rate(VIDEO_DRIFT),
        rate(OBJECT_CHECKS),
        rate(OBJECT_DRIFT),
        rate(CHECK_SKIP_MAPPED),
        rate(CHECK_SKIP_BUDGET),
    );
}
