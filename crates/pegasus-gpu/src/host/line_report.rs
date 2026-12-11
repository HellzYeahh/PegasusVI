//! The line of flights' part of the frame-rate report: every counter the
//! line, the lander, the relay and (in diagnostics builds) the planning
//! of card-order work keep, read and reset to zero, and said per frame.
//!
//! Nothing parses these texts (the bench tools read other lines), so they
//! are free to say things in their own way; the counters they take, the
//! order they are taken in and the arithmetic are what matter.

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "diagnostics")]
use super::SWEEP_SETTLE_MS;
#[cfg(feature = "diagnostics")]
use super::card_order::{CARD_ORDER, RECHECK};
use super::card_plan::inflight_fetch;
#[cfg(feature = "diagnostics")]
use super::line::{
    FILL_LATE, FIRST_BLOCKED, READ_SETTLES, copies_on_card, fills_on_card, refreshes_on_card,
};
use super::line::{
    INFLIGHT_STATS, LATE_STATS, LATE_WAITED, RELAY_STATS, WHY_FENCE, WHY_MOST, WHY_READ, WHY_RUN,
    WHY_STALE, WHY_SYNC, WHY_VALUE, sending_ahead,
};
use super::relay::LAND_STATS;
#[cfg(feature = "diagnostics")]
use super::steps::WIDE_REFRESH;

/// Constant views of tables in the fed graphics heap that are read where
/// they lie, in the heap view, since the last report (`crate::draw`,
/// `table_constants`).
pub(crate) static CONSTANTS_IN_PLACE: AtomicU64 = AtomicU64::new(0);

/// Constant views whose bytes sit in a buffer in the card's memory, since
/// the last report (`crate::draw`: `table_constants`, `root_view`,
/// `piece_constants`). By index:
/// - 0..=2: tables' views of bytes flights write, bound in place / copied
///   because they do not start on 256 bytes / copied for the view's size;
/// - 3..=5: the same three for memory the GPU owns;
/// - 6: root views of GPU-owned memory off 256 bytes, copied;
/// - 7, 8: tables' views off 256 bytes whose title address is on 256 bytes,
///   and those that fall inside a piece (`crate::pieces`);
/// - 9: of those inside a piece, the ones filled on the CPU from the
///   piece's system copy (no copy, so in neither copied count);
/// - 10, 11: those still copied on the card: of a piece a program was
///   declared to write, and for want of scratch memory.
pub(crate) static CARD_CONSTANTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// Takes counters for one report: each is read and set back to zero.
struct Take {
    frames: f64,
}

impl Take {
    /// The counts as they were, in index order.
    fn counts<const N: usize>(&self, counters: &[AtomicU64; N]) -> [u64; N] {
        std::array::from_fn(|at| counters[at].swap(0, Ordering::Relaxed))
    }

    /// The counts, each divided by `unit` and then by the frames counted.
    fn per_frame<const N: usize>(&self, counters: &[AtomicU64; N], unit: f64) -> [f64; N] {
        self.counts(counters).map(|count| self.scaled(count, unit))
    }

    /// `count` divided by `unit`, then by the frames since the last report.
    fn scaled(&self, count: u64, unit: f64) -> f64 {
        count as f64 / unit / self.frames
    }
}

/// Says what the line of flights did per frame over the last `frames`
/// frames, and resets its counters. Nothing when nothing is sent ahead
/// ([`sending_ahead`]).
pub(super) fn late_line(frames: f64) {
    if !sending_ahead() {
        return;
    }
    let take = Take { frames };
    say_settles(&take);
    say_landing(&take);
    say_waits(&take);
    #[cfg(feature = "diagnostics")]
    diagnostics::say(&take);
    say_relay(&take);
    say_merged(&take);
}

/// How often submissions went ahead of the card, and how often (and why)
/// the line had to be settled first.
fn say_settles(take: &Take) {
    let per = take.per_frame(&LATE_STATS, 1.0);
    let waited_ms = per[12] / 1000.0;
    tracing::debug!(
        "line of flights, a frame: {:.1} submissions went ahead of the card; {:.1} settles, \
         {waited_ms:.1} ms of them spent waiting on the card. Settles by cause: synchronous \
         submission or present {:.1}, memory value awaited {:.1}, title memory changed beneath \
         shader writes {:.1}, title memory read {:.1} (of it: buffer copy {:.1}, upload fill \
         {:.1}, other copy {:.1}), a step of the layer's {:.1}, too many lists flying {:.1}, \
         fence wait that blocks {:.1}. Memory values met by a flight's end-of-pipe write {:.1}; \
         fence signals queued behind flights {:.1}",
        per[0],
        per[1],
        per[WHY_SYNC],
        per[WHY_VALUE],
        per[WHY_STALE],
        per[WHY_READ],
        per[15],
        per[16],
        per[17],
        per[WHY_RUN],
        per[WHY_MOST],
        per[WHY_FENCE],
        per[13],
        per[14],
    );
}

/// The lander's backlog, and the waits to look at what queues hold.
fn say_landing(take: &Take) {
    let [most_waiting, longest_us] = take.counts(&LAND_STATS);
    let longest_ms = longest_us as f64 / 1000.0;
    let held = crate::queue::pass_waits().map(|us| us as f64 / 1000.0 / take.frames);
    tracing::debug!(
        "lander: up to {most_waiting} landed lists queued for a reset at one time, at worst \
         {longest_ms:.2} ms between landing and reset. Time a frame spent waiting to look at \
         queued work: title queue calls {:.2} ms, title presents {:.2}, fence signals {:.2}, \
         the landing helper thread {:.2}, the memory-value watcher {:.2}",
        held[0],
        held[1],
        held[2],
        held[3],
        held[4],
    );
}

/// The card waits inside settles, split by what caused the settle.
fn say_waits(take: &Take) {
    let ms = take.per_frame(&LATE_WAITED, 1000.0);
    tracing::debug!(
        "card waits within settles, ms a frame, by cause: synchronous submission or present \
         {:.1}, memory value awaited {:.1}, title memory changed beneath shader writes {:.1}, \
         title memory read {:.1}, a step of the layer's {:.1}, too many lists flying {:.1}, \
         fence wait that blocks {:.1}",
        ms[WHY_SYNC],
        ms[WHY_VALUE],
        ms[WHY_STALE],
        ms[WHY_READ],
        ms[WHY_RUN],
        ms[WHY_MOST],
        ms[WHY_FENCE],
    );
}

/// What the relay thread landed and how long it waited; with fetches
/// inside flights, how those went.
fn say_relay(take: &Take) {
    let relay = take.per_frame(&RELAY_STATS, 1.0);
    tracing::debug!(
        "relay thread, a frame: landed {:.1} flights over {:.1} landings next to the \
         submitting thread; idle on the card {:.1} ms with nothing to land, {:.1} ms on \
         fetches of card copies' pieces; {:.1} ms busy landing (the frame line's \"copying \
         back\" figure; the settles above are other threads waiting on it)",
        relay[1],
        relay[0],
        relay[2] / 1000.0,
        relay[3] / 1000.0,
        relay[4] / 1000.0,
    );
    if inflight_fetch() {
        let fetched = take.per_frame(&INFLIGHT_STATS, 1.0);
        tracing::debug!(
            "pieces of card copies fetched within their own flight, a frame: {:.1} pieces \
             ({:.2} MB) merged without a fetch of their own; {:.1} landings had to fetch after \
             the flight (the relay wait above), {:.1} because the flight's pieces did not fit \
             the slots",
            fetched[0],
            fetched[1] / (1 << 20) as f64,
            fetched[3],
            fetched[2],
        );
    }
}

/// Title bytes merged in under the flights' shader writes.
fn say_merged(take: &Take) {
    let [looked, differed, merged] = crate::shadow::merge_counts();
    let pages = take.scaled(looked, 1.0);
    let runs = take.scaled(differed, 1.0);
    let mib = take.scaled(merged, 1.0) / (1 << 20) as f64;
    tracing::debug!(
        "merged into title memory under flights' shader writes, a frame: {pages:.0} pages \
         examined, {runs:.0} runs that differed, {mib:.2} MB"
    );
}

#[cfg(feature = "diagnostics")]
mod diagnostics {
    //! The diagnostics build's part of the report, in the order the
    //! counters are taken.

    use std::sync::atomic::Ordering;

    use super::*;

    /// Units for [`Take::scaled`]: a plain count, microseconds as ms, bytes
    /// as MB.
    const EACH: f64 = 1.0;
    const MS: f64 = 1e3;
    const MB: f64 = 1e6;

    pub(super) fn say(take: &Take) {
        let settles = read_settles(take);
        fills(take);
        constants(take);
        spread(take);
        snapshots(take);
        kernel_reads(take);
        card_order(take);
        first_blocked(take, settles);
    }

    /// Settles for reads of title memory; returns how many there were (at
    /// least one), which later averages divide by.
    fn read_settles(take: &Take) -> f64 {
        let [
            count,
            began,
            ended,
            settle_us,
            fetch_us,
            left_idle,
            sweeps,
            sweep_us,
            before,
            steps,
        ] = take.counts(&READ_SETTLES);
        let settles = count.max(1) as f64;
        let sweep_gap_ms = SWEEP_SETTLE_MS;
        let each = |value: u64| value as f64 / settles;
        tracing::debug!(
            "settles because title memory was read, with the relay: {:.1} a frame at {:.1} ms \
             each; flights up when one started {:.1}, still up when it finished {:.1} (the card \
             kept fed behind it), {:.1} of them left nothing flying (the card idle until the \
             next submission is ready); {:.1} ms of the relay's waits for card-copy fetches \
             ended within them (a fetch runs behind every flight sent before it, so pieces \
             come down within their own flight where possible); of the settling submissions' \
             steps, {:.0} of {:.0} preceded the first the flights block (work that could run \
             during the wait); sweep settles (no closer than {} ms): {:.2} a frame, {:.1} ms a \
             frame",
            take.scaled(count, EACH),
            settle_us as f64 / MS / settles,
            each(began),
            each(ended),
            take.scaled(left_idle, EACH),
            take.scaled(fetch_us, MS),
            each(before),
            each(steps),
            sweep_gap_ms,
            take.scaled(sweeps, EACH),
            take.scaled(sweep_us, MS),
        );
        settles
    }

    /// Upload fills that met flights' writes.
    fn fills(take: &Take) {
        let [on_card, waits, wait_us, met, card_bytes, preludes] = take.counts(&FILL_LATE);
        tracing::debug!(
            "  upload fills meeting flights' writes when their submission started, a frame \
             (enabled: {}): {:.1}; run on the card in the list's prelude {:.1} ({:.3} MB over \
             {:.1} preludes, each a barrier on prior work, the copies, and a scratch barrier); \
             the rest on the CPU after the flights they meet: {:.1} waits before the list's \
             steps ({:.1} ms), the others found those flights already landed",
            fills_on_card() as u8,
            take.scaled(met, EACH),
            take.scaled(on_card, EACH),
            take.scaled(card_bytes, MB),
            take.scaled(preludes, EACH),
            take.scaled(waits, EACH),
            take.scaled(wait_us, MS),
        );
    }

    /// Constant views read in place, and those in card buffers.
    fn constants(take: &Take) {
        // Taken inside the event, as it always was: with the event off the
        // count keeps running.
        tracing::debug!(
            "  table constant views read straight from the fed graphics heap, no copy: {:.1} \
             a frame",
            take.scaled(CONSTANTS_IN_PLACE.swap(0, Ordering::Relaxed), EACH),
        );
        let views = take.per_frame(&CARD_CONSTANTS, EACH);
        let [
            flown,
            flown_offset,
            flown_size,
            owned,
            owned_offset,
            owned_size,
            root,
        ] = [
            views[0], views[1], views[2], views[3], views[4], views[5], views[6],
        ];
        let [aligned_title, in_piece, cpu_filled, declared, no_scratch] =
            [views[7], views[8], views[9], views[10], views[11]];
        tracing::debug!(
            "  constant views over card-buffer bytes, a frame. Table views of flight-written \
             bytes: in place {flown:.1}, copied on the card for an offset off 256 bytes \
             {flown_offset:.1}, for the view's size {flown_size:.1}; GPU-owned memory: in place \
             {owned:.1}, copied for the offset {owned_offset:.1}, for the size {owned_size:.1}; \
             root views of GPU-owned memory off 256 bytes, copied {root:.1}; table views off \
             256 bytes within their host buffer: title address on 256 bytes {aligned_title:.1}, \
             inside a piece {in_piece:.1}, of which CPU-filled from the system copy \
             {cpu_filled:.1} and card-copied {declared:.1} for a piece a program was declared \
             to write, {no_scratch:.1} for lack of scratch memory (a card copy costs three \
             legacy barriers and closes an open render pass)",
        );
    }

    /// Refreshes spread over threads, the kept threads, and the stall
    /// notes.
    fn spread(take: &Take) {
        let [flushes, wall_us, jobs, job_us, longest_us, own_us] = take.counts(&WIDE_REFRESH);
        let [guard_us, journal_us, guard_long, journal_long] =
            take.counts(&crate::watch::LOCK_WAITS);
        let threads = job_us as f64 / (wall_us as f64).max(1.0);
        let stood_ms = (wall_us as f64 - own_us as f64).max(0.0) / MS / take.frames;
        tracing::debug!(
            "spread refreshes a frame: {:.1} flushes over {:.1} ms wall time, {:.0} jobs (one \
             copy each) totalling {:.1} ms ({threads:.1} threads busy on average), {:.1} ms \
             summed over each flush's longest job, the submitting thread ran jobs for {:.1} ms \
             (and waited {stood_ms:.1} ms on the others); guard lock waits {:.1} ms ({:.0} of \
             0.1 ms or more), write-watch journal lock {:.1} ms ({:.0}), every thread",
            take.scaled(flushes, EACH),
            take.scaled(wall_us, MS),
            take.scaled(jobs, EACH),
            take.scaled(job_us, MS),
            take.scaled(longest_us, MS),
            take.scaled(own_us, MS),
            take.scaled(guard_us, MS),
            take.scaled(guard_long, EACH),
            take.scaled(journal_us, MS),
            take.scaled(journal_long, EACH),
        );
        let [
            calls,
            call_us,
            call_wait_us,
            land_calls,
            land_us,
            land_wait_us,
            run_by_caller,
        ] = crate::shadow::spread_counts();
        let [stall_notes, takers] = crate::stall::notes();
        tracing::debug!(
            "  kept worker threads, a frame: {:.1} calls from the submitting side, {:.1} ms wall \
             time of which {:.1} ms waiting on the workers after its own jobs; {:.1} calls from \
             the landing thread, {:.1} ms, {:.1} ms waiting; {:.1} jobs of another call run by \
             a caller; stall diagnostic notes {:.0}, lock holders noted {:.0}",
            take.scaled(calls, EACH),
            take.scaled(call_us, MS),
            take.scaled(call_wait_us, MS),
            take.scaled(land_calls, EACH),
            take.scaled(land_us, MS),
            take.scaled(land_wait_us, MS),
            take.scaled(run_by_caller, EACH),
            take.scaled(stall_notes, EACH),
            take.scaled(takers, EACH),
        );
        let [around, gaps] = crate::shadow::gap_counts();
        tracing::debug!(
            "  refreshes around ranges flying shaders may write, a frame: {:.0} in {:.0} gaps",
            take.scaled(around, EACH),
            take.scaled(gaps, EACH),
        );
    }

    /// Declarations of shader-written ranges and their snapshots.
    fn snapshots(take: &Take) {
        let snap = crate::shadow::snap_counts();
        let declarations = snap[0];
        let per_declaration = |value: u64| value as f64 / (declarations as f64).max(1.0);
        tracing::debug!(
            "  shader-written range declarations a frame: {:.0} (timed as phase \"submission: \
             shader-written ranges declared\"; lock waits: copy's declared ranges {:.1} ms, \
             flights' counts {:.1}, snapshot {:.1}), each finding on average {:.1} declared \
             ranges and {:.1} counted flight ranges in its copy; {:.0} reached the snapshot \
             memory without its lock, {:.1} snapshot buffers created ({:.1} ms); {:.1} MB \
             recorded for snapshots, taken {:.1} times for {:.1} ms",
            take.scaled(declarations, EACH),
            take.scaled(snap[2], MS),
            take.scaled(snap[3], MS),
            take.scaled(snap[4], MS),
            per_declaration(snap[1]),
            per_declaration(snap[11]),
            take.scaled(snap[12], EACH),
            take.scaled(snap[6], EACH),
            take.scaled(snap[7], MS),
            take.scaled(snap[10], MB),
            take.scaled(snap[8], EACH),
            take.scaled(snap[9], MS),
        );
    }

    /// Reads of title memory that went through the kernel instead of
    /// being done in place.
    fn kernel_reads(take: &Take) {
        let why: [(f64, f64); 6] = std::array::from_fn(|at| {
            let [reads, bytes] = &crate::safecopy::NOT_IN_PLACE[at];
            let reads = take.scaled(reads.swap(0, Ordering::Relaxed), EACH);
            (reads, take.scaled(bytes.swap(0, Ordering::Relaxed), MB))
        });
        // The second cause is not said.
        let [title, _, remap, guarded, not_ours, unguarded] = why;
        tracing::debug!(
            "kernel reads of title memory a frame, by why not in place: target is title memory \
             {:.0} ({:.1} MB); runtime remapping {:.0} ({:.1} MB); guard lock held {:.0} ({:.1} \
             MB); view memory we do not have read-only now (writable, missing, aliased) {:.0} \
             ({:.1} MB); memory outside the guards (write-watched heaps, windows) {:.0} ({:.1} \
             MB)",
            title.0,
            title.1,
            remap.0,
            remap.1,
            guarded.0,
            guarded.1,
            not_ours.0,
            not_ours.1,
            unguarded.0,
            unguarded.1,
        );
    }

    /// Work done on the card in queue order instead of a settle, and steps
    /// taken off that plan again.
    fn card_order(take: &Take) {
        let order = take.counts(&CARD_ORDER);
        let per = |at: usize, unit: f64| take.scaled(order[at], unit);
        tracing::debug!(
            "  run on the card in queue order rather than settled, a frame: title buffer copies \
             over flight-written bytes (enabled: {}) {:.1} ({:.3} MB, with {:.1} card copies of \
             those bytes into other copies over the destination the submission refreshes \
             afterwards), {:.1} left to the settle; refreshes over bytes another copy's shaders \
             write (enabled: {}) {:.1} followed by card copies ({:.3} MB; {:.1} from copies \
             outside card memory: windows), {:.1} left to the settle (the first of each kind is \
             reported once with the reason); {:.1} steps dropped from the plan after asking \
             (the title wrote their source beneath the flights' writes: copies, refreshes, \
             fills), and their waits took {:.1} ms",
            copies_on_card() as u8,
            per(0, EACH),
            per(1, MB),
            per(8, EACH),
            per(2, EACH),
            refreshes_on_card() as u8,
            per(3, EACH),
            per(4, MB),
            per(9, EACH),
            per(5, EACH),
            per(6, EACH),
            per(7, MS),
        );
        // Three causes for each of copies, refreshes and fills, in turn.
        let dropped = take.per_frame(&RECHECK, EACH);
        let [copies, refreshes, fills]: [[f64; 3]; 3] =
            std::array::from_fn(|kind| std::array::from_fn(|why| dropped[kind * 3 + why]));
        tracing::debug!(
            "  plan steps dropped after asking, a frame, by why the source counted as written \
             beneath the flights' writes (not write-watched / outside what was asked / a 64 KiB \
             page written since the copy took it): title buffer copies {copies:.1?}, refreshes \
             by piece {refreshes:.1?}, fills {fills:.1?}",
        );
    }

    /// The first blocked step of the read settles; `settles` as
    /// [`read_settles`] returned it.
    fn first_blocked(take: &Take, settles: f64) {
        let [
            one_owner,
            fill,
            copy,
            read,
            refresh,
            writes,
            read_bytes,
            met_bytes,
        ] = take.counts(&FIRST_BLOCKED);
        tracing::debug!(
            "  first blocked step of those settles, a frame: upload fill only one host copy's \
             shaders may write {:.1} (a card copy behind the flights could take it without \
             settling), other fill {:.1}, title buffer copy {:.1}, a read of the layer's {:.1}, \
             refresh over bytes another copy's shaders write {:.1}, a step that may write title \
             memory {:.1}; on average it read {:.3} MB and met {:.1} MB of declared shader \
             writes",
            take.scaled(one_owner, EACH),
            take.scaled(fill, EACH),
            take.scaled(copy, EACH),
            take.scaled(read, EACH),
            take.scaled(refresh, EACH),
            take.scaled(writes, EACH),
            read_bytes as f64 / MB / settles,
            met_bytes as f64 / MB / settles,
        );
    }
}
