//! Diagnostics: what recording a draw's table entries costs, per frame
//! ([`line`]). Each recording thread counts in its own cells with no shared
//! write and adds them to the totals every 256 binds ([`Span`]), since a
//! list's tables are given back on another thread; times are processor
//! ticks, two reads a span, so that counting does not show in the frame
//! time.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Numbers the counters in the order given, from 0; `_` leaves a number
/// unused. Other files index the counters (the finds by asker from
/// [`FINDS`], the sights from [`SIGHTS`]), so the order is fixed.
macro_rules! counters {
    (@at $next:expr;) => {
        const COUNTERS: usize = $next;
    };
    (@at $next:expr; _ $(, $($rest:tt)*)?) => {
        counters!(@at $next + 1; $($($rest)*)?);
    };
    (@at $next:expr; $name:ident $(, $($rest:tt)*)?) => {
        pub(crate) const $name: usize = $next;
        counters!(@at $next + 1; $($($rest)*)?);
    };
    ($($list:tt)*) => {
        counters!(@at 0; $($list)*);
    };
}

counters! {
    // Binds of a stage's tables (one per stage of a draw or dispatch), and
    // their ticks.
    TABLES, TABLES_T,
    // Entries looked at in the title's own slots (`HostHeap::mirror` for a
    // draw), those made anew, buffer views among them, ticks making; times
    // a slot's lock was held by another thread, ticks blocked.
    STRIPE_LOOKS, MIRRORS_MADE, MADE_BUFFERS, MIRRORS_MADE_T, LOCK_WAITS, LOCK_T,
    // Asks that a view's memory be readable (`crate::draw`, `readable`),
    // ticks; then the asks by what they found: a buffer view of a copy whose
    // card buffer is the layer's, one with a refresh step recorded, one with
    // no host copy, a texture view, (unused), an unordered texture view,
    // none of these.
    READABLE, READABLE_T, BUFFER_OWNED, BUFFER_REFRESH, BUFFER_NONE, TEXTURE, _, TEXTURE_UNORDERED, OTHER,
    // Finds made for root shader views (with `FINDS`); dynamic slots taken
    // by root UAVs' one-view tables.
    FIND_ROOT_SRV, SLOTS_ROOT_UAVS,
    // Stage binds through lists (`crate::draw`, `table_lists`) and their
    // ticks; binds of stages that name table entries and read none through
    // lists; binds dropped (a table nothing described, no scratch memory,
    // no single slot); view tables bound at them.
    LIST_BINDS, LIST_T, LIST_NONE, LIST_DROPPED, LIST_TABLES,
    // Entries built or walked again: a staged view's slot, a constant
    // view's place, another single slot, the null slot, and staged views of
    // a heap with no staged region (made at a single slot); single slots
    // taken.
    LIST_STAGED, LIST_CONSTANT, LIST_SINGLE, LIST_NULL, LIST_ELSEWHERE, LIST_SINGLES,
    // Host copies the bind path asked for by address (`crate::draw`'s
    // `Seeker`), one counter per asker: vertex buffers, index buffers, root
    // constant views, root view biases, tables' constant views, indirect
    // arguments or counts, tables' buffer views resolved again, buffer views
    // staged.
    FINDS, _, _, _, _, _, _, _,
    // Answers taken from a staged view's resolved copy and from a draw
    // state's memo in place of a find; the check: those answers compared
    // with a find, those different with no change told since the answer
    // that could account for it, and after one.
    RESOLVED_STAGED, RESOLVED_MEMO, CHECK_COMPARED, CHECK_DIFFERENT, CHECK_DIFFERENT_TOLD,
    // Texture reads whose host side was found; the check of staged views'
    // kept textures against what a use finds now, and those different;
    // draws whose targets were noted as used and those that skipped it; the
    // check of skipped notes, and those last used otherwise.
    TEXTURE_RESOLVED, KEPT_TEXTURE_CHECKS, KEPT_TEXTURE_MISMATCHES,
    TARGETS_NOTED, TARGETS_SKIPPED, TARGETS_COMPARED, TARGETS_DIFFERENT,
    _, _, _,
    // Views at a bind (`crate::draw`'s `list_entry`): refresh steps asked;
    // host copies held by a list, first and again; the check of entries
    // named with no more work, and those whose refresh, hold or open-lock
    // note the list lacks.
    REFRESHES, COPIES_HELD, COPIES_HELD_AGAIN, REPEAT_COMPARED, REPEAT_DIFFERENT,
    // Staged entries by `crate::draw`'s `Sight`: the kept views' table, a
    // carried slot, the fallback, made now; first and later sights.
    SIGHTS, _, _, _, _, _,
    // Tables' constant views (`crate::draw`'s `table_constants`): read in
    // the heap view off 256 bytes; in the fed heap but not shown by the heap
    // view (or off 16 bytes) and not bound in its card buffer; filled into
    // scratch memory at submission; raw views made at a single slot; entries
    // named as constants with another view's record; constant views in the
    // heap view named as another kind; constant views of no address or no
    // bytes, read as zeros.
    CONSTANTS_OFF_256, CONSTANTS_NOT_VIEWED, CONSTANTS_FILLED, CONSTANTS_MADE,
    CONSTANTS_OTHER_RECORD, CONSTANTS_OTHER_KIND, CONSTANTS_NULL,
    // Buffer views of a copy whose card buffer is the layer's: the list's
    // hold new, held already, reads of a buffer object's copy; unordered
    // views through a copy whose writes do not stay; asks answered with the
    // fed heap's one copy; texture reads answered by a staged view's kept
    // texture.
    OWNED_FIRST, OWNED_AGAIN, OWNED_OBJECT, UNORDERED_DECLARED, RESOLVED_FED, TEXTURE_KEPT,
}

/// How many askers [`FINDS`] counts for.
pub(crate) const FIND_KINDS: usize = RESOLVED_STAGED - FINDS;

static TOTALS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// The lowest count of free dynamic slots seen right after a take since the
/// last report; `u64::MAX` if nothing was taken.
static LEAST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);

thread_local! {
    static MINE: [Cell<u64>; COUNTERS] = const { [const { Cell::new(0) }; COUNTERS] };
}

/// When ticks began to be counted, as a time and a tick count.
static EPOCH: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

/// Reads the processor's time stamp counter.
fn ticks() -> u64 {
    use core::arch::x86_64::_rdtsc;
    // SAFETY: RDTSC only reads a counter; nothing can go wrong.
    #[allow(
        unused_unsafe,
        reason = "the intrinsic is a safe fn on newer toolchains"
    )]
    let now = unsafe { _rdtsc() };
    now
}

/// Adds `by` to this thread's cell for `counter`.
pub(crate) fn add(counter: usize, by: u64) {
    MINE.with(|cells| {
        let cell = &cells[counter];
        cell.set(cell.get() + by);
    });
}

/// A take of dynamic slots left `left` of them free.
pub(crate) fn free_left(left: u32) {
    LEAST_FREE.fetch_min(u64::from(left), Relaxed);
}

/// Times a stretch of this thread's work: on drop, its first counter goes
/// up by one and the ticks it lasted are added to its second.
pub(crate) struct Stretch {
    counter: usize,
    tick_counter: usize,
    start: u64,
}

/// Starts a [`Stretch`] stretch counted in `counter`, its ticks in
/// `tick_counter`.
pub(crate) fn span(counter: usize, tick_counter: usize) -> Stretch {
    let start = ticks();
    Stretch {
        counter,
        tick_counter,
        start,
    }
}

impl Drop for Stretch {
    fn drop(&mut self) {
        let lasted = ticks().wrapping_sub(self.start);
        add(self.counter, 1);
        add(self.tick_counter, lasted);
        // Every 256 table binds this thread hands its counts over.
        let binds = || MINE.with(|cells| cells[TABLES].get());
        if self.counter == TABLES && binds() >= 256 {
            publish();
        }
    }
}

/// Moves this thread's counts into the totals.
fn publish() {
    EPOCH.get_or_init(|| (std::time::Instant::now(), ticks()));
    MINE.with(|cells| {
        for (cell, total) in cells.iter().zip(TOTALS.iter()) {
            let pending = cell.replace(0);
            if pending > 0 {
                total.fetch_add(pending, Relaxed);
            }
        }
    });
}

/// The report's lines, per frame over `frames` frames.
pub(crate) fn line(frame_count: f64) {
    let per_frame: Vec<f64> = TOTALS
        .iter()
        .map(|total| total.swap(0, Relaxed) as f64 / frame_count)
        .collect();
    let v = |what: usize| per_frame[what];
    // Milliseconds per tick, from the ticks since the first publish.
    let ms_per_tick = EPOCH.get().map_or(0.0, |(since, at)| {
        let elapsed_ticks = ticks().wrapping_sub(*at).max(1) as f64;
        since.elapsed().as_secs_f64() * 1000.0 / elapsed_ticks
    });
    let millis = |what: usize| v(what) * ms_per_tick;
    tracing::debug!(
        "  draw views per frame, every recording thread: {:.0} binds of a stage's tables, {:.1} ms; title slots: {:.0} \
         looked at, {:.0} made anew ({:.0} of them buffer views), {:.1} ms; {:.0} waits on a slot's lock, {:.1} ms; \
         {:.0} asks that a view's memory be readable, {:.1} ms: of buffer memory the layer owns {:.0}, with a refresh \
         step {:.0}, with no host copy {:.0}; texture views {:.0}, unordered texture views {:.0}; others {:.0}",
        v(TABLES),
        millis(TABLES_T),
        v(STRIPE_LOOKS),
        v(MIRRORS_MADE),
        v(MADE_BUFFERS),
        millis(MIRRORS_MADE_T),
        v(LOCK_WAITS),
        millis(LOCK_T),
        v(READABLE),
        millis(READABLE_T),
        v(BUFFER_OWNED),
        v(BUFFER_REFRESH),
        v(BUFFER_NONE),
        v(TEXTURE),
        v(TEXTURE_UNORDERED),
        v(OTHER),
    );
    tracing::debug!(
        "  bind path texture reads per frame: host side found for {:.0}, answered by a staged view's kept texture \
         {:.0}; check: {:.0} kept textures compared with a fresh use, {:.1} different; draws whose targets were noted \
         as used {:.0}, skipped as unchanged {:.0}; check: {:.0} compared, {:.1} different",
        v(TEXTURE_RESOLVED),
        v(TEXTURE_KEPT),
        v(KEPT_TEXTURE_CHECKS),
        v(KEPT_TEXTURE_MISMATCHES),
        v(TARGETS_NOTED),
        v(TARGETS_SKIPPED),
        v(TARGETS_COMPARED),
        v(TARGETS_DIFFERENT),
    );
    let fewest = LEAST_FREE.swap(u64::MAX, Relaxed);
    let fewest = if fewest == u64::MAX {
        "no slot taken".to_owned()
    } else {
        format!("at the fewest {fewest} free")
    };
    tracing::debug!(
        "  dynamic view slots per frame: {:.0} taken by root UAVs' one-view tables; since the last report, {fewest}",
        v(SLOTS_ROOT_UAVS),
    );
    tracing::debug!(
        "  tables as lists of view slots per frame: {:.0} stage binds through lists, {:.1} ms; {:.0} stage binds that \
         name entries but read none through lists; {:.0} binds dropped (no table description, no scratch memory or no \
         single slot); {:.0} view tables bound; entries built or walked again: staged views {:.0}, constant views {:.0}, \
         other single slots {:.0}, null {:.0} (staged views of a heap with no staged region: {:.0}); {:.0} single slots \
         taken",
        v(LIST_BINDS),
        millis(LIST_T),
        v(LIST_NONE),
        v(LIST_DROPPED),
        v(LIST_TABLES),
        v(LIST_STAGED),
        v(LIST_CONSTANT),
        v(LIST_SINGLE),
        v(LIST_NULL),
        v(LIST_ELSEWHERE),
        v(LIST_SINGLES),
    );
    crate::tablefill::line(frame_count);
    tracing::debug!(
        "  tables' constant views per frame: {:.0} entries; with no address or bytes, read as zeros, {:.0}; read by a \
         raw view at a single slot {:.0} ({:.0} filled into scratch memory at submission, the others read from a copy \
         on the card); the rest read in the heap view by offset, {:.0} of them off 256 bytes; in the fed heap but not \
         shown by the heap view or off 16 bytes {:.0}; named as constants with another view's record {:.1}; constant \
         views in the heap view named as another kind {:.1}",
        v(LIST_CONSTANT),
        v(CONSTANTS_NULL),
        v(CONSTANTS_MADE),
        v(CONSTANTS_FILLED),
        v(CONSTANTS_OFF_256),
        v(CONSTANTS_NOT_VIEWED),
        v(CONSTANTS_OTHER_RECORD),
        v(CONSTANTS_OTHER_KIND),
    );
    let [
        vertex_buffers,
        index,
        root_cbv,
        root_bias,
        table_cbv,
        indirect,
        rebound,
        staged_views,
    ]: [f64; FIND_KINDS] = per_frame[FINDS..FINDS + FIND_KINDS]
        .try_into()
        .expect("one counter per asker");
    let asked_total = vertex_buffers
        + index
        + root_cbv
        + root_bias
        + table_cbv
        + indirect
        + rebound
        + staged_views
        + v(FIND_ROOT_SRV);
    tracing::debug!(
        "  bind path host copies by address per frame: answered by a staged view's resolved copy {:.0}, by a draw \
         state's memo {:.0}, by the fed heap's one copy {:.0}; {:.0} asked of the copies' table (vertex buffers {:.0}, \
         index buffers {:.0}, root constant views {:.0}, root shader views {:.0}, root view biases {:.0}, tables' \
         constant views {:.0}, indirect arguments and counts {:.0}, tables' buffer views resolved again {:.0}, buffer \
         views staged {:.0}; one to three finds each); check: {:.0} compared, {:.1} different with no change told \
         since that meets the answer, {:.1} different after such a change",
        v(RESOLVED_STAGED),
        v(RESOLVED_MEMO),
        v(RESOLVED_FED),
        asked_total,
        vertex_buffers,
        index,
        root_cbv,
        v(FIND_ROOT_SRV),
        root_bias,
        table_cbv,
        indirect,
        rebound,
        staged_views,
        v(CHECK_COMPARED),
        v(CHECK_DIFFERENT),
        v(CHECK_DIFFERENT_TOLD),
    );
    let sight = |k: usize| v(SIGHTS + k);
    tracing::debug!(
        "  views at a bind per frame (staged entries of tables' lists): from the kept views' table {:.0}, from the \
         slot their record carried {:.0}, from the fallback {:.0} (the thread's views of per-frame memory made at a \
         bind, views of placed memory kept by address), made now {:.0}; first sights in their list {:.0}, repeat sights \
         {:.0}; refresh steps asked {:.0} (again after the list's refreshes are emptied); buffer views of memory the \
         layer owns (a table's entry once per list and view): the list's hold of the copy new {:.0}, held already \
         {:.0}, of them reads of a buffer object's copy {:.0} (again after a write lock on an object opens); unordered \
         views through a copy whose writes do not stay {:.0} (asked at every use); host copies held by lists (every \
         asker) first {:.0}, again {:.0}; check: {:.0} entries named with no more work compared, {:.1} whose refresh, \
         copy hold or open-lock note the list lacked",
        sight(0),
        sight(1),
        sight(2),
        sight(3),
        sight(4),
        sight(5),
        v(REFRESHES),
        v(OWNED_FIRST),
        v(OWNED_AGAIN),
        v(OWNED_OBJECT),
        v(UNORDERED_DECLARED),
        v(COPIES_HELD),
        v(COPIES_HELD_AGAIN),
        v(REPEAT_COMPARED),
        v(REPEAT_DIFFERENT),
    );
    let [one_past_highest, past_end] = super::DEVICE_WRITES
        .each_ref()
        .map(|count| count.load(Relaxed));
    let highest = one_past_highest.saturating_sub(1);
    let title_limit = pegasus_shader::emit::view_title_limit();
    tracing::debug!(
        "  title slots written by device calls, since the start: the highest {highest} (the host's title slots end \
         at {title_limit}); {past_end} writes at or past that end",
    );
}
