//! The two host queues, and why one is told to wait for the other.
//!
//! The title has one graphics queue and four compute queues, which it orders
//! against each other only with its own fences: its waits for values in
//! memory, its bottom-of-pipe writes and its queue fences. Its graphics
//! queue's submissions run on host queue [`MAIN`]; all four compute
//! queues share host queue [`COMPUTE`], in submission order.
//!
//! Where the layer's own work goes:
//! - copies into buffers in the card's memory that a title event marks final,
//!   and that no list still to run needs as they were (the fed graphics heap,
//!   buffer objects, taken buffers, the pieces' bytes), go to the copy queue
//!   (`crate::host::Host::copy_send`, `pieces_send`). Each submission's queue
//!   goes behind that queue's fence; the two host queues never wait for each
//!   other on their account;
//! - everything else the layer sends ahead of a submission's lists (readback
//!   objects' bytes, textures, sends to copies in the card's memory, card
//!   copies between host copies, the relay's fetch of card copies' pieces)
//!   goes to [`MAIN`], whichever queue the lists run on, so those sends are
//!   numbered and ordered on one queue (`crate::shadow`'s notes on the relay,
//!   `QUEUE_ORDER` in `crate::host`);
//! - a submission's lists run on their own host queue together with their
//!   preludes (fills on the card), the copies behind them and the compare of
//!   copies in the card's memory.
//!
//! The host queues are ordered against each other only where something needs
//! it, by a host fence wait (`ID3D12CommandQueue::Wait` on the other queue's
//! fence at a value already signalled) that `crate::host::Host::order`
//! places. The reasons are [`WAIT_FOR_TITLE`] to [`WHY_FETCH`]; where the reason is
//! something both queues touch, the rule is the same in both directions:
//! - a value wait of the title's that a bottom-of-pipe write in flight meets;
//! - a title list with a wait for earlier work: behind everything sent to the
//!   other queue before it;
//! - a texture, or a range of a host copy, that both touch and one writes;
//!   or what the layer's copies on the card, its compare or its fills read
//!   while the other writes it; or two compares;
//! - a texture a submission does not write that the layer's read-back copy
//!   moves to the copy layout and back: behind a flight of the other queue
//!   that names it, and, since a flight may reach it through a view picked
//!   from a heap (not tracked), behind every flight of the other queue
//!   unless the newest names it (`untold` in `crate::host`);
//! - the reverse: a flight of the other queue whose copy back moves a texture
//!   to the copy layout and back, which the submission does not name but may
//!   reach through a heap view: behind the whole flight, when the title's own
//!   waits put the submission behind a mark inside the flight (the copy back
//!   follows the flight's marks) or the flight does not write the texture
//!   (`bracketed` in `crate::host`). The title's own barriers order nothing
//!   here: they stand where the console has them (`crate::barriers`) and the
//!   title orders them with its fences;
//! - the layer's sends to the graphics queue go behind every compute flight
//!   the card may still be running (what their shaders read through heap
//!   views is not tracked), and compute lists go behind every send before
//!   them (the graphics queue's fence is signalled behind a submission's
//!   sends), so a compute submission with sends of its own goes behind
//!   everything sent to the graphics queue before it;
//! - the relay's fetch of card copies' pieces, on the graphics queue behind
//!   every compute flight sent before it: compute lists sent after it go
//!   behind it, so it never reads a piece a later flight is writing.
//!
//! Settles and the title's waits for fences order the queues on the CPU:
//! what they waited for has run.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE as ListType, D3D12_COMMAND_LIST_TYPE_COMPUTE as COMPUTE_TYPE,
    D3D12_COMMAND_LIST_TYPE_DIRECT as DIRECT_TYPE,
};

/// The host queue for the title's graphics queue, the layer's own sends,
/// presents, and work it runs synchronously.
pub(crate) const MAIN: usize = 0;
/// The host queue for the title's compute queues.
pub(crate) const COMPUTE: usize = MAIN + 1;

/// Whether an environment switch is set to exactly `1`.
fn switch_on(name: &str) -> bool {
    pegasus_core::env::var_os(name).is_some_and(|value| value == "1")
}

/// Whether an environment switch is enabled by default (`0`/`off`/`false` disables).
fn switch_default_on(name: &str) -> bool {
    match pegasus_core::env::var_os(name) {
        None => true,
        Some(value) => {
            let s = value.to_string_lossy();
            let t = s.trim();
            !(t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false"))
        }
    }
}

/// `PEGASUS_NARROW_UNTOLD_WAITS` (default ON): narrows redundant cross-queue
/// waits when the target queue has already completed or satisfied the fence.
pub(crate) fn narrow_untold_waits_enabled() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| switch_default_on("PEGASUS_NARROW_UNTOLD_WAITS"))
}

/// `PEGASUS_GRAPHICS_PRELUDE_SPLIT` (default ON): cuts leading prelude/sync
/// lists into their own initial graphics submission group when async compute is
/// active so compute work overlaps earlier with graphics drawlists.
pub(crate) fn graphics_prelude_split_enabled() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| switch_default_on("PEGASUS_GRAPHICS_PRELUDE_SPLIT"))
}

#[cfg(any(feature = "diagnostics", test))]
static PRELUDE_SPLITS: AtomicU64 = AtomicU64::new(0);
#[cfg(any(feature = "diagnostics", test))]
static NARROWED_WAITS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_prelude_split() {
    #[cfg(any(feature = "diagnostics", test))]
    PRELUDE_SPLITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_narrowed_wait() {
    #[cfg(any(feature = "diagnostics", test))]
    NARROWED_WAITS.fetch_add(1, Ordering::Relaxed);
}

/// `PEGASUS_ASYNC_COMPUTE_DIRECT=1`: host queue [`COMPUTE`] runs on a second
/// direct engine rather than a hardware compute engine, to compare the two.
fn compute_on_direct() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = switch_on("PEGASUS_ASYNC_COMPUTE_DIRECT");
        if set {
            tracing::info!(
                "host queues: the compute queue runs on a direct engine (PEGASUS_ASYNC_COMPUTE_DIRECT=1)"
            );
        }
        set
    })
}

/// The D3D12 list and queue type behind host queue [`COMPUTE`]: a hardware
/// compute engine, or a direct one with `PEGASUS_ASYNC_COMPUTE_DIRECT=1`.
pub(crate) fn compute_type() -> ListType {
    static RAW: OnceLock<i32> = OnceLock::new();
    let raw = *RAW.get_or_init(|| {
        if compute_on_direct() {
            return DIRECT_TYPE.0;
        }
        tracing::info!("host queues: the compute queue runs on a hardware compute engine");
        COMPUTE_TYPE.0
    });
    ListType(raw)
}

/// Whether host queue [`COMPUTE`] and its lists are of the hardware compute
/// type, where only compute commands and compute barriers are allowed.
#[inline]
pub(crate) fn compute_is_true_compute() -> bool {
    compute_type() == COMPUTE_TYPE
}

/// Work on host queue [`COMPUTE`] since the last report, in every build.
struct ComputeWork {
    submits: AtomicU64,
    lists: AtomicU64,
    dispatches: AtomicU64,
    structure_builds: AtomicU64,
}

static COMPUTE_WORK: ComputeWork = ComputeWork {
    submits: AtomicU64::new(0),
    lists: AtomicU64::new(0),
    dispatches: AtomicU64::new(0),
    structure_builds: AtomicU64::new(0),
};

/// A submission of `lists` lists went to host queue [`COMPUTE`].
pub(crate) fn record_hw_submit(lists: usize) {
    COMPUTE_WORK.submits.fetch_add(1, Ordering::Relaxed);
    COMPUTE_WORK
        .lists
        .fetch_add(lists as u64, Ordering::Relaxed);
}

/// A dispatch was recorded for host queue [`COMPUTE`].
#[inline]
pub(crate) fn record_hw_dispatch() {
    COMPUTE_WORK.dispatches.fetch_add(1, Ordering::Relaxed);
}

/// A raytracing structure build was recorded for host queue [`COMPUTE`].
#[inline]
pub(crate) fn record_hw_dxr_build() {
    COMPUTE_WORK
        .structure_builds
        .fetch_add(1, Ordering::Relaxed);
}

/// The report's line of work on host queue [`COMPUTE`] per frame, logged at
/// `INFO` in every build. Skipped only when there was none and the compute
/// queues are folded into the graphics one.
pub(crate) fn hw_compute_line(frames: f64) {
    let per_frame = |count: &AtomicU64| count.swap(0, Ordering::Relaxed) as f64 / frames;
    let w = &COMPUTE_WORK;
    let submits = per_frame(&w.submits);
    let lists = per_frame(&w.lists);
    let dispatches = per_frame(&w.dispatches);
    let builds = per_frame(&w.structure_builds);
    let idle = [submits, lists, dispatches, builds]
        .iter()
        .all(|&n| n == 0.0);
    if idle && one_queue() {
        return;
    }
    let engine = if one_queue() {
        "ONE_QUEUE->DIRECT"
    } else if compute_is_true_compute() {
        "HW_COMPUTE"
    } else {
        "FALLBACK_DIRECT"
    };
    tracing::info!(
        "async compute ({engine}) per frame: {submits:.1} submissions, {lists:.1} lists, {dispatches:.1} dispatches, {builds:.1} DXR builds"
    );
}

/// The host queue for a title queue of `kind` (a `D3D12_COMMAND_LIST_TYPE`;
/// 2 is compute).
pub(crate) fn for_kind(title_kind: u32) -> usize {
    match title_kind {
        2 if !one_queue() => COMPUTE,
        _ => MAIN,
    }
}

/// `PEGASUS_ONE_QUEUE=1`: the title's compute submissions run on the graphics
/// host queue as well, in submission order, to tell whether a fault needs
/// two queues.
fn one_queue() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = switch_on("PEGASUS_ONE_QUEUE");
        if set {
            tracing::info!(
                "host queues: one queue (PEGASUS_ONE_QUEUE=1); the title's compute submissions run on the graphics queue"
            );
        }
        set
    })
}

/// The host queue that is not `queue`.
pub(crate) const fn other(host_queue: usize) -> usize {
    COMPUTE + MAIN - host_queue
}

/// A host queue's name in log lines.
pub(crate) fn name(host_queue: usize) -> &'static str {
    match host_queue {
        COMPUTE => "compute",
        _ => "graphics",
    }
}

// Why a host queue was told to wait for the other ([`waited`]).

/// A value wait of the title's, met by a bottom-of-pipe write in flight.
pub(crate) const WAIT_FOR_TITLE: usize = 0;
/// The lists, or the layer's work in them (card copies, the compare of
/// copies in the card's memory, fills on the card), touch a texture or a
/// range of a host copy that a flight of the other queue touches, and one
/// of the two writes it (or, for a texture, moves it to a copy layout and
/// back for a copy back).
pub(crate) const WHY_SHARED: usize = WAIT_FOR_TITLE + 1;
/// The layer's sends. On the graphics queue: a send ahead of the lists
/// (readback objects' bytes and textures going up, card copies, the relay's
/// fetch, tile mappings) touching what a compute flight names. On the
/// compute queue: its lists go behind the sends before them. (The copy
/// queue's work never makes either queue wait.)
pub(crate) const WHY_SEND: usize = WHY_SHARED + 1;
/// The layer cannot tell whether a flight of the other queue reads something
/// (heap views picked by a computed index are not tracked): a send on the
/// graphics queue, or a texture the submission does not write that the
/// layer moves to a copy layout and back, goes behind every flight of the
/// other queue; or a texture a flight of the other queue moves so, which
/// the submission may reach, puts the submission behind that flight.
pub(crate) const WHY_UNTOLD: usize = WHY_SEND + 1;
/// A title list with a wait for earlier work (its setup lists, run before a
/// list that reuses a transient page another queue gave up): behind
/// everything submitted to the other host queue before it.
pub(crate) const WHY_SETUP: usize = WHY_UNTOLD + 1;
/// On the compute queue: behind the relay's fetch of card copies' pieces on
/// the graphics queue (a wait on the relay's own fence).
pub(crate) const WHY_FETCH: usize = WHY_SETUP + 1;

/// The kinds of the layer's sends to the graphics queue that wait for the
/// compute flights (`crate::host::Host::graphics_send`), for
/// [`untold_send`]: readback objects' bytes, texture events' uploads, mip
/// handles' copies, uploads into title texture objects, sends to copies in
/// the card's memory with the card copies between host copies, and tile
/// mappings of the reserved buffers taken out (`crate::sparse`).
pub(crate) const SEND_READ_BACK_COPIES: usize = 0;
pub(crate) const SEND_EVENT_TEXTURES: usize = SEND_READ_BACK_COPIES + 1;
pub(crate) const SEND_MIP_HANDLES: usize = SEND_EVENT_TEXTURES + 1;
pub(crate) const SEND_OBJECT_TEXTURES: usize = SEND_MIP_HANDLES + 1;
pub(crate) const SEND_COPIES: usize = SEND_OBJECT_TEXTURES + 1;
pub(crate) const SEND_TILES: usize = SEND_COPIES + 1;

/// The title's bottom-of-pipe writes by kind ([`write`]): a 32- or 64-bit
/// value, the GPU clock, the system clock.
pub(crate) const WRITE_WORD32: usize = 0;
pub(crate) const WRITE_WORD64: usize = WRITE_WORD32 + 1;
pub(crate) const WRITE_GPU_CLOCK: usize = WRITE_WORD64 + 1;
pub(crate) const WRITE_SYSTEM_CLOCK: usize = WRITE_GPU_CLOCK + 1;
/// What became of a value write ([`write`]): it was to memory a value wait
/// has named; of those, its host list ended at it, it joined the host list
/// before (nothing recorded between), or it was left to its flight's end for
/// want of a host list.
pub(crate) const WRITE_WAITED: usize = WRITE_SYSTEM_CLOCK + 1;
pub(crate) const WRITE_ENDED: usize = WRITE_WAITED + 1;
pub(crate) const WRITE_JOINED: usize = WRITE_ENDED + 1;
pub(crate) const WRITE_NO_LIST: usize = WRITE_JOINED + 1;

/// A title list went to host queue `queue` again with no reset since;
/// whether it holds a wait for earlier work, and whether its first
/// submission did other work as well (diagnostics).
pub(crate) fn repeated(host_queue: usize, waits_first: bool, did_more: bool) {
    let flags = [true, waits_first, did_more];
    for (n, set) in flags.into_iter().enumerate() {
        if set {
            tally::queue(host_queue, (tally::REPEATED, 3), n, 1);
        }
    }
}

/// A submission was prepared for host queue `queue` (diagnostics).
pub(crate) fn submitted(host_queue: usize) {
    tally::queue(host_queue, (tally::PREPARED, 1), 0, 1);
}

/// The lists of a submission were sent to `host_queue`; `other_busy`: the
/// card may still be running work of the other queue that this one was not
/// told to wait for (diagnostics).
pub(crate) fn sent(host_queue: usize, other_busy: bool) {
    tally::queue(host_queue, (tally::SENT, 1), 0, 1);
    if other_busy {
        tally::queue(host_queue, (tally::SENT_BESIDE, 1), 0, 1);
    }
}

/// Host queue `queue` was told to wait for the other, for `why` (a `WHY_`
/// reason; diagnostics).
pub(crate) fn waited(host_queue: usize, reason: usize) {
    tally::queue(host_queue, (tally::WAITS, 6), reason, 1);
}

/// What `untold` and `bracketed` in `crate::host` found for a submission to
/// host queue `queue`; counted when the queue was told to wait for
/// [`WHY_UNTOLD`] because of them (diagnostics).
pub(crate) fn untold_textures(host_queue: usize, textures: [u32; 2], made_wait: bool) {
    if !made_wait {
        return;
    }
    for (n, count) in textures.into_iter().enumerate() {
        tally::queue(host_queue, (tally::UNTOLD, 2), n, u64::from(count));
    }
}

/// A send of the layer's, of `send_kind` (a `SEND_` kind), made the graphics
/// queue wait for [`WHY_UNTOLD`] (diagnostics).
pub(crate) fn untold_send(send_kind: usize) {
    tally::global((tally::SENDS, 6), send_kind);
}

/// A settle had to wait while compute work was in flight (diagnostics).
pub(crate) fn settle_waited() {
    tally::global((tally::SETTLES, 1), 0);
}

/// Pairs of a submission to host queue `queue` and flights of the other that
/// the title's waits leave unordered: one writes a texture the other
/// touches; one writes a range of a host copy the other touches; both name a
/// copy of memory the GPU owns or a buffer object (diagnostics).
pub(crate) fn unordered(host_queue: usize, by_kind: [u64; 3]) {
    for (n, count) in by_kind.into_iter().enumerate() {
        tally::queue(host_queue, (tally::UNORDERED, 3), n, count);
    }
}

/// A bottom-of-pipe write of the title's, or what became of one (a `WRITE_`
/// kind; diagnostics).
pub(crate) fn write(kind_or_fate: usize) {
    tally::global((tally::WRITES, 12), kind_or_fate);
}

/// A submission to host queue `queue` was sent in one more group: an
/// `ExecuteCommandLists` and a fence signal (diagnostics).
pub(crate) fn marked(host_queue: usize) {
    tally::global((tally::WRITES, 12), tally::GROUPS + host_queue);
}

/// A write of work in flight met a wait for a memory value; `before_end`:
/// the write was at a mark before the end of that work (diagnostics).
pub(crate) fn met_at(before_end: bool) {
    let at = if before_end {
        tally::MET_EARLY
    } else {
        tally::MET_AT_END
    };
    tally::global((tally::WRITES, 12), at);
}

/// The counters behind the diagnostics report. Without the `diagnostics`
/// feature they are gone and counting does nothing.
#[cfg(feature = "diagnostics")]
mod tally {
    use std::sync::atomic::{AtomicU64, Ordering};

    // Per host queue.
    pub(super) const PREPARED: usize = 0;
    pub(super) const SENT: usize = 1;
    pub(super) const SENT_BESIDE: usize = 2;
    /// Six counters, one per `WHY_` reason.
    pub(super) const WAITS: usize = 3;
    /// Two: textures `untold` found, textures `bracketed` found.
    pub(super) const UNTOLD: usize = WAITS + 6;
    /// Three: by textures, by host copy ranges, by owned copies or objects.
    pub(super) const UNORDERED: usize = UNTOLD + 2;
    /// Three: all, with a wait for earlier work, whose first did other work.
    pub(super) const REPEATED: usize = UNORDERED + 3;
    const PER_QUEUE: usize = REPEATED + 3;

    // For the whole layer.
    /// Twelve: the `WRITE_` kinds (8), then the extra groups per host queue
    /// (2), then memory waits met early and at a flight's end.
    pub(super) const WRITES: usize = 0;
    pub(super) const GROUPS: usize = WRITES + 8;
    pub(super) const MET_EARLY: usize = GROUPS + 2;
    pub(super) const MET_AT_END: usize = MET_EARLY + 1;
    /// Six: the `SEND_` kinds.
    pub(super) const SENDS: usize = MET_AT_END + 1;
    pub(super) const SETTLES: usize = SENDS + 6;
    const GLOBAL: usize = SETTLES + 1;

    static BY_QUEUE: [[AtomicU64; PER_QUEUE]; 2] =
        [const { [const { AtomicU64::new(0) }; PER_QUEUE] }; 2];
    static TOTALS: [AtomicU64; GLOBAL] = [const { AtomicU64::new(0) }; GLOBAL];

    /// Adds `n` to counter `at` of the group of `len` counters from `from`
    /// for host queue `queue`. An `at` past the group panics, as indexing
    /// a group of its own would.
    pub(super) fn queue(queue: usize, (from, len): (usize, usize), at: usize, n: u64) {
        BY_QUEUE[queue][from..from + len][at].fetch_add(n, Ordering::Relaxed);
    }

    /// Counts one at `at` of the group of `len` layer-wide counters from
    /// `from`; an `at` past the group panics.
    pub(super) fn global((from, len): (usize, usize), at: usize) {
        TOTALS[from..from + len][at].fetch_add(1, Ordering::Relaxed);
    }

    /// Takes the counters in `range` of host queue `queue`, per frame.
    pub(super) fn take_queue<const N: usize>(queue: usize, from: usize, frames: f64) -> [f64; N] {
        std::array::from_fn(|n| {
            BY_QUEUE[queue][from + n].swap(0, Ordering::Relaxed) as f64 / frames
        })
    }

    /// Takes `N` of the layer-wide counters from `from`, per frame.
    pub(super) fn take_global<const N: usize>(from: usize, frames: f64) -> [f64; N] {
        std::array::from_fn(|n| TOTALS[from + n].swap(0, Ordering::Relaxed) as f64 / frames)
    }
}

#[cfg(not(feature = "diagnostics"))]
mod tally {
    pub(super) const PREPARED: usize = 0;
    pub(super) const SENT: usize = 0;
    pub(super) const SENT_BESIDE: usize = 0;
    pub(super) const WAITS: usize = 0;
    pub(super) const UNTOLD: usize = 0;
    pub(super) const UNORDERED: usize = 0;
    pub(super) const REPEATED: usize = 0;
    pub(super) const WRITES: usize = 0;
    pub(super) const GROUPS: usize = 0;
    pub(super) const MET_EARLY: usize = 0;
    pub(super) const MET_AT_END: usize = 0;
    pub(super) const SENDS: usize = 0;
    pub(super) const SETTLES: usize = 0;

    #[inline]
    pub(super) fn queue(_: usize, _: (usize, usize), _: usize, _: u64) {}

    #[inline]
    pub(super) fn global(_: (usize, usize), _: usize) {}
}

/// The diagnostics report's lines for the host queues, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    bottom_of_pipe_line(frames);
    let take = |q: usize| {
        let [prepared, sent, beside]: [f64; 3] = tally::take_queue(q, tally::PREPARED, frames);
        let whys: [f64; 6] = tally::take_queue(q, tally::WAITS, frames);
        let untold: [f64; 2] = tally::take_queue(q, tally::UNTOLD, frames);
        let unordered: [f64; 3] = tally::take_queue(q, tally::UNORDERED, frames);
        let repeated: [f64; 3] = tally::take_queue(q, tally::REPEATED, frames);
        ([prepared, sent, beside], whys, untold, unordered, repeated)
    };
    let (g, g_why, g_untold, g_unordered, g_repeated) = take(MAIN);
    let (k, k_why, k_untold, k_unordered, k_repeated) = take(COMPUTE);
    let [settles]: [f64; 1] = tally::take_global(tally::SETTLES, frames);
    let [
        readback_bytes,
        event_textures,
        mip_handles,
        object_textures,
        copies,
        tile_mappings,
    ]: [f64; 6] = tally::take_global(tally::SENDS, frames);
    let [g_prepared, g_sent, g_beside] = g;
    let [k_prepared, k_sent, k_beside] = k;
    let untold_text = |[ours, theirs]: [f64; 2]| {
        format!(
            "{ours:.1} textures of the submissions told to wait by them, moved to a copy layout for a copy back and \
             not written; {theirs:.1} of the flights waited for, moved to a copy layout for a copy back behind the \
             flight and not named by the submission"
        )
    };
    let (untold_g, untold_k) = (untold_text(g_untold), untold_text(k_untold));
    let all = |whys: &[f64; 6]| whys.iter().sum::<f64>();
    tracing::debug!(
        "  host queues per frame: graphics {:.1} submissions prepared, {:.1} sent with their lists, {:.1} of those \
         while compute work it was not told to wait for may still run; {:.1} waits for compute flights (title value \
         waits {:.1}, a texture or range both touch {:.1}, a send touching what a flight names {:.1}, could not tell \
         {:.1} ({untold_g}; of the waits asked for by the layer's sends: readback objects' bytes {:.1}, texture \
         events' uploads {:.1}, mip handles' copies {:.1}, uploads into texture objects {:.1}, sends to copies in \
         the card's memory and card copies {:.1}, tile mappings taken out {:.1}), a title list's wait for earlier \
         work {:.1}); {settles:.1} settles with compute flights in the air; compute {:.1} prepared, {:.1} sent, \
         {:.1} of those while graphics work it was not told to wait for may still run; {:.1} waits for the \
         graphics queue, each counted by what asked for the furthest (title value waits {:.1}, the sends ahead of \
         them {:.1}, a texture or range both touch {:.1}, could not tell {:.1} ({untold_k}), a title list's wait \
         for earlier work {:.1}, the relay's fetch of card copies' pieces {:.1}); title lists submitted again \
         with no reset since: graphics {:.1} ({:.1} with a wait for earlier work, {:.1} whose first submission \
         did other work, not run again), compute {:.1} ({:.1}, {:.1}); pairs the title's waits leave unordered \
         with one writing what the other touches (0 when the title's fences order everything its queues share; \
         the layer orders those it sees): a graphics submission against compute flights {:.1} by textures, {:.1} \
         by ranges of host copies, a compute submission against graphics flights {:.1}, {:.1}; such pairs where \
         both name a copy of memory the GPU owns or a buffer object (reads and writes not told apart; the layer \
         leaves those to the title's fences): {:.1}, {:.1}",
        g_prepared,
        g_sent,
        g_beside,
        all(&g_why),
        g_why[WAIT_FOR_TITLE],
        g_why[WHY_SHARED],
        g_why[WHY_SEND],
        g_why[WHY_UNTOLD],
        readback_bytes,
        event_textures,
        mip_handles,
        object_textures,
        copies,
        tile_mappings,
        g_why[WHY_SETUP],
        k_prepared,
        k_sent,
        k_beside,
        all(&k_why),
        k_why[WAIT_FOR_TITLE],
        k_why[WHY_SEND],
        k_why[WHY_SHARED],
        k_why[WHY_UNTOLD],
        k_why[WHY_SETUP],
        k_why[WHY_FETCH],
        g_repeated[0],
        g_repeated[1],
        g_repeated[2],
        k_repeated[0],
        k_repeated[1],
        k_repeated[2],
        g_unordered[0],
        g_unordered[1],
        k_unordered[0],
        k_unordered[1],
        g_unordered[2],
        k_unordered[2],
    );
}

/// The diagnostics report's line of the title's bottom-of-pipe writes, per
/// frame.
#[cfg(feature = "diagnostics")]
fn bottom_of_pipe_line(frames: f64) {
    let [
        values32,
        values64,
        gpu_clocks,
        system_clocks,
        at_waited,
        ended_lists,
        joined_before,
        no_list,
        graphics_groups,
        compute_groups,
        met_early,
        met_at_end,
    ]: [f64; 12] = tally::take_global(tally::WRITES, frames);
    tracing::debug!(
        "  the title's bottom-of-pipe writes per frame: 32-bit values {:.1}, 64-bit values {:.1}, the GPU clock \
         {:.1}, the system clock {:.1}; of the values, {:.1} to memory a value wait has named, of which the host \
         list ended there {:.1}, joined the host list before with nothing between {:.1}, left to the flight's end \
         for want of a host list {:.1}; groups submissions were sent in beyond one each (an ExecuteCommandLists \
         and a fence signal each): graphics {:.1}, compute {:.1}; memory waits met by a flight's write: by a mark \
         before the flight's end {:.1}, at its end {:.1}",
        values32,
        values64,
        gpu_clocks,
        system_clocks,
        at_waited,
        ended_lists,
        joined_before,
        no_list,
        graphics_groups,
        compute_groups,
        met_early,
        met_at_end,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_queue_names_and_pairs() {
        assert_eq!([other(MAIN), other(COMPUTE)], [COMPUTE, MAIN]);
        assert_eq!([name(MAIN), name(COMPUTE)], ["graphics", "compute"]);
        assert_eq!([for_kind(0), for_kind(2)], [MAIN, COMPUTE]);
    }

    /// Pinned before the rewrite: every index other files use, by value.
    #[test]
    fn pinned_indices() {
        assert_eq!([MAIN, COMPUTE], [0, 1]);
        assert_eq!(
            [
                WAIT_FOR_TITLE,
                WHY_SHARED,
                WHY_SEND,
                WHY_UNTOLD,
                WHY_SETUP,
                WHY_FETCH
            ],
            [0, 1, 2, 3, 4, 5]
        );
        assert_eq!(
            [
                SEND_READ_BACK_COPIES,
                SEND_EVENT_TEXTURES,
                SEND_MIP_HANDLES,
                SEND_OBJECT_TEXTURES,
                SEND_COPIES,
                SEND_TILES
            ],
            [0, 1, 2, 3, 4, 5]
        );
        assert_eq!(
            [
                WRITE_WORD32,
                WRITE_WORD64,
                WRITE_GPU_CLOCK,
                WRITE_SYSTEM_CLOCK,
                WRITE_WAITED,
                WRITE_ENDED,
                WRITE_JOINED,
                WRITE_NO_LIST
            ],
            [0, 1, 2, 3, 4, 5, 6, 7]
        );
    }

    /// Pinned before the rewrite: the host queue of each title queue kind
    /// (the test runs without `PEGASUS_ONE_QUEUE`), and the default
    /// hardware compute type (without `PEGASUS_ASYNC_COMPUTE_DIRECT`).
    #[test]
    fn pinned_kinds_and_compute_type() {
        let kinds: Vec<usize> = (0..6).map(for_kind).collect();
        assert_eq!(kinds, [0, 0, 1, 0, 0, 0]);
        assert_eq!(for_kind(u32::MAX), MAIN);
        assert_eq!(compute_type(), COMPUTE_TYPE);
        assert!(compute_is_true_compute());
        // Counting calls do nothing visible and do not panic in either build.
        record_hw_submit(3);
        record_hw_dispatch();
        record_hw_dxr_build();
        hw_compute_line(1.0);
        for q in [MAIN, COMPUTE] {
            repeated(q, true, false);
            submitted(q);
            sent(q, true);
            waited(q, WHY_FETCH);
            untold_textures(q, [1, 2], true);
            unordered(q, [1, 2, 3]);
            marked(q);
        }
        untold_send(SEND_TILES);
        settle_waited();
        for kind_or_fate in WRITE_WORD32..=WRITE_NO_LIST {
            write(kind_or_fate);
        }
        met_at(true);
        met_at(false);
        assert!(narrow_untold_waits_enabled());
        assert!(graphics_prelude_split_enabled());
        note_prelude_split();
        note_narrowed_wait();
        assert!(PRELUDE_SPLITS.load(Ordering::Relaxed) >= 1);
        assert!(NARROWED_WAITS.load(Ordering::Relaxed) >= 1);
    }
}
