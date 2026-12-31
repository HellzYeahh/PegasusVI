//! Feeds the title's graphics heap into one buffer in the card's memory.
//!
//! The title keeps reading and writing its own memory. Its graphics heap
//! (one title buffer over the transient pool, the frame heaps and the
//! pools) gets a single card buffer that shaders bind; that buffer is the
//! layer's only copy of the heap (`crate::shadow`, the fed copy). When it is
//! made the whole range goes up once ([`fill`]). From then on the title-side
//! hooks report each range the title declares final ([`written`]): its
//! bytes are taken from title memory at once, on the reporting thread, and
//! a copy of them into the card buffer is queued. Before every host
//! submission the queued copies are handed to the copy queue
//! (`Host::copy_send`) and the submission's queue waits behind them
//! (`Host::behind_copies`).
//!
//! Nothing ever comes back from the card and nothing is compared: what the
//! card writes lives in the card buffer only, and the ranges only the card
//! writes (frame heaps 4 and 5, [`cards_own`]) are never a copy's target.
//! Where the card buffer is CPU-writable (ReBAR), announcements write it
//! directly instead (`crate::bar_memory`).
//!
//! The feed has no notion of the title's structures; the hooks turn what
//! the title calls into plain byte ranges.
//!
//! Diagnostics builds with `PEGASUS_HEAP_CHECK=1` also keep a model, in PC
//! memory, of every byte sent up, and compare title memory with it at each
//! flip ([`flipped`]) and at each list's submission over what the list's
//! binds read (`ChasedReads`); differing ranges are chased to the announcements
//! that later cover them. See `check`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Acquire, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

#[cfg(test)]
mod behaviour;
#[cfg(feature = "diagnostics")]
mod check;
#[cfg(any(test, feature = "diagnostics"))]
mod differ;
mod feed;
mod few;
mod gate;
mod tally;

#[cfg(feature = "diagnostics")]
pub(crate) use check::{Binding, ChasedReads, Released, Submitting, checking_feed, report};
pub use feed::written;
pub(crate) use feed::{fill, send, take_for_send, trim_uploads};
pub(crate) use tally::line;

/// Which of the title's announcements a range came from. It only picks the
/// counter row the range is added to, which is the explicit number here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedEvent {
    /// Cached heap memory written back.
    HeapWriteBack = 0,
    /// The flip of the frame heaps: what was allocated after the
    /// write-back job.
    FrameFlip = 1,
    /// A transient page given back.
    TransientGivenBack = 2,
    /// A transient page kept across a kick, up to its cursor.
    TransientKept = 3,
    /// A transient page its context retired but still holds, at the
    /// enqueue of lists that read it.
    TransientHeld = 4,
    /// The pool of material constants.
    MaterialConstants = 5,
    /// The pool of records.
    Records = 6,
    /// The instance lists filled by a view's finish job (frame heap 5).
    ViewInstances = 7,
    /// A write the layer itself made to title memory ([`layer_wrote`]).
    LayerWrite = 8,
}

/// How many kinds of [`FeedEvent`] there are.
const EVENTS: usize = FeedEvent::LayerWrite as usize + 1;

/// Every [`FeedEvent`], by counter row.
const ALL_EVENTS: [FeedEvent; EVENTS] = {
    use FeedEvent::*;
    [
        HeapWriteBack,
        FrameFlip,
        TransientGivenBack,
        TransientKept,
        TransientHeld,
        MaterialConstants,
        Records,
        ViewInstances,
        LayerWrite,
    ]
};

/// The counter row of `kind`.
#[inline]
const fn slot(kind: FeedEvent) -> usize {
    kind as usize
}

/// A named stretch of the heap's title memory, `[from, to)`, which the
/// check reports differences by ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct HeapRegion {
    pub name: &'static str,
    pub start: usize,
    pub end: usize,
}

/// Set when every title-side hook is installed ([`hooked`]).
static HOOKS_IN: AtomicBool = AtomicBool::new(false);

/// Set, once and for good, when the heap turns out not to be feedable
/// ([`refused`]).
static TURNED_DOWN: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all installed, so announcements will arrive.
/// Until this is called the heap is not fed.
pub fn hooks_installed() {
    HOOKS_IN.store(true, Relaxed)
}

/// Whether the heap is fed (or will be once its title buffer is asked
/// for). When false, a hook has nothing to report.
pub fn on() -> bool {
    HOOKS_IN.load(Relaxed) && !TURNED_DOWN.load(Acquire)
}

/// `crate::shadow` asks for a copy of the heap's title buffer
/// `[base, base + bytes)`: may it be the fed one? The first time the answer
/// is no, the reason is logged.
pub(crate) fn feeding(base: u64, bytes: u64) -> bool {
    let reason = if TURNED_DOWN.load(Acquire) {
        return false;
    } else if card_buffer_made() {
        return true;
    } else if !HOOKS_IN.load(Relaxed) {
        "the heap events' hooks, the title's statements that a range of the heap is \
         written, are not all in for this build (`apps/pegasus` `heap_events`)"
    } else if !crate::titleviews::shown(base as usize, bytes as usize) {
        "the runtime's views do not show all of its memory"
    } else {
        return true;
    };
    refused(base, bytes, reason);
    false
}

/// The heap stops being fed, because of `reason`: each title buffer in it
/// gets a host copy of its own like other title memory. Logged once.
pub(crate) fn refused(base: u64, bytes: u64, reason: &str) {
    let first = !TURNED_DOWN.swap(true, std::sync::atomic::Ordering::AcqRel);
    if first {
        tracing::warn!(
            "the title's graphics heap {base:#x}+{bytes:#x} is not fed, its buffers have host copies of their \
             own: {reason}"
        );
    }
}

/// Whether the card buffer exists yet ([`fill`]).
pub(crate) fn card_buffer_made() -> bool {
    BOUNDS.get().is_some()
}

/// A title buffer `[base, base + bytes)` in the graphics heap lies outside
/// the fed range, so it gets a host copy of its own. Logged once: the heap
/// has one title buffer covering all of it, and that one is fed.
pub(crate) fn beside(base: u64, bytes: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {base:#x}+{bytes:#x} outside the fed heap's range has a \
             host copy of its own (said once)"
        );
    });
}

/// A title address range published once and read without a lock: the
/// start is stored before the end, and an end of zero means not yet.
struct Bounds {
    lo: AtomicU64,
    hi: AtomicU64,
}

impl Bounds {
    const fn new() -> Bounds {
        Bounds {
            lo: AtomicU64::new(0),
            hi: AtomicU64::new(0),
        }
    }

    /// Sets `[lo, hi)`; whoever then sees `hi` sees `lo` too.
    fn publish(&self, lo: u64, hi: u64) {
        self.lo.store(lo, std::sync::atomic::Ordering::Release);
        self.hi.store(hi, std::sync::atomic::Ordering::Release);
        crate::shadow::bump_barrier_epoch();
    }

    /// `[lo, hi)`, once published.
    #[inline]
    fn get(&self) -> Option<(u64, u64)> {
        let hi = self.hi.load(Acquire);
        if hi == 0 {
            return None;
        }
        Some((self.lo.load(Acquire), hi))
    }
}

/// The heap's title range, published when its card buffer is made.
static BOUNDS: Bounds = Bounds::new();

/// The fed copy, set once just before [`BOUNDS`] is published and kept for
/// the run, so anything made on its buffer needs no reference of its own.
static FED_COPY: OnceLock<Arc<Shadow>> = OnceLock::new();

/// Raised while copies wait for a submission; looked at on every one.
static WAITING: AtomicBool = AtomicBool::new(false);

/// The title's transient pool, `[from, to)`: the flip check leaves it out.
static TRANSIENT: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The title's transient pool is title memory `[pool.0, pool.1)`, which the
/// flip check skips ([`flipped`]).
pub fn transient_pool(pool: (usize, usize)) {
    let [from, to] = &TRANSIENT;
    from.store(pool.0 as u64, Relaxed);
    to.store(pool.1 as u64, Relaxed);
}

/// Whether title memory `[address, address + bytes)` lies inside the fed
/// heap. Two atomic loads, no lock.
pub(crate) fn holds(address: u64, bytes: u64) -> bool {
    BOUNDS
        .get()
        .is_some_and(|(lo, hi)| address >= lo && address.saturating_add(bytes) <= hi)
}

/// Published `[lo, hi)` title virtual address bounds of the fed graphics heap,
/// if active. Two atomic loads, no lock.
#[inline]
pub(crate) fn fed_bounds() -> Option<(u64, u64)> {
    BOUNDS.get()
}

/// Whether `[lo, hi)` shares any byte with the fed heap's title address range.
/// Two atomic loads, no lock.
#[inline]
pub(crate) fn overlaps(lo: u64, hi: u64) -> bool {
    if lo >= hi {
        return false;
    }
    BOUNDS
        .get()
        .is_some_and(|(fed_lo, fed_hi)| lo < fed_hi && hi > fed_lo)
}

/// The fed copy, borrowed for the run, when title memory
/// `[address, address + bytes)` lies inside the fed heap.
pub(crate) fn copy_holding(address: u64, bytes: u64) -> Option<&'static Arc<Shadow>> {
    if holds(address, bytes) {
        FED_COPY.get()
    } else {
        None
    }
}

/// The fed copy, as a new reference, when it holds title memory
/// `[address, address + bytes)`: another title buffer inside the heap
/// shares it.
pub(crate) fn holding(address: u64, bytes: u64) -> Option<Arc<Shadow>> {
    copy_holding(address, bytes).cloned()
}

/// The card buffer with the title range it mirrors (start, bytes), once
/// made. No lock: the copy is set before the range is published.
pub(crate) fn card_copy() -> Option<(ID3D12Resource, u64, u64)> {
    let (lo, hi) = BOUNDS.get()?;
    let copy = FED_COPY.get()?;
    Some((copy.buffer.clone(), lo, hi - lo))
}

/// Lock-free, zero-COM-refcount identity of the fed graphics-heap card buffer:
/// `(FED_COPY.buffer.as_raw() as u64, title_lo, title_bytes)`.
#[inline]
pub(crate) fn fed_buffer_id() -> Option<(u64, u64, u64)> {
    let (lo, hi) = BOUNDS.get()?;
    let copy = FED_COPY.get()?;
    let id = windows::core::Interface::as_raw(&copy.buffer) as u64;
    (id != 0).then_some((id, lo, hi.saturating_sub(lo)))
}

/// Result of checking whether a DAG wave barrier `res_id` targets the fed
/// graphics heap (whose typed-view grid aliases must also be synchronized on
/// adapters emitting scoped `D3D12_BUFFER_BARRIER`s).
pub(crate) enum FedWaveExpansion {
    NotFed,
    Exact(crate::shadow::ResolvedBuffers),
    FallbackGlobal,
}

/// Expands a scoped wave barrier targeting `FED_COPY.buffer` to include every
/// placed `grid.placed_by_line` typed-view alias resource in `FED_COPY`.
pub(crate) fn expand_fed_wave_barrier(res_id: u64) -> FedWaveExpansion {
    let Some(copy) = FED_COPY.get() else {
        return FedWaveExpansion::NotFed;
    };
    if windows::core::Interface::as_raw(&copy.buffer) as u64 != res_id {
        return FedWaveExpansion::NotFed;
    }
    let mut out = crate::shadow::ResolvedBuffers::default();
    if copy.collect_barrier_resources(&mut out, 4) {
        FedWaveExpansion::Exact(out)
    } else {
        FedWaveExpansion::FallbackGlobal
    }
}

/// The layer wrote title memory `[address, address + bytes)` itself, on the
/// CPU: a value a title list writes once it ran, card bytes put back, a
/// title copy done in memory (`crate::watch::our_write`,
/// `crate::queue::Written`). Title memory is the truth for every byte the
/// CPU writes, so the part inside the fed heap goes up like an
/// announcement.
pub(crate) fn layer_wrote(address: usize, bytes: usize) {
    let Some((lo, hi)) = BOUNDS.get() else { return };
    let overlaps = (address as u64) < hi && address.saturating_add(bytes) as u64 > lo;
    if overlaps {
        written(address, bytes, FeedEvent::LayerWrite);
    }
}

/// The title ranges only the card writes (frame heaps 4 and 5) are now
/// `card_written`; announcements skip them ([`written`]). The hooks report
/// them at each frame flip.
pub fn cards_own(card_written: &[(usize, usize)]) {
    let normal = few::joined(card_written);
    crate::bar_memory::direct_feed().set_cards_own(&normal);
    feed::feed().card_only = normal;
}

/// Lock-free check for whether `[from, to)` overlaps any GPU-owned `cards_own`
/// range inside the fed graphics heap (frame heaps 4 and 5).
#[inline]
pub(crate) fn touches_card_only(from: usize, to: usize) -> bool {
    crate::bar_memory::direct_feed().touches_cards_own(from, to)
}

/// The heap's named parts are now `parts` (the frame heaps' buffers and
/// the pools, as the hooks know them); the check reports differing bytes by
/// part. The hooks report them at each frame flip.
pub fn regions(parts: &[HeapRegion]) {
    #[cfg(feature = "diagnostics")]
    checking_feed().then(|| check::name_parts(parts));
    #[cfg(not(feature = "diagnostics"))]
    let _ = parts;
}

/// The title's frame heaps flipped, after the flip's own [`written`] calls.
/// With the check this compares title memory with what went up and moves
/// the chased ranges on (`check`).
pub fn heaps_flipped() {
    #[cfg(feature = "diagnostics")]
    {
        crate::passrec::note_flip();
        if checking_feed() && self::on() {
            check::at_flip();
        }
    }
}

/// Whether copies wait for the next submission ([`send`]).
pub(crate) fn copies_waiting() -> bool {
    WAITING.load(Acquire)
}
