//! Doubts and tallies of the mip handles.
//!
//! A doubt is an assumption about the title that this module is built on
//! and found false at run time. Every build counts them and logs each kind
//! the first time it is seen; the periodic line repeats the totals whenever
//! one of them grew. Tallies are per-frame activity counts, kept only in
//! diagnostics builds.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

/// The assumptions that can be seen to fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Doubt {
    Unknown,
    Stale,
    OtherDesc,
    OffBuffer,
    Unlanded,
    Misplaced,
    NoChange,
    OtherKind,
    WritingLayout,
    Mapped,
    InChunk,
    ReadObject,
    NotRead,
    NotGiven,
    KeptUnnamed,
    KeptOtherDesc,
    KeptRead,
    KeptDifferent,
    KeptNoBudget,
}

const DOUBT_KINDS: usize = Doubt::KeptNoBudget as usize + 1;

impl Doubt {
    fn label(self) -> &'static str {
        match self {
            Doubt::Unknown => "a value that names no handle this layer gave out",
            Doubt::Stale => "a handle named again after it was released",
            Doubt::OtherDesc => "a view or resource object whose description is not the handle's",
            Doubt::OffBuffer => {
                "a read landing beyond a transient buffer, on a handle value, or over bytes it already filled"
            }
            Doubt::Unlanded => {
                "levels used or released before all their reads arrived, or a read that failed"
            }
            Doubt::Misplaced => {
                "read or loaded bytes that do not match where the layout puts a level"
            }
            Doubt::NoChange => "a read or an issue while the handle had no change waiting",
            Doubt::OtherKind => "a mip-handle call given a loaded handle, or the other way round",
            Doubt::WritingLayout => {
                "a resource object at a loaded handle requested in a writing layout"
            }
            Doubt::Mapped => "a resource object at a loaded handle was mapped by the title",
            Doubt::InChunk => {
                "a texture view or object inside a resource chunk of the streaming arena (expected never)"
            }
            Doubt::ReadObject => "the CPU asked for a loaded texture that has a resource object",
            Doubt::NotRead => "a level of a loaded texture could not be produced for the CPU",
            Doubt::NotGiven => "pages of loaded textures the system refused to take back",
            Doubt::KeptUnnamed => "a mip texture without a content name, so it is never kept",
            Doubt::KeptOtherDesc => "a stored name whose texture has a different description",
            Doubt::KeptRead => "a read issued for a change the store already answered",
            Doubt::KeptDifferent => {
                "re-detiled bytes differ from the stored texture's (PEGASUS_KEPT_CHECK; expected 0)"
            }
            Doubt::KeptNoBudget => "the card reports no memory budget, so nothing is kept",
        }
    }
}

static DOUBTED: [AtomicU64; DOUBT_KINDS] = [const { AtomicU64::new(0) }; DOUBT_KINDS];

/// Counts `kind`; the first time logs it with `detail`.
pub(super) fn doubt(kind: Doubt, detail: impl FnOnce() -> String) {
    let before = DOUBTED[kind as usize].fetch_add(1, Relaxed);
    if before == 0 {
        let text = detail();
        tracing::warn!(
            "mip handles: assumption broken: {}: {text} (logged once; the totals appear in \"mip handles: broken assumptions\")",
            kind.label()
        );
    }
}

/// How often `kind` was seen since the start.
#[cfg(test)]
pub(super) fn doubted(kind: Doubt) -> u64 {
    DOUBTED[kind as usize].load(Relaxed)
}

/// Per-frame activity, diagnostics builds only.
#[derive(Clone, Copy)]
pub(super) enum Tally {
    WholeOut,
    InPlaceOut,
    Grown,
    Shrunk,
    ReleasedMips,
    Reads,
    ReadBytes,
    DetiledBytes,
    CardCopies,
    CardBytes,
    ViewsWritten,
    DeviceViews,
    Exchanged,
    Remade,
    ObjectsAsked,
    NoUploadMemory,
    SlicesNotDetiled,
    LoadedOut,
    LoadedReleased,
    LoadedBytes,
    Unnamed,
    ObjectsMade,
    ImagesFromUpload,
    ImagesFromCard,
    WaitMicros,
    DiscardedBytes,
    ResetBytes,
    SharedBytes,
    OutsideArena,
    OutsideBytes,
    NotesUnused,
    FromShown,
    FromKept,
    NotFound,
    ReadsSaved,
    ReadBytesSaved,
    KeptNew,
    DroppedKept,
    DroppedBytes,
    Superseded,
    NotIndexed,
    PiecesCompared,
    Different,
    Uncompared,
}

const TALLIES: usize = Tally::Uncompared as usize + 1;

static FRAME: [AtomicU64; TALLIES] = [const { AtomicU64::new(0) }; TALLIES];

#[inline]
pub(super) fn tally(what: Tally, by: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[what as usize].fetch_add(by, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, by, &FRAME);
}

/// The drain rebuilt `n` descriptor slots that show a handle
/// (`Host::texture_send`).
pub(crate) fn remade(rebuilt: u64) {
    tally(Tally::Remade, rebuilt);
}

/// The periodic report (next to the allocator's in `crate::host`): per-frame
/// activity in diagnostics builds, and in every build the broken
/// assumptions whenever their total moved.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    per_frame(frames);
    #[cfg(not(feature = "diagnostics"))]
    let _per_frame_is_diagnostics_only = frames;
    static LAST_TOTAL: AtomicU64 = AtomicU64::new(0);
    let counts: Vec<u64> = DOUBTED.iter().map(|c| c.load(Relaxed)).collect();
    let total: u64 = counts.iter().sum();
    if LAST_TOTAL.swap(total, Relaxed) == total {
        return;
    }
    let mut parts = Vec::new();
    for (index, &seen) in counts.iter().enumerate() {
        if seen != 0 {
            parts.push(format!("{} {seen}", ALL_DOUBTS[index].label()));
        }
    }
    tracing::warn!(
        "mip handles: broken assumptions so far (each logged once): {}",
        parts.join("; ")
    );
}

const ALL_DOUBTS: [Doubt; DOUBT_KINDS] = [
    Doubt::Unknown,
    Doubt::Stale,
    Doubt::OtherDesc,
    Doubt::OffBuffer,
    Doubt::Unlanded,
    Doubt::Misplaced,
    Doubt::NoChange,
    Doubt::OtherKind,
    Doubt::WritingLayout,
    Doubt::Mapped,
    Doubt::InChunk,
    Doubt::ReadObject,
    Doubt::NotRead,
    Doubt::NotGiven,
    Doubt::KeptUnnamed,
    Doubt::KeptOtherDesc,
    Doubt::KeptRead,
    Doubt::KeptDifferent,
    Doubt::KeptNoBudget,
];

#[cfg(feature = "diagnostics")]
fn per_frame(frames: f64) {
    use Tally as T;
    let rate: Vec<f64> = FRAME
        .iter()
        .map(|c| c.swap(0, Relaxed) as f64 / frames)
        .collect();
    let n = |t: T| rate[t as usize];
    let megabytes = |t: T| rate[t as usize] / 1e6;
    if rate.iter().any(|&r| r > 0.0) {
        let (handles, buffers) = super::census_of_handles();
        tracing::debug!(
            "mip handles, per frame: out {:.2} whole and {:.2} in place; grown {:.2}, shrunk {:.2}; released {:.2}; \
             reads {:.2} ({:.2} MB); detiled {:.2} MB, {:.2} reads lacked upload memory, {:.2} slices failed to \
             detile; card copies {:.1} subresources ({:.2} MB); views {:.1}, {:.2} of them via device 0x230; \
             textures swapped {:.2}, slots rebuilt {:.1}; objects requested at a handle {:.2}; live: {handles} \
             handles, {buffers} buffers awaiting bytes",
            n(T::WholeOut),
            n(T::InPlaceOut),
            n(T::Grown),
            n(T::Shrunk),
            n(T::ReleasedMips),
            n(T::Reads),
            megabytes(T::ReadBytes),
            megabytes(T::DetiledBytes),
            n(T::NoUploadMemory),
            n(T::SlicesNotDetiled),
            n(T::CardCopies),
            megabytes(T::CardBytes),
            n(T::ViewsWritten),
            n(T::DeviceViews),
            n(T::Exchanged),
            n(T::Remade),
            n(T::ObjectsAsked),
        );
        let card_reads = n(T::ImagesFromCard).max(f64::MIN_POSITIVE);
        tracing::debug!(
            "loaded handles, per frame: out {:.2}, released {:.2} ({:.2} unnamed at birth); detiled while placing \
             {:.2} MB; objects made at a handle {:.2}; level images from upload memory {:.2}, from the card {:.2} \
             ({:.3} ms wait each); pages returned {:.3} MB ({:.3} discarded, {:.3} reset); bytes on shared pages \
             {:.3} MB; outside the arena {:.2} ({:.3} MB); notes left unused {:.2}",
            n(T::LoadedOut),
            n(T::LoadedReleased),
            n(T::Unnamed),
            megabytes(T::LoadedBytes),
            n(T::ObjectsMade),
            n(T::ImagesFromUpload),
            n(T::ImagesFromCard),
            n(T::WaitMicros) / 1e3 / card_reads,
            megabytes(T::DiscardedBytes) + megabytes(T::ResetBytes),
            megabytes(T::DiscardedBytes),
            megabytes(T::ResetBytes),
            megabytes(T::SharedBytes),
            n(T::OutsideArena),
            megabytes(T::OutsideBytes),
            n(T::NotesUnused),
        );
    }
    let (kept, kept_bytes, stored) = super::stock::census();
    let moved = [
        T::FromShown,
        T::FromKept,
        T::NotFound,
        T::KeptNew,
        T::DroppedKept,
        T::PiecesCompared,
        T::Uncompared,
    ];
    if kept == 0 && moved.iter().all(|&t| n(t) == 0.0) {
        return;
    }
    let card = crate::cardmem::figures().map_or_else(
        || "not reported".to_owned(),
        |figures| {
            let wanted_free = (figures.in_use + figures.heap_headroom())
                .saturating_sub(figures.working_ceiling());
            let heaps = crate::texheap::pool_bytes().map_or_else(String::new, |[size, taken]| {
                format!(
                    "; host texture heaps {} MB with {} MB free ({} MB of free space wanted now)",
                    size >> 20,
                    size.saturating_sub(taken) >> 20,
                    wanted_free >> 20
                )
            });
            let mb = |bytes: u64| bytes >> 20;
            format!(
                "{} MB used, target {} MB (budget {} MB, reserve {} MB){heaps}",
                mb(figures.in_use),
                mb(figures.working_ceiling()),
                mb(figures.budget_bytes),
                mb(figures.heap_headroom())
            )
        },
    );
    tracing::debug!(
        "kept mip textures, per frame: answered from a shown texture {:.2}, from a kept one {:.2}, missed {:.2}; \
         reads skipped {:.2} ({:.2} MB); kept {:.2}, dropped for the ceiling {:.2} ({:.2} MB), replaced by a fresh \
         copy {:.2}, fresh copies left out of the index {:.2}; check: {:.1} pieces compared, {:.2} differed \
         (expected 0), {:.1} had nothing to compare; now {kept} kept ({:.1} MB) and {} shown; card: {card}",
        n(T::FromShown),
        n(T::FromKept),
        n(T::NotFound),
        n(T::ReadsSaved),
        megabytes(T::ReadBytesSaved),
        n(T::KeptNew),
        n(T::DroppedKept),
        megabytes(T::DroppedBytes),
        n(T::Superseded),
        n(T::NotIndexed),
        n(T::PiecesCompared),
        n(T::Different),
        n(T::Uncompared),
        kept_bytes as f64 * 1e-6,
        stored.saturating_sub(kept),
    );
}
