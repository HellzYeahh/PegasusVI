//! What the allocator counts: per-frame tallies for its frame line, broken invariants, and the
//! arena bytes the system has committed.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The per-frame tallies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tally {
    /// Blocks handed out for CPU (virtual) and GPU (physical) chunks.
    CpuBlocks,
    GpuBlocks,
    /// Slot runs handed out, by class.
    CpuSlots,
    GpuSlots,
    /// Blocks and slot runs given back, by class.
    CpuBlocksBack,
    GpuBlocksBack,
    CpuSlotsBack,
    GpuSlotsBack,
    /// Small pages made, emptied, and made from a one-page block by a release of slots.
    NewSmallPages,
    EmptiedSmallPages,
    BlocksMadeSmall,
    /// Maps released with a slot count.
    Trims,
    /// Refusals: for the budget, maps undone, for want of room or a refused commit.
    OverBudget,
    MapsUndone,
    NoRoom,
    /// Blocks and small pages given back while a storage read still wrote them.
    Rested,
    /// System commits and decommits, and the nanoseconds spent in both.
    Commits,
    Decommits,
    SystemNanos,
    /// Questions whether a storage read writes a range, and the nanoseconds they took.
    ReadQuestions,
    ReadQuestionNanos,
}

const KINDS: usize = Tally::ReadQuestionNanos as usize + 1;

static PER_FRAME: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static BROKEN_SO_FAR: AtomicU64 = AtomicU64::new(0);
/// Arena bytes committed now.
static COMMITTED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn count(what: Tally, by: u64) {
    PER_FRAME[what as usize].fetch_add(by, Relaxed);
}

pub(super) fn committed(bytes: u64) {
    COMMITTED_BYTES.fetch_add(bytes, Relaxed);
}

pub(super) fn decommitted(bytes: u64) {
    COMMITTED_BYTES.fetch_sub(bytes, Relaxed);
}

/// Takes the tally of `what` since the last look, leaving 0.
#[cfg(test)]
pub(super) fn take(what: Tally) -> u64 {
    PER_FRAME[what as usize].swap(0, Relaxed)
}

/// Takes the count of broken invariants since the last look, leaving 0.
#[cfg(test)]
pub(super) fn take_breaches() -> u64 {
    BROKEN_SO_FAR.swap(0, Relaxed)
}

/// The allocator was asked something that contradicts what it holds: logged as an error (the
/// first [`SHOWN`] times, then once more to say the rest are only counted) and counted.
pub(super) fn breach(what: std::fmt::Arguments) {
    const SHOWN: u64 = 64;
    let before = BROKEN_SO_FAR.fetch_add(1, Relaxed);
    if before < SHOWN {
        tracing::error!(
            "streamed memory: {what} (a broken invariant of the allocator, {} so far)",
            before + 1
        );
    } else if before == SHOWN {
        tracing::error!(
            "streamed memory: from here on broken invariants are only counted, in the report"
        );
    }
}

/// The allocator's frame line, in every build, beside `crate::host`'s line of title memory
/// mapping changes. The tallies restart every call; the rest is only gathered when the line is
/// shown, so that a hidden line never takes the allocator's lock in a present or a streaming
/// worker.
pub(crate) fn line(frames: f64) {
    let arena_bytes = super::ARENA_BYTES.load(Relaxed);
    if arena_bytes == 0 {
        return;
    }
    let mut per_frame = [0f64; KINDS];
    for (index, value) in per_frame.iter_mut().enumerate() {
        *value = PER_FRAME[index].swap(0, Relaxed) as f64 / frames;
    }
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let f = |what: Tally| per_frame[what as usize];
    let (own, resting_now) = super::arena::own_count_and_resting();
    let addresses = super::title::get();
    // Read without the title's lock: only for the log.
    let title_used = super::title::read(addresses.bytes_used);
    let title_budget = super::title::read(addresses.byte_budget);
    let megabytes = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
    let base = super::WINDOW_BASE.load(Relaxed) as u64;
    let (placed, placed_bytes, lone_bytes) = crate::texevents::placed_in(base, arena_bytes as u64);
    tracing::debug!(
        "streamed memory a frame, by the layer's allocator: out {:.1} CPU and {:.1} GPU blocks, \
         {:.1} CPU and {:.1} GPU slot runs ({:.1} new small pages); back {:.1} CPU and {:.1} GPU \
         blocks, {:.1} CPU and {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, \
         {:.2} blocks turned small pages); refused {:.2} over budget, {:.2} maps undone, {:.2} \
         for room; {:.2} given back under a read (resting now: {}). In use {:.1} MB by the \
         layer's count and {:.1} MB by g_mem_stream_pool_used (budget {:.1} MB); committed \
         {:.1} MB ({:.1} commits, {:.1} decommits a frame, {:.3} ms in them); {:.1} questions \
         about storage reads, {:.3} ms. Textures placed in the arena: {} of {:.1} MB, {:.1} MB \
         on pages of their own; loaded textures' pages given up since the start {:.1} MB; \
         broken invariants since the start {}",
        f(Tally::CpuBlocks),
        f(Tally::GpuBlocks),
        f(Tally::CpuSlots),
        f(Tally::GpuSlots),
        f(Tally::NewSmallPages),
        f(Tally::CpuBlocksBack),
        f(Tally::GpuBlocksBack),
        f(Tally::CpuSlotsBack),
        f(Tally::GpuSlotsBack),
        f(Tally::EmptiedSmallPages),
        f(Tally::Trims),
        f(Tally::BlocksMadeSmall),
        f(Tally::OverBudget),
        f(Tally::MapsUndone),
        f(Tally::NoRoom),
        f(Tally::Rested),
        resting_now,
        megabytes(own),
        megabytes(title_used),
        megabytes(title_budget),
        megabytes(COMMITTED_BYTES.load(Relaxed)),
        f(Tally::Commits),
        f(Tally::Decommits),
        f(Tally::SystemNanos) / 1e6,
        f(Tally::ReadQuestions),
        f(Tally::ReadQuestionNanos) / 1e6,
        placed,
        megabytes(placed_bytes),
        megabytes(lone_bytes),
        megabytes(crate::mips::returned_bytes()),
        BROKEN_SO_FAR.load(Relaxed),
    );
}
