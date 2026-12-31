//! Windows of title memory outside buffers: letting go of the ones nothing
//! uses any more, and the memory lines that report on them and on the
//! copies as a whole.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError};

use super::alive::{LIVE, read, zeroed};
use super::card::MAPPED;
use super::{LOOSE, POOL, Shadow};
#[cfg(feature = "diagnostics")]
use crate::watch::PAGE;

/// Windows let go since the start (0) and their bytes (1).
static LET_GO: [AtomicU64; 2] = zeroed();

impl Shadow {
    /// A window nothing needs, so it can go: it is not memory the GPU owns
    /// (that copy is the only home of its bytes), its table is the only
    /// holder of the copy (no list not yet reset, no heap pass, no compare
    /// of a submission has it), nothing asked for it for `idle_ms` and
    /// `frames` frames, and the copy is the only holder of its host buffer
    /// (no descriptor slot views it, `HostHeap::kept`, so no draw can
    /// still read it through an older slot). The reference count of the
    /// buffer is asked last, being the dearest.
    fn idle_window(self: &Arc<Self>, idle_ms: u64, frames: u64) -> bool {
        !self.gpu_only
            && Arc::strong_count(self) == 1
            && crate::host::long_ago(self.used.load(Ordering::Relaxed), idle_ms, frames)
            && crate::host::references(&self.buffer) == 1
    }
}

/// Lets go of the windows outside buffers that nothing uses any more
/// ([`Shadow::idle_window`]). They used to stay for good while the world's
/// streaming kept asking for new ones: 648 windows (2.8 GB) as the cutscene
/// began, 974 (4.3 GB) eight minutes on. A later read of the memory makes
/// and fills a new window. Called by the submitting thread before a
/// submission starts.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the first look to the last removal: windows are handed
        // out under this same lock, so none can be handed out meanwhile.
        let mut loose = LOOSE.lock().unwrap_or_else(PoisonError::into_inner);
        if loose.is_empty() {
            return;
        }
        let idle_ms = crate::resident::shadow_idle_ms(crate::host::available_physical_ram());
        // Every window is judged before any leaves the table: should a
        // judgement panic, the table is left whole and no window is dropped
        // outside `retire_for_reaper`.
        let idle_keys: Vec<(u64, u64)> = loose
            .iter()
            .filter(|&(_, window)| window.idle_window(idle_ms, IDLE_FRAMES))
            .map(|(&key, _)| key)
            .collect();
        let removed: Vec<Arc<Shadow>> = idle_keys
            .iter()
            .filter_map(|key| loose.remove(key))
            .collect();
        if !removed.is_empty() {
            super::lookup::set_loose_count(loose.len());
            super::lookup::bump_loose_stamp();
        }
        removed
    };
    if !gone.is_empty() {
        let count = gone.len();
        let kib = gone.iter().map(|window| window.len).sum::<u64>() >> 10;
        crate::host::trail(|| {
            format!(
                "sweep: {count} host copies of windows of title memory let go ({kib} KiB), held by no list and no slot"
            )
        });
    }
    for window in gone {
        let bytes = window.len;
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(bytes, Ordering::Relaxed);
        // The release itself waits, on the bounded reaper, for the
        // submissions in flight to finish; the submitting thread never
        // blocks on it.
        crate::host::retire_for_reaper(bytes as usize, window);
    }
}

/// Totals over windows given as (the copy's `Arc` address, its bytes, the
/// holders of the `Arc`, the references on its host buffer), each copy
/// counted once: how many and their bytes (0, 1); of those, the ones held
/// by more than their table (2, 3); and the ones a view slot shows (4, 5).
pub(super) fn windows_held(windows: impl Iterator<Item = (usize, u64, usize, u32)>) -> [u64; 6] {
    let mut once = HashSet::new();
    let mut totals = [0u64; 6];
    for (_, bytes, holders, references) in windows.filter(|window| once.insert(window.0)) {
        let classes = [true, holders > 1, references > 1];
        for (pair, counts) in classes.into_iter().enumerate() {
            if counts {
                totals[2 * pair] += 1;
                totals[2 * pair + 1] += bytes;
            }
        }
    }
    totals
}

/// Says whether a line paced by `gate` is due at `now`, and if so moves the
/// gate `every` milliseconds on; of threads racing for one line, one wins.
fn due(gate: &AtomicU64, now: u64, every: u64) -> bool {
    let next = gate.load(Ordering::Relaxed);
    now >= next
        && gate
            .compare_exchange(next, now + every, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

/// Whole MiB in `bytes`, rounded down.
fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

/// The memory line every build logs: at the first report and then once a
/// minute.
pub(crate) fn log_memory_line() {
    crate::watch::report_paths();
    let clwb = super::clwb::stats_snapshot();
    tracing::info!(
        "clwb totals: announced_calls={} announced_bytes={} tier2_hits={} tier2_bytes={} \
         shadows_promoted={} shadows_demoted={} drain_zero_skips={} drain_copied_bytes={} \
         verify_mismatches={}",
        clwb.announced_calls,
        clwb.announced_bytes,
        clwb.tier2_hits,
        clwb.tier2_bytes,
        clwb.shadows_promoted,
        clwb.shadows_demoted,
        clwb.drain_zero_skips,
        clwb.drain_copied_bytes,
        clwb.verify_mismatches,
    );
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if !due(&NEXT, crate::host::now_ms(), 60_000) {
        return;
    }
    let held_windows = {
        let loose = LOOSE.lock().unwrap_or_else(PoisonError::into_inner);
        let each = |copy: &Arc<Shadow>| {
            (
                Arc::as_ptr(copy) as usize,
                copy.len,
                Arc::strong_count(copy),
                crate::host::references(&copy.buffer),
            )
        };
        windows_held(loose.values().map(each))
    };
    let pooled_bytes: u64 = POOL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .map(|kept| kept.capacity() as u64)
        .sum();
    let [
        numbered_count,
        numbered_bytes,
        unnamed_count,
        unnamed_bytes,
        freed_count,
        freed_bytes,
    ] = crate::memory::held_counts();
    let (sent, landed) = crate::host::submission_marks();
    let retiring = crate::host::retire_backlog();
    let [alive, alive_bytes] = read(&LIVE);
    let (pooled_mb, in_flight) = (mb(pooled_bytes), sent.saturating_sub(landed));
    tracing::info!(
        "memory: process {} MB private and resident; host copies of title memory {alive} alive {} MB; placed \
         textures kept {}; snapshot buffers kept {pooled_mb} MB; submissions started and not finished \
         {in_flight}; objects waiting for one to finish {retiring}",
        mb(crate::host::resident_private_bytes()),
        mb(alive_bytes),
        crate::resource::placed_textures(),
    );
    let [
        window_count,
        window_bytes,
        held_count,
        held_bytes,
        shown_count,
        shown_bytes,
    ] = held_windows;
    let [let_go, let_go_bytes] = read(&LET_GO);
    tracing::info!(
        "  windows of title memory outside buffers {window_count} alive {} MB ({} MB mapped in the card's \
         memory), {held_count} of them {} MB held beside their table, {shown_count} of them {} MB shown by a \
         view slot, {let_go} let go so far {} MB",
        mb(window_bytes),
        mb(MAPPED[0].load(Ordering::Relaxed)),
        mb(held_bytes),
        mb(shown_bytes),
        mb(let_go_bytes),
    );
    tracing::info!(
        "  copies numbered for shaders that read title memory by address {numbered_count} alive {} MB, \
         {unnamed_count} of them {} MB named by none lately, {freed_count} held by nothing else let go so far \
         {} MB",
        mb(numbered_bytes),
        mb(unnamed_bytes),
        mb(freed_bytes),
    );
}

/// For the memory line: the windows let go since the start and their
/// bytes, then the sum over live windows of the span between the lowest
/// and highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked_span = |window: &Arc<Shadow>| {
        let [lowest, highest] = window
            .asked
            .each_ref()
            .map(|end| end.load(Ordering::Relaxed));
        highest.saturating_sub(lowest)
    };
    let asked_spans = LOOSE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .values()
        .map(asked_span)
        .sum();
    let [count, bytes] = read(&LET_GO);
    [count, bytes, asked_spans]
}

/// For the memory line, over the live windows: the bytes of their pages
/// ever copied from title memory (0; the rest of a window is memory the
/// host zeroed and nothing read, which a window cut to what is read would
/// not hold); the windows a descriptor slot shows and their bytes (1, 2;
/// they stay until the title writes the slot again); the windows a list or
/// a heap pass holds and their bytes (3, 4); the windows asked for without
/// a length (root views) and their bytes (5, 6).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use_counts() -> [u64; 7] {
    let mut totals = [0u64; 7];
    let loose = LOOSE.lock().unwrap_or_else(PoisonError::into_inner);
    for window in loose.values() {
        let copied = window.copied.lock().unwrap_or_else(PoisonError::into_inner);
        let pages_copied = copied.iter().filter(|&&asking| asking != 0).count() as u64;
        totals[0] += (pages_copied * PAGE as u64).min(window.len);
        let classes = [
            crate::host::references(&window.buffer) > 1,
            Arc::strong_count(window) > 1,
            window.unsized_asks.load(Ordering::Relaxed) > 0,
        ];
        for (class, counts) in classes.into_iter().enumerate() {
            if counts {
                totals[1 + 2 * class] += 1;
                totals[2 + 2 * class] += window.len;
            }
        }
        drop(copied);
    }
    totals
}

/// For the memory line: copies alive and their bytes; of them the windows
/// outside buffers and their bytes, each window once although it may sit
/// under several keys; and the snapshot buffers kept for reuse and the
/// bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let [windows, window_bytes, ..] = {
        let loose = LOOSE.lock().unwrap_or_else(PoisonError::into_inner);
        windows_held(
            loose
                .values()
                .map(|window| (Arc::as_ptr(window) as usize, window.len, 1, 1)),
        )
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(PoisonError::into_inner);
        (
            pool.len() as u64,
            pool.iter().map(|buffer| buffer.capacity() as u64).sum(),
        )
    };
    let [alive, alive_bytes] = read(&LIVE);
    [alive, alive_bytes, windows, window_bytes, kept, kept_bytes]
}
