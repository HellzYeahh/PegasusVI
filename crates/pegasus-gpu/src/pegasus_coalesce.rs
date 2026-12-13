//! Clean-room PegasusVI 2.0 Command-List & Enhanced-Barrier Coalescing (`pegasus_coalesce`).
//!
//! Eliminates two major sources of GPU command-list fragmentation (`list start` overhead
//! and redundant driver submissions across ~190-215 title lists/frame):
//!
//! 1. **Shadow-Capture + Lazy-Close Barrier Fusion:**
//!    RAGE records ~95-110 tiny `BARRIER_ONLY` setup command lists per frame immediately
//!    preceding parallel worker command lists (`[REAL_k, BARRIER_ONLY_{k+1}, REAL_{k+1}, ...]`).
//!    During recording:
//!    - Pure enhanced-barrier calls (`barriers::title_groups` without depth-twin passes)
//!      are recorded onto the list as usual AND shadow-captured into `ListCoalesce::pending`.
//!    - Non-empty real title lists defer `ID3D12GraphicsCommandList::Close()` (`deferred_close`)
//!      from title `Close()` until `Host::submit`, while `BARRIER_ONLY` and empty lists close
//!      immediately (keeping allocator count tight).
//!    - At `Host::submit`, any `BARRIER_ONLY` list(s) following an open `REAL` list fold
//!      their pending barriers directly onto the tail of that preceding open `REAL` list —
//!      deduplicating/coalescing global barriers across lists and splitting `Barrier()` calls
//!      only if two folded lists touch the same texture resource — then close the `REAL` list
//!      once. The folded `BARRIER_ONLY` command lists are never submitted to `ExecuteCommandLists`,
//!      while remaining in `runs` so `layouts_submitted()`, `QueueReach`, resource lifetimes,
//!      and allocator resets remain 100% exact.
//!
//! 2. **Zero-GPU-Work (`WRITE_ONLY`) Command-List Skipping:**
//!    Title lists that carry only CPU-landed bottom-of-pipe `deferred.writes` (and zero GPU
//!    commands, zero barriers, zero queries, and `!closes_at_write()`) are skipped from
//!    `ExecuteCommandLists` while still landing their writes when the flight completes.
//!
//! Multi-hardware & safety guarantees:
//! - 100% vendor-neutral standard D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7`);
//!   works identically on NVIDIA, AMD (Windows & RADV/Proton), and Intel Arc.
//! - Zero duplicate-subresource texture barriers within a single `Barrier()` call
//!   (D3D12 Debug Layer clean).
//! - Automatically disabled during PIX captures (`pix::capturing()`), synchronous
//!   submissions (`!sent_ahead`), and controllable via `PEGASUS_OPT_COALESCE_LISTS=0`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7;

use crate::barriers::{self, GlobalBarrier, TextureBarrier};

/// Buffered enhanced-barrier payload shadow-captured from pure `barriers::title_groups`
/// calls on a title command list.
///
/// # Safety
/// Every raw `ID3D12Resource` pointer inside `textures` borrows a host texture whose
/// `Arc<HostTexture>` is held alive in the owning `HostList::named` until the list is
/// reset or released after its GPU flight lands.
#[derive(Default)]
struct PendingBarriers {
    globals: Vec<GlobalBarrier>,
    textures: Vec<TextureBarrier>,
}

// SAFETY: `TextureBarrier.texture` is an immutable borrowed `ID3D12Resource*` kept alive by
// the owning `HostList::named` map (which is `Send + Sync`) for the lifetime of the
// recording and submission flight.
unsafe impl Send for PendingBarriers {}
// SAFETY: protected by `Mutex<PendingBarriers>` inside `ListCoalesce`.
unsafe impl Sync for PendingBarriers {}

/// Per-`HostList` coalescing and lazy-close lifecycle state.
pub(crate) struct ListCoalesce {
    /// True while the underlying `ID3D12GraphicsCommandList` is closed.
    host_closed: AtomicBool,
    /// True when title `Close()` left the D3D12 list open for submit-time barrier fusion.
    deferred_close: AtomicBool,
    /// True if a non-coalesceable GPU command (legacy barrier, `barriers::wait`,
    /// `barriers::sync_wait`, depth-twin pass, etc.) was recorded on this list.
    non_pure_barrier: AtomicBool,
    /// Fast lock-free flag indicating `pending` is non-empty.
    has_pending: AtomicBool,
    /// Shadow-captured enhanced barriers from `barriers::title_groups`.
    pending: Mutex<PendingBarriers>,
}

impl ListCoalesce {
    pub(crate) fn new(initially_closed: bool) -> Self {
        Self {
            host_closed: AtomicBool::new(initially_closed),
            deferred_close: AtomicBool::new(false),
            non_pure_barrier: AtomicBool::new(false),
            has_pending: AtomicBool::new(false),
            pending: Mutex::default(),
        }
    }

    #[inline]
    pub(crate) fn is_host_closed(&self) -> bool {
        self.host_closed.load(Ordering::Acquire)
    }

    /// Transitions `host_closed` from `false` to `true`; returns `true` iff this call
    /// owns closing the underlying D3D12 command list.
    #[inline]
    pub(crate) fn claim_close(&self) -> bool {
        !self.host_closed.swap(true, Ordering::AcqRel)
    }

    #[inline]
    pub(crate) fn mark_opened(&self) {
        self.host_closed.store(false, Ordering::Release);
        self.deferred_close.store(false, Ordering::Relaxed);
        self.non_pure_barrier.store(false, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn set_deferred_close(&self, on: bool) {
        self.deferred_close.store(on, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_deferred_open(&self) -> bool {
        self.deferred_close.load(Ordering::Acquire) && !self.host_closed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_non_pure_barrier(&self) {
        self.non_pure_barrier.store(true, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn is_non_pure_barrier(&self) -> bool {
        self.non_pure_barrier.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn has_pending_barriers(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Shadow-captures a `barriers::title_groups` batch while the list is still a
    /// `BARRIER_ONLY` candidate.
    pub(crate) fn capture_barriers(&self, globals: &[GlobalBarrier], textures: &[TextureBarrier]) {
        if globals.is_empty() && textures.is_empty() {
            return;
        }
        if self.non_pure_barrier.load(Ordering::Relaxed) {
            return;
        }
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // If two `Barrier` calls on the same list touch the same texture resource,
        // avoid flattening them into one `PendingBarriers` slice so we never emit
        // duplicate subresource transitions in one `Barrier()` call.
        if !p.textures.is_empty() && has_texture_overlap(&p.textures, textures) {
            p.globals.clear();
            p.textures.clear();
            self.has_pending.store(false, Ordering::Release);
            self.non_pure_barrier.store(true, Ordering::Relaxed);
            return;
        }
        p.globals.extend_from_slice(globals);
        p.textures.extend_from_slice(textures);
        self.has_pending.store(true, Ordering::Release);
    }

    /// Drops any shadow-captured barriers (e.g. once the list is known to be a real list).
    pub(crate) fn drop_pending(&self) {
        if self.has_pending.swap(false, Ordering::AcqRel) {
            let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            p.globals.clear();
            p.textures.clear();
        }
    }

    /// Resets per-recording coalescing state (called from `HostList::forget_recording`).
    pub(crate) fn clear_recording(&self) {
        self.deferred_close.store(false, Ordering::Relaxed);
        self.non_pure_barrier.store(false, Ordering::Relaxed);
        self.drop_pending();
    }

    /// Appends this list's captured barriers into `accum`, flushing `accum` onto `target`
    /// first if merging would create duplicate texture-resource entries in one `Barrier()`.
    pub(crate) fn fold_into(
        &self,
        target: &ID3D12GraphicsCommandList7,
        compute: bool,
        accum: &mut BarrierBatch,
    ) {
        if !self.has_pending.load(Ordering::Acquire) {
            return;
        }
        let p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        accum.push_or_flush(target, compute, &p.globals, &p.textures);
    }
}

/// Submit-time barrier accumulator attached to the currently open preceding command list.
#[derive(Default)]
pub(crate) struct BarrierBatch {
    globals: Vec<GlobalBarrier>,
    textures: Vec<TextureBarrier>,
}

// SAFETY: `TextureBarrier.texture` is an immutable borrowed `ID3D12Resource*` kept alive by
// the owning `HostList::named` map for the full duration of the submission flight (never
// recycled until `final_fence` completes on the GPU, strictly after `DeferredClose::finish`).
unsafe impl Send for BarrierBatch {}

/// One deferred `Barrier()` + `HostList::finish_close()` job produced by `Host::gather`
/// and finalized right before `ExecuteCommandLists` — offloaded onto `pegasus-submit`
/// for async late graphics submissions so `Host::gather` returns immediately without
/// blocking RAGE's submitting thread on D3D12 command-list finalization.
///
/// # Safety
/// `list` points to a `HostList` inside `execute_late`'s `Vec<Detached>` whose heap buffer
/// is moved intact into `SentAhead::lists` and never resized or recycled until `final_fence`
/// completes on the GPU (strictly after `pegasus-submit` runs [`Self::finish`] and signals
/// `final_fence`). Every `TextureBarrier` in `barriers` borrows an immutable host texture
/// kept alive by the owning `BARRIER_ONLY` `HostList::named` inside the same `SentAhead`.
pub(crate) struct DeferredClose {
    list: *const crate::host::HostList,
    barriers: BarrierBatch,
    finished: bool,
}

// SAFETY: see struct doc; `HostList::finish_close` and D3D12 `Barrier()`/`Close()` are
// thread-safe across distinct lists and complete before `ExecuteCommandLists`.
unsafe impl Send for DeferredClose {}

impl DeferredClose {
    #[inline]
    pub(crate) fn new(list: &crate::host::HostList, barriers: BarrierBatch) -> Self {
        Self {
            list: std::ptr::from_ref(list),
            barriers,
            finished: false,
        }
    }

    #[inline]
    pub(crate) fn matches(&self, target: &crate::host::HostList) -> bool {
        std::ptr::eq(self.list, target)
    }

    #[inline]
    fn finish_in_place(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        // SAFETY: `list` strictly outlives `self` (see struct doc).
        let hl = unsafe { &*self.list };
        if !self.barriers.is_empty() {
            self.barriers.flush(&hl.list_v7, hl.is_compute_type());
        }
        hl.finish_close();
    }

    #[inline]
    pub(crate) fn finish(mut self) {
        self.finish_in_place();
    }

    #[inline]
    pub(crate) fn finish_all(items: Vec<Self>) {
        for item in items {
            item.finish();
        }
    }
}

impl Drop for DeferredClose {
    fn drop(&mut self) {
        self.finish_in_place();
    }
}

impl BarrierBatch {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.textures.is_empty()
    }

    /// Appends `(globals, textures)` into this batch; if `textures` shares any host
    /// `ID3D12Resource` pointer with already-buffered texture barriers, flushes the
    /// current batch onto `target` first so every `Barrier()` call remains strictly
    /// duplicate-free for the D3D12 Debug Layer.
    pub(crate) fn push_or_flush(
        &mut self,
        target: &ID3D12GraphicsCommandList7,
        compute: bool,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
    ) {
        if globals.is_empty() && textures.is_empty() {
            return;
        }
        if !self.textures.is_empty() && has_texture_overlap(&self.textures, textures) {
            self.flush(target, compute);
        }
        self.globals.extend_from_slice(globals);
        self.textures.extend_from_slice(textures);
    }

    /// Coalesces accumulated global barriers and emits a single `ID3D12GraphicsCommandList7::Barrier`
    /// call onto `target`.
    pub(crate) fn flush(&mut self, target: &ID3D12GraphicsCommandList7, compute: bool) {
        if self.is_empty() {
            return;
        }
        if crate::perf_flags::opt_barrier_diet() {
            coalesce_globals(&mut self.globals, compute);
        }
        barriers::record_raw(target, &self.globals, &self.textures);
        STATS[BARRIER_CALLS_EMITTED].fetch_add(1, Ordering::Relaxed);
        self.globals.clear();
        self.textures.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.globals.clear();
        self.textures.clear();
    }
}

/// Returns true iff `a` and `b` share any host `ID3D12Resource` pointer.
#[inline]
pub(crate) fn has_texture_overlap(a: &[TextureBarrier], b: &[TextureBarrier]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    b.iter()
        .any(|tb| a.iter().any(|ta| ta.resource_ptr() == tb.resource_ptr()))
}

/// Deduplicates and merges global barriers across folded command lists using D3D12-legal
/// access combination rules (`GlobalBarrier::absorb`).
pub(crate) fn coalesce_globals(globals: &mut Vec<GlobalBarrier>, compute: bool) {
    if globals.len() <= 1 {
        return;
    }
    let full = if compute {
        barriers::FULL.for_compute()
    } else {
        barriers::FULL
    };
    if globals.contains(&full) {
        globals.clear();
        globals.push(full);
        return;
    }
    let mut out_len = 0usize;
    for i in 0..globals.len() {
        let g = globals[i];
        let mut merged = false;
        for prev in &mut globals[..out_len] {
            if prev.absorb(g) {
                merged = true;
                break;
            }
        }
        if !merged {
            globals[out_len] = g;
            out_len += 1;
        }
    }
    globals.truncate(out_len);
}

const FOLDED_BARRIER_LISTS: usize = 0;
const SKIPPED_WRITE_ONLY: usize = 1;
const BARRIER_CALLS_EMITTED: usize = 2;
const SUBMITTED_TITLE_LISTS: usize = 3;
static STATS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

#[inline]
pub(crate) fn note_folded_barrier_list() {
    STATS[FOLDED_BARRIER_LISTS].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_skipped_write_only() {
    STATS[SKIPPED_WRITE_ONLY].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_submitted_title_list() {
    STATS[SUBMITTED_TITLE_LISTS].fetch_add(1, Ordering::Relaxed);
}

/// Emits one periodic diagnostic line summarizing per-frame command-list coalescing.
pub(crate) fn report_line(frame_count: f64) {
    if !crate::perf_flags::opt_coalesce_lists() || frame_count <= 0.0 {
        return;
    }
    let folded = STATS[FOLDED_BARRIER_LISTS].swap(0, Ordering::Relaxed);
    let write_only = STATS[SKIPPED_WRITE_ONLY].swap(0, Ordering::Relaxed);
    let emitted = STATS[BARRIER_CALLS_EMITTED].swap(0, Ordering::Relaxed);
    let submitted = STATS[SUBMITTED_TITLE_LISTS].swap(0, Ordering::Relaxed);
    if folded == 0 && write_only == 0 && submitted == 0 {
        return;
    }
    tracing::info!(
        "coalesce lists: {:.1} submitted/f, {:.1} barrier-only folded/f ({:.1} fused Barrier calls/f), {:.1} write-only skipped/f",
        submitted as f64 / frame_count,
        folded as f64 / frame_count,
        emitted as f64 / frame_count,
        write_only as f64 / frame_count,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barriers::{
        ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, WHOLE, test_global_barrier,
        test_texture_barrier,
    };

    const SYNC_ALL: u32 = 0x1;
    const SYNC_COPY: u32 = 0x800;
    const SYNC_COMPUTE: u32 = 0x200;
    const ACCESS_COMMON: u32 = 0x0;

    #[test]
    fn coalesce_globals_dedups_merges_and_collapses_full() {
        let g1 = test_global_barrier([SYNC_COPY, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]);
        let g2 = test_global_barrier([SYNC_COPY, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]);
        let mut v = vec![g1, g2];
        coalesce_globals(&mut v, false);
        assert_eq!(v, vec![g1]);

        let g3 = test_global_barrier(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        );
        let g4 = test_global_barrier(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        );
        let mut merged = vec![g3, g4];
        coalesce_globals(&mut merged, false);
        assert_eq!(merged.len(), 1);

        v.push(barriers::FULL);
        coalesce_globals(&mut v, false);
        assert_eq!(v, vec![barriers::FULL]);

        let full_cmp = barriers::FULL.for_compute();
        let mut cmp = vec![g3, full_cmp];
        coalesce_globals(&mut cmp, true);
        assert_eq!(cmp, vec![full_cmp]);
    }

    #[test]
    fn texture_overlap_detects_shared_resource_pointers() {
        let t1 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        let t2 = test_texture_barrier(0x2000 as *mut core::ffi::c_void, WHOLE);
        let t3 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        assert!(!has_texture_overlap(&[t1], &[t2]));
        assert!(has_texture_overlap(&[t1, t2], &[t3]));
    }

    #[test]
    fn list_coalesce_rejects_same_list_duplicate_texture_capture() {
        let c = ListCoalesce::new(false);
        let t1 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        c.capture_barriers(&[], &[t1]);
        assert!(c.has_pending_barriers());
        assert!(!c.is_non_pure_barrier());

        // Second barrier batch on the same list touching the same texture marks
        // the list non-pure-barrier so it submits intact without flattening.
        c.capture_barriers(&[], &[t1]);
        assert!(!c.has_pending_barriers());
        assert!(c.is_non_pure_barrier());
    }

    #[test]
    fn claim_close_is_idempotent_across_deferred_and_reset_paths() {
        let c = ListCoalesce::new(false);
        assert!(!c.is_host_closed());
        c.set_deferred_close(true);
        assert!(c.is_deferred_open());
        assert!(c.claim_close());
        assert!(c.is_host_closed());
        assert!(!c.is_deferred_open());
        assert!(!c.claim_close());

        c.mark_opened();
        assert!(!c.is_host_closed());
        assert!(c.claim_close());
    }
}
