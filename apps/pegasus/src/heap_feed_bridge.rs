//! PegasusVI graphics-heap write notification & frame-synchronization bridge
//! (`pegasus_hle::heapfeed`).
//!
//! Detours seventeen title graphics-heap lifecycle routines (plus an optional
//! diagnostics hit-record hook) and translates console writeback, frame-heap
//! flip, transient-page kick/release, material CB/table updates, record-pool
//! rebuilds, drawpacket builds, and view-finish instance lists into structured
//! host upload ranges. Also preserves Pass 4 `clwb` cache-writeback elision and
//! the Swiss-table unheld-entry hang guard on `frameheap_view_finish_fill_items`.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use pegasus_game::hooks as game_hooks;
use pegasus_hle::heapfeed as hf;
use pegasus_hle::reflex as hle_reflex;

use crate::title_mem::{TitleImage, TrampolineSlot, unpoison_mutex};

struct HeapBridgeEnv {
    spec: game_hooks::HeapEvents,
    img: TitleImage,
}

static BRIDGE_ENV: OnceLock<HeapBridgeEnv> = OnceLock::new();
static CORE_HOOKS_INSTALLED: AtomicBool = AtomicBool::new(false);

/// Returns `true` once `install_bridge` has installed all 17 core detours
/// (including `+0x04E4_B670` and `+0x035A_3B80`).
#[inline]
pub(crate) fn core_hooks_installed() -> bool {
    CORE_HOOKS_INSTALLED.load(Ordering::Acquire)
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum HookId {
    Writeback = 0,
    Flip = 1,
    EnqueueLists = 2,
    EnqueueBatch = 3,
    Kick = 4,
    KickAsync = 5,
    EndPhaseSubmit = 6,
    MaterialCreate = 7,
    MaterialSetParam = 8,
    MaterialSetTexture = 9,
    MaterialRebuildTextures = 10,
    MaterialBind = 11,
    RecordRebuild = 12,
    DrawpacketBuild = 13,
    DiscardBatch = 14,
    ViewFinish = 15,
    MaterialCopyParam = 16,
    HitRecord = 17,
}

static TRAMPOLINES: [TrampolineSlot; 18] = [const { TrampolineSlot::empty() }; 18];

/// # Safety
/// The detour for `id` must have been installed with a function matching ABI `F`.
#[inline]
unsafe fn orig_fn<F: Copy>(id: HookId) -> F {
    // SAFETY: Caller ensures matching function signature.
    unsafe { TRAMPOLINES[id as usize].load_fn() }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Metric {
    WalkLimitHit = 0,
    OutOfPool = 1,
    StaleWatermark = 2,
    KickBelowTrim = 3,
    PhaseBelowTrim = 4,
    AsyncKickAlloc = 5,
    BindSawSetter = 6,
    BindWaitedSetter = 7,
}

static METRICS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static FLIP_COUNTER: AtomicU64 = AtomicU64::new(0);
static UNHELD_FILTERED_COUNT: AtomicU64 = AtomicU64::new(0);

const METRIC_LOG_INTERVAL: u64 = 300;
const CHAIN_SAFETY_CAP: usize = 1 << 16;

#[inline]
fn bump_metric(metric: Metric, delta: u64) {
    METRICS[metric as usize].fetch_add(delta, Ordering::Relaxed);
}

fn log_metrics_snapshot() {
    let val = |m: Metric| METRICS[m as usize].load(Ordering::Relaxed);
    tracing::debug!(
        walk_limit = val(Metric::WalkLimitHit),
        out_of_pool = val(Metric::OutOfPool),
        stale_watermark = val(Metric::StaleWatermark),
        kick_below_trim = val(Metric::KickBelowTrim),
        phase_below_trim = val(Metric::PhaseBelowTrim),
        async_kick_alloc = val(Metric::AsyncKickAlloc),
        bind_saw_setter = val(Metric::BindSawSetter),
        bind_waited_setter = val(Metric::BindWaitedSetter),
        "heap_feed_bridge: cumulative diagnostics snapshot"
    );
}

// === Transient Page Pool & Frame-Heap Watermark Tracking ===

struct TransientPoolMap {
    pool_base: usize,
    page_bytes: usize,
    page_marks: Box<[AtomicUsize]>,
}

impl TransientPoolMap {
    fn mark_for(&self, page_addr: usize) -> Option<&AtomicUsize> {
        let rel = page_addr.wrapping_sub(self.pool_base);
        if !rel.is_multiple_of(self.page_bytes) {
            return None;
        }
        self.page_marks.get(rel / self.page_bytes)
    }
}

struct WatermarkLedger {
    wb_ranges: Mutex<[(usize, usize); 3]>,
    transient_pool: OnceLock<TransientPoolMap>,
}

static LEDGER: WatermarkLedger = WatermarkLedger {
    wb_ranges: Mutex::new([(0, 0); 3]),
    transient_pool: OnceLock::new(),
};

impl WatermarkLedger {
    fn record_writeback(&self, heap_slot: usize, base: usize, end: usize) {
        unpoison_mutex(&self.wb_ranges)[heap_slot] = (base, end);
    }

    fn take_writeback_end(&self, heap_slot: usize, expected_base: usize) -> Option<usize> {
        let (recorded_base, recorded_end) =
            std::mem::take(&mut unpoison_mutex(&self.wb_ranges)[heap_slot]);
        (recorded_base == expected_base && expected_base != 0).then_some(recorded_end)
    }

    fn resolve_pool(&self, env: &HeapBridgeEnv) -> Option<&TransientPoolMap> {
        if let Some(existing) = self.transient_pool.get() {
            return Some(existing);
        }
        let tp = &env.spec.transient;
        // SAFETY: Title globals populated once by `transient_pool_init`.
        let (pool_base, page_bytes, page_count) = unsafe {
            (
                env.img.global_volatile::<usize>(tp.pool_base),
                env.img.global_volatile::<u32>(tp.page_size) as usize,
                env.img.global_volatile::<u32>(tp.page_count) as usize,
            )
        };
        if pool_base == 0 || page_bytes == 0 || page_count == 0 {
            return None;
        }
        let page_marks = (0..page_count).map(|_| AtomicUsize::new(0)).collect();
        let _ = self.transient_pool.set(TransientPoolMap {
            pool_base,
            page_bytes,
            page_marks,
        });
        self.transient_pool.get()
    }
}

#[derive(Clone, Copy)]
struct ContextPageSnapshot {
    record_ptr: usize,
    page_mem: usize,
    write_cursor: usize,
    bytes_left: usize,
}

/// # Safety
/// `cmdbuf` must point to a live context transient-page state struct.
unsafe fn snapshot_cmdbuf(spec: &game_hooks::HeapEvents, cmdbuf: usize) -> ContextPageSnapshot {
    let tp = &spec.transient;
    // SAFETY: Caller guarantees valid `cmdbuf` layout.
    unsafe {
        let record_ptr = TitleImage::read::<usize>(cmdbuf + tp.page_at);
        let page_mem = if record_ptr == 0 {
            0
        } else {
            TitleImage::read::<usize>(record_ptr + tp.page_memory_at)
        };
        ContextPageSnapshot {
            record_ptr,
            page_mem,
            write_cursor: TitleImage::read::<usize>(cmdbuf + tp.cursor_at),
            bytes_left: TitleImage::read::<u32>(cmdbuf + tp.left_at) as usize,
        }
    }
}

#[inline]
fn compute_trimmed_cursor(trim_align: usize, cursor: usize, bytes_left: usize) -> usize {
    cursor - (cursor % trim_align).min(bytes_left)
}

#[inline]
fn resolve_upper_bound(mark: usize, lower: usize, page_end: usize) -> (usize, bool) {
    if mark == 0 {
        (page_end, false)
    } else if (lower..=page_end).contains(&mark) {
        (mark, false)
    } else {
        (page_end, true)
    }
}

fn flush_released_page(pool: Option<&TransientPoolMap>, page_mem: usize, page_bytes: usize) {
    if page_mem == 0 {
        bump_metric(Metric::OutOfPool, 1);
        return;
    }
    let page_end = page_mem + page_bytes;
    let prev_mark = match pool.and_then(|p| p.mark_for(page_mem)) {
        Some(atom) => atom.swap(0, Ordering::AcqRel),
        None => {
            bump_metric(Metric::OutOfPool, 1);
            0
        }
    };
    let (top, stale) = resolve_upper_bound(prev_mark, page_mem, page_end);
    if stale {
        bump_metric(Metric::StaleWatermark, 1);
    }
    if top > page_mem {
        hf::written(page_mem, top - page_mem, hf::FeedEvent::TransientGivenBack);
    }
}

/// # Safety
/// `cmdbuf` must be a live context page-state pointer.
unsafe fn flush_kept_page(env: &HeapBridgeEnv, cmdbuf: usize) -> Option<ContextPageSnapshot> {
    // SAFETY: Caller guarantees live `cmdbuf`.
    let snap = unsafe { snapshot_cmdbuf(&env.spec, cmdbuf) };
    if snap.record_ptr == 0 {
        return None;
    }
    let pool = LEDGER.resolve_pool(env)?;
    let page_end = snap.page_mem + pool.page_bytes;
    if snap.page_mem == 0 || !(snap.page_mem..=page_end).contains(&snap.write_cursor) {
        bump_metric(Metric::OutOfPool, 1);
        return None;
    }
    let prev_mark = match pool.mark_for(snap.page_mem) {
        Some(atom) => atom.swap(snap.write_cursor, Ordering::AcqRel),
        None => {
            bump_metric(Metric::OutOfPool, 1);
            0
        }
    };
    let (top, stale) = resolve_upper_bound(prev_mark, snap.write_cursor, page_end);
    if stale {
        bump_metric(Metric::StaleWatermark, 1);
    }
    if top > snap.write_cursor {
        hf::written(
            snap.write_cursor,
            top - snap.write_cursor,
            hf::FeedEvent::TransientKept,
        );
    }
    Some(snap)
}

#[derive(Clone, Copy)]
struct ActiveKeepState {
    cmdbuf_addr: usize,
    entry_snap: ContextPageSnapshot,
    trim_metric: Metric,
}

thread_local! {
    static THREAD_KEEP: Cell<Option<ActiveKeepState>> = const { Cell::new(None) };
}

struct KeepScope(Option<ActiveKeepState>);

impl KeepScope {
    fn enter(state: ActiveKeepState) -> Self {
        Self(THREAD_KEEP.replace(Some(state)))
    }
}

impl Drop for KeepScope {
    fn drop(&mut self) {
        THREAD_KEEP.set(self.0);
    }
}

#[derive(Clone, Copy, Default)]
struct KeptTransition {
    active_page: usize,
    departed_page: Option<(usize, usize)>,
}

static LAST_KEPT_PER_CTX: Mutex<BTreeMap<usize, (usize, usize)>> = Mutex::new(BTreeMap::new());

/// # Safety
/// `keep.cmdbuf_addr` must remain live through the nested enqueue call.
unsafe fn capture_kept_transition(env: &HeapBridgeEnv, keep: ActiveKeepState) -> KeptTransition {
    // SAFETY: Caller guarantees live context page state.
    let current = unsafe { flush_kept_page(env, keep.cmdbuf_addr) };
    let mut history = unpoison_mutex(&LAST_KEPT_PER_CTX);
    let Some(now) = current else {
        history.remove(&keep.cmdbuf_addr);
        return KeptTransition::default();
    };
    let prev = history.insert(keep.cmdbuf_addr, (now.page_mem, now.write_cursor));
    drop(history);

    if now.record_ptr == keep.entry_snap.record_ptr {
        let expected = compute_trimmed_cursor(
            env.spec.transient.trim,
            keep.entry_snap.write_cursor,
            keep.entry_snap.bytes_left,
        );
        if now.write_cursor < expected {
            bump_metric(keep.trim_metric, (expected - now.write_cursor) as u64);
        }
    }
    KeptTransition {
        active_page: now.page_mem,
        departed_page: prev.filter(|&(old_mem, _)| old_mem != now.page_mem),
    }
}

/// Walks a linked list of transient page records attached to each entry in `batch_ptr`.
///
/// # Safety
/// `batch_ptr` must be a live GPU queue submit batch matching `env.spec.transient`.
unsafe fn visit_batch_page_chain(
    env: &HeapBridgeEnv,
    batch_ptr: usize,
    head_offset: usize,
    next_offset: usize,
    mut visitor: impl FnMut(Option<&TransientPoolMap>, usize, usize),
) {
    let tp = &env.spec.transient;
    let pool = LEDGER.resolve_pool(env);
    let page_bytes = pool.map_or_else(
        // SAFETY: Title global page size.
        || unsafe { env.img.global_volatile::<u32>(tp.page_size) as usize },
        |p| p.page_bytes,
    );
    if batch_ptr == 0 || page_bytes == 0 {
        return;
    }
    let max_pages = pool.map_or(CHAIN_SAFETY_CAP, |p| p.page_marks.len());
    let mut entry_steps = 0usize;
    let mut page_steps = 0usize;

    // SAFETY: Walks null-terminated title batch & page chains under strict step bounds.
    unsafe {
        let mut entry_ptr = TitleImage::read::<usize>(batch_ptr + tp.batch_entries_at);
        while entry_ptr != 0 {
            entry_steps += 1;
            if entry_steps > CHAIN_SAFETY_CAP {
                bump_metric(Metric::WalkLimitHit, 1);
                return;
            }
            let mut rec_ptr = TitleImage::read::<usize>(entry_ptr + head_offset);
            while rec_ptr != 0 {
                page_steps += 1;
                if page_steps > max_pages {
                    bump_metric(Metric::WalkLimitHit, 1);
                    return;
                }
                let mem_addr = TitleImage::read::<usize>(rec_ptr + tp.page_memory_at);
                visitor(pool, mem_addr, page_bytes);
                rec_ptr = TitleImage::read::<usize>(rec_ptr + next_offset);
            }
            entry_ptr = TitleImage::read::<usize>(entry_ptr + tp.entry_next_at);
        }
    }
}

// === Writeback, Frame Flip, and GPU Queue Detours ===

fn heap_region_label(heap_idx: usize, slot_idx: usize) -> &'static str {
    const NAMES: [&str; 18] = [
        "frame heap 0, buffer 0",
        "frame heap 0, buffer 1",
        "frame heap 0, buffer 2",
        "frame heap 1, buffer 0",
        "frame heap 1, buffer 1",
        "frame heap 1, buffer 2",
        "frame heap 2, buffer 0",
        "frame heap 2, buffer 1",
        "frame heap 2, buffer 2",
        "frame heap 3, buffer 0",
        "frame heap 3, buffer 1",
        "frame heap 3, buffer 2",
        "frame heap 4, buffer 0",
        "frame heap 4, buffer 1",
        "frame heap 4, buffer 2",
        "frame heap 5, buffer 0",
        "frame heap 5, buffer 1",
        "frame heap 5, buffer 2",
    ];
    NAMES[heap_idx * 3 + slot_idx]
}

extern "system" fn hook_cache_writeback(addr: usize, byte_len: usize) -> u64 {
    if byte_len == 0 {
        return addr.wrapping_sub(1) as u64;
    }

    if !hf::on() {
        crate::title_hooks::phoenix_clwb::on_clwb_range(addr, byte_len);
        if crate::title_hooks::rage_hooks_on() {
            return addr.wrapping_add(byte_len).wrapping_sub(1) as u64;
        }
        // SAFETY: Matches original 2-arg writeback routine.
        let orig: extern "system" fn(usize, usize) -> u64 = unsafe { orig_fn(HookId::Writeback) };
        return orig(addr, byte_len);
    }

    if let Some(env) = BRIDGE_ENV.get() {
        hf::written(addr, byte_len, hf::FeedEvent::HeapWriteBack);
        // Pass 29C-1 Tier 2: route any bytes outside `FED_COPY` into `ClwbDirtyLedger`.
        crate::title_hooks::phoenix_clwb::on_clwb_range(addr, byte_len);
        let fh = &env.spec.frame_heaps;
        for (slot, &heap_idx) in fh.written_back.iter().enumerate() {
            // SAFETY: Title frame-heap base array holds one 8-byte pointer per heap.
            let heap_base: usize = unsafe {
                env.img
                    .global_volatile(fh.base + size_of::<u64>() * heap_idx)
            };
            if heap_base != 0 && heap_base == addr {
                LEDGER.record_writeback(slot, heap_base, addr + byte_len);
            }
        }
    }

    // Pass 4 RAGE de-consolization: elide console `clwb` flush loops on coherent PC D3D12.
    if crate::title_hooks::rage_hooks_on() {
        return addr.wrapping_add(byte_len).wrapping_sub(1) as u64;
    }
    // SAFETY: Matches original 2-arg writeback routine.
    let orig: extern "system" fn(usize, usize) -> u64 = unsafe { orig_fn(HookId::Writeback) };
    orig(addr, byte_len)
}

/// # Safety
/// Called on the update thread at frame-heap flip while render threads are quiescent.
unsafe fn publish_flip_state(env: &HeapBridgeEnv) {
    let fh = &env.spec.frame_heaps;
    for (slot, &heap_idx) in fh.written_back.iter().enumerate() {
        // SAFETY: Frame-heap base and state globals are 8-byte aligned per heap.
        let (heap_base, packed_state) = unsafe {
            (
                env.img
                    .global_volatile::<usize>(fh.base + size_of::<u64>() * heap_idx),
                env.img
                    .global_volatile::<u64>(fh.state + size_of::<u64>() * heap_idx),
            )
        };
        let range_start = LEDGER
            .take_writeback_end(slot, heap_base)
            .unwrap_or(heap_base);
        let range_end = heap_base + (packed_state as u32) as usize;
        if heap_base != 0 && range_end > range_start {
            hf::written(
                range_start,
                range_end - range_start,
                hf::FeedEvent::FrameFlip,
            );
        }
    }

    let mut gpu_owned = Vec::with_capacity(fh.cards.len() * fh.buffer_slots);
    for &heap_idx in &fh.cards {
        // SAFETY: Reads heap buffer count, size, and slot pointers from mapped image.
        unsafe {
            let slot_cnt = (env
                .img
                .global_volatile::<u32>(fh.counts + size_of::<u32>() * heap_idx)
                as usize)
                .min(fh.buffer_slots);
            let buf_bytes = env
                .img
                .global_volatile::<u32>(fh.sizes + size_of::<u32>() * heap_idx)
                as usize;
            for slot_idx in 0..slot_cnt {
                let buf_addr: usize = env.img.global_volatile(
                    fh.buffers + fh.buffer_stride * heap_idx + size_of::<u64>() * slot_idx,
                );
                if buf_addr != 0 && buf_bytes != 0 {
                    gpu_owned.push((buf_addr, buf_addr + buf_bytes));
                }
            }
        }
    }
    hf::cards_own(&gpu_owned);

    let mut named_regions = Vec::with_capacity(6 * fh.buffer_slots + 1);
    for heap_idx in 1..6usize {
        // SAFETY: Reads frame-heap buffer table entries from mapped image.
        unsafe {
            let slot_cnt = (env
                .img
                .global_volatile::<u32>(fh.counts + size_of::<u32>() * heap_idx)
                as usize)
                .min(fh.buffer_slots)
                .min(3);
            let buf_bytes = env
                .img
                .global_volatile::<u32>(fh.sizes + size_of::<u32>() * heap_idx)
                as usize;
            for slot_idx in 0..slot_cnt {
                let buf_addr: usize = env.img.global_volatile(
                    fh.buffers + fh.buffer_stride * heap_idx + size_of::<u64>() * slot_idx,
                );
                if buf_addr != 0 && buf_bytes != 0 {
                    named_regions.push(hf::HeapRegion {
                        name: heap_region_label(heap_idx, slot_idx),
                        start: buf_addr,
                        end: buf_addr + buf_bytes,
                    });
                }
            }
        }
    }
    // SAFETY: Reads `gpupool` base pointer and byte length from mapped image.
    let (gpu_pool_base, gpu_pool_len) = unsafe {
        (
            env.img.global_volatile::<usize>(fh.gpupool),
            env.img.global_volatile::<u64>(fh.gpupool_size) as usize,
        )
    };
    if gpu_pool_base != 0 && gpu_pool_len != 0 {
        named_regions.push(hf::HeapRegion {
            name: "the gpupool region",
            start: gpu_pool_base,
            end: gpu_pool_base + gpu_pool_len,
        });
    }
    hf::regions(&named_regions);

    let tp = &env.spec.transient;
    // SAFETY: Reads transient pool base and size globals.
    let (tp_base, tp_len) = unsafe {
        (
            env.img.global_volatile::<usize>(tp.pool_base),
            env.img.global_volatile::<u64>(tp.pool_size) as usize,
        )
    };
    hf::transient_pool((tp_base, tp_base + tp_len));
    hf::heaps_flipped();
}

extern "system" fn hook_frameheap_flip() -> u64 {
    // SAFETY: Matches 0-arg `frameheap_flip`.
    let orig: extern "system" fn() -> u64 = unsafe { orig_fn(HookId::Flip) };
    hle_reflex::render_submitted();
    if !hf::on() {
        return orig();
    }
    if let Some(env) = BRIDGE_ENV.get() {
        // SAFETY: Flip runs on the update thread with frame heaps stable.
        unsafe { publish_flip_state(env) };
        let flips = FLIP_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
        if flips.is_multiple_of(METRIC_LOG_INTERVAL) {
            log_metrics_snapshot();
        }
    }
    orig()
}

extern "system" fn hook_enqueue_lists(batch: usize, arg_b: usize, arg_c: usize) -> u64 {
    // SAFETY: Matches 3-arg `frame_gpuqueue_enqueue_lists`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::EnqueueLists) };
    if !hf::on() {
        return orig(batch, arg_b, arg_c);
    }
    if let Some(env) = BRIDGE_ENV.get() {
        let transition = THREAD_KEEP
            .take()
            .map_or_else(KeptTransition::default, |keep| {
                // SAFETY: Enqueue is nested inside the thread's active kick/end-phase call.
                unsafe { capture_kept_transition(env, keep) }
            });
        let tp = &env.spec.transient;
        let mut freed_addrs = Vec::new();
        // SAFETY: `batch` is live for the enqueue call.
        unsafe {
            visit_batch_page_chain(
                env,
                batch,
                tp.entry_freed_at,
                tp.page_next_at,
                |pool, mem, sz| {
                    freed_addrs.push(mem);
                    flush_released_page(pool, mem, sz);
                },
            );
            visit_batch_page_chain(
                env,
                batch,
                tp.entry_taken_at,
                tp.page_next_taken_at,
                |_, mem, sz| {
                    if mem != 0 && mem != transition.active_page && !freed_addrs.contains(&mem) {
                        hf::written(mem, sz, hf::FeedEvent::TransientHeld);
                    }
                },
            );
        }
        if let Some((old_mem, old_cursor)) = transition.departed_page
            && old_cursor > old_mem
            && let Some(mark) = LEDGER.resolve_pool(env).and_then(|p| p.mark_for(old_mem))
            && mark.load(Ordering::Acquire) == old_cursor
        {
            hf::written(old_mem, old_cursor - old_mem, hf::FeedEvent::TransientHeld);
        }
    }
    orig(batch, arg_b, arg_c)
}

extern "system" fn hook_enqueue_batch(queue: usize, batch: usize, arg_c: usize) -> u64 {
    // SAFETY: Matches 3-arg `frame_gpuqueue_enqueue_batch`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::EnqueueBatch) };
    if !hf::on() {
        return orig(queue, batch, arg_c);
    }
    if let Some(env) = BRIDGE_ENV.get() {
        let tp = &env.spec.transient;
        // SAFETY: `batch` is live for this call.
        unsafe {
            visit_batch_page_chain(
                env,
                batch,
                tp.entry_freed_at,
                tp.page_next_at,
                flush_released_page,
            );
        }
    }
    orig(queue, batch, arg_c)
}

extern "system" fn hook_discard_batch(queue: usize, batch: usize) -> u64 {
    // SAFETY: Matches 2-arg `frame_gpuqueue_discard_batch_items_q`.
    let orig: extern "system" fn(usize, usize) -> u64 = unsafe { orig_fn(HookId::DiscardBatch) };
    if !hf::on() {
        return orig(queue, batch);
    }
    if let Some(env) = BRIDGE_ENV.get() {
        let tp = &env.spec.transient;
        // SAFETY: `batch` is live; clear page watermarks without uploading unexecuted data.
        unsafe {
            visit_batch_page_chain(
                env,
                batch,
                tp.entry_freed_at,
                tp.page_next_at,
                |pool, mem, _| {
                    if let Some(wm) = pool.and_then(|p| p.mark_for(mem)) {
                        wm.store(0, Ordering::Release);
                    }
                },
            );
        }
    }
    orig(queue, batch)
}

extern "system" fn hook_gfx_kick(cmdbuf: usize, token: usize, ctx: usize) -> u64 {
    // SAFETY: Matches 3-arg `gctx_kick_q`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 = unsafe { orig_fn(HookId::Kick) };
    if !hf::on() {
        return orig(cmdbuf, token, ctx);
    }
    let _scope = BRIDGE_ENV.get().map(|env| {
        // SAFETY: `cmdbuf` is live for this call.
        let snap = unsafe { snapshot_cmdbuf(&env.spec, cmdbuf) };
        KeepScope::enter(ActiveKeepState {
            cmdbuf_addr: cmdbuf,
            entry_snap: snap,
            trim_metric: Metric::KickBelowTrim,
        })
    });
    orig(cmdbuf, token, ctx)
}

extern "system" fn hook_end_phase_submit(ctx: usize) -> u64 {
    // SAFETY: Matches 1-arg `gctx_end_phase_submit`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { orig_fn(HookId::EndPhaseSubmit) };
    if !hf::on() {
        return orig(ctx);
    }
    let _scope = BRIDGE_ENV.get().and_then(|env| {
        let tp = &env.spec.transient;
        // SAFETY: `ctx` is a live recording context with verified flag and cmdbuf offsets.
        let submits = unsafe { TitleImage::read::<u8>(ctx + tp.submit_flag_at) == tp.submit_flag };
        submits.then(|| {
            let cmdbuf = ctx + tp.context_cmdbuf_at;
            let snap = unsafe { snapshot_cmdbuf(&env.spec, cmdbuf) };
            KeepScope::enter(ActiveKeepState {
                cmdbuf_addr: cmdbuf,
                entry_snap: snap,
                trim_metric: Metric::PhaseBelowTrim,
            })
        })
    });
    orig(ctx)
}

extern "system" fn hook_async_kick(cmdbuf: usize, token: usize, cctx: usize) -> u64 {
    // SAFETY: Matches 3-arg `cctx_kick_async_q`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::KickAsync) };
    if !hf::on() {
        return orig(cmdbuf, token, cctx);
    }
    let Some(env) = BRIDGE_ENV.get() else {
        return orig(cmdbuf, token, cctx);
    };
    // SAFETY: `cmdbuf` belongs to the live async compute context.
    let before = unsafe { flush_kept_page(env, cmdbuf) };
    let ret = orig(cmdbuf, token, cctx);
    if let Some(entry_snap) = before {
        // SAFETY: `cmdbuf` remains live after async kick.
        let after = unsafe { snapshot_cmdbuf(&env.spec, cmdbuf) };
        let expected = compute_trimmed_cursor(
            env.spec.transient.trim,
            entry_snap.write_cursor,
            entry_snap.bytes_left,
        );
        if after.record_ptr == entry_snap.record_ptr && after.write_cursor < expected {
            let len = entry_snap.write_cursor - after.write_cursor;
            hf::written(after.write_cursor, len, hf::FeedEvent::TransientKept);
            if let Some(wm) = LEDGER
                .resolve_pool(env)
                .and_then(|p| p.mark_for(entry_snap.page_mem))
            {
                wm.store(after.write_cursor, Ordering::Release);
            }
            bump_metric(
                Metric::AsyncKickAlloc,
                (expected - after.write_cursor) as u64,
            );
        }
    }
    ret
}

// === Material Instance Tracking & Concurrent Setter Barrier ===

struct MaterialLayout {
    shader_ptr: usize,
    handles_ptr: usize,
    block_count: usize,
    table_slots: usize,
}

impl MaterialLayout {
    /// # Safety
    /// `mat_ptr` must be 0 or a live title material pointer.
    unsafe fn inspect(spec: &game_hooks::HeapEvents, mat_ptr: usize) -> Option<Self> {
        let m = &spec.materials;
        if mat_ptr == 0 {
            return None;
        }
        // SAFETY: Null-checked traversal `mat_ptr -> params -> shader`.
        unsafe {
            let params_ptr = TitleImage::read::<usize>(mat_ptr);
            if params_ptr == 0 {
                return None;
            }
            let shader_ptr = TitleImage::read::<usize>(params_ptr);
            if shader_ptr == 0 {
                return None;
            }
            Some(Self {
                shader_ptr,
                handles_ptr: TitleImage::read::<usize>(mat_ptr + m.handles_at),
                block_count: usize::from(TitleImage::read::<u8>(shader_ptr + m.block_count_at)),
                table_slots: usize::from(TitleImage::read::<u8>(params_ptr + m.table_slots_at)),
            })
        }
    }

    #[inline]
    fn handle_addr(&self, spec: &game_hooks::HeapEvents, idx: usize) -> usize {
        self.handles_ptr + spec.materials.handle * idx
    }

    /// # Safety
    /// `self.handles_ptr` must be non-zero and `idx` in bounds.
    unsafe fn read_stamp(&self, spec: &game_hooks::HeapEvents, idx: usize) -> u64 {
        // SAFETY: Upheld by caller.
        unsafe { TitleImage::read::<u64>(self.handle_addr(spec, idx) + spec.materials.stamp_at) }
    }

    /// # Safety
    /// `self.handles_ptr` must be non-zero.
    unsafe fn flush_block(&self, spec: &game_hooks::HeapEvents, block_idx: usize) {
        if block_idx >= self.block_count {
            return;
        }
        // SAFETY: Reads shader block-size array and constant-buffer handle pointer.
        unsafe {
            let sizes_ptr =
                TitleImage::read::<usize>(self.shader_ptr + spec.materials.block_sizes_at);
            if sizes_ptr == 0 {
                return;
            }
            let byte_len = usize::from(TitleImage::read::<u16>(
                sizes_ptr + size_of::<u16>() * block_idx,
            ));
            let data_ptr = TitleImage::read::<usize>(self.handle_addr(spec, block_idx));
            if data_ptr != 0 && byte_len != 0 {
                hf::written(data_ptr, byte_len, hf::FeedEvent::MaterialConstants);
            }
        }
    }

    /// # Safety
    /// `self.handles_ptr` must be non-zero.
    unsafe fn flush_texture_table(&self, spec: &game_hooks::HeapEvents) {
        if self.table_slots == 0 {
            return;
        }
        // SAFETY: Texture-index table handle sits immediately after the CB handles (`H[block_count]`).
        let table_ptr =
            unsafe { TitleImage::read::<usize>(self.handle_addr(spec, self.block_count)) };
        if table_ptr != 0 {
            let table_bytes = spec.materials.table_slot * self.table_slots;
            hf::written(table_ptr, table_bytes, hf::FeedEvent::MaterialConstants);
        }
    }
}

struct MaterialSetterBarrier {
    active: Mutex<Vec<usize>>,
    cv: Condvar,
}

static SETTER_BARRIER: MaterialSetterBarrier = MaterialSetterBarrier {
    active: Mutex::new(Vec::new()),
    cv: Condvar::new(),
};
static ACTIVE_SETTERS: AtomicUsize = AtomicUsize::new(0);

struct SetterGuard(usize);

impl SetterGuard {
    fn enter(material: usize) -> Self {
        let mut list = unpoison_mutex(&SETTER_BARRIER.active);
        list.push(material);
        ACTIVE_SETTERS.fetch_add(1, Ordering::SeqCst);
        Self(material)
    }
}

impl Drop for SetterGuard {
    fn drop(&mut self) {
        let mut list = unpoison_mutex(&SETTER_BARRIER.active);
        if let Some(pos) = list.iter().position(|&addr| addr == self.0) {
            list.swap_remove(pos);
        }
        ACTIVE_SETTERS.fetch_sub(1, Ordering::SeqCst);
        drop(list);
        SETTER_BARRIER.cv.notify_all();
    }
}

fn await_material_setters(material: usize) {
    bump_metric(Metric::BindSawSetter, 1);
    let mut list = unpoison_mutex(&SETTER_BARRIER.active);
    if !list.contains(&material) {
        return;
    }
    bump_metric(Metric::BindWaitedSetter, 1);
    while list.contains(&material) {
        list = SETTER_BARRIER
            .cv
            .wait(list)
            .unwrap_or_else(|poison| poison.into_inner());
    }
}

fn flush_material_instances(material: usize, flush_blocks: bool, flush_table: bool) {
    let Some(env) = BRIDGE_ENV.get() else {
        return;
    };
    // SAFETY: Material pointer remains live upon return from the writer hook.
    unsafe {
        let Some(layout) =
            MaterialLayout::inspect(&env.spec, material).filter(|l| l.handles_ptr != 0)
        else {
            return;
        };
        if flush_blocks {
            for idx in 0..layout.block_count {
                layout.flush_block(&env.spec, idx);
            }
        }
        if flush_table {
            layout.flush_texture_table(&env.spec);
        }
    }
}

extern "system" fn hook_material_create(mat_ptr: usize) -> u64 {
    // SAFETY: Matches 1-arg `gbuf_material_cb_instances_create_q`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { orig_fn(HookId::MaterialCreate) };
    if !hf::on() {
        return orig(mat_ptr);
    }
    let ret = orig(mat_ptr);
    flush_material_instances(mat_ptr, true, true);
    ret
}

extern "system" fn hook_material_set_param(
    mat_ptr: usize,
    param_raw: usize,
    src_ptr: usize,
    size: usize,
) -> u64 {
    // SAFETY: Matches 4-arg `gbuf_material_set_cb_param_q`.
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::MaterialSetParam) };
    if !hf::on() {
        return orig(mat_ptr, param_raw, src_ptr, size);
    }
    let _guard = SetterGuard::enter(mat_ptr);
    let ret = orig(mat_ptr, param_raw, src_ptr, size);
    let param_idx = param_raw & 0xFF;
    if param_idx != 0
        && let Some(env) = BRIDGE_ENV.get()
    {
        let m = &env.spec.materials;
        // SAFETY: Material and shader param table are live after the setter returns.
        unsafe {
            if let Some(layout) =
                MaterialLayout::inspect(&env.spec, mat_ptr).filter(|l| l.handles_ptr != 0)
            {
                let params_tbl = TitleImage::read::<usize>(layout.shader_ptr + m.params_at);
                if params_tbl != 0 {
                    let blk = TitleImage::read::<u16>(
                        params_tbl + m.param_stride * (param_idx - 1) + m.param_block_at,
                    );
                    layout.flush_block(&env.spec, usize::from(blk));
                }
            }
        }
    }
    ret
}

extern "system" fn hook_material_copy_param(
    mat_ptr: usize,
    param_raw: usize,
    src_mat: usize,
    src_param: usize,
) -> u64 {
    // SAFETY: Matches 4-arg `gbuf_material_copy_param_q`.
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::MaterialCopyParam) };
    if !hf::on() {
        return orig(mat_ptr, param_raw, src_mat, src_param);
    }
    let ret = orig(mat_ptr, param_raw, src_mat, src_param);
    let param_idx = param_raw & 0xFF;
    if param_idx != 0
        && let Some(env) = BRIDGE_ENV.get()
    {
        let m = &env.spec.materials;
        // SAFETY: Material and shader param table are live upon return.
        unsafe {
            if let Some(layout) =
                MaterialLayout::inspect(&env.spec, mat_ptr).filter(|l| l.handles_ptr != 0)
            {
                let params_tbl = TitleImage::read::<usize>(layout.shader_ptr + m.params_at);
                if params_tbl != 0 {
                    let rec = params_tbl + m.param_stride * (param_idx - 1);
                    if TitleImage::read::<u8>(rec + m.param_kind_at) == m.param_constant {
                        let blk = TitleImage::read::<u16>(rec + m.param_block_at);
                        layout.flush_block(&env.spec, usize::from(blk));
                    }
                }
            }
        }
    }
    ret
}

extern "system" fn hook_material_set_texture(mat_ptr: usize, slot: usize) -> u64 {
    // SAFETY: Matches 2-arg `gbuf_material_set_texture_index_q`.
    let orig: extern "system" fn(usize, usize) -> u64 =
        unsafe { orig_fn(HookId::MaterialSetTexture) };
    if !hf::on() {
        return orig(mat_ptr, slot);
    }
    let guard = SetterGuard::enter(mat_ptr);
    let ret = orig(mat_ptr, slot);
    flush_material_instances(mat_ptr, false, true);
    drop(guard);
    ret
}

extern "system" fn hook_material_rebuild_textures(mat_ptr: usize) -> u64 {
    // SAFETY: Matches 1-arg `gbuf_material_rebuild_texture_indices_q`.
    let orig: extern "system" fn(usize) -> u64 =
        unsafe { orig_fn(HookId::MaterialRebuildTextures) };
    if !hf::on() {
        return orig(mat_ptr);
    }
    let guard = SetterGuard::enter(mat_ptr);
    let ret = orig(mat_ptr);
    flush_material_instances(mat_ptr, false, true);
    drop(guard);
    ret
}

#[cfg(feature = "diagnostics")]
unsafe fn report_material_table_slots(place: usize, material: usize, layout: &MaterialLayout) {
    let Some(env) = BRIDGE_ENV.get() else {
        return;
    };
    if layout.table_slots == 0 {
        return;
    }
    // SAFETY: Reads live texture-index slots for diagnostics inspection.
    unsafe {
        let table_ptr =
            TitleImage::read::<usize>(layout.handle_addr(&env.spec, layout.block_count));
        if table_ptr == 0 {
            return;
        }
        let view_base: u64 = env.img.global_volatile(env.spec.materials.view_index_base);
        let mut slot_buf = [0u32; 256];
        let count = layout.table_slots.min(slot_buf.len());
        for (i, dst) in slot_buf[..count].iter_mut().enumerate() {
            *dst = TitleImage::read::<u32>(table_ptr + env.spec.materials.table_slot * i);
        }
        pegasus_hle::tableslots::table(place, material, table_ptr, view_base, &slot_buf[..count]);
    }
}

extern "system" fn hook_material_bind(material: usize, ctx: usize, desc: usize) -> u64 {
    // SAFETY: Matches 3-arg `gbuf_material_bind_instances_q`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::MaterialBind) };
    if !hf::on() || desc == 0 {
        return orig(material, ctx, desc);
    }
    if let Some(env) = BRIDGE_ENV.get() {
        let m = &env.spec.materials;
        // SAFETY: Material and bind descriptor are live across the bind call.
        unsafe {
            if let Some(layout) =
                MaterialLayout::inspect(&env.spec, material).filter(|l| l.handles_ptr != 0)
            {
                let root_flag = TitleImage::read::<u8>(desc + m.bind_root_at);
                let view_flag = TitleImage::read::<u8>(desc + m.bind_view_at);
                if (root_flag != m.no_root_constant || view_flag != 0) && layout.table_slots != 0 {
                    #[cfg(feature = "diagnostics")]
                    report_material_table_slots(
                        pegasus_hle::tableslots::AT_BIND,
                        material,
                        &layout,
                    );
                    if layout.read_stamp(&env.spec, layout.block_count) == 0 {
                        layout.flush_texture_table(&env.spec);
                    }
                }
                let tex_cnt = usize::from(TitleImage::read::<u8>(desc + m.bind_textures_at));
                let blk_list_addr = desc + m.bind_textures_at + 1 + tex_cnt;
                let blk_cnt = usize::from(TitleImage::read::<u8>(blk_list_addr));
                for j in 0..blk_cnt {
                    let blk_idx = usize::from(TitleImage::read::<u8>(blk_list_addr + 1 + j));
                    if blk_idx < layout.block_count && layout.read_stamp(&env.spec, blk_idx) == 0 {
                        layout.flush_block(&env.spec, blk_idx);
                    }
                }
            }
        }
    }

    let ret = orig(material, ctx, desc);
    std::sync::atomic::fence(Ordering::SeqCst);
    if ACTIVE_SETTERS.load(Ordering::Relaxed) != 0 {
        await_material_setters(material);
    }
    ret
}

extern "system" fn hook_hit_record_build(
    geom: usize,
    rec: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
) -> u64 {
    // SAFETY: Matches 6-arg hit record builder (`0x04EE_0570`).
    let orig: extern "system" fn(usize, usize, usize, usize, usize, usize) -> u64 =
        unsafe { orig_fn(HookId::HitRecord) };
    let ret = orig(geom, rec, a3, a4, a5, a6);
    if geom != 0 && rec != 0 {
        // SAFETY: `geom` holds `drawable_geom` at `+0x80` (`0x144edfc36: movq %rsi, 0x258(%rsp)`)
        // and `rec` points to the freshly populated 116-byte `grcRtHitRecord` (`0x160(%rsp)`).
        unsafe {
            let drawable_geom = TitleImage::read::<usize>(geom + 0x80);
            if drawable_geom != 0 {
                let raw = *(rec as *const [u8; 116]);
                pegasus_hle::rt_omm::record_hit_record_tls(drawable_geom, &raw);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(env) = BRIDGE_ENV.get()
                && TitleImage::read::<u32>(rec + env.spec.hit_table_at) != 0
            {
                let mat = TitleImage::read::<usize>(geom);
                if let Some(layout) =
                    MaterialLayout::inspect(&env.spec, mat).filter(|l| l.handles_ptr != 0)
                {
                    report_material_table_slots(pegasus_hle::tableslots::HIT, mat, &layout);
                }
            }
        }
    }
    ret
}

// === Record Pool, Drawpacket, and View-Finish Instance Guard ===

extern "system" fn hook_record_rebuild(set_ptr: usize) -> u64 {
    // SAFETY: Matches 1-arg `gpupool_record48_rebuild_q`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { orig_fn(HookId::RecordRebuild) };
    if !hf::on() {
        return orig(set_ptr);
    }
    let Some(env) = BRIDGE_ENV.get() else {
        return orig(set_ptr);
    };
    let rp = &env.spec.record_pool;
    // SAFETY: Reads rebuild sign flag before original executes.
    let will_write =
        set_ptr != 0 && unsafe { TitleImage::read::<i64>(set_ptr + rp.rebuild_at) } < 0;
    let ret = orig(set_ptr);
    if will_write {
        // SAFETY: Reads record-pool descriptor globals and emits written record range.
        unsafe {
            let pool_ptr: usize = env.img.global_volatile(rp.pool);
            if pool_ptr != 0 {
                let records_base = TitleImage::read::<usize>(pool_ptr + rp.records_at);
                let stride = TitleImage::read::<u32>(pool_ptr + rp.stride_at) as usize;
                let rec_idx = (ret & rp.index_mask) as usize;
                if records_base != 0 {
                    hf::written(
                        records_base + rec_idx * stride,
                        rp.record,
                        hf::FeedEvent::Records,
                    );
                }
            }
        }
    }
    ret
}

extern "system" fn hook_drawpacket_build(
    item: usize,
    model: usize,
    arg_a: u64,
    arg_b: u64,
    arg_e: u64,
) -> u64 {
    // SAFETY: Matches 5-arg `drawpacket_build`.
    let orig: extern "system" fn(usize, usize, u64, u64, u64) -> u64 =
        unsafe { orig_fn(HookId::DrawpacketBuild) };
    let ret = orig(item, model, arg_a, arg_b, arg_e);
    if item != 0
        && let Some(env) = BRIDGE_ENV.get()
    {
        // SAFETY: `item` remains live upon return to caller.
        let draw_rec = unsafe { TitleImage::read::<usize>(item + env.spec.draw_record_at) };
        if draw_rec != 0 {
            if hf::on() {
                hf::written(draw_rec, env.spec.draw_record, hf::FeedEvent::HeapWriteBack);
            }
            // Pass 29C-1 Tier 2: always flush the unflushed 0x5C-byte `draw_record` tail.
            crate::title_hooks::phoenix_clwb::on_drawpacket_record(draw_rec, env.spec.draw_record);
        }
    }
    ret
}

#[inline]
fn murmur3_mix32(mut key: u32) -> u32 {
    key ^= key >> 16;
    key = key.wrapping_mul(0x85EB_CA6B);
    key ^= key >> 13;
    key = key.wrapping_mul(0xC2B2_AE35);
    key ^ (key >> 16)
}

#[inline]
fn encode_instance_key(index: u32, pool: usize, generation: u32) -> u32 {
    (index & 0x1FFFF) | (((pool as u32) & 0x1F) << 17) | ((generation << 5) & 0xFFC0_0000)
}

/// # Safety
/// `entity` must be a live entity pointer from the view's list.
unsafe fn find_entity_view_item(spec: &game_hooks::HeapEvents, entity: usize, view: u32) -> usize {
    let vi = &spec.view_items;
    // SAFETY: Bounded walk over entity's drawpacket item pointers.
    unsafe {
        let count =
            (TitleImage::read::<u32>(entity + vi.item_count_at) as usize).min(vi.items_most);
        for i in 0..count {
            let cand = TitleImage::read::<usize>(entity + vi.items_at + size_of::<u64>() * i);
            if cand == 0 {
                continue;
            }
            let key = TitleImage::read::<u32>(cand + vi.item_key_at);
            if (key >> vi.view_shift) == view && ((key >> vi.sub_shift) & vi.sub_mask) == 0 {
                return cand;
            }
        }
    }
    0
}

/// # Safety
/// `obj` must be 0 or a valid pooled object inside the mapped title image.
unsafe fn resolve_object_instance_key(
    vi: &game_hooks::ViewItems,
    img: TitleImage,
    obj: usize,
    pool_idx: usize,
) -> Option<u32> {
    const NULL_KEY: u32 = 0x1FFFF;
    if obj == 0 {
        return Some(NULL_KEY);
    }
    // SAFETY: Reads pool descriptor and generation array from title memory.
    unsafe {
        let desc: usize = img.global_volatile(vi.pools + size_of::<u64>() * (pool_idx & 0x1F));
        if desc == 0 {
            return None;
        }
        let base = TitleImage::read::<usize>(desc);
        let stride = TitleImage::read::<u32>(desc + vi.pool_stride_at) as usize;
        let gens = TitleImage::read::<usize>(desc + vi.pool_generations_at);
        if stride == 0 || gens == 0 || obj < base {
            return None;
        }
        let slot_idx = ((obj - base) / stride) as u32 & 0x1FFFF;
        let gen_val = TitleImage::read::<u32>(gens + size_of::<u32>() * (slot_idx as usize));
        Some(encode_instance_key(slot_idx, pool_idx, gen_val))
    }
}

/// Probes the frame's Swiss-table instance map to verify whether `key` is present.
///
/// # Safety
/// `vi.map` globals must reference a valid open-addressed 16-slot group table.
unsafe fn instance_map_contains(vi: &game_hooks::ViewItems, img: TitleImage, key: u32) -> bool {
    // SAFETY: Reads map group count and backing storage pointer.
    unsafe {
        let group_count: u32 = img.global_volatile(vi.map);
        let groups_base: usize = img.global_volatile(vi.map + size_of::<u64>());
        if group_count == 0 || groups_base == 0 || !group_count.is_power_of_two() {
            return false;
        }
        let hash = murmur3_mix32(key);
        let h2_tag = (hash & 0x7F) as u8;
        let mask = group_count - 1;
        let mut grp = (hash >> 7) & mask;
        for _ in 0..group_count {
            let grp_addr = groups_base + vi.map_group * (grp as usize);
            let mut saw_empty = false;
            for lane in 0..16usize {
                let ctrl = TitleImage::read::<u8>(grp_addr + lane);
                if ctrl == h2_tag && TitleImage::read::<u32>(grp_addr + 16 + 8 * lane) == key {
                    return true;
                }
                saw_empty |= ctrl == 0x80;
            }
            if saw_empty {
                return false;
            }
            grp = (grp + 1) & mask;
        }
        false
    }
}

/// Guards `frameheap_view_finish_fill_items` against unbounded probes on keys
/// absent from the frame's instance map by temporarily filtering out unheld entries.
///
/// # Safety
/// Must be called at entry of `frameheap_view_finish_fill_items(vis)`.
unsafe fn invoke_view_finish_guarded(vis: usize, orig: extern "system" fn(usize) -> u64) -> u64 {
    let Some(env) = BRIDGE_ENV.get() else {
        return orig(vis);
    };
    let vi = &env.spec.view_items;
    if vis == 0 || vi.map == 0 {
        return orig(vis);
    }
    // SAFETY: Reads view list globals exclusively owned by this view's finish job,
    // and restores them verbatim before returning.
    unsafe {
        let view_id = TitleImage::read::<i32>(vis + vi.view_at);
        if view_id < 0 {
            return orig(vis);
        }
        let list_addr = env.img.rva(vi.lists + vi.list_stride * (view_id as usize));
        let count = TitleImage::read_volatile::<u32>(list_addr + vi.count_at) as usize;
        let entries_ptr = TitleImage::read_volatile::<usize>(list_addr + vi.entries_at);
        if entries_ptr == 0 || count == 0 || count > CHAIN_SAFETY_CAP {
            return orig(vis);
        }

        let probe_missing = |idx: usize| -> Option<(usize, u32, usize)> {
            let entry = entries_ptr + vi.entry * idx;
            let entity = TitleImage::read::<usize>(entry + vi.entry_entity_at);
            if entity != 0 && (TitleImage::read::<u8>(entity + vi.skip_at) & vi.skip_bit) != 0 {
                return None;
            }
            let obj = TitleImage::read::<usize>(entry + vi.entry_object_at);
            let pool = if obj == 0 {
                0
            } else {
                usize::from(TitleImage::read::<u8>(obj + vi.pool_at))
            };
            let key = resolve_object_instance_key(vi, env.img, obj, pool)?;
            (!instance_map_contains(vi, env.img, key)).then_some((obj, key, pool))
        };

        let Some(first_bad) = (0..count).find(|&idx| probe_missing(idx).is_some()) else {
            return orig(vis);
        };

        let words_per_entry = vi.entry / size_of::<u64>();
        let mut filtered: Vec<u64> = Vec::with_capacity(count * words_per_entry);
        let mut dropped = 0usize;
        for idx in 0..count {
            let entry = entries_ptr + vi.entry * idx;
            if idx >= first_bad
                && let Some((obj, key, pool)) = probe_missing(idx)
            {
                dropped += 1;
                let case_no = UNHELD_FILTERED_COUNT.fetch_add(1, Ordering::Relaxed);
                if case_no < 32 || case_no.is_power_of_two() {
                    let entity = TitleImage::read::<usize>(entry + vi.entry_entity_at);
                    let low4_held = resolve_object_instance_key(vi, env.img, obj, pool & 0x0F)
                        .is_some_and(|k| instance_map_contains(vi, env.img, k));
                    let has_item = find_entity_view_item(&env.spec, entity, view_id as u32) != 0;
                    let map_grps: u32 = env.img.global_volatile(vi.map);
                    let map_ents: u32 = env.img.global_volatile(vi.map + 4);
                    tracing::warn!(
                        entry = idx,
                        view = view_id,
                        total = count,
                        object = format_args!("{obj:#x}"),
                        pool_id = pool,
                        inst_key = format_args!("{key:#010x}"),
                        entity = format_args!("{entity:#x}"),
                        has_item,
                        low4_pool = pool & 0x0F,
                        low4_held,
                        map_grps,
                        map_ents,
                        case = case_no + 1,
                        "heap_feed_bridge: filtered unheld view-finish entry to avoid infinite probe"
                    );
                }
                continue;
            }
            let slice = std::slice::from_raw_parts(entry as *const u64, words_per_entry);
            filtered.extend_from_slice(slice);
        }

        TitleImage::write_volatile::<usize>(list_addr + vi.entries_at, filtered.as_ptr() as usize);
        TitleImage::write_volatile::<u32>(list_addr + vi.count_at, (count - dropped) as u32);
        let ret = orig(vis);
        TitleImage::write_volatile::<usize>(list_addr + vi.entries_at, entries_ptr);
        TitleImage::write_volatile::<u32>(list_addr + vi.count_at, count as u32);
        ret
    }
}

extern "system" fn hook_view_finish(vis: usize) -> u64 {
    // SAFETY: Matches 1-arg `frameheap_view_finish_fill_items`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { orig_fn(HookId::ViewFinish) };
    // SAFETY: Runs guarded entry filter prior to the title's view finish routine.
    let ret = unsafe { invoke_view_finish_guarded(vis, orig) };
    if !hf::on() || vis == 0 {
        return ret;
    }
    let Some(env) = BRIDGE_ENV.get() else {
        return ret;
    };
    let vi = &env.spec.view_items;
    // SAFETY: Walks the view's completed instance lists and flushes each LOD buffer.
    unsafe {
        let view_id = TitleImage::read::<i32>(vis + vi.view_at);
        if view_id < 0 {
            return ret;
        }
        let list_addr = env.img.rva(vi.lists + vi.list_stride * (view_id as usize));
        let count = TitleImage::read_volatile::<u32>(list_addr + vi.count_at) as usize;
        let entries_ptr = TitleImage::read_volatile::<usize>(list_addr + vi.entries_at);
        if entries_ptr == 0 {
            return ret;
        }
        let mut prev_entity = 0usize;
        let mut prev_item = 0usize;
        for idx in 0..count.min(CHAIN_SAFETY_CAP) {
            let entity =
                TitleImage::read::<usize>(entries_ptr + vi.entry * idx + vi.entry_entity_at);
            if entity == 0
                || entity == prev_entity
                || (TitleImage::read::<u8>(entity + vi.skip_at) & vi.skip_bit) != 0
            {
                continue;
            }
            prev_entity = entity;
            let item = find_entity_view_item(&env.spec, entity, view_id as u32);
            if item == 0 || item == prev_item {
                continue;
            }
            prev_item = item;
            let draw_rec = TitleImage::read::<usize>(item + env.spec.draw_record_at);
            if draw_rec == 0 {
                continue;
            }
            let list_bytes =
                (TitleImage::read::<u32>(draw_rec + vi.record_count_at) as usize) * vi.list_entry;
            if list_bytes == 0 {
                continue;
            }
            for lod in 0..vi.lods {
                let lod_ptr =
                    TitleImage::read::<usize>(item + vi.lod_lists_at + size_of::<u64>() * lod);
                if lod_ptr != 0 {
                    hf::written(lod_ptr, list_bytes, hf::FeedEvent::ViewInstances);
                }
            }
        }
        if count > CHAIN_SAFETY_CAP {
            bump_metric(Metric::WalkLimitHit, 1);
        }
    }
    ret
}

// === Installer Entry Point ===

/// Installs all graphics-heap write-tracking detours before title startup and
/// notifies `pegasus_hle::heapfeed::hooks_installed()` once all 17 core detours succeed.
pub fn install_bridge(build_hash: &str, img: TitleImage) {
    let Some(spec) = game_hooks::hooks(build_hash).and_then(|h| h.heap_events) else {
        tracing::warn!("heap_feed_bridge: no build table available; graphics heap feed disabled");
        return;
    };
    let _ = BRIDGE_ENV.set(HeapBridgeEnv { spec, img });

    // Order matters: enqueue/discard detours precede kicks; flip precedes writeback.
    let core_detours: [(&str, &game_hooks::Function, usize, HookId); 17] = [
        (
            "frame_gpuqueue_enqueue_lists",
            &spec.enqueue_lists,
            hook_enqueue_lists as *const () as usize,
            HookId::EnqueueLists,
        ),
        (
            "frame_gpuqueue_enqueue_batch",
            &spec.enqueue_batch,
            hook_enqueue_batch as *const () as usize,
            HookId::EnqueueBatch,
        ),
        (
            "frame_gpuqueue_discard_batch_items_q",
            &spec.discard_batch,
            hook_discard_batch as *const () as usize,
            HookId::DiscardBatch,
        ),
        (
            "gctx_kick_q",
            &spec.kick,
            hook_gfx_kick as *const () as usize,
            HookId::Kick,
        ),
        (
            "gctx_end_phase_submit",
            &spec.end_phase_submit,
            hook_end_phase_submit as *const () as usize,
            HookId::EndPhaseSubmit,
        ),
        (
            "cctx_kick_async_q",
            &spec.kick_async,
            hook_async_kick as *const () as usize,
            HookId::KickAsync,
        ),
        (
            "frameheap_flip",
            &spec.flip,
            hook_frameheap_flip as *const () as usize,
            HookId::Flip,
        ),
        (
            "xmem_cache_writeback_range",
            &spec.writeback,
            hook_cache_writeback as *const () as usize,
            HookId::Writeback,
        ),
        (
            "gbuf_material_cb_instances_create_q",
            &spec.material_create,
            hook_material_create as *const () as usize,
            HookId::MaterialCreate,
        ),
        (
            "gbuf_material_set_cb_param_q",
            &spec.material_set_param,
            hook_material_set_param as *const () as usize,
            HookId::MaterialSetParam,
        ),
        (
            "gbuf_material_copy_param_q",
            &spec.material_copy_param,
            hook_material_copy_param as *const () as usize,
            HookId::MaterialCopyParam,
        ),
        (
            "gbuf_material_set_texture_index_q",
            &spec.material_set_texture,
            hook_material_set_texture as *const () as usize,
            HookId::MaterialSetTexture,
        ),
        (
            "gbuf_material_rebuild_texture_indices_q",
            &spec.material_rebuild_textures,
            hook_material_rebuild_textures as *const () as usize,
            HookId::MaterialRebuildTextures,
        ),
        (
            "gbuf_material_bind_instances_q",
            &spec.material_bind,
            hook_material_bind as *const () as usize,
            HookId::MaterialBind,
        ),
        (
            "gpupool_record48_rebuild_q",
            &spec.record_rebuild,
            hook_record_rebuild as *const () as usize,
            HookId::RecordRebuild,
        ),
        (
            "drawpacket_build",
            &spec.drawpacket_build,
            hook_drawpacket_build as *const () as usize,
            HookId::DrawpacketBuild,
        ),
        (
            "frameheap_view_finish_fill_items",
            &spec.view_finish,
            hook_view_finish as *const () as usize,
            HookId::ViewFinish,
        ),
    ];

    for (label, func, hook_fn, id) in core_detours {
        // SAFETY: Verified build hash mapped at `img.base()`; no title threads running yet.
        let outcome = unsafe { img.install_detour(func, hook_fn, &TRAMPOLINES[id as usize]) };
        if let Err(err) = outcome {
            tracing::warn!(
                "heap_feed_bridge: detour failed for {label} at title+{:#x} ({err}); leaving heapfeed unarmed",
                func.rva
            );
            return;
        }
        tracing::debug!(
            "heap_feed_bridge: detoured {label} at title+{:#x}",
            func.rva
        );
    }

    {
        let hit_fn = &spec.hit_record;
        // SAFETY: Byte-verified detour for ray-tracing hit-record material metadata (`0x04EE_0570`).
        let outcome = unsafe {
            img.install_detour(
                hit_fn,
                hook_hit_record_build as *const () as usize,
                &TRAMPOLINES[HookId::HitRecord as usize],
            )
        };
        let at = hit_fn.rva;
        match outcome {
            Err(err) => {
                tracing::warn!("heap_feed_bridge: skipped hit_record at title+{at:#x}: {err}")
            }
            Ok(()) => {
                tracing::debug!("heap_feed_bridge: detoured hit_record at title+{at:#x}");
                if spec.hit_record_table_ptr != 0 && spec.hit_record_table_count != 0 {
                    pegasus_hle::rt_omm::register_hit_record_table(
                        img.rva(spec.hit_record_table_ptr),
                        img.rva(spec.hit_record_table_count),
                    );
                }
            }
        }
    }

    CORE_HOOKS_INSTALLED.store(true, Ordering::Release);
    hf::hooks_installed();
    tracing::debug!("heap_feed_bridge: all 17 core detours active; graphics heap feed armed");
}

#[cfg(test)]
mod tests {
    use super::{compute_trimmed_cursor, encode_instance_key, murmur3_mix32, resolve_upper_bound};

    #[test]
    fn trimmed_cursor_aligns_down_bounded_by_bytes_left() {
        assert_eq!(compute_trimmed_cursor(256, 0x1050, 0x100), 0x1000);
        assert_eq!(compute_trimmed_cursor(256, 0x1050, 0x20), 0x1030);
        assert_eq!(compute_trimmed_cursor(256, 0x1000, 0x100), 0x1000);
    }

    #[test]
    fn upper_bound_flags_stale_watermarks_outside_range() {
        assert_eq!(resolve_upper_bound(0, 0x1000, 0x2000), (0x2000, false));
        assert_eq!(resolve_upper_bound(0x1800, 0x1000, 0x2000), (0x1800, false));
        assert_eq!(resolve_upper_bound(0x0800, 0x1000, 0x2000), (0x2000, true));
        assert_eq!(resolve_upper_bound(0x2400, 0x1000, 0x2000), (0x2000, true));
    }

    #[test]
    fn instance_key_packing_and_murmur3_finalizer_are_deterministic() {
        // Pool generation words carry the 10-bit counter in bits 17..26;
        // shifting left by 5 places it into bits 22..31 of the Swiss-table key.
        let gen_word = (0x3AAu32 << 17) | 0x0001_FFFF;
        let k = encode_instance_key(0x1234, 5, gen_word);
        assert_eq!(k & 0x1FFFF, 0x1234);
        assert_eq!((k >> 17) & 0x1F, 5);
        assert_eq!((k >> 22) & 0x3FF, 0x3AA);
        assert_eq!(murmur3_mix32(0), 0);
        assert_ne!(murmur3_mix32(k), k);
    }
}
