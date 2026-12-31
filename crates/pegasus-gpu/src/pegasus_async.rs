//! Clean-room PegasusVI Host-Side Hardware Async Compute RT Engine (Strike 7B).
//!
//! Offloads host-side DXR ray-tracing acceleration structure work
//! (`rt/build.rs`: index/position decode passes, top-level instance rewrite,
//! triangle position copies, `BuildRaytracingAccelerationStructure`, and
//! `CopyRaytracingAccelerationStructure`) onto a dedicated hardware
//! `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue overlapped in parallel with graphics
//! rasterization on `MAIN` — **without** enabling title-side `HW_COMPUTE`
//! (preserving all 8 RAGE parallel recording workers!).
//!
//! # Hardware Portability & Safety Invariants
//! 1. **Zero interference with `Host::queues[COMPUTE]`:** Uses a dedicated
//!    compute command queue and fence, keeping `Host::signalled[COMPUTE] == 0`
//!    so `opt_coalesce_ecl`, `pegasus-submit`, and zero-overhead `MAIN`-only
//!    submission paths stay 100% active.
//! 2. **Strict acyclic GPU DAG:** All `MAIN` and `ASYNC_RT` queue operations
//!    are planned under `Host::submitted` into a strictly ordered [`SubmitOp`]
//!    stream executed in FIFO order by `pegasus-submit` (or synchronously).
//!    Producer `MAIN` signals always precede `ASYNC_RT` waits; `ASYNC_RT`
//!    signals always precede consumer `MAIN` waits (`structure`,
//!    `heap_structures`, `size_copied`, inline fallback, setup lists, and exact
//!    resource-write hazards).
//! 3. **Private fence-gated scratch pool:** Async RT builds never touch the
//!    title's transient scratch (`gbuf_new_rw_transient`), preventing concurrent
//!    scratch races with `MAIN`. Idle pooled scratch is capped at
//!    [`MAX_IDLE_SCRATCH_BYTES`] (64 MiB) for 8 GB VRAM portability.
//! 4. **Strict fence-gated lifetime:** Every `SentAhead` flight carries the
//!    highest `async_rt_fence` launched up to that submission; `relay_worker`
//!    never lands a flight, recycles a `HostList`, or retires objects until
//!    BOTH `MAIN` and `ASYNC_RT` fences have completed on the GPU.
//! 5. **Clean runtime fallback:** Controlled by `PEGASUS_OPT_ASYNC_RT`
//!    (default ON; `0`/`off` disables cleanly) and automatic fallback if
//!    compute queue/fence creation fails on any GPU/driver/Proton stack.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use crate::cardzones::{self, ListZones, SubmitStamp};
use crate::host::{self, end_on_gpu_failure};

/// Maximum idle compute command-list slots kept pooled across frames.
const MAX_IDLE_LISTS: usize = 64;

/// Maximum total bytes of idle UAV scratch buffers kept pooled (8 GB VRAM safe).
const MAX_IDLE_SCRATCH_BYTES: u64 = 64 << 20;

/// Minimum scratch buffer allocation granularity (64 KiB, aligned to D3D12 RT
/// 256-byte scratch alignment and heap page boundaries).
const MIN_SCRATCH_BYTES: u64 = 64 << 10;

// ---- Telemetry counters (drained on each 5-second frame-meter report) ----

static STAT_BATCHES: AtomicU64 = AtomicU64::new(0);
static STAT_LISTS: AtomicU64 = AtomicU64::new(0);
static STAT_CALLS: AtomicU64 = AtomicU64::new(0);
static STAT_DXR_BUILDS: AtomicU64 = AtomicU64::new(0);
static STAT_SPLITS: AtomicU64 = AtomicU64::new(0);
static CUM_BATCHES: AtomicU64 = AtomicU64::new(0);
static CUM_DXR_BUILDS: AtomicU64 = AtomicU64::new(0);
static CUM_SPLITS: AtomicU64 = AtomicU64::new(0);

/// Returns cumulative `(batches, dxr_builds, splits)` counters for Augur Sentinel & F10 `state.json`.
pub(crate) fn counters_snapshot() -> (u64, u64, u64) {
    (
        CUM_BATCHES.load(Ordering::Relaxed),
        CUM_DXR_BUILDS.load(Ordering::Relaxed),
        CUM_SPLITS.load(Ordering::Relaxed),
    )
}
static STAT_PRODUCER_SIGNALS: AtomicU64 = AtomicU64::new(0);
static STAT_CONSUMER_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_HAZARD_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_COPY_WAITS: AtomicU64 = AtomicU64::new(0);
static STAT_INLINE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static STAT_AUTO_ASYNC_WAVES: AtomicU64 = AtomicU64::new(0);
static STAT_SCRATCH_ALLOCS: AtomicU64 = AtomicU64::new(0);
static STAT_SCRATCH_REUSES: AtomicU64 = AtomicU64::new(0);
static STAT_INST_SNAP_COPIES: AtomicU64 = AtomicU64::new(0);
static STAT_INST_SNAP_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_INST_SNAP_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_ASYNC_SCRATCH_BARRIERS_ABSORBED: AtomicU64 = AtomicU64::new(0);

/// Maximum Phase 3B auto-async compute waves per presented frame (keeps cross-queue
/// fence synchronization strictly `<= 2` fused syncs per frame).
pub(crate) const MAX_AUTO_ASYNC_WAVES_PER_FRAME: u64 = 2;

/// Per-frame `(frame_idx, reserved_waves)` budget for Phase 3B `PEGASUS_FG_AUTO_ASYNC`.
static AUTO_ASYNC_FRAME_BUDGET: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));

#[inline]
pub(crate) fn note_split() {
    STAT_SPLITS.fetch_add(1, Ordering::Relaxed);
    CUM_SPLITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_inline_fallback() {
    STAT_INLINE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_inst_snap_copy(bytes: u64) {
    STAT_INST_SNAP_COPIES.fetch_add(1, Ordering::Relaxed);
    STAT_INST_SNAP_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_inst_snap_hit() {
    STAT_INST_SNAP_HITS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_async_scratch_barrier_absorbed() {
    STAT_ASYNC_SCRATCH_BARRIERS_ABSORBED.fetch_add(1, Ordering::Relaxed);
}

/// Logs the per-frame async RT / Phase 3B auto-async compute telemetry line alongside `pegasus_coalesce`.
pub(crate) fn report_line(frames: f64) {
    if !crate::perf_flags::opt_async_rt()
        && !pegasus_framegraph::auto_async_enabled()
        && !is_active()
    {
        return;
    }
    let denom = frames.max(1.0);
    let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / denom;
    let batches = take(&STAT_BATCHES);
    let lists = take(&STAT_LISTS);
    let calls = take(&STAT_CALLS);
    let builds = take(&STAT_DXR_BUILDS);
    let splits = take(&STAT_SPLITS);
    let prod_sigs = take(&STAT_PRODUCER_SIGNALS);
    let cons_waits = take(&STAT_CONSUMER_WAITS);
    let hazard_waits = take(&STAT_HAZARD_WAITS);
    let copy_waits = take(&STAT_COPY_WAITS);
    let fallbacks = take(&STAT_INLINE_FALLBACKS);
    let auto_waves = take(&STAT_AUTO_ASYNC_WAVES);
    let scratch_allocs = take(&STAT_SCRATCH_ALLOCS);
    let scratch_reuses = take(&STAT_SCRATCH_REUSES);
    let inst_snaps = take(&STAT_INST_SNAP_COPIES);
    let inst_snap_kb = take(&STAT_INST_SNAP_BYTES) / 1024.0;
    let inst_snap_hits = take(&STAT_INST_SNAP_HITS);
    let scratch_barriers_abs = take(&STAT_ASYNC_SCRATCH_BARRIERS_ABSORBED);
    if batches == 0.0 && calls == 0.0 && fallbacks == 0.0 && auto_waves == 0.0 {
        return;
    }
    tracing::info!(
        "async RT: {batches:.1} batches/f ({lists:.1} lists/f, {calls:.1} calls/f, \
         {builds:.1} DXR builds/f, {auto_waves:.1} auto-async waves/f), {splits:.1} splits/f, \
         {prod_sigs:.1} prod signals/f, {cons_waits:.1} cons waits/f ({hazard_waits:.1} hazard, \
         {copy_waits:.1} copy), {fallbacks:.1} inline fallbacks/f, \
         scratch {scratch_reuses:.1} reuse / {scratch_allocs:.2} alloc/f, \
         inst snaps {inst_snaps:.1} copy ({inst_snap_kb:.1} KB/f) / {inst_snap_hits:.1} hit/f, \
         {scratch_barriers_abs:.1} async scratch barriers absorbed/f"
    );
}

// ---- Reusable compute command list + private scratch buffers ----

/// One pooled `D3D12_COMMAND_LIST_TYPE_COMPUTE` allocator + command list pair
/// with its own GPU timestamp zone recorder.
pub(crate) struct ComputeListSlot {
    alloc: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    pub(crate) list4: ID3D12GraphicsCommandList4,
    pub(crate) list7: Option<ID3D12GraphicsCommandList7>,
    pub(crate) zones: ListZones,
}

// SAFETY: D3D12 interfaces are free-threaded; each slot has a single owner at a time.
unsafe impl Send for ComputeListSlot {}

impl ComputeListSlot {
    fn create(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: standard D3D12 compute allocator & command list creation.
        unsafe {
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None)?;
            let list4: ID3D12GraphicsCommandList4 = list.cast()?;
            let list7: Option<ID3D12GraphicsCommandList7> = list.cast().ok();
            // Start closed so `open()` uniformly resets both allocator and list.
            list.Close()?;
            Ok(Self {
                alloc,
                list,
                list4,
                list7,
                zones: ListZones::default(),
            })
        }
    }

    fn open(&self) -> windows::core::Result<()> {
        self.zones.reset();
        // SAFETY: slot is idle (fence-verified before entering `free_lists`).
        unsafe {
            self.alloc.Reset()?;
            self.list.Reset(&self.alloc, None)?;
        }
        Ok(())
    }

    fn close(&self) -> windows::core::Result<()> {
        cardzones::close_on(&self.list, &self.zones);
        // SAFETY: list is open and owned exclusively by caller.
        unsafe { self.list.Close() }
    }

    fn close_discard(&self) {
        self.zones.reset();
        // SAFETY: list is open and will not be submitted.
        let _ = unsafe { self.list.Close() };
    }
}

/// One pooled device-local UAV scratch buffer dedicated to async RT builds.
pub(crate) struct ScratchBuf {
    pub(crate) resource: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) bytes: u64,
}

// SAFETY: D3D12 resource is free-threaded and owned by one slot/batch at a time.
unsafe impl Send for ScratchBuf {}

/// Byte-range on a specific D3D12 resource: `(resource_raw_ptr, title_start, title_end)`.
pub(crate) type ResourceRange = (usize, usize, usize);

#[inline]
fn ranges_overlap(a: &[ResourceRange], b: &[ResourceRange]) -> bool {
    a.iter()
        .any(|&(ra, sa, ea)| b.iter().any(|&(rb, sb, eb)| ra == rb && sa < eb && sb < ea))
}

/// Inserts `(res, start, end)` into `ranges`, coalescing overlapping/adjacent spans
/// on the same resource to keep the vector compact (typically < 16 entries).
pub(crate) fn push_merged_range(
    ranges: &mut Vec<ResourceRange>,
    res: usize,
    start: usize,
    end: usize,
) {
    if res == 0 || start >= end {
        return;
    }
    let mut lo = start;
    let mut hi = end;
    let mut i = 0;
    while i < ranges.len() {
        let (r, s, e) = ranges[i];
        if r == res && s <= hi && lo <= e {
            lo = lo.min(s);
            hi = hi.max(e);
            ranges.swap_remove(i);
        } else {
            i += 1;
        }
    }
    ranges.push((res, lo, hi));
}

/// One closed async-RT recording extracted from a `HostList` during `Host::gather`.
pub(crate) struct AsyncRtRecording {
    slot: ComputeListSlot,
    scratches: Vec<ScratchBuf>,
    pub(crate) read_resources: Vec<usize>,
    pub(crate) read_ranges: Vec<ResourceRange>,
    calls: u32,
    dxr_builds: u32,
}

// SAFETY: contains only `Send` D3D12 wrappers and plain integers.
unsafe impl Send for AsyncRtRecording {}

/// Coalesced batch of consecutive async-RT recordings launched in a single
/// `ExecuteCommandLists` + `Signal` on the hardware compute queue.
pub(crate) struct AsyncRtBatch {
    pub(crate) recordings: Vec<AsyncRtRecording>,
    pub(crate) rt_fence: u64,
    pub(crate) wait_main_fence: u64,
    pub(crate) wait_copy_fence: Option<u64>,
}

// SAFETY: `AsyncRtRecording` is `Send`.
unsafe impl Send for AsyncRtBatch {}

/// How a `HostList` asks `MAIN` to synchronize with `ASYNC_RT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RtWaitTarget {
    /// Wait for every async-RT batch launched up to this point (DXR RayQuery
    /// consumer, compacted-size copy, setup list, or inline RT fallback).
    AllPending,
    /// Wait for a specific `async_rt_fence` (exact resource write hazard).
    Fence(u64),
}

/// Async-RT scheduling event attached to a position in `Bundle::lists`.
pub(crate) enum RtEvent<T = AsyncRtRecording> {
    Launch { pos: usize, rec: T },
    Wait { pos: usize, target: RtWaitTarget },
}

impl<T> RtEvent<T> {
    fn pos(&self) -> usize {
        match self {
            Self::Launch { pos, .. } | Self::Wait { pos, .. } => *pos,
        }
    }

    pub(crate) fn shift(&mut self, front: usize) {
        match self {
            Self::Launch { pos, .. } | Self::Wait { pos, .. } => *pos += front,
        }
    }
}

/// Generic planned submission operation (instantiated with `AsyncRtRecording`
/// in production and plain types in pure-Rust unit tests).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PlanOp<T> {
    MainExec(Range<usize>),
    MainSignal {
        value: u64,
        is_cut: bool,
    },
    MainWaitRt(u64),
    LaunchRt {
        recordings: Vec<T>,
        rt_fence: u64,
        wait_main_fence: u64,
        wait_copy_fence: Option<u64>,
    },
}

/// Concrete submission operation executed in strict FIFO order on
/// `pegasus-submit`, `send_from_here`, or `run_and_wait`.
pub(crate) enum SubmitOp {
    MainExec(Range<usize>),
    MainSignal { value: u64, is_cut: bool },
    MainWaitRt(u64),
    LaunchRt(AsyncRtBatch),
}

// SAFETY: `AsyncRtBatch` is `Send`.
unsafe impl Send for SubmitOp {}

/// Result of planning one submission's ordered GPU operations.
pub(crate) struct PlannedOps<T> {
    pub(crate) ops: Vec<PlanOp<T>>,
    pub(crate) marks: Vec<u64>,
    pub(crate) final_fence: u64,
    pub(crate) max_rt_fence: u64,
    pub(crate) producer_signals: u64,
    pub(crate) consumer_waits: u64,
}

/// Pure-Rust planner converting `(list_count, cut_ends, pre_wait_rt, rt_events)`
/// into a strictly acyclic FIFO stream of `MAIN` + `ASYNC_RT` queue operations.
///
/// Guarantees:
/// - `marks.len() == cut_ends.len()`, matching `submit_rules::mark_of`.
/// - Consecutive `Launch` events at the same `pos` coalesce into ONE `LaunchRt`.
/// - `LaunchRt` reuses the latest `MAIN` signal when no new `MAIN` list ran
///   since that signal (avoiding redundant `MAIN` fence signals).
/// - `MainWaitRt` is deduplicated against `*main_waited_rt`.
/// - `Cut` events at `pos` always execute before `Launch`/`Wait` at the same
///   `pos` because a cut closes the list ending at `pos`, while `Launch`/`Wait`
///   belong to the run starting at `pos`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_submit_ops<T>(
    list_count: usize,
    cut_ends: &[usize],
    pre_wait_rt: Option<u64>,
    rt_events: Vec<RtEvent<T>>,
    copy_wait: Option<u64>,
    main_fence_top: &mut u64,
    rt_fence_cursor: &mut u64,
    main_waited_rt: &mut u64,
) -> PlannedOps<T> {
    let mut ops: Vec<PlanOp<T>> = Vec::with_capacity(cut_ends.len() * 2 + rt_events.len() * 2 + 2);
    let mut marks: Vec<u64> = Vec::with_capacity(cut_ends.len());
    let mut cursor: usize = 0;
    let mut last_main_signal: u64 = *main_fence_top;
    let mut main_dirty: bool = false;
    let mut pending_launches: Vec<T> = Vec::new();
    let mut pending_launch_main_fence: u64 = 0;
    let mut producer_signals: u64 = 0;
    let mut consumer_waits: u64 = 0;

    let flush_launches =
        |pending: &mut Vec<T>, wait_main: u64, ops: &mut Vec<PlanOp<T>>, rt_cursor: &mut u64| {
            if pending.is_empty() {
                return;
            }
            *rt_cursor += 1;
            let rt_fence = *rt_cursor;
            ops.push(PlanOp::LaunchRt {
                recordings: std::mem::take(pending),
                rt_fence,
                wait_main_fence: wait_main,
                wait_copy_fence: copy_wait,
            });
        };

    if let Some(wait_val) = pre_wait_rt
        && wait_val > *main_waited_rt
    {
        ops.push(PlanOp::MainWaitRt(wait_val));
        *main_waited_rt = wait_val;
        consumer_waits += 1;
    }

    let mut cut_idx = 0usize;
    let mut ev_iter = rt_events.into_iter().peekable();

    loop {
        let next_cut = cut_ends.get(cut_idx).copied();
        let next_ev_pos = ev_iter.peek().map(RtEvent::pos);
        let take_cut = match (next_cut, next_ev_pos) {
            (Some(c), Some(e)) => c <= e,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };

        if take_cut {
            let pos = next_cut.unwrap().min(list_count);
            cut_idx += 1;
            flush_launches(
                &mut pending_launches,
                pending_launch_main_fence,
                &mut ops,
                rt_fence_cursor,
            );
            if pos > cursor {
                ops.push(PlanOp::MainExec(cursor..pos));
                cursor = pos;
            }
            *main_fence_top += 1;
            let sig = *main_fence_top;
            last_main_signal = sig;
            main_dirty = false;
            marks.push(sig);
            ops.push(PlanOp::MainSignal {
                value: sig,
                is_cut: true,
            });
            continue;
        }

        let ev = ev_iter.next().unwrap();
        let pos = ev.pos().min(list_count);

        match ev {
            RtEvent::Launch { rec, .. } => {
                if pos > cursor {
                    flush_launches(
                        &mut pending_launches,
                        pending_launch_main_fence,
                        &mut ops,
                        rt_fence_cursor,
                    );
                    ops.push(PlanOp::MainExec(cursor..pos));
                    cursor = pos;
                    main_dirty = true;
                }
                if pending_launches.is_empty() {
                    if main_dirty {
                        *main_fence_top += 1;
                        let sig = *main_fence_top;
                        last_main_signal = sig;
                        main_dirty = false;
                        producer_signals += 1;
                        ops.push(PlanOp::MainSignal {
                            value: sig,
                            is_cut: false,
                        });
                    }
                    pending_launch_main_fence = last_main_signal;
                }
                pending_launches.push(rec);
            }
            RtEvent::Wait { target, .. } => {
                // Skip redundant waits BEFORE splitting `MainExec(cursor..pos)` so multiple
                // consecutive RayQuery lists after the first consumer stay in one `ExecuteCommandLists`.
                let effective_rt_cursor = if pending_launches.is_empty() {
                    *rt_fence_cursor
                } else {
                    *rt_fence_cursor + 1
                };
                let wanted = match target {
                    RtWaitTarget::AllPending => effective_rt_cursor,
                    RtWaitTarget::Fence(f) => f.min(effective_rt_cursor),
                };
                if wanted <= *main_waited_rt {
                    continue;
                }
                flush_launches(
                    &mut pending_launches,
                    pending_launch_main_fence,
                    &mut ops,
                    rt_fence_cursor,
                );
                if pos > cursor {
                    ops.push(PlanOp::MainExec(cursor..pos));
                    cursor = pos;
                    main_dirty = true;
                }
                ops.push(PlanOp::MainWaitRt(wanted));
                *main_waited_rt = wanted;
                consumer_waits += 1;
            }
        }
    }

    flush_launches(
        &mut pending_launches,
        pending_launch_main_fence,
        &mut ops,
        rt_fence_cursor,
    );

    if cursor < list_count {
        ops.push(PlanOp::MainExec(cursor..list_count));
    }
    *main_fence_top += 1;
    let final_fence = *main_fence_top;
    ops.push(PlanOp::MainSignal {
        value: final_fence,
        is_cut: false,
    });

    PlannedOps {
        ops,
        marks,
        final_fence,
        max_rt_fence: *rt_fence_cursor,
        producer_signals,
        consumer_waits,
    }
}

// ---- Per-HostList async RT recording & hazard tracking state ----

#[derive(Default)]
struct ListAsyncState {
    slot: Option<ComputeListSlot>,
    is_open: bool,
    scratches: Vec<ScratchBuf>,
    read_resources: Vec<usize>,
    read_ranges: Vec<ResourceRange>,
    calls: u32,
    dxr_builds: u32,
    written_ranges: Vec<ResourceRange>,
    /// Whole-buffer instance-input snapshots `(shadow_res_raw, copy_start, snap_gpu, copy_len)`
    /// taken on `MAIN` right before splitting to this async-RT list, reused across consecutive
    /// batched TLAS `built()` calls (`16 + 16 + 6`) so only one `CopyBufferRegion` and one split run.
    inst_snapshots: Vec<(usize, u64, u64, u64)>,
    /// Title VA spans `[lo, hi)` of title scratch buffers bypassed by builds offloaded onto this
    /// open async-RT compute list (which used private pooled UAV scratch instead).
    title_scratch_spans: Vec<(u64, u64)>,
    /// Title VA destination addresses (`target_name`) of acceleration structures built on this
    /// open async-RT compute list (excluded from scratch-barrier absorption).
    targets: Vec<u64>,
}

/// Embedded inside [`crate::host::HostList`] to hold any async-RT commands
/// recorded on a worker thread plus resource-write hazard tracking.
#[derive(Default)]
pub(crate) struct ListAsyncRt {
    inner: Mutex<ListAsyncState>,
    reads_rt: AtomicBool,
    has_recording: AtomicBool,
    has_writes: AtomicBool,
}

impl ListAsyncRt {
    fn lock(&self) -> std::sync::MutexGuard<'_, ListAsyncState> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    pub(crate) fn mark_reads_rt(&self) {
        self.reads_rt.store(true, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn reads_rt(&self) -> bool {
        self.reads_rt.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn has_recording(&self) -> bool {
        self.has_recording.load(Ordering::Acquire)
    }

    /// Notes that a GPU write (UAV shader write or GPU buffer copy) on this
    /// list targets `Shadow` resource `res_raw` at byte range `[start, end)`.
    /// Zero-overhead when inactive.
    /// Notes that a GPU write (UAV shader write or GPU buffer copy) on this
    /// list targets `Shadow` resource `res_raw` at byte range `[start, end)`.
    /// Zero-overhead when inactive.
    #[inline]
    pub(crate) fn note_gpu_write(&self, res_raw: usize, start: usize, end: usize) {
        if res_raw == 0 || start >= end || !is_active() {
            return;
        }
        let mut st = self.lock();
        push_merged_range(&mut st.written_ranges, res_raw, start, end);
        self.has_writes.store(true, Ordering::Release);
    }

    /// Caches a whole-buffer instance snapshot on this open async-RT list.
    pub(crate) fn add_inst_snapshot(
        &self,
        res_raw: usize,
        copy_start: u64,
        snap_gpu: u64,
        copy_len: u64,
    ) {
        let mut st = self.lock();
        st.inst_snapshots
            .push((res_raw, copy_start, snap_gpu, copy_len));
    }

    /// Looks up a previously cached whole-buffer instance snapshot covering
    /// `[descs .. descs + len)` of `res_raw`, returning its GPU VA if present.
    pub(crate) fn lookup_inst_snapshot(&self, res_raw: usize, descs: u64, len: u64) -> Option<u64> {
        if !self.has_recording.load(Ordering::Acquire) {
            return None;
        }
        let st = self.lock();
        if !st.is_open {
            return None;
        }
        for &(r, start, snap_gpu, snap_len) in &st.inst_snapshots {
            if r == res_raw
                && descs >= start
                && descs.saturating_add(len) <= start.saturating_add(snap_len)
            {
                return Some(snap_gpu + (descs - start));
            }
        }
        None
    }

    /// Returns the list of `(Shadow resource ptr, start, end)` ranges GPU-written
    /// by this list (fast lock-free empty check when none were recorded).
    pub(crate) fn written_ranges(&self) -> Vec<ResourceRange> {
        if !self.has_writes.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.lock().written_ranges.clone()
    }

    /// Runs `f` with an open compute command list on this `HostList`, lazily
    /// acquiring one from [`AsyncRtEngine`]. Returns `None` if the engine is
    /// unavailable or list allocation/reset fails (caller falls back inline).
    pub(crate) fn with_open<R>(
        &self,
        f: impl FnOnce(
            &ID3D12GraphicsCommandList,
            &ID3D12GraphicsCommandList4,
            &ListZones,
            &mut Vec<ScratchBuf>,
        ) -> R,
    ) -> Option<R> {
        let mut st = self.lock();
        if st.slot.is_none() {
            let slot = acquire_list()?;
            if slot.open().is_err() {
                recycle_unused_list(slot);
                return None;
            }
            st.slot = Some(slot);
            st.is_open = true;
            self.has_recording.store(true, Ordering::Release);
        } else if !st.is_open {
            // Recording already closed (e.g., list closed before another call) — fall back inline.
            return None;
        }
        let ListAsyncState {
            slot, scratches, ..
        } = &mut *st;
        let slot = slot.as_ref()?;
        Some(f(&slot.list, &slot.list4, &slot.zones, scratches))
    }

    pub(crate) fn add_read_ranges(&self, ranges: impl IntoIterator<Item = ResourceRange>) {
        let mut st = self.lock();
        for (p, s, e) in ranges {
            if p != 0 {
                if !st.read_resources.contains(&p) {
                    st.read_resources.push(p);
                }
                push_merged_range(&mut st.read_ranges, p, s, e);
            }
        }
    }

    pub(crate) fn note_call(&self, dxr_builds: u32) {
        let mut st = self.lock();
        st.calls += 1;
        st.dxr_builds += dxr_builds;
    }

    /// Records title scratch VA spans and acceleration-structure destination addresses for
    /// builds offloaded onto this open async-RT list so redundant pure-scratch UAV barriers
    /// between consecutive async RT calls (such as batched TLAS `16 + 16 + 6`) can be safely
    /// absorbed without polluting the direct command list or forcing extra splits/snapshots.
    pub(crate) fn record_offloaded_meta(&self, scratch_spans: &[(u64, u64)], targets: &[u64]) {
        if scratch_spans.is_empty() && targets.is_empty() {
            return;
        }
        let mut st = self.lock();
        for &(lo_in, hi_in) in scratch_spans {
            if lo_in >= hi_in {
                continue;
            }
            let mut lo = lo_in;
            let mut hi = hi_in;
            let mut i = 0;
            while i < st.title_scratch_spans.len() {
                let (s_lo, s_hi) = st.title_scratch_spans[i];
                if lo <= s_hi && s_lo <= hi {
                    lo = lo.min(s_lo);
                    hi = hi.max(s_hi);
                    st.title_scratch_spans.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            st.title_scratch_spans.push((lo, hi));
        }
        for &t in targets {
            if t != 0 && !st.targets.contains(&t) {
                st.targets.push(t);
            }
        }
    }

    /// Returns `true` iff this list has an open async-RT recording and `entry_span` overlaps a
    /// bypassed title scratch span while remaining completely disjoint from all read geometry
    /// input spans and built acceleration-structure targets.
    pub(crate) fn matches_pure_scratch_span(&self, entry_span: (u64, u64)) -> bool {
        let (e_lo, e_hi) = entry_span;
        if e_lo >= e_hi || !self.has_recording.load(Ordering::Acquire) {
            return false;
        }
        let st = self.lock();
        if !st.is_open || st.title_scratch_spans.is_empty() {
            return false;
        }
        let overlaps_scratch = st
            .title_scratch_spans
            .iter()
            .any(|&(s_lo, s_hi)| e_lo < s_hi && s_lo < e_hi);
        if !overlaps_scratch {
            return false;
        }
        let overlaps_read = st
            .read_ranges
            .iter()
            .any(|&(_, r_lo, r_hi)| e_lo < r_hi as u64 && (r_lo as u64) < e_hi);
        if overlaps_read {
            return false;
        }
        !st.targets.iter().any(|&t| t >= e_lo && t < e_hi)
    }

    /// Closes an open async-RT compute list on the recording worker thread
    /// (called from `HostList::close_impl`).
    pub(crate) fn close_if_open(&self) {
        if !self.has_recording.load(Ordering::Acquire) {
            return;
        }
        let mut st = self.lock();
        if st.is_open {
            st.is_open = false;
            if let Some(slot) = st.slot.as_ref()
                && let Err(why) = slot.close()
            {
                end_on_gpu_failure(format_args!(
                    "async RT compute command list failed to close ({why})"
                ));
            }
        }
    }

    /// Extracts the closed [`AsyncRtRecording`] for submission in `Host::gather`.
    pub(crate) fn take_ready(&self) -> Option<AsyncRtRecording> {
        if !self.has_recording.load(Ordering::Acquire) {
            return None;
        }
        let mut st = self.lock();
        if st.is_open {
            st.is_open = false;
            if let Some(slot) = st.slot.as_ref()
                && let Err(why) = slot.close()
            {
                end_on_gpu_failure(format_args!(
                    "async RT compute command list failed to close at submit ({why})"
                ));
            }
        }
        let slot = st.slot.take()?;
        self.has_recording.store(false, Ordering::Release);
        let scratches = std::mem::take(&mut st.scratches);
        let read_resources = std::mem::take(&mut st.read_resources);
        let read_ranges = std::mem::take(&mut st.read_ranges);
        let calls = std::mem::take(&mut st.calls);
        let dxr_builds = std::mem::take(&mut st.dxr_builds);
        st.inst_snapshots.clear();
        st.title_scratch_spans.clear();
        st.targets.clear();
        Some(AsyncRtRecording {
            slot,
            scratches,
            read_resources,
            read_ranges,
            calls,
            dxr_builds,
        })
    }

    /// Clears all state on `HostList::forget_recording` or `Drop`, returning
    /// any unsubmitted compute list slot and scratch buffers to the pools.
    pub(crate) fn clear(&self) {
        self.reads_rt.store(false, Ordering::Relaxed);
        let had_rec = self.has_recording.swap(false, Ordering::AcqRel);
        let had_writes = self.has_writes.swap(false, Ordering::AcqRel);
        if !had_rec && !had_writes {
            return;
        }
        let (slot, was_open, scratches) = {
            let mut st = self.lock();
            st.read_resources.clear();
            st.read_ranges.clear();
            st.written_ranges.clear();
            st.inst_snapshots.clear();
            st.title_scratch_spans.clear();
            st.targets.clear();
            st.calls = 0;
            st.dxr_builds = 0;
            let was_open = std::mem::take(&mut st.is_open);
            (st.slot.take(), was_open, std::mem::take(&mut st.scratches))
        };
        if let Some(s) = slot {
            if was_open {
                s.close_discard();
            }
            recycle_unused_list(s);
        }
        if !scratches.is_empty() {
            recycle_unused_scratches(scratches);
        }
    }
}

impl Drop for ListAsyncRt {
    fn drop(&mut self) {
        self.clear();
    }
}

// ---- Singleton Hardware Async Compute RT Engine ----

struct InFlightBatch {
    fence: u64,
    slots: Vec<ComputeListSlot>,
    scratches: Vec<ScratchBuf>,
    stamp: SubmitStamp,
}

struct EngineState {
    free_lists: Vec<ComputeListSlot>,
    free_scratches: Vec<ScratchBuf>,
    free_scratch_bytes: u64,
    in_flight: VecDeque<InFlightBatch>,
    /// `(rt_fence, read_resources, read_ranges)` registered at planning time
    /// (under `Host::submitted`) so subsequent submissions detect exact copy
    /// (whole-resource) and shader-UAV (byte-range) write hazards even while
    /// earlier packets are still queued in `pegasus-submit`.
    tracked_reads: VecDeque<(u64, Vec<usize>, Vec<ResourceRange>)>,
    /// Highest `rt_fence` assigned during planning (under `Host::submitted`).
    rt_fence_cursor: u64,
    /// Highest `rt_fence` `MAIN` has been scheduled to wait for.
    main_waited_rt: u64,
    /// Highest `rt_fence` `COPY` has been told to wait for.
    copy_waited_rt: u64,
    /// Highest `MAIN` / `COPY` fences `ASYNC_RT` has already waited on.
    rt_waited_main: u64,
    rt_waited_copy: u64,
}

impl EngineState {
    fn new() -> Self {
        Self {
            free_lists: Vec::new(),
            free_scratches: Vec::new(),
            free_scratch_bytes: 0,
            in_flight: VecDeque::new(),
            tracked_reads: VecDeque::new(),
            rt_fence_cursor: 0,
            main_waited_rt: 0,
            copy_waited_rt: 0,
            rt_waited_main: 0,
            rt_waited_copy: 0,
        }
    }

    fn push_scratch(&mut self, buf: ScratchBuf) {
        if self.free_scratch_bytes.saturating_add(buf.bytes) <= MAX_IDLE_SCRATCH_BYTES {
            self.free_scratch_bytes += buf.bytes;
            self.free_scratches.push(buf);
        }
        // Else drop excess scratch buffer to bound idle VRAM on 8 GB GPUs.
    }

    fn reclaim(&mut self, completed_val: u64) -> Vec<(Vec<ComputeListSlot>, SubmitStamp)> {
        while let Some((f, _, _)) = self.tracked_reads.front() {
            if *f <= completed_val {
                self.tracked_reads.pop_front();
            } else {
                break;
            }
        }
        let mut landed = Vec::new();
        while let Some(front) = self.in_flight.front() {
            if front.fence <= completed_val {
                let done = self.in_flight.pop_front().unwrap();
                for s in done.scratches {
                    self.push_scratch(s);
                }
                landed.push((done.slots, done.stamp));
            } else {
                break;
            }
        }
        landed
    }
}

struct AsyncRtEngine {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    idle_event: HANDLE,
    pending_atomic: AtomicU64,
    /// Lock-free mirror of `!state.tracked_reads.is_empty()` updated strictly under `state`
    /// mutex so `hazard_fence_for*` and `Host::copy_send_refs` skip mutex locks, COM
    /// `GetCompletedValue()` calls, and 2,800-copy destination scans whenever no async-RT batch
    /// is in flight.
    has_tracked_reads: AtomicBool,
    state: Mutex<EngineState>,
}

// SAFETY: D3D12 queue/fence are free-threaded; `idle_event` is used only under
// `Host::settle` / synchronous waits; mutable pools are guarded by `state`.
unsafe impl Send for AsyncRtEngine {}
unsafe impl Sync for AsyncRtEngine {}

static ENGINE: OnceLock<Option<AsyncRtEngine>> = OnceLock::new();

/// Whether hardware async-compute RT offload (`ASYNC_RT` queue) is permitted for this GPU.
///
/// Disabled strictly when conservative RT-safe protection is active (`Host::rt_safe_enabled`,
/// i.e. AMD RDNA 2 or Intel Arc), keeping RT builds inline on `MAIN` with strict per-wave barriers
/// while leaving NVIDIA, AMD RDNA 3, and AMD RDNA 4 at full async overlap speed.
#[inline]
pub(crate) const fn allow_async_rt_offload(opt_async_rt: bool, rt_safe: bool) -> bool {
    opt_async_rt && !rt_safe
}

fn engine() -> Option<&'static AsyncRtEngine> {
    let async_rt_on = allow_async_rt_offload(
        crate::perf_flags::opt_async_rt(),
        crate::host::Host::rt_safe_enabled(),
    );
    if !async_rt_on && !pegasus_framegraph::auto_async_enabled() {
        return None;
    }
    ENGINE
        .get_or_init(|| {
            let host = host::host()?;
            let desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            };
            // SAFETY: standard D3D12 compute queue, fence, and auto-reset event creation.
            let made = unsafe {
                let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&desc).ok()?;
                crate::host::name(&queue, || "Pegasus ASYNC_RT".into());
                let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let idle_event = CreateEventW(None, false, false, None).ok()?;
                Some(AsyncRtEngine {
                    queue,
                    fence,
                    idle_event,
                    pending_atomic: AtomicU64::new(0),
                    has_tracked_reads: AtomicBool::new(false),
                    state: Mutex::new(EngineState::new()),
                })
            };
            if made.is_some() {
                tracing::info!(
                    async_rt = crate::perf_flags::opt_async_rt(),
                    auto_async = pegasus_framegraph::auto_async_enabled(),
                    "async compute engine: dedicated hardware D3D12_COMMAND_LIST_TYPE_COMPUTE \
                     queue ready (Host::signalled[COMPUTE] untouched)"
                );
            } else {
                tracing::warn!(
                    "async compute engine: hardware compute queue unavailable; falling back inline"
                );
            }
            made
        })
        .as_ref()
}

/// Fast lock-free check whether the async compute engine has been initialized and is active.
#[inline]
pub(crate) fn is_active() -> bool {
    ENGINE.get().is_some_and(Option::is_some)
}

/// Fast lock-free check whether any in-flight or planned async-RT batch currently has tracked
/// buffer read hazards. Avoids mutex locks, COM fence reads, and copy-destination scans when idle.
#[inline]
pub(crate) fn has_tracked_reads() -> bool {
    ENGINE
        .get()
        .and_then(Option::as_ref)
        .is_some_and(|eng| eng.has_tracked_reads.load(Ordering::Acquire))
}

/// Initializes (when `PEGASUS_OPT_ASYNC_RT` is enabled and conservative RT-safe mode is off)
/// and reports whether hardware async RT offload is available for `rt/build.rs`.
#[inline]
pub(crate) fn available() -> bool {
    allow_async_rt_offload(
        crate::perf_flags::opt_async_rt(),
        crate::host::Host::rt_safe_enabled(),
    ) && engine().is_some()
}

/// Initializes (if `PEGASUS_FG_AUTO_ASYNC=1`) and reports whether Phase 3B auto-async
/// compute offload onto `AsyncRtEngine::queue` is available.
#[inline]
pub(crate) fn auto_async_available() -> bool {
    pegasus_framegraph::auto_async_enabled() && engine().is_some()
}

/// Attempts to reserve one Phase 3B auto-async compute wave slot for `frame_idx`,
/// enforcing the strict `<= MAX_AUTO_ASYNC_WAVES_PER_FRAME` (`<= 2`) budget.
pub(crate) fn try_reserve_auto_async_slot(frame_idx: u64) -> bool {
    let mut guard = AUTO_ASYNC_FRAME_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.0 != frame_idx {
        *guard = (frame_idx, 0);
    }
    if guard.1 >= MAX_AUTO_ASYNC_WAVES_PER_FRAME {
        return false;
    }
    guard.1 += 1;
    true
}

/// Refunds a reserved Phase 3B auto-async wave slot when compute list recording falls back inline.
pub(crate) fn refund_auto_async_slot(frame_idx: u64) {
    let mut guard = AUTO_ASYNC_FRAME_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.0 == frame_idx && guard.1 > 0 {
        guard.1 -= 1;
    }
}

/// Records an eligible pure-compute `CmdStream` from `source` onto a pooled `ASYNC_RT`
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` slot for Phase 3B overlap against `MAIN` graphics work.
///
/// Strictly uses `AsyncRtEngine::queue` + private fence (`Host::signalled[COMPUTE]` stays `0`).
pub(crate) fn record_auto_async_stream(
    source: &crate::host::HostList,
    footprint: &crate::host::AutoAsyncFootprint,
) -> Option<AsyncRtRecording> {
    if !auto_async_available() {
        return None;
    }
    let slot = acquire_list()?;
    if slot.list7.is_none() {
        recycle_unused_list(slot);
        return None;
    }
    if slot.open().is_err() {
        recycle_unused_list(slot);
        return None;
    }
    let (calls, touched_resources) = source.coalesce.replay_onto_compute_slot(
        &slot.list,
        slot.list7.as_ref().unwrap(),
        &slot.zones,
    );
    if calls == 0 {
        slot.close_discard();
        recycle_unused_list(slot);
        return None;
    }
    if slot.close().is_err() {
        slot.zones.reset();
        recycle_unused_list(slot);
        return None;
    }

    let mut read_resources = touched_resources;
    let mut read_ranges = source.async_rt.written_ranges();
    for &p in &footprint.buffer_ptrs {
        if p != 0 && !read_resources.contains(&p) {
            read_resources.push(p);
        }
    }
    for &p in &read_resources {
        if p != 0 && !read_ranges.iter().any(|&(r, _, _)| r == p) {
            push_merged_range(&mut read_ranges, p, 0, usize::MAX);
        }
    }

    STAT_AUTO_ASYNC_WAVES.fetch_add(1, Ordering::Relaxed);
    pegasus_framegraph::record_async_wave_offloaded(1);

    Some(AsyncRtRecording {
        slot,
        scratches: Vec::new(),
        read_resources,
        read_ranges,
        calls,
        dxr_builds: 0,
    })
}

/// Highest submitted/planned fence value on `ASYNC_RT` (`0` when inactive).
#[inline]
pub(crate) fn submitted() -> u64 {
    let Some(Some(eng)) = ENGINE.get() else {
        return 0;
    };
    eng.pending_atomic.load(Ordering::Acquire)
}

/// Current GPU-completed fence value on `ASYNC_RT` (`u64::MAX` when inactive).
#[inline]
pub(crate) fn completed() -> u64 {
    let Some(Some(eng)) = ENGINE.get() else {
        return u64::MAX;
    };
    // SAFETY: plain read of our own fence's completed value.
    unsafe { eng.fence.GetCompletedValue() }
}

/// Lock-free check returning `true` when an async-RT compute batch has been planned or
/// submitted and has not yet retired on the GPU. Used by `pegasus-submit` to prioritize
/// immediate ready-prefix `DIRECT` dispatch during async-RT build windows so even frames
/// achieve the same `100%` `COMPUTE`/`DIRECT` overlap as odd frames.
#[inline]
pub(crate) fn has_gpu_in_flight() -> bool {
    let Some(Some(eng)) = ENGINE.get() else {
        return false;
    };
    let pending = eng.pending_atomic.load(Ordering::Acquire);
    if pending == 0 {
        return false;
    }
    // SAFETY: plain read of our own fence's completed value.
    unsafe { eng.fence.GetCompletedValue() < pending }
}

/// Arms `event` to fire when `ASYNC_RT`'s fence reaches `value` (for `relay_worker`).
pub(crate) fn arm_fence_event(value: u64, event: HANDLE) -> windows::core::Result<()> {
    let Some(Some(eng)) = ENGINE.get() else {
        return Ok(());
    };
    // SAFETY: our own fence and caller's valid Win32 event handle.
    unsafe { eng.fence.SetEventOnCompletion(value, event) }
}

/// Reclaims completed async-RT batches, landing their compute `cardzones` and
/// returning finished command lists and scratch buffers to their pools.
pub(crate) fn reclaim_completed() {
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    // SAFETY: plain fence query.
    let done = unsafe { eng.fence.GetCompletedValue() };
    let landed = {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        let landed = st.reclaim(done);
        if st.tracked_reads.is_empty() {
            eng.has_tracked_reads.store(false, Ordering::Release);
        }
        landed
    };
    if landed.is_empty() {
        return;
    }
    let mut returned_slots = Vec::new();
    for (slots, stamp) in landed {
        for slot in slots {
            cardzones::land_compute_zones(&slot.zones, stamp);
            slot.zones.reset();
            returned_slots.push(slot);
        }
    }
    let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
    for slot in returned_slots {
        if st.free_lists.len() < MAX_IDLE_LISTS {
            st.free_lists.push(slot);
        }
    }
}

fn acquire_list() -> Option<ComputeListSlot> {
    let eng = engine()?;
    reclaim_completed();
    {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = st.free_lists.pop() {
            return Some(slot);
        }
    }
    let host = host::host()?;
    ComputeListSlot::create(&host.device).ok()
}

fn recycle_unused_list(slot: ComputeListSlot) {
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.free_lists.len() < MAX_IDLE_LISTS {
        st.free_lists.push(slot);
    }
}

fn recycle_unused_scratches(scratches: Vec<ScratchBuf>) {
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
    for buf in scratches {
        st.push_scratch(buf);
    }
}

/// Rounds async-RT UAV scratch allocation sizes up to half-power-of-two buckets
/// (`64K, 128K, 256K, 384K, 512K, 768K, 1M, 1.5M, 2M, 3M, 4M, 6M, 8M, 12M, 16M, ...`)
/// so frame-to-frame super-batch scratch jitter achieves ~100% pool reuse with zero
/// steady-state WDDM `CreateCommittedResource` churn while bounding slack to `<= 33%`.
#[inline]
pub(crate) fn quantize_scratch_bytes(bytes: u64) -> u64 {
    let aligned = bytes.max(MIN_SCRATCH_BYTES).next_multiple_of(256);
    if aligned <= (256 << 10) {
        return aligned.next_power_of_two();
    }
    let Some(hi) = aligned.checked_next_power_of_two() else {
        return aligned;
    };
    let lo = hi >> 1;
    let mid = lo + (lo >> 1);
    if aligned <= mid { mid } else { hi }
}

/// Allocates a private device-local UAV scratch buffer of at least `bytes`
/// from the fence-gated scratch pool (or creates a new committed buffer).
pub(crate) fn alloc_scratch(bytes: u64) -> Option<ScratchBuf> {
    let eng = engine()?;
    let need = bytes.max(MIN_SCRATCH_BYTES).next_multiple_of(256);
    {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        // Best-fit among pooled buffers at least `need` bytes and at most 4x `need`
        // (avoids locking a giant buffer for a tiny build).
        let cap = need.saturating_mul(4);
        let best = st
            .free_scratches
            .iter()
            .enumerate()
            .filter(|(_, b)| b.bytes >= need && b.bytes <= cap)
            .min_by_key(|(_, b)| b.bytes)
            .map(|(idx, _)| idx);
        if let Some(idx) = best {
            let buf = st.free_scratches.swap_remove(idx);
            st.free_scratch_bytes = st.free_scratch_bytes.saturating_sub(buf.bytes);
            STAT_SCRATCH_REUSES.fetch_add(1, Ordering::Relaxed);
            return Some(buf);
        }
    }
    let alloc_bytes = quantize_scratch_bytes(need);
    let host = host::host()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: alloc_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: valid D3D12 default-heap UAV buffer creation (COMMON promotes implicitly to UAV).
    unsafe {
        host.device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
            .ok()?;
    }
    let resource = resource?;
    crate::hostmem::committed(crate::hostmem::HostPool::RayTracing, &heap, &resource);
    crate::host::name(&resource, || "pegasus async RT: pooled UAV scratch".into());
    STAT_SCRATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: live D3D12 buffer.
    let gpu = unsafe { resource.GetGPUVirtualAddress() };
    Some(ScratchBuf {
        resource,
        gpu,
        bytes: alloc_bytes,
    })
}

/// Checks whether any currently in-flight (or planned) async-RT batch reads one
/// of `written_resources` (whole-resource check for `CopyBufferRegion` state
/// transitions), returning the highest `async_rt_fence` to wait for.
pub(crate) fn hazard_fence_for(written_resources: &[usize]) -> Option<u64> {
    if written_resources.is_empty() {
        return None;
    }
    let Some(Some(eng)) = ENGINE.get() else {
        return None;
    };
    if !eng.has_tracked_reads.load(Ordering::Acquire) {
        return None;
    }
    // SAFETY: plain fence read.
    let done = unsafe { eng.fence.GetCompletedValue() };
    let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
    while let Some((f, _, _)) = st.tracked_reads.front() {
        if *f <= done {
            st.tracked_reads.pop_front();
        } else {
            break;
        }
    }
    if st.tracked_reads.is_empty() {
        eng.has_tracked_reads.store(false, Ordering::Release);
        return None;
    }
    let mut needed: u64 = 0;
    for (fence, reads, _) in &st.tracked_reads {
        if *fence > needed && reads.iter().any(|r| written_resources.contains(r)) {
            needed = *fence;
        }
    }
    (needed > 0).then_some(needed)
}

/// Checks whether any currently in-flight (or planned) async-RT batch reads a
/// byte range overlapping `written_ranges` (exact byte-range check for UAV
/// shader writes on giant shared heap `Shadow` buffers), returning the highest
/// `async_rt_fence` to wait for.
pub(crate) fn hazard_fence_for_ranges(written_ranges: &[ResourceRange]) -> Option<u64> {
    if written_ranges.is_empty() {
        return None;
    }
    let Some(Some(eng)) = ENGINE.get() else {
        return None;
    };
    if !eng.has_tracked_reads.load(Ordering::Acquire) {
        return None;
    }
    // SAFETY: plain fence read.
    let done = unsafe { eng.fence.GetCompletedValue() };
    let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
    while let Some((f, _, _)) = st.tracked_reads.front() {
        if *f <= done {
            st.tracked_reads.pop_front();
        } else {
            break;
        }
    }
    if st.tracked_reads.is_empty() {
        eng.has_tracked_reads.store(false, Ordering::Release);
        return None;
    }
    let mut needed: u64 = 0;
    for (fence, _, read_ranges) in &st.tracked_reads {
        if *fence > needed && ranges_overlap(read_ranges, written_ranges) {
            needed = *fence;
        }
    }
    (needed > 0).then_some(needed)
}

/// Helper for intra-submission byte-range overlap check, returning the first
/// conflicting `(read_range, write_range)` pair if any.
#[inline]
pub(crate) fn find_range_overlap(
    reads: &[ResourceRange],
    writes: &[ResourceRange],
) -> Option<(ResourceRange, ResourceRange)> {
    for &r in reads {
        for &w in writes {
            if r.0 == w.0 && r.1 < w.2 && w.1 < r.2 {
                return Some((r, w));
            }
        }
    }
    None
}

/// Inserts a GPU `Wait` on `copy_queue` if any destination buffer in
/// `written_resources` is currently being read by an in-flight async-RT batch.
pub(crate) fn copy_wait_for_writes(copy_queue: &ID3D12CommandQueue, written_resources: &[usize]) {
    let Some(needed) = hazard_fence_for(written_resources) else {
        return;
    };
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    {
        let st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        if needed <= st.copy_waited_rt {
            return;
        }
    }
    // Ensure the `LaunchRt` that signals `needed` has been submitted first.
    crate::pegasus_submit::drain();
    // SAFETY: plain fence query.
    if unsafe { eng.fence.GetCompletedValue() } >= needed {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        st.copy_waited_rt = st.copy_waited_rt.max(needed);
        return;
    }
    // SAFETY: both queue and fence belong to our host device.
    if let Err(why) = unsafe { copy_queue.Wait(&eng.fence, needed) } {
        end_on_gpu_failure(format_args!(
            "copy queue could not wait for async RT fence {needed} ({why})"
        ));
    }
    {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        st.copy_waited_rt = st.copy_waited_rt.max(needed);
    }
    STAT_COPY_WAITS.fetch_add(1, Ordering::Relaxed);
}

/// Issues a GPU `Wait` on `queue` (`MAIN` or `COMPUTE`) for `rt_val` if the
/// async-RT fence has not already passed `rt_val`.
pub(crate) fn direct_wait(queue: &ID3D12CommandQueue, queue_idx: usize, rt_val: u64) {
    if rt_val == 0 {
        return;
    }
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    // SAFETY: plain fence query.
    if unsafe { eng.fence.GetCompletedValue() } >= rt_val {
        return;
    }
    // SAFETY: both queue and fence belong to our host device; `rt_val` was
    // already signalled on `eng.queue` in FIFO order.
    if let Err(why) = unsafe { queue.Wait(&eng.fence, rt_val) } {
        end_on_gpu_failure(format_args!(
            "host queue {queue_idx} could not wait for async RT fence {rt_val} ({why})"
        ));
    }
    cardzones::behind(queue_idx, cardzones::WAIT_OTHER);
}

/// Drains `pegasus-submit` and puts `queue` behind all currently pending
/// async-RT work (used before tile unmaps, non-riding `card_before` hazards,
/// and title `COMPUTE` queue interop).
pub(crate) fn direct_wait_pending(queue: &ID3D12CommandQueue, queue_idx: usize) {
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    let pending = eng.pending_atomic.load(Ordering::Acquire);
    if pending == 0 {
        return;
    }
    // SAFETY: plain fence query.
    if unsafe { eng.fence.GetCompletedValue() } >= pending {
        if queue_idx == crate::queues::MAIN {
            let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
            st.main_waited_rt = st.main_waited_rt.max(pending);
        }
        return;
    }
    crate::pegasus_submit::drain();
    direct_wait(queue, queue_idx, pending);
    if queue_idx == crate::queues::MAIN {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        st.main_waited_rt = st.main_waited_rt.max(pending);
    }
    STAT_CONSUMER_WAITS.fetch_add(1, Ordering::Relaxed);
}

/// Plans a submission's `SubmitOp`s under `Host::submitted`, allocating
/// `async_rt_fence` values and registering read-resource hazard entries
/// immediately before the packet is enqueued onto `pegasus-submit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_submission(
    list_count: usize,
    cut_ends: &[usize],
    pre_wait_rt: Option<u64>,
    rt_events: Vec<RtEvent<AsyncRtRecording>>,
    copy_wait: Option<u64>,
    main_fence_top: &mut u64,
    hazard_wait_count: u64,
) -> (Vec<SubmitOp>, Vec<u64>, u64, u64) {
    // Fast path when async RT engine has never been created.
    let Some(Some(eng)) = ENGINE.get() else {
        let mut rt_cursor = 0u64;
        let mut main_waited = 0u64;
        let planned = plan_submit_ops(
            list_count,
            cut_ends,
            None,
            Vec::<RtEvent<AsyncRtRecording>>::new(),
            copy_wait,
            main_fence_top,
            &mut rt_cursor,
            &mut main_waited,
        );
        let ops = planned
            .ops
            .into_iter()
            .map(|op| match op {
                PlanOp::MainExec(r) => SubmitOp::MainExec(r),
                PlanOp::MainSignal { value, is_cut } => SubmitOp::MainSignal { value, is_cut },
                PlanOp::MainWaitRt(v) => SubmitOp::MainWaitRt(v),
                PlanOp::LaunchRt { .. } => unreachable!(),
            })
            .collect();
        return (ops, planned.marks, planned.final_fence, 0);
    };

    let planned = {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut rt_cursor = st.rt_fence_cursor;
        let mut main_waited = st.main_waited_rt;
        let planned = plan_submit_ops(
            list_count,
            cut_ends,
            pre_wait_rt,
            rt_events,
            copy_wait,
            main_fence_top,
            &mut rt_cursor,
            &mut main_waited,
        );
        st.rt_fence_cursor = rt_cursor;
        st.main_waited_rt = main_waited;
        eng.pending_atomic.store(rt_cursor, Ordering::Release);
        for op in &planned.ops {
            if let PlanOp::LaunchRt {
                recordings,
                rt_fence,
                ..
            } = op
            {
                let mut reads: Vec<usize> = Vec::new();
                let mut ranges: Vec<ResourceRange> = Vec::new();
                for rec in recordings {
                    for &p in &rec.read_resources {
                        if !reads.contains(&p) {
                            reads.push(p);
                        }
                    }
                    for &(p, s, e) in &rec.read_ranges {
                        push_merged_range(&mut ranges, p, s, e);
                    }
                }
                if !reads.is_empty() {
                    st.tracked_reads.push_back((*rt_fence, reads, ranges));
                    eng.has_tracked_reads.store(true, Ordering::Release);
                }
            }
        }
        planned
    };

    if planned.producer_signals > 0 {
        STAT_PRODUCER_SIGNALS.fetch_add(planned.producer_signals, Ordering::Relaxed);
    }
    if planned.consumer_waits > 0 {
        STAT_CONSUMER_WAITS.fetch_add(planned.consumer_waits, Ordering::Relaxed);
    }
    if hazard_wait_count > 0 {
        STAT_HAZARD_WAITS.fetch_add(hazard_wait_count, Ordering::Relaxed);
    }

    let ops = planned
        .ops
        .into_iter()
        .map(|op| match op {
            PlanOp::MainExec(r) => SubmitOp::MainExec(r),
            PlanOp::MainSignal { value, is_cut } => SubmitOp::MainSignal { value, is_cut },
            PlanOp::MainWaitRt(v) => SubmitOp::MainWaitRt(v),
            PlanOp::LaunchRt {
                recordings,
                rt_fence,
                wait_main_fence,
                wait_copy_fence,
            } => SubmitOp::LaunchRt(AsyncRtBatch {
                recordings,
                rt_fence,
                wait_main_fence,
                wait_copy_fence,
            }),
        })
        .collect();

    (
        ops,
        planned.marks,
        planned.final_fence,
        planned.max_rt_fence,
    )
}

/// Launches a coalesced [`AsyncRtBatch`] on the hardware `COMPUTE` queue in
/// strict FIFO order behind its producer `MAIN` and `COPY` fences.
pub(crate) fn launch(
    batch: AsyncRtBatch,
    main_fence: &ID3D12Fence,
    copy_fence: &ID3D12Fence,
) -> windows::core::Result<()> {
    let Some(Some(eng)) = ENGINE.get() else {
        return Ok(());
    };
    reclaim_completed();

    let (need_copy, need_main) = {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        let need_copy = batch.wait_copy_fence.filter(|&c| c > st.rt_waited_copy);
        if let Some(c) = need_copy {
            st.rt_waited_copy = c;
        }
        let need_main =
            (batch.wait_main_fence > st.rt_waited_main).then_some(batch.wait_main_fence);
        if let Some(m) = need_main {
            st.rt_waited_main = m;
        }
        (need_copy, need_main)
    };

    // SAFETY: fences and compute queue belong to our host device; both producer
    // signals were already queued before this FIFO step.
    unsafe {
        if let Some(c) = need_copy
            && copy_fence.GetCompletedValue() < c
        {
            eng.queue.Wait(copy_fence, c)?;
        }
        if let Some(m) = need_main
            && main_fence.GetCompletedValue() < m
        {
            eng.queue.Wait(main_fence, m)?;
        }
    }

    let mut cmd_lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(batch.recordings.len());
    let mut slots: Vec<ComputeListSlot> = Vec::with_capacity(batch.recordings.len());
    let mut scratches: Vec<ScratchBuf> = Vec::new();
    let mut total_calls = 0u64;
    let mut total_builds = 0u64;

    for rec in batch.recordings {
        cmd_lists.push(rec.slot.list.cast().ok());
        slots.push(rec.slot);
        scratches.extend(rec.scratches);
        total_calls += u64::from(rec.calls);
        total_builds += u64::from(rec.dxr_builds);
    }

    let stamp = cardzones::stamp_for_queue(&eng.queue);
    // SAFETY: all command lists are closed; queue and fence are ours.
    unsafe {
        if !cmd_lists.is_empty() {
            eng.queue.ExecuteCommandLists(&cmd_lists);
        }
        eng.queue.Signal(&eng.fence, batch.rt_fence)?;
    }

    let list_count = cmd_lists.len();
    crate::queues::record_hw_submit(list_count);
    for _ in 0..total_builds {
        crate::queues::record_hw_dxr_build();
    }
    STAT_BATCHES.fetch_add(1, Ordering::Relaxed);
    CUM_BATCHES.fetch_add(1, Ordering::Relaxed);
    STAT_LISTS.fetch_add(list_count as u64, Ordering::Relaxed);
    STAT_CALLS.fetch_add(total_calls, Ordering::Relaxed);
    STAT_DXR_BUILDS.fetch_add(total_builds, Ordering::Relaxed);
    CUM_DXR_BUILDS.fetch_add(total_builds, Ordering::Relaxed);

    {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        st.in_flight.push_back(InFlightBatch {
            fence: batch.rt_fence,
            slots,
            scratches,
            stamp,
        });
    }
    drop(cmd_lists);
    Ok(())
}

/// Blocks the calling CPU thread until all planned async-RT work has finished
/// on the GPU (called from `Host::settle` and synchronous `run_and_wait`).
pub(crate) fn wait_idle() {
    let Some(Some(eng)) = ENGINE.get() else {
        return;
    };
    crate::pegasus_submit::drain();
    let target = eng.pending_atomic.load(Ordering::Acquire);
    if target == 0 {
        return;
    }
    // SAFETY: plain fence query + wait on our own auto-reset event.
    unsafe {
        if eng.fence.GetCompletedValue() < target
            && eng
                .fence
                .SetEventOnCompletion(target, eng.idle_event)
                .is_ok()
        {
            WaitForSingleObject(eng.idle_event, INFINITE);
        }
    }
    {
        let mut st = eng.state.lock().unwrap_or_else(|e| e.into_inner());
        st.main_waited_rt = st.main_waited_rt.max(target);
    }
    reclaim_completed();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_submission_without_rt_or_cuts_is_single_exec_and_signal() {
        let mut main_top = 10;
        let mut rt_cur = 0;
        let mut main_waited = 0;
        let p = plan_submit_ops::<u32>(
            5,
            &[],
            None,
            Vec::new(),
            None,
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(
            p.ops,
            vec![
                PlanOp::MainExec(0..5),
                PlanOp::MainSignal {
                    value: 11,
                    is_cut: false
                }
            ]
        );
        assert!(p.marks.is_empty());
        assert_eq!(p.final_fence, 11);
        assert_eq!(main_top, 11);
        assert_eq!(p.max_rt_fence, 0);
    }

    #[test]
    fn plain_submission_with_cuts_matches_send_groups_marks() {
        let mut main_top = 4;
        let mut rt_cur = 0;
        let mut main_waited = 0;
        let p = plan_submit_ops::<u32>(
            7,
            &[0, 2, 5],
            None,
            Vec::new(),
            None,
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(p.marks, vec![5, 6, 7]);
        assert_eq!(p.final_fence, 8);
        assert_eq!(
            p.ops,
            vec![
                PlanOp::MainSignal {
                    value: 5,
                    is_cut: true
                },
                PlanOp::MainExec(0..2),
                PlanOp::MainSignal {
                    value: 6,
                    is_cut: true
                },
                PlanOp::MainExec(2..5),
                PlanOp::MainSignal {
                    value: 7,
                    is_cut: true
                },
                PlanOp::MainExec(5..7),
                PlanOp::MainSignal {
                    value: 8,
                    is_cut: false
                },
            ]
        );
    }

    #[test]
    fn consecutive_launches_coalesce_and_defer_wait_past_graphics_draws() {
        let mut main_top = 20;
        let mut rt_cur = 0;
        let mut main_waited = 0;
        let events = vec![
            RtEvent::Launch { pos: 2, rec: 101 },
            RtEvent::Launch { pos: 2, rec: 102 },
            RtEvent::Wait {
                pos: 6,
                target: RtWaitTarget::AllPending,
            },
            // Redundant second consumer wait in same submission must dedup.
            RtEvent::Wait {
                pos: 7,
                target: RtWaitTarget::AllPending,
            },
        ];
        let p = plan_submit_ops(
            8,
            &[],
            None,
            events,
            Some(99),
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(
            p.ops,
            vec![
                PlanOp::MainExec(0..2),
                PlanOp::MainSignal {
                    value: 21,
                    is_cut: false
                },
                PlanOp::LaunchRt {
                    recordings: vec![101, 102],
                    rt_fence: 1,
                    wait_main_fence: 21,
                    wait_copy_fence: Some(99),
                },
                // Graphics draws 2..6 overlap with LaunchRt([101, 102])!
                PlanOp::MainExec(2..6),
                PlanOp::MainWaitRt(1),
                PlanOp::MainExec(6..8),
                PlanOp::MainSignal {
                    value: 22,
                    is_cut: false
                },
            ]
        );
        assert_eq!(p.producer_signals, 1);
        assert_eq!(p.consumer_waits, 1);
        assert_eq!(rt_cur, 1);
        assert_eq!(main_waited, 1);
    }

    #[test]
    fn cross_submit_overlap_and_zero_redundant_producer_signal_at_pos_zero() {
        let mut main_top = 30;
        let mut rt_cur = 0;
        let mut main_waited = 0;

        // Submit 1: RT launch at pos 0 (no ahead lists) + graphics work 0..4, no RT consumer.
        let s1 = plan_submit_ops(
            4,
            &[],
            None,
            vec![RtEvent::Launch { pos: 0, rec: 7 }],
            Some(50),
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(
            s1.ops,
            vec![
                PlanOp::LaunchRt {
                    recordings: vec![7],
                    rt_fence: 1,
                    wait_main_fence: 30,
                    wait_copy_fence: Some(50),
                },
                PlanOp::MainExec(0..4),
                PlanOp::MainSignal {
                    value: 31,
                    is_cut: false
                },
            ]
        );
        assert_eq!(s1.producer_signals, 0);
        assert_eq!(s1.consumer_waits, 0);
        assert_eq!(main_waited, 0);

        // Submit 2: pure graphics rasterization, zero RT waits.
        let s2 = plan_submit_ops::<u32>(
            10,
            &[],
            None,
            Vec::new(),
            None,
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(
            s2.ops,
            vec![
                PlanOp::MainExec(0..10),
                PlanOp::MainSignal {
                    value: 32,
                    is_cut: false
                },
            ]
        );
        assert_eq!(main_waited, 0);

        // Submit 3: first RayQuery consumer at pos 3 waits on rt_fence 1.
        let s3 = plan_submit_ops::<u32>(
            6,
            &[],
            None,
            vec![RtEvent::Wait {
                pos: 3,
                target: RtWaitTarget::AllPending,
            }],
            None,
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(
            s3.ops,
            vec![
                PlanOp::MainExec(0..3),
                PlanOp::MainWaitRt(1),
                PlanOp::MainExec(3..6),
                PlanOp::MainSignal {
                    value: 33,
                    is_cut: false
                },
            ]
        );
        assert_eq!(main_waited, 1);
    }

    #[test]
    fn cut_at_same_pos_runs_before_launch_and_reuses_signal() {
        let mut main_top = 100;
        let mut rt_cur = 5;
        let mut main_waited = 5;
        let p = plan_submit_ops(
            4,
            &[2],
            Some(5), // already waited -> must not emit duplicate MainWaitRt
            vec![RtEvent::Launch { pos: 2, rec: 99 }],
            None,
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(p.marks, vec![101]);
        assert_eq!(
            p.ops,
            vec![
                PlanOp::MainExec(0..2),
                PlanOp::MainSignal {
                    value: 101,
                    is_cut: true
                },
                PlanOp::LaunchRt {
                    recordings: vec![99],
                    rt_fence: 6,
                    wait_main_fence: 101,
                    wait_copy_fence: None,
                },
                PlanOp::MainExec(2..4),
                PlanOp::MainSignal {
                    value: 102,
                    is_cut: false
                },
            ]
        );
        assert_eq!(p.producer_signals, 0);
        assert_eq!(p.consumer_waits, 0);
    }

    #[test]
    fn rt_only_empty_direct_submission_still_launches_and_signals() {
        let mut main_top = 5;
        let mut rt_cur = 0;
        let mut main_waited = 0;
        let p = plan_submit_ops(
            0,
            &[],
            None,
            vec![RtEvent::Launch { pos: 0, rec: 1 }],
            Some(3),
            &mut main_top,
            &mut rt_cur,
            &mut main_waited,
        );
        assert_eq!(
            p.ops,
            vec![
                PlanOp::LaunchRt {
                    recordings: vec![1],
                    rt_fence: 1,
                    wait_main_fence: 5,
                    wait_copy_fence: Some(3),
                },
                PlanOp::MainSignal {
                    value: 6,
                    is_cut: false
                },
            ]
        );
        assert_eq!(p.final_fence, 6);
        assert_eq!(p.max_rt_fence, 1);
    }

    #[test]
    fn merged_resource_ranges_distinguish_disjoint_subranges_on_shared_heap() {
        let mut reads = Vec::new();
        push_merged_range(&mut reads, 0x1000, 0x100, 0x200);
        push_merged_range(&mut reads, 0x1000, 0x200, 0x300);
        assert_eq!(reads, vec![(0x1000, 0x100, 0x300)]);
        // Disjoint write on the same 174 MiB heap resource does not hazard-conflict.
        assert!(!ranges_overlap(&reads, &[(0x1000, 0x400, 0x500)]));
        // Overlapping write on the same resource DOES conflict.
        assert!(ranges_overlap(&reads, &[(0x1000, 0x280, 0x400)]));
        // Same byte range on a different resource does not conflict.
        assert!(!ranges_overlap(&reads, &[(0x2000, 0x100, 0x300)]));
        assert_eq!(
            find_range_overlap(&reads, &[(0x1000, 0x280, 0x400)]),
            Some(((0x1000, 0x100, 0x300), (0x1000, 0x280, 0x400)))
        );
        assert_eq!(find_range_overlap(&reads, &[(0x1000, 0x300, 0x400)]), None);
    }

    #[test]
    fn list_async_rt_snapshot_lookup_requires_open_recording_and_bounds() {
        let rt = ListAsyncRt::default();
        // Inactive / unopened recording never hits.
        rt.add_inst_snapshot(0xdead, 0x1000, 0x8000_0000, 0x20_0000);
        assert_eq!(rt.lookup_inst_snapshot(0xdead, 0x1000, 0x100), None);
        // Simulate an open recording state.
        {
            let mut st = rt.lock();
            st.is_open = true;
            rt.has_recording.store(true, Ordering::Release);
        }
        assert_eq!(
            rt.lookup_inst_snapshot(0xdead, 0x1040, 0x200),
            Some(0x8000_0040)
        );
        // Out-of-bounds or different resource misses cleanly.
        assert_eq!(rt.lookup_inst_snapshot(0xdead, 0x0f00, 0x200), None);
        assert_eq!(rt.lookup_inst_snapshot(0xdead, 0x20_0ff0, 0x100), None);
        assert_eq!(rt.lookup_inst_snapshot(0xbeef, 0x1040, 0x200), None);
        rt.clear();
        assert_eq!(rt.lookup_inst_snapshot(0xdead, 0x1040, 0x200), None);
    }

    #[test]
    fn auto_async_frame_budget_caps_waves_per_frame_and_supports_refund_and_rollover() {
        let f1 = u64::MAX - 11;
        let f2 = u64::MAX - 10;

        // First two reservations succeed; third in same frame is rejected (<= 2 syncs/frame).
        assert!(try_reserve_auto_async_slot(f1));
        assert!(try_reserve_auto_async_slot(f1));
        assert!(!try_reserve_auto_async_slot(f1));

        // Refunding a fallback slot restores capacity for the same frame.
        refund_auto_async_slot(f1);
        assert!(try_reserve_auto_async_slot(f1));
        assert!(!try_reserve_auto_async_slot(f1));

        // Next frame resets the per-frame budget cleanly.
        assert!(try_reserve_auto_async_slot(f2));
        assert!(try_reserve_auto_async_slot(f2));
        assert!(!try_reserve_auto_async_slot(f2));

        // Refunding a stale frame never alters the current frame's counter.
        refund_auto_async_slot(f1);
        assert!(!try_reserve_auto_async_slot(f2));
    }

    #[test]
    fn quantize_scratch_bytes_uses_half_pow2_buckets_aligned_to_256() {
        assert_eq!(quantize_scratch_bytes(0), 64 << 10);
        assert_eq!(quantize_scratch_bytes(1), 64 << 10);
        assert_eq!(quantize_scratch_bytes(64 << 10), 64 << 10);
        assert_eq!(quantize_scratch_bytes((64 << 10) + 1), 128 << 10);
        assert_eq!(quantize_scratch_bytes(256 << 10), 256 << 10);
        assert_eq!(quantize_scratch_bytes((256 << 10) + 1), 384 << 10);
        assert_eq!(quantize_scratch_bytes(384 << 10), 384 << 10);
        assert_eq!(quantize_scratch_bytes((384 << 10) + 1), 512 << 10);
        assert_eq!(quantize_scratch_bytes(2 << 20), 2 << 20);
        assert_eq!(quantize_scratch_bytes(10 << 20), 12 << 20);
        assert_eq!(quantize_scratch_bytes((12 << 20) + 256), 16 << 20);
        for sz in [
            100u64, 300_000, 1_500_000, 9_700_000, 14_300_000, 20_000_000,
        ] {
            let q = quantize_scratch_bytes(sz);
            assert!(q >= sz);
            assert_eq!(q % 256, 0);
        }
    }

    #[test]
    fn list_async_rt_pure_scratch_span_matches_only_disjoint_title_scratch() {
        let rt = ListAsyncRt::default();
        rt.record_offloaded_meta(&[(0x7000_0000, 0x7020_0000)], &[0x9000_1000]);
        rt.add_read_ranges([(0xdead, 0x8000_0000, 0x8001_0000)]);
        // Closed / unopened recording never absorbs.
        assert!(!rt.matches_pure_scratch_span((0x7000_0000, 0x7020_0000)));
        {
            let mut st = rt.lock();
            st.is_open = true;
            rt.has_recording.store(true, Ordering::Release);
        }
        // Pure title scratch sub-range matches.
        assert!(rt.matches_pure_scratch_span((0x7000_0000, 0x7004_0000)));
        // Unrelated buffer misses.
        assert!(!rt.matches_pure_scratch_span((0x6000_0000, 0x6004_0000)));
        // Span overlapping read geometry VB/IB is rejected.
        assert!(!rt.matches_pure_scratch_span((0x7000_0000, 0x8002_0000)));
        // Span overlapping an AS destination target is rejected.
        assert!(!rt.matches_pure_scratch_span((0x7000_0000, 0x9000_2000)));
        rt.clear();
        assert!(!rt.matches_pure_scratch_span((0x7000_0000, 0x7004_0000)));
    }

    #[test]
    fn allow_async_rt_offload_disables_strictly_under_rdna2_rt_safe() {
        assert!(allow_async_rt_offload(true, false));
        assert!(!allow_async_rt_offload(true, true));
        assert!(!allow_async_rt_offload(false, false));
        assert!(!allow_async_rt_offload(false, true));
    }
}
