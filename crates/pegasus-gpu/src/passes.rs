//! Diagnostics: host render-pass lifetime tracker mirroring vkd3d-proton's
//! render-pass begin/suspend/end transitions via in-place host command-list
//! vtable interception.
//!
//! Tracks draws, passes begun/reopened, ending causes, suspension causes,
//! unmarked `ResourceBarrier` transitions, direct compute dispatch dimensions,
//! and per-queue submission statistics across every host `ID3D12GraphicsCommandList`.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{BOOL, HRESULT, Interface as _};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use crate::barriers::tallies;

/// Reasons a host render pass ends (order matches report output and pins).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Ending {
    TitleBarriers = 0,
    TitleSync = 1,
    OurClampAfter = 2,
    OurCopyBefore = 3,
    OurCopyBetween = 4,
    OurCopyAfter = 5,
    OurDump = 6,
    UnmarkedBarrier = 7,
    OurResourceBarrier = 8,
    NewTargets = 9,
    Dispatch = 10,
    IndirectDispatch = 11,
    Rays = 12,
    ResourceCopy = 13,
    Resolve = 14,
    BoundClear = 15,
    UavClear = 16,
    Close = 17,
}

const ENDINGS: usize = 18;

impl Ending {
    const ALL: [Self; ENDINGS] = [
        Self::TitleBarriers,
        Self::TitleSync,
        Self::OurClampAfter,
        Self::OurCopyBefore,
        Self::OurCopyBetween,
        Self::OurCopyAfter,
        Self::OurDump,
        Self::UnmarkedBarrier,
        Self::OurResourceBarrier,
        Self::NewTargets,
        Self::Dispatch,
        Self::IndirectDispatch,
        Self::Rays,
        Self::ResourceCopy,
        Self::Resolve,
        Self::BoundClear,
        Self::UavClear,
        Self::Close,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::TitleBarriers => "title barrier groups",
            Self::TitleSync => "title waits for earlier work (0x420)",
            Self::OurClampAfter => "waits we add after a clamp",
            Self::OurCopyBefore => "waits we add before copies",
            Self::OurCopyBetween => "waits we add between copies",
            Self::OurCopyAfter => "waits we add after copies",
            Self::OurDump => "waits we add for dumps",
            Self::UnmarkedBarrier => "Barrier calls with no site",
            Self::OurResourceBarrier => "our ResourceBarrier calls",
            Self::NewTargets => "new targets",
            Self::Dispatch => "Dispatch calls",
            Self::IndirectDispatch => "ExecuteIndirect of dispatches",
            Self::Rays => "DispatchRays and ray ExecuteIndirect",
            Self::ResourceCopy => "CopyResource calls",
            Self::Resolve => "ResolveSubresource calls",
            Self::BoundClear => "bound target clears",
            Self::UavClear => "UAV clears",
            Self::Close => "Close",
        }
    }
}

/// Reasons a host render pass suspends without discarding attachments.
#[derive(Clone, Copy)]
#[repr(usize)]
enum Suspension {
    BufferCopy = 0,
    TextureCopy = 1,
    QueryBeginEnd = 2,
    QueryResolve = 3,
    ImmediateWrite = 4,
    StructureBuild = 5,
}

const SUSPENSIONS: usize = 6;

impl Suspension {
    const ALL: [Self; SUSPENSIONS] = [
        Self::BufferCopy,
        Self::TextureCopy,
        Self::QueryBeginEnd,
        Self::QueryResolve,
        Self::ImmediateWrite,
        Self::StructureBuild,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::BufferCopy => "CopyBufferRegion calls",
            Self::TextureCopy => "CopyTextureRegion calls",
            Self::QueryBeginEnd => "BeginQuery/EndQuery",
            Self::QueryResolve => "ResolveQueryData calls",
            Self::ImmediateWrite => "WriteBufferImmediate calls",
            Self::StructureBuild => "BuildRaytracingAccelerationStructure calls",
        }
    }
}

static ENDED_BY: [AtomicU64; ENDINGS] = [const { AtomicU64::new(0) }; ENDINGS];
static IDLE_BY: [AtomicU64; ENDINGS] = [const { AtomicU64::new(0) }; ENDINGS];
static SUSPENDED_BY: [AtomicU64; SUSPENSIONS] = [const { AtomicU64::new(0) }; SUSPENSIONS];
static DRAWS_SEEN: AtomicU64 = AtomicU64::new(0);
static PASSES_BEGUN: AtomicU64 = AtomicU64::new(0);
static PASSES_REOPENED: AtomicU64 = AtomicU64::new(0);
static REPEATED_TARGETS: AtomicU64 = AtomicU64::new(0);
static FOREIGN_SIGNATURES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_BARRIERS: AtomicU64 = AtomicU64::new(0);
static PASS_SIZES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

type BarrierTallyMap = HashMap<(i32, i32, i32, bool), (u64, u64)>;
static BARRIER_ENTRIES: Mutex<Option<BarrierTallyMap>> = Mutex::new(None);
static DISPATCH_SIZES: Mutex<Option<HashMap<(u32, u32, u32), u64>>> = Mutex::new(None);

const SLOT_DRAWS: usize = 0;
const SLOT_DISPATCHES: usize = 1;
const SLOT_OTHER: usize = 2;

/// Per-host-list render pass model state (field names pinned by `passes/pins.rs`).
#[derive(Clone, Copy, Default)]
struct ListState {
    key: usize,
    in_pass: bool,
    paused: bool,
    pass_draws: u32,
    recorded: [u32; 3],
    bound: [usize; 9],
}

impl ListState {
    fn new_for(key: usize) -> Self {
        Self {
            key,
            ..Self::default()
        }
    }
}

const STRIPE_COUNT: usize = 16;
static LIST_STRIPES: [Mutex<Vec<ListState>>; STRIPE_COUNT] =
    [const { Mutex::new(Vec::new()) }; STRIPE_COUNT];

fn lock_mutex<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|err| err.into_inner())
}

fn read_rw<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rw.read().unwrap_or_else(|err| err.into_inner())
}

fn write_rw<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rw.write().unwrap_or_else(|err| err.into_inner())
}

fn with<R>(list: *mut c_void, op: impl FnOnce(&mut ListState) -> R) -> R {
    let key = list as usize;
    let bucket = &LIST_STRIPES[(key >> 6) % STRIPE_COUNT];
    let mut vec = lock_mutex(bucket);
    let pos = match vec.iter().position(|st| st.key == key) {
        Some(idx) => idx,
        None => {
            vec.push(ListState::new_for(key));
            vec.len() - 1
        }
    };
    op(&mut vec[pos])
}

fn note_draw(list: *mut c_void) {
    DRAWS_SEEN.fetch_add(1, Ordering::Relaxed);
    with(list, |st| {
        st.recorded[SLOT_DRAWS] += 1;
        if !st.in_pass {
            PASSES_BEGUN.fetch_add(1, Ordering::Relaxed);
            st.in_pass = true;
            st.pass_draws = 0;
        } else if st.paused {
            PASSES_REOPENED.fetch_add(1, Ordering::Relaxed);
        }
        st.paused = false;
        st.pass_draws += 1;
    });
}

fn close_pass_state(st: &mut ListState, cause: Ending) {
    let idx = cause as usize;
    if !st.in_pass {
        IDLE_BY[idx].fetch_add(1, Ordering::Relaxed);
        return;
    }
    ENDED_BY[idx].fetch_add(1, Ordering::Relaxed);
    let bin = if st.pass_draws <= 1 {
        0
    } else if st.pass_draws <= 3 {
        1
    } else if st.pass_draws <= 15 {
        2
    } else if st.pass_draws <= 63 {
        3
    } else {
        4
    };
    PASS_SIZES[bin].fetch_add(1, Ordering::Relaxed);
    st.in_pass = false;
    st.paused = false;
}

fn end(list: *mut c_void, cause: Ending) {
    with(list, |st| {
        match cause {
            Ending::Close => {}
            Ending::Dispatch | Ending::IndirectDispatch | Ending::Rays => {
                st.recorded[SLOT_DISPATCHES] += 1;
            }
            _ => {
                st.recorded[SLOT_OTHER] += 1;
            }
        }
        close_pass_state(st, cause);
    });
}

fn suspend(list: *mut c_void, kind: Suspension) {
    with(list, |st| {
        st.recorded[SLOT_OTHER] += 1;
        if st.in_pass && !st.paused {
            SUSPENDED_BY[kind as usize].fetch_add(1, Ordering::Relaxed);
            st.paused = true;
        }
    });
}

fn note_clear(list: *mut c_void, cpu_handle: usize) {
    with(list, |st| {
        st.recorded[SLOT_OTHER] += 1;
        if st.bound.contains(&cpu_handle) {
            close_pass_state(st, Ending::BoundClear);
        }
    });
}

fn reset_state(list: *mut c_void) {
    with(list, |st| *st = ListState::new_for(list as usize));
}

fn on_list_closed(list: *mut c_void) {
    end(list, Ending::Close);
    with(list, |st| {
        let kept = st.recorded;
        *st = ListState::new_for(list as usize);
        st.recorded = kept;
    });
}

fn targets_set(list: *mut c_void, targets: [usize; 9]) {
    with(list, |st| {
        if st.bound == targets {
            REPEATED_TARGETS.fetch_add(1, Ordering::Relaxed);
            return;
        }
        st.bound = targets;
        close_pass_state(st, Ending::NewTargets);
    });
}

thread_local! {
    static NEXT_BARRIER: Cell<Option<Ending>> = const { Cell::new(None) };
}

/// Announces the barrier origin tag for the next barrier call on this thread.
pub(crate) fn by(site_id: usize) {
    let cause = match site_id {
        tallies::SITE_TITLE => Ending::TitleBarriers,
        tallies::SITE_PIPELINE_SYNC => Ending::TitleSync,
        tallies::SITE_CLAMP_AFTER => Ending::OurClampAfter,
        tallies::SITE_COPY_BEFORE => Ending::OurCopyBefore,
        tallies::SITE_COPY_BETWEEN => Ending::OurCopyBetween,
        tallies::SITE_COPY_AFTER => Ending::OurCopyAfter,
        tallies::SITE_DUMP => Ending::OurDump,
        _ => Ending::UnmarkedBarrier,
    };
    NEXT_BARRIER.set(Some(cause));
}

static KNOWN_SIGNATURES: RwLock<Vec<(usize, i32)>> = RwLock::new(Vec::new());

/// Registers a host command signature created by this layer with its indirect argument type.
pub(crate) fn signature(sig: &ID3D12CommandSignature, arg_kind: u32) {
    write_rw(&KNOWN_SIGNATURES).push((sig.as_raw() as usize, arg_kind as i32));
}

fn lookup_sig_kind(raw_sig: *mut c_void) -> Option<D3D12_INDIRECT_ARGUMENT_TYPE> {
    let target = raw_sig as usize;
    read_rw(&KNOWN_SIGNATURES)
        .iter()
        .find(|&&(addr, _)| addr == target)
        .map(|&(_, kind)| D3D12_INDIRECT_ARGUMENT_TYPE(kind))
}

static SAVED_VTBL: AtomicUsize = AtomicUsize::new(0);
static HOOKED_VTBL: AtomicUsize = AtomicUsize::new(0);

type ListVtbl7 = ID3D12GraphicsCommandList7_Vtbl;

#[inline]
fn orig_v7() -> &'static ListVtbl7 {
    // SAFETY: Populated before patching any vtable entry and leaked for `'static`.
    unsafe { &*(SAVED_VTBL.load(Ordering::Relaxed) as *const ListVtbl7) }
}

#[inline]
fn orig_v4() -> &'static ID3D12GraphicsCommandList4_Vtbl {
    &orig_v7().base__.base__.base__
}

#[inline]
fn orig_v2() -> &'static ID3D12GraphicsCommandList2_Vtbl {
    &orig_v4().base__.base__
}

#[inline]
fn orig_v0() -> &'static ID3D12GraphicsCommandList_Vtbl {
    &orig_v2().base__.base__
}

macro_rules! wrap_list_slot {
    ($fn_name:ident($cmd:ident $(, $param:ident: $pty:ty)* $(,)?) -> $ret:ty => $orig:expr; $body:expr) => {
        unsafe extern "system" fn $fn_name($cmd: *mut c_void $(, $param: $pty)*) -> $ret {
            $body;
            // SAFETY: Forwards exact arguments to the original host COM vtable slot.
            unsafe { ($orig)($cmd $(, $param)*) }
        }
    };
}

wrap_list_slot!(detour_close(cmd) -> HRESULT => orig_v0().Close; on_list_closed(cmd));
wrap_list_slot!(
    detour_reset(cmd, alloc: *mut c_void, pso: *mut c_void) -> HRESULT => orig_v0().Reset;
    reset_state(cmd)
);
wrap_list_slot!(
    detour_draw(cmd, vtx: u32, inst: u32, start_vtx: u32, start_inst: u32) -> () => orig_v0().DrawInstanced;
    note_draw(cmd)
);
wrap_list_slot!(
    detour_draw_indexed(
        cmd,
        idx_count: u32,
        inst_count: u32,
        start_idx: u32,
        base_vtx: i32,
        start_inst: u32,
    ) -> () => orig_v0().DrawIndexedInstanced;
    note_draw(cmd)
);
wrap_list_slot!(
    detour_mesh(cmd, gx: u32, gy: u32, gz: u32) -> () => orig_v7().base__.DispatchMesh;
    note_draw(cmd)
);
wrap_list_slot!(
    detour_dispatch(cmd, gx: u32, gy: u32, gz: u32) -> () => orig_v0().Dispatch;
    record_dispatch(cmd, (gx, gy, gz))
);
wrap_list_slot!(
    detour_rays(cmd, desc: *const D3D12_DISPATCH_RAYS_DESC) -> () => orig_v4().DispatchRays;
    end(cmd, Ending::Rays)
);
wrap_list_slot!(
    detour_exec_indirect(
        cmd,
        sig: *mut c_void,
        max_cnt: u32,
        arg_buf: *mut c_void,
        arg_off: u64,
        cnt_buf: *mut c_void,
        cnt_off: u64,
    ) -> () => orig_v0().ExecuteIndirect;
    record_indirect(cmd, sig)
);
wrap_list_slot!(
    detour_copy_buf(
        cmd,
        dst: *mut c_void,
        dst_off: u64,
        src: *mut c_void,
        src_off: u64,
        bytes: u64,
    ) -> () => orig_v0().CopyBufferRegion;
    suspend(cmd, Suspension::BufferCopy)
);
wrap_list_slot!(
    detour_copy_tex(
        cmd,
        dst: *const D3D12_TEXTURE_COPY_LOCATION,
        dx: u32,
        dy: u32,
        dz: u32,
        src: *const D3D12_TEXTURE_COPY_LOCATION,
        box_ptr: *const D3D12_BOX,
    ) -> () => orig_v0().CopyTextureRegion;
    suspend(cmd, Suspension::TextureCopy)
);
wrap_list_slot!(
    detour_copy_res(cmd, dst: *mut c_void, src: *mut c_void) -> () => orig_v0().CopyResource;
    end(cmd, Ending::ResourceCopy)
);
wrap_list_slot!(
    detour_resolve(
        cmd,
        dst: *mut c_void,
        dst_sub: u32,
        src: *mut c_void,
        src_sub: u32,
        fmt: DXGI_FORMAT,
    ) -> () => orig_v0().ResolveSubresource;
    end(cmd, Ending::Resolve)
);
wrap_list_slot!(
    detour_res_barrier(cmd, cnt: u32, arr: *const D3D12_RESOURCE_BARRIER) -> () => orig_v0().ResourceBarrier;
    // SAFETY: Caller passes `cnt` valid barrier entries when `arr` is non-null.
    unsafe { handle_legacy_barrier(cmd, cnt, arr) }
);
wrap_list_slot!(
    detour_enh_barrier(cmd, cnt: u32, groups: *const D3D12_BARRIER_GROUP) -> () => orig_v7().Barrier;
    // SAFETY: Caller passes `cnt` valid barrier groups when `groups` is non-null.
    unsafe { handle_enhanced_barrier(cmd, cnt, groups) }
);
wrap_list_slot!(
    detour_set_rtv(
        cmd,
        cnt: u32,
        rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        single_range: BOOL,
        dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> () => orig_v0().OMSetRenderTargets;
    // SAFETY: Caller provides handles consistent with `OMSetRenderTargets`.
    targets_set(cmd, unsafe { decode_bound_targets(cnt, rtvs, single_range, dsv) })
);
wrap_list_slot!(
    detour_clear_dsv(
        cmd,
        dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        rect_cnt: u32,
        rects: *const RECT,
    ) -> () => orig_v0().ClearDepthStencilView;
    note_clear(cmd, dsv.ptr)
);
wrap_list_slot!(
    detour_clear_rtv(
        cmd,
        rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
        rgba: *const f32,
        rect_cnt: u32,
        rects: *const RECT,
    ) -> () => orig_v0().ClearRenderTargetView;
    note_clear(cmd, rtv.ptr)
);
wrap_list_slot!(
    detour_clear_uav_u(
        cmd,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        res: *mut c_void,
        vals: *const u32,
        rect_cnt: u32,
        rects: *const RECT,
    ) -> () => orig_v0().ClearUnorderedAccessViewUint;
    end(cmd, Ending::UavClear)
);
wrap_list_slot!(
    detour_clear_uav_f(
        cmd,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        res: *mut c_void,
        vals: *const f32,
        rect_cnt: u32,
        rects: *const RECT,
    ) -> () => orig_v0().ClearUnorderedAccessViewFloat;
    end(cmd, Ending::UavClear)
);
wrap_list_slot!(
    detour_begin_query(cmd, heap: *mut c_void, kind: D3D12_QUERY_TYPE, idx: u32) -> () => orig_v0().BeginQuery;
    suspend(cmd, Suspension::QueryBeginEnd)
);
wrap_list_slot!(
    detour_end_query(cmd, heap: *mut c_void, kind: D3D12_QUERY_TYPE, idx: u32) -> () => orig_v0().EndQuery;
    suspend(cmd, Suspension::QueryBeginEnd)
);
wrap_list_slot!(
    detour_resolve_query(
        cmd,
        heap: *mut c_void,
        kind: D3D12_QUERY_TYPE,
        start: u32,
        cnt: u32,
        dst: *mut c_void,
        dst_off: u64,
    ) -> () => orig_v0().ResolveQueryData;
    suspend(cmd, Suspension::QueryResolve)
);
wrap_list_slot!(
    detour_write_imm(
        cmd,
        cnt: u32,
        params: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        modes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    ) -> () => orig_v2().WriteBufferImmediate;
    suspend(cmd, Suspension::ImmediateWrite)
);
wrap_list_slot!(
    detour_build_rtas(
        cmd,
        desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        post_cnt: u32,
        post_descs: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    ) -> () => orig_v4().BuildRaytracingAccelerationStructure;
    suspend(cmd, Suspension::StructureBuild)
);

fn record_dispatch(cmd: *mut c_void, dims: (u32, u32, u32)) {
    end(cmd, Ending::Dispatch);
    let mut map = lock_mutex(&DISPATCH_SIZES);
    *map.get_or_insert_default().entry(dims).or_insert(0) += 1;
}

fn record_indirect(cmd: *mut c_void, sig: *mut c_void) {
    match lookup_sig_kind(sig) {
        None => {
            FOREIGN_SIGNATURES.fetch_add(1, Ordering::Relaxed);
        }
        Some(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH) => end(cmd, Ending::IndirectDispatch),
        Some(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS) => end(cmd, Ending::Rays),
        Some(_) => note_draw(cmd),
    }
}

unsafe fn handle_legacy_barrier(
    cmd: *mut c_void,
    count: u32,
    entries: *const D3D12_RESOURCE_BARRIER,
) {
    let cause = NEXT_BARRIER.take().unwrap_or(Ending::OurResourceBarrier);
    let ended_active = with(cmd, |st| {
        let active = st.in_pass;
        close_pass_state(st, cause);
        active
    });
    if cause != Ending::OurResourceBarrier || count == 0 || entries.is_null() {
        return;
    }
    // SAFETY: Non-null pointer to at least one `D3D12_RESOURCE_BARRIER`.
    let head = unsafe { &*entries };
    let key = if head.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
        // SAFETY: Transition variant active per `head.Type`.
        let tr = unsafe { &head.Anonymous.Transition };
        let is_buf = tr
            .pResource
            .as_ref()
            .is_some_and(|r| unsafe { r.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
        (head.Type.0, tr.StateBefore.0, tr.StateAfter.0, is_buf)
    } else {
        (head.Type.0, 0, 0, false)
    };
    let mut map = lock_mutex(&BARRIER_ENTRIES);
    let pair = map.get_or_insert_default().entry(key).or_insert((0, 0));
    pair.0 += 1;
    pair.1 += u64::from(ended_active);
}

unsafe fn handle_enhanced_barrier(
    cmd: *mut c_void,
    count: u32,
    groups: *const D3D12_BARRIER_GROUP,
) {
    let cause = NEXT_BARRIER.take().unwrap_or(Ending::UnmarkedBarrier);
    // SAFETY: Caller guarantees `groups` holds `count` entries when non-null.
    if unsafe { is_noop_barrier_group(count, groups) } {
        SKIPPED_BARRIERS.fetch_add(1, Ordering::Relaxed);
    } else {
        end(cmd, cause);
    }
}

unsafe fn decode_bound_targets(
    count: u32,
    rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    contiguous: BOOL,
    dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) -> [usize; 9] {
    let rtv_n = if rtvs.is_null() {
        0
    } else {
        count.min(8) as usize
    };
    // SAFETY: Null pointer safely mapped to 0.
    let depth_ptr = unsafe { dsv.as_ref() }.map_or(0, |h| h.ptr);
    let mut out = [0usize; 9];
    out[8] = depth_ptr;
    for (i, slot) in out[..rtv_n].iter_mut().enumerate() {
        // SAFETY: Caller provides either 1 base handle (`contiguous`) or `rtv_n` handles.
        *slot = unsafe {
            if contiguous.as_bool() {
                (*rtvs).ptr + i
            } else {
                (*rtvs.add(i)).ptr
            }
        };
    }
    out
}

unsafe fn is_noop_barrier_group(count: u32, groups: *const D3D12_BARRIER_GROUP) -> bool {
    if groups.is_null() || count == 0 {
        return true;
    }
    // SAFETY: Non-null slice of `count` barrier groups.
    let slice = unsafe { std::slice::from_raw_parts(groups, count as usize) };
    for grp in slice {
        let n = grp.NumBarriers as usize;
        if grp.Type == D3D12_BARRIER_TYPE_TEXTURE {
            return false;
        }
        if n == 0 {
            continue;
        }
        let all_none = match grp.Type {
            D3D12_BARRIER_TYPE_GLOBAL => {
                // SAFETY: Global barrier union field active.
                let arr = unsafe { std::slice::from_raw_parts(grp.Anonymous.pGlobalBarriers, n) };
                arr.iter().all(|g| g.SyncBefore == D3D12_BARRIER_SYNC_NONE)
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                // SAFETY: Buffer barrier union field active.
                let arr = unsafe { std::slice::from_raw_parts(grp.Anonymous.pBufferBarriers, n) };
                arr.iter().all(|b| b.SyncBefore == D3D12_BARRIER_SYNC_NONE)
            }
            _ => true,
        };
        if !all_none {
            return false;
        }
    }
    true
}

static PER_QUEUE: Mutex<Vec<((usize, u32), [u64; 6])>> = Mutex::new(Vec::new());

/// Records a title command-queue submission's list breakdown for diagnostics.
pub(crate) fn submitted(
    title_queue: usize,
    queue_kind: u32,
    host_lists: impl Iterator<Item = usize>,
) {
    let mut totals = [0u64; 6];
    totals[0] = 1;
    for raw_list in host_lists {
        let [draws, dispatches, other] = with(raw_list as *mut c_void, |st| st.recorded);
        totals[1] += 1;
        if draws == 0 && dispatches == 0 {
            totals[if other == 0 { 2 } else { 3 }] += 1;
        }
        totals[4] += u64::from(draws);
        totals[5] += u64::from(dispatches);
    }

    let key = (title_queue, queue_kind);
    let mut rows = lock_mutex(&PER_QUEUE);
    if let Some((_, existing)) = rows.iter_mut().find(|(k, _)| *k == key) {
        for (dst, add) in existing.iter_mut().zip(totals) {
            *dst += add;
        }
    } else {
        rows.push((key, totals));
    }
}

/// Installs in-place vtable detours on the host command list vtable of `sample`.
pub(crate) fn watch(sample: &ID3D12GraphicsCommandList) {
    static PATCH_LOCK: Mutex<()> = Mutex::new(());
    // SAFETY: COM object header holds vtable pointer at offset 0.
    let vtbl_addr = unsafe { *(sample.as_raw() as *const usize) };
    let _guard = lock_mutex(&PATCH_LOCK);

    let prior = HOOKED_VTBL.load(Ordering::Relaxed);
    if prior == vtbl_addr || prior == usize::MAX {
        return;
    }
    if prior != 0 {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::debug!(
                methods_at = vtbl_addr,
                patched = prior,
                "render passes: a host sample has a different method table; its calls go uncounted"
            );
        });
        return;
    }

    let v7_check: windows::core::Result<ID3D12GraphicsCommandList7> = sample.cast();
    if !v7_check.is_ok_and(|iface| iface.as_raw() == sample.as_raw()) {
        tracing::debug!(
            "render passes: the newest sample interface is a separate object; not counted"
        );
        HOOKED_VTBL.store(usize::MAX, Ordering::Relaxed);
        return;
    }

    let table_bytes = size_of::<ListVtbl7>();
    let word_len = table_bytes / size_of::<usize>();
    let backup: &'static mut [usize] = Box::leak(vec![0usize; word_len].into_boxed_slice());

    // SAFETY: Verified `vtbl_addr` is a full `ID3D12GraphicsCommandList7_Vtbl`.
    unsafe {
        std::ptr::copy_nonoverlapping(vtbl_addr as *const usize, backup.as_mut_ptr(), word_len);
        SAVED_VTBL.store(backup.as_ptr() as usize, Ordering::Relaxed);

        let mut old_prot = 0u32;
        let ptr = vtbl_addr as *const c_void;
        if VirtualProtect(ptr, table_bytes, PAGE_READWRITE, &mut old_prot) == 0 {
            tracing::debug!(
                "render passes: the host's method table cannot be made writable; not counted"
            );
            HOOKED_VTBL.store(usize::MAX, Ordering::Relaxed);
            return;
        }

        let v7 = &mut *(vtbl_addr as *mut ListVtbl7);
        v7.Barrier = detour_enh_barrier;
        v7.base__.DispatchMesh = detour_mesh;

        let v4 = &mut v7.base__.base__.base__;
        v4.BuildRaytracingAccelerationStructure = detour_build_rtas;
        v4.DispatchRays = detour_rays;

        let v2 = &mut v4.base__.base__;
        v2.WriteBufferImmediate = detour_write_imm;

        let v0 = &mut v2.base__.base__;
        v0.Close = detour_close;
        v0.Reset = detour_reset;
        v0.DrawInstanced = detour_draw;
        v0.DrawIndexedInstanced = detour_draw_indexed;
        v0.Dispatch = detour_dispatch;
        v0.CopyBufferRegion = detour_copy_buf;
        v0.CopyTextureRegion = detour_copy_tex;
        v0.CopyResource = detour_copy_res;
        v0.ResolveSubresource = detour_resolve;
        v0.ResourceBarrier = detour_res_barrier;
        v0.OMSetRenderTargets = detour_set_rtv;
        v0.ClearDepthStencilView = detour_clear_dsv;
        v0.ClearRenderTargetView = detour_clear_rtv;
        v0.ClearUnorderedAccessViewUint = detour_clear_uav_u;
        v0.ClearUnorderedAccessViewFloat = detour_clear_uav_f;
        v0.BeginQuery = detour_begin_query;
        v0.EndQuery = detour_end_query;
        v0.ResolveQueryData = detour_resolve_query;
        v0.ExecuteIndirect = detour_exec_indirect;

        VirtualProtect(ptr, table_bytes, old_prot, &mut old_prot);
    }

    HOOKED_VTBL.store(vtbl_addr, Ordering::Relaxed);
    tracing::debug!(
        "render passes: counting what ends them on every host sample (method table {vtbl_addr:#x})"
    );
}

/// Logs per-frame render-pass breakdown lines for diagnostics builds.
pub(crate) fn report(frame_count: f64) {
    let rate = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / frame_count;
    let draws = rate(&DRAWS_SEEN);
    let begun = rate(&PASSES_BEGUN);
    let reopened = rate(&PASSES_REOPENED);
    let hist: [f64; 5] = std::array::from_fn(|i| rate(&PASS_SIZES[i]));
    let repeated = rate(&REPEATED_TARGETS);
    let skipped = rate(&SKIPPED_BARRIERS);
    let foreign = rate(&FOREIGN_SIGNATURES);

    tracing::debug!(
        "  host render passes/frame (vkd3d-proton's rules, every host list call): {draws:.0} draws in {begun:.0} \
         passes, {:.1} per pass; passes with 1 draw {:.0}, 2-3 {:.0}, 4-15 {:.0}, 16-63 {:.0}, 64+ {:.0}; reopened \
         after a suspension {reopened:.0}; target sets repeating the bound targets {repeated:.0}; skipped Barrier calls \
         {skipped:.0}; indirect executions through signatures not ours {foreign:.0}",
        draws / begun.max(1e-9),
        hist[0],
        hist[1],
        hist[2],
        hist[3],
        hist[4],
    );

    let mut ends_buf = String::new();
    for cause in Ending::ALL {
        let idx = cause as usize;
        let ended = rate(&ENDED_BY[idx]);
        let total = ended + rate(&IDLE_BY[idx]);
        if total > 0.0 {
            let _ = write!(
                &mut ends_buf,
                "; {} {ended:.0} of {total:.0}",
                cause.label()
            );
        }
    }
    tracing::debug!("  passes ended/frame by the ending call (ended of all such calls){ends_buf}");

    let mut susp_buf = String::new();
    for kind in Suspension::ALL {
        let paused = rate(&SUSPENDED_BY[kind as usize]);
        if paused > 0.0 {
            let _ = write!(&mut susp_buf, "; {} {paused:.0}", kind.label());
        }
    }
    tracing::debug!("  passes suspended/frame by the call{susp_buf}");

    let mut barrier_rows: Vec<_> = lock_mutex(&BARRIER_ENTRIES)
        .take()
        .unwrap_or_default()
        .into_iter()
        .collect();
    barrier_rows.sort_by_key(|&(_, counts)| std::cmp::Reverse(counts));
    let mut barrier_buf = String::new();
    for ((kind, before, after, is_buf), (calls, ended)) in barrier_rows.into_iter().take(16) {
        let desc = match kind {
            0 if is_buf => format!("buffer {before:#x}->{after:#x}"),
            0 => format!("texture {before:#x}->{after:#x}"),
            1 => String::from("aliasing"),
            2 => String::from("UAV"),
            other => format!("type {other}"),
        };
        let _ = write!(
            &mut barrier_buf,
            "; {desc} {:.1} ({:.1})",
            calls as f64 / frame_count,
            ended as f64 / frame_count,
        );
    }
    if !barrier_buf.is_empty() {
        tracing::debug!(
            "  our ResourceBarrier calls/frame by first entry (those ending a pass), most first{barrier_buf}"
        );
    }

    let mut dispatch_rows: Vec<_> = lock_mutex(&DISPATCH_SIZES)
        .take()
        .unwrap_or_default()
        .into_iter()
        .collect();
    dispatch_rows.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let distinct = dispatch_rows.len();
    let mut dispatch_buf = String::new();
    for ((x, y, z), n) in dispatch_rows.into_iter().take(16) {
        let _ = write!(
            &mut dispatch_buf,
            "; {x}x{y}x{z} {:.1}",
            n as f64 / frame_count
        );
    }
    if !dispatch_buf.is_empty() {
        tracing::debug!(
            "  direct compute dispatches/frame by group counts ({distinct} distinct), most first{dispatch_buf}"
        );
    }

    let mut queue_rows = std::mem::take(&mut *lock_mutex(&PER_QUEUE));
    queue_rows.sort_by_key(|&((addr, kind), _)| (kind, addr));
    let mut queue_buf = String::new();
    for ((addr, kind), sums) in queue_rows {
        let kind_label = match kind {
            0 => String::from("graphics"),
            2 => String::from("compute"),
            3 => String::from("copy"),
            u32::MAX => String::from("no queue"),
            other => format!("type {other}"),
        };
        let [submits, lists, empty, no_work, q_draws, q_disp] =
            sums.map(|v| v as f64 / frame_count);
        let _ = write!(
            &mut queue_buf,
            "; {kind_label} {addr:#x}: {submits:.1} submissions, {lists:.1} host lists ({empty:.1} empty, {no_work:.1} \
             without draws or dispatches), {q_draws:.1} draws, {q_disp:.1} dispatches"
        );
    }
    if !queue_buf.is_empty() {
        tracing::debug!(
            "  title submissions/frame by queue (graphics queues run on the host's graphics queue, compute queues on \
             its compute queue, except in a timing run where all go to the graphics queue and are waited for; a host \
             list is a title list or its part between waits; dispatches count compute and rays, direct and \
             indirect){queue_buf}"
        );
    }
}

// Render-pass state-machine pin tests.
#[cfg(test)]
mod pins;
