//! Diagnostics: what makes the host end its render passes.
//!
//! vkd3d-proton records a list's draws inside a Vulkan render pass, which
//! it begins at the first draw and ends when a later call needs it closed
//! (a barrier, a compute dispatch, new render targets, a copy); the next
//! draw begins a new one. Here every call any code makes on a host command
//! list is seen, by replacing entries of the host list's method table, and
//! the pass state vkd3d-proton keeps per list (open or not, suspended or
//! not) is followed with its rules, and each frame reports what ended
//! them.
//!
//! The rules come from vkd3d-proton's `command.c`
//! (`d3d12_command_list_end_current_render_pass`, whose argument tells an
//! end from a suspension):
//!
//! - **Ends:** `Barrier` (except when every entry's SyncBefore is NONE and
//!   no texture group is present), `ResourceBarrier`, `OMSetRenderTargets`
//!   naming targets other than the bound ones, every compute or ray dispatch,
//!   `CopyResource`, `ResolveSubresource`, clearing a bound target, clearing
//!   an unordered access view, and `Close`.
//! - **Suspensions** (closed and reopened with the attachments' layouts
//!   kept): `CopyBufferRegion`, `CopyTextureRegion`, `BeginQuery`/`EndQuery`
//!   (for some query types), `ResolveQueryData`, `WriteBufferImmediate`, and
//!   acceleration structure builds.
//!
//! Left out: a pipeline whose depth layout differs from the open pass's
//! also ends it (`d3d12_command_list_update_graphics_pipeline`); targets are
//! compared here by descriptor handle where vkd3d-proton compares the views;
//! a clear through a different descriptor of a bound image.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface as _;
use windows::core::{BOOL, HRESULT};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use crate::barriers::tallies;

/// A call that ends the open pass. The order is the order of the report.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ending {
    TitleBarriers,
    TitleSync,
    OurClampAfter,
    OurCopyBefore,
    OurCopyBetween,
    OurCopyAfter,
    OurDump,
    UnmarkedBarrier,
    OurResourceBarrier,
    NewTargets,
    Dispatch,
    IndirectDispatch,
    Rays,
    ResourceCopy,
    Resolve,
    BoundClear,
    UavClear,
    Close,
}

const ENDINGS: usize = Ending::Close as usize + 1;

const ENDING_NAMES: [&str; ENDINGS] = [
    "title barrier groups",
    "title waits for earlier work (0x420)",
    "waits we add after a clamp",
    "waits we add before copies",
    "waits we add between copies",
    "waits we add after copies",
    "waits we add for dumps",
    "Barrier calls with no site",
    "our ResourceBarrier calls",
    "new targets",
    "Dispatch calls",
    "ExecuteIndirect of dispatches",
    "DispatchRays and ray ExecuteIndirect",
    "CopyResource calls",
    "ResolveSubresource calls",
    "bound target clears",
    "UAV clears",
    "Close",
];

/// A call that suspends the open pass. The order is the order of the report.
#[derive(Clone, Copy)]
enum Suspension {
    BufferCopy,
    TextureCopy,
    QueryBeginEnd,
    QueryResolve,
    ImmediateWrite,
    StructureBuild,
}

const SUSPENSIONS: usize = Suspension::StructureBuild as usize + 1;

const SUSPENSION_NAMES: [&str; SUSPENSIONS] = [
    "CopyBufferRegion calls",
    "CopyTextureRegion calls",
    "BeginQuery/EndQuery",
    "ResolveQueryData calls",
    "WriteBufferImmediate calls",
    "BuildRaytracingAccelerationStructure calls",
];

/// Per ending call: passes it ended, and times it came with no pass open.
static ENDED_BY: [AtomicU64; ENDINGS] = [const { AtomicU64::new(0) }; ENDINGS];
static IDLE_BY: [AtomicU64; ENDINGS] = [const { AtomicU64::new(0) }; ENDINGS];
/// Per suspending call: passes it suspended.
static SUSPENDED_BY: [AtomicU64; SUSPENSIONS] = [const { AtomicU64::new(0) }; SUSPENSIONS];
static DRAWS_SEEN: AtomicU64 = AtomicU64::new(0);
static PASSES_BEGUN: AtomicU64 = AtomicU64::new(0);
/// Draws that reopened a suspended pass.
static PASSES_REOPENED: AtomicU64 = AtomicU64::new(0);
/// Target sets that named the targets already bound (no end).
static REPEATED_TARGETS: AtomicU64 = AtomicU64::new(0);
/// Indirect executions through a command signature we did not create.
static FOREIGN_SIGNATURES: AtomicU64 = AtomicU64::new(0);
/// `Barrier` calls vkd3d-proton treats as doing nothing.
static SKIPPED_BARRIERS: AtomicU64 = AtomicU64::new(0);
/// Ended passes by their draw count: 1, 2-3, 4-15, 16-63, 64+.
static PASS_SIZES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// `ResourceBarrier` calls with no site, keyed by their first entry (type,
/// transition states, whether it is a buffer): the calls, and how many
/// ended a pass.
#[allow(clippy::type_complexity)]
static BARRIER_ENTRIES: Mutex<Option<HashMap<(i32, i32, i32, bool), (u64, u64)>>> =
    Mutex::new(None);
/// Direct compute dispatches by group counts.
static DISPATCH_SIZES: Mutex<Option<HashMap<(u32, u32, u32), u64>>> = Mutex::new(None);

/// What was recorded into a list since its reset, by slot.
const RECORDED_DRAWS: usize = 0;
const RECORDED_DISPATCHES: usize = 1;
const RECORDED_OTHER: usize = 2;

/// One list's pass, as vkd3d-proton would hold it.
#[derive(Clone, Copy, Default)]
struct ListState {
    key: usize,
    in_pass: bool,
    paused: bool,
    /// Draws in the open pass.
    pass_draws: u32,
    /// Since the reset: draws, compute and ray dispatches, other counted
    /// calls (non-empty barriers, copies, clears, queries).
    recorded: [u32; 3],
    /// Bound targets by descriptor handle: eight colour slots, then depth
    /// (0 for none).
    bound: [usize; 9],
}

impl ListState {
    fn fresh(key: usize) -> ListState {
        ListState {
            key,
            ..ListState::default()
        }
    }
}

/// List states, spread over stripes by the list's address. A list is
/// recorded by one thread at a time, though not always the same thread.
const STRIPES: usize = 16;
static STATES: [Mutex<Vec<ListState>>; STRIPES] = [const { Mutex::new(Vec::new()) }; STRIPES];

/// The guards of this module's locks; a panic while one was held leaves
/// only counts behind, so a poisoned lock is used as it is.
fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

fn read<T>(held: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    held.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(held: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    held.write().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `f` on the state of `list`, creating it on first sight.
fn with<R>(list: *mut c_void, f: impl FnOnce(&mut ListState) -> R) -> R {
    let key = list as usize;
    let stripe = &STATES[(key >> 6) % STRIPES];
    let mut states = lock(stripe);
    let index = match states.iter().position(|s| s.key == key) {
        Some(found) => found,
        None => {
            states.push(ListState::fresh(key));
            states.len() - 1
        }
    };
    f(&mut states[index])
}

fn note_draw(list: *mut c_void) {
    DRAWS_SEEN.fetch_add(1, Relaxed);
    with(list, |state| {
        state.recorded[RECORDED_DRAWS] += 1;
        if !state.in_pass {
            PASSES_BEGUN.fetch_add(1, Relaxed);
            state.in_pass = true;
            state.pass_draws = 0;
        } else if state.paused {
            PASSES_REOPENED.fetch_add(1, Relaxed);
        }
        state.paused = false;
        state.pass_draws += 1;
    });
}

/// Ends `state`'s pass for `why`, or counts `why` as idle with none open.
fn end_of(state: &mut ListState, why: Ending) {
    let why = why as usize;
    if !state.in_pass {
        IDLE_BY[why].fetch_add(1, Relaxed);
        return;
    }
    ENDED_BY[why].fetch_add(1, Relaxed);
    let size_class = match state.pass_draws {
        n if n <= 1 => 0,
        n if n <= 3 => 1,
        n if n <= 15 => 2,
        n if n <= 63 => 3,
        _ => 4,
    };
    PASS_SIZES[size_class].fetch_add(1, Relaxed);
    state.in_pass = false;
    state.paused = false;
}

/// A call recorded into `list` that ends its pass; also counted as
/// recorded work (a dispatch, or other), except `Close`.
fn end(list: *mut c_void, why: Ending) {
    with(list, |state| {
        let slot = match why {
            Ending::Close => None,
            Ending::Dispatch | Ending::IndirectDispatch | Ending::Rays => Some(RECORDED_DISPATCHES),
            _ => Some(RECORDED_OTHER),
        };
        if let Some(slot) = slot {
            state.recorded[slot] += 1;
        }
        end_of(state, why);
    });
}

fn suspend(list: *mut c_void, what: Suspension) {
    with(list, |state| {
        state.recorded[RECORDED_OTHER] += 1;
        if state.in_pass && !state.paused {
            SUSPENDED_BY[what as usize].fetch_add(1, Relaxed);
            state.paused = true;
        }
    });
}

/// A clear through `descriptor`: it ends the pass when `descriptor` is a
/// bound target; a clear of any other target waits for that target's draw.
fn note_clear(list: *mut c_void, descriptor: usize) {
    with(list, |state| {
        state.recorded[RECORDED_OTHER] += 1;
        if state.bound.contains(&descriptor) {
            end_of(state, Ending::BoundClear);
        }
    });
}

/// `list` was reset: nothing bound, nothing recorded.
fn reset_state(list: *mut c_void) {
    with(list, |state| *state = ListState::fresh(list as usize));
}

/// `list` was closed: the pass ends; what was recorded is kept for the
/// submission, which reads it, until the next reset.
fn closed(list: *mut c_void) {
    end(list, Ending::Close);
    with(list, |state| {
        let recorded = state.recorded;
        *state = ListState::fresh(list as usize);
        state.recorded = recorded;
    });
}

/// New render targets: the pass ends unless they are the bound ones.
fn targets_set(list: *mut c_void, targets: [usize; 9]) {
    with(list, |state| {
        if state.bound == targets {
            REPEATED_TARGETS.fetch_add(1, Relaxed);
            return;
        }
        state.bound = targets;
        end_of(state, Ending::NewTargets);
    });
}

thread_local! {
    /// What the next barrier call this thread records is for.
    static NEXT_BARRIER: Cell<Option<Ending>> = const { Cell::new(None) };
}

/// The next barrier call this thread records comes from `from_site`, one
/// of the site numbers in `crate::barriers::stats`.
pub(crate) fn by(from_site: usize) {
    let why = match from_site {
        tallies::SITE_TITLE => Ending::TitleBarriers,
        tallies::SITE_PIPELINE_SYNC => Ending::TitleSync,
        tallies::SITE_CLAMP_AFTER => Ending::OurClampAfter,
        tallies::SITE_COPY_BEFORE => Ending::OurCopyBefore,
        tallies::SITE_COPY_BETWEEN => Ending::OurCopyBetween,
        tallies::SITE_COPY_AFTER => Ending::OurCopyAfter,
        tallies::SITE_DUMP => Ending::OurDump,
        _ => Ending::UnmarkedBarrier,
    };
    NEXT_BARRIER.set(Some(why));
}

/// Command signatures we created, with their argument type.
static OUR_SIGNATURES: RwLock<Vec<(usize, i32)>> = RwLock::new(Vec::new());

/// We created `made`; `kind` is its `D3D12_INDIRECT_ARGUMENT_TYPE`.
pub(crate) fn signature(made: &ID3D12CommandSignature, kind: u32) {
    let entry = (made.as_raw() as usize, kind as i32);
    write(&OUR_SIGNATURES).push(entry);
}

/// The argument type of a signature we created.
fn argument_type(signature: *mut c_void) -> Option<D3D12_INDIRECT_ARGUMENT_TYPE> {
    let known = read(&OUR_SIGNATURES);
    let (_, kind) = known.iter().find(|entry| entry.0 == signature as usize)?;
    Some(D3D12_INDIRECT_ARGUMENT_TYPE(*kind))
}

/// The copy of the host's method table taken before any entry was
/// replaced, and the address of the table that was patched (`usize::MAX`
/// once patching was given up).
static HOST_METHODS: AtomicUsize = AtomicUsize::new(0);
static PATCHED: AtomicUsize = AtomicUsize::new(0);

type Methods = ID3D12GraphicsCommandList7_Vtbl;

fn host_methods() -> &'static Methods {
    // SAFETY: stored before any entry is replaced, and never freed.
    unsafe { &*(HOST_METHODS.load(Relaxed) as *const Methods) }
}

/// The host's methods as each interface generation sees them.
fn v0() -> &'static ID3D12GraphicsCommandList_Vtbl {
    &v2().base__.base__
}

fn v2() -> &'static ID3D12GraphicsCommandList2_Vtbl {
    &v4().base__.base__
}

fn v4() -> &'static ID3D12GraphicsCommandList4_Vtbl {
    &host_methods().base__.base__.base__
}

/// A replacement method: runs `$note`, then calls the host's method with
/// the same arguments and returns its result.
macro_rules! hook {
    ($name:ident($list:ident $(, $arg:ident: $ty:ty)* $(,)?) -> $ret:ty, $host:expr, $note:expr) => {
        unsafe extern "system" fn $name($list: *mut c_void $(, $arg: $ty)*) -> $ret {
            $note;
            // SAFETY: the same call, forwarded to the method it replaced.
            unsafe { ($host)($list $(, $arg)*) }
        }
    };
}

hook!(on_close(list) -> HRESULT, v0().Close, closed(list));
hook!(
    on_reset(list, allocator: *mut c_void, initial: *mut c_void) -> HRESULT,
    v0().Reset,
    reset_state(list)
);
hook!(
    on_draw(list, vertices: u32, instances: u32, first: u32, first_instance: u32) -> (),
    v0().DrawInstanced,
    note_draw(list)
);
hook!(
    on_draw_indexed(
        list,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) -> (),
    v0().DrawIndexedInstanced,
    note_draw(list)
);
hook!(
    on_mesh(list, x: u32, y: u32, z: u32) -> (),
    host_methods().base__.DispatchMesh,
    note_draw(list)
);
hook!(
    on_dispatch(list, x: u32, y: u32, z: u32) -> (),
    v0().Dispatch,
    dispatched(list, (x, y, z))
);
hook!(
    on_rays(list, desc: *const D3D12_DISPATCH_RAYS_DESC) -> (),
    v4().DispatchRays,
    end(list, Ending::Rays)
);
hook!(
    on_execute(
        list,
        signature: *mut c_void,
        most: u32,
        args: *mut c_void,
        args_at: u64,
        count: *mut c_void,
        count_at: u64,
    ) -> (),
    v0().ExecuteIndirect,
    executed(list, signature)
);
hook!(
    on_copy_buffer(
        list,
        dst: *mut c_void,
        dst_at: u64,
        src: *mut c_void,
        src_at: u64,
        size: u64,
    ) -> (),
    v0().CopyBufferRegion,
    suspend(list, Suspension::BufferCopy)
);
hook!(
    on_copy_texture(
        list,
        dst: *const D3D12_TEXTURE_COPY_LOCATION,
        dx: u32,
        dy: u32,
        dz: u32,
        src: *const D3D12_TEXTURE_COPY_LOCATION,
        area: *const D3D12_BOX,
    ) -> (),
    v0().CopyTextureRegion,
    suspend(list, Suspension::TextureCopy)
);
hook!(
    on_copy_resource(list, dst: *mut c_void, src: *mut c_void) -> (),
    v0().CopyResource,
    end(list, Ending::ResourceCopy)
);
hook!(
    on_resolve(
        list,
        dst: *mut c_void,
        dst_sub: u32,
        src: *mut c_void,
        src_sub: u32,
        format: DXGI_FORMAT,
    ) -> (),
    v0().ResolveSubresource,
    end(list, Ending::Resolve)
);
hook!(
    on_resource_barrier(list, n: u32, entries: *const D3D12_RESOURCE_BARRIER) -> (),
    v0().ResourceBarrier,
    // SAFETY: the call's own entries.
    unsafe { resource_barrier(list, n, entries) }
);
hook!(
    on_barrier(list, n: u32, groups: *const D3D12_BARRIER_GROUP) -> (),
    host_methods().Barrier,
    // SAFETY: the call's own groups.
    unsafe { barrier(list, n, groups) }
);
hook!(
    on_targets(
        list,
        n: u32,
        colours: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        contiguous: BOOL,
        depth: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> (),
    v0().OMSetRenderTargets,
    // SAFETY: the call's own handles.
    targets_set(list, unsafe { read_targets(n, colours, contiguous, depth) })
);
hook!(
    on_clear_depth(
        list,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: D3D12_CLEAR_FLAGS,
        z: f32,
        s: u8,
        n: u32,
        areas: *const RECT,
    ) -> (),
    v0().ClearDepthStencilView,
    note_clear(list, view.ptr)
);
hook!(
    on_clear_colour(
        list,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        rgba: *const f32,
        n: u32,
        areas: *const RECT,
    ) -> (),
    v0().ClearRenderTargetView,
    note_clear(list, view.ptr)
);
hook!(
    on_clear_uint(
        list,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        target: *mut c_void,
        value: *const u32,
        n: u32,
        areas: *const RECT,
    ) -> (),
    v0().ClearUnorderedAccessViewUint,
    end(list, Ending::UavClear)
);
hook!(
    on_clear_float(
        list,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        target: *mut c_void,
        value: *const f32,
        n: u32,
        areas: *const RECT,
    ) -> (),
    v0().ClearUnorderedAccessViewFloat,
    end(list, Ending::UavClear)
);
hook!(
    on_begin_query(list, pool: *mut c_void, kind: D3D12_QUERY_TYPE, slot: u32) -> (),
    v0().BeginQuery,
    suspend(list, Suspension::QueryBeginEnd)
);
hook!(
    on_end_query(list, pool: *mut c_void, kind: D3D12_QUERY_TYPE, slot: u32) -> (),
    v0().EndQuery,
    suspend(list, Suspension::QueryBeginEnd)
);
hook!(
    on_resolve_query(
        list,
        pool: *mut c_void,
        kind: D3D12_QUERY_TYPE,
        start: u32,
        n: u32,
        dst: *mut c_void,
        dst_at: u64,
    ) -> (),
    v0().ResolveQueryData,
    suspend(list, Suspension::QueryResolve)
);
hook!(
    on_write_immediate(
        list,
        n: u32,
        params: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        modes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    ) -> (),
    v2().WriteBufferImmediate,
    suspend(list, Suspension::ImmediateWrite)
);
hook!(
    on_build(
        list,
        desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        n: u32,
        sizes: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    ) -> (),
    v4().BuildRaytracingAccelerationStructure,
    suspend(list, Suspension::StructureBuild)
);

/// A direct compute dispatch: ends the pass; counted by its group counts.
fn dispatched(list: *mut c_void, groups: (u32, u32, u32)) {
    end(list, Ending::Dispatch);
    let mut seen = lock(&DISPATCH_SIZES);
    *seen.get_or_insert_default().entry(groups).or_insert(0) += 1;
}

/// An indirect execution: a dispatch or ray signature of ours ends the
/// pass, any other of ours draws; a signature not ours is only counted.
fn executed(list: *mut c_void, signature: *mut c_void) {
    match argument_type(signature) {
        None => {
            FOREIGN_SIGNATURES.fetch_add(1, Relaxed);
        }
        Some(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH) => end(list, Ending::IndirectDispatch),
        Some(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS) => end(list, Ending::Rays),
        Some(_) => note_draw(list),
    }
}

/// The barrier call's ending: the site announced for it on this thread
/// ([`by`]), else `unmarked`.
fn barrier_cause(unmarked: Ending) -> Ending {
    NEXT_BARRIER.take().unwrap_or(unmarked)
}

/// A `ResourceBarrier` call. It ends the pass (vkd3d-proton ends it for any
/// such call) without counting as recorded work. A call of no site is also
/// counted by its first entry.
///
/// # Safety
/// `entries` is null or points at `n` barriers.
unsafe fn resource_barrier(list: *mut c_void, n: u32, entries: *const D3D12_RESOURCE_BARRIER) {
    let why = barrier_cause(Ending::OurResourceBarrier);
    let was_open = with(list, |state| {
        let before = state.in_pass;
        end_of(state, why);
        before
    });
    if why != Ending::OurResourceBarrier || n == 0 || entries.is_null() {
        return;
    }
    // SAFETY: `entries` holds at least one barrier.
    let first = unsafe { &*entries };
    let kind = first.Type.0;
    let key = if first.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
        (kind, 0, 0, false)
    } else {
        // SAFETY: a transition's union member, as its type says.
        let change = unsafe { &first.Anonymous.Transition };
        // SAFETY: the named resource is alive for the call.
        let named = change.pResource.as_ref();
        let on_buffer = named
            .is_some_and(|r| unsafe { r.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
        (kind, change.StateBefore.0, change.StateAfter.0, on_buffer)
    };
    let mut seen = lock(&BARRIER_ENTRIES);
    let tally = seen.get_or_insert_default().entry(key).or_insert((0, 0));
    tally.0 += 1;
    tally.1 += u64::from(was_open);
}

/// A `Barrier` call: ends the pass unless vkd3d-proton skips it.
///
/// # Safety
/// `groups` is null or points at `n` groups with their entries.
unsafe fn barrier(list: *mut c_void, n: u32, groups: *const D3D12_BARRIER_GROUP) {
    let why = barrier_cause(Ending::UnmarkedBarrier);
    // SAFETY: by this function's contract.
    if unsafe { skipped_barrier(n, groups) } {
        SKIPPED_BARRIERS.fetch_add(1, Relaxed);
    } else {
        end(list, why);
    }
}

/// The handles an `OMSetRenderTargets` call binds: up to eight colour
/// targets (from an array, or a contiguous range starting at the first),
/// then the depth target; 0 where none.
///
/// # Safety
/// `colours` is null or holds the call's handles; `depth` is null or one
/// handle.
unsafe fn read_targets(
    n: u32,
    colours: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    contiguous: BOOL,
    depth: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) -> [usize; 9] {
    let colour_slots = if colours.is_null() {
        0
    } else {
        n.min(8) as usize
    };
    // SAFETY: null or the call's depth handle.
    let depth = unsafe { depth.as_ref() }.map_or(0, |d| d.ptr);
    std::array::from_fn(|slot| match slot {
        8 => depth,
        // SAFETY: the caller's handles, as the call describes them: an array,
        // or one handle starting a contiguous range.
        _ if slot < colour_slots => unsafe {
            if contiguous.as_bool() {
                (*colours).ptr + slot
            } else {
                (*colours.add(slot)).ptr
            }
        },
        _ => 0,
    })
}

/// Whether vkd3d-proton skips a `Barrier` call
/// (`d3d12_command_list_barrier_is_noop`): no texture group, and every
/// global and buffer entry waits on nothing (SyncBefore NONE).
///
/// # Safety
/// `groups` is null or points at `n` groups with their entries.
unsafe fn skipped_barrier(n: u32, groups: *const D3D12_BARRIER_GROUP) -> bool {
    if groups.is_null() || n == 0 {
        return true;
    }
    // SAFETY: by this function's contract.
    let all = unsafe { std::slice::from_raw_parts(groups, n as usize) };
    all.iter().all(|group| {
        let count = group.NumBarriers as usize;
        // SAFETY: the group's type names the union member it holds.
        match group.Type {
            D3D12_BARRIER_TYPE_TEXTURE => false,
            _ if count == 0 => true,
            D3D12_BARRIER_TYPE_GLOBAL => {
                unsafe { std::slice::from_raw_parts(group.Anonymous.pGlobalBarriers, count) }
                    .iter()
                    .all(|g| g.SyncBefore == D3D12_BARRIER_SYNC_NONE)
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                unsafe { std::slice::from_raw_parts(group.Anonymous.pBufferBarriers, count) }
                    .iter()
                    .all(|b| b.SyncBefore == D3D12_BARRIER_SYNC_NONE)
            }
            _ => true,
        }
    })
}

/// Per title queue (address, kind): submissions, host lists, lists with
/// nothing counted recorded, lists with no draw or dispatch but other
/// calls, draws, dispatches.
static PER_QUEUE: Mutex<Vec<((usize, u32), [u64; 6])>> = Mutex::new(Vec::new());

/// The title submits `host_lists` (their addresses) on its queue
/// `title_queue`, of type `queue_kind`.
pub(crate) fn submitted(
    title_queue: usize,
    queue_kind: u32,
    host_lists: impl Iterator<Item = usize>,
) {
    let mut sums = [0u64; 6];
    sums[0] = 1;
    for list in host_lists {
        let [drawn, dispatched, other] = with(list as *mut c_void, |state| state.recorded);
        sums[1] += 1;
        if drawn == 0 && dispatched == 0 {
            sums[if other == 0 { 2 } else { 3 }] += 1;
        }
        sums[4] += u64::from(drawn);
        sums[5] += u64::from(dispatched);
    }
    let key = (title_queue, queue_kind);
    let mut per_queue = lock(&PER_QUEUE);
    let row = match per_queue.iter().position(|(k, _)| *k == key) {
        Some(row) => row,
        None => {
            per_queue.push((key, [0; 6]));
            per_queue.len() - 1
        }
    };
    for (total, add) in per_queue[row].1.iter_mut().zip(sums) {
        *total += add;
    }
}

/// Starts counting the calls on `sample` and every host list that shares its
/// method table (all of them, under vkd3d-proton). The table's entries are
/// replaced in place, so the host still recognises its lists by the table's
/// address. Only one table is ever patched.
pub(crate) fn watch(sample: &ID3D12GraphicsCommandList) {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    // SAFETY: a COM interface pointer points at its method table pointer.
    let methods_at = unsafe { *(sample.as_raw() as *const usize) };
    let _held = lock(&ONE_AT_A_TIME);
    let patched = PATCHED.load(Relaxed);
    if patched == methods_at || patched == usize::MAX {
        return;
    }
    if patched != 0 {
        static REPORTED: std::sync::Once = std::sync::Once::new();
        REPORTED.call_once(|| {
            tracing::debug!(
                methods_at,
                patched,
                "render passes: a host sample has a different method table; its calls go uncounted"
            )
        });
        return;
    }
    // vkd3d-proton serves every interface generation from one methods_at; if the
    // newest interface is a different object, the later entries are not in
    // this methods_at.
    let newest: windows::core::Result<ID3D12GraphicsCommandList7> = sample.cast();
    let newest_is_same = newest.is_ok_and(|n| n.as_raw() == sample.as_raw());
    if !newest_is_same {
        tracing::debug!(
            "render passes: the newest sample interface is a separate object; not counted"
        );
        PATCHED.store(usize::MAX, Relaxed);
        return;
    }
    let bytes = size_of::<Methods>();
    let words = bytes / size_of::<usize>();
    let saved: &'static mut [usize] = Box::leak(vec![0usize; words].into_boxed_slice());
    // SAFETY: the method table belongs to the newest interface (checked
    // above); it is saved, unprotected, and patched entry by entry, each with
    // a function of exactly that entry's type.
    unsafe {
        std::ptr::copy_nonoverlapping(methods_at as *const usize, saved.as_mut_ptr(), words);
        HOST_METHODS.store(saved.as_ptr() as usize, Relaxed);
        let mut previous = 0;
        let start = methods_at as *const c_void;
        let refused = VirtualProtect(start, bytes, PAGE_READWRITE, &mut previous) == 0;
        if refused {
            tracing::debug!(
                "render passes: the host's method table cannot be made writable; not counted"
            );
            PATCHED.store(usize::MAX, Relaxed);
            return;
        }
        let v7 = &mut *(methods_at as *mut Methods);
        v7.Barrier = on_barrier;
        v7.base__.DispatchMesh = on_mesh;
        let v4 = &mut v7.base__.base__.base__;
        v4.BuildRaytracingAccelerationStructure = on_build;
        v4.DispatchRays = on_rays;
        let v2 = &mut v4.base__.base__;
        v2.WriteBufferImmediate = on_write_immediate;
        let v0 = &mut v2.base__.base__;
        v0.Close = on_close;
        v0.Reset = on_reset;
        v0.DrawInstanced = on_draw;
        v0.DrawIndexedInstanced = on_draw_indexed;
        v0.Dispatch = on_dispatch;
        v0.CopyBufferRegion = on_copy_buffer;
        v0.CopyTextureRegion = on_copy_texture;
        v0.CopyResource = on_copy_resource;
        v0.ResolveSubresource = on_resolve;
        v0.ResourceBarrier = on_resource_barrier;
        v0.OMSetRenderTargets = on_targets;
        v0.ClearDepthStencilView = on_clear_depth;
        v0.ClearRenderTargetView = on_clear_colour;
        v0.ClearUnorderedAccessViewUint = on_clear_uint;
        v0.ClearUnorderedAccessViewFloat = on_clear_float;
        v0.BeginQuery = on_begin_query;
        v0.EndQuery = on_end_query;
        v0.ResolveQueryData = on_resolve_query;
        v0.ExecuteIndirect = on_execute;
        VirtualProtect(start, bytes, previous, &mut previous);
    }
    PATCHED.store(methods_at, Relaxed);
    tracing::debug!(
        "render passes: counting what ends them on every host sample (method table {methods_at:#x})"
    );
}

/// The render-pass lines of the diagnostics report, per frame.
pub(crate) fn report(frame_count: f64) {
    let per_frame = |c: &AtomicU64| c.swap(0, Relaxed) as f64 / frame_count;
    let draws = per_frame(&DRAWS_SEEN);
    let opened = per_frame(&PASSES_BEGUN);
    let resumed = per_frame(&PASSES_REOPENED);
    let sizes: [f64; 5] = std::array::from_fn(|k| per_frame(&PASS_SIZES[k]));
    let same = per_frame(&REPEATED_TARGETS);
    let noop = per_frame(&SKIPPED_BARRIERS);
    let foreign = per_frame(&FOREIGN_SIGNATURES);
    tracing::debug!(
        "  host render passes/frame (vkd3d-proton's rules, every host list call): {draws:.0} draws in {opened:.0} \
         passes, {:.1} per pass; passes with 1 draw {:.0}, 2-3 {:.0}, 4-15 {:.0}, 16-63 {:.0}, 64+ {:.0}; reopened \
         after a suspension {resumed:.0}; target sets repeating the bound targets {same:.0}; skipped Barrier calls \
         {noop:.0}; indirect executions through signatures not ours {foreign:.0}",
        draws / f64::max(opened, 1e-9),
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
    );

    let mut ends = String::new();
    for (k, name) in ENDING_NAMES.iter().enumerate() {
        let ended = per_frame(&ENDED_BY[k]);
        let calls = ended + per_frame(&IDLE_BY[k]);
        if calls > 0.0 {
            ends.push_str(&format!("; {name} {ended:.0} of {calls:.0}"));
        }
    }
    tracing::debug!("  passes ended/frame by the ending call (ended of all such calls){ends}");

    let mut suspensions = String::new();
    for (k, name) in SUSPENSION_NAMES.iter().enumerate() {
        let paused = per_frame(&SUSPENDED_BY[k]);
        if paused > 0.0 {
            suspensions.push_str(&format!("; {name} {paused:.0}"));
        }
    }
    tracing::debug!("  passes suspended/frame by the call{suspensions}");

    let taken = lock(&BARRIER_ENTRIES).take();
    let mut by_entry: Vec<_> = taken.unwrap_or_default().into_iter().collect();
    by_entry.sort_by_key(|&(_, counts)| std::cmp::Reverse(counts));
    let mut entry_text = String::new();
    for ((kind, before, after, on_buffer), (calls, ended)) in by_entry.into_iter().take(16) {
        let entry = match kind {
            0 if on_buffer => format!("buffer {before:#x}->{after:#x}"),
            0 => format!("texture {before:#x}->{after:#x}"),
            1 => String::from("aliasing"),
            2 => String::from("UAV"),
            unknown => format!("type {unknown}"),
        };
        let (calls, ended) = (calls as f64 / frame_count, ended as f64 / frame_count);
        entry_text.push_str(&format!("; {entry} {calls:.1} ({ended:.1})"));
    }
    if !entry_text.is_empty() {
        tracing::debug!(
            "  our ResourceBarrier calls/frame by first entry (those ending a pass), most first{entry_text}"
        );
    }

    let taken = lock(&DISPATCH_SIZES).take();
    let mut by_size: Vec<_> = taken.unwrap_or_default().into_iter().collect();
    by_size.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    let sizes_seen = by_size.len();
    let mut size_text = String::new();
    for ((x, y, z), n) in by_size.into_iter().take(16) {
        size_text.push_str(&format!("; {x}x{y}x{z} {:.1}", n as f64 / frame_count));
    }
    if !size_text.is_empty() {
        tracing::debug!(
            "  direct compute dispatches/frame by group counts ({sizes_seen} distinct), most first{size_text}"
        );
    }

    let mut per_queue = std::mem::take(&mut *lock(&PER_QUEUE));
    per_queue.sort_by_key(|&((queue, kind), _)| (kind, queue));
    let mut queue_text = String::new();
    for ((queue, kind), sums) in per_queue {
        let queue_name = match kind {
            0 => String::from("graphics"),
            2 => String::from("compute"),
            3 => String::from("copy"),
            u32::MAX => String::from("no queue"),
            unknown => format!("type {unknown}"),
        };
        let [submits, lists, empty, no_work, draws, dispatches] =
            sums.map(|v| v as f64 / frame_count);
        queue_text.push_str(&format!(
            "; {queue_name} {queue:#x}: {submits:.1} submissions, {lists:.1} host lists ({empty:.1} empty, {no_work:.1} \
             without draws or dispatches), {draws:.1} draws, {dispatches:.1} dispatches"
        ));
    }
    if !queue_text.is_empty() {
        tracing::debug!(
            "  title submissions/frame by queue (graphics queues run on the host's graphics queue, compute queues on \
             its compute queue, except in a timing run where all go to the graphics queue and are waited for; a host \
             list is a title list or its part between waits; dispatches count compute and rays, direct and \
             indirect){queue_text}"
        );
    }
}

#[cfg(test)]
mod pins;
