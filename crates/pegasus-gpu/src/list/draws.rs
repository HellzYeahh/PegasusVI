//! Draw state, draws, dispatches and indirect execution (decision 0007,
//! step 3). The state the title sets is kept by `crate::draw::State` for
//! its draws, or set on the host list at once. With no host GPU these do
//! nothing.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{TitleList, host_list_for, with_state_for_draw, with_state_no_blas_flush};
use crate::draw::{IndexView, VertexView};
use crate::framewaits;
use crate::object::This;

/// The `count` items the title passes at `first`, or none.
fn passed<'a, T>(first: *const T, count: u32) -> &'a [T] {
    if count == 0 || first.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `count` items there.
        unsafe { std::slice::from_raw_parts(first, count as usize) }
    }
}

/// State the host has no use for (the root signatures, which come with our
/// pipelines; the depth order and shading rate hints): any arguments,
/// nothing returned.
pub(super) extern "system" fn ignored(_: This) {}

pub(super) extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _span = pegasus_tracy::zone_fine!("list: set pipeline");
    crate::pipeline::bound(pipeline);
    if !this.is_null() {
        // SAFETY: one of our live `TitleList` instances.
        unsafe { TitleList::at(this) }.diet.set_pipeline(pipeline);
    }
    with_state_no_blas_flush(this, |_, draw| draw.set_pipeline(pipeline));
}

pub(super) extern "system" fn topology(this: This, value: u32) {
    with_state_no_blas_flush(this, |host, draw| draw.set_topology(host, value));
}

/// Through the draw state, which keeps them for the host list that goes
/// on after a cut (`State::replay`).
pub(super) extern "system" fn viewports(this: This, count: u32, first: *const D3D12_VIEWPORT) {
    with_state_no_blas_flush(this, |host, draw| {
        draw.set_viewports(host, passed(first, count))
    });
}

pub(super) extern "system" fn scissors(this: This, count: u32, first: *const RECT) {
    with_state_no_blas_flush(this, |host, draw| {
        draw.set_scissors(host, passed(first, count))
    });
}

pub(super) extern "system" fn blend_factor(this: This, rgba: *const [f32; 4]) {
    // SAFETY: the title passes four floats or null.
    let rgba = unsafe { rgba.as_ref() };
    with_state_no_blas_flush(this, |host, draw| draw.set_blend_factor(host, rgba));
}

pub(super) extern "system" fn stencil_ref(this: This, value: u32) {
    with_state_no_blas_flush(this, |host, draw| draw.set_stencil_ref(host, value));
}

pub(super) extern "system" fn depth_bounds(this: This, near: f32, far: f32) {
    with_state_no_blas_flush(this, |host, draw| draw.set_depth_bounds(host, near, far));
}

pub(super) extern "system" fn quad_mask(this: This, bits: u64) {
    with_state_no_blas_flush(this, |_, draw| draw.set_quad_mask(bits));
}

pub(super) extern "system" fn heaps(this: This, count: u32, first: *const This) {
    with_state_no_blas_flush(this, |host, draw| {
        draw.set_heaps_on(host, passed(first, count))
    });
}

/// A descriptor table: compute or graphics.
fn table(this: This, compute: bool, slot: u32, handle: u64) {
    let _span = pegasus_tracy::zone_fine!("list: table");
    with_state_no_blas_flush(this, |_, draw| draw.set_table(compute, slot, handle));
}

pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    if slot == 0 && !this.is_null() {
        // SAFETY: one of our live `TitleList` instances.
        unsafe { TitleList::at(this) }
            .diet
            .set_compute_table0(handle);
    }
    table(this, true, slot, handle);
}

pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    table(this, false, slot, handle);
}

pub(super) extern "system" fn compute_constant(this: This, slot: u32, word: u32, at: u32) {
    with_state_no_blas_flush(this, |_, draw| draw.set_constants(true, slot, &[word], at));
}

pub(super) extern "system" fn graphics_constant(this: This, slot: u32, word: u32, at: u32) {
    with_state_no_blas_flush(this, |_, draw| draw.set_constants(false, slot, &[word], at));
}

/// Several root constants: compute or graphics.
fn constants(this: This, compute: bool, slot: u32, words: &[u32], at: u32) {
    let _span = pegasus_tracy::zone_fine!("list: constants");
    with_state_no_blas_flush(this, |_, draw| draw.set_constants(compute, slot, words, at));
}

pub(super) extern "system" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    first: *const u32,
    at: u32,
) {
    constants(this, true, slot, passed(first, count), at);
}

pub(super) extern "system" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    first: *const u32,
    at: u32,
) {
    constants(this, false, slot, passed(first, count), at);
}

/// A root constant buffer view: no size goes with it.
fn root_cbv(this: This, compute: bool, slot: u32, gpu_address: u64) {
    let _span = pegasus_tracy::zone_fine!("list: root view");
    #[cfg(feature = "diagnostics")]
    crate::writers::view(compute, slot, gpu_address, false);
    with_state_no_blas_flush(this, |_, draw| draw.set_view(compute, slot, gpu_address, 0));
}

pub(super) extern "system" fn compute_cbv(this: This, slot: u32, gpu_address: u64) {
    root_cbv(this, true, slot, gpu_address);
}

pub(super) extern "system" fn graphics_cbv(this: This, slot: u32, gpu_address: u64) {
    root_cbv(this, false, slot, gpu_address);
}

/// A root shader resource or unordered access view, with the size the
/// engine's setter stored for it on this thread (`crate::rootsize::bound`;
/// 0 if none, and always 0 in a build without the hooks), which goes with
/// the view to the draws that use it. Diagnostics: the bind is counted and,
/// with `PEGASUS_WRITERS=1`, its binder noted, set apart when the hooks are
/// in and stored no size.
fn root_view(this: This, compute: bool, uav: bool, slot: u32, gpu_address: u64) {
    let _span = pegasus_tracy::zone_fine!("list: root view");
    let stored = crate::rootsize::bound(compute, uav, slot, gpu_address);
    #[cfg(feature = "diagnostics")]
    {
        let unsized_bind =
            crate::rootsize::hook_installed() && gpu_address != 0 && stored.is_none();
        crate::writers::view(compute, slot, gpu_address, unsized_bind);
    }
    let len = stored.unwrap_or(0);
    with_state_no_blas_flush(this, |_, draw| {
        draw.set_view(compute, slot, gpu_address, len)
    });
}

pub(super) extern "system" fn compute_srv(this: This, slot: u32, gpu_address: u64) {
    root_view(this, true, false, slot, gpu_address);
}

pub(super) extern "system" fn graphics_srv(this: This, slot: u32, gpu_address: u64) {
    root_view(this, false, false, slot, gpu_address);
}

pub(super) extern "system" fn compute_uav(this: This, slot: u32, gpu_address: u64) {
    root_view(this, true, true, slot, gpu_address);
}

pub(super) extern "system" fn graphics_uav(this: This, slot: u32, gpu_address: u64) {
    root_view(this, false, true, slot, gpu_address);
}

pub(super) extern "system" fn index_buffer(this: This, desc: *const IndexView) {
    let _span = pegasus_tracy::zone_fine!("list: index buffer");
    // SAFETY: the title passes a view or null.
    let desc = unsafe { desc.as_ref() };
    with_state_no_blas_flush(this, |host, draw| draw.set_index_buffer_on(host, desc));
}

pub(super) extern "system" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    first: *const VertexView,
) {
    let _span = pegasus_tracy::zone_fine!("list: vertex buffers");
    with_state_no_blas_flush(this, |host, draw| match first.is_null() {
        true => draw.clear_vertex_buffers_on(host, start, count),
        false => draw.set_vertex_buffers_on(host, start, passed(first, count)),
    });
}

/// `OMSetRenderTargets(count, handles, one range, depth)`. With one range
/// the title passes the first handle only, and the rest follow it at the
/// size of a render target view (128 bytes).
pub(super) extern "system" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    const VIEW_BYTES: u64 = 128;
    let _span = pegasus_tracy::zone_fine!("list: targets");
    // On the stack up to the eight targets a list can set; past that (never
    // seen) on the heap.
    let mut room = [0u64; 8];
    let overflow: Vec<u64>;
    let chosen: &[u64] = if one_range == 0 || handles.is_null() {
        let given = passed(handles, count);
        if let Some(copied) = room.get_mut(..given.len()) {
            copied.copy_from_slice(given);
            copied
        } else {
            overflow = given.to_vec();
            &overflow
        }
    } else {
        // SAFETY: the title passes at least the first handle.
        let base = unsafe { handles.read() };
        let nth = |k: u64| base + VIEW_BYTES * k;
        if let Some(spread) = room.get_mut(..count as usize) {
            for (k, handle) in spread.iter_mut().enumerate() {
                *handle = nth(k as u64);
            }
            spread
        } else {
            overflow = (0..u64::from(count)).map(nth).collect();
            &overflow
        }
    };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    if !this.is_null() {
        let mut rtv_res = [0usize; 8];
        let n = chosen.len().min(8);
        for (dst, &h) in rtv_res.iter_mut().zip(chosen.iter().take(n)) {
            *dst = crate::descriptor::rtv_record(h).map_or(0, |r| r.resource as usize);
        }
        // SAFETY: one of our live `TitleList` instances.
        unsafe { TitleList::at(this) }.diet.set_rtvs(&rtv_res[..n]);
    }
    with_state_no_blas_flush(this, |host, draw| draw.set_targets(host, chosen, depth));
}

#[inline]
fn record_wide_clear_draw(this: This) {
    if this.is_null() {
        return;
    }
    // SAFETY: one of our live `TitleList` instances.
    let diet = &unsafe { TitleList::at(this) }.diet;
    let (rtvs, n) = diet.bound_rtvs();
    let hp = crate::pipeline::host_pipeline(diet.bound_pipeline());
    let hash = hp
        .and_then(|p| p.stages.last())
        .map(|s| s.shader.hash.as_str());
    let label = hp.map(|p| p.name.as_ref());
    let has_uav_write = hp.is_some_and(|p| p.has_uav_write);
    super::wide_clear::note_draw(&rtvs[..n], hash, label, has_uav_write);
}

pub(super) extern "system" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let _span = pegasus_tracy::zone_fine!("list: draw");
    note_draw();
    record_wide_clear_draw(this);
    with_state_for_draw(this, |host, draw| {
        draw.draw(host, vertices, instances, first_vertex, first_instance)
    });
}

pub(super) extern "system" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    let _span = pegasus_tracy::zone_fine!("list: draw");
    note_draw();
    record_wide_clear_draw(this);
    with_state_for_draw(this, |host, draw| {
        draw.draw_indexed(
            host,
            indices,
            instances,
            first_index,
            vertex_offset,
            first_instance,
        )
    });
}

pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    let _span = pegasus_tracy::zone_fine!("list: dispatch");
    run_groups(this, [x, y, z], false);
}

/// A dispatch of `groups`; with `threads` they count threads, not groups.
fn run_groups(this: This, [x, y, z]: [u32; 3], threads: bool) {
    note_dispatch();
    let (shader_hash, pipeline_label, has_uav_write, compute_table0) = if !this.is_null() {
        // SAFETY: one of our live `TitleList` instances.
        let diet = &unsafe { TitleList::at(this) }.diet;
        let hp = crate::pipeline::host_pipeline(diet.bound_pipeline());
        let hash = hp
            .and_then(|p| p.stages.first())
            .map(|s| s.shader.hash.as_str());
        let label = hp.map(|p| p.name.as_ref());
        let uav = hp.is_some_and(|p| p.has_uav_write);
        (hash, label, uav, diet.bound_compute_table0())
    } else {
        (None, None, false, 0)
    };
    if super::wide_clear::should_skip_compute(shader_hash, pipeline_label) {
        return;
    }
    let mut intercepted = false;
    with_state_for_draw(this, |host, draw| {
        if super::depth_copy::try_intercept_dispatch(
            host,
            shader_hash,
            pipeline_label,
            compute_table0,
            [x, y, z],
            threads,
            || {
                if host.has_pending_indirect() {
                    draw.flush_pending_indirect(host);
                }
                host.bump_indirect_fence_epoch();
            },
        ) {
            intercepted = true;
            return;
        }
        draw.dispatch(host, x, y, z, threads);
    });
    if !intercepted {
        super::wide_clear::note_compute_uav_write(compute_table0, has_uav_write);
    }
}

/// `COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` among `DispatchX`'s
/// flags: x, y and z count threads rather than thread groups, and the
/// dispatch runs the groups holding them.
const THREAD_COUNTS: u32 = 1 << 5;

/// `DispatchX(x, y, z, flags)`, a dispatch with the hardware's
/// `COMPUTE_DISPATCH_INITIATOR` bits in `flags`; the ray tracing builder
/// dispatches this way. Only [`THREAD_COUNTS`] is followed; bit 15 (waves of
/// 32 lanes) belongs to the program.
pub(super) extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    let _span = pegasus_tracy::zone_fine!("list: dispatch");
    #[cfg(feature = "diagnostics")]
    {
        let mut by_flags = BY_FLAGS.lock().unwrap_or_else(|e| e.into_inner());
        *by_flags.entry(flags).or_default() += 1;
    }
    run_groups(this, [x, y, z], flags & THREAD_COUNTS != 0);
}

/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH` (`10`) and
/// `sizeof(D3D12_DISPATCH_MESH_ARGUMENTS)` (`12` bytes: `{x, y, z}`).
pub(crate) const DISPATCH_MESH_INDIRECT_KIND: u32 = 10;
pub(crate) const DISPATCH_MESH_INDIRECT_STRIDE: u32 = 12;

/// Pure routing decision for `DispatchMeshX(x, flags, indirect_args, payload)`.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeshDispatchXRoute {
    Direct([u32; 3]),
    Indirect {
        kind: u32,
        stride: u32,
        max_count: u32,
        args_va: u64,
    },
}

#[cfg_attr(not(test), allow(dead_code))]
impl MeshDispatchXRoute {
    #[inline]
    pub(crate) const fn classify(x: u32, indirect_args: u64) -> Self {
        if indirect_args == 0 {
            Self::Direct([x, 1, 1])
        } else {
            Self::Indirect {
                kind: DISPATCH_MESH_INDIRECT_KIND,
                stride: DISPATCH_MESH_INDIRECT_STRIDE,
                max_count: 1,
                args_va: indirect_args,
            }
        }
    }
}

/// `DispatchMesh(x, y, z)`, List6's PC method, propagating full 3D group
/// dimensions `(x, y, z)` to the host.
pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    let _span = pegasus_tracy::zone_fine!("list: mesh dispatch");
    note_draw();
    if super::indirect_mesh::is_enabled() && (x == 0 || y == 0 || z == 0) {
        super::indirect_mesh::note_zero_skipped();
        return;
    }
    record_wide_clear_draw(this);
    with_state_for_draw(this, |host, draw| draw.dispatch_mesh(host, x, y, z));
}

/// `DispatchMeshX(x, flags, indirect_args, payload)` (Scarlett `d3d12_xs.h`).
///
/// - Direct (`indirect_args == 0`): skips empty `x == 0` when enabled, otherwise emits
///   direct `DispatchMesh(x, 1, 1)`.
/// - Indirect (`indirect_args != 0`): never probes GPU amplification `payload` as a CPU
///   batch header, preserves `count_va = None` when `MegaDrawCollector`/`PendingIndirect`/
///   `single_mesh_candidate` are active, and attaches `indirect_args` as `pCountBuffer`
///   on the non-accelerated fallback path.
pub(super) extern "system" fn dispatch_mesh_x(
    this: This,
    x: u32,
    _flags: u64,
    indirect_args: u64,
    _payload: u64,
) {
    let _span = pegasus_tracy::zone_fine!("list: mesh dispatch");
    note_draw();
    let opt_on = super::indirect_mesh::is_enabled();
    let accel_on = super::indirect_mesh::accelerators_active();
    match super::indirect_mesh::decide_dispatch_mesh_x(
        opt_on,
        x,
        indirect_args,
        false,
        None,
        accel_on,
    ) {
        super::indirect_mesh::DispatchMeshXDecision::SkipEmpty => {
            super::indirect_mesh::note_zero_skipped();
        }
        super::indirect_mesh::DispatchMeshXDecision::Direct([gx, gy, gz]) => {
            if indirect_args != 0 {
                super::indirect_mesh::note_direct_promoted();
            }
            record_wide_clear_draw(this);
            with_state_for_draw(this, |host, draw| draw.dispatch_mesh(host, gx, gy, gz));
        }
        super::indirect_mesh::DispatchMeshXDecision::Indirect {
            kind,
            stride,
            max_count,
            args_va,
            count_va,
        } => {
            if count_va.is_some() {
                super::indirect_mesh::note_arena_self_counted();
            }
            record_wide_clear_draw(this);
            let mut executed = false;
            with_state_for_draw(this, |host, draw| {
                executed =
                    draw.execute_indirect(host, (kind, stride, max_count), args_va, count_va);
                draw.queried(host, executed);
            });
            if !executed {
                DROPPED_INDIRECT.fetch_add(1, Relaxed);
            }
        }
    }
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466) hold one argument
/// each: draw (stride 16), indexed draw (20), dispatch (12), mesh dispatch
/// (12), or the console's single-pass dispatch, type 105 (stride 12, the
/// three group counts; its flags are in the signature and the title passes
/// none), which runs as a plain dispatch. They go through the host's
/// indirect execution (`State::execute_indirect`).
///
/// shortcut: signatures that change root arguments are dropped (said once
/// per signature).
pub(super) extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max_count: u32,
    arguments: This,
    arguments_offset: u64,
    count_buffer: This,
    count_offset: u64,
) {
    const DISPATCH: u32 = 2;
    const SINGLE_PASS_DISPATCH: u32 = 105;
    let _span = pegasus_tracy::zone_fine!("list: ExecuteIndirect");
    note_draw();
    let Some((stride, layout)) = crate::signature::layout(signature) else {
        return;
    };
    let args_at =
        crate::resource::buffer_bytes(arguments).map(|(base, _)| base as u64 + arguments_offset);
    let count_at = if count_buffer.is_null() {
        None
    } else {
        crate::resource::buffer_bytes(count_buffer).map(|(base, _)| base as u64 + count_offset)
    };
    let count_known = count_buffer.is_null() || count_at.is_some();
    let mut executed = false;
    match (layout, args_at) {
        ([[argument, ..]], Some(args_at)) if count_known => {
            let argument = match *argument {
                SINGLE_PASS_DISPATCH => DISPATCH,
                other => other,
            };
            if argument == DISPATCH && !this.is_null() {
                // SAFETY: one of our live `TitleList` instances.
                let diet = &unsafe { TitleList::at(this) }.diet;
                let hp = crate::pipeline::host_pipeline(diet.bound_pipeline());
                let hash = hp
                    .and_then(|p| p.stages.first())
                    .map(|s| s.shader.hash.as_str());
                let label = hp.map(|p| p.name.as_ref());
                if super::wide_clear::should_skip_compute(hash, label) {
                    return;
                }
            }
            if argument == DISPATCH_MESH_INDIRECT_KIND {
                let accel_on = super::indirect_mesh::accelerators_active();
                match super::indirect_mesh::decide_arena_execute_indirect(
                    super::indirect_mesh::is_enabled(),
                    (argument, stride, max_count),
                    args_at,
                    count_at,
                    false,
                    None,
                    accel_on,
                ) {
                    super::indirect_mesh::ArenaIndirectMeshDecision::SkipEmpty => {
                        super::indirect_mesh::note_zero_skipped();
                        return;
                    }
                    super::indirect_mesh::ArenaIndirectMeshDecision::Direct([gx, gy, gz]) => {
                        super::indirect_mesh::note_direct_promoted();
                        record_wide_clear_draw(this);
                        with_state_for_draw(this, |host, draw| {
                            draw.dispatch_mesh(host, gx, gy, gz);
                            draw.queried(host, true);
                        });
                        return;
                    }
                    super::indirect_mesh::ArenaIndirectMeshDecision::ExecuteIndirect {
                        count_at: effective_count,
                    } => {
                        if count_at.is_none() && effective_count.is_some() {
                            super::indirect_mesh::note_arena_self_counted();
                        }
                        record_wide_clear_draw(this);
                        with_state_for_draw(this, |host, draw| {
                            executed = draw.execute_indirect(
                                host,
                                (argument, stride, max_count),
                                args_at,
                                effective_count,
                            );
                            draw.queried(host, executed);
                        });
                    }
                }
            } else {
                if argument != DISPATCH {
                    record_wide_clear_draw(this);
                } else if !this.is_null() {
                    // SAFETY: one of our live `TitleList` instances.
                    let diet = &unsafe { TitleList::at(this) }.diet;
                    let has_uav = crate::pipeline::host_pipeline(diet.bound_pipeline())
                        .is_some_and(|p| p.has_uav_write);
                    super::wide_clear::note_compute_uav_write(diet.bound_compute_table0(), has_uav);
                }
                with_state_for_draw(this, |host, draw| {
                    executed = draw.execute_indirect(
                        host,
                        (argument, stride, max_count),
                        args_at,
                        count_at,
                    );
                    if argument != DISPATCH {
                        draw.queried(host, executed);
                    }
                });
            }
        }
        _ => {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(format!(
                "indirect signature {layout:?}: arguments in a buffer {}, count in a buffer {}",
                args_at.is_some(),
                count_known
            ));
        }
    }
    if executed {
        return;
    }
    DROPPED_INDIRECT.fetch_add(1, Relaxed);
    static TOLD_OF: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let first_seen = {
        let mut told_of = TOLD_OF.lock().unwrap_or_else(|e| e.into_inner());
        if told_of.contains(&(signature as usize)) {
            false
        } else {
            told_of.push(signature as usize);
            true
        }
    };
    if !first_seen {
        return;
    }
    tracing::warn!(
        stride,
        ?layout,
        max_count,
        arguments = ?args_at.map(|at| format!("{at:#x}")),
        counted = !count_buffer.is_null(),
        "indirect execution: a signature dropped (said once per signature)"
    );
}

/// `DriverHintX(feature, value)`: no hints for the host.
pub(super) extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// Pipeline syncs `(flags, control, address, size)`: the cache write-back
/// or invalidate (vt+0x418 on newer lists) and the wait for earlier work
/// (vt+0x420), from the title's setup lists, plus one cache action in a
/// list after a texture is made. The title orders no shader write before a
/// read with a sync (it uses barriers), and the host's barriers make memory
/// visible, so the cache action records nothing.
pub(super) extern "system" fn sync_cache(
    _this: This,
    _flags: u32,
    _control: u32,
    _address: u64,
    _size: u64,
) {
    // Seen only by the diagnostics; records nothing on the GPU so never flush pending indirects.
    #[cfg(feature = "diagnostics")]
    if let Some(host) = super::host_list_raw(_this) {
        crate::barriers::sync_seen(host, true, _flags, _control, "nothing recorded");
    }
}

/// The syncs' wait for earlier work: a global barrier from ALL / COMMON to
/// ALL / COMMON (`crate::barriers::sync_wait`), and counted for the
/// submission (`handoff::taking`).
pub(super) extern "system" fn sync_wait(
    this: This,
    _flags: u32,
    _control: u32,
    _address: u64,
    _size: u64,
) {
    if !this.is_null() {
        // SAFETY: one of our lists.
        let list = unsafe { TitleList::at(this) };
        list.submitted.syncs.fetch_add(1, Relaxed);
    }
    if let Some(host) = host_list_for(this, crate::rt::SuperBatchFlushReason::Barrier) {
        #[cfg(feature = "diagnostics")]
        crate::barriers::sync_seen(
            host,
            false,
            _flags,
            _control,
            "a global barrier ALL>ALL access COMMON>COMMON",
        );
        crate::barriers::sync_wait(host);
        #[cfg(feature = "diagnostics")]
        crate::barriers::title_ordered_indirect(host);
    }
}

/// Default bump-slab capacity for per-list `allocate_upload` blocks (64 KiB).
const UPLOAD_SLAB_BYTES: usize = 64 << 10;

/// Carves a zero-initialized, `align`-aligned slice of `size` bytes from the active bump slab
/// (`slabs[0]`) without ever reallocating existing slabs (preserving raw pointers handed to the
/// title until list reset), or appends a new slab when the active slab lacks room. Preserves
/// `slabs.len() == upload_count` using zero-capacity `Vec::new()` sentinels (zero heap allocs).
fn bump_alloc_in_slabs(slabs: &mut Vec<Vec<u8>>, size: usize, align: usize) -> Option<*mut u8> {
    if !align.is_power_of_two() {
        return None;
    }
    if let Some(slab) = slabs.first_mut() {
        let cur_len = slab.len();
        // SAFETY: `cur_len <= slab.capacity()`.
        let cur_ptr = unsafe { slab.as_mut_ptr().add(cur_len) };
        let pad = cur_ptr.align_offset(align);
        if let Some(end) = cur_len
            .checked_add(pad)
            .and_then(|start| start.checked_add(size))
            && end <= slab.capacity()
        {
            // Zeroes `[cur_len..end]` in-place; cannot reallocate because `end <= capacity`.
            slab.resize(end, 0);
            // SAFETY: `cur_len + pad <= end <= slab.len()` and `slab` did not reallocate.
            let ptr = unsafe { slab.as_mut_ptr().add(cur_len + pad) };
            // Zero-capacity marker preserves per-upload entry count without a heap allocation.
            slabs.push(Vec::new());
            return Some(ptr);
        }
    }
    let room = size.checked_add(align)?;
    let cap = room.max(UPLOAD_SLAB_BYTES);
    let mut slab: Vec<u8> = Vec::with_capacity(cap);
    let base = slab.as_mut_ptr();
    let pad = base.align_offset(align);
    let end = pad.checked_add(size)?;
    debug_assert!(end <= slab.capacity());
    slab.resize(end, 0);
    // SAFETY: `pad <= end <= slab.len()` and `slab` did not reallocate.
    let start = unsafe { slab.as_mut_ptr().add(pad) };
    let new_free = slab.capacity() - slab.len();
    slabs.push(slab);
    let last = slabs.len() - 1;
    if last > 0 && new_free > (slabs[0].capacity() - slabs[0].len()) {
        // Keep the slab with the most remaining room at index 0 for O(1) fast-path lookup.
        slabs.swap(0, last);
    }
    Some(start)
}

/// Newer lists' 0x4a0, `(size, alignment) -> pointer`: memory the list owns
/// until its reset, written by the CPU and read by the GPU at the same
/// address; null on failure. The title's BVH builder puts its instance
/// descriptions and per-geometry records there and binds them as root
/// views (and wrote through our old `E_NOTIMPL` as if it were a pointer).
/// The block comes from our per-list bump slab; the draw state is told its
/// range, and a root view bound inside it takes the block's bytes
/// (`State::upload_block`).
pub(super) extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let _span = pegasus_tracy::zone_fine!("list: allocate upload");
    // Both arguments are 32 bits wide: the upper halves of their registers
    // are not the title's.
    let size_u64 = u64::from(size);
    let Ok(size_usize) = usize::try_from(size_u64) else {
        return std::ptr::null_mut();
    };
    let align = (alignment as usize).max(16);
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    // SAFETY: one of our lists.
    let list = unsafe { TitleList::at(this) };
    let start = {
        let mut slabs = list.blocks.lock().unwrap_or_else(|e| e.into_inner());
        match bump_alloc_in_slabs(&mut slabs, size_usize, align) {
            Some(ptr) => {
                list.has_blocks
                    .store(true, std::sync::atomic::Ordering::Release);
                ptr
            }
            None => return std::ptr::null_mut(),
        }
    };
    with_state_no_blas_flush(this, |_, draw| draw.upload_block(start as u64, size_u64));
    start
}

// ---- counts for the reports ----

static DRAWS_SEEN: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DROPPED_INDIRECT: AtomicU64 = AtomicU64::new(0);

fn note_draw() {
    // Only the diagnostics report of attempted commands reads the count;
    // the frame's own timing is left alone.
    if cfg!(feature = "diagnostics") {
        DRAWS_SEEN.fetch_add(1, Relaxed);
    }
    framewaits::happened(framewaits::Then::Draw);
}

fn note_dispatch() {
    if cfg!(feature = "diagnostics") {
        DISPATCHES.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(crate) fn note_draw_direct() {
    note_draw();
}

#[inline]
pub(crate) fn note_dispatch_direct() {
    note_dispatch();
}

#[inline]
pub(crate) fn note_dropped_indirect_direct() {
    DROPPED_INDIRECT.fetch_add(1, Relaxed);
}

/// Draws of every kind (mesh and indirect too) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    (DRAWS_SEEN.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    DROPPED_INDIRECT.swap(0, Relaxed)
}

/// `DispatchX` calls since the last report line, by their flags.
#[cfg(feature = "diagnostics")]
static BY_FLAGS: Mutex<std::collections::BTreeMap<u32, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Of the `DispatchX` calls with [`THREAD_COUNTS`] that reached the host
/// since the last report line: the threads asked for, and the groups
/// dispatched for them.
#[cfg(feature = "diagnostics")]
static THREADS_AND_GROUPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// A `DispatchX` call with [`THREAD_COUNTS`] goes to the host: the threads
/// it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(asked: u64, dispatched: u64) {
    THREADS_AND_GROUPS[0].fetch_add(asked, Relaxed);
    THREADS_AND_GROUPS[1].fetch_add(dispatched, Relaxed);
}

/// The report's line about `DispatchX` calls.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frame_count: f64) {
    let counted = std::mem::take(&mut *BY_FLAGS.lock().unwrap_or_else(|e| e.into_inner()));
    let per_flags: Vec<String> = counted
        .iter()
        .map(|(flags, calls)| format!("{flags:#x}: {:.1}", *calls as f64 / frame_count))
        .collect();
    let per_frame = |k: usize| THREADS_AND_GROUPS[k].swap(0, Relaxed) as f64 / frame_count;
    let (threads, groups) = (per_frame(0), per_frame(1));
    tracing::debug!(
        "  DispatchX calls a frame by flags: [{}]; those with bit 5 (x, y and z count threads) \
         that ran asked for {threads:.1} threads, for which {groups:.1} groups were dispatched \
         (each count divided by the program's group size, rounded up)",
        per_flags.join(", ")
    );
}

#[cfg(test)]
mod upload_slab_tests {
    use super::{UPLOAD_SLAB_BYTES, bump_alloc_in_slabs};

    #[test]
    fn bump_slab_keeps_pointers_stable_aligned_zeroed_and_rolls_over() {
        let mut slabs: Vec<Vec<u8>> = Vec::new();
        let p0 = bump_alloc_in_slabs(&mut slabs, 256, 256).expect("first alloc");
        assert_eq!(p0 as usize % 256, 0);
        assert_eq!(slabs.len(), 1);
        // SAFETY: `p0` points to 256 zeroed bytes in `slabs[0]`.
        unsafe {
            assert!(std::slice::from_raw_parts(p0, 256).iter().all(|&b| b == 0));
            std::ptr::write_bytes(p0, 0xA5, 256);
        }

        // Subsequent small allocations stay inside the same 64 KiB slab without moving `p0`.
        let mut ptrs = vec![(p0, 256usize)];
        for i in 0..32usize {
            let align = if i % 2 == 0 { 64 } else { 256 };
            let ptr = bump_alloc_in_slabs(&mut slabs, 512, align).expect("sub-alloc");
            assert_eq!(ptr as usize % align, 0);
            // SAFETY: newly carved bytes are zero-initialized.
            unsafe {
                assert!(std::slice::from_raw_parts(ptr, 512).iter().all(|&b| b == 0));
                std::ptr::write_bytes(ptr, (i + 1) as u8, 512);
            }
            ptrs.push((ptr, 512));
        }
        let heap_slabs = |slabs: &[Vec<u8>]| slabs.iter().filter(|s| s.capacity() > 0).count();
        assert_eq!(slabs.len(), 33, "entry count matches total upload calls");
        assert_eq!(
            heap_slabs(&slabs),
            1,
            "small uploads share a single 64 KiB heap slab"
        );

        // Trigger rollover into a second slab and verify earlier slab memory stayed untouched.
        let big = bump_alloc_in_slabs(&mut slabs, UPLOAD_SLAB_BYTES + 1024, 256)
            .expect("oversized alloc");
        assert_eq!(big as usize % 256, 0);
        assert_eq!(slabs.len(), 34);
        assert_eq!(heap_slabs(&slabs), 2);
        // SAFETY: `p0` belongs to `slabs[0]` whose heap allocation never moved.
        unsafe {
            assert!(
                std::slice::from_raw_parts(p0, 256)
                    .iter()
                    .all(|&b| b == 0xA5)
            );
        }
        for (idx, &(ptr, len)) in ptrs.iter().enumerate().skip(1) {
            // SAFETY: `ptr` lives in `slabs[0]`.
            unsafe {
                assert!(
                    std::slice::from_raw_parts(ptr, len)
                        .iter()
                        .all(|&b| b == idx as u8)
                );
            }
        }
        assert!(bump_alloc_in_slabs(&mut slabs, 16, 3).is_none());
    }

    #[test]
    fn dispatch_mesh_x_routes_direct_and_indirect_cleanly() {
        use super::{
            DISPATCH_MESH_INDIRECT_KIND, DISPATCH_MESH_INDIRECT_STRIDE, MeshDispatchXRoute,
        };

        assert_eq!(
            MeshDispatchXRoute::classify(128, 0),
            MeshDispatchXRoute::Direct([128, 1, 1])
        );
        assert_eq!(
            MeshDispatchXRoute::classify(0, 0x0000_000D_1234_5600),
            MeshDispatchXRoute::Indirect {
                kind: DISPATCH_MESH_INDIRECT_KIND,
                stride: DISPATCH_MESH_INDIRECT_STRIDE,
                max_count: 1,
                args_va: 0x0000_000D_1234_5600,
            }
        );
        assert_eq!(DISPATCH_MESH_INDIRECT_KIND, 10);
        assert_eq!(DISPATCH_MESH_INDIRECT_STRIDE, 12);
    }
}
