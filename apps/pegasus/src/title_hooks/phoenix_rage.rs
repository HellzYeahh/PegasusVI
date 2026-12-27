//! Pass 29C-2 Direct RAGE `grcContext` Flush/Emit runtime detours (`PEGASUS_DIRECT_RAGE`).
//!
//! Transactionally verifies every retail prologue (`0x00032520`, `0x00032130`,
//! `0x0248C2A0`, `0x0248C6B0`, `0x00056A20`, `0x0248CA90`, `0x04E34020`,
//! `0x000320E0`, `0x04DA61B0`) plus the `.rdata:0x0615C3A0` dirty-bit mask before
//! installing detours. Every hook operates strictly check-before-commit: any
//! unrecognized bit, RT subresource tracking bit, uncached PSO lookup, transient
//! descriptor table allocation, dirty callback, or unopened list falls back
//! transparently to the original retail trampoline with zero side effects.

use std::sync::OnceLock;

use pegasus_game::hooks::{GrcCmdBufLayout, GrcContextLayout, PhoenixRageSpec};
use pegasus_gpu::direct_rage::{
    self, COMPUTE_PSO_INVALIDATES_GFX_MASK, COMPUTE_RS_CHANGE_EXTRA_BITS, CROSS_PIPE_ROOT_MASK,
    ComPtr as This, DecodedRootMask, DirectSite, FastPathDecision, GFX_PSO_CHANGE_EXTRA_BITS,
    GFX_PSO_CHANGE_QUAD_EXTRA_BITS, GfxStateBatch, MAX_ROOT_CONSTANTS, MAX_ROOT_TABLES,
    MAX_ROOT_VIEWS, MAX_VB_SLOTS, RootArgBatch,
};

use crate::title_hooks::platform::rage_hooks_on;
use crate::title_mem::{TitleImage, TrampolineSlot, verify_function_prologues};

static SPEC: OnceLock<PhoenixRageSpec> = OnceLock::new();

static FLUSH_GFX_STATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FLUSH_GFX_ROOTS_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FLUSH_COMP_DIRECT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FLUSH_COMP_ASYNC_ORIG: TrampolineSlot = TrampolineSlot::empty();
static DISPATCH_DIRECT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static DISPATCH_INDIRECT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static EMIT_BARRIERS_DIRECT_ORIG: TrampolineSlot = TrampolineSlot::empty();
static EMIT_BARRIERS_ASYNC_ORIG: TrampolineSlot = TrampolineSlot::empty();

/// Installs the Pass 29C-2 Direct RAGE `grcContext` fast-path detours when
/// `PEGASUS_DIRECT_RAGE=1` and `PEGASUS_RAGE_HOOKS != 0`.
pub fn install(build_hash: &str, img: TitleImage) {
    if !rage_hooks_on() || !direct_rage::enabled() {
        return;
    }
    let Some(spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.phoenix_rage) else {
        tracing::warn!("phoenix_rage: no grcContext hook spec for this build");
        return;
    };

    // Transactional byte verification of all prologues, `0x04E3_4020` branch target,
    // and `.rdata:0x0615_C3A0` dirty-bit broadcast mask before patching a single byte.
    // SAFETY: Mapped title image is idle before title threads start.
    let verified = unsafe {
        let mask_actual = img.code_slice(spec.dirty_mask_rva, spec.dirty_mask_expected.len());
        let flush_barr_actual = img.code_slice(
            spec.flush_enhanced_barriers.rva,
            spec.flush_enhanced_barriers_full_bytes.len(),
        );
        if mask_actual != spec.dirty_mask_expected {
            tracing::warn!(
                rva = format_args!("{:#x}", spec.dirty_mask_rva),
                "phoenix_rage: .rdata dirty mask mismatch; skipping PEGASUS_DIRECT_RAGE"
            );
            false
        } else if flush_barr_actual != spec.flush_enhanced_barriers_full_bytes {
            tracing::warn!(
                rva = format_args!("{:#x}", spec.flush_enhanced_barriers.rva),
                "phoenix_rage: FlushEnhancedBarriers bytes mismatch; skipping PEGASUS_DIRECT_RAGE"
            );
            false
        } else {
            let checks = [
                ("FlushGraphicsState", &spec.flush_graphics_state, 0usize),
                (
                    "FlushGraphicsRootArgs",
                    &spec.flush_graphics_root_args,
                    0usize,
                ),
                ("FlushComputeDirect", &spec.flush_compute_direct, 0usize),
                ("FlushComputeAsync", &spec.flush_compute_async, 0usize),
                ("DispatchDirect", &spec.dispatch_direct, 0usize),
                (
                    "DispatchIndirectDirect",
                    &spec.dispatch_indirect_direct,
                    0usize,
                ),
                (
                    "EmitEnhancedBarriersDirect",
                    &spec.emit_enhanced_barriers_direct,
                    0usize,
                ),
                (
                    "EmitEnhancedBarriersAsync",
                    &spec.emit_enhanced_barriers_async,
                    0usize,
                ),
            ];
            match verify_function_prologues(img, &checks) {
                Ok(()) => true,
                Err((name, rva)) => {
                    tracing::warn!(
                        name,
                        rva = format_args!("{rva:#x}"),
                        "phoenix_rage: prologue verification failed; skipping PEGASUS_DIRECT_RAGE"
                    );
                    false
                }
            }
        }
    };
    if !verified {
        return;
    }

    let _ = SPEC.set(spec);

    let hooks = [
        (
            "FlushGraphicsState",
            spec.flush_graphics_state,
            hook_flush_graphics_state as *const () as usize,
            &FLUSH_GFX_STATE_ORIG,
        ),
        (
            "FlushGraphicsRootArgs",
            spec.flush_graphics_root_args,
            hook_flush_graphics_root_args as *const () as usize,
            &FLUSH_GFX_ROOTS_ORIG,
        ),
        (
            "FlushComputeDirect",
            spec.flush_compute_direct,
            hook_flush_compute_direct as *const () as usize,
            &FLUSH_COMP_DIRECT_ORIG,
        ),
        (
            "FlushComputeAsync",
            spec.flush_compute_async,
            hook_flush_compute_async as *const () as usize,
            &FLUSH_COMP_ASYNC_ORIG,
        ),
        (
            "DispatchDirect",
            spec.dispatch_direct,
            hook_dispatch_direct as *const () as usize,
            &DISPATCH_DIRECT_ORIG,
        ),
        (
            "DispatchIndirectDirect",
            spec.dispatch_indirect_direct,
            hook_dispatch_indirect_direct as *const () as usize,
            &DISPATCH_INDIRECT_ORIG,
        ),
        (
            "EmitEnhancedBarriersDirect",
            spec.emit_enhanced_barriers_direct,
            hook_emit_barriers_direct as *const () as usize,
            &EMIT_BARRIERS_DIRECT_ORIG,
        ),
        (
            "EmitEnhancedBarriersAsync",
            spec.emit_enhanced_barriers_async,
            hook_emit_barriers_async as *const () as usize,
            &EMIT_BARRIERS_ASYNC_ORIG,
        ),
    ];

    let mut installed = 0usize;
    for (label, target, hook_fn, slot) in hooks {
        // SAFETY: Verified prologues above; no title threads running yet.
        match unsafe { img.install_detour(&target, hook_fn, slot) } {
            Ok(()) => {
                installed += 1;
                tracing::debug!(
                    "phoenix_rage: detoured {label} at title+{:#x}",
                    target.rva
                );
            }
            Err(err) => {
                tracing::warn!(
                    "phoenix_rage: failed detouring {label} at title+{:#x}: {err}",
                    target.rva
                );
            }
        }
    }
    tracing::info!(
        installed,
        "phoenix_rage: Pass 29C-2 Direct RAGE grcContext fast-path active (PEGASUS_DIRECT_RAGE=1)"
    );
}

// -----------------------------------------------------------------------------
// Check-Before-Commit Helpers (Read-Only Stage -> Atomic Commit)
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct RootLayout {
    state_ptr: usize,
    table_slot_base_off: usize,
    srv_slot_off: usize,
    srv_count_off: usize,
    uav_slot_off: usize,
    uav_count_off: usize,
    const_slot_off: usize,
    const_count_off: usize,
    prealloc_tables_off: usize,
    cached_tables_off: usize,
    srv_vas_off: usize,
    uav_vas_off: usize,
    consts_off: usize,
    skip_tables_when_slot0_neg1: bool,
}

struct PreparedRoots {
    batch: RootArgBatch,
    /// `(ctx_cached_table_addr, new_handle)` pairs to commit only after fast-path succeeds.
    table_cache_writes: [(usize, u64); MAX_ROOT_TABLES],
    table_cache_write_count: usize,
}

/// Validates and stages a graphics or compute root-arg delta without mutating `ctx`.
/// Returns `None` if any table needs transient allocation (`prealloc == 0`) or overflows bounds.
///
/// # Safety
/// `ctx` and `layout.state_ptr` must point to live `grcContext` and pipeline-state memory.
unsafe fn prepare_roots_readonly(
    ctx: usize,
    decoded: DecodedRootMask,
    layout: RootLayout,
) -> Option<PreparedRoots> {
    if layout.state_ptr == 0 {
        return None;
    }
    let mut batch = RootArgBatch::default();
    let mut table_cache_writes = [(0usize, 0u64); MAX_ROOT_TABLES];
    let mut table_cache_write_count = 0usize;

    // SAFETY: Caller guarantees live `state_ptr` and `ctx`.
    unsafe {
        let skip_tables = layout.skip_tables_when_slot0_neg1
            && TitleImage::read::<i32>(layout.state_ptr + layout.table_slot_base_off) == -1;
        if !skip_tables {
            for i in 0..MAX_ROOT_TABLES {
                let param_slot =
                    TitleImage::read::<u8>(layout.state_ptr + layout.table_slot_base_off + i);
                if param_slot == 0xFF {
                    continue;
                }
                let prealloc = TitleImage::read::<u64>(ctx + layout.prealloc_tables_off + 8 * i);
                let cached_addr = ctx + layout.cached_tables_off + 8 * i;
                let cached = TitleImage::read::<u64>(cached_addr);

                if decoded.table_dirty[i] || cached == 0 {
                    if prealloc == 0 {
                        // Needs retail transient table allocation (`0x02484AA0` + `0x04D9EFC0`).
                        return None;
                    }
                    if !batch.push_table(u32::from(param_slot), prealloc) {
                        return None;
                    }
                    table_cache_writes[table_cache_write_count] = (cached_addr, prealloc);
                    table_cache_write_count += 1;
                } else if decoded.rebind_cached_tables
                    && !batch.push_table(u32::from(param_slot), cached)
                {
                    return None;
                }
            }
        }

        if decoded.root_srvs {
            let count = usize::from(TitleImage::read::<u8>(
                layout.state_ptr + layout.srv_count_off,
            ));
            if count > MAX_ROOT_VIEWS {
                return None;
            }
            if count > 0 {
                let base_slot = u32::from(TitleImage::read::<u8>(
                    layout.state_ptr + layout.srv_slot_off,
                ));
                for j in 0..count {
                    let va = TitleImage::read::<u64>(ctx + layout.srv_vas_off + 8 * j);
                    if !batch.push_srv(base_slot + j as u32, va) {
                        return None;
                    }
                }
            }
        }

        if decoded.root_uavs {
            let count = usize::from(TitleImage::read::<u8>(
                layout.state_ptr + layout.uav_count_off,
            ));
            if count > MAX_ROOT_VIEWS {
                return None;
            }
            if count > 0 {
                let base_slot = u32::from(TitleImage::read::<u8>(
                    layout.state_ptr + layout.uav_slot_off,
                ));
                for j in 0..count {
                    let va = TitleImage::read::<u64>(ctx + layout.uav_vas_off + 8 * j);
                    if !batch.push_uav(base_slot + j as u32, va) {
                        return None;
                    }
                }
            }
        }

        if decoded.root_constants {
            let count = usize::from(TitleImage::read::<u8>(
                layout.state_ptr + layout.const_count_off,
            ));
            if count > MAX_ROOT_CONSTANTS {
                return None;
            }
            if count > 0 {
                let slot = u32::from(TitleImage::read::<u8>(
                    layout.state_ptr + layout.const_slot_off,
                ));
                let words = std::slice::from_raw_parts(
                    (ctx + layout.consts_off) as *const u32,
                    count,
                );
                if !batch.set_constants(slot, words) {
                    return None;
                }
            }
        }
    }

    Some(PreparedRoots {
        batch,
        table_cache_writes,
        table_cache_write_count,
    })
}

/// Flushes staged enhanced barriers at `cmdbuf` directly if non-empty and valid.
/// Returns `true` when either empty or cleanly submitted & cleared; returns `false`
/// (without mutating `cmdbuf`) if the caller must fall back to the retail trampoline.
///
/// # Safety
/// `cmdbuf` must point to a live `grcCmdBuf` with a live managed `list`.
unsafe fn try_flush_cmdbuf_barriers(
    cmdbuf: usize,
    list: This,
    layout: GrcCmdBufLayout,
) -> bool {
    // SAFETY: Caller guarantees live `cmdbuf`.
    let group_count = unsafe { TitleImage::read::<u32>(cmdbuf + layout.group_count_off) };
    if group_count == 0 {
        return true;
    }
    let groups_ptr = (cmdbuf + layout.barrier_groups_off) as *const u8;
    // SAFETY: `groups_ptr` points to `[cmdbuf + 0xA0]` staging array.
    if !unsafe { direct_rage::emit_enhanced_barriers_direct(list, group_count, groups_ptr) } {
        return false;
    }
    // Zero `[cmdbuf + 0x1B1A0..+0x1B1B8]` identically to `0x140032113..0x14003212A`.
    // SAFETY: `cmdbuf + group_count_off` has `clear_tail_bytes` writable bytes.
    unsafe {
        std::ptr::write_bytes(
            (cmdbuf + layout.group_count_off) as *mut u8,
            0,
            layout.clear_tail_bytes,
        );
    }
    true
}

/// Mirrors RAGE's 32-byte pipeline packet copy (`[pso+0x10..+0x30] -> [list+0x544..+0x564]`).
#[inline]
unsafe fn mirror_pipeline_packet(list: This, pso: This) {
    if !list.is_null() && !pso.is_null() {
        // SAFETY: Both `ConsolePipeline` (`+0x10..+0x30`) and `TitleList` (`+0x544..+0x564`)
        // reserve these exact ABI bytes (verified by compile-time `offset_of!` asserts).
        unsafe {
            std::ptr::copy_nonoverlapping(
                pso.cast::<u8>().add(0x10),
                list.cast_mut().cast::<u8>().add(0x544),
                32,
            );
        }
    }
}

// -----------------------------------------------------------------------------
// Direct Compute Flush Core (Shared by `FlushCompute*`, `Dispatch`, `DispatchIndirect`)
// -----------------------------------------------------------------------------

/// Attempts to execute `FlushComputeStateAndRoots` (direct queue) cleanly in Rust.
/// Returns `true` if committed; returns `false` with ZERO mutations to `ctx` on fallback.
///
/// # Safety
/// `ctx` must be a live `grcContext*`.
unsafe fn try_flush_compute_direct(
    ctx: usize,
    c: GrcContextLayout,
    cb: GrcCmdBufLayout,
) -> bool {
    // SAFETY: Caller guarantees live `ctx`.
    unsafe {
        let list = TitleImage::read::<usize>(ctx + c.direct_cmdlist) as This;
        if !direct_rage::is_managed_list(list) {
            return false;
        }
        let comp_state = TitleImage::read::<usize>(ctx + c.compute_state_ptr);
        if comp_state == 0 {
            return false;
        }

        let d3d_pso = TitleImage::read::<usize>(comp_state + 0x120) as This;
        let cached_pso = TitleImage::read::<usize>(ctx + c.direct_pso_cached) as This;
        let pso_flags = TitleImage::read::<u64>(comp_state + 0x50);
        let skip_pso = (pso_flags & 0x0300_0000_0000_0000) == 0x0200_0000_0000_0000;
        let bind_pso = (d3d_pso != cached_pso && !skip_pso).then_some(d3d_pso);

        let d3d_rs = TitleImage::read::<usize>(comp_state + 0x118);
        let cached_rs = TitleImage::read::<usize>(ctx + c.direct_rs_cached);
        let rs_changed = d3d_rs != cached_rs;

        let mut dirty = TitleImage::read::<u64>(ctx + c.compute_dirty_mask);
        if rs_changed {
            dirty |= COMPUTE_RS_CHANGE_EXTRA_BITS;
        }

        let FastPathDecision::Direct(decoded) =
            direct_rage::classify_compute_flush(dirty, false, false)
        else {
            return false;
        };

        let root_layout = RootLayout {
            state_ptr: comp_state,
            table_slot_base_off: 0x108,
            srv_slot_off: 0x110,
            srv_count_off: 0x111,
            uav_slot_off: 0x112,
            uav_count_off: 0x113,
            const_slot_off: 0x10E,
            const_count_off: 0x10F,
            prealloc_tables_off: c.direct_table_prealloc,
            cached_tables_off: c.direct_compute_table_cached,
            srv_vas_off: c.compute_root_srv_vas,
            uav_vas_off: c.compute_root_uav_vas,
            consts_off: c.direct_compute_consts,
            skip_tables_when_slot0_neg1: true,
        };
        let Some(prepared) = prepare_roots_readonly(ctx, decoded, root_layout) else {
            return false;
        };

        // Pre-validate pending enhanced barriers before mutating `ctx`.
        let cmdbuf = ctx + c.direct_cmdbuf;
        let group_count = TitleImage::read::<u32>(cmdbuf + cb.group_count_off);
        if group_count > 0
            && !matches!(
                direct_rage::validate_barrier_groups(
                    group_count,
                    (cmdbuf + cb.barrier_groups_off) as *const u8,
                ),
                FastPathDecision::Direct(_)
            )
        {
            return false;
        }

        // --- All checks passed: commit retail shadow state & forward directly ---
        if let Some(pso) = bind_pso {
            TitleImage::write::<usize>(ctx + c.direct_pso_cached, pso as usize);
            mirror_pipeline_packet(list, pso);
            TitleImage::write::<usize>(ctx + c.gfx_pso_obj_cached, 0);
            TitleImage::write::<u64>(ctx + c.gfx_dirty_mask, COMPUTE_PSO_INVALIDATES_GFX_MASK);
        }
        if rs_changed {
            TitleImage::write::<usize>(ctx + c.direct_rs_cached, d3d_rs);
        }
        if !try_flush_cmdbuf_barriers(cmdbuf, list, cb) {
            return false;
        }
        for &(addr, handle) in &prepared.table_cache_writes[..prepared.table_cache_write_count] {
            TitleImage::write::<u64>(addr, handle);
        }
        TitleImage::write::<u64>(ctx + c.compute_dirty_mask, 0);

        direct_rage::apply_compute_batch(list, bind_pso, &prepared.batch)
    }
}

/// Attempts to execute `FlushComputeStateAndRoots` (async compute queue) cleanly in Rust.
///
/// # Safety
/// `ctx` must be a live `grcContext*`.
unsafe fn try_flush_compute_async(
    ctx: usize,
    c: GrcContextLayout,
    cb: GrcCmdBufLayout,
) -> bool {
    // SAFETY: Caller guarantees live `ctx`.
    unsafe {
        let list = TitleImage::read::<usize>(ctx + c.async_cmdlist) as This;
        if !direct_rage::is_managed_list(list) {
            return false;
        }
        let comp_state = TitleImage::read::<usize>(ctx + c.compute_state_ptr);
        if comp_state == 0 {
            return false;
        }

        let d3d_pso = TitleImage::read::<usize>(comp_state + 0x120) as This;
        let cached_pso = TitleImage::read::<usize>(ctx + c.async_pso_cached) as This;
        let bind_pso = (d3d_pso != cached_pso).then_some(d3d_pso);

        let d3d_rs = TitleImage::read::<usize>(comp_state + 0x118);
        let cached_rs = TitleImage::read::<usize>(ctx + c.async_rs_cached);
        let rs_changed = d3d_rs != cached_rs;

        let mut dirty = TitleImage::read::<u64>(ctx + c.pending_dirty_bits);
        if rs_changed {
            dirty |= COMPUTE_RS_CHANGE_EXTRA_BITS;
        }

        let FastPathDecision::Direct(decoded) =
            direct_rage::classify_compute_flush(dirty, false, false)
        else {
            return false;
        };

        let root_layout = RootLayout {
            state_ptr: comp_state,
            table_slot_base_off: 0x108,
            srv_slot_off: 0x110,
            srv_count_off: 0x111,
            uav_slot_off: 0x112,
            uav_count_off: 0x113,
            const_slot_off: 0x10E,
            const_count_off: 0x10F,
            prealloc_tables_off: c.async_table_prealloc,
            cached_tables_off: c.async_table_cached,
            srv_vas_off: c.compute_root_srv_vas,
            uav_vas_off: c.compute_root_uav_vas,
            consts_off: c.async_compute_consts,
            skip_tables_when_slot0_neg1: false,
        };
        let Some(prepared) = prepare_roots_readonly(ctx, decoded, root_layout) else {
            return false;
        };

        let cmdbuf = ctx + c.async_cmdbuf;
        let group_count = TitleImage::read::<u32>(cmdbuf + cb.group_count_off);
        if group_count > 0
            && !matches!(
                direct_rage::validate_barrier_groups(
                    group_count,
                    (cmdbuf + cb.barrier_groups_off) as *const u8,
                ),
                FastPathDecision::Direct(_)
            )
        {
            return false;
        }

        if let Some(pso) = bind_pso {
            TitleImage::write::<usize>(ctx + c.async_pso_cached, pso as usize);
            mirror_pipeline_packet(list, pso);
        }
        if rs_changed {
            TitleImage::write::<usize>(ctx + c.async_rs_cached, d3d_rs);
        }
        if !try_flush_cmdbuf_barriers(cmdbuf, list, cb) {
            return false;
        }
        for &(addr, handle) in &prepared.table_cache_writes[..prepared.table_cache_write_count] {
            TitleImage::write::<u64>(addr, handle);
        }
        TitleImage::write::<u64>(ctx + c.pending_dirty_bits, 0);

        direct_rage::apply_compute_batch(list, bind_pso, &prepared.batch)
    }
}

// -----------------------------------------------------------------------------
// Detour Entry Points (Win64 `extern "system"` ABI)
// -----------------------------------------------------------------------------

/// Detour for `0x0003_2520`: `grcContext::FlushGraphicsState(ctx, dirty_mask)`.
extern "system" fn hook_flush_graphics_state(ctx: usize, dirty_in: u64) {
    let _inq_dr = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::DirectRage,
        "phoenix_rage::flush_graphics_state",
        dirty_in,
    );
    // SAFETY: Matches 2-arg `FlushGraphicsState`.
    let orig: extern "system" fn(usize, u64) = unsafe { FLUSH_GFX_STATE_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(ctx, dirty_in);
        return;
    };
    let (c, cb) = (spec.ctx, spec.cmdbuf);

    // SAFETY: Live `grcContext*` passed by retail caller.
    let handled = unsafe {
        let list = TitleImage::read::<usize>(ctx + c.direct_cmdlist) as This;
        let gfx_state = TitleImage::read::<usize>(ctx + c.gfx_state_ptr);
        if !direct_rage::is_managed_list(list) || gfx_state == 0 {
            false
        } else {
            let pso_obj = TitleImage::read::<usize>(ctx + c.gfx_pso_obj);
            let pso_obj_cached = TitleImage::read::<usize>(ctx + c.gfx_pso_obj_cached);
            let pso_changed = pso_obj != 0 && pso_obj != pso_obj_cached;
            let async_spin = pso_changed
                && TitleImage::read::<u8>(ctx + c.async_pso_wait_flag) == 1
                && (TitleImage::read::<i8>(pso_obj + 0x1D) >= 0);

            let mut eff_dirty = dirty_in;
            let mut quad_reset_needed = false;
            let mut bind_pso: Option<This> = None;
            if pso_changed && !async_spin {
                let d3d_pso = TitleImage::read::<usize>(pso_obj + 0x38) as This;
                bind_pso = (!d3d_pso.is_null()).then_some(d3d_pso);
                if TitleImage::read::<u64>(ctx + c.gfx_quad_mask) != u64::MAX {
                    quad_reset_needed = true;
                    eff_dirty |= GFX_PSO_CHANGE_QUAD_EXTRA_BITS;
                } else {
                    eff_dirty |= GFX_PSO_CHANGE_EXTRA_BITS;
                }
            }

            let FastPathDecision::Direct(decoded) =
                direct_rage::classify_graphics_state_flush(eff_dirty, pso_obj != 0, async_spin)
            else {
                direct_rage::note_fallback(DirectSite::GraphicsState);
                orig(ctx, dirty_in);
                return;
            };

            let mut batch = GfxStateBatch::default();

            // Topology check (`+0x1237D` vs cached `+0x123FD`).
            let raw_topo = TitleImage::read::<u8>(ctx + c.gfx_topology);
            let cached_topo = TitleImage::read::<u8>(ctx + c.gfx_topology_cached);
            if raw_topo != cached_topo {
                batch.topology = Some(direct_rage::map_rage_topology(raw_topo));
            }
            batch.pipeline = bind_pso;

            // Index buffer (`bit 24`).
            if decoded.index_buffer {
                let ib_obj = TitleImage::read::<usize>(ctx + c.gfx_ib_ptr);
                if ib_obj == 0 {
                    batch.clear_index_buffer();
                } else {
                    let va = TitleImage::read::<u64>(ib_obj + 0x38);
                    let count = TitleImage::read::<u32>(ib_obj + 0x08);
                    let flags = TitleImage::read::<u16>(ib_obj + 0x0C);
                    batch.set_index_buffer_raw(va, count, flags);
                }
            }

            // Vertex buffers (`bit 29`).
            if decoded.vertex_buffers {
                let vb_count = TitleImage::read::<u32>(ctx + c.gfx_vb_count) as usize;
                if vb_count > MAX_VB_SLOTS {
                    direct_rage::note_fallback(DirectSite::GraphicsState);
                    orig(ctx, dirty_in);
                    return;
                }
                for slot in 0..vb_count {
                    let vb_obj = TitleImage::read::<usize>(ctx + c.gfx_vb_ptrs + 8 * slot);
                    if vb_obj == 0 {
                        continue;
                    }
                    let va = TitleImage::read::<u64>(vb_obj + 0x38);
                    let count = TitleImage::read::<u32>(vb_obj + 0x08);
                    let flags = TitleImage::read::<u16>(vb_obj + 0x0C);
                    let packed = TitleImage::read::<u64>(ctx + c.gfx_vb_strides_offsets + 8 * slot);
                    if !batch.push_vertex_buffer_raw(va, count, flags, packed) {
                        direct_rage::note_fallback(DirectSite::GraphicsState);
                        orig(ctx, dirty_in);
                        return;
                    }
                }
            }

            // Stencil reference (`bit 25`).
            let stencil_val = decoded
                .stencil_ref
                .then(|| TitleImage::read::<u32>(ctx + c.gfx_stencil_ref));
            batch.stencil_ref = stencil_val;

            // Quad sample mask (`bit 21`).
            let desired_quad = TitleImage::read::<u64>(ctx + c.gfx_quad_mask);
            let cached_quad = if quad_reset_needed {
                u64::MAX
            } else {
                TitleImage::read::<u64>(ctx + c.gfx_quad_mask_cached)
            };
            let update_quad = decoded.quad_mask && desired_quad != cached_quad;
            if update_quad {
                batch.quad_mask = Some(desired_quad);
            }

            // Blend factor (`bit 26`).
            let blend_val = decoded
                .blend_factor
                .then(|| TitleImage::read::<[f32; 4]>(ctx + c.gfx_blend_factor));
            batch.blend_factor = blend_val;

            // Viewport (`bit 27`) and clamped Scissor (`bit 27 | bit 28`).
            let vp_raw = (decoded.viewport || decoded.scissor)
                .then(|| TitleImage::read::<[f32; 6]>(ctx + c.gfx_viewport));
            let scissor_raw = decoded
                .scissor
                .then(|| TitleImage::read::<[i32; 4]>(ctx + c.gfx_scissor));
            if let (Some(vp), Some(sc)) = (vp_raw, scissor_raw) {
                batch.set_scissor_from_viewport(vp, sc);
            }
            if decoded.viewport
                && let Some(vp) = vp_raw
            {
                batch.set_viewport_raw(vp);
            }

            // Graphics root args (only if `eff_dirty & CROSS_PIPE_ROOT_MASK != 0`).
            let prepared_roots = if (eff_dirty & CROSS_PIPE_ROOT_MASK) != 0 {
                let root_layout = RootLayout {
                    state_ptr: gfx_state,
                    table_slot_base_off: 0x50,
                    srv_slot_off: 0x58,
                    srv_count_off: 0x59,
                    uav_slot_off: 0x5A,
                    uav_count_off: 0x5B,
                    const_slot_off: 0x56,
                    const_count_off: 0x57,
                    prealloc_tables_off: c.direct_table_prealloc,
                    cached_tables_off: c.gfx_table_cached,
                    srv_vas_off: c.gfx_root_srv_vas,
                    uav_vas_off: c.gfx_root_uav_vas,
                    consts_off: c.gfx_consts,
                    skip_tables_when_slot0_neg1: false,
                };
                match prepare_roots_readonly(ctx, decoded.roots, root_layout) {
                    Some(pr) => Some(pr),
                    None => {
                        direct_rage::note_fallback(DirectSite::GraphicsState);
                        orig(ctx, dirty_in);
                        return;
                    }
                }
            } else {
                None
            };

            // Pre-validate pending enhanced barriers before mutating `ctx`.
            let cmdbuf = ctx + c.direct_cmdbuf;
            let group_count = TitleImage::read::<u32>(cmdbuf + cb.group_count_off);
            if group_count > 0
                && !matches!(
                    direct_rage::validate_barrier_groups(
                        group_count,
                        (cmdbuf + cb.barrier_groups_off) as *const u8,
                    ),
                    FastPathDecision::Direct(_)
                )
            {
                direct_rage::note_fallback(DirectSite::GraphicsState);
                orig(ctx, dirty_in);
                return;
            }

            // --- All checks passed: commit retail shadow caches & apply in ONE lock ---
            if raw_topo != cached_topo {
                TitleImage::write::<u8>(ctx + c.gfx_topology_cached, raw_topo);
            }
            // Mirror shading-rate cache (host `SetShadingRate` is an ignored no-op).
            let shading_rate = TitleImage::read::<u32>(ctx + c.gfx_shading_rate);
            if shading_rate != TitleImage::read::<u32>(ctx + c.gfx_shading_rate_cached) {
                TitleImage::write::<u32>(ctx + c.gfx_shading_rate_cached, shading_rate);
            }
            if pso_changed {
                TitleImage::write::<usize>(ctx + c.gfx_pso_obj_cached, pso_obj);
                let d3d_pso = TitleImage::read::<usize>(pso_obj + 0x38) as This;
                TitleImage::write::<usize>(ctx + c.direct_pso_cached, d3d_pso as usize);
                if !d3d_pso.is_null() {
                    mirror_pipeline_packet(list, d3d_pso);
                }
                if quad_reset_needed {
                    TitleImage::write::<u64>(ctx + c.gfx_quad_mask_cached, u64::MAX);
                }
                let depth_hint_obj = TitleImage::read::<usize>(gfx_state + 0x10);
                let depth_order = if depth_hint_obj != 0 {
                    (TitleImage::read::<u8>(depth_hint_obj + 0x55) & 0x40) >> 6
                } else {
                    0
                };
                TitleImage::write::<u8>(ctx + c.gfx_depth_order_cached, depth_order);
            }
            if let Some(s) = stencil_val {
                TitleImage::write::<u32>(ctx + c.gfx_stencil_ref_cached, s);
            }
            if update_quad {
                TitleImage::write::<u64>(ctx + c.gfx_quad_mask_cached, desired_quad);
            }
            if let Some(b) = blend_val {
                TitleImage::write::<[f32; 4]>(ctx + c.gfx_blend_factor_cached, b);
            }
            if let Some(sc) = scissor_raw {
                TitleImage::write::<[i32; 4]>(ctx + c.gfx_scissor_cached, sc);
            }
            if decoded.viewport
                && let Some(vp) = vp_raw
            {
                TitleImage::write::<[f32; 6]>(ctx + c.gfx_viewport_cached, vp);
            }
            if !try_flush_cmdbuf_barriers(cmdbuf, list, cb) {
                false
            } else {
                if let Some(pr) = prepared_roots {
                    for &(addr, handle) in &pr.table_cache_writes[..pr.table_cache_write_count] {
                        TitleImage::write::<u64>(addr, handle);
                    }
                    batch.roots = pr.batch;
                }
                direct_rage::apply_graphics_state_batch(list, &batch)
            }
        }
    };

    if !handled {
        direct_rage::note_fallback(DirectSite::GraphicsState);
        orig(ctx, dirty_in);
    }
}

/// Detour for `0x0003_2130`: `grcContext::FlushGraphicsRootArgs(ctx, dirty_mask)`.
extern "system" fn hook_flush_graphics_root_args(ctx: usize, dirty_mask: u64) {
    // SAFETY: Matches 2-arg `FlushGraphicsRootArgs`.
    let orig: extern "system" fn(usize, u64) = unsafe { FLUSH_GFX_ROOTS_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(ctx, dirty_mask);
        return;
    };
    let c = spec.ctx;

    // SAFETY: Live `grcContext*` passed by retail caller.
    let handled = unsafe {
        let list = TitleImage::read::<usize>(ctx + c.direct_cmdlist) as This;
        let gfx_state = TitleImage::read::<usize>(ctx + c.gfx_state_ptr);
        if !direct_rage::is_managed_list(list) || gfx_state == 0 {
            false
        } else if let FastPathDecision::Direct(decoded) =
            direct_rage::classify_graphics_root_flush(dirty_mask, false)
        {
            let root_layout = RootLayout {
                state_ptr: gfx_state,
                table_slot_base_off: 0x50,
                srv_slot_off: 0x58,
                srv_count_off: 0x59,
                uav_slot_off: 0x5A,
                uav_count_off: 0x5B,
                const_slot_off: 0x56,
                const_count_off: 0x57,
                prealloc_tables_off: c.direct_table_prealloc,
                cached_tables_off: c.gfx_table_cached,
                srv_vas_off: c.gfx_root_srv_vas,
                uav_vas_off: c.gfx_root_uav_vas,
                consts_off: c.gfx_consts,
                skip_tables_when_slot0_neg1: false,
            };
            if let Some(prepared) = prepare_roots_readonly(ctx, decoded, root_layout) {
                for &(addr, handle) in &prepared.table_cache_writes[..prepared.table_cache_write_count]
                {
                    TitleImage::write::<u64>(addr, handle);
                }
                direct_rage::apply_graphics_root_batch(list, &prepared.batch)
            } else {
                false
            }
        } else {
            false
        }
    };

    if !handled {
        direct_rage::note_fallback(DirectSite::GraphicsRoots);
        orig(ctx, dirty_mask);
    }
}

/// Detour for `0x0248_C2A0`: `grcContext::FlushComputeStateAndRoots` (direct queue).
extern "system" fn hook_flush_compute_direct(ctx: usize) {
    // SAFETY: Matches 1-arg `FlushComputeStateAndRoots`.
    let orig: extern "system" fn(usize) = unsafe { FLUSH_COMP_DIRECT_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(ctx);
        return;
    };
    // SAFETY: Live `grcContext*`.
    if !unsafe { try_flush_compute_direct(ctx, spec.ctx, spec.cmdbuf) } {
        direct_rage::note_fallback(DirectSite::ComputeFlush);
        orig(ctx);
    }
}

/// Detour for `0x0248_C6B0`: `grcContext::FlushComputeStateAndRoots` (async queue).
extern "system" fn hook_flush_compute_async(ctx: usize) {
    // SAFETY: Matches 1-arg `FlushComputeStateAndRoots`.
    let orig: extern "system" fn(usize) = unsafe { FLUSH_COMP_ASYNC_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(ctx);
        return;
    };
    // SAFETY: Live `grcContext*`.
    if !unsafe { try_flush_compute_async(ctx, spec.ctx, spec.cmdbuf) } {
        direct_rage::note_fallback(DirectSite::ComputeFlush);
        orig(ctx);
    }
}

/// Detour for `0x0005_6A20`: `grcContext::Dispatch(ctx, x, y, z)` (`352` callers).
extern "system" fn hook_dispatch_direct(ctx: usize, x: u32, y: u32, z: u32) {
    let _inq_dr = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::DirectRage,
        "phoenix_rage::dispatch_direct",
        u64::from(x),
    );
    // SAFETY: Matches 4-arg `grcContext::Dispatch`.
    let orig: extern "system" fn(usize, u32, u32, u32) = unsafe { DISPATCH_DIRECT_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(ctx, x, y, z);
        return;
    };
    let (c, cb) = (spec.ctx, spec.cmdbuf);

    // SAFETY: Live `grcContext*`.
    let handled = unsafe {
        let list = TitleImage::read::<usize>(ctx + c.direct_cmdlist) as This;
        if !direct_rage::is_managed_list(list) {
            false
        } else {
            let pending = TitleImage::read::<u64>(ctx + c.pending_dirty_bits);
            let old_gfx = TitleImage::read::<u64>(ctx + c.gfx_dirty_mask);
            let old_comp = TitleImage::read::<u64>(ctx + c.compute_dirty_mask);
            let (new_gfx, new_comp) =
                direct_rage::propagate_pending_dirty(pending, old_gfx, old_comp);
            let has_callback = TitleImage::read::<usize>(ctx + c.dirty_callback_ptr) != 0;

            if has_callback && (new_comp & direct_rage::CALLBACK_MASK) != 0 {
                false
            } else {
                // Commit propagated dirty bits, attempt direct compute flush if needed,
                // rolling back on failure so the retail trampoline runs identically.
                TitleImage::write::<u64>(ctx + c.gfx_dirty_mask, new_gfx);
                TitleImage::write::<u64>(ctx + c.compute_dirty_mask, new_comp);
                TitleImage::write::<u64>(ctx + c.pending_dirty_bits, 0);

                let flush_ok = if new_comp != 0 {
                    try_flush_compute_direct(ctx, c, cb)
                } else {
                    true
                };
                if !flush_ok {
                    TitleImage::write::<u64>(ctx + c.gfx_dirty_mask, old_gfx);
                    TitleImage::write::<u64>(ctx + c.compute_dirty_mask, old_comp);
                    TitleImage::write::<u64>(ctx + c.pending_dirty_bits, pending);
                    false
                } else {
                    if (new_comp & CROSS_PIPE_ROOT_MASK) != 0 {
                        let cur_gfx = TitleImage::read::<u64>(ctx + c.gfx_dirty_mask);
                        TitleImage::write::<u64>(
                            ctx + c.gfx_dirty_mask,
                            cur_gfx | CROSS_PIPE_ROOT_MASK,
                        );
                    }
                    direct_rage::emit_dispatch_direct(list, x, y, z)
                }
            }
        }
    };

    if !handled {
        direct_rage::note_fallback(DirectSite::Dispatch);
        orig(ctx, x, y, z);
    }
}

/// Detour for `0x0248_CA90`: `grcContext::DispatchIndirect(ctx, buf, offset)` (`111` callers).
extern "system" fn hook_dispatch_indirect_direct(ctx: usize, buf_obj: usize, offset: u32) {
    let _inq_dr = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::DirectRage,
        "phoenix_rage::dispatch_indirect_direct",
        u64::from(offset),
    );
    // SAFETY: Matches 3-arg `grcContext::DispatchIndirect`.
    let orig: extern "system" fn(usize, usize, u32) = unsafe { DISPATCH_INDIRECT_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(ctx, buf_obj, offset);
        return;
    };
    let (c, cb) = (spec.ctx, spec.cmdbuf);

    // SAFETY: Live `grcContext*` and `grcBuffer*`.
    let handled = unsafe {
        let list = TitleImage::read::<usize>(ctx + c.direct_cmdlist) as This;
        if !direct_rage::is_managed_list(list) || buf_obj == 0 {
            false
        } else {
            let arg_res = TitleImage::read::<usize>(buf_obj + 0x20) as This;
            if arg_res.is_null() {
                false
            } else {
                let pending = TitleImage::read::<u64>(ctx + c.pending_dirty_bits);
                let old_gfx = TitleImage::read::<u64>(ctx + c.gfx_dirty_mask);
                let old_comp = TitleImage::read::<u64>(ctx + c.compute_dirty_mask);
                let (new_gfx, new_comp) =
                    direct_rage::propagate_pending_dirty(pending, old_gfx, old_comp);
                let has_callback = TitleImage::read::<usize>(ctx + c.dirty_callback_ptr) != 0;

                if has_callback && (new_comp & direct_rage::CALLBACK_MASK) != 0 {
                    false
                } else {
                    TitleImage::write::<u64>(ctx + c.gfx_dirty_mask, new_gfx);
                    TitleImage::write::<u64>(ctx + c.compute_dirty_mask, new_comp);
                    TitleImage::write::<u64>(ctx + c.pending_dirty_bits, 0);

                    let flush_ok = if new_comp != 0 {
                        try_flush_compute_direct(ctx, c, cb)
                    } else {
                        true
                    };
                    if !flush_ok {
                        TitleImage::write::<u64>(ctx + c.gfx_dirty_mask, old_gfx);
                        TitleImage::write::<u64>(ctx + c.compute_dirty_mask, old_comp);
                        TitleImage::write::<u64>(ctx + c.pending_dirty_bits, pending);
                        false
                    } else {
                        if (new_comp & CROSS_PIPE_ROOT_MASK) != 0 {
                            let cur_gfx = TitleImage::read::<u64>(ctx + c.gfx_dirty_mask);
                            TitleImage::write::<u64>(
                                ctx + c.gfx_dirty_mask,
                                cur_gfx | CROSS_PIPE_ROOT_MASK,
                            );
                        }
                        let flags = TitleImage::read::<u16>(buf_obj + 0x10);
                        let base_off = TitleImage::read::<u32>(buf_obj + 0x14);
                        let final_off =
                            direct_rage::decode_dispatch_indirect_offset(flags, base_off, offset);
                        direct_rage::emit_dispatch_indirect_direct(list, arg_res, final_off)
                    }
                }
            }
        }
    };

    if !handled {
        direct_rage::note_fallback(DirectSite::DispatchIndirect);
        orig(ctx, buf_obj, offset);
    }
}

/// Detour for `0x0003_20E0`: `grcCmdBuf::EmitEnhancedBarriers` (direct queue).
extern "system" fn hook_emit_barriers_direct(cmdbuf: usize) {
    let _inq_dr = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::DirectRage,
        "phoenix_rage::emit_barriers_direct",
        cmdbuf as u64,
    );
    // SAFETY: Matches 1-arg `EmitEnhancedBarriers`.
    let orig: extern "system" fn(usize) = unsafe { EMIT_BARRIERS_DIRECT_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(cmdbuf);
        return;
    };
    let cb = spec.cmdbuf;
    // SAFETY: Live `grcCmdBuf*`.
    let handled = unsafe {
        let list = TitleImage::read::<usize>(cmdbuf + cb.cmdlist_off) as This;
        direct_rage::is_managed_list(list) && try_flush_cmdbuf_barriers(cmdbuf, list, cb)
    };
    if !handled {
        direct_rage::note_fallback(DirectSite::EnhancedBarriers);
        orig(cmdbuf);
    }
}

/// Detour for `0x04DA_61B0`: `grcCmdBuf::EmitEnhancedBarriers` (async queue).
extern "system" fn hook_emit_barriers_async(cmdbuf: usize) {
    // SAFETY: Matches 1-arg `EmitEnhancedBarriers`.
    let orig: extern "system" fn(usize) = unsafe { EMIT_BARRIERS_ASYNC_ORIG.load_fn() };
    let Some(spec) = SPEC.get() else {
        orig(cmdbuf);
        return;
    };
    let cb = spec.cmdbuf;
    // SAFETY: Live `grcCmdBuf*`.
    let handled = unsafe {
        let list = TitleImage::read::<usize>(cmdbuf + cb.cmdlist_off) as This;
        direct_rage::is_managed_list(list) && try_flush_cmdbuf_barriers(cmdbuf, list, cb)
    };
    if !handled {
        direct_rage::note_fallback(DirectSite::EnhancedBarriers);
        orig(cmdbuf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_roots_readonly_stages_tables_srvs_uavs_consts_and_falls_back_on_transient_alloc() {
        let mut ctx_buf = vec![0u8; 0x48000];
        let mut state_buf = vec![0u8; 0x180];
        let ctx = ctx_buf.as_mut_ptr() as usize;
        let state = state_buf.as_mut_ptr() as usize;

        let spec = pegasus_game::hooks::hooks(pegasus_gpu::pipeline::prepare::BUILD_BLAKE3)
            .and_then(|h| h.phoenix_rage)
            .expect("retail phoenix_rage spec");
        let c = spec.ctx;

        // SAFETY: Synthetic buffers cover all referenced offsets cleanly.
        unsafe {
            // Configure 2 graphics descriptor tables: slot 0 -> param 3, slot 1 -> param 5, slots 2..4 disabled (0xFF).
            TitleImage::write::<u8>(state + 0x50, 3);
            TitleImage::write::<u8>(state + 0x51, 5);
            TitleImage::write::<u8>(state + 0x52, 0xFF);
            TitleImage::write::<u8>(state + 0x53, 0xFF);
            TitleImage::write::<u64>(ctx + c.direct_table_prealloc, 0xABCD_0000);
            TitleImage::write::<u64>(ctx + c.gfx_table_cached + 8, 0xDEAD_0000);

            // Configure 2 root SRVs at param 6, 1 root UAV at param 9, 3 root constants at param 1.
            TitleImage::write::<u8>(state + 0x58, 6);
            TitleImage::write::<u8>(state + 0x59, 2);
            TitleImage::write::<u64>(ctx + c.gfx_root_srv_vas, 0x1111_0000);
            TitleImage::write::<u64>(ctx + c.gfx_root_srv_vas + 8, 0x2222_0000);

            TitleImage::write::<u8>(state + 0x5A, 9);
            TitleImage::write::<u8>(state + 0x5B, 1);
            TitleImage::write::<u64>(ctx + c.gfx_root_uav_vas, 0x3333_0000);

            TitleImage::write::<u8>(state + 0x56, 1);
            TitleImage::write::<u8>(state + 0x57, 3);
            TitleImage::write::<u32>(ctx + c.gfx_consts, 0x10);
            TitleImage::write::<u32>(ctx + c.gfx_consts + 4, 0x20);
            TitleImage::write::<u32>(ctx + c.gfx_consts + 8, 0x30);

            let layout = RootLayout {
                state_ptr: state,
                table_slot_base_off: 0x50,
                srv_slot_off: 0x58,
                srv_count_off: 0x59,
                uav_slot_off: 0x5A,
                uav_count_off: 0x5B,
                const_slot_off: 0x56,
                const_count_off: 0x57,
                prealloc_tables_off: c.direct_table_prealloc,
                cached_tables_off: c.gfx_table_cached,
                srv_vas_off: c.gfx_root_srv_vas,
                uav_vas_off: c.gfx_root_uav_vas,
                consts_off: c.gfx_consts,
                skip_tables_when_slot0_neg1: false,
            };

            let dirty = (1u64 << 0)
                | direct_rage::ROOT_TABLE_REBIND_GFX_BIT
                | direct_rage::ROOT_SRVS_BIT
                | direct_rage::ROOT_UAVS_BIT
                | direct_rage::ROOT_CONSTANTS_BIT;
            let decoded = DecodedRootMask::decode(dirty, false);
            let prepared = prepare_roots_readonly(ctx, decoded, layout).expect("stages cleanly");
            assert_eq!(prepared.batch.table_count, 2);
            assert_eq!(prepared.batch.tables[0], (3, 0xABCD_0000));
            assert_eq!(prepared.batch.tables[1], (5, 0xDEAD_0000));
            assert_eq!(prepared.table_cache_write_count, 1);
            assert_eq!(prepared.table_cache_writes[0], (ctx + c.gfx_table_cached, 0xABCD_0000));
            assert_eq!(prepared.batch.srv_count, 2);
            assert_eq!(prepared.batch.srvs[0], (6, 0x1111_0000));
            assert_eq!(prepared.batch.srvs[1], (7, 0x2222_0000));
            assert_eq!(prepared.batch.uav_count, 1);
            assert_eq!(prepared.batch.uavs[0], (9, 0x3333_0000));
            assert_eq!(prepared.batch.const_slot, 1);
            assert_eq!(prepared.batch.const_count, 3);
            assert_eq!(&prepared.batch.const_words[..3], &[0x10, 0x20, 0x30]);

            // Check-before-commit invariance: `ctx` cached table slot was NOT mutated yet!
            assert_eq!(TitleImage::read::<u64>(ctx + c.gfx_table_cached), 0);

            // Clearing `prealloc` for dirty table slot 0 must trigger transient-alloc fallback (`None`).
            TitleImage::write::<u64>(ctx + c.direct_table_prealloc, 0);
            assert!(prepare_roots_readonly(ctx, decoded, layout).is_none());
        }
    }
}
