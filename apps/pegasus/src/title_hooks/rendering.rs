//! Render-phase instrumentation, Reflex low-latency markers, global/transient
//! descriptor table synchronization, streaming band overrides, rain collision
//! height ranges, and Bink video plane writeback hooks.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, TryLockError};

use pegasus_hle::{
    cardmem as hle_cardmem, cardzones as hle_zones, dlss as hle_dlss,
    modules::d3d12x as hle_d3d12x, rainrange as hle_rain, reflex as hle_reflex,
    tablefill as hle_tables, texevents as hle_texevents,
};

use crate::title_hooks::memory::{
    current_pager_windows, pager_windows_ready, refresh_ttdb_budget_on_frame,
};
use crate::title_hooks::platform::rage_hooks_on;
use crate::title_mem::{TitleImage, TrampolineSlot, verify_call_site};

// === Tracy Render-Phase Zone Hooks ===

static PHASE_INVOKE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static PHASE_ID_OFFSET: AtomicUsize = AtomicUsize::new(0);
static PHASE_LABEL_TABLE: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();

extern "system" fn hook_phase_invoke(phase_obj: usize) -> u64 {
    // SAFETY: Matches 1-arg `frame_render_phase_invoke`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { PHASE_INVOKE_ORIG.load_fn() };
    // SAFETY: Reads phase numeric ID from live title phase descriptor.
    let phase_id =
        unsafe { TitleImage::read::<u32>(phase_obj + PHASE_ID_OFFSET.load(Ordering::Relaxed)) };
    let labels = PHASE_LABEL_TABLE
        .get()
        .and_then(|tbl| tbl.get(phase_id as usize))
        .copied();
    let _zone = pegasus_tracy::Zone::named(labels.map_or("title records a phase", |p| p.1));
    let prev = hle_zones::title_records(labels.map(|p| p.0));
    let ret = orig(phase_obj);
    hle_zones::title_records(prev);
    ret
}

/// Detours render-phase dispatch when built with Tracy profiling enabled.
pub fn render_phases(build_hash: &str, img: TitleImage) {
    let tracy_enabled = pegasus_tracy::ON;
    if !tracy_enabled {
        return;
    }
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.render_phases) else {
        tracing::warn!("title_hooks: no render_phases table for this build");
        return;
    };
    PHASE_ID_OFFSET.store(cfg.id, Ordering::Relaxed);
    let label_pairs = (0u32..256)
        .map(|phase_idx| {
            let gpu_name = match cfg.names.iter().find(|&&(n, _)| n == phase_idx) {
                Some(&(_, label)) => format!("phase {phase_idx}: {label}"),
                None => format!("phase {phase_idx}"),
            };
            let cpu_name = format!("title records {gpu_name}");
            (
                Box::leak(gpu_name.into_boxed_str()) as &'static str,
                Box::leak(cpu_name.into_boxed_str()) as &'static str,
            )
        })
        .collect();
    let _ = PHASE_LABEL_TABLE.set(label_pairs);

    let invoke_fn = cfg.invoke;
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    let hook_res = unsafe {
        img.install_detour(
            &invoke_fn,
            hook_phase_invoke as *const () as usize,
            &PHASE_INVOKE_ORIG,
        )
    };
    let at = invoke_fn.rva;
    if let Err(err) = hook_res {
        tracing::warn!("title_hooks: render_phases detour failed at title+{at:#x}: {err}");
    } else {
        tracing::debug!("title_hooks: detoured frame_render_phase_invoke at title+{at:#x}");
    }
}

// === Pipeline Creation Barrier at Render-Phase Setup ===

static PHASES_CREATE_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_phases_create() -> u64 {
    // SAFETY: Matches 0-arg `frame_render_phases_create`.
    let orig: extern "system" fn() -> u64 = unsafe { PHASES_CREATE_ORIG.load_fn() };
    let ret = orig();
    hle_d3d12x::block_until_built();
    ret
}

/// Ensures host pipeline compilation drains before the world starts rendering.
pub fn render_phases_create(build_hash: &str, img: TitleImage) {
    let Some(func) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.render_phases_create)
    else {
        tracing::warn!("title_hooks: no frame_render_phases_create hook for this build");
        return;
    };
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    let hook_res = unsafe {
        img.install_detour(
            &func,
            hook_phases_create as *const () as usize,
            &PHASES_CREATE_ORIG,
        )
    };
    let at = func.rva;
    if let Err(err) = hook_res {
        tracing::warn!(
            "title_hooks: frame_render_phases_create detour failed at title+{at:#x}: {err}"
        );
    } else {
        tracing::debug!("title_hooks: detoured frame_render_phases_create at title+{at:#x}");
    }
}

// === Reflex Low-Latency Simulation & Render Frame Token Hooks ===

static INGAME_TICK_ORIG: TrampolineSlot = TrampolineSlot::empty();
static POST_TOKEN_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_ingame_tick(state: usize) -> usize {
    // SAFETY: Matches 1-arg `frame_game_state_ingame_tick_q`.
    let orig: extern "system" fn(usize) -> usize = unsafe { INGAME_TICK_ORIG.load_fn() };
    hle_reflex::sim_tick_begin();
    let ret = orig(state);
    hle_reflex::sim_tick_end();
    ret
}

extern "system" fn hook_post_frame_token(token: u64) -> u64 {
    // SAFETY: Matches 1-arg `frame_post_frame_token`.
    let orig: extern "system" fn(u64) -> u64 = unsafe { POST_TOKEN_ORIG.load_fn() };
    hle_reflex::frame_posted(token);
    hle_dlss::on_render_frame();
    refresh_ttdb_budget_on_frame();
    orig(token)
}

/// Detours simulation tick and render-thread frame token posting for Reflex
/// latency pacing and live upscaler reset triggers.
pub fn reflex(build_hash: &str, img: TitleImage) {
    let build_hooks = pegasus_game::hooks::hooks(build_hash);
    let specs = [
        (
            "frame_game_state_ingame_tick_q",
            build_hooks.and_then(|h| h.ingame_tick),
            hook_ingame_tick as *const () as usize,
            &INGAME_TICK_ORIG,
            false,
        ),
        (
            "frame_post_frame_token",
            build_hooks.and_then(|h| h.post_frame_token),
            hook_post_frame_token as *const () as usize,
            &POST_TOKEN_ORIG,
            true,
        ),
    ];
    for (label, maybe_fn, hook_fn, slot, notifies_render) in specs {
        let Some(func) = maybe_fn else {
            tracing::warn!("title_hooks: {label} unavailable for this build");
            continue;
        };
        // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
        let res = unsafe { img.install_detour(&func, hook_fn, slot) };
        match res {
            Ok(()) => {
                tracing::debug!(
                    "title_hooks: detoured {label} at title+{:#x} (Reflex)",
                    func.rva
                );
                if notifies_render {
                    hle_dlss::note_render_hook();
                }
            }
            Err(err) => tracing::warn!(
                "title_hooks: {label} detour failed at title+{:#x}: {err}",
                func.rva
            ),
        }
    }
}

// === Global Descriptor-Table Per-Block Concurrent Bind Serialization ===

#[repr(align(64))]
struct CacheAlignedLock(Mutex<()>);

static GLOBAL_BIND_ORIGS: [TrampolineSlot; 2] = [const { TrampolineSlot::empty() }; 2];
static GLOBAL_WRITTEN_BASE: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_BLOCK_LIMIT: AtomicUsize = AtomicUsize::new(0);
static BLOCK_LOCKS: [CacheAlignedLock; 64] = [const { CacheAlignedLock(Mutex::new(())) }; 64];
static OVERFLOW_BLOCK_LOCK: CacheAlignedLock = CacheAlignedLock(Mutex::new(()));
static FIRST_BIND_TOTAL: AtomicU64 = AtomicU64::new(0);
static FIRST_BIND_CONTENDED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static HELD_BLOCK_MASK: Cell<u64> = const { Cell::new(0) };
    static HELD_OVERFLOW_LOCK: Cell<bool> = const { Cell::new(false) };
}

fn dispatch_global_table_bind<const KIND: usize>(ctx: u64, block_raw: u64) -> u64 {
    // SAFETY: Matches 2-arg `desc_global_table_bind_{gfx,compute}_q`.
    let orig: extern "system" fn(u64, u64) -> u64 = unsafe { GLOBAL_BIND_ORIGS[KIND].load_fn() };
    let blk_idx = (block_raw as u32) as usize;
    let limit = GLOBAL_BLOCK_LIMIT.load(Ordering::Relaxed);
    if blk_idx < limit {
        let flag_addr = GLOBAL_WRITTEN_BASE.load(Ordering::Relaxed) + blk_idx;
        // SAFETY: Title array has one status byte per global descriptor block.
        if (unsafe { TitleImage::read_volatile::<u8>(flag_addr) } & 1) != 0 {
            return orig(ctx, block_raw);
        }
    }

    let (mutex_ref, bit, saved_mask) = if blk_idx < 64 {
        let mask = HELD_BLOCK_MASK.get();
        let bit = 1u64 << blk_idx;
        if (mask & bit) != 0 {
            return orig(ctx, block_raw);
        }
        (&BLOCK_LOCKS[blk_idx].0, bit, mask)
    } else {
        if HELD_OVERFLOW_LOCK.get() {
            return orig(ctx, block_raw);
        }
        (&OVERFLOW_BLOCK_LOCK.0, 0, 0)
    };

    let guard = match mutex_ref.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let waited = FIRST_BIND_CONTENDED.fetch_add(1, Ordering::Relaxed) + 1;
            if waited.count_ones() == 1 {
                tracing::debug!(
                    block = blk_idx,
                    waited,
                    total = FIRST_BIND_TOTAL.load(Ordering::Relaxed) + 1,
                    "title_hooks: contended first bind on global descriptor block"
                );
            }
            mutex_ref.lock().unwrap_or_else(|p| p.into_inner())
        }
    };
    FIRST_BIND_TOTAL.fetch_add(1, Ordering::Relaxed);
    if bit != 0 {
        HELD_BLOCK_MASK.set(saved_mask | bit);
    } else {
        HELD_OVERFLOW_LOCK.set(true);
    }
    let ret = orig(ctx, block_raw);
    if bit != 0 {
        HELD_BLOCK_MASK.set(saved_mask);
    } else {
        HELD_OVERFLOW_LOCK.set(false);
    }
    drop(guard);
    ret
}

extern "system" fn hook_global_bind_gfx(ctx: u64, block: u64) -> u64 {
    dispatch_global_table_bind::<0>(ctx, block)
}
extern "system" fn hook_global_bind_compute(ctx: u64, block: u64) -> u64 {
    dispatch_global_table_bind::<1>(ctx, block)
}

/// Serializes first-in-frame rewrites of shared global descriptor tables per block
/// using 64 cache-line-padded mutexes with zero false sharing.
pub fn global_tables(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.global_tables) else {
        tracing::warn!("title_hooks: no global_tables entry for this build");
        return;
    };
    GLOBAL_WRITTEN_BASE.store(img.rva(cfg.written), Ordering::Relaxed);
    GLOBAL_BLOCK_LIMIT.store(cfg.blocks, Ordering::Relaxed);

    let bind_specs = [
        (
            "desc_global_table_bind_gfx_q",
            hook_global_bind_gfx as *const () as usize,
        ),
        (
            "desc_global_table_bind_compute_q",
            hook_global_bind_compute as *const () as usize,
        ),
    ];
    for (((label, hook_fn), func), slot) in bind_specs
        .into_iter()
        .zip(&cfg.binds)
        .zip(&GLOBAL_BIND_ORIGS)
    {
        // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
        let res = unsafe { img.install_detour(func, hook_fn, slot) };
        match res {
            Ok(()) => tracing::debug!("title_hooks: detoured {label} at title+{:#x}", func.rva),
            Err(err) => tracing::warn!(
                "title_hooks: {label} detour failed at title+{:#x}: {err}",
                func.rva
            ),
        }
    }
}

// === Transient & Persistent Descriptor Table Hooks ===

static TABLE_FILL_ORIGS: [TrampolineSlot; 2] = [const { TrampolineSlot::empty() }; 2];

fn dispatch_table_fill<const KIND: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: Matches 3-arg descriptor-table fill routine.
    let orig: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { TABLE_FILL_ORIGS[KIND].load_fn() };
    let ret = orig(block, layout, table);
    hle_tables::filled(table, layout);
    ret
}

extern "system" fn hook_table_fill_gfx(block: u64, layout: u64, table: u64) -> u64 {
    dispatch_table_fill::<0>(block, layout, table)
}
extern "system" fn hook_table_fill_compute(block: u64, layout: u64, table: u64) -> u64 {
    dispatch_table_fill::<1>(block, layout, table)
}

/// Registers persistent descriptor tables and detours transient table fills.
pub fn descriptor_tables(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.descriptor_tables) else {
        tracing::error!("title_hooks: no descriptor_tables entry for this build");
        return;
    };
    hle_tables::persistent_tables(
        img.rva(cfg.objects),
        cfg.count,
        img.rva(cfg.made),
        cfg.layout_at,
        cfg.table_at,
    );
    let fill_specs = [
        (
            "descriptor_table_fill",
            hook_table_fill_gfx as *const () as usize,
        ),
        (
            "cctx_descriptor_table_fill_impl",
            hook_table_fill_compute as *const () as usize,
        ),
    ];
    for (((label, hook_fn), func), slot) in fill_specs
        .into_iter()
        .zip(&cfg.fills)
        .zip(&TABLE_FILL_ORIGS)
    {
        // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
        let res = unsafe { img.install_detour(func, hook_fn, slot) };
        match res {
            Ok(()) => tracing::debug!("title_hooks: detoured {label} at title+{:#x}", func.rva),
            Err(err) => tracing::error!(
                "title_hooks: {label} detour failed at title+{:#x}: {err}",
                func.rva
            ),
        }
    }
}

// === Streamed Texture Mip-Band Selection Override ===

extern "system" fn hook_stream_band_choice(
    dist_sq: f32,
    thresholds_ptr: *const f32,
    count: u32,
    scale_factor: f32,
) -> u32 {
    let scaled_d2 = dist_sq * scale_factor;
    let bucket = if count == 0 {
        0
    } else {
        // SAFETY: `thresholds_ptr` holds `count` readable floats when `count > 0`.
        let slice = unsafe { std::slice::from_raw_parts(thresholds_ptr, count as usize) };
        slice
            .iter()
            .position(|&th| th > scaled_d2)
            .unwrap_or(count as usize)
    };
    let stock_band = 3u32.saturating_sub(bucket as u32);
    stock_band.saturating_sub(hle_cardmem::mip_drop())
}

/// Replaces `tex_stream_band_from_thresholds` to apply VRAM texture-detail drops.
pub fn stream_band_choice(build_hash: &str, img: TitleImage) {
    let Some(func) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.stream_band) else {
        tracing::warn!("title_hooks: tex_stream_band_from_thresholds unavailable for this build");
        return;
    };
    // SAFETY: Exact build hash; replaces function whole before title threads start.
    let replace_res =
        unsafe { img.install_replace(&func, hook_stream_band_choice as *const () as usize) };
    match replace_res {
        Ok(()) => {
            hle_cardmem::mip_drop_hooked();
            tracing::debug!(
                "title_hooks: replaced tex_stream_band_from_thresholds at title+{:#x}",
                func.rva
            );
        }
        Err(err) => tracing::warn!(
            "title_hooks: tex_stream_band_from_thresholds replace failed at title+{:#x}: {err}",
            func.rva
        ),
    }
}

// === Rain Collision Height-Range Snapshot Hooks ===

static RAIN_PREPARE_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_rain_prepare(phase: usize) -> u64 {
    // SAFETY: Matches 1-arg `pass_rain_collision_render_prepare_q`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { RAIN_PREPARE_ORIG.load_fn() };
    let ret = orig(phase);
    // SAFETY: `phase` is the live rain collision render phase object.
    unsafe { hle_rain::prepared(phase) };
    ret
}

extern "system" fn hook_rain_range_read() -> usize {
    hle_rain::snapshot_base()
}

/// Captures rain collision height range at render prepare and retargets both
/// heightmap-build reads to the snapshotted pair.
pub fn rain_height_range(build_hash: &str, img: TitleImage) {
    let Some(cfg) =
        pegasus_game::hooks::hooks(build_hash).and_then(|h| h.rain_height_range.as_ref())
    else {
        tracing::warn!("title_hooks: no rain_height_range entry for this build");
        return;
    };
    for read_site in &cfg.reads {
        // SAFETY: Image mapped and readable at call site.
        if !unsafe { verify_call_site(img, read_site) } {
            tracing::warn!(
                "title_hooks: rain height-range call-site mismatch at title+{:#x}",
                read_site.rva
            );
            return;
        }
    }
    hle_rain::hooked(cfg);

    let prep = &cfg.prepare;
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    let prep_res = unsafe {
        img.install_detour(
            prep,
            hook_rain_prepare as *const () as usize,
            &RAIN_PREPARE_ORIG,
        )
    };
    if let Err(err) = prep_res {
        let at = prep.rva;
        tracing::warn!("title_hooks: rain prepare detour failed at title+{at:#x}: {err}");
        return;
    }
    tracing::debug!(
        "title_hooks: detoured rain prepare at title+{:#x}",
        prep.rva
    );

    for read_site in &cfg.reads {
        // SAFETY: Direct call sites verified above prior to startup.
        if let Err(err) =
            unsafe { img.install_call_site(read_site, hook_rain_range_read as *const () as usize) }
        {
            let msg = format!(
                "rain height-range call-site patch failed after verification at title+{:#x}: {err}",
                read_site.rva
            );
            panic!("{msg}");
        }
        tracing::debug!(
            "title_hooks: retargeted rain height-range read at title+{:#x}",
            read_site.rva
        );
    }
}

// === Bink Video Plane Writeback Notification & Console `clwb` Elision ===

struct VideoPlaneLayout {
    no_textures_at: usize,
    state_at: usize,
    playing_val: usize,
    set_at: usize,
    sets_at: usize,
    set_stride: usize,
    plane_stride: usize,
    sets_count: usize,
    planes_count: usize,
}

static VIDEO_WB_ORIG: TrampolineSlot = TrampolineSlot::empty();
static VIDEO_LAYOUT: OnceLock<VideoPlaneLayout> = OnceLock::new();

extern "system" fn hook_video_planes_writeback(player: u64, b: u64, c: u64, d: u64) -> u64 {
    let ret = if rage_hooks_on() {
        // Console `tex_bink_writeback_frame_planes` only performs `clwb` loops.
        0
    } else {
        // SAFETY: Matches original 4-register trampoline.
        let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { VIDEO_WB_ORIG.load_fn() };
        orig(player, b, c, d)
    };
    let Some(layout) = VIDEO_LAYOUT.get() else {
        return ret;
    };
    let player_addr = player as usize;
    if player_addr == 0 {
        return ret;
    }

    // SAFETY: Reads verified fields from live Bink player object.
    unsafe {
        if TitleImage::read::<u8>(player_addr + layout.no_textures_at) != 0 {
            hle_texevents::video_skipped(hle_texevents::VideoIdle::NoPlanes);
            return ret;
        }
        if usize::from(TitleImage::read::<u8>(player_addr + layout.state_at)) != layout.playing_val
        {
            hle_texevents::video_skipped(hle_texevents::VideoIdle::Stopped);
            return ret;
        }
        let set_idx = TitleImage::read::<u32>(player_addr + layout.set_at);
        if (set_idx as usize) >= layout.sets_count {
            hle_texevents::video_skipped(hle_texevents::VideoIdle::BadSet);
            return ret;
        }
        let mut active_planes = Vec::with_capacity(layout.planes_count);
        for plane_idx in 0..layout.planes_count {
            let entry = player_addr
                + layout.sets_at
                + layout.set_stride * (set_idx as usize)
                + layout.plane_stride * plane_idx;
            let buf_ptr = TitleImage::read::<u64>(entry);
            let allocated = TitleImage::read::<u32>(entry + 8);
            if allocated != 0 && buf_ptr != 0 {
                active_planes.push((plane_idx as u32, buf_ptr as usize));
            }
        }
        hle_texevents::video_written(
            current_pager_windows(),
            player_addr,
            set_idx,
            &active_planes,
        );
    }
    ret
}

/// Detours `tex_bink_writeback_frame_planes` to push decoded video planes to the
/// host GPU texture layer (and elide console `clwb` cache flushes).
pub fn video_planes(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.video_planes) else {
        tracing::warn!("title_hooks: no video_planes entry for this build");
        return;
    };
    if !pager_windows_ready() {
        tracing::warn!("title_hooks: skipping video_planes because pager windows are not armed");
        return;
    }
    let _ = VIDEO_LAYOUT.set(VideoPlaneLayout {
        no_textures_at: cfg.no_textures_at,
        state_at: cfg.state_at,
        playing_val: usize::from(cfg.playing),
        set_at: cfg.set_at,
        sets_at: cfg.sets_at,
        set_stride: cfg.set_stride,
        plane_stride: cfg.plane_stride,
        sets_count: cfg.sets as usize,
        planes_count: cfg.planes as usize,
    });
    let wb = &cfg.writeback;
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    let hook_res = unsafe {
        img.install_detour(
            wb,
            hook_video_planes_writeback as *const () as usize,
            &VIDEO_WB_ORIG,
        )
    };
    match hook_res {
        Ok(()) => tracing::debug!("title_hooks: detoured video_planes at title+{:#x}", wb.rva),
        Err(err) => tracing::warn!(
            "title_hooks: video_planes detour failed at title+{:#x}: {err}",
            wb.rva
        ),
    }
}
