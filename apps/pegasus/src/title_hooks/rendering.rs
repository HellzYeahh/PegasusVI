//! Render-phase instrumentation, Reflex low-latency markers, global/transient
//! descriptor table synchronization, streaming band overrides, rain collision
//! height ranges, and Bink video plane writeback hooks.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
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

/// Ensures host pipeline compilation drains before the world starts rendering,
/// and applies the byte-verified `water-queue` boot async-compute mask patch.
pub fn render_phases_create(build_hash: &str, img: TitleImage) {
    water_queue(build_hash, img);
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

// === Phase 4A: `water-queue` Boot Async-Compute Particle Pre-Render Patch ===

/// Retail `game_scarlett_master.exe` boot initializer (`0x141CA31F0`, called from
/// `0x1459AE036`) that seeds the two async-compute pass enable bitmasks at
/// `0x1476B8FE0` and `0x1476B8FE4` with `0xDE4F`.
const WATER_QUEUE_INIT_RVA: usize = 0x01CA_31F0;
/// Bit 2 (`0x0004`, checked via `0x1406B6DA0 -> 0x14522DDA0`) governs particle
/// pre-render (`ptx_prerender` at `0x143375C50`) async-compute submission.
const ASYNC_MASK_PARTICLE_PRERENDER_BIT: u32 = 0x0004;
/// Stock retail boot async-compute enable bitmask loaded at `0x141CA31F0`.
const WATER_QUEUE_STOCK_MASK: u32 = 0x0000_DE4F;
/// Exact 18-byte retail body of `0x141CA31F0`:
///   `mov eax, 0xde4f`
///   `mov dword ptr [rip + 0x5a15de5], eax`  ; `0x1476b8fe0`
///   `mov dword ptr [rip + 0x5a15de3], eax`  ; `0x1476b8fe4`
///   `ret`
const WATER_QUEUE_EXPECTED_BYTES: [u8; 18] = [
    0xB8, 0x4F, 0xDE, 0x00, 0x00, 0x89, 0x05, 0xE5, 0x5D, 0xA1, 0x05, 0x89, 0x05, 0xE3, 0x5D, 0xA1,
    0x05, 0xC3,
];

fn parse_water_queue_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

fn water_queue_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_WATER_QUEUE").ok();
        parse_water_queue_env(raw.as_deref())
    })
}

/// Validates all 18 bytes of the retail boot async-compute mask initializer and
/// returns the patched 18-byte replacement with the particle pre-render bit
/// (`0x0004`) cleared (`0xDE4F -> 0xDE4B`). Fails closed (`None`) on any byte
/// mismatch or unexpected length.
fn build_water_queue_patch(observed: &[u8]) -> Option<[u8; 18]> {
    if observed.len() < WATER_QUEUE_EXPECTED_BYTES.len() {
        return None;
    }
    if observed[..WATER_QUEUE_EXPECTED_BYTES.len()] != WATER_QUEUE_EXPECTED_BYTES {
        return None;
    }
    let stock = u32::from_le_bytes([observed[1], observed[2], observed[3], observed[4]]);
    if stock != WATER_QUEUE_STOCK_MASK {
        return None;
    }
    let patched_mask = stock & !ASYNC_MASK_PARTICLE_PRERENDER_BIT;
    let mut replacement = WATER_QUEUE_EXPECTED_BYTES;
    replacement[1..5].copy_from_slice(&patched_mask.to_le_bytes());
    Some(replacement)
}

/// Clears the particle pre-render bit (`0x0004`) in RAGE's boot async-compute
/// bitmask initializer (`title+0x01CA31F0`, fail-closed on any byte mismatch) so
/// tiny particle pre-render runs inline on the direct queue without cross-queue
/// fence bubbles. Opt-out via `PEGASUS_WATER_QUEUE=0`.
pub fn water_queue(build_hash: &str, img: TitleImage) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !water_queue_enabled() {
            tracing::info!("title_hooks: water-queue disabled via PEGASUS_WATER_QUEUE=0");
            return;
        }
        // Only patch builds recognized by our retail hook table.
        if pegasus_game::hooks::hooks(build_hash).is_none() {
            tracing::warn!(
                build_hash,
                "title_hooks: water-queue skipped for unrecognized build hash (fail-closed)"
            );
            return;
        }
        // SAFETY: Mapped retail PE image before title threads start.
        let observed = unsafe { img.code_slice(WATER_QUEUE_INIT_RVA, WATER_QUEUE_EXPECTED_BYTES.len()) };
        let Some(replacement) = build_water_queue_patch(observed) else {
            tracing::warn!(
                rva = format_args!("{WATER_QUEUE_INIT_RVA:#x}"),
                "title_hooks: water-queue byte verification failed; leaving boot async mask untouched (fail-closed)"
            );
            return;
        };
        // SAFETY: Exact 18-byte verification passed; image is idle prior to title boot.
        match unsafe {
            img.install_patch(
                WATER_QUEUE_INIT_RVA,
                &WATER_QUEUE_EXPECTED_BYTES,
                &replacement,
            )
        } {
            Ok(()) => {
                let new_mask = WATER_QUEUE_STOCK_MASK & !ASYNC_MASK_PARTICLE_PRERENDER_BIT;
                tracing::info!(
                    rva = format_args!("{WATER_QUEUE_INIT_RVA:#x}"),
                    old_mask = format_args!("{WATER_QUEUE_STOCK_MASK:#06x}"),
                    new_mask = format_args!("{new_mask:#06x}"),
                    "title_hooks: water-queue cleared particle pre-render async-compute bit (direct queue)"
                );
            }
            Err(err) => {
                tracing::warn!(
                    rva = format_args!("{WATER_QUEUE_INIT_RVA:#x}"),
                    error = %err,
                    "title_hooks: water-queue patch installation failed (fail-closed)"
                );
            }
        }
    });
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
    sync_sr_control_flags();
    sync_gi_probe_latch_on_frame();
    sync_rt_distant_shadows_on_frame();
    sync_live_samplers_on_frame();
    crate::title_hooks::mip_streaming::sync_speed_threshold_on_frame();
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

// === Decoupled Hair Tile Shadows (PS5 Pro / Non-RT Local Shadows) ===

/// Decouples hair tile shadows (`0x1403B10A5`, bit 28 `0x10000000`) from
/// `rt_local_shadows` on the PS5 Pro profile so hair shadows stay enabled
/// without triggering the RT local-shadow pipeline.
///
/// Strict NO-OP on Xbox Series X and Xbox Series S defaults.
pub fn hair_tile_shadows(
    build_hash: &str,
    img: TitleImage,
    console: pegasus_hle::console::Console,
) {
    if console != pegasus_hle::console::Console::Ps5Pro {
        return;
    }
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.hair_tile_shadows) else {
        tracing::warn!("title_hooks: no hair_tile_shadows entry for this build");
        return;
    };
    let patched = cfg.patched();
    // SAFETY: Verified build hash and exact 40-byte gate span before title threads start.
    match unsafe { img.install_patch(cfg.rva, &cfg.orig_bytes, &patched) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{:#x}", cfg.rva),
            "title_hooks: enabled decoupled hair tile shadows for PS5 Pro"
        ),
        Err(err) => tracing::warn!(
            "title_hooks: hair_tile_shadows patch skipped at title+{:#x}: {err}",
            cfg.rva
        ),
    }
}

// === Clean-Room Tree LOD Distance Safety Clamp (`0x140DC5580` / `0x144E67210`) ===

#[derive(Clone, Copy)]
struct TreeLodClampLayout {
    scale_addr: usize,
    mult_addr: usize,
    soa_count_addr: usize,
    soa_far_ptr_addr: usize,
    soa_near_ptr_addr: usize,
    arch_has_imposter_at: usize,
    arch_imposter_slot_at: usize,
    arch_imposter_far_at: usize,
    arch_base_switch_at: usize,
}

static TREE_LOD_LAYOUT: OnceLock<TreeLodClampLayout> = OnceLock::new();
static TREE_LOD_FRAME_UPDATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TREE_LOD_SWITCH_DIST_ORIG: TrampolineSlot = TrampolineSlot::empty();

/// Clamps a single tree archetype's scaled 3D-to-imposter switch distance so
/// `tree_quality = high (1.5x)` / `ultra (2.0x)` never overshoot `far_limit`
/// (`arch->imposter_far_dist`, `+0x30`), while remaining an exact pass-through
/// whenever `scale <= 1.0` (Xbox Series X / Low / Medium).
#[inline]
fn clamp_tree_lod_distance(scaled: f32, base_switch: f32, far_limit: f32, scale: f32) -> f32 {
    if !scale.is_finite() || scale <= 1.0 {
        return scaled;
    }
    if !scaled.is_finite() || scaled <= 0.0 || !far_limit.is_finite() || far_limit <= 0.0 {
        return scaled;
    }
    let ceiling = if base_switch.is_finite() && base_switch > 0.0 {
        far_limit.max(base_switch)
    } else {
        far_limit
    };
    scaled.min(ceiling)
}

/// Keeps the global per-frame `g_tree_scaled_dist_mult` (`0x147676738`) safely
/// bounded against live imposter SoA `(near, far)` pairs so SIMD imposter
/// culling (`0x1455642F0`) never opens a dead-air gap (`imposter_near > imposter_far`).
///
/// Exact NO-OP when `scale <= 1.0` (Xbox Series X / Low / Medium).
fn clamp_tree_lod_multiplier(mult: f32, scale: f32, soa_near: &[f32], soa_far: &[f32]) -> f32 {
    if !scale.is_finite() || scale <= 1.0 || !mult.is_finite() || mult <= 0.0 {
        return mult;
    }
    let base_mult = mult / scale;
    if !base_mult.is_finite() || base_mult <= 0.0 {
        return mult;
    }
    let mut min_ratio = f32::INFINITY;
    for (&near, &far) in soa_near.iter().zip(soa_far.iter()) {
        if near.is_finite() && far.is_finite() && near > 1.0 && far > near {
            let ratio = far / near;
            if ratio < min_ratio {
                min_ratio = ratio;
            }
        }
    }
    if !min_ratio.is_finite() {
        return mult;
    }
    let safe_scale = scale.min(min_ratio).max(1.0);
    base_mult * safe_scale
}

extern "system" fn hook_tree_switch_dist(arch: usize) -> f32 {
    // SAFETY: Matches 1-arg `GetTreeImposterSwitchDist(const TreeArchetype *)`.
    let orig: extern "system" fn(usize) -> f32 = unsafe { TREE_LOD_SWITCH_DIST_ORIG.load_fn() };
    let scaled = orig(arch);
    let Some(&layout) = TREE_LOD_LAYOUT.get() else {
        return scaled;
    };
    // SAFETY: `scale_addr` is verified `.data` `g_tree_lod_scale` (`0x1468BD138`).
    let scale = unsafe { TitleImage::read::<f32>(layout.scale_addr) };
    if !scale.is_finite() || scale <= 1.0 || arch == 0 {
        return scaled;
    }
    // SAFETY: `arch` is a live `TreeArchetype` pointer validated by retail `0x144E671E0`.
    unsafe {
        let slot = TitleImage::read::<i16>(arch + layout.arch_imposter_slot_at);
        let has_imp = TitleImage::read::<u8>(arch + layout.arch_has_imposter_at);
        if slot == -1 || has_imp == 0 {
            return scaled;
        }
        let far_limit = TitleImage::read::<f32>(arch + layout.arch_imposter_far_at);
        let base_switch = TitleImage::read::<f32>(arch + layout.arch_base_switch_at);
        clamp_tree_lod_distance(scaled, base_switch, far_limit, scale)
    }
}

extern "system" fn hook_tree_lod_frame_update() {
    // SAFETY: Matches 0-arg per-frame tree LOD multiplier update (`0x140DC5580`).
    let orig: extern "system" fn() = unsafe { TREE_LOD_FRAME_UPDATE_ORIG.load_fn() };
    orig();
    let Some(&layout) = TREE_LOD_LAYOUT.get() else {
        return;
    };
    // SAFETY: All global RVAs are byte-verified against `game_scarlett_master.exe` at install time.
    unsafe {
        let scale = TitleImage::read::<f32>(layout.scale_addr);
        if !scale.is_finite() || scale <= 1.0 {
            return;
        }
        let mult = TitleImage::read::<f32>(layout.mult_addr);
        let count = TitleImage::read::<u32>(layout.soa_count_addr) as usize;
        let far_ptr = TitleImage::read::<usize>(layout.soa_far_ptr_addr);
        let near_ptr = TitleImage::read::<usize>(layout.soa_near_ptr_addr);
        if count == 0 || count > 262_144 || far_ptr < 0x10000 || near_ptr < 0x10000 {
            return;
        }
        let soa_far = std::slice::from_raw_parts(far_ptr as *const f32, count);
        let soa_near = std::slice::from_raw_parts(near_ptr as *const f32, count);
        let clamped = clamp_tree_lod_multiplier(mult, scale, soa_near, soa_far);
        if clamped.to_bits() != mult.to_bits() {
            TitleImage::write::<f32>(layout.mult_addr, clamped);
        }
    }
}

/// Installs the byte-verified clean-room tree LOD distance safety clamp.
/// Strictly NO-OP at runtime whenever `g_tree_lod_scale <= 1.0` (Series X / Low / Med).
pub fn tree_lod_clamp(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.tree_lod_clamp) else {
        tracing::warn!("title_hooks: no tree_lod_clamp entry for this build");
        return;
    };
    // SAFETY: Verified build hash mapped in `img`; check exact retail anchors before detouring.
    let anchors_ok = unsafe {
        img.code_slice(cfg.scale_mul_verify_rva, cfg.scale_mul_verify_bytes.len())
            == cfg.scale_mul_verify_bytes
            && img.code_slice(cfg.mult_store_verify_rva, cfg.mult_store_verify_bytes.len())
                == cfg.mult_store_verify_bytes
            && img.code_slice(cfg.far_dist_verify_rva, cfg.far_dist_verify_bytes.len())
                == cfg.far_dist_verify_bytes
    };
    if !anchors_ok {
        tracing::warn!("title_hooks: tree_lod_clamp anchor byte mismatch; skipping detours");
        return;
    }
    let _ = TREE_LOD_LAYOUT.set(TreeLodClampLayout {
        scale_addr: img.rva(cfg.tree_lod_scale_rva),
        mult_addr: img.rva(cfg.scaled_dist_mult_rva),
        soa_count_addr: img.rva(cfg.soa_count_rva),
        soa_far_ptr_addr: img.rva(cfg.soa_far_ptr_rva),
        soa_near_ptr_addr: img.rva(cfg.soa_near_ptr_rva),
        arch_has_imposter_at: cfg.arch_has_imposter_at,
        arch_imposter_slot_at: cfg.arch_imposter_slot_at,
        arch_imposter_far_at: cfg.arch_imposter_far_at,
        arch_base_switch_at: cfg.arch_base_switch_at,
    });
    // SAFETY: Exact build hash and verified prologues; title threads have not started yet.
    if let Err(err) = unsafe {
        img.install_detour(
            &cfg.switch_dist_fn,
            hook_tree_switch_dist as *const () as usize,
            &TREE_LOD_SWITCH_DIST_ORIG,
        )
    } {
        tracing::warn!(
            "title_hooks: tree_lod_clamp switch_dist detour failed at title+{:#x}: {err}",
            cfg.switch_dist_fn.rva
        );
        return;
    }
    // SAFETY: Exact build hash and verified prologue; title threads have not started yet.
    if let Err(err) = unsafe {
        img.install_detour(
            &cfg.frame_update,
            hook_tree_lod_frame_update as *const () as usize,
            &TREE_LOD_FRAME_UPDATE_ORIG,
        )
    } {
        tracing::warn!(
            "title_hooks: tree_lod_clamp frame_update detour failed at title+{:#x}: {err}",
            cfg.frame_update.rva
        );
        return;
    }
    tracing::info!(
        frame_update = format_args!("{:#x}", cfg.frame_update.rva),
        switch_dist = format_args!("{:#x}", cfg.switch_dist_fn.rva),
        "title_hooks: installed clean-room tree LOD distance safety clamp"
    );
}

// === Clean-Room `CLodScale::ResetSession` (`0x141DF5040`) User `lod_scale` Persistence ===

static LOD_SCALE_RESET_ORIG: TrampolineSlot = TrampolineSlot::empty();
static LOD_SCALE_GLOBAL_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Returns `true` when `saved` is a valid non-default user `lod_scale` (`0.25..=4.0`, `!= 1.0`)
/// that `CLodScale::ResetSession` (`0x141DF5040`) must preserve across save/session loads.
/// Strictly `false` for stock `1.0`, zero, negative, or non-finite values.
#[inline]
fn should_restore_lod_scale(saved: f32) -> bool {
    saved.is_finite() && (0.25..=4.0).contains(&saved) && (saved - 1.0).abs() > 1e-6
}

extern "system" fn hook_lod_scale_reset_session() {
    let addr = LOD_SCALE_GLOBAL_ADDR.load(Ordering::Acquire);
    let saved = if addr != 0 {
        // SAFETY: Verified `0x14A15E200` (`CLodScale` lane 0) global in mapped title `.bss`.
        unsafe { TitleImage::read_volatile::<f32>(addr) }
    } else {
        1.0
    };
    // SAFETY: Matches verified 0-arg `CLodScale::ResetSession()` (`0x141DF5040`) ABI.
    let orig: extern "system" fn() = unsafe { LOD_SCALE_RESET_ORIG.load_fn() };
    orig();
    if addr != 0 && should_restore_lod_scale(saved) {
        // SAFETY: Restores user `lod_scale` written by `settings_apply` (`0x142243612`)
        // across save/session loads without disturbing the remaining reset state.
        unsafe { TitleImage::write_volatile::<f32>(addr, saved) };
    }
}

/// Installs the byte-verified `CLodScale::ResetSession` (`0x141DF5040`) detour so user
/// `lod_scale` (e.g. `2.0x`) survives save/session loads instead of being silently reset to
/// `1.0`. Strict NO-OP on Xbox Series X stock `lod_scale = 1.0`.
pub fn lod_scale_persist(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.lod_scale_persist) else {
        tracing::warn!("title_hooks: no lod_scale_persist entry for this build");
        return;
    };
    // SAFETY: Verified build hash mapped in `img`; byte-check store anchor before patching.
    let anchor_ok = unsafe {
        img.code_slice(cfg.store_verify_rva, cfg.store_verify_bytes.len()) == cfg.store_verify_bytes
    };
    if !anchor_ok {
        tracing::warn!("title_hooks: lod_scale_persist anchor byte mismatch; skipping detour");
        return;
    }
    LOD_SCALE_GLOBAL_ADDR.store(img.rva(cfg.lod_scale_rva), Ordering::Release);
    // SAFETY: Exact build hash and verified 13B RIP-relocated prologue; title threads idle.
    if let Err(err) = unsafe {
        img.install_detour(
            &cfg.reset_session,
            hook_lod_scale_reset_session as *const () as usize,
            &LOD_SCALE_RESET_ORIG,
        )
    } {
        LOD_SCALE_GLOBAL_ADDR.store(0, Ordering::Release);
        tracing::warn!(
            "title_hooks: CLodScale::ResetSession detour failed at title+{:#x}: {err}",
            cfg.reset_session.rva
        );
        return;
    }
    tracing::info!(
        reset_session = format_args!("{:#x}", cfg.reset_session.rva),
        lod_scale_global = format_args!("{:#x}", cfg.lod_scale_rva),
        "title_hooks: installed clean-room CLodScale::ResetSession user lod_scale persistence"
    );
}

// === Clean-Room High-Res CSM (`2048 / 3072 / 4096`) & PSSM Cascade Split Lambda ===

static CSM_GET_RES_ORIG: TrampolineSlot = TrampolineSlot::empty();
static PSSM_SPLIT_ORIG: TrampolineSlot = TrampolineSlot::empty();

/// Resolves overridden CSM atlas dimensions `[W, 4*W]` when `override_res` is active
/// (`2048`, `3072`, or `4096`), or `None` for pure Xbox Series X `Stock` passthrough.
///
/// Honors RAGE's `use_low_res` halving contract (`0x141CE8BD3..0x141CE8BEA`, floored at
/// `1024` when `rt_dir_shadows` is active) so the fallback low-res atlas (`0x1484DCBF8`,
/// allocated at `0x140CC39E2`) stays half-width (`2048x8192` at `4096`) instead of
/// wasting 192 MB VRAM on a duplicate unused `4096x16384` D32 target.
#[inline]
fn resolve_csm_dimensions(
    override_res: u32,
    use_low_res: bool,
    rt_dir_shadows: bool,
) -> Option<[u32; 2]> {
    match override_res {
        2048 | 3072 | 4096 => {
            let mut w = override_res;
            if use_low_res {
                w >>= 1;
                if rt_dir_shadows && w < 1024 {
                    w = 1024;
                }
            }
            Some([w, w * 4])
        }
        _ => None,
    }
}

/// Computes exact retail `out_levels` matching `CSM_GetRes` (`0x141CE8BF2..0x141CE8C13`) and
/// `0x14328F680(width) = min(7, ceil(log2(width / 8) - log2(6)))`.
#[inline]
fn resolve_csm_mip_levels(width: u32, use_low_res: bool) -> u32 {
    if !use_low_res && width >= 2048 {
        return 7;
    }
    let ratio = (width >> 3).max(1) as f64 / 6.0;
    let levels = ratio.log2().ceil() as i32;
    levels.clamp(1, 7) as u32
}

/// Computes the exact retail PSSM cascade 0 split distance `lerp(d_lin, d_log, lambda)`
/// for near/far planes `(z_near, z_far)` and `cascade_count = 4`.
#[cfg(test)]
fn compute_pssm_split_c0(z_near: f32, z_far: f32, lambda: f32) -> f32 {
    let frac = 0.25_f32;
    let d_lin = z_near + (z_far - z_near) * frac;
    let d_log = z_near * (z_far / z_near).powf(frac);
    d_lin + (d_log - d_lin) * lambda
}

extern "system" fn hook_csm_get_res(
    out_wh: *mut [u32; 2],
    quality: i32,
    rt_dir_shadows: i32,
    use_low_res: u8,
    out_levels: *mut u32,
) {
    // SAFETY: Matches verified 5-arg `CSM_GetRes` (`0x141CE8BB0`) ABI.
    let orig: extern "system" fn(*mut [u32; 2], i32, i32, u8, *mut u32) =
        unsafe { CSM_GET_RES_ORIG.load_fn() };
    orig(out_wh, quality, rt_dir_shadows, use_low_res, out_levels);

    let override_res = pegasus_hle::settings::csm_resolution_override();
    let low_res = use_low_res != 0;
    let Some(dims) = resolve_csm_dimensions(override_res, low_res, rt_dir_shadows != 0) else {
        return;
    };
    if !out_wh.is_null() {
        // SAFETY: `out_wh` is the caller-provided `[u32; 2]` output pointer filled by `orig`.
        unsafe { out_wh.write(dims) };
    }
    if !out_levels.is_null() {
        // SAFETY: `out_levels` is optional caller output matching `0x141CE8BF2..0x141CE8C13`.
        unsafe { out_levels.write(resolve_csm_mip_levels(dims[0], low_res)) };
    }
}

extern "system" fn hook_pssm_split_lambda(lambda: f32) {
    // SAFETY: Matches verified 1-arg `ApplyPssmSplitLambda(f32)` (`0x140CC1690`) ABI.
    let orig: extern "system" fn(f32) = unsafe { PSSM_SPLIT_ORIG.load_fn() };
    let effective = pegasus_hle::settings::csm_cascade_lambda_override().unwrap_or(lambda);
    orig(effective);
}

/// Installs byte-verified clean-room High-Res CSM (`CSM_GetRes`) and PSSM cascade
/// split lambda (`ApplyPssmSplitLambda`) detours. Both hooks remain exact pass-throughs
/// on Xbox Series X `Stock` defaults.
pub fn csm_quality(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.csm_quality) else {
        tracing::warn!("title_hooks: no csm_quality entry for this build");
        return;
    };
    // SAFETY: Verified build hash mapped in `img`; byte-check all 4 anchors before patching.
    let anchors_ok = unsafe {
        img.code_slice(cfg.halving_verify_rva, cfg.halving_verify_bytes.len())
            == cfg.halving_verify_bytes
            && img.code_slice(cfg.res_lut_rva, cfg.res_lut_expected_bytes.len())
                == cfg.res_lut_expected_bytes
            && img.code_slice(cfg.texel_scale_call_rva, cfg.texel_scale_call_bytes.len())
                == cfg.texel_scale_call_bytes
            && img.code_slice(cfg.pssm_call_verify_rva, cfg.pssm_call_verify_bytes.len())
                == cfg.pssm_call_verify_bytes
    };
    if !anchors_ok {
        tracing::warn!("title_hooks: csm_quality anchor byte mismatch; skipping detours");
        return;
    }

    // SAFETY: Exact build hash and verified prologues; title threads have not started yet.
    if let Err(err) = unsafe {
        img.install_detour(
            &cfg.get_res_fn,
            hook_csm_get_res as *const () as usize,
            &CSM_GET_RES_ORIG,
        )
    } {
        tracing::warn!(
            "title_hooks: CSM_GetRes detour failed at title+{:#x}: {err}",
            cfg.get_res_fn.rva
        );
        return;
    }
    // SAFETY: Exact build hash and verified prologue; title threads have not started yet.
    if let Err(err) = unsafe {
        img.install_detour(
            &cfg.pssm_split_fn,
            hook_pssm_split_lambda as *const () as usize,
            &PSSM_SPLIT_ORIG,
        )
    } {
        tracing::warn!(
            "title_hooks: ApplyPssmSplitLambda detour failed at title+{:#x}: {err}",
            cfg.pssm_split_fn.rva
        );
        return;
    }

    tracing::info!(
        csm_get_res = format_args!("{:#x}", cfg.get_res_fn.rva),
        pssm_split = format_args!("{:#x}", cfg.pssm_split_fn.rva),
        "title_hooks: installed clean-room High-Res CSM & PSSM lambda detours"
    );
}

// === Clean-Room 7-Part `GI Ultra` Fix & Specular-Reflection Denoiser Control ===

const GI_Q3_DEGENERATE_BLOCK_OFF: usize = 0x60;
const GI_Q3_DEGENERATE_BLOCK_LEN: usize = 0x50; // 5 float4s (`+0x60..+0xAF`)
const GI_Q3_TILE_SIZE_OFF: usize = 0xF0;
const GI_PROBE_INDEX_U16_LIMIT: u64 = 65_536;
const GI_PROBE_SPACING_STOCK_Q3: u32 = 8;
const GI_PROBE_SPACING_SAFE_4K: u32 = 16;
const GI_PROBE_CLAMP_STOCK: u32 = 32;

struct GiSrControlLayout {
    q3_probe_spacing_addr: usize,
    gi_probe_base_spacing_addr: Option<usize>,
    gi_probe_clamp_addr: usize,
    get_render_width_addr: usize,
    get_render_height_addr: usize,
    sr_upscale_addr: usize,
    sr_frame_stats_addr: usize,
    sr_temporal_enable_addr: usize,
    sr_tile_list2_buf_addr: usize,
    sr_tile_list1_buf_addr: usize,
    sr_tile_list2_view_addr: usize,
    sr_tile_list1_view_addr: usize,
    destroy_slot_arrays: Vec<(usize, usize)>,
}

static GI_SR_LAYOUT: OnceLock<GiSrControlLayout> = OnceLock::new();
static GI_CREATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SR_CREATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SR_DESTROY_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SR_UPSCALE_UPDATE_ORIG: TrampolineSlot = TrampolineSlot::empty();

static GI_Q3_ACTIVE: AtomicBool = AtomicBool::new(false);
static GI_Q3_SAFE_SPACING: AtomicU32 = AtomicU32::new(GI_PROBE_SPACING_STOCK_Q3);
static SR_UPSCALE_BASELINE: AtomicU8 = AtomicU8::new(1);
static SR_TEMPORAL_BASELINE: AtomicU8 = AtomicU8::new(1);
static SR_FRAME_STATS_BASELINE: AtomicU8 = AtomicU8::new(1);
static SR_BASELINE_CAPTURED: AtomicBool = AtomicBool::new(false);
static SR_FORCING_Q3_UPSCALE_OFF: AtomicBool = AtomicBool::new(false);
static SR_FORCING_BEER_RR_SUPPRESS: AtomicBool = AtomicBool::new(false);

/// Chooses the safe GI Ultra Q3 probe spacing (`8 px` native up to 1440p/1600p;
/// steps dynamically to `16 px` whenever `ceil(W/8) * ceil(H/8) > 65_536` so 4K
/// `3840x2160` and ultrawide `3440x1440` never wrap 16-bit screen-probe indices).
#[inline]
fn select_gi_q3_probe_spacing(render_w: u32, render_h: u32) -> u32 {
    if render_w == 0 || render_h == 0 {
        return GI_PROBE_SPACING_STOCK_Q3;
    }
    let cols = u64::from(render_w.div_ceil(GI_PROBE_SPACING_STOCK_Q3));
    let rows = u64::from(render_h.div_ceil(GI_PROBE_SPACING_STOCK_Q3));
    if cols.saturating_mul(rows) > GI_PROBE_INDEX_U16_LIMIT {
        GI_PROBE_SPACING_SAFE_4K
    } else {
        GI_PROBE_SPACING_STOCK_Q3
    }
}

/// Clears any tile-list 2 slot (`E640`/`E660`) still aliased to its corresponding
/// tile-list 1 slot (`E680`/`E6A0`) so a live `GI Ultra -> High/Med/Low` downgrade
/// allocates independent tile-list 2 resources instead of rendering blocky reflections.
fn unalias_tile_list2_slots(list2: &mut [usize; 4], list1: &[usize; 4]) -> usize {
    let mut cleared = 0usize;
    for (dst, &src) in list2.iter_mut().zip(list1.iter()) {
        if *dst != 0 && *dst == src {
            *dst = 0;
            cleared += 1;
        }
    }
    cleared
}

/// Computes desired `(sr_upscale, sr_temporal_enable, sr_frame_stats)` byte flag values
/// from retail baselines, Q3 GI Ultra state, and active Beer RR Raw Reflections state.
#[inline]
fn compute_sr_flag_state(
    gi_q3_active: bool,
    beer_rr_active: bool,
    base_upscale: u8,
    base_temporal: u8,
    base_frame_stats: u8,
) -> (u8, u8, u8) {
    let upscale = if gi_q3_active { 0 } else { base_upscale };
    let temporal = if beer_rr_active { 0 } else { base_temporal };
    let frame_stats = if beer_rr_active { 0 } else { base_frame_stats };
    (upscale, temporal, frame_stats)
}

/// Synchronizes retail `.data` `SR_UPSCALE` (`0x146B4DF58`), `SR_TEMPORAL_ENABLE`
/// (`0x146B4DF28`), and `SR_FRAME_STATS_ENABLE` (`0x146B4DF5A`) safely without
/// touching title memory on pure Xbox Series X defaults (neither Q3 nor Beer RR active).
fn sync_sr_control_flags() {
    let Some(layout) = GI_SR_LAYOUT.get() else {
        return;
    };
    let q3_on = GI_Q3_ACTIVE.load(Ordering::Acquire);
    let beer_on = pegasus_gpu::rr::raw_reflections_active();
    let need_q3_restore = !q3_on && SR_FORCING_Q3_UPSCALE_OFF.load(Ordering::Acquire);
    let need_beer_restore = !beer_on && SR_FORCING_BEER_RR_SUPPRESS.load(Ordering::Acquire);

    if !q3_on && !beer_on && !need_q3_restore && !need_beer_restore {
        return;
    }

    // SAFETY: Verified `.data` byte flags mapped in retail `game_scarlett_master.exe`.
    unsafe {
        if !SR_BASELINE_CAPTURED.swap(true, Ordering::AcqRel) {
            SR_UPSCALE_BASELINE.store(
                TitleImage::read_volatile::<u8>(layout.sr_upscale_addr),
                Ordering::Release,
            );
            SR_TEMPORAL_BASELINE.store(
                TitleImage::read_volatile::<u8>(layout.sr_temporal_enable_addr),
                Ordering::Release,
            );
            SR_FRAME_STATS_BASELINE.store(
                TitleImage::read_volatile::<u8>(layout.sr_frame_stats_addr),
                Ordering::Release,
            );
        }
        let (want_up, want_temp, want_stats) = compute_sr_flag_state(
            q3_on,
            beer_on,
            SR_UPSCALE_BASELINE.load(Ordering::Acquire),
            SR_TEMPORAL_BASELINE.load(Ordering::Acquire),
            SR_FRAME_STATS_BASELINE.load(Ordering::Acquire),
        );
        if q3_on || need_q3_restore {
            (layout.sr_upscale_addr as *mut u8).write_volatile(want_up);
            SR_FORCING_Q3_UPSCALE_OFF.store(q3_on, Ordering::Release);
        }
        if beer_on || need_beer_restore {
            (layout.sr_temporal_enable_addr as *mut u8).write_volatile(want_temp);
            (layout.sr_frame_stats_addr as *mut u8).write_volatile(want_stats);
            SR_FORCING_BEER_RR_SUPPRESS.store(beer_on, Ordering::Release);
        }
    }
}

/// Deduplicates aliased non-zero pointers across a collection of global pointer slices,
/// zeroing out every second or later appearance while preserving the first occurrence so
/// each live object is freed exactly once (zero double-frees, zero leaks).
fn deduplicate_sr_pointer_slots(slot_slices: &mut [&mut [usize]]) -> usize {
    let mut seen: Vec<usize> = Vec::with_capacity(128);
    let mut cleared = 0usize;
    for slice in slot_slices.iter_mut() {
        for slot in slice.iter_mut() {
            let ptr = *slot;
            if ptr == 0 {
                continue;
            }
            if seen.contains(&ptr) {
                *slot = 0;
                cleared += 1;
            } else {
                seen.push(ptr);
            }
        }
    }
    cleared
}

/// Computes the steady GI Ultra probe spacing latch target (`Some(spacing)`) when
/// `gi_probe_latch = on` and GI Ultra (`Q3`) is active, or `None` (strict NO-OP) otherwise.
#[inline]
fn desired_gi_probe_latch_spacing(
    latch_enabled: bool,
    gi_q3_active: bool,
    safe_spacing: u32,
) -> Option<u32> {
    if !latch_enabled || !gi_q3_active {
        return None;
    }
    match safe_spacing {
        GI_PROBE_SPACING_STOCK_Q3 | GI_PROBE_SPACING_SAFE_4K => Some(safe_spacing),
        _ => Some(GI_PROBE_SPACING_STOCK_Q3),
    }
}

/// Latches retail `g_gi_probe_base_spacing` (`0x146B4DC84`) and `g_gi_probe_clamp`
/// (`0x146B4DC88`) steady against dynamic probe-spacing drift while `gi_probe_latch = on`
/// and `GI Ultra` (`Q3`) is active. Strict zero-write NO-OP when off or GI < Ultra.
fn sync_gi_probe_latch_on_frame() {
    let Some(target) = desired_gi_probe_latch_spacing(
        pegasus_hle::settings::gi_probe_latch_enabled(),
        GI_Q3_ACTIVE.load(Ordering::Acquire),
        GI_Q3_SAFE_SPACING.load(Ordering::Acquire),
    ) else {
        return;
    };
    let Some(layout) = GI_SR_LAYOUT.get() else {
        return;
    };
    let Some(base_addr) = layout.gi_probe_base_spacing_addr else {
        return;
    };
    // SAFETY: Both `0x146B4DC84` and `0x146B4DC88` are verified `.data` `u32` globals.
    unsafe {
        if TitleImage::read_volatile::<u32>(base_addr) != target {
            (base_addr as *mut u32).write_volatile(target);
        }
        if TitleImage::read_volatile::<u32>(layout.gi_probe_clamp_addr) != target {
            (layout.gi_probe_clamp_addr as *mut u32).write_volatile(target);
        }
    }
}

extern "system" fn hook_gi_create(ctx: usize) -> u64 {
    let mut created_q3 = false;
    if let Some(layout) = GI_SR_LAYOUT.get() {
        // Fix 6: Restore retail probe clamp `32` prior to `GI_CREATE` so live
        // `Ultra -> High/Med/Low` downgrades never stay latched at `min(8, 32) = 8`.
        // SAFETY: Verified `.data` u32 global (`0x146B4DC88`) mapped in title image.
        unsafe {
            (layout.gi_probe_clamp_addr as *mut u32).write_volatile(GI_PROBE_CLAMP_STOCK);
        }

        if ctx >= 0x10000 {
            // SAFETY: Retail `GI_CREATE` reads `*(u32*)(rcx + 0x58)` and queries render dims
            // via `get_render_width(ctx)` (`0x1407B4DC0`) and `get_render_height(ctx)` (`0x1407B4D80`).
            let gi_tier = unsafe { TitleImage::read::<u32>(ctx + 0x58) };
            if gi_tier >= 3 {
                created_q3 = true;
                // SAFETY: Both verified title getters take 1-arg `ctx` and return `u32`.
                let (render_w, render_h) = unsafe {
                    let get_w = std::mem::transmute::<usize, extern "system" fn(usize) -> u32>(
                        layout.get_render_width_addr,
                    );
                    let get_h = std::mem::transmute::<usize, extern "system" fn(usize) -> u32>(
                        layout.get_render_height_addr,
                    );
                    (get_w(ctx), get_h(ctx))
                };
                let spacing = select_gi_q3_probe_spacing(render_w, render_h);
                GI_Q3_SAFE_SPACING.store(spacing, Ordering::Release);
                // SAFETY: Verified `.data` Q3 `probe_spacing` (`0x146B4DA60`).
                unsafe {
                    let prev = TitleImage::read_volatile::<u32>(layout.q3_probe_spacing_addr);
                    if prev != spacing {
                        (layout.q3_probe_spacing_addr as *mut u32).write_volatile(spacing);
                        tracing::info!(
                            render_w,
                            render_h,
                            prev_spacing = prev,
                            spacing,
                            "title_hooks: adjusted GI Ultra Q3 probe spacing for 16-bit probe index safety"
                        );
                    }
                }
            }
        }
    }
    // SAFETY: Matches verified 1-arg `GI_CREATE(ctx)` (`0x141EE7BC0`).
    let orig: extern "system" fn(usize) -> u64 = unsafe { GI_CREATE_ORIG.load_fn() };
    let ret = orig(ctx);
    if created_q3 {
        sync_gi_probe_latch_on_frame();
    }
    ret
}

extern "system" fn hook_sr_create(ctx: usize) -> u64 {
    if ctx >= 0x10000 {
        // SAFETY: Retail `SR_CREATE` reads `*(u32*)(rcx + 0x58)` as `global_illumination_quality`.
        let gi_tier = unsafe { TitleImage::read::<u32>(ctx + 0x58) };
        let q3 = gi_tier >= 3;
        let prev = GI_Q3_ACTIVE.swap(q3, Ordering::AcqRel);
        if q3 != prev {
            tracing::info!(
                gi_tier,
                q3_active = q3,
                "title_hooks: GI Ultra Q3 SR_CREATE state updated"
            );
        }
        // Fix 7: On live downgrade (`gi_tier < 3`), un-alias tile-list 2 slots (`E640`/`E660`)
        // that still mirror tile-list 1 (`E680`/`E6A0`) so `SR_CREATE` allocates independent
        // tile-list 2 resources and prevents blocky reflection corruption.
        if !q3 && let Some(layout) = GI_SR_LAYOUT.get() {
            // SAFETY: Verified 4-qword `.bss` global slot tables accessed exclusively during `SR_CREATE`.
            let cleared = unsafe {
                let list2_buf = &mut *(layout.sr_tile_list2_buf_addr as *mut [usize; 4]);
                let list1_buf = &*(layout.sr_tile_list1_buf_addr as *const [usize; 4]);
                let list2_view = &mut *(layout.sr_tile_list2_view_addr as *mut [usize; 4]);
                let list1_view = &*(layout.sr_tile_list1_view_addr as *const [usize; 4]);
                unalias_tile_list2_slots(list2_buf, list1_buf)
                    + unalias_tile_list2_slots(list2_view, list1_view)
            };
            if cleared > 0 {
                tracing::info!(
                    gi_tier,
                    cleared_slots = cleared,
                    "title_hooks: un-aliased SR tile-list 2 slots on live GI downgrade"
                );
            }
        }
    }
    // SAFETY: Matches verified 1-arg `SR_CREATE(ctx)` (`0x141EEA9E0`).
    let orig: extern "system" fn(usize) -> u64 = unsafe { SR_CREATE_ORIG.load_fn() };
    let ret = orig(ctx);
    sync_sr_control_flags();
    ret
}

extern "system" fn hook_sr_upscale_update(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: Matches verified `SR_UPSCALE_UPDATE` (`0x1415EB440`).
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { SR_UPSCALE_UPDATE_ORIG.load_fn() };
    let ret = orig(a, b, c, d);
    sync_sr_control_flags();
    ret
}

extern "system" fn hook_sr_destroy() {
    if let Some(layout) = GI_SR_LAYOUT.get() {
        // SAFETY: All `(addr, count)` spans are verified `.bss` global pointer arrays
        // freed sequentially by `SR_DESTROY` (`0x14358D170`) under exclusive teardown.
        let cleared = unsafe {
            let mut slices: Vec<&mut [usize]> = layout
                .destroy_slot_arrays
                .iter()
                .map(|&(addr, len)| std::slice::from_raw_parts_mut(addr as *mut usize, len))
                .collect();
            deduplicate_sr_pointer_slots(&mut slices)
        };
        if cleared > 0 {
            tracing::info!(
                cleared_aliases = cleared,
                "title_hooks: SR_DESTROY deduplicated aliased Q3 resource/view pointers"
            );
        }
    }
    // SAFETY: Matches verified 0-arg `SR_DESTROY` (`0x14358D170`).
    let orig: extern "system" fn() = unsafe { SR_DESTROY_ORIG.load_fn() };
    orig();
}

/// Installs the byte-verified 7-part clean-room `GI Ultra` (`global_illumination_quality = 3`)
/// runtime fixes (Q3 `.data` NaN/tile patch, `SR_UPSCALE` full-res bypass, `SR_DESTROY`
/// alias-safe pointer dedup, 4K/ultrawide 16-bit probe-index overflow step, live downgrade
/// probe-clamp restore, live downgrade tile-list 2 un-aliasing) and Beer RR SR denoiser control.
pub fn gi_ultra_and_sr_control(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.gi_ultra_fix) else {
        tracing::warn!("title_hooks: no gi_ultra_fix entry for this build");
        return;
    };

    // Verify all code & .data anchors before patching a single byte.
    // SAFETY: Mapped retail title PE image before title threads start.
    let (anchors_ok, q2_clean_vec, q3_orig_vec) = unsafe {
        let up_ok = img.code_slice(
            cfg.sr_upscale_get_verify_rva,
            cfg.sr_upscale_get_verify_bytes.len(),
        ) == cfg.sr_upscale_get_verify_bytes;
        let alias_branch_ok = img.code_slice(
            cfg.sr_tile_list2_alias_verify_rva,
            cfg.sr_tile_list2_alias_verify_bytes.len(),
        ) == cfg.sr_tile_list2_alias_verify_bytes;
        let alias_ok = img.code_slice(
            cfg.sr_alias_copy_verify_rva,
            cfg.sr_alias_copy_verify_bytes.len(),
        ) == cfg.sr_alias_copy_verify_bytes;
        let flags_ok = img.code_slice(
            cfg.sr_create_flags_verify_rva,
            cfg.sr_create_flags_verify_bytes.len(),
        ) == cfg.sr_create_flags_verify_bytes;
        let clamp_load_ok = img.code_slice(
            cfg.gi_probe_clamp_load_verify_rva,
            cfg.gi_probe_clamp_load_verify_bytes.len(),
        ) == cfg.gi_probe_clamp_load_verify_bytes;
        let clamp_cmov_ok = img.code_slice(
            cfg.gi_probe_clamp_cmov_verify_rva,
            cfg.gi_probe_clamp_cmov_verify_bytes.len(),
        ) == cfg.gi_probe_clamp_cmov_verify_bytes;
        let clamp_store_ok = img.code_slice(
            cfg.gi_probe_clamp_store_verify_rva,
            cfg.gi_probe_clamp_store_verify_bytes.len(),
        ) == cfg.gi_probe_clamp_store_verify_bytes;

        let q3_vec = img.code_slice(
            cfg.q3_config_rva + GI_Q3_DEGENERATE_BLOCK_OFF,
            GI_Q3_DEGENERATE_BLOCK_LEN,
        );
        let q2_vec = img.code_slice(
            cfg.q2_config_rva + GI_Q3_DEGENERATE_BLOCK_OFF,
            GI_Q3_DEGENERATE_BLOCK_LEN,
        );
        let q3_all_ones = q3_vec
            .chunks_exact(4)
            .all(|c| c == 1.0_f32.to_le_bytes().as_slice());
        let q3_spacing_8 =
            img.code_slice(cfg.q3_config_rva, 4) == GI_PROBE_SPACING_STOCK_Q3.to_le_bytes();
        let clamp_stock_32 =
            img.code_slice(cfg.gi_probe_clamp_rva, 4) == GI_PROBE_CLAMP_STOCK.to_le_bytes();
        let q3_tile_32 = img.code_slice(cfg.q3_config_rva + GI_Q3_TILE_SIZE_OFF, 4)
            == 32_u32.to_le_bytes().as_slice();
        let q2_tile_16 = img.code_slice(cfg.q2_config_rva + GI_Q3_TILE_SIZE_OFF, 4)
            == 16_u32.to_le_bytes().as_slice();

        let mut q2_copy = [0u8; GI_Q3_DEGENERATE_BLOCK_LEN];
        q2_copy.copy_from_slice(q2_vec);
        let mut q3_copy = [0u8; GI_Q3_DEGENERATE_BLOCK_LEN];
        q3_copy.copy_from_slice(q3_vec);
        (
            up_ok
                && alias_branch_ok
                && alias_ok
                && flags_ok
                && clamp_load_ok
                && clamp_cmov_ok
                && clamp_store_ok
                && q3_all_ones
                && q3_spacing_8
                && clamp_stock_32
                && q3_tile_32
                && q2_tile_16,
            q2_copy,
            q3_copy,
        )
    };
    if !anchors_ok {
        tracing::warn!("title_hooks: gi_ultra_fix anchor/data verification failed; skipping");
        return;
    }

    // Part 1: Patch retail Q3 `.data` config block (`+0x60..+0xAF` NaN blowout vectors & `+0xF0` 32 -> 16).
    // SAFETY: Verified exact Q3 `.data` offsets and expected original bytes before title start.
    if let Err(err) = unsafe {
        img.install_patch(
            cfg.q3_config_rva + GI_Q3_DEGENERATE_BLOCK_OFF,
            &q3_orig_vec,
            &q2_clean_vec,
        )
    } {
        tracing::warn!("title_hooks: GI Ultra Q3 +0x60..+0xAF patch failed: {err}");
        return;
    }
    // SAFETY: Verified exact Q3 `.data` `+0xF0` = `32u32` -> `16u32`.
    if let Err(err) = unsafe {
        img.install_patch(
            cfg.q3_config_rva + GI_Q3_TILE_SIZE_OFF,
            &32_u32.to_le_bytes(),
            &16_u32.to_le_bytes(),
        )
    } {
        tracing::warn!("title_hooks: GI Ultra Q3 +0xF0 tile patch failed: {err}");
        return;
    }

    let gi_probe_base_spacing_addr = pegasus_game::hooks::hooks(build_hash)
        .and_then(|h| h.gi_probe_latch)
        .and_then(|latch| {
            // SAFETY: Mapped retail title PE image before title threads start.
            let ok = unsafe {
                img.code_slice(
                    latch.base_store_verify_rva,
                    latch.base_store_verify_bytes.len(),
                ) == latch.base_store_verify_bytes
                    && img.code_slice(latch.is_hires_verify_rva, latch.is_hires_verify_bytes.len())
                        == latch.is_hires_verify_bytes
                    && img.code_slice(latch.cb_read_verify_rva, latch.cb_read_verify_bytes.len())
                        == latch.cb_read_verify_bytes
            };
            if ok {
                tracing::info!(
                    base_spacing = format_args!("{:#x}", latch.probe_base_spacing_rva),
                    clamp = format_args!("{:#x}", latch.probe_clamp_rva),
                    "title_hooks: verified GI Ultra probe spacing latch anchors"
                );
                Some(img.rva(latch.probe_base_spacing_rva))
            } else {
                tracing::warn!(
                    "title_hooks: gi_probe_latch anchor byte mismatch; steady probe latch disabled"
                );
                None
            }
        });

    let destroy_slot_arrays: Vec<(usize, usize)> = cfg
        .sr_destroy_slot_arrays
        .iter()
        .map(|&(rva, count)| (img.rva(rva), count))
        .collect();
    let _ = GI_SR_LAYOUT.set(GiSrControlLayout {
        q3_probe_spacing_addr: img.rva(cfg.q3_config_rva),
        gi_probe_base_spacing_addr,
        gi_probe_clamp_addr: img.rva(cfg.gi_probe_clamp_rva),
        get_render_width_addr: img.rva(cfg.get_render_width_rva),
        get_render_height_addr: img.rva(cfg.get_render_height_rva),
        sr_upscale_addr: img.rva(cfg.sr_upscale_rva),
        sr_frame_stats_addr: img.rva(cfg.sr_upscale_rva + 2),
        sr_temporal_enable_addr: img.rva(cfg.sr_temporal_enable_rva),
        sr_tile_list2_buf_addr: img.rva(cfg.sr_tile_list2_buf_rva),
        sr_tile_list1_buf_addr: img.rva(cfg.sr_tile_list1_buf_rva),
        sr_tile_list2_view_addr: img.rva(cfg.sr_tile_list2_view_rva),
        sr_tile_list1_view_addr: img.rva(cfg.sr_tile_list1_view_rva),
        destroy_slot_arrays,
    });

    // Parts 2..7: Install `GI_CREATE`, `SR_CREATE`, `SR_UPSCALE_UPDATE`, and `SR_DESTROY` detours.
    // SAFETY: Verified exact build hash and non-RIP prologues prior to title threads start.
    for (label, target, hook_fn, slot) in [
        (
            "GI_CREATE",
            &cfg.gi_create,
            hook_gi_create as *const () as usize,
            &GI_CREATE_ORIG,
        ),
        (
            "SR_CREATE",
            &cfg.sr_create,
            hook_sr_create as *const () as usize,
            &SR_CREATE_ORIG,
        ),
        (
            "SR_UPSCALE_UPDATE",
            &cfg.sr_upscale_update,
            hook_sr_upscale_update as *const () as usize,
            &SR_UPSCALE_UPDATE_ORIG,
        ),
        (
            "SR_DESTROY",
            &cfg.sr_destroy,
            hook_sr_destroy as *const () as usize,
            &SR_DESTROY_ORIG,
        ),
    ] {
        if let Err(err) = unsafe { img.install_detour(target, hook_fn, slot) } {
            tracing::warn!(
                "title_hooks: gi_ultra_fix {label} detour failed at title+{:#x}: {err}",
                target.rva
            );
            return;
        }
    }

    tracing::info!(
        q3_cfg = format_args!("{:#x}", cfg.q3_config_rva),
        gi_create = format_args!("{:#x}", cfg.gi_create.rva),
        sr_create = format_args!("{:#x}", cfg.sr_create.rva),
        sr_destroy = format_args!("{:#x}", cfg.sr_destroy.rva),
        sr_upscale_update = format_args!("{:#x}", cfg.sr_upscale_update.rva),
        "title_hooks: installed 7-part clean-room GI Ultra fix & Beer RR SR control"
    );
}

// === Clean-Room Live Sampler Table Rebuild (`0x142475F80`, `aniso_16` & `texture_bias`) ===

#[derive(Clone, Copy)]
struct SamplerRebuildLayout {
    rebuild_all_addr: usize,
    table_base_addr: usize,
    table_slots: usize,
    slot_stride: usize,
}

static SAMPLER_REBUILD_LAYOUT: OnceLock<SamplerRebuildLayout> = OnceLock::new();
static LAST_SAMPLER_GEN: AtomicU64 = AtomicU64::new(0);

/// Checks whether at least one entry in RAGE's 128-slot global sampler table (`0x1475B1EE8`)
/// has its active byte (`+0x00`) set so we never invoke `sampler_rebuild_all()` before boot init.
fn has_active_sampler_slot(table_bytes: &[u8], slots: usize, stride: usize) -> bool {
    if stride == 0 {
        return false;
    }
    let count = slots.min(table_bytes.len() / stride);
    (0..count).any(|i| table_bytes[i * stride] != 0)
}

/// Rebuilds live global title samplers on the render thread whenever `aniso_16`,
/// `texture_bias`, or live Auto Nyquist upscaler dims change at runtime.
fn sync_live_samplers_on_frame() {
    if pegasus_gpu::sampler::texture_bias_mode()
        == pegasus_gpu::sampler::TextureBiasMode::AutoNyquist
    {
        pegasus_gpu::sampler::sync_upscaler_dims_from_dlss();
    }
    let sampler_gen = pegasus_gpu::sampler::generation();
    if sampler_gen == LAST_SAMPLER_GEN.load(Ordering::Acquire) {
        return;
    }
    let Some(&layout) = SAMPLER_REBUILD_LAYOUT.get() else {
        return;
    };
    let table_len = layout.table_slots.saturating_mul(layout.slot_stride);
    // SAFETY: Verified 128-entry global sampler table (`0x1475B1EE8`, stride `0x24`).
    let active = unsafe {
        let slice = std::slice::from_raw_parts(layout.table_base_addr as *const u8, table_len);
        has_active_sampler_slot(slice, layout.table_slots, layout.slot_stride)
    };
    if !active {
        return;
    }
    LAST_SAMPLER_GEN.store(sampler_gen, Ordering::Release);
    // SAFETY: Verified 0-arg `sampler_rebuild_all()` (`0x142475F80`) invoked on render thread.
    unsafe {
        let rebuild: extern "system" fn() = std::mem::transmute(layout.rebuild_all_addr);
        rebuild();
    }
    tracing::info!(
        sampler_gen,
        aniso_16 = pegasus_gpu::sampler::aniso_16_enabled(),
        bias = ?pegasus_gpu::sampler::texture_bias_mode(),
        "title_hooks: rebuilt global title samplers live"
    );
}

/// Verifies `sampler_rebuild_all()` (`0x142475F80`) and arms render-thread live rebuild
/// whenever `aniso_16` or `texture_bias` changes. Zero overhead when untouched.
pub fn sampler_live_rebuild(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.sampler_rebuild) else {
        tracing::warn!("title_hooks: no sampler_rebuild entry for this build");
        return;
    };
    // SAFETY: Mapped retail PE image before title threads start.
    let anchor_ok = unsafe {
        img.code_slice(cfg.rebuild_all_rva, cfg.rebuild_verify_bytes.len())
            == cfg.rebuild_verify_bytes
    };
    if !anchor_ok {
        tracing::warn!("title_hooks: sampler_rebuild anchor byte mismatch; live rebuild disabled");
        return;
    }
    LAST_SAMPLER_GEN.store(pegasus_gpu::sampler::generation(), Ordering::Release);
    let _ = SAMPLER_REBUILD_LAYOUT.set(SamplerRebuildLayout {
        rebuild_all_addr: img.rva(cfg.rebuild_all_rva),
        table_base_addr: img.rva(cfg.table_base_rva),
        table_slots: cfg.table_slots,
        slot_stride: cfg.slot_stride,
    });
    tracing::info!(
        rebuild_all = format_args!("{:#x}", cfg.rebuild_all_rva),
        table = format_args!("{:#x}", cfg.table_base_rva),
        "title_hooks: armed live global sampler rebuild (aniso_16 / texture_bias)"
    );
}

// === Clean-Room Full-Rate Distant RT Shadows (`0x140CD0DA0` / `0x146B53208`) ===

#[derive(Clone, Copy)]
struct RtDistantFullLayout {
    half_rate_flag_addr: usize,
    rt_dir_field_off: usize,
}

static RT_DISTANT_LAYOUT: OnceLock<RtDistantFullLayout> = OnceLock::new();
static RT_SHADOW_TARGETS_CREATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static RT_DISTANT_STOCK_RT_DIR: AtomicBool = AtomicBool::new(false);
static RT_DISTANT_ELEVATED_SESSION: AtomicBool = AtomicBool::new(false);

extern "system" fn hook_rt_shadow_targets_create(graphics_settings: usize) -> u64 {
    let layout = RT_DISTANT_LAYOUT.get().copied();
    let want_full = pegasus_gpu::rt_distant_shadows::is_requested();
    let mut stock_rt_dir = false;
    let mut temp_flipped = false;

    if let Some(cfg) = layout
        && graphics_settings >= 0x10000
    {
        // SAFETY: `rt_dir_field_off` (`0x13C`) verified against `0x140CD1F16` (`mov r12d,[r14+0x13c]`).
        let orig_val = unsafe { TitleImage::read::<u32>(graphics_settings + cfg.rt_dir_field_off) };
        stock_rt_dir = orig_val != 0;
        if want_full && !stock_rt_dir {
            // SAFETY: Temporarily enable full-rate distant target allocation for `0x140CD0DA0` only.
            unsafe { TitleImage::write::<u32>(graphics_settings + cfg.rt_dir_field_off, 1) };
            temp_flipped = true;
        }
    }

    // SAFETY: Matches verified 1-arg `rt_shadow_targets_create(graphics_settings)` (`0x140CD0DA0`).
    let orig: extern "system" fn(usize) -> u64 = unsafe { RT_SHADOW_TARGETS_CREATE_ORIG.load_fn() };
    let ret = orig(graphics_settings);

    if temp_flipped && let Some(cfg) = layout {
        // SAFETY: Immediately restore original `rt_directional_shadows = 0` so no other pass changes.
        unsafe { TitleImage::write::<u32>(graphics_settings + cfg.rt_dir_field_off, 0) };
    }

    RT_DISTANT_STOCK_RT_DIR.store(stock_rt_dir, Ordering::Release);
    RT_DISTANT_ELEVATED_SESSION.store(temp_flipped, Ordering::Release);
    pegasus_gpu::rt_distant_shadows::note_targets_created(want_full || stock_rt_dir, temp_flipped);
    if let Some(cfg) = layout {
        // SAFETY: Verified `.data` byte flag `g_rt_shadow_half_rate` (`0x146B53208`).
        let half_rate = unsafe { TitleImage::read_volatile::<u8>(cfg.half_rate_flag_addr) };
        pegasus_gpu::rt_distant_shadows::note_live_state(half_rate == 0);
        if temp_flipped {
            tracing::info!(
                half_rate_flag = half_rate,
                "title_hooks: allocated native 1x1 full-rate distant RT shadow targets"
            );
        }
    }
    ret
}

/// Synchronizes live `g_rt_shadow_half_rate` (`0x146B53208`) when full-rate buffers were
/// elevated for this session. Strict zero-write NO-OP on stock defaults.
fn sync_rt_distant_shadows_on_frame() {
    if !RT_DISTANT_ELEVATED_SESSION.load(Ordering::Acquire) {
        return;
    }
    let st = pegasus_gpu::rt_distant_shadows::status();
    let Some(want_half) = pegasus_gpu::rt_distant_shadows::desired_live_half_rate_flag(
        st.requested,
        st.buffers_ready,
        RT_DISTANT_STOCK_RT_DIR.load(Ordering::Acquire),
    ) else {
        return;
    };
    let Some(&layout) = RT_DISTANT_LAYOUT.get() else {
        return;
    };
    // SAFETY: Verified `.data` byte flag `g_rt_shadow_half_rate` (`0x146B53208`).
    unsafe {
        let cur = TitleImage::read_volatile::<u8>(layout.half_rate_flag_addr);
        if cur != want_half {
            (layout.half_rate_flag_addr as *mut u8).write_volatile(want_half);
            pegasus_gpu::rt_distant_shadows::note_live_state(want_half == 0);
        }
    }
}

/// Installs the byte-verified clean-room Full-Rate Distant RT Shadows (`0x140CD0DA0`)
/// detour. 100% NO-OP when `rt_distant_full = off` (pure Xbox Series X / PS5 Pro stock).
pub fn rt_distant_full(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.rt_distant_full) else {
        tracing::warn!("title_hooks: no rt_distant_full entry for this build");
        return;
    };
    // SAFETY: Mapped retail PE image before title threads start; verify all 6 anchors + stock flag.
    let anchors_ok = unsafe {
        img.code_slice(
            cfg.rt_dir_load_verify_rva,
            cfg.rt_dir_load_verify_bytes.len(),
        ) == cfg.rt_dir_load_verify_bytes
            && img.code_slice(
                cfg.half_rate_store_verify_rva,
                cfg.half_rate_store_verify_bytes.len(),
            ) == cfg.half_rate_store_verify_bytes
            && img.code_slice(cfg.stride_verify_rva, cfg.stride_verify_bytes.len())
                == cfg.stride_verify_bytes
            && img.code_slice(cfg.dispatch_verify_rva, cfg.dispatch_verify_bytes.len())
                == cfg.dispatch_verify_bytes
            && img.code_slice(cfg.resolve_verify_rva, cfg.resolve_verify_bytes.len())
                == cfg.resolve_verify_bytes
            && img.code_slice(cfg.half_rate_flag_rva, 1) == [1u8]
    };
    if !anchors_ok {
        tracing::warn!("title_hooks: rt_distant_full anchor verification failed; skipping detour");
        return;
    }
    let _ = RT_DISTANT_LAYOUT.set(RtDistantFullLayout {
        half_rate_flag_addr: img.rva(cfg.half_rate_flag_rva),
        rt_dir_field_off: cfg.rt_dir_field_off,
    });
    // SAFETY: Verified exact 12B non-RIP push prologue before title threads start.
    if let Err(err) = unsafe {
        img.install_detour(
            &cfg.targets_create,
            hook_rt_shadow_targets_create as *const () as usize,
            &RT_SHADOW_TARGETS_CREATE_ORIG,
        )
    } {
        tracing::warn!(
            "title_hooks: rt_shadow_targets_create detour failed at title+{:#x}: {err}",
            cfg.targets_create.rva
        );
        return;
    }
    tracing::info!(
        targets_create = format_args!("{:#x}", cfg.targets_create.rva),
        half_rate_flag = format_args!("{:#x}", cfg.half_rate_flag_rva),
        "title_hooks: installed clean-room Full-Rate Distant RT Shadows detour"
    );
}

#[cfg(test)]
mod csm_and_gi_ultra_tests {
    use super::{
        GI_PROBE_SPACING_SAFE_4K, GI_PROBE_SPACING_STOCK_Q3, compute_pssm_split_c0,
        compute_sr_flag_state, deduplicate_sr_pointer_slots, desired_gi_probe_latch_spacing,
        has_active_sampler_slot, resolve_csm_dimensions, resolve_csm_mip_levels,
        select_gi_q3_probe_spacing, should_restore_lod_scale, unalias_tile_list2_slots,
    };

    #[test]
    fn gi_q3_probe_spacing_steps_from_8_to_16_above_u16_probe_limit() {
        // 1080p, 1440p, 1600p fit within 65,536 probes at 8px spacing.
        assert_eq!(
            select_gi_q3_probe_spacing(1920, 1080),
            GI_PROBE_SPACING_STOCK_Q3
        );
        assert_eq!(
            select_gi_q3_probe_spacing(2560, 1440),
            GI_PROBE_SPACING_STOCK_Q3
        );
        assert_eq!(
            select_gi_q3_probe_spacing(2560, 1600),
            GI_PROBE_SPACING_STOCK_Q3
        );
        // Exact boundary 2048x2048 -> 256*256 = 65,536 stays at 8px.
        assert_eq!(
            select_gi_q3_probe_spacing(2048, 2048),
            GI_PROBE_SPACING_STOCK_Q3
        );
        // Ultrawide 3440x1440 (430*180 = 77,400) & 4K 3840x2160 (480*270 = 129,600) step to 16px.
        assert_eq!(
            select_gi_q3_probe_spacing(3440, 1440),
            GI_PROBE_SPACING_SAFE_4K
        );
        assert_eq!(
            select_gi_q3_probe_spacing(3840, 2160),
            GI_PROBE_SPACING_SAFE_4K
        );
        assert_eq!(
            select_gi_q3_probe_spacing(5120, 1440),
            GI_PROBE_SPACING_SAFE_4K
        );
        // Zero defensive fallback preserves stock 8px.
        assert_eq!(
            select_gi_q3_probe_spacing(0, 1440),
            GI_PROBE_SPACING_STOCK_Q3
        );
    }

    #[test]
    fn tile_list2_unalias_clears_only_aliased_slots_and_preserves_independent_ones() {
        let list1 = [0x1000usize, 0x2000, 0x3000, 0];
        let mut list2 = [0x1000usize, 0x9000, 0x3000, 0];
        assert_eq!(unalias_tile_list2_slots(&mut list2, &list1), 2);
        assert_eq!(list2, [0, 0x9000, 0, 0]);
        // Idempotent second pass clears 0.
        assert_eq!(unalias_tile_list2_slots(&mut list2, &list1), 0);
    }

    #[test]
    fn csm_dimensions_and_pssm_lambda_match_verified_math() {
        // Stock (0) and invalid sizes return None (exact passthrough).
        assert_eq!(resolve_csm_dimensions(0, false, false), None);
        assert_eq!(resolve_csm_dimensions(1024, false, false), None);
        assert_eq!(
            resolve_csm_dimensions(2048, false, false),
            Some([2048, 8192])
        );
        assert_eq!(
            resolve_csm_dimensions(3072, false, false),
            Some([3072, 12288])
        );
        assert_eq!(
            resolve_csm_dimensions(4096, false, false),
            Some([4096, 16384])
        );

        // Low-res fallback atlas (`use_low_res = true`) halves width cleanly per `0x141CE8BD8`
        // instead of wasting 192 MB VRAM on a duplicate 4096x16384 fallback texture.
        assert_eq!(
            resolve_csm_dimensions(4096, true, false),
            Some([2048, 8192])
        );
        assert_eq!(
            resolve_csm_dimensions(3072, true, false),
            Some([1536, 6144])
        );
        assert_eq!(resolve_csm_dimensions(2048, true, true), Some([1024, 4096]));

        // `out_levels` matches retail `0x141CE8BF2..0x141CE8C13` + `0x14328F680`.
        assert_eq!(resolve_csm_mip_levels(4096, false), 7);
        assert_eq!(resolve_csm_mip_levels(2048, false), 7);
        assert_eq!(resolve_csm_mip_levels(2048, true), 6);
        assert_eq!(resolve_csm_mip_levels(1536, true), 5);
        assert_eq!(resolve_csm_mip_levels(1024, true), 5);

        // Retail near=0.5, far=176.55 -> lambda 0.78 yields ~11.48m C0, 0.85 yields ~8.52m C0.
        let c0_78 = compute_pssm_split_c0(0.5, 176.55, 0.78);
        assert!((c0_78 - 11.48).abs() < 0.15, "c0_78={c0_78}");
        let c0_85 = compute_pssm_split_c0(0.5, 176.55, 0.85);
        assert!((c0_85 - 8.52).abs() < 0.15, "c0_85={c0_85}");
        assert!(c0_85 < c0_78);
    }

    #[test]
    fn lod_scale_persist_preserves_custom_user_scale_and_noops_on_stock() {
        assert!(!should_restore_lod_scale(1.0));
        assert!(!should_restore_lod_scale(0.0));
        assert!(!should_restore_lod_scale(-1.0));
        assert!(!should_restore_lod_scale(f32::NAN));
        assert!(!should_restore_lod_scale(f32::INFINITY));
        assert!(!should_restore_lod_scale(10.0));
        assert!(should_restore_lod_scale(0.5));
        assert!(should_restore_lod_scale(1.5));
        assert!(should_restore_lod_scale(2.0));
        assert!(should_restore_lod_scale(4.0));
    }

    #[test]
    fn sr_destroy_dedup_eliminates_q3_aliased_double_frees_without_leaking() {
        let mut full_bufs = [0x1000usize, 0x2000, 0x3000, 0];
        let mut trace_bufs = [0x1000usize, 0x2000, 0x3000, 0]; // aliased copy from SR_CREATE Q3!
        let mut full_views = [0xA000usize, 0xB000, 0xC000, 0];
        let mut trace_views = [0xA000usize, 0xB000, 0xD000, 0]; // 2 aliased, 1 distinct!

        let cleared = deduplicate_sr_pointer_slots(&mut [
            &mut full_bufs,
            &mut trace_bufs,
            &mut full_views,
            &mut trace_views,
        ]);
        assert_eq!(cleared, 5);
        assert_eq!(full_bufs, [0x1000, 0x2000, 0x3000, 0]);
        assert_eq!(trace_bufs, [0, 0, 0, 0]);
        assert_eq!(full_views, [0xA000, 0xB000, 0xC000, 0]);
        assert_eq!(trace_views, [0, 0, 0xD000, 0]);

        // Second pass on already deduplicated slots clears 0.
        assert_eq!(
            deduplicate_sr_pointer_slots(&mut [
                &mut full_bufs,
                &mut trace_bufs,
                &mut full_views,
                &mut trace_views,
            ]),
            0
        );
    }

    #[test]
    fn sr_control_flags_cooperate_cleanly_between_q3_and_beer_rr() {
        // Pure Series X stock (neither Q3 nor Beer RR): exact retail baselines preserved.
        assert_eq!(compute_sr_flag_state(false, false, 1, 1, 1), (1, 1, 1));
        // Q3 GI Ultra alone: clears SR_UPSCALE (0), keeps retail temporal/frame-stats (1, 1).
        assert_eq!(compute_sr_flag_state(true, false, 1, 1, 1), (0, 1, 1));
        // Beer RR alone (on High GI): keeps SR_UPSCALE (1), suppresses console temporal & stats (0, 0).
        assert_eq!(compute_sr_flag_state(false, true, 1, 1, 1), (1, 0, 0));
        // Both Q3 GI Ultra + Beer RR active simultaneously: (0, 0, 0).
        assert_eq!(compute_sr_flag_state(true, true, 1, 1, 1), (0, 0, 0));
    }

    #[test]
    fn gi_probe_latch_only_engages_on_q3_when_opted_in_and_sampler_table_checks_active_slots() {
        assert_eq!(desired_gi_probe_latch_spacing(false, true, 8), None);
        assert_eq!(desired_gi_probe_latch_spacing(true, false, 8), None);
        assert_eq!(desired_gi_probe_latch_spacing(true, true, 8), Some(8));
        assert_eq!(desired_gi_probe_latch_spacing(true, true, 16), Some(16));
        assert_eq!(desired_gi_probe_latch_spacing(true, true, 99), Some(8));

        let mut table = vec![0u8; 0x80 * 0x24];
        assert!(!has_active_sampler_slot(&table, 0x80, 0x24));
        table[5 * 0x24] = 1;
        assert!(has_active_sampler_slot(&table, 0x80, 0x24));
        assert!(!has_active_sampler_slot(&table, 0x80, 0));
    }
}

#[cfg(test)]
mod tree_lod_clamp_tests {
    use super::{clamp_tree_lod_distance, clamp_tree_lod_multiplier};

    #[test]
    fn tree_lod_distance_passthrough_at_series_x_default_and_clamps_high_ultra() {
        // 1.0x (Xbox Series X / Low / Med): exact pass-through even if far_limit < scaled.
        assert_eq!(clamp_tree_lod_distance(120.0, 120.0, 90.0, 1.0), 120.0);
        assert_eq!(clamp_tree_lod_distance(80.0, 80.0, 200.0, 0.75), 80.0);

        // 1.5x (High): within far_limit passes through; exceeding far_limit clamps to far_limit.
        assert_eq!(clamp_tree_lod_distance(120.0, 80.0, 200.0, 1.5), 120.0);
        assert_eq!(clamp_tree_lod_distance(150.0, 100.0, 130.0, 1.5), 130.0);

        // 2.0x (Ultra): exceeding far_limit clamps cleanly without shrinking below base_switch.
        assert_eq!(clamp_tree_lod_distance(200.0, 100.0, 160.0, 2.0), 160.0);
        assert_eq!(clamp_tree_lod_distance(200.0, 100.0, 90.0, 2.0), 100.0);

        // NaN / zero / negative guards never produce NaN or corrupt distances.
        assert!(clamp_tree_lod_distance(f32::NAN, 80.0, 160.0, 2.0).is_nan());
        assert_eq!(clamp_tree_lod_distance(0.0, 80.0, 160.0, 2.0), 0.0);
        assert_eq!(clamp_tree_lod_distance(-1.0, 80.0, 160.0, 2.0), -1.0);
        assert_eq!(clamp_tree_lod_distance(160.0, 80.0, 0.0, 2.0), 160.0);
        assert_eq!(clamp_tree_lod_distance(160.0, 80.0, f32::NAN, 2.0), 160.0);
        assert_eq!(clamp_tree_lod_distance(160.0, 80.0, 120.0, f32::NAN), 160.0);
    }

    #[test]
    fn tree_lod_multiplier_locks_imposter_cull_range_and_ignores_invalid_entries() {
        let near = [80.0, 100.0, 0.0, 50.0, f32::NAN];
        let far = [240.0, 160.0, 10.0, 40.0, 200.0]; // valid ratios: 3.0 and 1.6 (dummy <= near ignored)

        // 1.0x pass-through.
        assert_eq!(clamp_tree_lod_multiplier(1.1, 1.0, &near, &far), 1.1);
        // 1.5x (High): 1.5 <= min_ratio (1.6) -> untouched.
        assert!((clamp_tree_lod_multiplier(1.5, 1.5, &near, &far) - 1.5).abs() < 1e-6);
        // 2.0x (Ultra): clamped to base_mult * 1.6 = 1.0 * 1.6 = 1.6.
        assert!((clamp_tree_lod_multiplier(2.0, 2.0, &near, &far) - 1.6).abs() < 1e-6);
        // Scaled with camera factor base_mult = 1.25: 1.25 * 2.0 = 2.5 -> 1.25 * 1.6 = 2.0.
        assert!((clamp_tree_lod_multiplier(2.5, 2.0, &near, &far) - 2.0).abs() < 1e-6);
        // Empty / invalid SoA or NaN mult passes through cleanly.
        assert_eq!(clamp_tree_lod_multiplier(2.0, 2.0, &[], &[]), 2.0);
        assert!(clamp_tree_lod_multiplier(f32::NAN, 2.0, &near, &far).is_nan());
    }
}

#[cfg(test)]
mod water_queue_tests {
    use super::{
        ASYNC_MASK_PARTICLE_PRERENDER_BIT, WATER_QUEUE_EXPECTED_BYTES, WATER_QUEUE_STOCK_MASK,
        build_water_queue_patch, parse_water_queue_env,
    };

    #[test]
    fn water_queue_patch_clears_only_particle_prerender_bit_on_verified_bytes() {
        let patched = build_water_queue_patch(&WATER_QUEUE_EXPECTED_BYTES)
            .expect("exact 18-byte retail sequence must verify");
        let patched_mask = u32::from_le_bytes([patched[1], patched[2], patched[3], patched[4]]);
        assert_eq!(
            patched_mask,
            WATER_QUEUE_STOCK_MASK & !ASYNC_MASK_PARTICLE_PRERENDER_BIT
        );
        assert_eq!(patched_mask, 0x0000_DE4B);
        // Every non-immediate instruction byte remains identical.
        assert_eq!(patched[0], 0xB8);
        assert_eq!(&patched[5..], &WATER_QUEUE_EXPECTED_BYTES[5..]);
    }

    #[test]
    fn water_queue_patch_fails_closed_on_any_byte_mismatch_or_truncation() {
        assert!(build_water_queue_patch(&[]).is_none());
        assert!(build_water_queue_patch(&WATER_QUEUE_EXPECTED_BYTES[..17]).is_none());
        for idx in 0..WATER_QUEUE_EXPECTED_BYTES.len() {
            let mut mutated = WATER_QUEUE_EXPECTED_BYTES;
            mutated[idx] ^= 0x01;
            assert!(
                build_water_queue_patch(&mutated).is_none(),
                "byte mismatch at offset {idx} must fail closed"
            );
        }
    }

    #[test]
    fn water_queue_env_defaults_on_and_honors_opt_out() {
        assert!(parse_water_queue_env(None));
        assert!(parse_water_queue_env(Some("")));
        assert!(parse_water_queue_env(Some("1")));
        assert!(parse_water_queue_env(Some("on")));
        assert!(!parse_water_queue_env(Some("0")));
        assert!(!parse_water_queue_env(Some("off")));
        assert!(!parse_water_queue_env(Some("FALSE")));
    }
}
