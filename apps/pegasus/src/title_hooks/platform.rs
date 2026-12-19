//! Platform, audio, UI-pool resolution, settings manager, and Pass 4 RAGE Zen 4
//! AVX-512 SIMD hot-loop hooks.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::title_mem::{TitleImage, TrampolineSlot};

/// Kill-switch for Pass 4 RAGE de-consolization and Zen 4 AVX-512 hooks
/// (`clwb` writeback bypass, 16-wide sphere culling). Defaults to enabled;
/// set `PEGASUS_RAGE_HOOKS=0` or `off` to fall back to stock console code.
#[inline]
pub fn rage_hooks_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let active = pegasus_core::env::var_os("PEGASUS_RAGE_HOOKS")
            .as_deref()
            .and_then(|raw| raw.to_str())
            .map(str::trim)
            .is_none_or(|val| val != "0" && !val.eq_ignore_ascii_case("off"));
        tracing::info!(
            active,
            "perf: RAGE de-consolization & AVX-512 hooks (PEGASUS_RAGE_HOOKS)"
        );
        active
    })
}

// === Audio Mix Early-Return Lock Release Fix ===

static AUDIO_SILENT_STATE: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn observe_audio_no_output(regs: *mut pegasus_loader::callhook::Regs) {
    // SAFETY: Callhook trampoline passes valid saved register frame.
    let silent = (unsafe { (*regs).rdx } & 0xFF) != 0;
    let was_silent = AUDIO_SILENT_STATE.swap(silent, Ordering::Relaxed);
    if silent && !was_silent {
        tracing::warn!(
            "audio: title entered no-output mode (no usable playback device; audio may remain muted until device change or restart)"
        );
    } else if !silent && was_silent {
        tracing::info!("audio: playback output restored");
    }
}

/// Redirects the audio mix early-return branch (taken when no output stream exists)
/// to the function's unlocking epilogue so the audio stream lock never deadlocks.
pub fn audio_mix_unlock(build_hash: &str, img: TitleImage) {
    let Some(cfg) =
        pegasus_game::hooks::hooks(build_hash).and_then(|h| h.audio_mix_unlock.as_ref())
    else {
        tracing::warn!("title_hooks: no audio_mix_unlock entry for this build");
        return;
    };
    let no_out = &cfg.no_output;
    // SAFETY: Verified build hash; entry prologue contains no relative operands.
    if let Err(err) = unsafe {
        pegasus_loader::callhook::hook_entry(
            img.rva(no_out.rva),
            no_out.entry,
            observe_audio_no_output,
        )
    } {
        tracing::warn!("title_hooks: audio no-output observer skipped: {err}");
    }

    // SAFETY: Reads expected unlocking epilogue bytes inside mapped image.
    let live_tail = unsafe { img.code_slice(cfg.tail, cfg.tail_bytes.len()) };
    if live_tail != cfg.tail_bytes {
        tracing::warn!(
            "title_hooks: audio mix epilogue mismatch at title+{:#x}: got {live_tail:02x?}, expected {:02x?}",
            cfg.tail,
            cfg.tail_bytes
        );
        return;
    }
    let Some(patched_jump) = cfg.patched() else {
        tracing::warn!("title_hooks: audio mix unlocking epilogue out of rel32 branch range");
        return;
    };
    // SAFETY: Same-length `je rel32` retarget within the same title function.
    let res = unsafe { img.install_patch(cfg.rva, &cfg.bytes, &patched_jump) };
    match res {
        Ok(()) => tracing::debug!("title_hooks: patched audio mix early-return lock release"),
        Err(err) => tracing::warn!(
            "title_hooks: audio mix branch patch failed at title+{:#x}: {err}",
            cfg.rva
        ),
    }
}

// === Custom Resolution UI Memory Pool Sizing ===

/// Two 64 KiB-tiled RGBA8 surfaces per pair. The extra 4K pair at +5EB25B1
/// exists only with separate UI enabled (settings +638). +247AF25 requires
/// less than 2 MiB slack, so round once after summing the live pairs.
fn ui_pool_bytes_for(w: u32, h: u32) -> Option<u32> {
    let tiles = |w: u32, h: u32| u64::from(w.div_ceil(128)) * u64::from(h.div_ceil(128));
    let extra = if pegasus_game::settings::is_extended_output_size(w, h) {
        0
    } else if w > 0 && u64::from(w) * 9 == u64::from(h) * 16 {
        tiles(3840, 2160)
    } else {
        return None;
    };
    let required = (tiles(w, h) + extra).checked_mul(2 * 65_536)?;
    u32::try_from(required.checked_next_multiple_of(2 << 20)?).ok()
}

/// +1E0FB75 populates the startup descriptor from settings +654/+658.
/// +5C46EB0 can select a different size from the five 16:9 modes built by
/// +5A38910. Keep the selected refresh numerator/denominator (upper 64 bits)
/// while retaining the requested pixels for aspect, window and UI allocation.
fn preserve_startup_extent(img: TitleImage) -> anyhow::Result<()> {
    const ENTRY: &[u8] = &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58,
    ];
    const POOL_ENTRY: &[u8] = &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xB0, 0, 0, 0,
    ];
    const MODE: &[u8] = &[0xC5, 0xF8, 0x11, 0x86, 0x14, 0x01, 0, 0]; // vmovups [rsi+114h], xmm0
    const RATE: &[u8] = &[0xC5, 0xF8, 0x17, 0x86, 0x1C, 0x01, 0, 0]; // vmovhps [rsi+11Ch], xmm0
    // SAFETY: Caller checked the retail image hash. The title has not started.
    unsafe {
        anyhow::ensure!(
            img.code_slice(0x01E0_FB30, ENTRY.len()) == ENTRY
                && img.code_slice(0x01E0_FD2C, 4) == [0xC5, 0xF8, 0x10, 0x00],
            "unexpected startup display descriptor builder"
        );
        anyhow::ensure!(
            img.code_slice(0x0247_AD10, POOL_ENTRY.len()) == POOL_ENTRY,
            "unexpected UI pool initializer"
        );
        img.install_patch(0x01E0_FD30, MODE, RATE)
    }
}

/// Patches the Series X (`+0x247AD4A`) or Series S (`+0x247AD45`) UI pool size
/// immediate and preserves native startup dimensions for extended outputs.
pub fn ui_pool_for_resolution(
    build_hash: &str,
    img: TitleImage,
    series_s: bool,
    (w, h): (u32, u32),
) -> anyhow::Result<()> {
    const RETAIL_BUILD_HASH: &str =
        "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
    const RVA_SERIES_X: usize = 0x0247_AD4A; // mov ecx, 0x04000000
    const RVA_SERIES_S: usize = 0x0247_AD45; // mov eax, 0x05200000

    let extended = pegasus_game::settings::is_extended_output_size(w, h);
    if build_hash != RETAIL_BUILD_HASH {
        anyhow::ensure!(!extended, "unsupported title build for {w}x{h} output");
        return Ok(());
    }
    if (!series_s && (w, h) == (3840, 2160)) || (series_s && (w, h) == (1920, 1080)) {
        return Ok(());
    }

    let pool_bytes = ui_pool_bytes_for(w, h)
        .ok_or_else(|| anyhow::anyhow!("unsupported UI pool size for {w}x{h} output"))?;
    let le = pool_bytes.to_le_bytes();
    let (rva, stock_op, patched_op) = if series_s {
        (
            RVA_SERIES_S,
            [0xB8, 0x00, 0x00, 0x20, 0x05],
            [0xB8, le[0], le[1], le[2], le[3]],
        )
    } else {
        (
            RVA_SERIES_X,
            [0xB9, 0x00, 0x00, 0x00, 0x04],
            [0xB9, le[0], le[1], le[2], le[3]],
        )
    };
    if extended {
        preserve_startup_extent(img)?;
    }
    // SAFETY: Verified retail build hash and exact 5-byte `mov` instruction.
    let res = unsafe { img.install_patch(rva, &stock_op, &patched_op) };
    match res {
        Ok(()) => {
            tracing::info!(
                width = w,
                height = h,
                pool_mb = pool_bytes >> 20,
                "title_hooks: patched UI memory pool for custom resolution"
            );
            println!(
                "resolution     UI memory pool adjusted to {} MiB for {w}x{h}",
                pool_bytes >> 20
            );
        }
        Err(err) if extended => return Err(err.context("native output UI pool patch failed")),
        Err(err) => {
            tracing::warn!("title_hooks: UI pool patch failed at title+{rva:#x}: {err}");
        }
    }
    Ok(())
}

// === Settings Manager & Uncapped Frame-Timer Guard ===

static SETTINGS_APPLY_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SETTINGS_ASK_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SETTINGS_TARGET_FPS_ORIG: TrampolineSlot = TrampolineSlot::empty();
#[cfg(feature = "diagnostics")]
static SETTINGS_UPDATE_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_settings_apply(mgr: usize, block: usize, flag: u32) -> u64 {
    // SAFETY: Title's 0x6F8-byte settings block is about to be applied on this thread.
    unsafe { pegasus_hle::settings::applying(block as *mut u8) };
    // SAFETY: Matches 3-arg `frame_settings_mgr_apply`.
    let orig: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { SETTINGS_APPLY_ORIG.load_fn() };
    orig(mgr, block, flag)
}

extern "system" fn hook_settings_needs_update(mgr: usize) -> u64 {
    // SAFETY: Live title settings manager at update-check entry.
    unsafe { pegasus_hle::settings::asking(mgr) };
    // SAFETY: Matches 1-arg `frame_settings_mgr_needs_update`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { SETTINGS_ASK_ORIG.load_fn() };
    orig(mgr)
}

#[cfg(feature = "diagnostics")]
extern "system" fn hook_settings_update(mgr: usize) -> u64 {
    // SAFETY: Live title settings manager.
    unsafe { pegasus_hle::settings::updating(mgr) };
    // SAFETY: Matches 1-arg `frame_settings_mgr_update`.
    let orig: extern "system" fn(usize) -> u64 = unsafe { SETTINGS_UPDATE_ORIG.load_fn() };
    orig(mgr)
}

/// Prevents `frame_settings_target_fps` (`0x142241FD0`) from falling back to 30 FPS
/// when uncapped (`frame_rate = 0`, `sync_interval = 0`), avoiding `dt` clamp speed-ups.
extern "system" fn hook_settings_target_fps() -> f32 {
    // SAFETY: Matches 0-arg `frame_settings_target_fps`.
    let orig: extern "system" fn() -> f32 = unsafe { SETTINGS_TARGET_FPS_ORIG.load_fn() };
    let fps = orig();
    if pegasus_hle::frame::is_uncapped() {
        fps.max(1000.0)
    } else {
        fps
    }
}

/// Detours the title's settings apply/update hooks and uncapped target-FPS guard.
pub fn settings(build_hash: &str, img: TitleImage) -> anyhow::Result<()> {
    // A native single-pair pool requires the matching startup settings write.
    let required = pegasus_hle::settings::requested_resolution()
        .is_some_and(|(w, h)| pegasus_game::settings::is_extended_output_size(w, h));
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.settings.as_ref()) else {
        anyhow::ensure!(!required, "native output requires the settings apply hook");
        tracing::warn!("title_hooks: no settings manager hooks for this build");
        return Ok(());
    };
    let apply_fn = &cfg.apply;
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    if let Err(err) = unsafe {
        img.install_detour(
            apply_fn,
            hook_settings_apply as *const () as usize,
            &SETTINGS_APPLY_ORIG,
        )
    } {
        if required {
            anyhow::bail!("native output settings apply detour failed: {err}");
        }
        tracing::warn!(
            "title_hooks: frame_settings_mgr_apply detour failed at title+{:#x}: {err}",
            apply_fn.rva
        );
        return Ok(());
    }
    tracing::debug!(
        "title_hooks: detoured frame_settings_mgr_apply at title+{:#x}",
        apply_fn.rva
    );

    let ask_fn = &cfg.needs_update;
    // SAFETY: Exact build hash mapped in `img`; enables live runtime setting edits.
    let ask_res = unsafe {
        img.install_detour(
            ask_fn,
            hook_settings_needs_update as *const () as usize,
            &SETTINGS_ASK_ORIG,
        )
    };
    let live_edits = match ask_res {
        Ok(()) => {
            tracing::debug!(
                "title_hooks: detoured frame_settings_mgr_needs_update at title+{:#x}",
                ask_fn.rva
            );
            true
        }
        Err(err) => {
            tracing::warn!(
                "title_hooks: frame_settings_mgr_needs_update detour failed at title+{:#x}: {err}",
                ask_fn.rva
            );
            false
        }
    };

    #[cfg(feature = "diagnostics")]
    {
        let upd_fn = &cfg.update;
        // SAFETY: Optional diagnostics detour counting settings updates.
        if let Err(err) = unsafe {
            img.install_detour(
                upd_fn,
                hook_settings_update as *const () as usize,
                &SETTINGS_UPDATE_ORIG,
            )
        } {
            tracing::debug!(
                "title_hooks diag: skipped frame_settings_mgr_update at title+{:#x}: {err}",
                upd_fn.rva
            );
        }
    }

    let fps_fn = &cfg.target_fps;
    // SAFETY: Detours target FPS query for uncapped frame-rate timer stability.
    let fps_res = unsafe {
        img.install_detour(
            fps_fn,
            hook_settings_target_fps as *const () as usize,
            &SETTINGS_TARGET_FPS_ORIG,
        )
    };
    match fps_res {
        Ok(()) => {
            tracing::debug!(
                "title_hooks: detoured frame_settings_target_fps at title+{:#x}",
                fps_fn.rva
            );
        }
        Err(err) => tracing::warn!(
            "title_hooks: frame_settings_target_fps detour failed at title+{:#x}: {err}",
            fps_fn.rva
        ),
    }

    pegasus_hle::settings::hooked(cfg, live_edits);

    // Byte-verify `0x140450701` (`CSettings + 0x2C8` -> `g_SharpenStrength`) so
    // `sharpen_intensity` mirrors live into the post-process shader constant without a restart.
    let sharpen_mirror_enabled = pegasus_core::env::var_os("PEGASUS_SHARPEN_MIRROR")
        .as_deref()
        .and_then(|raw| raw.to_str())
        .map(str::trim)
        .is_none_or(|val| val != "0" && !val.eq_ignore_ascii_case("off"));
    let sharpen_mirror_addr = if sharpen_mirror_enabled && let Some(mirror) = cfg.sharpen_mirror {
        // SAFETY: Reads expected `vmovss` bytes inside the mapped retail title image.
        let live_bytes = unsafe { img.code_slice(mirror.verify_rva, mirror.verify_bytes.len()) };
        if live_bytes == mirror.verify_bytes {
            tracing::info!(
                "title_hooks: verified g_SharpenStrength mirror at title+{:#x}",
                mirror.global_rva
            );
            Some(img.rva(mirror.global_rva))
        } else {
            tracing::warn!(
                "title_hooks: g_SharpenStrength mirror byte mismatch at title+{:#x}; sharpen_intensity will require restart",
                mirror.verify_rva
            );
            None
        }
    } else {
        None
    };
    pegasus_hle::settings::set_sharpen_mirror(sharpen_mirror_addr);
    Ok(())
}

// === Pass 4 Zen 4 AVX-512 Sphere Culling Accelerator ===

/// RAGE SoA sphere culling record passed as `r9` to `+0x54C_03E0`.
#[repr(C)]
struct SphereSoA {
    count: i32,
    reserved_pad: u32,
    xs: *const f32,
    ys: *const f32,
    zs: *const f32,
    r2s: *const f32,
}

/// Native Zen 4 AVX-512 replacement for `game_scarlett_master.exe+0x54C_03E0`.
/// Processes 16 spheres per iteration using hardware `vpcompressd` / `vcompressps`
/// stream compaction plus an 8-wide AVX-512VL tail for an odd remaining chunk,
/// matching the stock AVX2 FMA evaluation order and signed bounds bit-for-bit.
#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl,fma")]
unsafe fn sphere_cull_avx512_impl(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA,
    start_chunk: u32,
    end_chunk: u32,
    origin: *const [f32; 3],
) -> u32 {
    use std::arch::x86_64::*;

    if start_chunk >= end_chunk {
        return out_count;
    }
    // SAFETY: Caller supplies valid SoA header, 32-byte-aligned chunk arrays,
    // valid `origin`, and sufficiently sized output buffers.
    let hdr = unsafe { &*soa };
    let orig = unsafe { *origin };
    let xs = hdr.xs;
    let ys = hdr.ys;
    let zs = hdr.zs;
    let r2s = hdr.r2s;

    let mut out = out_count as usize;
    let mut chunk = start_chunk as usize;
    let end = end_chunk as usize;

    let vox = _mm512_set1_ps(orig[0]);
    let voy = _mm512_set1_ps(orig[1]);
    let voz = _mm512_set1_ps(orig[2]);
    let vcount = _mm512_set1_epi32(hdr.count);
    let step16 = _mm512_set1_epi32(16);
    let base_idx = (start_chunk.wrapping_mul(8)) as i32;
    let mut vidx = _mm512_add_epi32(
        _mm512_set1_epi32(base_idx),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    );

    while chunk + 2 <= end {
        let elem = chunk * 8;
        let vx = unsafe { _mm512_loadu_ps(xs.add(elem)) };
        let vy = unsafe { _mm512_loadu_ps(ys.add(elem)) };
        let vz = unsafe { _mm512_loadu_ps(zs.add(elem)) };
        let vr2 = unsafe { _mm512_loadu_ps(r2s.add(elem)) };

        let dx = _mm512_sub_ps(vx, vox);
        let dy = _mm512_sub_ps(vy, voy);
        let dz = _mm512_sub_ps(vz, voz);
        let d2 = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));

        let m_dist = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2);
        let m_bound = _mm512_cmpgt_epi32_mask(vcount, vidx);
        let mask = m_dist & m_bound;
        if mask != 0 {
            unsafe {
                _mm512_mask_compressstoreu_epi32(out_indices.add(out) as *mut i32, mask, vidx);
                _mm512_mask_compressstoreu_ps(out_dist2.add(out), mask, d2);
            }
            out += mask.count_ones() as usize;
        }
        vidx = _mm512_add_epi32(vidx, step16);
        chunk += 2;
    }

    if chunk < end {
        let elem = chunk * 8;
        let vx = unsafe { _mm256_loadu_ps(xs.add(elem)) };
        let vy = unsafe { _mm256_loadu_ps(ys.add(elem)) };
        let vz = unsafe { _mm256_loadu_ps(zs.add(elem)) };
        let vr2 = unsafe { _mm256_loadu_ps(r2s.add(elem)) };

        let dx = _mm256_sub_ps(vx, _mm512_castps512_ps256(vox));
        let dy = _mm256_sub_ps(vy, _mm512_castps512_ps256(voy));
        let dz = _mm256_sub_ps(vz, _mm512_castps512_ps256(voz));
        let d2 = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));

        let vidx8 = _mm512_castsi512_si256(vidx);
        let vcount8 = _mm512_castsi512_si256(vcount);
        let m_dist = _mm256_cmp_ps_mask::<_CMP_LE_OQ>(d2, vr2);
        let m_bound = _mm256_cmpgt_epi32_mask(vcount8, vidx8);
        let mask = m_dist & m_bound;
        if mask != 0 {
            unsafe {
                _mm256_mask_compressstoreu_epi32(out_indices.add(out) as *mut i32, mask, vidx8);
                _mm256_mask_compressstoreu_ps(out_dist2.add(out), mask, d2);
            }
            out += mask.count_ones() as usize;
        }
    }

    out as u32
}

#[cfg(all(windows, target_arch = "x86_64"))]
extern "system" fn sphere_cull_avx512(
    out_indices: *mut u32,
    out_dist2: *mut f32,
    out_count: u32,
    soa: *const SphereSoA,
    start_chunk: u32,
    end_chunk: u32,
    origin: *const [f32; 3],
) -> u32 {
    // SAFETY: Installed only after runtime CPU feature check for AVX-512F + VL + FMA.
    unsafe {
        sphere_cull_avx512_impl(
            out_indices,
            out_dist2,
            out_count,
            soa,
            start_chunk,
            end_chunk,
            origin,
        )
    }
}

/// Installs Pass 4 Zen 4 / AVX-512 native RAGE hot-loop replacements when
/// `PEGASUS_RAGE_HOOKS` is enabled and the host CPU supports AVX-512F + VL + FMA.
pub fn rage_accel(build_hash: &str, img: TitleImage) {
    if !rage_hooks_on() {
        return;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("fma")
    {
        if let Some(cull_fn) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.sphere_cull) {
            // SAFETY: Exact build match, verified 6-byte prologue, no title threads running yet.
            let replace_res =
                unsafe { img.install_replace(&cull_fn, sphere_cull_avx512 as *const () as usize) };
            match replace_res {
                Ok(()) => tracing::info!(
                    "title_hooks: sphere_cull at title+{:#x} replaced with Zen 4 AVX-512 16-wide compress",
                    cull_fn.rva
                ),
                Err(err) => tracing::warn!(
                    "title_hooks: sphere_cull replace failed at title+{:#x}: {err}",
                    cull_fn.rva
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ui_pool_bytes_for;

    #[test]
    fn ui_pool_matches_known_console_and_1440p_sizes() {
        assert_eq!(ui_pool_bytes_for(1920, 1080), Some(0x0520_0000));
        assert_eq!(ui_pool_bytes_for(2560, 1440), Some(0x05E0_0000));
        assert_eq!(ui_pool_bytes_for(3840, 2160), Some(0x0800_0000));
        assert_eq!(ui_pool_bytes_for(1664, 936), Some(0x04E0_0000));
        assert_eq!(ui_pool_bytes_for(1280, 720), Some(0x0480_0000));
    }

    #[test]
    fn native_ui_pool_has_one_tiled_pair_with_less_than_two_mib_slack() {
        for (w, h, mib) in [
            (1920, 1200, 20),
            (2560, 1600, 34),
            (3840, 2400, 72),
            (2560, 1080, 24),
            (3440, 1440, 42),
            (3840, 1600, 50),
            (5120, 1440, 60),
        ] {
            let bytes = ui_pool_bytes_for(w, h).unwrap();
            let used = w.next_multiple_of(128) * h.next_multiple_of(128) * 4 * 2;
            assert_eq!(bytes, mib << 20);
            assert!((used..used + (2 << 20)).contains(&bytes));
        }
        assert_eq!(ui_pool_bytes_for(0, 0), None);
        assert_eq!(ui_pool_bytes_for(3200, 2000), None);
        assert_eq!(ui_pool_bytes_for(65536, 36864), None);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn sphere_cull_avx512_matches_scalar_all_edge_cases() {
        use super::{SphereSoA, sphere_cull_avx512};

        if !(is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("fma"))
        {
            return;
        }

        fn reference_scalar(
            out_indices: &mut [u32],
            out_dist2: &mut [f32],
            out_count: u32,
            soa: &SphereSoA,
            start_chunk: u32,
            end_chunk: u32,
            origin: [f32; 3],
        ) -> u32 {
            if start_chunk >= end_chunk {
                return out_count;
            }
            let mut out = out_count as usize;
            for chunk in start_chunk..end_chunk {
                for lane in 0..8u32 {
                    let idx = chunk.wrapping_mul(8).wrapping_add(lane);
                    let elem = (chunk as usize) * 8 + lane as usize;
                    let (x, y, z, r2) = unsafe {
                        (
                            *soa.xs.add(elem),
                            *soa.ys.add(elem),
                            *soa.zs.add(elem),
                            *soa.r2s.add(elem),
                        )
                    };
                    let dx = x - origin[0];
                    let dy = y - origin[1];
                    let dz = z - origin[2];
                    let d2 = dz.mul_add(dz, dy.mul_add(dy, dx * dx));
                    if d2 <= r2 && soa.count > idx as i32 {
                        out_indices[out] = idx;
                        out_dist2[out] = d2;
                        out += 1;
                    }
                }
            }
            out as u32
        }

        let n_chunks = 19usize;
        let n = n_chunks * 8;
        let mut xs = vec![0.0f32; n];
        let mut ys = vec![0.0f32; n];
        let mut zs = vec![0.0f32; n];
        let mut r2s = vec![0.0f32; n];
        for i in 0..n {
            xs[i] = (i as f32) * 1.25 - 40.0;
            ys[i] = ((i * 7) % 31) as f32 - 15.0;
            zs[i] = ((i * 13) % 29) as f32 - 14.0;
            r2s[i] = if i % 5 == 0 {
                0.0
            } else {
                ((i * 19) % 900) as f32
            };
        }
        xs[3] = f32::NAN;
        r2s[9] = f32::NAN;
        let origin = [1.5f32, -2.25, 3.75];
        xs[16] = origin[0] + 3.0;
        ys[16] = origin[1] + 4.0;
        zs[16] = origin[2];
        r2s[16] = 25.0;

        for &(count, start, end, init_out) in &[
            (n as i32, 0u32, 0u32, 5u32),
            (n as i32, 4, 2, 3),
            (n as i32, 0, 1, 0),
            (n as i32, 0, 2, 0),
            (n as i32, 0, 3, 7),
            (n as i32 - 5, 1, 19, 2),
            (11, 0, 19, 0),
            (0, 0, 4, 1),
            (-1, 0, 4, 0),
        ] {
            let soa = SphereSoA {
                count,
                reserved_pad: 0,
                xs: xs.as_ptr(),
                ys: ys.as_ptr(),
                zs: zs.as_ptr(),
                r2s: r2s.as_ptr(),
            };
            let cap = n + init_out as usize + 16;
            let mut ref_idx = vec![0xDEAD_BEEFu32; cap];
            let mut ref_d2 = vec![-999.0f32; cap];
            let mut got_idx = vec![0xDEAD_BEEFu32; cap];
            let mut got_d2 = vec![-999.0f32; cap];

            let ref_n = reference_scalar(
                &mut ref_idx,
                &mut ref_d2,
                init_out,
                &soa,
                start,
                end,
                origin,
            );
            let got_n = sphere_cull_avx512(
                got_idx.as_mut_ptr(),
                got_d2.as_mut_ptr(),
                init_out,
                &soa,
                start,
                end,
                &origin,
            );
            assert_eq!(got_n, ref_n);
            assert_eq!(got_idx[..ref_n as usize], ref_idx[..ref_n as usize]);
            for k in 0..ref_n as usize {
                assert_eq!(got_d2[k].to_bits(), ref_d2[k].to_bits());
            }
            assert_eq!(got_idx[got_n as usize], 0xDEAD_BEEF);
            assert_eq!(got_d2[got_n as usize].to_bits(), (-999.0f32).to_bits());
        }
    }
}
