//! Gameplay, settings, weather, and audio hook specifications.

use super::{DetourTarget, ImgRva, StructOff};
use crate::mip_catalog::DirectCallSite;

type JeRel32Code = [u8; 6];
type UnlockTailCode = [u8; 30];

/// Verified retail `g_SharpenStrength` global mirror (`CSettings + 0x2C8` -> `g_SharpenStrength`),
/// enabling live mid-frame updates of `sharpen_intensity` without patching title code.
#[derive(Debug, Clone, Copy)]
pub struct SharpenMirrorSpec {
    pub verify_rva: ImgRva,
    pub verify_bytes: &'static [u8],
    pub global_rva: ImgRva,
}

/// Native settings manager hook targets (`pegasus_hle::settings`).
#[derive(Debug, Clone, Copy)]
pub struct SettingsMgrSpec {
    pub apply: DetourTarget,
    pub update: DetourTarget,
    pub needs_update: DetourTarget,
    pub target_fps: DetourTarget,
    pub current_at: StructOff,
    pub pending_flag_at: StructOff,
    pub restart_flag_at: StructOff,
    pub set_slot: StructOff,
    pub sharpen_mirror: Option<SharpenMirrorSpec>,
}

/// Rain collision height-range snapshot hooks (`pegasus_hle::rainrange`).
#[derive(Debug, Clone, Copy)]
pub struct RainHeightSpec {
    pub prepare: DetourTarget,
    pub reads: [DirectCallSite; 2],
    pub range_at: StructOff,
}

/// Diagnostic speech playback and prepare hooks (enabled under `diagnostics` builds).
#[derive(Debug, Clone, Copy)]
pub struct SpeechDiagSpec {
    pub line_play: DetourTarget,
    pub prepare_sound: DetourTarget,
    pub prepare_with_dsp: DetourTarget,
}

/// Audio mixer early-return lock-leak fix and no-output mode hook.
#[derive(Debug, Clone, Copy)]
pub struct AudioMixUnlockSpec {
    pub rva: ImgRva,
    pub bytes: JeRel32Code,
    pub tail: ImgRva,
    pub tail_bytes: UnlockTailCode,
    pub no_output: DetourTarget,
}

impl AudioMixUnlockSpec {
    /// Builds the replacement `je rel32` instruction jumping to [`Self::tail`]
    /// instead of skipping the mutex unlock, or `None` if out of `i32` reach.
    pub fn patched(&self) -> Option<JeRel32Code> {
        let disp = i32::try_from(self.tail as i64 - (self.rva as i64 + 6)).ok()?;
        let le = disp.to_le_bytes();
        Some([0x0F, 0x84, le[0], le[1], le[2], le[3]])
    }
}

/// Live `CTimecycle` modifier-apply detour and verified retail memory anchors
/// (`pegasus_hle::timecycle`).
#[derive(Debug, Clone, Copy)]
pub struct TimecycleHookSpec {
    /// `TC_ApplyAllModifiers` (`0x140494CA0`, `extern "system" fn()`).
    pub apply_modifiers: DetourTarget,
    /// `TC_CopyUpdateToRender` (`0x140229B00`) verification anchor proving
    /// `update_frame_rva`, `render_frame_rva`, and `frame_bytes` (`0x16C0`).
    pub copy_verify_rva: ImgRva,
    pub copy_verify_bytes: &'static [u8],
    /// Update-thread `tcKeyframeUncompressed` (`[U]`, `0x14AB48D40`).
    pub update_frame_rva: ImgRva,
    /// Render-thread `tcKeyframeUncompressed` (`[R]`, `0x14AB4A400`).
    pub render_frame_rva: ImgRva,
    /// Byte size copied from `[U]` to `[R]` (`0x16C0`).
    pub frame_bytes: usize,
    /// `.rdata` `tcVarInfo` metadata table (`0x1465D9A20`, 24-byte stride).
    pub var_info_table_rva: ImgRva,
    /// Number of `f32` slots in `tcKeyframeUncompressed` (`1407`).
    pub var_count: usize,
    /// `.data` `g_refl_rough_cap` (`0x146B4DF60`, 16B-aligned `[f32; 4]`, lanes 0..=1).
    pub refl_rough_cap_rva: ImgRva,
    /// Verify `vmovsd xmm0, [rip + disp]` load site (`0x14358E6DB`).
    pub refl_rough_load_verify_rva: ImgRva,
    pub refl_rough_load_verify_bytes: &'static [u8],
    /// Verify `vmovaps [rip + disp], xmm0` store site (`0x141EED6A4`).
    pub refl_rough_store_verify_rva: ImgRva,
    pub refl_rough_store_verify_bytes: &'static [u8],
}

/// Verified decoupled hair tile shadows flag patch (`0x1403B10A5..0x1403B10CD`).
///
/// Retail checks `0x148D7AAE0 && ((0x148D59C29 | 0x148D59C28) & 1)` (written only when
/// `rt_local_shadows != 0` at `0x145B28127`) before ORing bit 28 (`0x10000000`) into
/// `[rbp - 0x10]`. Replacing that 40-byte gate unconditionally loads `[rbp - 0x10]` and
/// sets `ecx = 0x10000000` on PS5 Pro without activating full RT local shadows (strict
/// NO-OP on Xbox Series X / Series S defaults).
#[derive(Debug, Clone, Copy)]
pub struct HairTileShadowsSpec {
    pub rva: ImgRva,
    pub orig_bytes: [u8; 40],
}

impl HairTileShadowsSpec {
    /// Builds the 40-byte clean-room patch setting `eax = [rbp - 0x10]`, `ecx = 0x10000000`,
    /// and branching directly to `rva + 40` (`0x1403B10CD`).
    pub const fn patched(&self) -> [u8; 40] {
        let mut out = [0x90u8; 40];
        // mov eax, dword ptr [rbp - 0x10]
        out[0] = 0x8B;
        out[1] = 0x45;
        out[2] = 0xF0;
        // mov ecx, 0x10000000
        out[3] = 0xB9;
        out[4] = 0x00;
        out[5] = 0x00;
        out[6] = 0x00;
        out[7] = 0x10;
        // jmp rel8 +0x1E (from +0x0A -> +0x28 = 40 = 0x1403B10CD)
        out[8] = 0xEB;
        out[9] = 0x1E;
        out
    }
}

/// Verified clean-room tree LOD distance safety clamp hook spec (`0x140DC5580` / `0x140DC576F`
/// and `0x144E67210`).
///
/// Prevents `tree_quality = high (1.5x)` and `ultra (2.0x)` from pushing the scaled
/// 3D-to-imposter switch distance past each tree's imposter far distance (`arch + 0x30`),
/// while staying a strict NO-OP when `g_tree_lod_scale <= 1.0` (Xbox Series X / Low / Med).
#[derive(Debug, Clone, Copy)]
pub struct TreeLodClampSpec {
    /// Per-frame tree LOD distance multiplier update (`0x140DC5580`).
    pub frame_update: DetourTarget,
    /// `vmulss xmm0, xmm0, dword ptr [0x1468BD138]` inside `0x140DC5580` (`0x140DC576F`).
    pub scale_mul_verify_rva: ImgRva,
    pub scale_mul_verify_bytes: &'static [u8],
    /// `vmovss dword ptr [0x147676738], xmm0` inside `0x140DC5580` (`0x140DC577D`).
    pub mult_store_verify_rva: ImgRva,
    pub mult_store_verify_bytes: &'static [u8],
    /// Per-archetype switch distance function (`0x144E67210`, `f32 (const TreeArchetype *)`).
    pub switch_dist_fn: DetourTarget,
    /// `GetTreeImposterFarDist` (`0x144E671E0`) verification anchor proving `TreeArchetype`
    /// offsets `+0x24` (`has_imposter`), `+0x2E` (`imposter_slot`), and `+0x30` (`imposter_far_dist`).
    pub far_dist_verify_rva: ImgRva,
    pub far_dist_verify_bytes: &'static [u8],
    /// Global `g_tree_lod_scale` (`0x1468BD138`, written `[1.0, 1.0, 1.5, 2.0]` by `0x145EB7870`).
    pub tree_lod_scale_rva: ImgRva,
    /// Global `g_tree_scaled_dist_mult` (`0x147676738`, read by `0x144E67250`).
    pub scaled_dist_mult_rva: ImgRva,
    /// Active tree imposter SoA count (`0x1476766F4`, `u32`).
    pub soa_count_rva: ImgRva,
    /// Active tree imposter SoA `imposter_far_dist` array pointer (`0x1476766B8`, `*const f32`).
    pub soa_far_ptr_rva: ImgRva,
    /// Active tree imposter SoA `base_switch_dist` array pointer (`0x1476766C8`, `*const f32`).
    pub soa_near_ptr_rva: ImgRva,
    /// `TreeArchetype` byte offset for `has_imposter` (`u8`, `0x24`).
    pub arch_has_imposter_at: StructOff,
    /// `TreeArchetype` byte offset for `imposter_slot` (`i16`, `0x2E`, `-1` = none).
    pub arch_imposter_slot_at: StructOff,
    /// `TreeArchetype` byte offset for `imposter_far_dist` (`f32`, `0x30`).
    pub arch_imposter_far_at: StructOff,
    /// `TreeArchetype` byte offset for `base_switch_dist` (`f32`, `0x58`).
    pub arch_base_switch_at: StructOff,
}

/// Verified clean-room High-Res CSM (`2048 / 3072 / 4096`) and PSSM cascade split
/// lambda (`0.78 / 0.85`) hook specification (`game_scarlett_master.exe` 1.0.2.1).
///
/// Detours `CSM_GetRes` (`0x141CE8BB0`) so every engine caller (CSM atlas creation
/// at `0x140CC38E6`/`0x140CC39E2`, texel-scale bias at `0x145AD0AAE` -> `0x1484DDBC0`,
/// and shader CBV `float4(W, 4W, 1/W, 1/(4W))` at `0x145A40F85`) receives exact
/// consistent dimensions (`[W, 4*W]`) with zero shadow acne or peter-panning.
/// Detours `ApplyPssmSplitLambda` (`0x140CC1690`) to tighten near-camera C0 splits.
/// Both hooks are strict pass-throughs when left at Series X `Stock` defaults.
#[derive(Debug, Clone, Copy)]
pub struct CsmQualitySpec {
    /// `CSM_GetRes(out_wh, quality, rt_dir_shadows, use_low_res, out_levels)` (`0x141CE8BB0`).
    pub get_res_fn: DetourTarget,
    /// `shr esi, 1; test r8d, r8d; je +0xe; cmp esi, 0x401; mov eax, ...` at `0x141CE8BD8`.
    pub halving_verify_rva: ImgRva,
    pub halving_verify_bytes: &'static [u8],
    /// `.rdata` CSM resolution LUT `[1536, 1280, 2048, 4096]` at `0x1463DEFF8`.
    pub res_lut_rva: ImgRva,
    pub res_lut_expected_bytes: &'static [u8],
    /// `call 0x141CE8BB0` inside `CSM_ApplySettings` (`0x145AD0AAE`) proving texel-scale propagation.
    pub texel_scale_call_rva: ImgRva,
    pub texel_scale_call_bytes: &'static [u8],
    /// `ApplyPssmSplitLambda(f32 lambda)` (`0x140CC1690`).
    pub pssm_split_fn: DetourTarget,
    /// `call 0x140CC1690` inside per-frame CSM update (`0x14146E065`).
    pub pssm_call_verify_rva: ImgRva,
    pub pssm_call_verify_bytes: &'static [u8],
}

/// Verified clean-room 7-part `GI Ultra` (`global_illumination_quality = 3`) fix and
/// specular-reflection denoiser control hook specification (`game_scarlett_master.exe` 1.0.2.1).
///
/// 1. Patches Q3 `.data` config block (`0x146B4DA60`) `+0x60..+0xAF` degenerate all-`1.0`
///    vectors (which cause `1/(max-min)` NaN blowouts) and `+0xF0` tile mismatch (`32 -> 16`)
///    using the verified clean Q2 (`0x146B4D960`) basis.
/// 2. Tracks `GI_Q3_ACTIVE` via `SR_CREATE` (`0x141EEA9E0`) and clears `SR_UPSCALE`
///    (`0x146B4DF58 = 0`) post-`SR_CREATE` and post-`SR_UPSCALE_UPDATE` (`0x1415EB440`)
///    whenever Q3 traces at full resolution (restoring stock `1` on Q < 3).
/// 3. Detours `SR_DESTROY` (`0x14358D170`) to deduplicate aliased non-zero pointers across
///    the verified `SR` resource/view slot tables before freeing, preventing double-free
///    crashes on live `global_illumination_quality` switching.
/// 4. Cooperates with clean-room Raw Reflections ("Beer RR") to suppress console temporal
///    reflection accumulation (`0x146B4DF28 = 0`) while RR + Raw Reflections are active,
///    restoring original retail values whenever turned off.
/// 5. **4K / Ultrawide 16-Bit GI Probe Overflow Fix (`+0x01EE_7BC0` `GI_CREATE`):**
///    Steps Q3 `probe_spacing` (`0x146B4DA60`, `8 -> 16 px`) whenever live render
///    dimensions exceed `ceil(W/8) * ceil(H/8) > 65_536` (`3840x2160`, `3440x1440`).
/// 6. **Live GI Ultra Downgrade Probe-Clamp Restore (`+0x01EE_803F` / `+0x06B4_DC88`):**
///    Restores `g_gi_probe_clamp` (`0x146B4DC88`) to retail `32` prior to `GI_CREATE` so
///    switching `Ultra -> High/Med/Low` live never stays locked at `min(8, 32) = 8`.
/// 7. **Live GI Ultra Downgrade Reflection Tile-List 2 Un-Aliasing (`+0x01EE_CE61`):**
///    Clears aliased tile-list 2 buffer/view slots (`0x0876_E640`/`0x0876_E660`) matching
///    tile-list 1 (`0x0876_E680`/`0x0876_E6A0`) on live `SR_CREATE` downgrade so tile-list 2
///    allocates fresh independent resources instead of corrupting reflections into blocks.
#[derive(Debug, Clone, Copy)]
pub struct GiUltraFixSpec {
    /// Retail Q3 GI/SR config struct in `.data` (`0x146B4DA60`).
    pub q3_config_rva: ImgRva,
    /// Retail Q2 GI/SR config struct in `.data` (`0x146B4D960`).
    pub q2_config_rva: ImgRva,
    /// `SR_UPSCALE` byte flag array (`0x146B4DF58`, 3 bytes `[1, 1, 1]`).
    pub sr_upscale_rva: ImgRva,
    /// `SR_TEMPORAL_ENABLE` byte flag (`0x146B4DF28`, stock `1`).
    pub sr_temporal_enable_rva: ImgRva,
    /// `SR_SPATIAL_ALPHA_ENABLE` byte flag (`0x146B4E020`, stock `1`).
    pub sr_spatial_alpha_rva: ImgRva,
    /// `GI_CREATE(ctx)` (`0x141EE7BC0`, reads `*(u32*)(rcx + 0x58)` GI quality tier).
    pub gi_create: DetourTarget,
    /// Render width getter called by `GI_CREATE` (`0x1407B4DC0`, `extern "system" fn(usize) -> u32`).
    pub get_render_width_rva: ImgRva,
    /// Render height getter called by `GI_CREATE` (`0x1407B4D80`, `extern "system" fn(usize) -> u32`).
    pub get_render_height_rva: ImgRva,
    /// Global GI probe spacing clamp (`0x146B4DC88`, stock `.data` value `32u32`).
    pub gi_probe_clamp_rva: ImgRva,
    /// `mov r15d, dword ptr [0x146B4DC88]` verification anchor (`0x141EE803F`).
    pub gi_probe_clamp_load_verify_rva: ImgRva,
    pub gi_probe_clamp_load_verify_bytes: &'static [u8],
    /// `cmp r15d, esi; cmovae r15d, esi` verification anchor (`0x141EE805E`).
    pub gi_probe_clamp_cmov_verify_rva: ImgRva,
    pub gi_probe_clamp_cmov_verify_bytes: &'static [u8],
    /// `mov dword ptr [0x146B4DC88], eax` tail store anchor (`0x141EEA8C7`).
    pub gi_probe_clamp_store_verify_rva: ImgRva,
    pub gi_probe_clamp_store_verify_bytes: &'static [u8],
    /// `SR_CREATE(ctx)` (`0x141EEA9E0`, reads `*(u32*)(rcx + 0x58)` GI quality tier).
    pub sr_create: DetourTarget,
    /// `SR_DESTROY()` (`0x14358D170`, releases global SR resource & view tables).
    pub sr_destroy: DetourTarget,
    /// `SR_UPSCALE_UPDATE()` (`0x1415EB440`, refreshes `0x146B4DF58..5A` from tunables).
    pub sr_upscale_update: DetourTarget,
    /// `mov al, [rip + disp]; ret` getter anchor at `0x144F942D0` proving `0x146B4DF58`.
    pub sr_upscale_get_verify_rva: ImgRva,
    pub sr_upscale_get_verify_bytes: &'static [u8],
    /// Tile-list 2 alias branch entry anchor in `SR_CREATE` (`0x141EECE61`, 27 bytes).
    pub sr_tile_list2_alias_verify_rva: ImgRva,
    pub sr_tile_list2_alias_verify_bytes: &'static [u8],
    /// Alias copy anchor in `SR_CREATE` (`0x141EECE80`, 27 bytes) proving `E680->E640` & `E6A0->E660`.
    pub sr_alias_copy_verify_rva: ImgRva,
    pub sr_alias_copy_verify_bytes: &'static [u8],
    /// Flag write anchor in `SR_CREATE` (`0x141EED72C`, 14 bytes) proving `0x146B4E020` & `0x146B4DF28`.
    pub sr_create_flags_verify_rva: ImgRva,
    pub sr_create_flags_verify_bytes: &'static [u8],
    /// Tile-list 2 buffer slots (`0x0876_E640`, 4 qwords) aliased from `0x0876_E680` on Q3.
    pub sr_tile_list2_buf_rva: ImgRva,
    /// Tile-list 1 buffer slots (`0x0876_E680`, 4 qwords).
    pub sr_tile_list1_buf_rva: ImgRva,
    /// Tile-list 2 view slots (`0x0876_E660`, 4 qwords) aliased from `0x0876_E6A0` on Q3.
    pub sr_tile_list2_view_rva: ImgRva,
    /// Tile-list 1 view slots (`0x0876_E6A0`, 4 qwords).
    pub sr_tile_list1_view_rva: ImgRva,
    /// Verified `(rva, qword_count)` pointer arrays freed inside `SR_DESTROY` (`0x14358D170`).
    pub sr_destroy_slot_arrays: &'static [(ImgRva, usize)],
}

/// RAGE CPU Turbo hook specification:
/// - Zero-spin GPU fence waiter (`+0x04FB_0A90` -> `WaitOnAddress` + `WakeByAddressAll`),
/// - RAGE job worker adaptive spin-before-sleep (`+0x0221_C3A0` call site),
/// - Byte-verified `XblInitialize` online-service stub (`+0x055E_A1B0`).
#[derive(Debug, Clone, Copy)]
pub struct CpuTurboSpec {
    /// GPU fence wait wrapper (`0x144FB0A90(fence, target, spin_mode)`), whose callee
    /// `+0x04FB_0AD0` holds the binary's only two `monitorx`/`mwaitx` loops.
    pub fence_wait: DetourTarget,
    /// Inner `monitorx`/`mwaitx` waiter prologue verification anchor (`0x144FB0AD0`).
    pub fence_wait_inner_verify_rva: ImgRva,
    pub fence_wait_inner_verify_bytes: &'static [u8],
    /// `call 0x144D9D9F0` (`try_pop_job(pool)`) immediately before job-worker sleep (`0x14221C3A0`).
    pub job_worker_pop_call: DirectCallSite,
    /// `call 0x1401784D0` (`WaitForSingleObject`) verification anchor (`0x14221C3BD`).
    pub job_worker_wait_verify_rva: ImgRva,
    pub job_worker_wait_verify_bytes: &'static [u8],
    /// Embedded XSAPI `XblInitialize(const XblInitArgs*)` (`0x1455EA1B0`).
    pub xbl_initialize: DetourTarget,
    /// Sole `call 0x1455EA1B0` caller verification anchor (`0x141D4010C`).
    pub xbl_init_caller_verify_rva: ImgRva,
    pub xbl_init_caller_verify_bytes: &'static [u8],
}

/// Upscaler mip-streaming scale (`+0x00B1_8F20`) and `28 m/s` fast-driving mip-freeze
/// bypass (`+0x0274_2780` / `+0x098D_7830`) hook specification.
#[derive(Debug, Clone, Copy)]
pub struct MipStreamingSpec {
    /// Per-frame texture mip-streaming scale updater (`0x140B18F20`).
    pub mip_update: DetourTarget,
    /// `vmovss dword ptr [0x14712883C], xmm0` verification anchor (`0x140B18FB5`).
    pub mip_scale_store_verify_rva: ImgRva,
    pub mip_scale_store_verify_bytes: &'static [u8],
    /// Global `g_mip_scale` (`0x14712883C`, `f32`).
    pub mip_scale_rva: ImgRva,
    /// Global `g_mip_scale_sq` (`0x147128840`, `f32`).
    pub mip_scale_sq_rva: ImgRva,
    /// Speed threshold initializer (`0x142742780`), loads `(28.0f, 100.0f)` into `0x1498D7830`.
    pub speed_init: DetourTarget,
    /// `.rdata` `(28.0f, 100.0f)` constant pair verification anchor (`0x1461619B0`).
    pub speed_const_verify_rva: ImgRva,
    pub speed_const_verify_bytes: &'static [u8],
    /// Global `g_fast_drive_mip_speed_mps` (`0x1498D7830`, stock `28.0f`, read by 5 sites).
    pub speed_threshold_rva: ImgRva,
}

/// Zero-shader opt-in CPU PostFX toggles (all defaulting to pure Xbox Series X stock):
/// Vignette (`+0x0067_E110`), Dark Edges (`+0x025F_2A60`), Lens Flare (`+0x0049_4DCB`),
/// Heat Haze (`+0x00AA_1290`), and Cutscene Black Bars (`+0x0191_4670`).
#[derive(Debug, Clone, Copy)]
pub struct PostFxSpec {
    /// Vignette CB packer (`0x14067E110(this, out_cb, src)`).
    pub vignette: DetourTarget,
    /// Screen dark-edges gradient CB packer (`0x1425F2A60(src, out_cb)`).
    pub dark_edges: DetourTarget,
    /// Sole `call 0x140494EB0` lens-flare update call site (`0x140494DCB`).
    pub lens_flare_call: DirectCallSite,
    /// Lens-flare callee prologue verification anchor (`0x140494EB0`).
    pub lens_flare_fn_verify_rva: ImgRva,
    pub lens_flare_fn_verify_bytes: &'static [u8],
    /// Heat-haze active query (`0x140AA1290(this) -> bool`).
    pub heat_haze: DetourTarget,
    /// Cutscene letterbox update (`0x141914670()`).
    pub cutscene_black_bars: DetourTarget,
    /// Letterbox active boolean flag (`0x1498C16D5`, `u8`).
    pub letterbox_active_rva: ImgRva,
    /// Letterbox normalized blend amount (`0x1498C16CC`, `f32`).
    pub letterbox_amount_rva: ImgRva,
    /// Letterbox top/bottom bar heights (`0x1498C16D8`, `[f32; 2]`).
    pub letterbox_heights_rva: ImgRva,
    /// Letterbox auxiliary active flag (`0x148012A2A`, `u8`).
    pub letterbox_flag_rva: ImgRva,
}

/// Verified `CLodScale::ResetSession` (`0x141DF5040`) persistence hook specification.
///
/// Retail `settings_apply` (`0x142243612`) writes user `lod_scale` (`settings[+0xD4]`) to
/// `0x14A15E200`, but `CLodScale::ResetSession` (`0x141DF5040`) unconditionally overwrites
/// `0x14A15E200..+0x0C` with `[1.0, 1.0, 1.0, 1.0]` on every save/session load, silently
/// collapsing user `lod_scale` back to `1.0`. Detouring `ResetSession` preserves any
/// non-default user `lod_scale` (`0.25..=4.0`) across session loads while remaining a
/// 100% NO-OP at stock `1.0`.
#[derive(Debug, Clone, Copy)]
pub struct LodScalePersistSpec {
    /// `CLodScale::ResetSession()` (`0x141DF5040`, 13B prologue with RIP fixup at `+9`).
    pub reset_session: DetourTarget,
    /// `vmovups xmmword ptr [rip + 0x083691AB], xmm0` (`0x141DF504D`) storing to `0x14A15E200`.
    pub store_verify_rva: ImgRva,
    pub store_verify_bytes: &'static [u8],
    /// Global `CLodScale` base (`0x14A15E200`, lane 0 = global `lod_scale` read by `0x14045F460`).
    pub lod_scale_rva: ImgRva,
}

/// Verified retail global sampler table & live rebuild routine (`0x142475F80`) specification.
///
/// Calling `sampler_rebuild_all()` (`0x142475F80`) on the render thread rebuilds every active
/// record in the 128-slot global sampler table (`0x1475B1EE8`, stride `0x24`, active byte `+0x00`)
/// through `CreateSamplerX`, making `aniso_16` and `texture_bias` apply live with zero restart
/// and zero overhead when unchanged.
#[derive(Debug, Clone, Copy)]
pub struct SamplerRebuildSpec {
    /// `sampler_rebuild_all()` (`0x142475F80`, `extern "system" fn()`).
    pub rebuild_all_rva: ImgRva,
    /// Leading 16 bytes of `0x142475F80` including `lea rbx, [rip + 0x0513BF5A]` -> `0x1475B1EE8`.
    pub rebuild_verify_bytes: &'static [u8],
    /// Global 128-entry sampler table (`0x1475B1EE8`, stride `0x24`, active byte at `+0x00`).
    pub table_base_rva: ImgRva,
    /// Slot count in `table_base_rva` (`0x80` = 128).
    pub table_slots: usize,
    /// Byte stride between adjacent sampler table entries (`0x24`).
    pub slot_stride: usize,
}

/// Verified clean-room Full-Rate Distant RT Shadows (`rt_distant_full`) hook specification
/// (`game_scarlett_master.exe` 1.0.2.1).
///
/// Retail `rt_shadow_targets_create(graphics_settings)` (`0x140CD0DA0`) reads
/// `*(u32*)(graphics_settings + 0x13C)` (`rt_directional_shadows`) solely at `0x140CD1F16`.
/// When zero, it allocates half-rate tile buffers and sets `g_rt_shadow_half_rate`
/// (`0x146B53208`) to `1` (`{2, 1}` checkerboard stride at `0x1435D7DA0`). When non-zero,
/// it allocates full-rate `1x1` distant shadow targets and clears `0x146B53208` to `0`.
/// Strict NO-OP when `rt_distant_full = off`.
#[derive(Debug, Clone, Copy)]
pub struct RtDistantFullSpec {
    /// `rt_shadow_targets_create(graphics_settings)` (`0x140CD0DA0`, 12B non-RIP push prologue).
    pub targets_create: DetourTarget,
    /// Sole read of `rt_directional_shadows` (`mov r12d, dword ptr [r14 + 0x13c]`) at `0x140CD1F16`.
    pub rt_dir_load_verify_rva: ImgRva,
    pub rt_dir_load_verify_bytes: &'static [u8],
    /// `test esi, esi; sete byte ptr [rip + 0x05E80FDE]` (`0x140CD2221`) -> `0x146B53208`.
    pub half_rate_store_verify_rva: ImgRva,
    pub half_rate_store_verify_bytes: &'static [u8],
    /// `rt_shadow_stride()` (`0x1435D7DA0`, 26B): returns `{1, 1}` when `[0x146B53208]==0`, else `{2, 1}`.
    pub stride_verify_rva: ImgRva,
    pub stride_verify_bytes: &'static [u8],
    /// Dispatch permutation bit reader (`0x1435D8D74`): `movzx eax, byte ptr [0x146B53208]`.
    pub dispatch_verify_rva: ImgRva,
    pub dispatch_verify_bytes: &'static [u8],
    /// Shadow resolve pass selector (`0x14142B8D6`): `movzx eax, byte ptr [0x146B53208]`.
    pub resolve_verify_rva: ImgRva,
    pub resolve_verify_bytes: &'static [u8],
    /// `.data` byte flag `g_rt_shadow_half_rate` (`0x146B53208`, stock `.data` byte = `1`).
    pub half_rate_flag_rva: ImgRva,
    /// Offset of `rt_directional_shadows` (`u32`) inside `graphics_settings` (`0x13C`).
    pub rt_dir_field_off: StructOff,
}

/// Verified clean-room GI Ultra Steady Probe Spacing Latch (`gi_probe_latch`) specification
/// (`game_scarlett_master.exe` 1.0.2.1).
///
/// Locks `g_gi_probe_base_spacing` (`0x146B4DC84`) and `g_gi_probe_clamp` (`0x146B4DC88`)
/// to the active safe GI Ultra Q3 spacing (`8` up to 1440p/1600p, `16` above the 16-bit
/// probe-index threshold) so dynamic probe-spacing drift / high-res target ping-pong
/// (`0x1453C8F10`) cannot destabilize GI Ultra. Strict NO-OP when off or GI < Ultra.
#[derive(Debug, Clone, Copy)]
pub struct GiProbeLatchSpec {
    /// Global `g_gi_probe_base_spacing` (`0x146B4DC84`, `u32`).
    pub probe_base_spacing_rva: ImgRva,
    /// Global `g_gi_probe_clamp` (`0x146B4DC88`, `u32`).
    pub probe_clamp_rva: ImgRva,
    /// `mov dword ptr [rip + 0x04C633DE], eax` (`0x141EEA8A0`) -> `0x146B4DC84`.
    pub base_store_verify_rva: ImgRva,
    pub base_store_verify_bytes: &'static [u8],
    /// `gi_probe_is_hires()` (`0x1453C8F10`, 16B): compares `[0x146B4DC88] < [0x146B4DC84]`.
    pub is_hires_verify_rva: ImgRva,
    pub is_hires_verify_bytes: &'static [u8],
    /// GI constant-buffer packer read (`0x143567216`): `mov ecx, dword ptr [0x146B4DC84]`.
    pub cb_read_verify_rva: ImgRva,
    pub cb_read_verify_bytes: &'static [u8],
}
