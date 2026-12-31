//! Byte-verified RAGE 9 ABI constants and host/HLSL structs for Project Solarius: RT Overdrive.
//!
//! Every descriptor-table byte offset, struct stride, buffer field offset, and shader hash in this
//! module was verified directly against extracted DXIL (`solarius_recon/*.ll`, `shaders.pgsp`),
//! `shaders/replace/34fb51b8a0312e82.compute.hlsl`, and `game_scarlett_master.exe` disassembly.
//!
//! # Verified Coordinate & Emissive Contracts
//! - **Camera-relative world space:** RAGE 9's Near/Far TLAS, `LightRecords[+0x00]`, and
//!   `srv_view_buf` (`table1 + 0x000`) reconstructed pixel positions (`cur_pos = view_ray * lin_depth`)
//!   are all camera-relative (`P_camrel = P_world - cam_world_pos`).
//! - **GPU-frame-synced world anchor & camera delta:**
//!   - `t12 + 0x6DC` (`IC_T12_CAM_ORIGIN_OFF`) holds `float3(clipmap_center_world - cam_world_pos)`,
//!     written by `game_scarlett_master.exe` `0x14525D1F1..0x14525D203` via `0x14525E810`
//!     (`[0x148d41d40] - [rsi + 0xf0]`) and subtracted from camera-relative positions in
//!     `a53a7977fe762268` (`L8020..L8032`, `L18463`, `L25387`, `L32298`). Thus
//!     `pos_clipmap = P_camrel - t12_cam_origin` provides a GPU-frame-synced world-locked grid space.
//!   - `cb_prev_vp_buf` (`table1 + 0x360` standard / `table1 + 0x380` wide, `+0x1A0..+0x1DF`) stores
//!     the 4x4 row-major matrix mapping current camera-relative `cur_pos` into previous-frame clip
//!     space (`34fb51b8a0312e82.compute.hlsl` `L314..L321`). Row 3 (`+0x1D0`) encodes
//!     `prev_VP_linear * (cam_world_cur - cam_world_prev)`, allowing exact GPU-frame-synced
//!     `cam_delta` recovery with zero CPU/GPU frame skew.
//! - **Sun direction sign:** `SunDir` at `sun_buf + 0x110` (`SUN_DIR_OFF`) points **from the sun
//!   toward the ground** (light travel direction). Confirmed in `1cd9bc634417a981_TL_PS`
//!   (`L2539..L2552`, `L2920..L2933`: `dot(N, -SunDir)`) and `a53a7977fe762268` (`L8181..L8194`,
//!   `L8335..L8350`: offsets shadow origin along `-SunDir`). Bounce shadow rays and `NdotL` MUST
//!   negate it (`L_toward_sun = -SunDir`).
//! - **World-space emissive & secondary table safety:** Across `173/175` binned RT material shaders
//!   in `shaders.pgsp` (`511b165e`, `4a55d212`, `6c86597c`, `d0130073`, etc.), the 48-byte secondary
//!   table lives at **`table0 + 0xA60` (`2656`)**, NOT `0x540` (`0x540` is an exposure scalar buffer
//!   read at `+0x04`/`+0x08` in `511b165e` `L31154..L31168`). Disassembly of `game_scarlett_master.exe`
//!   `0x144EE0570..0x144EE1138` proves `grcRtHitRecord[+0x5C..+0x73]` is a strictly flag-gated union
//!   (`flags0 & 0x4000` Beer-Lambert glass attenuation; `flags0 & 0x10000` dynamic palette/tint using
//!   `+0x6C * 48`; standard entities pack `(u8 << 24) | heap_slot_24bit` in `+0x6C` and `0xFFFFFFFF`
//!   null SRVs in `+0x64/+0x68`). There is **NO** universal emissive RGB field in `grcRtHitRecord` or
//!   the 48-byte secondary table; Pass 2 MUST gate any secondary-table lookup on `flags0` (`0x4000` /
//!   `0x10000`) and treat universal hit-record emissive as conservatively zero unless a verified
//!   per-class rule is active.

#![allow(dead_code)]

use core::mem::{align_of, offset_of, size_of};

// ---------------------------------------------------------------------------
// 1. User-facing Mode, Debug View, and Hook Classification
// ---------------------------------------------------------------------------

/// Opt-in quality mode for Project Solarius multi-bounce diffuse GI.
///
/// Defined directly in `pegasus-gpu` (Pre-flight Ruling #1: `pegasus-gpu` does
/// not depend on `pegasus-hle`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SolariusMode {
    /// Disabled (default): zero hooks fire, zero GPU allocations, zero runtime cost.
    #[default]
    Off = 0,
    /// High preset: 1 ray/pixel, 2 bounces.
    High = 1,
    /// Overdrive preset: 2 rays/pixel (RIS-merged), 4 bounces.
    Overdrive = 2,
}

impl SolariusMode {
    /// Converts a raw `u8` discriminant back into a [`SolariusMode`], defaulting
    /// unknown values safely to [`SolariusMode::Off`].
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::High,
            2 => Self::Overdrive,
            _ => Self::Off,
        }
    }

    /// Returns the `u8` wire/atomic discriminant.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Parses INI / environment string tokens case-insensitively.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "disabled" => Some(Self::Off),
            "high" | "1" | "2bounce" | "2-bounce" => Some(Self::High),
            "overdrive" | "2" | "4bounce" | "4-bounce" => Some(Self::Overdrive),
            _ => None,
        }
    }

    /// Canonical lowercase INI / telemetry string token.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::High => "high",
            Self::Overdrive => "overdrive",
        }
    }

    /// Returns `(rays_per_pixel, max_bounces)` for this quality tier.
    #[inline]
    pub const fn tuning(self) -> (u32, u32) {
        match self {
            Self::Off => (0, 0),
            Self::High => (1, 2),
            Self::Overdrive => (2, 4),
        }
    }
}

/// Isolation debug visualization mode controlled by `PEGASUS_SOLARIUS_DEBUG`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SolariusDebugView {
    /// Normal multi-bounce GI output (`exp_val * (E / pi)`).
    #[default]
    None = 0,
    /// Visualize first-hit decoded linear albedo `[0.02, 0.85]`.
    Albedo = 1,
    /// Visualize decoded world-space hit emissive contribution.
    Emissive = 2,
    /// Visualize directional Sky Probe cubemap miss radiance.
    Sky = 3,
    /// Visualize direct Next-Event Estimation (Sun + LightGrid RIS) on bounce 1.
    DirectNee = 4,
    /// Visualize bounce-only indirect illumination (excluding direct primary lighting).
    BounceOnly = 5,
    /// Visualize resolved SHaRC voxel hash cache radiance.
    Sharc = 6,
}

impl SolariusDebugView {
    /// Converts a raw `u32` uniform discriminant back into [`SolariusDebugView`].
    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Albedo,
            2 => Self::Emissive,
            3 => Self::Sky,
            4 => Self::DirectNee,
            5 => Self::BounceOnly,
            6 => Self::Sharc,
            _ => Self::None,
        }
    }

    /// Parses `PEGASUS_SOLARIUS_DEBUG` tokens case-insensitively, defaulting unknown
    /// values cleanly to [`SolariusDebugView::None`].
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "albedo" | "1" => Self::Albedo,
            "emissive" | "2" => Self::Emissive,
            "sky" | "3" => Self::Sky,
            "direct_nee" | "direct-nee" | "nee" | "4" => Self::DirectNee,
            "bounce_only" | "bounce-only" | "bounce" | "5" => Self::BounceOnly,
            "sharc" | "6" => Self::Sharc,
            _ => Self::None,
        }
    }

    /// Canonical lowercase token for telemetry / roundtrip checks.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Albedo => "albedo",
            Self::Emissive => "emissive",
            Self::Sky => "sky",
            Self::DirectNee => "direct_nee",
            Self::BounceOnly => "bounce_only",
            Self::Sharc => "sharc",
        }
    }
}

/// Hook category assigned to a compute shader hash at pipeline creation time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SolariusHookKind {
    /// Unrelated shader; fast-indirect coalescing stays untouched.
    #[default]
    None,
    /// `#4656` `CS_IrradianceCache_Shade`: captures `t12`, `LightRecords`, `LightColors`,
    /// `SkyCube0/1`, `SunBuf`, and `SunScale`.
    CaptureLightsAndSky,
    /// `#4781` binned RT material shaders & `#4666` `CS_ScreenProbes_TraceRays`: captures
    /// `grcRtHitRecord`, secondary 48 B table (`0xA60`), and live Near/Far TLAS slots.
    CaptureHitRecords,
    /// `#5046` `CS_ScreenProbes_TemporalResolve*`: runs Solarius Passes 1..4 post-`bind()` /
    /// pre-`Dispatch()` to write pre-exposed diffuse GI into `table1 + 0x1e0`.
    TemporalResolve,
}

// ---------------------------------------------------------------------------
// 2. Verified RAGE 9 Shader Hashes
// ---------------------------------------------------------------------------

/// `#4656` `CS_IrradianceCache_Shade` (`a53a7977fe762268_CS_IrradianceCache_Shade.ll`,
/// `passes.txt` `#4656` & `#4663`).
pub const IC_SHADE_HASH: &str = "a53a7977fe762268";

/// `#4666` `CS_ScreenProbes_TraceRays` (`f22a76fcb967ee59_CS_ScreenProbes_TraceRays.ll`).
/// Note: binds `grcRtHitRecord` at `table0 + 0x260` (`TRACE_RAYS_HIT_RECORDS_OFF`), not `0x480`.
pub const TRACE_RAYS_HASH: &str = "f22a76fcb967ee59";

/// Primary binned RT material shaders (`passes.txt` `#4780`, `#4781`, `#4848`, `#4868`) plus
/// `CS_ScreenProbes_TraceRays` (`f22a76fcb967ee59`) used to capture same-frame `grcRtHitRecord`
/// and `table0 + 0xA60` secondary table bindings.
pub const HIT_RECORD_CAPTURE_HASHES: &[&str] = &[
    "511b165e8c6f13f1", // passes.txt #4781 (0.129 ms dominant binned shader)
    "f22a76fcb967ee59", // CS_ScreenProbes_TraceRays (table0 + 0x260)
    "4a55d212cc63c4ad", // passes.txt #4780 (binned RT material shader)
    "6c86597c4a6c9c5a", // passes.txt #4868 (binned RT material shader)
    "d0130073bb6f7a7d", // passes.txt #4848 (0.012 ms binned RT material shader)
];

/// All verified `CS_ScreenProbes_TemporalResolve*` compute shader hashes discovered across
/// `shaders/replace/34fb51b8a0312e82.compute.hlsl` and an exhaustive scan of all 2,662 compute
/// shaders in `shaders.pgsp`.
///
/// - Standard 4 variants (`cb_prev_vp_buf = table1 + 0x360`, `cb_main_buf = table1 + 0x380`):
///   - `34fb51b8a0312e82` (active PS5 Pro / Series X variant, `passes.txt` `#5046`)
///   - `2fc5d11ece80c884` (`2,951` DXIL lines, `shaders.pgsp` promoted `t1+0x360` / `t1+0x380`)
///   - `5053352ac4370ca1` (`4,651` DXIL lines, `shaders.pgsp` promoted `t1+0x360` / `t1+0x380`)
///   - `2bed88a03a2f5558` (`4,794` DXIL lines, `shaders.pgsp` promoted `t1+0x360` / `t1+0x380`)
/// - Wide/extended 2 variants (`cb_prev_vp_buf = table1 + 0x380`, `cb_main_buf = table1 + 0x3a0`):
///   - `cf76630573822d04` (`8,325` DXIL lines, `shaders.pgsp` promoted `t1+0x380` / `t1+0x3a0`)
///   - `3b4f6eb5edb79848` (`8,349` DXIL lines, `shaders.pgsp` promoted `t1+0x380` / `t1+0x3a0`)
pub const TEMPORAL_RESOLVE_HASHES: &[&str] = &[
    "34fb51b8a0312e82",
    "2fc5d11ece80c884",
    "5053352ac4370ca1",
    "2bed88a03a2f5558",
    "cf76630573822d04",
    "3b4f6eb5edb79848",
];

/// Wide `CS_ScreenProbes_TemporalResolve*` variants whose `cb_prev_vp_buf` / `cb_main_buf`
/// descriptors are shifted by `+0x20` (`0x380` / `0x3a0` instead of `0x360` / `0x380`).
pub const TEMPORAL_RESOLVE_WIDE_HASHES: &[&str] = &["cf76630573822d04", "3b4f6eb5edb79848"];

// ---------------------------------------------------------------------------
// 3. Verified `#4656` (`a53a7977fe762268`) Lights, Sky, `t12`, & Sun Offsets
// ---------------------------------------------------------------------------

/// `table0 + 0x280` (`640`): `t12` RT/GI global config `ByteAddressBuffer` (stride `0x7FC`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L171..L190`.
pub const IC_T12_OFF: u64 = 0x280;

/// `table0 + 0x2e0` (`736`): `t13` secondary GI config `ByteAddressBuffer` (stride `0x800`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L1047..L1050`, `L5289`.
pub const IC_T13_OFF: u64 = 0x2e0;

/// `table0 + 0x320` (`800`): `LightRecords` `ByteAddressBuffer` (`512` B stride, up to `248` lights).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L1014..L1016`, `L9729..L9735`, `L9904`.
pub const IC_LIGHT_RECORDS_OFF: u64 = 0x320;

/// `table0 + 0x340` (`832`): Sun intensity scalar buffer (`f32` at `+0xB4`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L1011`, `L9440..L9494`.
pub const IC_SUN_SCALE_T0_OFF: u64 = 0x340;

/// `table0 + 0x360` (`864`): `LightColors` `ByteAddressBuffer` (`16` B stride, `rgb * w`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L1017..L1019`, `L9750..L9756`, `L12429..L12446`.
pub const IC_LIGHT_COLORS_OFF: u64 = 0x360;

/// `table0 + 0x8e0` (`2272`): Primary live Sky Probe `TextureCube<float4>`.
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L1051..L1054`, `L17824`, `L24731`, `L33776`.
pub const IC_SKY_CUBE0_OFF: u64 = 0x8e0;

/// `table0 + 0xa40` (`2624`): Secondary live Sky Probe `TextureCube<float4>`.
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L1044..L1046`, `L17908`, `L24813`, `L33777`.
pub const IC_SKY_CUBE1_OFF: u64 = 0xa40;

/// `table1 + 0x20` (`32`): Sun directional & color `ByteAddressBuffer` in `a53a7977fe762268`.
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L990..L992`, `L8016`, `L8171..L8184`, `L9413..L9565`.
pub const IC_SUN_BUF_T1_OFF: u64 = 0x20;

/// `t12 + 0x6DC` (`1756`, `float3`): Camera-relative clipmap origin (`clipmap_center_world - cam_world_pos`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L8020..L8032`, `L18463`, `L25387`, `L32298`;
/// `game_scarlett_master.exe` `0x14525CD3D..0x14525CD67`, `0x14525D1F1..0x14525D203`, `0x14525E810`.
pub const IC_T12_CAM_ORIGIN_OFF: u32 = 0x6dc;

/// `t12 + 0x6F0` (`1776`, `u32`): Active `LightRecords` count (`<= 248`).
/// Citation: `game_scarlett_master.exe` `0x14525CD84` (`0x14525E850` -> `0x1489096A0 + idx * 0x1F008`),
/// loads `dword [rax + 0x4]` and stores to `[t12 + 0x6F0]` at `0x14525D229`.
pub const IC_T12_LIGHT_COUNT_OFF: u32 = 0x6f0;

/// `t12 + 0x724` (`1828`, `f32`): Indirect emissive scale (`indirect_light_emissive_multiplier`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L650`; also `be14e72d` `L641`, `ba8d7e91` `L753`.
pub const IC_T12_EMISSIVE_MULT_OFF: u32 = 0x724;

/// `sun_buf + 0x110` (`272`, `float3`): Sun light travel direction **FROM sun TO ground**.
/// Negate (`-SunDir`) to obtain the vector pointing toward the sun!
/// Citation: `a53a7977fe762268` `L8181..L8194`, `L8335..L8350`; `1cd9bc634417a981_TL_PS` `L2539..L2552`.
pub const SUN_DIR_OFF: u32 = 0x110;

/// `sun_buf + 0x120` (`288`, `float3`): Indirect/GI sun travel direction (also negated: `dot(N, -dir)`).
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L9420..L9433`.
pub const SUN_GI_DIR_OFF: u32 = 0x120;

/// `sun_buf + 0x12C` (`300`, `float3`): Direct sun color.
/// Citation: `1cd9bc634417a981_TL_PS_PBR_MATERIAL_STANDARD.ll` `L2393..L2394`, `L2968`.
pub const SUN_DIRECT_COLOR_OFF: u32 = 0x12c;

/// `sun_buf + 0x13C` (`316`, `float3`): Indirect/GI sun color used by IrradianceCache shading.
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L9495..L9514`.
pub const SUN_GI_COLOR_OFF: u32 = 0x13c;

/// `sun_buf + 0x148` (`328`, `float3`): Sun tint/modulation vector (`lerp(1.0, tint, w)`).
/// Citation: `a53a7977fe762268` `L9543..L9568`; `1cd9bc634417a981_TL_PS` `L2484..L2528`.
pub const SUN_TINT_OFF: u32 = 0x148;

/// `sun_scale_buf + 0xB4` (`180`, `f32`): Scalar sun intensity multiplier from `table0 + 0x340`.
/// Citation: `a53a7977fe762268_CS_IrradianceCache_Shade.ll` `L9453..L9494`.
pub const SUN_SCALE_OFF: u32 = 0xb4;

/// Verified sign convention: `SunDir` at `SUN_DIR_OFF` points FROM the sun TO the ground.
/// Shaders MUST negate it (`-SunDir`) for toward-sun NEE shadow rays and `NdotL`.
pub const SUN_DIR_POINTS_FROM_SUN: bool = true;

/// Byte stride of each record in `LightRecords` (`shl 9`, `a53a7977` `L9904`).
pub const LIGHT_RECORD_STRIDE: u32 = 512;

/// Maximum `LightRecords` entries per frame buffer (`0x1F008 = 248 * 512 + 8`, `0x14525E85B`).
pub const LIGHT_RECORDS_MAX: u32 = 248;

/// Byte stride of each entry in `LightColors` (`shl 4`, `a53a7977` `L12429`).
pub const LIGHT_COLOR_STRIDE: u32 = 16;

/// Bitmask applied to `LightRecords[+0x10]` to index `LightColors` (`& 0x1FF`, `a53a7977` `L9932`, `L12429`).
pub const LIGHT_COLOR_INDEX_MASK: u32 = 0x1ff;

// ---------------------------------------------------------------------------
// 4. Verified Hit-Record, Secondary 48-Byte Table, & Bounce RayQuery Offsets
// ---------------------------------------------------------------------------

/// `table0 + 0x480` (`1152`): `grcRtHitRecord` array in `173/175` binned RT material shaders.
/// Citation: `511b165e8c6f13f1.ll` `L1290`, `4a55d212cc63c4ad.ll` `L1295`,
/// `6c86597c4a6c9c5a.ll` `L1255`, `d0130073bb6f7a7d.dxil.ll` `L1240`.
pub const HIT_RECORDS_OFF: u64 = 0x480;

/// `table0 + 0x260` (`608`): `grcRtHitRecord` array inside `f22a76fcb967ee59` (`CS_ScreenProbes_TraceRays`).
/// Citation: `f22a76fcb967ee59_CS_ScreenProbes_TraceRays.ll` `L629..L635`.
pub const TRACE_RAYS_HIT_RECORDS_OFF: u64 = 0x260;

/// Byte stride of `grcRtHitRecord` (`116` bytes = `0x74`).
/// Citation: `511b165e` `L1323/L29699/L30663`, `4a55d212` `L1328/L36736/L37695`,
/// `6c86597c` `L1289/L32777/L33744`, `f22a76fc` `L922/L1473/L1594`, `game_scarlett_master.exe` `0x144EE0570`.
pub const HIT_RECORD_STRIDE: u32 = 116;

/// `table0 + 0xA60` (`2656`): 48-byte secondary entity/material auxiliary table verified across
/// `173/175` binned RT material shaders (replaces unverified earlier `0x540` hypothesis; `0x540`
/// is an exposure scalar buffer at `511b165e` `L31154..L31168`).
/// Citation: `511b165e` `L2845/L2917/L30337/L30671`, `4a55d212` `L2938/L2818/L37372/L37703`,
/// `6c86597c` `L4222/L4052/L33419/L33752`, `d0130073` `L2876/L2890/L41651/L41980`.
pub const HIT_RECORD_SECONDARY_TABLE_OFF: u64 = 0xa60;

/// Byte stride of each record in the `table0 + 0xA60` secondary table (`48` bytes = `0x30`).
pub const HIT_RECORD_SECONDARY_STRIDE: u32 = 48;

/// Verified `grcRtHitRecord` field byte offsets (`game_scarlett_master.exe` `0x144EE0570..0x144EE1138`).
pub const HIT_RECORD_FLAGS0_OFF: u32 = 0x00;
pub const HIT_RECORD_FLAGS1_OFF: u32 = 0x04;
pub const HIT_RECORD_IB_SRV_OFF: u32 = 0x0c;
pub const HIT_RECORD_UV_VB_SRV_OFF: u32 = 0x10;
pub const HIT_RECORD_ALBEDO_SRV_OFF: u32 = 0x34;
pub const HIT_RECORD_AUX_OR_GLASS_IDX_OFF: u32 = 0x3c;
pub const HIT_RECORD_UV_XFORM_OFF: u32 = 0x44;
pub const HIT_RECORD_ALPHA_CUTOFF_OFF: u32 = 0x54;
pub const HIT_RECORD_ENTITY_WORD_OFF: u32 = 0x58;
/// Flag-gated union field (`0x144EE0B67`, `0x144EE0CE1`, `0x144EE112D`): ONLY an index into the
/// `table0 + 0xA60` 48-byte table when `(flags0 & HIT_RECORD_FLAG_DYNAMIC_TINT) != 0`!
pub const HIT_RECORD_SECONDARY_IDX_OFF: u32 = 0x6c;

/// `grcRtHitRecord.flags0` bit masks verified at `game_scarlett_master.exe` `0x144EE084E..0x144EE092B`.
pub const HIT_RECORD_FLAG_ALPHA_TEST: u32 = 0x0100;
pub const HIT_RECORD_FLAG_TRANSMISSIVE_GLASS: u32 = 0x4000;
pub const HIT_RECORD_FLAG_DYNAMIC_TINT: u32 = 0x10000;

/// Verified safety contract: `grcRtHitRecord[+0x5C..+0x73]` and `table0 + 0xA60` do NOT carry a
/// universal emissive RGB color across material classes. Pass 2 MUST NOT blindly dereference
/// `+0x6C * 48` on untagged hits.
pub const HIT_EMISSIVE_UNIVERSAL_AVAILABLE: bool = false;

/// Verified `TraceRayInline` instance mask (`0xDA = 218`) for bounce rays.
/// Citation: `f22a76fcb967ee59_CS_ScreenProbes_TraceRays.ll` `L778`, `L1157`, `L1288`.
pub const BOUNCE_INSTANCE_MASK: u32 = 0xda;

/// Verified `TraceRayInline` ray flags (`0x210 = 528`) for bounce rays.
/// Citation: `f22a76fcb967ee59_CS_ScreenProbes_TraceRays.ll` `L778`, `L1157`, `L1288`.
pub const BOUNCE_RAY_FLAGS: u32 = 0x210;

// ---------------------------------------------------------------------------
// 5. Verified `#5046` (`CS_ScreenProbes_TemporalResolve*`) Table Offsets
// ---------------------------------------------------------------------------

/// `table0 + 0xac0`: Hardware depth buffer `Texture2D<float4>` (`34fb51b8a0312e82.compute.hlsl` `L217`).
pub const TEMPORAL_DEPTH_T0_OFF: u64 = 0xac0;

/// `table0 + 0x740`: G-buffer surface flags `Texture2D<uint4>` (`34fb51b8a0312e82.compute.hlsl` `L241`).
pub const TEMPORAL_FLAGS_T0_OFF: u64 = 0x740;

/// `table0 + 0x2e0`: Exposure buffer `ByteAddressBuffer` (`float2(inv_exp, exp_val)` at `+0x00`, `L246`).
pub const TEMPORAL_EXP_T0_OFF: u64 = 0x2e0;

/// `table0 + 0x4c0`: Previous-frame exposure buffer `ByteAddressBuffer` (`1 / prev_exp` at `+0x00`).
/// Verified across all 6 `CS_ScreenProbes_TemporalResolve*` variants (`shaders.pgsp` DXIL +
/// `34fb51b8a0312e82.compute.hlsl` `L295, L441`).
pub const TEMPORAL_PREV_EXP_T0_OFF: u64 = 0x4c0;

/// `table0 + 0x820`: Motion vectors `Texture2D<float4>` across all 6 `TemporalResolve` variants.
pub const TEMPORAL_MV_T0_OFF: u64 = 0x820;

/// `table1 + 0x000`: `srv_view_buf` (`v_row0..2` at `+0x08/+0x18/+0x28`, `mv_scale` at `+0x4c`, `L215`).
pub const TEMPORAL_VIEW_T1_OFF: u64 = 0x000;

/// `table1 + 0x020`: Previous-frame linear depth `Texture2D<float4>` across all 6 `TemporalResolve` variants.
pub const TEMPORAL_PREV_DEPTH_T1_OFF: u64 = 0x020;

/// `table1 + 0x040`: 12-bit RGB8 octahedral normal `Texture2D<float4>` (`34fb51b8a0312e82.compute.hlsl` `L239`).
pub const TEMPORAL_NORMAL_T1_OFF: u64 = 0x040;

/// `table1 + 0x0c0`: Packed material word `Texture2D<uint4>` (`34fb51b8a0312e82.compute.hlsl` `L240`).
pub const TEMPORAL_MAT_T1_OFF: u64 = 0x0c0;

/// `table1 + 0x1c0`: Previous-frame octahedral normal `Texture2D<float4>` on standard 4 `TemporalResolve` variants.
pub const TEMPORAL_PREV_NORMAL_T1_OFF: u64 = 0x1c0;

/// `table1 + 0x1e0`: Previous-frame octahedral normal `Texture2D<float4>` on wide variants
/// (`cf76630573822d04`, `3b4f6eb5edb79848`; shifted `+0x20` by an extra material texture at `0x180`).
pub const TEMPORAL_WIDE_PREV_NORMAL_T1_OFF: u64 = 0x1e0;

/// `table1 + 0x1e0`: Pre-`TemporalResolve` diffuse GI input `Texture2D<float4>` on standard 4 variants (`L242`).
pub const TEMPORAL_IN_GI_T1_OFF: u64 = 0x1e0;

/// `table1 + 0x200`: Pre-`TemporalResolve` diffuse GI input `Texture2D<float4>` on wide variants
/// (`cf76630573822d04`, `3b4f6eb5edb79848`; verified in `shaders.pgsp` DXIL `L310` / `L307`).
pub const TEMPORAL_WIDE_IN_GI_T1_OFF: u64 = 0x200;

/// `table1 + 0x360`: `cb_prev_vp_buf` (480 B) on standard 4 `TemporalResolve` variants (`L314`).
pub const TEMPORAL_PREV_VP_T1_OFF: u64 = 0x360;

/// `table1 + 0x380`: `cb_main_buf` (528 B, active `dims.xyzw` at `+0x10`) on standard 4 variants (`L205`).
pub const TEMPORAL_CB_MAIN_T1_OFF: u64 = 0x380;

/// `table1 + 0x380`: `cb_prev_vp_buf` (480 B) on wide variants `cf76630573822d04` & `3b4f6eb5edb79848`.
pub const TEMPORAL_WIDE_PREV_VP_T1_OFF: u64 = 0x380;

/// `table1 + 0x3a0`: `cb_main_buf` (528 B) on wide variants `cf76630573822d04` & `3b4f6eb5edb79848`.
pub const TEMPORAL_WIDE_CB_MAIN_T1_OFF: u64 = 0x3a0;

/// Byte offset of active `float4 dims` (`width, height, 1/width, 1/height`) inside `cb_main_buf` (`L207`).
pub const TEMPORAL_CB_MAIN_DIMS_OFF: u32 = 0x10;

/// Byte offset of row 0 of `prev_vp` (`4 x float4` at `0x1a0..0x1df`) inside `cb_prev_vp_buf` (`L316..L319`).
pub const TEMPORAL_PREV_VP_ROW0_OFF: u32 = 0x1a0;

/// Byte offset of `v_row0` (`v_row0..2` at `0x08`, `0x18`, `0x28`) inside `srv_view_buf` (`L251..L253`).
pub const TEMPORAL_VIEW_ROW0_OFF: u32 = 0x08;

/// Byte offset of `float2 mv_scale` inside `srv_view_buf` (`L283`).
pub const TEMPORAL_VIEW_MV_SCALE_OFF: u32 = 0x4c;

// ---------------------------------------------------------------------------
// 6. Solarius Grid & SHaRC Constants
// ---------------------------------------------------------------------------

pub const LIGHTGRID_DIM_X: u32 = 64;
pub const LIGHTGRID_DIM_Y: u32 = 64;
pub const LIGHTGRID_DIM_Z: u32 = 32;
pub const LIGHTGRID_MAX_PER_CELL: u32 = 24;
pub const LIGHTGRID_CELL_COUNT: u32 = LIGHTGRID_DIM_X * LIGHTGRID_DIM_Y * LIGHTGRID_DIM_Z;
pub const LIGHTGRID_CELL_SIZE_M: f32 = 2.0;

pub const SHARC_CAPACITY: u32 = 524_288;
pub const SHARC_EMA_MAX_FRAMES: u16 = 5;
pub const SHARC_EVICT_FRAMES: u16 = 12;
pub const SHARC_BASE_CELL_SIZE_M: f32 = 0.5;

/// Invalid / unbound `ResourceDescriptorHeap` slot sentinel passed to HLSL.
pub const INVALID_HEAP_SLOT: u32 = u32::MAX;

/// Uniform `flags` bitmask constants in [`SolariusFrameUniforms::flags`].
pub const UNIFORM_FLAG_HAS_FAR_TLAS: u32 = 1 << 0;
pub const UNIFORM_FLAG_HAS_SKY_CUBE0: u32 = 1 << 1;
pub const UNIFORM_FLAG_HAS_SKY_CUBE1: u32 = 1 << 2;
pub const UNIFORM_FLAG_HAS_HIT_SECONDARY: u32 = 1 << 3;
pub const UNIFORM_FLAG_HAS_SUN_BUF: u32 = 1 << 4;
pub const UNIFORM_FLAG_HAS_T12: u32 = 1 << 5;
pub const UNIFORM_FLAG_HAS_SUN_SCALE: u32 = 1 << 6;
pub const UNIFORM_FLAG_TEMPORAL_WIDE_CB: u32 = 1 << 7;
pub const UNIFORM_FLAG_OUT_GI_PACK_9E5: u32 = 1 << 8;
pub const UNIFORM_FLAG_HAS_PREV_RESERVOIRS: u32 = 1 << 9;

// ---------------------------------------------------------------------------
// 7. Host <-> HLSL `#[repr(C)]` ABI Structs
// ---------------------------------------------------------------------------

/// 256-byte (16 x `float4`/`uint4`), 16-byte-aligned constant buffer uploaded to all
/// four Solarius compute passes (`solarius_lightgrid`, `solarius_trace_gi`,
/// `solarius_sharc_resolve`, `solarius_restir_spatial`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolariusFrameUniforms {
    // Row 0 (0x00..0x0F): active DRS sub-rect & backing texture dimensions
    pub dims: [u32; 2],
    pub full_dims: [u32; 2],

    // Row 1 (0x10..0x1F): reciprocal active dims, monotonic frame index, mode
    pub inv_dims: [f32; 2],
    pub frame_index: u32,
    pub mode: u32,

    // Row 2 (0x20..0x2F): sampling budget, debug isolation view, active view heap limit
    pub rays_per_pixel: u32,
    pub max_bounces: u32,
    pub debug_view: u32,
    pub heap_limit: u32,

    // Row 3 (0x30..0x3F): GPU-synced camera/clipmap origin + active LightRecords count
    pub cam_origin: [f32; 3],
    pub light_count: u32,

    // Row 4 (0x40..0x4F): GPU-synced camera translation delta + capability flags
    pub cam_delta: [f32; 3],
    pub flags: u32,

    // Row 5 (0x50..0x5F): normalized toward-sun direction (`-SunDir`) + sun scale
    pub sun_dir_toward: [f32; 3],
    pub sun_scale: f32,

    // Row 6 (0x60..0x6F): linear sun color + sky cubemap blend factor
    pub sun_color: [f32; 3],
    pub sky_blend: f32,

    // Row 7 (0x70..0x7F): captured #4656 & #4781/#4666 descriptor-table byte bases
    pub ic_table0_base: u32,
    pub ic_table1_base: u32,
    pub hit_table0_base: u32,
    pub hit_records_off: u32,

    // Row 8 (0x80..0x8F): #5046 TemporalResolve descriptor-table byte bases & CB offsets
    pub temporal_table0_base: u32,
    pub temporal_table1_base: u32,
    pub temporal_prev_vp_off: u32,
    pub temporal_cb_main_off: u32,

    // Row 9 (0x90..0x9F): resolved `t12` & `LightRecords` heap slots + byte offsets
    pub t12_slot: u32,
    pub t12_byte_base: u32,
    pub light_records_slot: u32,
    pub light_records_byte_base: u32,

    // Row 10 (0xA0..0xAF): resolved `LightColors` & `grcRtHitRecord` heap slots + byte offsets
    pub light_colors_slot: u32,
    pub light_colors_byte_base: u32,
    pub hit_records_slot: u32,
    pub hit_records_byte_base: u32,

    // Row 11 (0xB0..0xBF): resolved `table0+0xA60` secondary table & `SunBuf` slots + byte offsets
    pub hit_secondary_slot: u32,
    pub hit_secondary_byte_base: u32,
    pub sun_buf_slot: u32,
    pub sun_buf_byte_base: u32,

    // Row 12 (0xC0..0xCF): live Sky Probe cubemaps & previous-frame ReSTIR reservoir slot
    pub sky_cube0_slot: u32,
    pub sky_cube1_slot: u32,
    pub prev_reservoir_slot: u32,
    pub tlas_far_slot: u32,

    // Row 13 (0xD0..0xDF): Solarius transient/internal UAV/SRV heap slots
    pub out_gi_uav_slot: u32,
    pub lightgrid_slot: u32,
    pub reservoir_slot: u32,
    pub sharc_resolved_slot: u32,

    // Row 14 (0xE0..0xEF): SHaRC staging slot & hash-table tuning parameters
    pub sharc_staging_slot: u32,
    pub sharc_capacity: u32,
    pub sharc_cell_size: f32,
    pub sharc_ema_and_evict: u32,

    // Row 15 (0xF0..0xFF): LightGrid packed dims, cell size, & `SunScale` buffer slot
    pub lightgrid_dims: u32,
    pub lightgrid_cell_size: f32,
    pub sun_scale_slot: u32,
    pub sun_scale_byte_base: u32,
}

/// 48-byte pre-exposed ReSTIR GI reservoir exchanged between Pass 2 (`solarius_trace_gi`)
/// and Pass 4 (`solarius_restir_spatial`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolariusReservoir {
    /// Camera-relative first-bounce hit point `H_1` (FP32 for exact solid-angle Jacobian & visibility ray).
    pub sample_pos: [f32; 3],
    /// Packed 16x2 SNORM octahedral hit normal at `H_1` (`0` on sky miss).
    pub sample_normal_oct: u32,
    /// Packed `half4`: pre-exposed radiance (`rgb * exp_val`) + ray distance/flags.
    pub radiance_f16_packed: [u32; 2],
    /// RIS running weight sum `W_sum` / normalized weight `W`.
    pub weight_sum: f32,
    /// Scalar target PDF `p_hat` at the shading point.
    pub target_pdf: f32,
    /// Camera-relative primary surface position `X_0` for neighbor Jacobian evaluation.
    pub visible_pos: [f32; 3],
    /// Low 16 bits: sample count `M`; high 16 bits: validity / sky-miss flags.
    pub m_and_flags: u32,
}

/// 32-byte SHaRC (Spatial Hash Radiance Cache) slot layout shared by Pass 2 (inline staging
/// atomic deposit), Pass 3 (`solarius_sharc_resolve`), and Pass 2 tail reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolariusSharcSlot {
    /// 64-bit spatial + normal + LOD hash key (`0` = empty slot).
    pub hash_key: u64,
    /// Unexposed linear radiance RGB (resolved view) or fixed-point `u32` accumulators (staging view).
    pub radiance_rgb: [f32; 3],
    /// Resolved EMA sample count (`<= SHARC_EMA_MAX_FRAMES`) or staging atomic hit count.
    pub sample_count: u32,
    /// Last `frame_index` that touched this slot (evicted when age exceeds `SHARC_EVICT_FRAMES`).
    pub last_frame: u32,
    /// Voxel LOD & validity flags.
    pub flags: u32,
}

// Compile-time ABI layout guards matching HLSL cbuffer/StructuredBuffer byte offsets.
const _: () = {
    assert!(size_of::<SolariusFrameUniforms>() == 256);
    assert!(align_of::<SolariusFrameUniforms>() == 16);
    assert!(offset_of!(SolariusFrameUniforms, inv_dims) == 0x10);
    assert!(offset_of!(SolariusFrameUniforms, rays_per_pixel) == 0x20);
    assert!(offset_of!(SolariusFrameUniforms, cam_origin) == 0x30);
    assert!(offset_of!(SolariusFrameUniforms, cam_delta) == 0x40);
    assert!(offset_of!(SolariusFrameUniforms, sun_dir_toward) == 0x50);
    assert!(offset_of!(SolariusFrameUniforms, sun_color) == 0x60);
    assert!(offset_of!(SolariusFrameUniforms, ic_table0_base) == 0x70);
    assert!(offset_of!(SolariusFrameUniforms, temporal_table0_base) == 0x80);
    assert!(offset_of!(SolariusFrameUniforms, t12_slot) == 0x90);
    assert!(offset_of!(SolariusFrameUniforms, light_colors_slot) == 0xa0);
    assert!(offset_of!(SolariusFrameUniforms, hit_secondary_slot) == 0xb0);
    assert!(offset_of!(SolariusFrameUniforms, sky_cube0_slot) == 0xc0);
    assert!(offset_of!(SolariusFrameUniforms, out_gi_uav_slot) == 0xd0);
    assert!(offset_of!(SolariusFrameUniforms, sharc_staging_slot) == 0xe0);
    assert!(offset_of!(SolariusFrameUniforms, lightgrid_dims) == 0xf0);

    assert!(size_of::<SolariusReservoir>() == 48);
    assert!(offset_of!(SolariusReservoir, sample_normal_oct) == 0x0c);
    assert!(offset_of!(SolariusReservoir, radiance_f16_packed) == 0x10);
    assert!(offset_of!(SolariusReservoir, weight_sum) == 0x18);
    assert!(offset_of!(SolariusReservoir, visible_pos) == 0x20);
    assert!(offset_of!(SolariusReservoir, m_and_flags) == 0x2c);

    assert!(size_of::<SolariusSharcSlot>() == 32);
    assert!(offset_of!(SolariusSharcSlot, radiance_rgb) == 0x08);
    assert!(offset_of!(SolariusSharcSlot, sample_count) == 0x14);
    assert!(offset_of!(SolariusSharcSlot, last_frame) == 0x18);
    assert!(offset_of!(SolariusSharcSlot, flags) == 0x1c);
};

// ---------------------------------------------------------------------------
// 8. Pure Const-Safe Classification & Packing Helpers
// ---------------------------------------------------------------------------

#[inline]
const fn str_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
const fn slice_contains(list: &[&str], needle: &str) -> bool {
    let mut i = 0;
    while i < list.len() {
        if str_eq(list[i], needle) {
            return true;
        }
        i += 1;
    }
    false
}

/// Classifies a 16-hex RAGE compute shader hash into its Solarius hook role.
#[inline]
pub const fn classify_hook_hash(hash: &str) -> SolariusHookKind {
    if str_eq(hash, IC_SHADE_HASH) {
        SolariusHookKind::CaptureLightsAndSky
    } else if slice_contains(HIT_RECORD_CAPTURE_HASHES, hash) {
        SolariusHookKind::CaptureHitRecords
    } else if slice_contains(TEMPORAL_RESOLVE_HASHES, hash) {
        SolariusHookKind::TemporalResolve
    } else {
        SolariusHookKind::None
    }
}

/// Returns `true` if `hash` participates in any Solarius capture or injection hook.
/// Used by `HostPipeline` to precompute `has_solarius_hook` and exclude hooked shaders
/// from speculative indirect coalescing.
#[inline]
pub const fn is_solarius_hooked_hash(hash: &str) -> bool {
    !matches!(classify_hook_hash(hash), SolariusHookKind::None)
}

/// Returns the verified `table0` byte offset for `grcRtHitRecord` for a hit-record capture hash.
///
/// `f22a76fcb967ee59` (`CS_ScreenProbes_TraceRays`) binds hit records at `table0 + 0x260`;
/// all binned RT material shaders bind them at `table0 + 0x480`.
#[inline]
pub const fn hit_records_table0_off(hash: &str) -> u64 {
    if str_eq(hash, TRACE_RAYS_HASH) {
        TRACE_RAYS_HIT_RECORDS_OFF
    } else {
        HIT_RECORDS_OFF
    }
}

/// Returns the verified `(cb_prev_vp_t1_off, cb_main_t1_off)` byte offsets in `table1` for a
/// `CS_ScreenProbes_TemporalResolve*` shader hash.
#[inline]
pub const fn temporal_resolve_cb_offsets(hash: &str) -> (u64, u64) {
    if slice_contains(TEMPORAL_RESOLVE_WIDE_HASHES, hash) {
        (TEMPORAL_WIDE_PREV_VP_T1_OFF, TEMPORAL_WIDE_CB_MAIN_T1_OFF)
    } else {
        (TEMPORAL_PREV_VP_T1_OFF, TEMPORAL_CB_MAIN_T1_OFF)
    }
}

/// Returns the verified `table1` byte offset of the pre-`TemporalResolve` diffuse GI input
/// texture (`0x1e0` on standard 4 variants; `0x200` on wide variants `cf76630573822d04` and
/// `3b4f6eb5edb79848`).
#[inline]
pub const fn temporal_resolve_in_gi_offset(hash: &str) -> u64 {
    if slice_contains(TEMPORAL_RESOLVE_WIDE_HASHES, hash) {
        TEMPORAL_WIDE_IN_GI_T1_OFF
    } else {
        TEMPORAL_IN_GI_T1_OFF
    }
}

/// Returns the verified `table1` byte offset of the previous-frame octahedral normal texture
/// (`0x1c0` on standard 4 variants; `0x1e0` on wide variants `cf76630573822d04` and
/// `3b4f6eb5edb79848`).
#[inline]
pub const fn temporal_resolve_prev_normal_offset(hash: &str) -> u64 {
    if slice_contains(TEMPORAL_RESOLVE_WIDE_HASHES, hash) {
        TEMPORAL_WIDE_PREV_NORMAL_T1_OFF
    } else {
        TEMPORAL_PREV_NORMAL_T1_OFF
    }
}

/// Packs `(dim_x, dim_y, dim_z, max_per_cell)` into [`SolariusFrameUniforms::lightgrid_dims`].
#[inline]
pub const fn pack_lightgrid_dims(x: u32, y: u32, z: u32, max_per_cell: u32) -> u32 {
    (x & 0xff) | ((y & 0xff) << 8) | ((z & 0xff) << 16) | ((max_per_cell & 0xff) << 24)
}

/// Packs `(ema_max_frames, evict_frames)` into [`SolariusFrameUniforms::sharc_ema_and_evict`].
#[inline]
pub const fn pack_sharc_ema_evict(ema_max_frames: u16, evict_frames: u16) -> u32 {
    (ema_max_frames as u32) | ((evict_frames as u32) << 16)
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    #[test]
    fn solarius_uniforms_layout_and_alignment() {
        assert_eq!(size_of::<SolariusFrameUniforms>(), 256);
        assert_eq!(align_of::<SolariusFrameUniforms>(), 16);
        assert_eq!(size_of::<SolariusReservoir>(), 48);
        assert_eq!(size_of::<SolariusSharcSlot>(), 32);

        let packed_grid = pack_lightgrid_dims(
            LIGHTGRID_DIM_X,
            LIGHTGRID_DIM_Y,
            LIGHTGRID_DIM_Z,
            LIGHTGRID_MAX_PER_CELL,
        );
        assert_eq!(packed_grid & 0xff, 64);
        assert_eq!((packed_grid >> 8) & 0xff, 64);
        assert_eq!((packed_grid >> 16) & 0xff, 32);
        assert_eq!((packed_grid >> 24) & 0xff, 24);

        let packed_sharc = pack_sharc_ema_evict(SHARC_EMA_MAX_FRAMES, SHARC_EVICT_FRAMES);
        assert_eq!(packed_sharc & 0xffff, 5);
        assert_eq!((packed_sharc >> 16) & 0xffff, 12);
    }

    #[test]
    fn solarius_mode_tuning_and_parsing() {
        assert_eq!(SolariusMode::default(), SolariusMode::Off);
        assert_eq!(SolariusMode::Off.tuning(), (0, 0));
        assert_eq!(SolariusMode::High.tuning(), (1, 2));
        assert_eq!(SolariusMode::Overdrive.tuning(), (2, 4));

        for (raw, expected) in [
            ("off", SolariusMode::Off),
            ("OFF", SolariusMode::Off),
            ("0", SolariusMode::Off),
            ("high", SolariusMode::High),
            ("HIGH", SolariusMode::High),
            ("1", SolariusMode::High),
            ("2bounce", SolariusMode::High),
            ("2-bounce", SolariusMode::High),
            ("overdrive", SolariusMode::Overdrive),
            ("OverDrive", SolariusMode::Overdrive),
            ("2", SolariusMode::Overdrive),
            ("4bounce", SolariusMode::Overdrive),
            ("4-bounce", SolariusMode::Overdrive),
        ] {
            assert_eq!(SolariusMode::parse(raw), Some(expected), "raw={raw}");
        }
        assert_eq!(SolariusMode::parse("ultra"), None);

        for mode in [
            SolariusMode::Off,
            SolariusMode::High,
            SolariusMode::Overdrive,
        ] {
            assert_eq!(SolariusMode::from_u8(mode.as_u8()), mode);
            assert_eq!(SolariusMode::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(SolariusMode::from_u8(99), SolariusMode::Off);
    }

    #[test]
    fn solarius_hook_hash_classification() {
        assert_eq!(
            classify_hook_hash(IC_SHADE_HASH),
            SolariusHookKind::CaptureLightsAndSky
        );
        assert!(is_solarius_hooked_hash(IC_SHADE_HASH));

        for &h in HIT_RECORD_CAPTURE_HASHES {
            assert_eq!(
                classify_hook_hash(h),
                SolariusHookKind::CaptureHitRecords,
                "hash={h}"
            );
            assert!(is_solarius_hooked_hash(h));
        }
        assert_eq!(hit_records_table0_off("511b165e8c6f13f1"), 0x480);
        assert_eq!(hit_records_table0_off("4a55d212cc63c4ad"), 0x480);
        assert_eq!(hit_records_table0_off("6c86597c4a6c9c5a"), 0x480);
        assert_eq!(hit_records_table0_off("d0130073bb6f7a7d"), 0x480);
        assert_eq!(hit_records_table0_off("f22a76fcb967ee59"), 0x260);

        for &h in TEMPORAL_RESOLVE_HASHES {
            assert_eq!(
                classify_hook_hash(h),
                SolariusHookKind::TemporalResolve,
                "hash={h}"
            );
            assert!(is_solarius_hooked_hash(h));
        }
        assert_eq!(
            temporal_resolve_cb_offsets("34fb51b8a0312e82"),
            (0x360, 0x380)
        );
        assert_eq!(
            temporal_resolve_cb_offsets("2fc5d11ece80c884"),
            (0x360, 0x380)
        );
        assert_eq!(
            temporal_resolve_cb_offsets("5053352ac4370ca1"),
            (0x360, 0x380)
        );
        assert_eq!(
            temporal_resolve_cb_offsets("2bed88a03a2f5558"),
            (0x360, 0x380)
        );
        assert_eq!(
            temporal_resolve_cb_offsets("cf76630573822d04"),
            (0x380, 0x3a0)
        );
        assert_eq!(
            temporal_resolve_cb_offsets("3b4f6eb5edb79848"),
            (0x380, 0x3a0)
        );
        for &h in [
            "34fb51b8a0312e82",
            "2fc5d11ece80c884",
            "5053352ac4370ca1",
            "2bed88a03a2f5558",
        ]
        .iter()
        {
            assert_eq!(temporal_resolve_in_gi_offset(h), 0x1e0, "hash={h}");
            assert_eq!(temporal_resolve_prev_normal_offset(h), 0x1c0, "hash={h}");
        }
        for &h in ["cf76630573822d04", "3b4f6eb5edb79848"].iter() {
            assert_eq!(temporal_resolve_in_gi_offset(h), 0x200, "hash={h}");
            assert_eq!(temporal_resolve_prev_normal_offset(h), 0x1e0, "hash={h}");
        }

        for unrelated in ["", "7c649c422f6208e4", "deadbeefcafebabe", "34fb51b8"] {
            assert_eq!(
                classify_hook_hash(unrelated),
                SolariusHookKind::None,
                "unrelated={unrelated}"
            );
            assert!(!is_solarius_hooked_hash(unrelated));
        }
    }

    #[test]
    fn solarius_debug_view_parsing() {
        for (raw, expected) in [
            ("", SolariusDebugView::None),
            ("none", SolariusDebugView::None),
            ("0", SolariusDebugView::None),
            ("albedo", SolariusDebugView::Albedo),
            ("ALBEDO", SolariusDebugView::Albedo),
            ("emissive", SolariusDebugView::Emissive),
            ("sky", SolariusDebugView::Sky),
            ("direct_nee", SolariusDebugView::DirectNee),
            ("direct-nee", SolariusDebugView::DirectNee),
            ("nee", SolariusDebugView::DirectNee),
            ("bounce_only", SolariusDebugView::BounceOnly),
            ("bounce-only", SolariusDebugView::BounceOnly),
            ("bounce", SolariusDebugView::BounceOnly),
            ("sharc", SolariusDebugView::Sharc),
            ("unknown_value", SolariusDebugView::None),
        ] {
            assert_eq!(SolariusDebugView::parse(raw), expected, "raw={raw}");
        }

        for view in [
            SolariusDebugView::None,
            SolariusDebugView::Albedo,
            SolariusDebugView::Emissive,
            SolariusDebugView::Sky,
            SolariusDebugView::DirectNee,
            SolariusDebugView::BounceOnly,
            SolariusDebugView::Sharc,
        ] {
            assert_eq!(SolariusDebugView::parse(view.as_str()), view);
            assert_eq!(SolariusDebugView::from_u32(view as u32), view);
        }
    }

    #[test]
    fn solarius_verified_abi_constants_invariants() {
        // #4656 IrradianceCache_Shade offsets & sun sign contract
        assert_eq!(IC_T12_OFF, 0x280);
        assert_eq!(IC_T13_OFF, 0x2e0);
        assert_eq!(IC_LIGHT_RECORDS_OFF, 0x320);
        assert_eq!(IC_SUN_SCALE_T0_OFF, 0x340);
        assert_eq!(IC_LIGHT_COLORS_OFF, 0x360);
        assert_eq!(IC_SKY_CUBE0_OFF, 0x8e0);
        assert_eq!(IC_SKY_CUBE1_OFF, 0xa40);
        assert_eq!(IC_SUN_BUF_T1_OFF, 0x20);
        assert_eq!(IC_T12_CAM_ORIGIN_OFF, 0x6dc);
        assert_eq!(IC_T12_LIGHT_COUNT_OFF, 0x6f0);
        assert_eq!(IC_T12_EMISSIVE_MULT_OFF, 0x724);
        assert_eq!(SUN_DIR_OFF, 0x110);
        assert_eq!(SUN_GI_DIR_OFF, 0x120);
        assert_eq!(SUN_DIRECT_COLOR_OFF, 0x12c);
        assert_eq!(SUN_GI_COLOR_OFF, 0x13c);
        assert_eq!(SUN_TINT_OFF, 0x148);
        assert_eq!(SUN_SCALE_OFF, 0xb4);
        const { assert!(SUN_DIR_POINTS_FROM_SUN) };
        assert_eq!(LIGHT_RECORD_STRIDE, 512);
        assert_eq!(LIGHT_RECORDS_MAX, 248);
        assert_eq!(LIGHT_COLOR_STRIDE, 16);
        assert_eq!(LIGHT_COLOR_INDEX_MASK, 0x1ff);

        // Hit records & verified 0xA60 48-byte secondary table + emissive safety contract
        assert_eq!(HIT_RECORDS_OFF, 0x480);
        assert_eq!(TRACE_RAYS_HIT_RECORDS_OFF, 0x260);
        assert_eq!(HIT_RECORD_STRIDE, 116);
        assert_eq!(HIT_RECORD_SECONDARY_TABLE_OFF, 0xa60);
        assert_eq!(HIT_RECORD_SECONDARY_STRIDE, 48);
        const { assert!(!HIT_EMISSIVE_UNIVERSAL_AVAILABLE) };
        assert_eq!(BOUNCE_INSTANCE_MASK, 0xda);
        assert_eq!(BOUNCE_RAY_FLAGS, 0x210);

        // #5046 TemporalResolve offsets
        assert_eq!(TEMPORAL_DEPTH_T0_OFF, 0xac0);
        assert_eq!(TEMPORAL_FLAGS_T0_OFF, 0x740);
        assert_eq!(TEMPORAL_EXP_T0_OFF, 0x2e0);
        assert_eq!(TEMPORAL_PREV_EXP_T0_OFF, 0x4c0);
        assert_eq!(TEMPORAL_MV_T0_OFF, 0x820);
        assert_eq!(TEMPORAL_VIEW_T1_OFF, 0x000);
        assert_eq!(TEMPORAL_PREV_DEPTH_T1_OFF, 0x020);
        assert_eq!(TEMPORAL_NORMAL_T1_OFF, 0x040);
        assert_eq!(TEMPORAL_MAT_T1_OFF, 0x0c0);
        assert_eq!(TEMPORAL_PREV_NORMAL_T1_OFF, 0x1c0);
        assert_eq!(TEMPORAL_WIDE_PREV_NORMAL_T1_OFF, 0x1e0);
        assert_eq!(TEMPORAL_IN_GI_T1_OFF, 0x1e0);
        assert_eq!(TEMPORAL_WIDE_IN_GI_T1_OFF, 0x200);
        assert_eq!(TEMPORAL_PREV_VP_T1_OFF, 0x360);
        assert_eq!(TEMPORAL_CB_MAIN_T1_OFF, 0x380);
        assert_eq!(TEMPORAL_WIDE_PREV_VP_T1_OFF, 0x380);
        assert_eq!(TEMPORAL_WIDE_CB_MAIN_T1_OFF, 0x3a0);
        assert_eq!(TEMPORAL_CB_MAIN_DIMS_OFF, 0x10);
        assert_eq!(TEMPORAL_PREV_VP_ROW0_OFF, 0x1a0);
        assert_eq!(TEMPORAL_VIEW_ROW0_OFF, 0x08);
        assert_eq!(TEMPORAL_VIEW_MV_SCALE_OFF, 0x4c);
    }
}
