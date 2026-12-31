//! Title graphics and runtime settings catalog for `settings.ini` and the `F1`
//! Settings Menu (`pegasus_hle::settings`).
//!
//! Describes the `0x6F8`-byte native RAGE settings block layout, value types,
//! selectable choices, live-vs-restart application semantics, and `PEGASUS_*`
//! environment variable overrides.

/// Byte size of the title's native graphics settings block (`0x6F8`).
pub const BLOCK_SIZE: usize = 1784;

type BlockOffset = usize;
type LabelStr = &'static str;
type ChoiceVal = f64;
type ChoiceSlice = &'static [OptionChoice];
type EnvKey = Option<&'static str>;

/// Storage representation of a field inside the title's `0x6F8`-byte settings block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    Bool, // 1-byte boolean flag (0 or 1)
    U32,  // 32-bit unsigned integer
    I32,  // 32-bit signed integer / enum index
    F32,  // IEEE-754 single-precision float
}

/// Public compatibility alias for [`FieldKind`].
pub use FieldKind as Kind;

/// Backing destination controlled by an [`OptionSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingTarget {
    /// Single typed field stored at `at` bytes inside the native settings block.
    Field { at: BlockOffset, kind: FieldKind },
    /// Explicit internal render resolution `(w, h)` (`0` = follow `UpscalerScale`).
    RenderResolution, // layer-owned render resolution override
    /// Render scale while DLSS, FSR or XeSS answers the title's upscaler.
    UpscalerScale, // layer-owned upscaler quality preset
    /// NVIDIA Reflex low-latency mode (`pegasus_gpu::reflex`): 0 off, 1 on, 2 boost.
    Reflex, // layer-owned low-latency pacing mode
    /// Upscaler backend (`pegasus_gpu::dlss`): 0 title's own, 1 DLSS, 2 FSR, 3 XeSS.
    Upscaler, // layer-owned upscaler backend selector
    /// DLSS upscaler model preset (`pegasus_gpu::dlss`): 0 Auto, 1 CNN (E), 2 Transformer (M).
    UpscalerModel, // layer-owned DLSS model preset
    /// DLSS Ray Reconstruction in place of DLSS Super Resolution (`pegasus_gpu::dlss`): 0 off, 1 on.
    RayReconstruction, // layer-owned DLSS-RR toggle
    /// Clean-room Raw Reflections ("Beer RR") pre-denoiser bypass for DLSS-RR (`pegasus_gpu::rr`): 0 off, 1 on.
    /// Defaults to On whenever Ray Reconstruction is On; strict NO-OP when Ray Reconstruction is Off.
    RawReflections,
    /// Clean-room High-Res CSM resolution override (`0` = Stock, `2048`, `3072`, `4096`).
    CsmResolution,
    /// Clean-room PSSM cascade split lambda override (`0.0` = Stock, `0.78`, `0.85`).
    CsmCascadeLambda,
    /// Native NVIDIA DLSS 5 Neural Rendering master toggle (`pegasus_gpu::dlssnr`): 0 off, 1 on.
    DlssNr,
    /// DLSS 5 Neural Rendering weight preset (`pegasus_gpu::dlssnr`): 2 Fast (Preset B FP8), 1 Quality (Preset A).
    DlssNrPreset,
    /// DLSS 5 Neural Rendering working resolution scale (`pegasus_gpu::dlssnr`): 0.50..=1.00.
    DlssNrScale,
    /// DLSS 5 Neural Rendering style grade (`pegasus_gpu::dlssnr`): 0 Natural, 1 Cinematic, 2 Vivid.
    DlssNrStyle,
    /// DLSS 5 Neural Rendering output blend intensity (`pegasus_gpu::dlssnr`): 0.25..=1.00.
    DlssNrIntensity,
    /// Post-upscale sharpening strength (`pegasus_gpu::sharpen`): 0.0 to 1.0.
    Sharpening, // layer-owned sharpening intensity
    /// Live exposure brightness offset in EV (`pegasus_gpu::planes`): -2.0 to +2.0.
    Exposure, // layer-owned exposure EV bias
    /// Master frame generation switch (`pegasus_gpu::dlssfg`): 0 off, 1 on.
    FrameGenerationEnabled, // layer-owned FG master toggle
    /// Generated frames multiplier (`pegasus_gpu::dlssfg`): 1 (2x) to 5 (6x).
    FrameGeneration, // layer-owned FG multiplier
    /// Frame generator backend (`pegasus_gpu::dlssfg`): 1 DLSS, 2 FSR, 3 XeSS.
    FrameGenerator, // layer-owned FG backend selector
    /// Startup profile. Series X = 0, Series S = 1, PS5 Pro = 2.
    ConsoleProfile,
    /// Master host DXR 1.1 ray tracing toggle (`pegasus_gpu::rt`): 1 on (Series X default), 0 off (opt-out).
    RayTracing,
    /// Streamed texture mip-drop levels (`pegasus_gpu::cardmem`): 0 to 2.
    TextureDetail, // layer-owned mip-drop bias
    /// High-VRAM Resident Mode (`pegasus_gpu::resident`): 0 off, 1 on (requires >= 20 GiB VRAM).
    HighVramResident, // layer-owned 24 GB+ VRAM residency toggle
    /// Section 4.5 Pure DXR 1.2 RT Water Reflections plug-in (`pegasus_gpu::omnissiah_rt_plugins`): 0 off, 1 on.
    FgRtWater,
    /// Section 4.5 Full-Rate RT Local Lights & Directional RT Shadows plug-in (`pegasus_gpu::omnissiah_rt_plugins`): 0 off, 1 on.
    FgRtLights,
    /// Display language for PegasusVI UI and advisor (`pegasus_core::i18n`).
    Language, // layer-owned UI locale
    /// Performance HUD visibility (`pegasus_gpu::overlay::perf`): 0 off, 1 on.
    PerfOverlay, // layer-owned F2 HUD toggle
    /// Performance HUD style (`pegasus_gpu::overlay::perf`): 0 simple, 1 medium, 2 extended.
    OverlayStyle, // layer-owned F2 HUD layout style
    /// Augur Sentinel live visual flicker/pop-in/draw-error forensic tracer (`pegasus_gpu::sentinel`): 0 off (default), 1 on.
    VisualSentinel, // layer-owned zero-overhead-when-off anomaly tracer
    /// PegasusVI Inquisitor live CPU/GPU/shader/lock stall & hitch autopsier (`pegasus_core::inquisitor`): 0 off (default), 1 on.
    InquisitorMode, // layer-owned zero-overhead-when-off engine watchdog & dossier writer
    /// Inquisitor Pause-on-Anomaly 1-frame deep GPU autopsy freeze (`pegasus_core::inquisitor`): 0 off (default), 1 on.
    InquisitorPause, // bounded <= 2.5s frame-boundary autopsy freeze
    /// Inquisitor adaptive hitch/stall sensitivity (`pegasus_core::inquisitor`): 0 strict, 1 standard (default), 2 relaxed.
    InquisitorSensitivity, // adaptive threshold curve for hitch detection
    /// Fraction of the scene visible through menus, in percentage points.
    MenuTransparency,
    /// Fraction of the scene visible through the F2 performance HUD, in percentage points.
    HudTransparency,
    /// HDR10 output (`pegasus_gpu::hdr`): 0 off (SDR, the Series X default), 1 on.
    Hdr10, // layer-owned HDR10 swap chain + two-plane composition
    /// UI / HUD paper white over the HDR10 world plane in nits (`pegasus_gpu::hdr`).
    HdrPaperWhite, // layer-owned live UI plane brightness
    /// Peak luminance handed to the title's HDR tone mapper (`0` = Auto from EDID).
    HdrPeakNits, // layer-owned peak override
    /// Two `u32` fields inside the title's settings block: output width and height.
    OutputSize {
        width_at: BlockOffset,
        height_at: BlockOffset,
    },
    /// Relative gameplay view width in percent, read once by the camera hook installer.
    GameplayViewWidth,
    /// HUD placement for extended outputs. Auto leaves the native layout untouched.
    HudSafeframe,
    /// WarpForge Reflex 2 Frame Warp master switch (`pegasus_gpu::latewarp`): 0 off (default), 1 on.
    FrameWarp,
    /// WarpForge Frame Warp backend (`pegasus_gpu::latewarp`): 0 Auto, 1 Native, 2 NVIDIA LateWarp.
    WarpBackend,
    /// WarpForge Frame Warp predictive `Draw Ahead` (`0.00..=1.00`, default `0.50`).
    WarpDrawAhead,
    /// WarpForge Frame Warp `Input Delay` lookback in ms (`0.0..=10.0`, default `0.0`).
    WarpInputDelay,
    /// WarpForge Frame Warp angular sensitivity multiplier (`0.25..=2.00`, default `1.00`).
    WarpSensitivity,
    /// Live `CTimecycle` PC visual dial (`pegasus_game::timecycle` + `pegasus_hle::timecycle`).
    Timecycle(crate::timecycle::TimecycleDial),
    /// Upscaler mip-streaming scale boost (`min(out_w/render_w, 2.0)`, default `off` = stock).
    UpscalerMipScale,
    /// Bypasses RAGE's `28 m/s` fast-driving texture mip-upgrade freeze (default `off` = stock).
    FastDriveMipPopIn,
    /// Opt-out zero-shader CPU Vignette toggle (`+0x0067_E110`, default `on` = stock).
    PostFxVignette,
    /// Opt-out zero-shader Screen Dark Edges toggle (`+0x025F_2A60`, default `on` = stock).
    PostFxDarkEdges,
    /// Opt-out zero-shader Lens Flare toggle (`+0x0049_4DCB`, default `on` = stock).
    PostFxLensFlare,
    /// Opt-out zero-shader Heat Haze toggle (`+0x00AA_1290`, default `on` = stock).
    PostFxHeatHaze,
    /// Opt-out zero-shader Cutscene Black Bars toggle (`+0x0191_4670`, default `on` = stock).
    CutsceneBlackBars,
    /// Opt-in PC Ultra / High-End PC streaming & LOD 4x preset bundle (`off` = pure console stock).
    HighEndPcPreset,
    /// Forced 16x anisotropic filtering override for linear/aniso samplers (`pegasus_gpu::sampler`, `off` = stock).
    Aniso16,
    /// Live sampler mip bias override (`stock`, `auto` Nyquist upscaler curve, or `-3.0..=+2.0`; `pegasus_gpu::sampler`).
    TextureBias,
    /// Opt-in full-rate distant RT shadows (`0x140CD0DA0` / `0x146B53208`, `off` = stock half-rate).
    RtDistantFull,
    /// Opt-in GI Ultra steady probe spacing latch (`0x146B4DC84` / `0x146B4DC88`, `off` = stock).
    GiProbeLatch,
    /// Opt-in clean-room Standalone RTAO inline RayQuery compute pass (`pegasus_gpu::rt_rtao`, `off` = stock).
    RtaoEnabled,
    /// Standalone RTAO quality tier (`performance`, `balanced`, `quality`; `pegasus_gpu::rt_rtao`).
    RtaoQuality,
    /// Opt-in Project Solarius multi-bounce RT diffuse GI (`off`, `high`, `overdrive`; `pegasus_gpu::rt_solarius`).
    SolariusGi,
    /// HDR10 tone-mapper selection (`game`, `neutral`, `filmic`; `pegasus_gpu::hdr`).
    HdrToneMapper,
}

/// Public compatibility alias for [`SettingTarget`].
pub use SettingTarget as Target;

impl SettingTarget {
    /// Human-readable description of the default value for layer-owned options
    /// (`None` when stored directly inside the title's native settings block).
    pub const fn layer_default(self) -> Option<LabelStr> {
        match self {
            Self::Field { .. } | Self::OutputSize { .. } => None,
            Self::RenderResolution | Self::UpscalerModel | Self::Language => Some("auto"),
            Self::Upscaler | Self::FrameGenerator => Some("DLSS where available, else FSR"),
            Self::RayReconstruction
            | Self::DlssNr
            | Self::Sharpening
            | Self::FrameGenerationEnabled
            | Self::HighVramResident
            | Self::FgRtWater
            | Self::FgRtLights
            | Self::Hdr10
            | Self::PerfOverlay
            | Self::VisualSentinel
            | Self::InquisitorMode
            | Self::InquisitorPause
            | Self::FrameWarp
            | Self::UpscalerMipScale
            | Self::FastDriveMipPopIn
            | Self::HighEndPcPreset
            | Self::Aniso16
            | Self::RtDistantFull
            | Self::GiProbeLatch
            | Self::RtaoEnabled
            | Self::SolariusGi => Some("off"),
            Self::TextureBias => Some("stock"),
            Self::RtaoQuality => Some("balanced"),
            Self::HdrToneMapper => Some("game"),
            Self::InquisitorSensitivity => Some("standard"),
            Self::WarpBackend => Some("auto"),
            Self::WarpDrawAhead => Some("0.50"),
            Self::WarpInputDelay => Some("0.0 ms"),
            Self::WarpSensitivity => Some("1.00"),
            Self::DlssNrPreset => Some("fast"),
            Self::DlssNrScale => Some("67%"),
            Self::DlssNrStyle => Some("natural"),
            Self::DlssNrIntensity => Some("100%"),
            Self::HdrPaperWhite => Some("203"),
            Self::HdrPeakNits => Some("auto"),
            Self::RawReflections
            | Self::PostFxVignette
            | Self::PostFxDarkEdges
            | Self::PostFxLensFlare
            | Self::PostFxHeatHaze
            | Self::CutsceneBlackBars => Some("on"),
            Self::CsmResolution | Self::CsmCascadeLambda => Some("stock"),
            Self::UpscalerScale => Some("quality"),
            Self::Exposure => Some("0.0 EV"),
            Self::Reflex | Self::RayTracing => Some("on"),
            Self::FrameGeneration => Some("2x"),
            Self::ConsoleProfile => Some("series-x"),
            Self::TextureDetail => Some("full"),
            Self::OverlayStyle => Some("extended"),
            Self::MenuTransparency | Self::HudTransparency => Some("50"),
            Self::GameplayViewWidth => Some("100"),
            Self::HudSafeframe => Some("auto"),
            Self::Timecycle(_) => Some("console_default"),
        }
    }

    /// Returns `true` when this target writes directly into the title's native settings block.
    pub const fn writes_title_block(self) -> bool {
        matches!(self, Self::Field { .. } | Self::OutputSize { .. })
    }
}

/// Packs `(w, h)` into a single exact `f64` for [`SettingTarget::OutputSize`].
pub const fn pack_size(w: u32, h: u32) -> f64 {
    (((w as u64) << 16).wrapping_add(h as u64)) as f64
}

/// Public compatibility alias for [`pack_size`].
pub use pack_size as size;

/// Unpacks a `(width, height)` pair previously encoded with [`pack_size`].
pub fn unpack_size(packed: f64) -> (u32, u32) {
    let raw = packed as u64;
    ((raw >> 16) as u32, (raw & 0xFFFF) as u32)
}

/// Public compatibility alias for [`unpack_size`].
pub use unpack_size as size_of;

/// When a modified setting takes effect in the running title.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyTiming {
    Now,             // applies immediately on the live frame
    Reset,           // applies live via the title's renderer frame reset
    Start(LabelStr), // requires relaunching the title for the stated reason
}

/// Public compatibility alias for [`ApplyTiming`].
pub use ApplyTiming as When;

/// Category tab in the `F1` Settings Menu and section header in `settings.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuTab {
    Display,  // resolution, upscaler, FG, Reflex, FPS cap
    Overlay,  // performance HUD and language
    Graphics, // primary visual quality tiers
    Advanced, // fine-grained engine & streaming controls
}

/// Public compatibility alias for [`MenuTab`].
pub use MenuTab as Page;

impl MenuTab {
    pub const ALL: [Self; 4] = [Self::Display, Self::Overlay, Self::Graphics, Self::Advanced];
}

/// One selectable value offered for an [`OptionSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionChoice {
    pub text: LabelStr,
    pub value: ChoiceVal,
}

/// Public compatibility alias for [`OptionChoice`].
pub type Choice = OptionChoice;

/// Complete metadata for one configurable option in `settings.ini` and the `F1` menu.
#[derive(Debug, Clone, Copy)]
pub struct OptionSpec {
    pub key: LabelStr,
    pub page: MenuTab,
    pub label: LabelStr,
    pub about: LabelStr,
    pub target: SettingTarget,
    pub choices: ChoiceSlice,
    pub when: ApplyTiming,
    pub env: EnvKey,
}

/// Public compatibility alias for [`OptionSpec`].
pub type Setting = OptionSpec;

const fn opt(text: LabelStr, value: ChoiceVal) -> OptionChoice {
    OptionChoice { text, value }
}

const fn res_opt(text: LabelStr, w: u32, h: u32) -> OptionChoice {
    OptionChoice {
        text,
        value: pack_size(w, h),
    }
}

const WARP_BACKEND_CHOICES: &[OptionChoice] =
    &[opt("auto", 0.0), opt("native", 1.0), opt("nvidia", 2.0)];
const WARP_DRAW_AHEAD_CHOICES: &[OptionChoice] = &[
    opt("0.00", 0.00),
    opt("0.05", 0.05),
    opt("0.10", 0.10),
    opt("0.15", 0.15),
    opt("0.20", 0.20),
    opt("0.25", 0.25),
    opt("0.30", 0.30),
    opt("0.35", 0.35),
    opt("0.40", 0.40),
    opt("0.45", 0.45),
    opt("0.50", 0.50),
    opt("0.55", 0.55),
    opt("0.60", 0.60),
    opt("0.65", 0.65),
    opt("0.70", 0.70),
    opt("0.75", 0.75),
    opt("0.80", 0.80),
    opt("0.85", 0.85),
    opt("0.90", 0.90),
    opt("0.95", 0.95),
    opt("1.00", 1.00),
];
const WARP_INPUT_DELAY_CHOICES: &[OptionChoice] = &[
    opt("0.0 ms", 0.0),
    opt("0.5 ms", 0.5),
    opt("1.0 ms", 1.0),
    opt("1.5 ms", 1.5),
    opt("2.0 ms", 2.0),
    opt("2.5 ms", 2.5),
    opt("3.0 ms", 3.0),
    opt("3.5 ms", 3.5),
    opt("4.0 ms", 4.0),
    opt("4.5 ms", 4.5),
    opt("5.0 ms", 5.0),
    opt("5.5 ms", 5.5),
    opt("6.0 ms", 6.0),
    opt("6.5 ms", 6.5),
    opt("7.0 ms", 7.0),
    opt("7.5 ms", 7.5),
    opt("8.0 ms", 8.0),
    opt("8.5 ms", 8.5),
    opt("9.0 ms", 9.0),
    opt("9.5 ms", 9.5),
    opt("10.0 ms", 10.0),
];
const WARP_SENSITIVITY_CHOICES: &[OptionChoice] = &[
    opt("0.25", 0.25),
    opt("0.30", 0.30),
    opt("0.35", 0.35),
    opt("0.40", 0.40),
    opt("0.45", 0.45),
    opt("0.50", 0.50),
    opt("0.55", 0.55),
    opt("0.60", 0.60),
    opt("0.65", 0.65),
    opt("0.70", 0.70),
    opt("0.75", 0.75),
    opt("0.80", 0.80),
    opt("0.85", 0.85),
    opt("0.90", 0.90),
    opt("0.95", 0.95),
    opt("1.00", 1.00),
    opt("1.05", 1.05),
    opt("1.10", 1.10),
    opt("1.15", 1.15),
    opt("1.20", 1.20),
    opt("1.25", 1.25),
    opt("1.30", 1.30),
    opt("1.35", 1.35),
    opt("1.40", 1.40),
    opt("1.45", 1.45),
    opt("1.50", 1.50),
    opt("1.55", 1.55),
    opt("1.60", 1.60),
    opt("1.65", 1.65),
    opt("1.70", 1.70),
    opt("1.75", 1.75),
    opt("1.80", 1.80),
    opt("1.85", 1.85),
    opt("1.90", 1.90),
    opt("1.95", 1.95),
    opt("2.00", 2.00),
];

const TOGGLE_CHOICES: &[OptionChoice] = &[opt("off", 0.0), opt("on", 1.0)];
const TIER_CHOICES: &[OptionChoice] = &[
    opt("low", 0.0),
    opt("medium", 1.0),
    opt("high", 2.0),
    opt("ultra", 3.0),
];
/// Verified ascending sun-shadow resolutions from `.rdata:0x1463DEFF8` (`[1536, 1280, 2048, 4096]`),
/// remapping Rockstar's inverted raw indices (`1` = 1280, `0` = 1536, `2` = 2048, `3` = 4096).
const SUN_SHADOW_CHOICES: &[OptionChoice] = &[
    opt("1280", 1.0),
    opt("1536", 0.0),
    opt("2048", 2.0),
    opt("4096", 3.0),
];
/// Verified ascending alpha shadow resolutions (`0x14328F660`: `0`=1/4, `1`=1/2, `2`=Full;
/// raw `3` downgrades back to 1/2 and is intentionally excluded).
const ALPHA_SHADOW_CHOICES: &[OptionChoice] =
    &[opt("quarter", 0.0), opt("half", 1.0), opt("full", 2.0)];
/// Clamped `[0.0, 1.0]` blend factors read by `0x145AD09F0` (`world_height_shadow_quality`,
/// `directional_screen_space_shadow_quality`).
const UNIT_PERCENT_CHOICES: &[OptionChoice] = &[
    opt("off", 0.0),
    opt("25%", 0.25),
    opt("50%", 0.5),
    opt("75%", 0.75),
    opt("100%", 1.0),
];
/// Verified two-tier (`0` vs `> 0`) engine switches (`reflection_quality`, `lighting_quality`).
const TWO_TIER_01_CHOICES: &[OptionChoice] = &[opt("low", 0.0), opt("high", 1.0)];
/// Three-tier (`0` = low, `1` = medium, `2` = high) engine switches retaining retail
/// console `1` (`medium`) parity for `subsurface_scatter_quality`, `decal_quality`, and
/// `fur_display_quality`.
const THREE_TIER_012_CHOICES: &[OptionChoice] =
    &[opt("low", 0.0), opt("medium", 1.0), opt("high", 2.0)];
/// Four-tier imposter settings (`0x145EB78D0`), preserving retail `1` (`medium`) parity.
const IMPOSTER_CHOICES: &[OptionChoice] = &[
    opt("low", 0.0),
    opt("medium", 1.0),
    opt("high", 2.0),
    opt("ultra", 3.0),
];
/// Verified three-tier alpha transmission (`+0x4F4`): retail native Series S / Series X
/// value is `2` (`high`); `off = 0`, `medium = 1`, `high = 2`.
const ALPHA_TRANSMISSION_CHOICES: &[OptionChoice] =
    &[opt("off", 0.0), opt("medium", 1.0), opt("high", 2.0)];
/// Verified three-tier terrain virtual texture cache (`0x1407A2A60`: `16x16`, `22x22`, `32x32` tiles).
const TERRAIN_VT_CHOICES: &[OptionChoice] =
    &[opt("low", 0.0), opt("medium", 1.0), opt("high", 2.0)];
/// Verified four-tier global illumination choices (`0x140CD3B40`), with clean-room
/// 4-part `GI Ultra` (`ultra = 3`) unlocked (Q3 `.data` config fix, `SR_UPSCALE` bypass,
/// `SR_DESTROY` alias-safe dedup, and dual-heap `1M`/`2M` full-res denoiser shaders).
const GI_TIER_CHOICES: &[OptionChoice] = &[
    opt("low", 0.0),
    opt("medium", 1.0),
    opt("high", 2.0),
    opt("ultra", 3.0),
];
/// Clean-room High-Res CSM resolution override choices (`CSM_GetRes` detour + `OPTI_cascades_low_resolution` block).
const CSM_RESOLUTION_CHOICES: &[OptionChoice] = &[
    opt("stock", 0.0),
    opt("2048", 2048.0),
    opt("3072", 3072.0),
    opt("4096", 4096.0),
];
/// Clean-room PSSM cascade split lambda choices (`ApplyPssmSplitLambda` detour; `0.0` = Stock passthrough).
const CSM_CASCADE_LAMBDA_CHOICES: &[OptionChoice] =
    &[opt("stock", 0.0), opt("0.78", 0.78), opt("0.85", 0.85)];
/// Verified three-tier water lighting quality (`+0x5EC`): retail native Series X / PS5 Pro
/// value is `2` (`high`); `off = 0`, `medium = 1`, `high = 2`.
const WATER_LIGHTING_CHOICES: &[OptionChoice] =
    &[opt("off", 0.0), opt("medium", 1.0), opt("high", 2.0)];
/// Verified five-tier BVH quality switch (`0x145C137B0`, jump table `0x146756BF4`: cases `0..=4`).
const BVH_TIER_CHOICES: &[OptionChoice] = &[
    opt("low", 0.0),
    opt("medium", 1.0),
    opt("high", 2.0),
    opt("ultra", 3.0),
    opt("extreme", 4.0),
];

const START_BOOT_ONLY: LabelStr = "the title reads this setting once, at start";
const START_BOOT_RESOURCES: LabelStr = "the title rebuilds these resources only on launch";

/// Legacy settings keys retired from the `F1` menu (zero-backing title placebos plus the
/// retired `full_rt` toggle) and silently ignored when loading older `settings.ini` files.
pub const LEGACY_IGNORED_KEYS: &[&str] = &[
    "desired_fps",
    "graphics_quality_preset",
    "texture_quality",
    "volumetrics_quality",
    "water_quality",
    "async_compute_enabled",
    "transfer_queues_enabled",
    "grass_lod",
    "ped_max_texture_quality",
    "pom_quality",
    "rt_lod_light_shadows",
    "shadow_long_shadows",
    "ssro_sample_count",
    "water_reflection_ssr",
    "map_msaa",
    "full_rt",
    "disable_local_exposure",
    "tree_tessellation_enabled",
];

/// Returns `true` when `key` is a retired zero-backing placebo key kept only for
/// backward-compatible silent skipping during `settings.ini` parsing.
pub fn is_legacy_ignored_key(key: &str) -> bool {
    LEGACY_IGNORED_KEYS
        .iter()
        .any(|legacy| legacy.eq_ignore_ascii_case(key))
}

/// PS5 Pro (0xCAFEBABE) purified graphics differences from Series X (0xBEEFBABE).
/// Uses the title's verified enum encodings: keeps high-FPS flicker-free raster local
/// shadows + full-res 2048 CSM (with hair tile shadows decoupled independently via
/// `0x1403B10A5`), 256px reflections, 0.50 unclamped volumetrics, and native High water
/// lighting (`2`).
pub const PS5_PRO_BASE_DIALS: &[(&str, f64)] = &[
    ("bvh_quality", 3.0),                               // Ultra
    ("global_illumination_quality", 2.0),               // High
    ("shadow_alpha_shadow_quality", 2.0),               // Full
    ("rt_directional_shadows", 0.0),                    // Off (avoids 1024x4096 CSM halving)
    ("rt_local_shadows", 0.0), // Off (hair tile shadows decoupled via 0x1403B10A5)
    ("directional_shadow_quality", 2.0), // 2048
    ("local_shadow_quality", 2.0), // High (512)
    ("reflection_quality", 1.0), // High (256px)
    ("volumetrics_raymarch_resolution_unclamped", 1.0), // On (0.50 volumetric scale)
    ("water_lighting_quality", 2.0), // High (retail native 2)
];

/// Standard motion blur scale when both motion blur controls remain at default.
pub const PS5_PRO_MOTION_BLUR_SCALE: f64 = 1.0;

/// Opt-in PC Ultra / High-End PC streaming & LOD 4x profile bundle (`high_end_pc = on`).
/// Never applied on Xbox Series X, Xbox Series S, or PS5 Pro stock defaults (`high_end_pc = off`).
/// Yields automatically to any explicit user override in `settings.ini` or `PEGASUS_*` env vars.
pub const PC_ULTRA_BASE_DIALS: &[(&str, f64)] = &[
    ("lod_scale", 4.0),
    ("max_tex_upgrades_per_frame", 40.0),
    ("vehicle_hd_count", 8.0),
    ("small_cull_threshold", 0.0),
    ("directional_screen_space_shadow_quality", 1.0),
    ("tex_lod_scale_global", 2.0),
    ("tex_lod_scale_hd", 2.0),
    ("tex_lod_scale_orphan_hd", 2.0),
    ("tex_lod_scale_buildings", 2.0),
    ("tex_lod_scale_objects", 2.0),
    ("tex_lod_scale_mat_high", 1.0),
    ("tex_lod_scale_mat_med", 2.0),
    ("tex_lod_scale_mat_low", 2.0),
    ("tex_lod_scale_lod", 4.0),
    ("tex_lod_scale_slod1", 4.0),
    ("tex_lod_scale_slod2", 8.0),
    ("tex_lod_scale_slod3", 16.0),
    ("tex_lod_scale_slod4", 32.0),
];

/// Sentinel numeric choice value for [`SettingTarget::TextureBias`] Stock passthrough.
pub const TEXTURE_BIAS_STOCK: f64 = 100.0;
/// Sentinel numeric choice value for [`SettingTarget::TextureBias`] Auto Nyquist upscaler curve.
pub const TEXTURE_BIAS_AUTO: f64 = 101.0;

/// World entity LOD distance multipliers (`0.25x..=4.0x`), persisted across save/session
/// loads via the byte-verified `CLodScale::ResetSession` (`0x141DF5040`) hook.
const LOD_SCALE_CHOICES: &[OptionChoice] = &[
    opt("0.25", 0.25),
    opt("0.5", 0.5),
    opt("0.75", 0.75),
    opt("1", 1.0),
    opt("1.25", 1.25),
    opt("1.5", 1.5),
    opt("2", 2.0),
    opt("2.5", 2.5),
    opt("3", 3.0),
    opt("3.5", 3.5),
    opt("4", 4.0),
];

const TEXTURE_BIAS_CHOICES: &[OptionChoice] = &[
    opt("stock", TEXTURE_BIAS_STOCK),
    opt("auto", TEXTURE_BIAS_AUTO),
    opt("-3.0", -3.0),
    opt("-2.5", -2.5),
    opt("-2.0", -2.0),
    opt("-1.5", -1.5),
    opt("-1.0", -1.0),
    opt("-0.75", -0.75),
    opt("-0.5", -0.5),
    opt("-0.25", -0.25),
    opt("0.0", 0.0),
    opt("+0.25", 0.25),
    opt("+0.5", 0.5),
    opt("+1.0", 1.0),
    opt("+1.5", 1.5),
    opt("+2.0", 2.0),
];

const RTAO_QUALITY_CHOICES: &[OptionChoice] = &[
    opt("performance", 0.0),
    opt("balanced", 1.0),
    opt("quality", 2.0),
];

const SOLARIUS_GI_CHOICES: &[OptionChoice] =
    &[opt("off", 0.0), opt("high", 1.0), opt("overdrive", 2.0)];

const HDR_TONEMAPPER_CHOICES: &[OptionChoice] =
    &[opt("game", 0.0), opt("neutral", 1.0), opt("filmic", 2.0)];
const DIST_SCALE_STD: &[OptionChoice] = &[
    opt("0.25", 0.25),
    opt("0.5", 0.5),
    opt("0.75", 0.75),
    opt("1", 1.0),
    opt("1.5", 1.5),
    opt("2", 2.0),
    opt("4", 4.0),
];
const STEPS_0_TO_3: &[OptionChoice] = &[opt("0", 0.0), opt("1", 1.0), opt("2", 2.0), opt("3", 3.0)];

#[allow(clippy::too_many_arguments)]
const fn make_opt(
    page: MenuTab,
    key: LabelStr,
    label: LabelStr,
    about: LabelStr,
    target: SettingTarget,
    choices: ChoiceSlice,
    when: ApplyTiming,
    env: EnvKey,
) -> OptionSpec {
    OptionSpec {
        key,
        page,
        label,
        about,
        target,
        choices,
        when,
        env,
    }
}

#[allow(clippy::too_many_arguments)]
const fn block_opt(
    page: MenuTab,
    key: LabelStr,
    label: LabelStr,
    about: LabelStr,
    at: BlockOffset,
    kind: FieldKind,
    choices: ChoiceSlice,
    when: ApplyTiming,
    env: EnvKey,
) -> OptionSpec {
    make_opt(
        page,
        key,
        label,
        about,
        SettingTarget::Field { at, kind },
        choices,
        when,
        env,
    )
}

const fn gfx_field(
    key: LabelStr,
    label: LabelStr,
    about: LabelStr,
    at: BlockOffset,
    kind: FieldKind,
    choices: ChoiceSlice,
    when: ApplyTiming,
) -> OptionSpec {
    block_opt(
        MenuTab::Graphics,
        key,
        label,
        about,
        at,
        kind,
        choices,
        when,
        None,
    )
}

const fn adv_field(
    key: LabelStr,
    label: LabelStr,
    about: LabelStr,
    at: BlockOffset,
    kind: FieldKind,
    choices: ChoiceSlice,
    when: ApplyTiming,
) -> OptionSpec {
    block_opt(
        MenuTab::Advanced,
        key,
        label,
        about,
        at,
        kind,
        choices,
        when,
        None,
    )
}

const RENDER_RES_CHOICES: &[OptionChoice] = &[
    opt("auto", 0.0),
    res_opt("3840x2160", 3840, 2160),
    res_opt("2560x1440", 2560, 1440),
    res_opt("1920x1080", 1920, 1080),
    res_opt("1712x960", 1712, 960),
    res_opt("1664x936", 1664, 936),
    res_opt("1488x832", 1488, 832),
    res_opt("1280x720", 1280, 720),
    res_opt("960x544", 960, 544),
];

const OUTPUT_RES_CHOICES: &[OptionChoice] = &[
    res_opt("3840x2160", 3840, 2160),
    res_opt("2560x1440", 2560, 1440),
    res_opt("1920x1080", 1920, 1080),
    res_opt("1664x936", 1664, 936),
    res_opt("1280x720", 1280, 720),
    // Keep the five original output indices stable. These are output sizes only.
    res_opt("1920x1200", 1920, 1200),
    res_opt("2560x1600", 2560, 1600),
    res_opt("3840x2400", 3840, 2400),
    res_opt("2560x1080", 2560, 1080),
    res_opt("3440x1440", 3440, 1440),
    res_opt("3840x1600", 3840, 1600),
    res_opt("5120x1440", 5120, 1440),
];

/// Only explicit non-16:9 output presets qualify for aspect-dependent setup.
/// Compare both axes directly so an out-of-range height cannot alias a packed size.
pub fn is_extended_output_size(w: u32, h: u32) -> bool {
    OUTPUT_RES_CHOICES[5..]
        .iter()
        .any(|choice| unpack_size(choice.value) == (w, h))
}

const UPSCALER_SCALE_CHOICES: &[OptionChoice] = &[
    opt("native", 1.0),
    opt("quality", 2.0 / 3.0),
    opt("balanced", 0.58),
    opt("performance", 0.5),
    opt("ultra performance", 1.0 / 3.0),
];

const SHARPEN_CHOICES: &[OptionChoice] = &[
    opt("off", 0.0),
    opt("0.1", 0.1),
    opt("0.2", 0.2),
    opt("0.3", 0.3),
    opt("0.4", 0.4),
    opt("0.5", 0.5),
    opt("0.6", 0.6),
    opt("0.7", 0.7),
    opt("0.8", 0.8),
    opt("0.9", 0.9),
    opt("1", 1.0),
];

const EXPOSURE_CHOICES: &[OptionChoice] = &[
    opt("-2.0", -2.0),
    opt("-1.5", -1.5),
    opt("-1.0", -1.0),
    opt("-0.75", -0.75),
    opt("-0.5", -0.5),
    opt("-0.25", -0.25),
    opt("0.0", 0.0),
    opt("+0.25", 0.25),
    opt("+0.5", 0.5),
    opt("+0.75", 0.75),
    opt("+1.0", 1.0),
    opt("+1.5", 1.5),
    opt("+2.0", 2.0),
];

/// UI / HUD paper white over the HDR10 world plane, in nits (`pegasus_gpu::hdr`).
const HDR_PAPER_WHITE_CHOICES: &[OptionChoice] = &[
    opt("80", 80.0),
    opt("100", 100.0),
    opt("120", 120.0),
    opt("150", 150.0),
    opt("200", 200.0),
    opt("203", 203.0),
    opt("250", 250.0),
    opt("300", 300.0),
    opt("350", 350.0),
    opt("400", 400.0),
];

/// Peak luminance for the title's HDR10 tone mapper, in nits (`auto` reads the EDID).
const HDR_PEAK_CHOICES: &[OptionChoice] = &[
    opt("auto", 0.0),
    opt("400", 400.0),
    opt("600", 600.0),
    opt("800", 800.0),
    opt("1000", 1000.0),
    opt("1400", 1400.0),
    opt("2000", 2000.0),
    opt("4000", 4000.0),
];

/// DLSS 5 Neural Rendering weight preset choices (Preset B FP8 default, Preset A heavy).
const DLSS_NR_PRESET_CHOICES: &[OptionChoice] = &[opt("fast", 2.0), opt("quality", 1.0)];

/// DLSS 5 Neural Rendering decoupled working scale choices (`67%` = 2/3 -> 1440p at 4K).
const DLSS_NR_SCALE_CHOICES: &[OptionChoice] = &[
    opt("50%", 0.5),
    opt("67%", 2.0 / 3.0),
    opt("75%", 0.75),
    opt("85%", 0.85),
    opt("100%", 1.0),
];

/// DLSS 5 Neural Rendering `DLSSNR.Style` choices (`0` = Natural, `1` = Cinematic, `2` = Vivid).
const DLSS_NR_STYLE_CHOICES: &[OptionChoice] = &[
    opt("natural", 0.0),
    opt("cinematic", 1.0),
    opt("vivid", 2.0),
];

/// DLSS 5 Neural Rendering blend intensity choices (`100%` skips extra Oklab pass on Natural).
const DLSS_NR_INTENSITY_CHOICES: &[OptionChoice] = &[
    opt("25%", 0.25),
    opt("50%", 0.5),
    opt("75%", 0.75),
    opt("100%", 1.0),
];

const TITLE_SCALING_CHOICES: &[OptionChoice] = &[
    opt("1/1", 0.0),
    opt("1/2", 1.0),
    opt("2/3", 2.0),
    opt("3/4", 3.0),
    opt("4/5", 4.0),
    opt("5/6", 5.0),
    opt("7/8", 6.0),
    opt("9/10", 7.0),
    opt("11/12", 8.0),
    opt("14/15", 9.0),
    opt("29/30", 10.0),
];

const GAMMA_CHOICES: &[OptionChoice] = &[
    opt("0", 0.0),
    opt("1", 1.0),
    opt("2", 2.0),
    opt("3", 3.0),
    opt("4", 4.0),
    opt("5", 5.0),
    opt("6", 6.0),
    opt("7", 7.0),
    opt("8", 8.0),
    opt("9", 9.0),
    opt("10", 10.0),
    opt("11", 11.0),
    opt("12", 12.0),
    opt("13", 13.0),
    opt("14", 14.0),
    opt("15", 15.0),
    opt("16", 16.0),
    opt("17", 17.0),
    opt("18", 18.0),
    opt("19", 19.0),
    opt("20", 20.0),
    opt("21", 21.0),
    opt("22", 22.0),
    opt("23", 23.0),
    opt("24", 24.0),
    opt("25", 25.0),
    opt("26", 26.0),
    opt("27", 27.0),
    opt("28", 28.0),
    opt("29", 29.0),
    opt("30", 30.0),
];

const LOCALE_CHOICES: &[OptionChoice] = &[
    opt("en", 0.0),
    opt("de", 1.0),
    opt("fr", 2.0),
    opt("pl", 3.0),
    opt("tr", 4.0),
    opt("zh-CN", 5.0),
    opt("zh-TW", 6.0),
];
const TC_FILM_GRAIN_CHOICES: &[OptionChoice] = &[
    opt("off", 0.0),
    opt("25%", 0.25),
    opt("50%", 0.5),
    opt("75%", 0.75),
    opt("100%", 1.0),
    opt("150%", 1.5),
    opt("200%", 2.0),
];
const TC_VIGNETTE_CHOICES: &[OptionChoice] = &[
    opt("off", 0.0),
    opt("25%", 0.25),
    opt("50%", 0.5),
    opt("75%", 0.75),
    opt("100%", 1.0),
    opt("125%", 1.25),
    opt("150%", 1.5),
];
const TC_HIGH_ULTRA_CHOICES: &[OptionChoice] = &[opt("high", 1.0), opt("ultra", 2.0)];
const TC_SLOD_FADE_CHOICES: &[OptionChoice] = &[opt("smooth", 1.0), opt("extended", 2.0)];

/// Complete catalog of options offered in `settings.ini` and the `F1` Settings Menu.
pub const SETTINGS: &[OptionSpec] = &[
    // =========================================================================
    // Display (Top 9 visible without scrolling: 0..=8)
    // =========================================================================
    make_opt(
        MenuTab::Display,
        "render_resolution",
        "Render resolution",
        "Internal size before upscaling. Auto uses the output size and upscaler quality.",
        SettingTarget::RenderResolution,
        RENDER_RES_CHOICES,
        ApplyTiming::Reset,
        Some("PEGASUS_RENDER_RESOLUTION"),
    ),
    make_opt(
        MenuTab::Display,
        "upscaler",
        "Upscaler",
        "Choose NVIDIA DLSS, AMD FSR, Intel XeSS or Off (the title's built-in upscaler).",
        SettingTarget::Upscaler,
        &[
            opt("dlss", 1.0),
            opt("fsr", 2.0),
            opt("off", 0.0),
            opt("xess", 3.0),
        ],
        ApplyTiming::Reset,
        Some("PEGASUS_UPSCALER"),
    ),
    make_opt(
        MenuTab::Display,
        "upscaler_model",
        "Upscaler type",
        "DLSS model preset: Auto (default), CNN (Preset E), or Transformer (Preset M). Rebuilds DLSS live without restarting.",
        SettingTarget::UpscalerModel,
        &[opt("auto", 0.0), opt("cnn", 1.0), opt("transformer", 2.0)],
        ApplyTiming::Reset,
        Some("PEGASUS_UPSCALER_MODEL"),
    ),
    make_opt(
        MenuTab::Display,
        "upscaler_mode",
        "Upscaler quality",
        "Internal render resolution ratio while DLSS, FSR or XeSS is active. Native (DLAA) 1.0, Quality 0.667, Balanced 0.58, Performance 0.50, Ultra Performance 0.333.",
        SettingTarget::UpscalerScale,
        UPSCALER_SCALE_CHOICES,
        ApplyTiming::Reset,
        Some("PEGASUS_UPSCALER_SCALE"),
    ),
    make_opt(
        MenuTab::Display,
        "ray_reconstruction",
        "DLSS Ray Reconstruction",
        "DLSS Ray Reconstruction replaces DLSS Super Resolution: an AI denoiser and upscaler in one. Needs DLSS, an RTX GPU and nvngx_dlssd.dll.",
        SettingTarget::RayReconstruction,
        TOGGLE_CHOICES,
        ApplyTiming::Reset,
        Some("PEGASUS_RAY_RECONSTRUCTION"),
    ),
    make_opt(
        MenuTab::Display,
        "frame_generation_enabled",
        "Frame generation",
        "Enables or disables live AI frame generation between rendered frames (requires DLSS, FSR or XeSS upscaling).",
        SettingTarget::FrameGenerationEnabled,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        None,
    ),
    make_opt(
        MenuTab::Display,
        "frame_generation",
        "Frame gen multiplier",
        "Total frame rate multiplier when Frame generation is On (2x to 6x on supported GPUs; FSR clamps to 2x).",
        SettingTarget::FrameGeneration,
        &[
            opt("2x", 1.0),
            opt("3x", 2.0),
            opt("4x", 3.0),
            opt("5x", 4.0),
            opt("6x", 5.0),
        ],
        ApplyTiming::Now,
        Some("PEGASUS_FRAME_GENERATION"),
    ),
    make_opt(
        MenuTab::Display,
        "resolution",
        "Output resolution",
        "Default automatically matches your primary monitor. Pick a fixed size (or 'title' in settings.ini) to override; set Render resolution to Auto.",
        SettingTarget::OutputSize {
            width_at: 0x654,
            height_at: 0x658,
        },
        OUTPUT_RES_CHOICES,
        ApplyTiming::Start(
            "the title makes its window and back buffers at this size once, at start",
        ),
        Some("PEGASUS_RESOLUTION"),
    ),
    block_opt(
        MenuTab::Display,
        "frame_rate",
        "FPS Cap",
        "Target frame rate cap for the title's frame pacing and game clock (Unlocked removes the cap).",
        0x660,
        FieldKind::U32,
        &[
            opt("30", 30.0),
            opt("60", 60.0),
            opt("90", 90.0),
            opt("120", 120.0),
            opt("unlocked", 0.0),
        ],
        ApplyTiming::Now,
        Some("PEGASUS_FRAME_RATE"),
    ),
    make_opt(
        MenuTab::Display,
        "frame_generator",
        "Frame generator",
        "Choose NVIDIA DLSS, AMD FSR or Intel XeSS for frame generation. XeSS FG requires XeLL.",
        SettingTarget::FrameGenerator,
        &[opt("dlss", 1.0), opt("fsr", 2.0), opt("xess", 3.0)],
        ApplyTiming::Now,
        Some("PEGASUS_FRAME_GENERATOR"),
    ),
    make_opt(
        MenuTab::Display,
        "raw_reflections",
        "Raw Reflections (DLSS-RR)",
        "Feeds raw pre-denoiser RT reflections & linear hit distance straight into DLSS Ray Reconstruction, suppressing redundant console spatial/temporal reflection blurs. Active only when DLSS-RR is On.",
        SettingTarget::RawReflections,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_RAW_REFL"),
    ),
    make_opt(
        MenuTab::Display,
        "reflex",
        "NVIDIA Reflex",
        "Low-latency frame pacing on NVIDIA GPUs. Boost also holds higher GPU clocks for minimum input lag.",
        SettingTarget::Reflex,
        &[opt("off", 0.0), opt("on", 1.0), opt("boost", 2.0)],
        ApplyTiming::Now,
        Some("PEGASUS_REFLEX"),
    ),
    make_opt(
        MenuTab::Display,
        "frame_warp",
        "Frame Warp (Reflex 2)",
        "Pre-UI 3D rotation reprojection cuts mouse turn latency on all GPUs; zero HUD warp, Multi-FG safe. Off by default.",
        SettingTarget::FrameWarp,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_FRAME_WARP"),
    ),
    make_opt(
        MenuTab::Display,
        "warp_backend",
        "Warp Backend",
        "Auto uses Native SM 6.6 on all GPUs and with 2x-6x Multi-FG; optionally verifies signed nvngx_latewarp.dll.",
        SettingTarget::WarpBackend,
        WARP_BACKEND_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_WARP_BACKEND"),
    ),
    make_opt(
        MenuTab::Display,
        "warp_draw_ahead",
        "Warp Draw Ahead",
        "Predictive mouse turn lead (0.00 to 1.00, default 0.50) clamped smoothly for zero flick overshoot.",
        SettingTarget::WarpDrawAhead,
        WARP_DRAW_AHEAD_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_WARP_DRAW_AHEAD"),
    ),
    make_opt(
        MenuTab::Display,
        "warp_input_delay",
        "Warp Input Delay",
        "8 kHz input ring lookback (0.0 to 10.0 ms, default 0.0 ms) to suppress micro-jitter edge artifacts.",
        SettingTarget::WarpInputDelay,
        WARP_INPUT_DELAY_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_WARP_INPUT_DELAY_MS"),
    ),
    make_opt(
        MenuTab::Display,
        "warp_sensitivity",
        "Warp Sensitivity",
        "Fine-tunes Frame Warp angular rotation scale against camera sensitivity (0.25 to 2.00, default 1.00).",
        SettingTarget::WarpSensitivity,
        WARP_SENSITIVITY_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_WARP_SENSITIVITY"),
    ),
    make_opt(
        MenuTab::Display,
        "upscaler_sharpening",
        "Upscaler sharpening",
        "Post-upscale sharpening strength (FSR RCAS, NVIDIA Image Scaling for DLSS, separate pass for XeSS).",
        SettingTarget::Sharpening,
        SHARPEN_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_SHARPENING"),
    ),
    block_opt(
        MenuTab::Display,
        "internal_sharpen",
        "Internal sharpening",
        "Title's native post-process sharpening pass (skipped automatically while DLSS, FSR or XeSS is active).",
        0x5B0,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "sharpen_intensity",
        "Internal sharpen strength",
        "Strength of the title's native sharpening pass when Internal sharpening is On and Upscaler is Off.",
        0x2C8,
        FieldKind::F32,
        SHARPEN_CHOICES,
        ApplyTiming::Now,
        None,
    ),
    make_opt(
        MenuTab::Display,
        "exposure",
        "Exposure (EV)",
        "Live brightness offset in EV for the presented picture (-2.0 to +2.0 EV). Works immediately without restarting.",
        SettingTarget::Exposure,
        EXPOSURE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_EXPOSURE"),
    ),
    make_opt(
        MenuTab::Display,
        "hdr_enabled",
        "HDR10 Output",
        "Outputs HDR10 ST.2084 with two-plane SDR UI compositing; Off (SDR) is the Xbox Series X default.",
        SettingTarget::Hdr10,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
        Some("PEGASUS_HDR"),
    ),
    make_opt(
        MenuTab::Display,
        "hdr_paper_white",
        "UI Paper White",
        "Sets two-plane UI and HUD paper-white brightness from 80 to 400 nits; 203 nits (ITU-R BT.2408) is the default.",
        SettingTarget::HdrPaperWhite,
        HDR_PAPER_WHITE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_HDR_PAPER_WHITE"),
    ),
    make_opt(
        MenuTab::Display,
        "hdr_peak_nits",
        "Peak Nits",
        "Sets peak display luminance for HDR10 tonemapping from 400 to 4000 nits, or Auto to read it from EDID.",
        SettingTarget::HdrPeakNits,
        HDR_PEAK_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
        Some("PEGASUS_HDR_MAX_NITS"),
    ),
    make_opt(
        MenuTab::Display,
        "dlss_nr",
        "DLSS Neural Rendering",
        "Native NGX DLSS 5 neural lighting without HUD. Off by default; needs RTX + nvngx_dlssnr.dll.",
        SettingTarget::DlssNr,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_DLSS_NR"),
    ),
    make_opt(
        MenuTab::Display,
        "dlss_nr_preset",
        "DLSS NR model preset",
        "Neural model: Fast uses Preset B FP8 (-23% weights, default); Quality uses heavier Preset A.",
        SettingTarget::DlssNrPreset,
        DLSS_NR_PRESET_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_DLSS_NR_PRESET"),
    ),
    make_opt(
        MenuTab::Display,
        "dlss_nr_scale",
        "DLSS NR working scale",
        "Neural working resolution before guided upsample. 67% is default; 100% runs native SDR directly.",
        SettingTarget::DlssNrScale,
        DLSS_NR_SCALE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_DLSS_NR_SCALE"),
    ),
    make_opt(
        MenuTab::Display,
        "dlss_nr_style",
        "DLSS NR style",
        "Neural color grade: Natural (neutral, fastest), Cinematic, or Vivid.",
        SettingTarget::DlssNrStyle,
        DLSS_NR_STYLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_DLSS_NR_STYLE"),
    ),
    make_opt(
        MenuTab::Display,
        "dlss_nr_intensity",
        "DLSS NR intensity",
        "Neural rendering blend strength from 25% to 100% (100% is default).",
        SettingTarget::DlssNrIntensity,
        DLSS_NR_INTENSITY_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_DLSS_NR_INTENSITY"),
    ),
    block_opt(
        MenuTab::Display,
        "scaling_mode",
        "Render scale (title's)",
        "The title's native render ratio relative to output size (ignored when DLSS, FSR or XeSS is active).",
        0x594,
        FieldKind::I32,
        TITLE_SCALING_CHOICES,
        ApplyTiming::Reset,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "taa",
        "Temporal anti-aliasing",
        "Title's temporal anti-aliasing: 0 disables it, 1 or 2 enables it (1 is the title's default).",
        0x4CC,
        FieldKind::I32,
        &[opt("0", 0.0), opt("1", 1.0), opt("2", 2.0)],
        ApplyTiming::Reset,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "motion_blur",
        "Motion blur",
        "Enables or disables the title's per-object and camera motion blur.",
        0x56C,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Reset,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "motion_blur_limit",
        "Motion blur limit",
        "Maximum motion blur streak length in pixels (title default is 16).",
        0x570,
        FieldKind::F32,
        &[
            opt("4", 4.0),
            opt("8", 8.0),
            opt("12", 12.0),
            opt("16", 16.0),
            opt("24", 24.0),
            opt("32", 32.0),
        ],
        ApplyTiming::Now,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "motion_blur_scale",
        "Motion blur scale",
        "Strength multiplier for motion blur length (title default is 1).",
        0x574,
        FieldKind::F32,
        &[
            opt("0.25", 0.25),
            opt("0.5", 0.5),
            opt("0.75", 0.75),
            opt("1", 1.0),
            opt("1.5", 1.5),
            opt("2", 2.0),
        ],
        ApplyTiming::Now,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "gamma",
        "Gamma",
        "Output gamma curve (2.4 at title default 15; formula: gamma x 0.0533 + 1.6).",
        0x490,
        FieldKind::U32,
        GAMMA_CHOICES,
        ApplyTiming::Now,
        None,
    ),
    block_opt(
        MenuTab::Display,
        "sync_interval",
        "Sync interval",
        "Display VSync interval (display refreshes per frame; effective when frame-rate cap is 0).",
        0x664,
        FieldKind::U32,
        &[opt("1", 1.0), opt("2", 2.0), opt("3", 3.0), opt("4", 4.0)],
        ApplyTiming::Reset,
        None,
    ),
    make_opt(
        MenuTab::Display,
        "tc_film_grain",
        "Film grain",
        "Live CTimecycle film grain intensity scale (Off removes postfx_noise; default leaves console stock).",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::FilmGrain),
        TC_FILM_GRAIN_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_FILM_GRAIN"),
    ),
    make_opt(
        MenuTab::Display,
        "tc_chromatic_aberration",
        "Chromatic aberration",
        "Live CTimecycle lens color-fringing scale (Off removes chromatic aberration; default leaves console stock).",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::ChromaticAberration),
        UNIT_PERCENT_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_CHROMATIC_ABERRATION"),
    ),
    make_opt(
        MenuTab::Display,
        "tc_vignette",
        "Vignette",
        "Live CTimecycle screen-edge darkening scale (preserves scripted fade-to-black sequences).",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::Vignette),
        TC_VIGNETTE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_VIGNETTE"),
    ),
    // =========================================================================
    // Overlay
    // =========================================================================
    make_opt(
        MenuTab::Overlay,
        "perf_overlay",
        "Performance HUD",
        "Show or hide the F2 performance telemetry overlay in the top-left corner.",
        SettingTarget::PerfOverlay,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        None,
    ),
    make_opt(
        MenuTab::Overlay,
        "visual_sentinel",
        "Visual Sentinel",
        "Augur Sentinel live tracer: detects flicker, exposure flashes, shadow drops, pop-ins, and draw errors and writes post-game telemetry dumps to captures\\sentinel_*\\. Off by default (0 ms / 0 B overhead on low/mid-end PCs).",
        SettingTarget::VisualSentinel,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_SENTINEL"),
    ),
    make_opt(
        MenuTab::Overlay,
        "inquisitor_mode",
        "Inquisitor Mode",
        "PegasusVI Inquisitor live root-cause autopsier: catches mid-stall call stacks, lock owners, missed shaders/PSOs, draw splits, and GPU/visual anomalies into captures\\inquisitor_*\\. Auto-arms Visual Sentinel while ON. Off by default (0 ms / 0 B overhead).",
        SettingTarget::InquisitorMode,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_INQUISITOR"),
    ),
    make_opt(
        MenuTab::Overlay,
        "inquisitor_pause",
        "Inquisitor Pause-on-Anomaly",
        "Briefly pauses at the frame boundary (<= 2.5s ceiling, 5s cooldown) on the first occurrence of a new high-severity incident to capture a full 1-frame GPU pass/target autopsy bundle.",
        SettingTarget::InquisitorPause,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_INQUISITOR_PAUSE"),
    ),
    make_opt(
        MenuTab::Overlay,
        "inquisitor_sensitivity",
        "Inquisitor Sensitivity",
        "Adaptive hitch threshold curve: Strict max(25ms, 2.0x), Standard max(35ms, 2.5x), Relaxed max(60ms, 3.0x) of rolling gameplay median.",
        SettingTarget::InquisitorSensitivity,
        &[
            opt("strict", 0.0),
            opt("standard", 1.0),
            opt("relaxed", 2.0),
        ],
        ApplyTiming::Now,
        Some("PEGASUS_INQUISITOR_SENSITIVITY"),
    ),
    make_opt(
        MenuTab::Overlay,
        "overlay_style",
        "HUD style",
        "Performance HUD layout (F2): Simple pill, Medium card, or Extended telemetry with sparklines. Shift+F2 cycles live.",
        SettingTarget::OverlayStyle,
        &[opt("simple", 0.0), opt("medium", 1.0), opt("extended", 2.0)],
        ApplyTiming::Now,
        None,
    ),
    make_opt(
        MenuTab::Overlay,
        "menu_transparency",
        "Menu transparency",
        "Show more of the scene through the menus. Default is 50%; at 0% the panels are opaque.",
        SettingTarget::MenuTransparency,
        &[
            opt("0", 0.0),
            opt("10", 10.0),
            opt("20", 20.0),
            opt("30", 30.0),
            opt("40", 40.0),
            opt("50", 50.0),
            opt("60", 60.0),
            opt("70", 70.0),
        ],
        ApplyTiming::Now,
        None,
    ),
    make_opt(
        MenuTab::Overlay,
        "hud_transparency",
        "Stats Overlay Transparency",
        "Show more of the scene through the F2 stats overlay. Default is 50%; at 0% the HUD is opaque.",
        SettingTarget::HudTransparency,
        &[
            opt("0", 0.0),
            opt("10", 10.0),
            opt("20", 20.0),
            opt("30", 30.0),
            opt("40", 40.0),
            opt("50", 50.0),
            opt("60", 60.0),
            opt("70", 70.0),
        ],
        ApplyTiming::Now,
        None,
    ),
    make_opt(
        MenuTab::Overlay,
        "language",
        "Language",
        "Display language for the F1 settings menu, performance HUD, and startup advisor.",
        SettingTarget::Language,
        LOCALE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_LANGUAGE"),
    ),
    // =========================================================================
    // Graphics
    // =========================================================================
    make_opt(
        MenuTab::Graphics,
        "console_profile",
        "Profile Type",
        "Choose the startup profile. PS5 Pro applies graphics defaults while retaining Series X hardware and memory budgets.",
        SettingTarget::ConsoleProfile,
        // Menu order differs from the persisted numbers. Legacy 1 means Series S.
        &[
            opt("series-x", 0.0),
            opt("ps5-pro", 2.0),
            opt("series-s", 1.0),
        ],
        ApplyTiming::Start(
            "the title sets its console memory pools and base rendering profile once, at start",
        ),
        Some("PEGASUS_CONSOLE_PROFILE"),
    ),
    make_opt(
        MenuTab::Graphics,
        "ray_tracing",
        "Hardware Ray Tracing",
        "Master DXR 1.1 ray tracing toggle (on is console default; turn off on constrained GPUs to skip BVH builds and ray queries).",
        SettingTarget::RayTracing,
        TOGGLE_CHOICES,
        ApplyTiming::Start("the title rebuilds these resources only on launch"),
        Some("PEGASUS_RAY_TRACING"),
    ),
    make_opt(
        MenuTab::Graphics,
        "texture_detail",
        "Texture detail",
        "Streamed textures one or two mip levels coarser to save VRAM on constrained GPUs (monitor in the F2 HUD).",
        SettingTarget::TextureDetail,
        &[
            opt("full", 0.0),
            opt("1 level down", 1.0),
            opt("2 levels down", 2.0),
        ],
        ApplyTiming::Now,
        Some("PEGASUS_TEXTURE_DETAIL"),
    ),
    make_opt(
        MenuTab::Graphics,
        "high_vram_resident",
        "High-VRAM Resident Mode (24 GB+)",
        "Keeps mip caches, shadows, and ReBAR staging hot in VRAM on 24 GB+ GPUs (auto-guards < 20 GiB).",
        SettingTarget::HighVramResident,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_HIGH_VRAM_RESIDENT"),
    ),
    make_opt(
        MenuTab::Graphics,
        "fg_rt_water",
        "Pure RT Water Reflections",
        "Pure DXR 1.2 water reflections without SSR fallback or budget culling. Live toggle (no restart).",
        SettingTarget::FgRtWater,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_FG_RT_WATER"),
    ),
    make_opt(
        MenuTab::Graphics,
        "fg_rt_lights",
        "Full-Rate RT Lights & Shadows",
        "Full adaptive local RT lights & 1/2 RPP HQ sun shadows. Live (needs RT local shadows On).",
        SettingTarget::FgRtLights,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_FG_RT_LIGHTS"),
    ),
    gfx_field(
        "global_illumination_quality",
        "Global illumination quality",
        "Quality of global illumination (Low, Medium, High, Ultra). Ultra unlocks clean-room full-res GI with 4-part engine and denoiser fixes.",
        0x4A8,
        FieldKind::I32,
        GI_TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "ambient_lighting_quality",
        "Ambient lighting quality",
        "Quality of indirect ambient light probes and update budgets across 4 distinct tiers.",
        0x494,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "lighting_quality",
        "Lighting quality",
        "Quality of direct and indirect lighting (2 active tiers: Low or High).",
        0x4B4,
        FieldKind::I32,
        TWO_TIER_01_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "directional_shadow_quality",
        "Sun shadow quality",
        "Directional sunlight shadow map resolution in true ascending order (1280 to 4096).",
        0x4A0,
        FieldKind::I32,
        SUN_SHADOW_CHOICES,
        ApplyTiming::Reset,
    ),
    make_opt(
        MenuTab::Graphics,
        "csm_resolution",
        "High-Res CSM override",
        "Clean-room CSM atlas override (Stock, 2048x8192, 3072x12288, 4096x16384) with exact texel-size propagation and OPTI_cascades_low_resolution downgrade protection.",
        SettingTarget::CsmResolution,
        CSM_RESOLUTION_CHOICES,
        ApplyTiming::Reset,
        Some("PEGASUS_CSM_RESOLUTION"),
    ),
    make_opt(
        MenuTab::Graphics,
        "csm_cascade_lambda",
        "CSM cascade split lambda",
        "Tightens PSSM near-camera cascade 0 split distance (Stock passthrough, 0.78 ~11.5m C0, 0.85 ~8.5m C0) for razor-sharp close shadows.",
        SettingTarget::CsmCascadeLambda,
        CSM_CASCADE_LAMBDA_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_CSM_CASCADE_LAMBDA"),
    ),
    gfx_field(
        "local_shadow_quality",
        "Local shadow quality",
        "Quality of shadows cast by local lights.",
        0x4B8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "shadow_soft_shadows",
        "Soft shadows",
        "Soft shadow penumbra filter: Low (3x3 box), Medium (8-tap), High (16-tap), Ultra (32-tap).",
        0x5AC,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "reflection_quality",
        "Reflection quality",
        "World reflection cubemap resolution (Low: 128px / 7 mips, High: 256px / 8 mips).",
        0x4C4,
        FieldKind::I32,
        TWO_TIER_01_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "mirror_quality",
        "Mirror quality",
        "Quality of mirror reflections.",
        0x4BC,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "volumetrics_raymarch_quality",
        "Volumetric raymarch quality",
        "Ray-marching step density and detail for volumetric fog, clouds, and atmosphere.",
        0x5E4,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "volumetrics_lighting_quality",
        "Volumetric lighting quality",
        "Quality of lighting inside volumetric effects.",
        0x5E0,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "water_lighting_quality",
        "Water lighting quality",
        "Surface lighting and shading detail on water (Off, Medium, High; console native is High).",
        0x5EC,
        FieldKind::I32,
        WATER_LIGHTING_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "water_simulation_quality",
        "Water simulation quality",
        "Quality of water physics simulation.",
        0x604,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "particle_quality",
        "Particle quality",
        "Quality and density of particle effects.",
        0x4C0,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "particle_lighting_quality",
        "Particle lighting quality",
        "Lighting and shading quality for smoke, spray, and particle effects.",
        0x578,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "hair_display_quality",
        "Hair display quality",
        "Strand pool size, LOD bias, and shading quality for character hair.",
        0x4B0,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "terrain_virtual_texture_quality",
        "Terrain virtual texture",
        "Virtual texture cache atlas size for terrain detail (Low 16x16, Medium 22x22, High 32x32 tiles).",
        0x5BC,
        FieldKind::I32,
        TERRAIN_VT_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "subsurface_scatter_quality",
        "Subsurface scattering",
        "Subsurface scattering resolution on skin and foliage (Low, Medium, High).",
        0x4C8,
        FieldKind::I32,
        THREE_TIER_012_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "tessellation",
        "Tessellation",
        "Geometric tessellation detail level.",
        0x4D0,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "decal_quality",
        "Decal quality",
        "Surface decal fade distance (Low, Medium, High).",
        0x500,
        FieldKind::I32,
        THREE_TIER_012_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "tree_quality",
        "Tree quality",
        "Detail quality of trees and foliage.",
        0x5C8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "lod_scale",
        "Object detail distance",
        "Distance scale for world object level of detail (0.25x to 4.0x; persisted across session loads).",
        0x524,
        FieldKind::F32,
        LOD_SCALE_CHOICES,
        ApplyTiming::Now,
    ),
    make_opt(
        MenuTab::Graphics,
        "tc_rt_reflection_roughness",
        "RT reflection roughness",
        "Extends live RT reflection roughness cutoff (0.55-0.70 High, 0.85-1.00 Ultra) and ray budgets.",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::RtReflectionRoughness),
        TC_HIGH_ULTRA_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_RT_REFLECTION_ROUGHNESS"),
    ),
    make_opt(
        MenuTab::Graphics,
        "tc_gi_probe_bounce",
        "GI probe & bounce",
        "Raises live GI probe gather/shading budgets, screen-probe ray length, and multi-bounce intensity.",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::GiProbeBounce),
        TC_HIGH_ULTRA_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_GI_PROBE_BOUNCE"),
    ),
    make_opt(
        MenuTab::Graphics,
        "tc_crystal_water",
        "Crystal water",
        "Blocks cheap-water downgrades (High) and enables the second refraction pass plus caustic boost (Ultra).",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::CrystalWater),
        TC_HIGH_ULTRA_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_CRYSTAL_WATER"),
    ),
    // =========================================================================
    // Advanced
    // =========================================================================
    adv_field(
        "vrs_enabled",
        "Variable-rate shading",
        "Enables variable-rate shading where supported.",
        0x619,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "bvh_quality",
        "Ray-tracing structure quality",
        "Ray-tracing BVH density and distance caps across 5 engine tiers (Low to Extreme).",
        0x4F8,
        FieldKind::I32,
        BVH_TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "rt_directional_shadows",
        "Ray-traced sun shadows",
        "Enables ray-traced directional sun shadows (Off or On).",
        0x588,
        FieldKind::I32,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "rt_local_shadows",
        "Ray-traced local shadows",
        "Enables ray-traced shadows from local lights (Off or On).",
        0x58C,
        FieldKind::I32,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "rt_dynamic_shadows",
        "Ray-traced moving shadows",
        "Ray-traced shadows for moving objects.",
        0x591,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "alpha_transmission",
        "Light through thin surfaces",
        "Light transmission quality through foliage and cloth (Off, Medium, High).",
        0x4F4,
        FieldKind::I32,
        ALPHA_TRANSMISSION_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "damage_models_enabled",
        "Damage models",
        "Deformation and damage models for vehicles and objects.",
        0x4FC,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "deepsurface_quality",
        "Deep surface quality",
        "Quality of deformable surfaces (mud, sand, snow).",
        0x508,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    adv_field(
        "directional_screen_space_shadow_quality",
        "Sun screen-space shadows",
        "Screen-space contact shadow intensity from the sun (clamped 0% to 100%).",
        0x50C,
        FieldKind::F32,
        UNIT_PERCENT_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "fur_display_quality",
        "Fur display quality",
        "Quality of fur rendering (Low, Medium, High).",
        0x514,
        FieldKind::I32,
        THREE_TIER_012_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "hair_gpu_memory_budget",
        "Hair memory budget",
        "GPU memory budget for strand hair (Low 45 MiB, Med 60 MiB, High 90 MiB, Ultra 120 MiB).",
        0x51C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "hair_simulation_quality",
        "Hair simulation quality",
        "Quality of hair physics simulation.",
        0x520,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "timecycle_quality",
        "Time-of-day quality",
        "Quality of atmospheric time-of-day transitions.",
        0x61C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "imposter_quality",
        "Imposter quality",
        "Quality of distant imposter billboards (3 active tiers: Low, High, Ultra).",
        0x5D0,
        FieldKind::I32,
        IMPOSTER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "volumetrics_raymarch_resolution_unclamped",
        "Volumetric full resolution",
        "Unclamped ray-marching resolution for volumetric effects.",
        0x5E8,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Reset,
    ),
    adv_field(
        "water_reflection_res_x",
        "Water reflection width",
        "Horizontal resolution of planar water reflections.",
        0x5F0,
        FieldKind::I32,
        &[
            opt("256", 256.0),
            opt("512", 512.0),
            opt("1024", 1024.0),
            opt("2048", 2048.0),
        ],
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "water_reflection_res_y",
        "Water reflection height",
        "Vertical resolution of planar water reflections.",
        0x5F4,
        FieldKind::I32,
        &[
            opt("128", 128.0),
            opt("256", 256.0),
            opt("512", 512.0),
            opt("1024", 1024.0),
        ],
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "water_surface_wave_sim_quality",
        "Water wave simulation",
        "Surface wave simulation grid resolution (256 to 2048 across 4 tiers).",
        0x608,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "water_tessellation_quality",
        "Water tessellation",
        "Tessellation detail and grid size of water geometry.",
        0x60C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "shadow_alpha_shadow_quality",
        "See-through shadow quality",
        "Resolution fraction for alpha-tested shadows (Quarter, Half, or Full).",
        0x59C,
        FieldKind::I32,
        ALPHA_SHADOW_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "shadow_alpha_tinted_shadows",
        "Tinted see-through shadows",
        "Enables tinted shadows through translucent surfaces.",
        0x5A0,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "shadow_grass_shadows",
        "Grass shadows",
        "Enables shadows cast onto grass (Off or On).",
        0x5A4,
        FieldKind::I32,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "shadow_particle_shadows",
        "Particle shadows",
        "Enables shadows cast by particles.",
        0x5A9,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "world_height_shadow_quality",
        "Height-map shadow quality",
        "Distant terrain height-map shadow blend quality (clamped 0% to 100%).",
        0x614,
        FieldKind::F32,
        UNIT_PERCENT_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "decoration_resolution_shift",
        "Decoration texture shift",
        "Power-of-two downscale shift for decoration textures.",
        0x504,
        FieldKind::I32,
        STEPS_0_TO_3,
        ApplyTiming::Reset,
    ),
    adv_field(
        "lens_flares_screen_res_div_exponent",
        "Lens flare resolution shift",
        "Power-of-two downscale shift for lens flare render targets.",
        0x568,
        FieldKind::I32,
        &[
            opt("0", 0.0),
            opt("1", 1.0),
            opt("2", 2.0),
            opt("3", 3.0),
            opt("4", 4.0),
        ],
        ApplyTiming::Start(START_BOOT_RESOURCES),
    ),
    adv_field(
        "manual_mip_bias",
        "Texture level bias",
        "Manual texture mip bias (negative sharper, positive softer).",
        0x620,
        FieldKind::F32,
        &[
            opt("-2", -2.0),
            opt("-1", -1.0),
            opt("-0.5", -0.5),
            opt("0", 0.0),
            opt("0.5", 0.5),
            opt("1", 1.0),
        ],
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "texture_streaming_quality",
        "Texture streaming quality",
        "Quality tier for background texture streaming.",
        0x564,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "max_tex_upgrades_per_frame",
        "Texture upgrades a frame",
        "Maximum texture mip upgrades performed per frame.",
        0x560,
        FieldKind::I32,
        &[
            opt("1", 1.0),
            opt("2", 2.0),
            opt("5", 5.0),
            opt("10", 10.0),
            opt("20", 20.0),
            opt("40", 40.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "small_cull_threshold",
        "Small object cull size",
        "Screen-size threshold below which tiny objects are culled.",
        0x55C,
        FieldKind::F32,
        &[
            opt("0", 0.0),
            opt("0.5", 0.5),
            opt("1", 1.0),
            opt("2", 2.0),
            opt("4", 4.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "ped_prop_max_texture_quality",
        "People props texture limit",
        "Maximum texture quality for character props.",
        0x580,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "vehicle_max_texture_quality",
        "Vehicle texture limit",
        "Maximum texture quality for vehicles.",
        0x5D8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "vehicle_hd_count",
        "High-detail vehicles",
        "Maximum simultaneously loaded high-detail vehicles.",
        0x5DC,
        FieldKind::I32,
        &[
            opt("0", 0.0),
            opt("1", 1.0),
            opt("2", 2.0),
            opt("3", 3.0),
            opt("4", 4.0),
            opt("6", 6.0),
            opt("8", 8.0),
        ],
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "vehicle_lod_bias",
        "Vehicle detail bias",
        "LOD distance bias for vehicles.",
        0x5D4,
        FieldKind::F32,
        &[
            opt("-1", -1.0),
            opt("-0.5", -0.5),
            opt("0", 0.0),
            opt("0.5", 0.5),
            opt("1", 1.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "weapon_max_texture_quality",
        "Weapon texture limit",
        "Maximum texture quality for weapons.",
        0x610,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Start(START_BOOT_ONLY),
    ),
    adv_field(
        "tex_lod_scale_global",
        "Texture distance, all",
        "Global texture streaming distance scale.",
        0x528,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_mat_high",
        "Texture distance, high mat.",
        "Texture streaming distance scale for high-detail materials.",
        0x52C,
        FieldKind::F32,
        &[
            opt("0.0625", 0.0625),
            opt("0.125", 0.125),
            opt("0.1875", 0.1875),
            opt("0.25", 0.25),
            opt("0.375", 0.375),
            opt("0.5", 0.5),
            opt("1", 1.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_mat_med",
        "Texture distance, medium mat.",
        "Texture streaming distance scale for medium-detail materials.",
        0x530,
        FieldKind::F32,
        &[
            opt("0.125", 0.125),
            opt("0.25", 0.25),
            opt("0.375", 0.375),
            opt("0.5", 0.5),
            opt("0.75", 0.75),
            opt("1", 1.0),
            opt("2", 2.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_mat_low",
        "Texture distance, low mat.",
        "Texture streaming distance scale for low-detail materials.",
        0x534,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_buildings",
        "Texture distance, buildings",
        "Texture streaming distance scale for buildings.",
        0x538,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_objects",
        "Texture distance, objects",
        "Texture streaming distance scale for props and objects.",
        0x53C,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_hd",
        "Texture distance, HD models",
        "Texture streaming distance scale for high-detail models.",
        0x540,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_orphan_hd",
        "Texture distance, lone HD",
        "Texture streaming distance scale for standalone HD models.",
        0x544,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_lod",
        "Texture distance, distant",
        "Texture streaming distance scale for distant LOD models.",
        0x548,
        FieldKind::F32,
        &[
            opt("0.5", 0.5),
            opt("1", 1.0),
            opt("1.5", 1.5),
            opt("2", 2.0),
            opt("3", 3.0),
            opt("4", 4.0),
            opt("8", 8.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_slod1",
        "Texture distance, far 1",
        "Texture streaming distance scale for far LOD level 1.",
        0x54C,
        FieldKind::F32,
        &[
            opt("1", 1.0),
            opt("2", 2.0),
            opt("3", 3.0),
            opt("4", 4.0),
            opt("6", 6.0),
            opt("8", 8.0),
            opt("16", 16.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_slod2",
        "Texture distance, far 2",
        "Texture streaming distance scale for far LOD level 2.",
        0x550,
        FieldKind::F32,
        &[
            opt("2", 2.0),
            opt("4", 4.0),
            opt("6", 6.0),
            opt("8", 8.0),
            opt("12", 12.0),
            opt("16", 16.0),
            opt("32", 32.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_slod3",
        "Texture distance, far 3",
        "Texture streaming distance scale for far LOD level 3.",
        0x554,
        FieldKind::F32,
        &[
            opt("4", 4.0),
            opt("8", 8.0),
            opt("12", 12.0),
            opt("16", 16.0),
            opt("24", 24.0),
            opt("32", 32.0),
            opt("64", 64.0),
        ],
        ApplyTiming::Now,
    ),
    adv_field(
        "tex_lod_scale_slod4",
        "Texture distance, far 4",
        "Texture streaming distance scale for far LOD level 4.",
        0x558,
        FieldKind::F32,
        &[
            opt("8", 8.0),
            opt("16", 16.0),
            opt("24", 24.0),
            opt("32", 32.0),
            opt("48", 48.0),
            opt("64", 64.0),
            opt("128", 128.0),
        ],
        ApplyTiming::Now,
    ),
    // Append to keep prior slot indices stable. F1 and the INI group entries by page.
    make_opt(
        MenuTab::Display,
        "gameplay_view_width",
        "Gameplay FOV width (%)",
        "100% is the normal width. Higher values widen the gameplay view. Cutscenes are unchanged.",
        SettingTarget::GameplayViewWidth,
        &[
            opt("100", 100.0),
            opt("105", 105.0),
            opt("110", 110.0),
            opt("115", 115.0),
            opt("120", 120.0),
        ],
        ApplyTiming::Start("the title reads this setting once, at start"),
        None,
    ),
    make_opt(
        MenuTab::Display,
        "hud_safeframe",
        "HUD safe frame",
        "Minimap and HUD edges on 16:10 or ultrawide outputs. Auto keeps the game's margins.",
        SettingTarget::HudSafeframe,
        &[
            opt("auto", 0.0),
            opt("centered", 1.0),
            opt("full_width", 2.0),
        ],
        ApplyTiming::Start("the title reads this setting once, at start"),
        None,
    ),
    make_opt(
        MenuTab::Advanced,
        "tc_smooth_slod_fade",
        "Super-LOD fade",
        "Softens distant Super-LOD transition curves and extends far SLOD1/SLOD2 fade distances.",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::SmoothSlodFade),
        TC_SLOD_FADE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_SMOOTH_SLOD_FADE"),
    ),
    make_opt(
        MenuTab::Advanced,
        "tc_rt_bvh_distance",
        "RT BVH distance",
        "Extends live ray-tracing BVH reach by reducing angular falloff and raising ped/vehicle BVH radii.",
        SettingTarget::Timecycle(crate::timecycle::TimecycleDial::RtBvhDistance),
        TC_HIGH_ULTRA_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TC_RT_BVH_DISTANCE"),
    ),
    make_opt(
        MenuTab::Advanced,
        "upscaler_mip_scale",
        "Upscaler Mip Streaming",
        "Scales streamed texture mip distance by min(output/render, 2.0) when upscaling (stock is off).",
        SettingTarget::UpscalerMipScale,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_UPSCALER_MIP_SCALE"),
    ),
    make_opt(
        MenuTab::Advanced,
        "fast_drive_mip_popin",
        "Fast-Drive Mip Freeze Bypass",
        "Removes the 28 m/s vehicle speed gate that pauses high-res texture mip upgrades (stock is off).",
        SettingTarget::FastDriveMipPopIn,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_FAST_DRIVE_MIP_POPIN"),
    ),
    make_opt(
        MenuTab::Display,
        "postfx_vignette",
        "CPU Vignette",
        "Controls the renderer's post-process vignette darkening pass (stock is on).",
        SettingTarget::PostFxVignette,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_POSTFX_VIGNETTE"),
    ),
    make_opt(
        MenuTab::Display,
        "postfx_dark_edges",
        "Screen Dark Edges",
        "Controls peripheral screen-edge gradient darkening in post-processing (stock is on).",
        SettingTarget::PostFxDarkEdges,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_POSTFX_DARK_EDGES"),
    ),
    make_opt(
        MenuTab::Display,
        "postfx_lens_flare",
        "Lens Flare",
        "Controls optical sun and bright-light lens flare rendering (stock is on).",
        SettingTarget::PostFxLensFlare,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_POSTFX_LENS_FLARE"),
    ),
    make_opt(
        MenuTab::Display,
        "postfx_heat_haze",
        "Heat Haze",
        "Controls atmospheric thermal distortion shimmer layers (stock is on).",
        SettingTarget::PostFxHeatHaze,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_POSTFX_HEAT_HAZE"),
    ),
    make_opt(
        MenuTab::Display,
        "cutscene_black_bars",
        "Cutscene Black Bars",
        "Controls cinematic top/bottom letterbox bars during cutscenes (stock is on).",
        SettingTarget::CutsceneBlackBars,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_CUTSCENE_BLACK_BARS"),
    ),
    make_opt(
        MenuTab::Graphics,
        "high_end_pc",
        "PC Ultra Streaming Preset",
        "Opt-in High-End PC bundle: 4x LOD, 40/frame texture upgrades, 8 HD vehicles, Ultra texture distances, 16x Aniso, and Nyquist mip bias. Leaves console stock untouched when off.",
        SettingTarget::HighEndPcPreset,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
        Some("PEGASUS_HIGH_END_PC"),
    ),
    make_opt(
        MenuTab::Graphics,
        "aniso_16",
        "16x Anisotropic Filtering",
        "Forces 16x anisotropic filtering on linear/aniso texture samplers live while preserving point and shadow comparison samplers (stock is off).",
        SettingTarget::Aniso16,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_ANISO_16"),
    ),
    make_opt(
        MenuTab::Advanced,
        "texture_bias",
        "Live Texture Mip Bias",
        "Live sampler mip LOD bias override: Stock passthrough, Auto (Nyquist upscaler curve), or manual -3.0 to +2.0.",
        SettingTarget::TextureBias,
        TEXTURE_BIAS_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_TEXTURE_BIAS"),
    ),
    make_opt(
        MenuTab::Graphics,
        "rt_distant_full",
        "Full-Rate Distant RT Shadows",
        "Allocates and runs distant ray-traced sun shadows at native 1x1 full rate instead of half-rate checkerboard (stock is off).",
        SettingTarget::RtDistantFull,
        TOGGLE_CHOICES,
        ApplyTiming::Start(START_BOOT_RESOURCES),
        Some("PEGASUS_RT_DISTANT_FULL"),
    ),
    make_opt(
        MenuTab::Advanced,
        "gi_probe_latch",
        "GI Ultra Probe Spacing Latch",
        "Locks GI Ultra screen-probe spacing steady against dynamic probe-spacing drift without disturbing lower GI tiers (stock is off).",
        SettingTarget::GiProbeLatch,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_GI_PROBE_LATCH"),
    ),
    make_opt(
        MenuTab::Graphics,
        "rtao_enabled",
        "Standalone RT Ambient Occlusion",
        "Opt-in DXR 1.1 Inline RayQuery contact ambient occlusion compute pass over existing TLAS and G-buffer (stock is off; zero overhead when off).",
        SettingTarget::RtaoEnabled,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_RTAO"),
    ),
    make_opt(
        MenuTab::Graphics,
        "rtao_quality",
        "Standalone RTAO Quality",
        "Ray count and radius preset for Standalone RT Ambient Occlusion (Performance 1 rpp, Balanced 2 rpp, Quality 4 rpp).",
        SettingTarget::RtaoQuality,
        RTAO_QUALITY_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_RTAO_QUALITY"),
    ),
    make_opt(
        MenuTab::Graphics,
        "solarius_gi",
        "Solarius RT Overdrive",
        "Opt-in multi-bounce ray-traced diffuse lighting (2-4 bounces) with temporal resolve & DLSS-RR. Off by default; needs RT.",
        SettingTarget::SolariusGi,
        SOLARIUS_GI_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_SOLARIUS_GI"),
    ),
    make_opt(
        MenuTab::Display,
        "hdr_tonemapper",
        "HDR Tone Mapper",
        "Selects the SDR fallback / HDR tone-mapping curve: Game (stock), Neutral (Khronos PBR Neutral), or Filmic (ACES-inspired).",
        SettingTarget::HdrToneMapper,
        HDR_TONEMAPPER_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_HDR_TONEMAPPER"),
    ),
];

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn settings_catalog_keys_and_block_bounds_are_valid() {
        let mut seen = HashSet::new();
        for item in SETTINGS {
            assert!(seen.insert(item.key), "duplicate setting key: {}", item.key);
            assert!(
                !item.choices.is_empty(),
                "setting {} has no choices",
                item.key
            );
            match item.target {
                SettingTarget::Field { at, kind } => {
                    let byte_w = match kind {
                        FieldKind::Bool => 1,
                        FieldKind::U32 | FieldKind::I32 | FieldKind::F32 => 4,
                    };
                    assert!(
                        at + byte_w <= BLOCK_SIZE,
                        "field {} out of bounds",
                        item.key
                    );
                    assert!(item.target.writes_title_block());
                    assert!(item.target.layer_default().is_none());
                }
                SettingTarget::OutputSize {
                    width_at,
                    height_at,
                } => {
                    assert!(width_at + 4 <= BLOCK_SIZE && height_at + 4 <= BLOCK_SIZE);
                    assert!(item.target.writes_title_block());
                    assert!(item.target.layer_default().is_none());
                }
                other => {
                    assert!(!other.writes_title_block());
                    assert!(other.layer_default().is_some());
                }
            }
        }
    }

    #[test]
    fn xess_is_an_explicit_independent_choice_after_the_legacy_providers() {
        for (key, env, legacy) in [
            (
                "upscaler",
                "PEGASUS_UPSCALER",
                &[("dlss", 1.0), ("fsr", 2.0), ("off", 0.0)][..],
            ),
            (
                "frame_generator",
                "PEGASUS_FRAME_GENERATOR",
                &[("dlss", 1.0), ("fsr", 2.0)][..],
            ),
        ] {
            let setting = find_setting(key);
            assert_eq!(setting.env, Some(env));
            assert_eq!(
                setting.target.layer_default(),
                Some("DLSS where available, else FSR")
            );
            let (last, rest) = setting.choices.split_last().unwrap();
            assert_eq!(*last, opt("xess", 3.0));
            assert!(
                rest.iter()
                    .map(|c| (c.text, c.value))
                    .eq(legacy.iter().copied())
            );
        }
        assert_eq!(
            SettingTarget::FrameGenerationEnabled.layer_default(),
            Some("off")
        );
        assert_eq!(
            SettingTarget::UpscalerScale.layer_default(),
            Some("quality")
        );
    }

    #[test]
    fn output_presets_keep_legacy_indices_and_exact_packed_dimensions() {
        let output = find_setting("resolution");
        assert_eq!(output.env, Some("PEGASUS_RESOLUTION"));
        assert!(matches!(output.when, ApplyTiming::Start(_)));
        let expected = [
            (3840, 2160),
            (2560, 1440),
            (1920, 1080),
            (1664, 936),
            (1280, 720),
            (1920, 1200),
            (2560, 1600),
            (3840, 2400),
            (2560, 1080),
            (3440, 1440),
            (3840, 1600),
            (5120, 1440),
        ];
        assert_eq!(output.choices.len(), expected.len());
        for (choice, (w, h)) in output.choices.iter().zip(expected) {
            assert_eq!(choice.text, format!("{w}x{h}"));
            assert_eq!(choice.value, f64::from((w << 16) | h));
            assert_eq!(unpack_size(choice.value), (w, h));
            assert_eq!(is_extended_output_size(w, h), w * 9 != h * 16);
        }
        assert!(!is_extended_output_size(3200, 2000));
        assert!(!is_extended_output_size(3439, 65536 + 1440));
    }

    fn find_setting(key: &str) -> &'static OptionSpec {
        SETTINGS
            .iter()
            .find(|s| s.key == key)
            .unwrap_or_else(|| panic!("missing setting {key}"))
    }

    #[test]
    fn ps5_pro_dials_match_title_fields_and_choices() {
        let expected = [
            ("bvh_quality", 0x4F8, FieldKind::I32, "ultra"),
            ("global_illumination_quality", 0x4A8, FieldKind::I32, "high"),
            ("shadow_alpha_shadow_quality", 0x59C, FieldKind::I32, "full"),
            ("rt_directional_shadows", 0x588, FieldKind::I32, "off"),
            ("rt_local_shadows", 0x58C, FieldKind::I32, "off"),
            ("directional_shadow_quality", 0x4A0, FieldKind::I32, "2048"),
            ("local_shadow_quality", 0x4B8, FieldKind::I32, "high"),
            ("reflection_quality", 0x4C4, FieldKind::I32, "high"),
            (
                "volumetrics_raymarch_resolution_unclamped",
                0x5E8,
                FieldKind::Bool,
                "on",
            ),
            ("water_lighting_quality", 0x5EC, FieldKind::I32, "high"),
        ];
        assert_eq!(PS5_PRO_BASE_DIALS.len(), expected.len());
        for (key, at, kind, text) in expected {
            let spec = find_setting(key);
            assert_eq!(spec.target, SettingTarget::Field { at, kind }, "{key}");
            let raw = spec.choices.iter().find(|c| c.text == text).unwrap().value;
            assert!(PS5_PRO_BASE_DIALS.contains(&(key, raw)), "{key}");
        }
        let scale = find_setting("motion_blur_scale");
        assert_eq!(
            scale.target,
            SettingTarget::Field {
                at: 0x574,
                kind: FieldKind::F32
            }
        );
        assert!(scale.choices.contains(&opt("1", PS5_PRO_MOTION_BLUR_SCALE)));
        assert!(is_legacy_ignored_key("rt_lod_light_shadows"));
        assert!(is_legacy_ignored_key("disable_local_exposure"));
        assert!(is_legacy_ignored_key("tree_tessellation_enabled"));
    }

    #[test]
    fn honest_enum_remappings_and_deduplicated_tiers() {
        let sun = find_setting("directional_shadow_quality");
        let sun_pairs: Vec<(&str, f64)> = sun.choices.iter().map(|c| (c.text, c.value)).collect();
        assert_eq!(
            sun_pairs,
            [("1280", 1.0), ("1536", 0.0), ("2048", 2.0), ("4096", 3.0),]
        );

        let alpha = find_setting("shadow_alpha_shadow_quality");
        let alpha_pairs: Vec<(&str, f64)> =
            alpha.choices.iter().map(|c| (c.text, c.value)).collect();
        assert_eq!(
            alpha_pairs,
            [("quarter", 0.0), ("half", 1.0), ("full", 2.0)]
        );

        for clamped_key in [
            "directional_screen_space_shadow_quality",
            "world_height_shadow_quality",
        ] {
            let spec = find_setting(clamped_key);
            let vals: Vec<f64> = spec.choices.iter().map(|c| c.value).collect();
            assert_eq!(vals, [0.0, 0.25, 0.5, 0.75, 1.0], "{clamped_key}");
        }

        for two_tier_01 in ["reflection_quality", "lighting_quality"] {
            let spec = find_setting(two_tier_01);
            let vals: Vec<f64> = spec.choices.iter().map(|c| c.value).collect();
            assert_eq!(vals, [0.0, 1.0], "{two_tier_01}");
        }
        for three_tier_012 in [
            "subsurface_scatter_quality",
            "decal_quality",
            "fur_display_quality",
        ] {
            let spec = find_setting(three_tier_012);
            let pairs: Vec<(&str, f64)> = spec.choices.iter().map(|c| (c.text, c.value)).collect();
            assert_eq!(
                pairs,
                [("low", 0.0), ("medium", 1.0), ("high", 2.0)],
                "{three_tier_012}"
            );
        }
        let alpha_trans = find_setting("alpha_transmission");
        let alpha_trans_pairs: Vec<(&str, f64)> = alpha_trans
            .choices
            .iter()
            .map(|c| (c.text, c.value))
            .collect();
        assert_eq!(
            alpha_trans_pairs,
            [("off", 0.0), ("medium", 1.0), ("high", 2.0)]
        );
        for bool_enum in [
            "shadow_grass_shadows",
            "rt_directional_shadows",
            "rt_local_shadows",
        ] {
            let spec = find_setting(bool_enum);
            let pairs: Vec<(&str, f64)> = spec.choices.iter().map(|c| (c.text, c.value)).collect();
            assert_eq!(pairs, [("off", 0.0), ("on", 1.0)], "{bool_enum}");
        }

        let water_light = find_setting("water_lighting_quality");
        let water_pairs: Vec<(&str, f64)> = water_light
            .choices
            .iter()
            .map(|c| (c.text, c.value))
            .collect();
        assert_eq!(water_pairs, [("off", 0.0), ("medium", 1.0), ("high", 2.0)]);

        let gi = find_setting("global_illumination_quality");
        let gi_pairs: Vec<(&str, f64)> = gi.choices.iter().map(|c| (c.text, c.value)).collect();
        assert_eq!(
            gi_pairs,
            [("low", 0.0), ("medium", 1.0), ("high", 2.0), ("ultra", 3.0)]
        );

        let csm_res = find_setting("csm_resolution");
        let csm_res_pairs: Vec<(&str, f64)> =
            csm_res.choices.iter().map(|c| (c.text, c.value)).collect();
        assert_eq!(
            csm_res_pairs,
            [
                ("stock", 0.0),
                ("2048", 2048.0),
                ("3072", 3072.0),
                ("4096", 4096.0)
            ]
        );
        assert_eq!(csm_res.target.layer_default(), Some("stock"));

        let csm_lam = find_setting("csm_cascade_lambda");
        let csm_lam_pairs: Vec<(&str, f64)> =
            csm_lam.choices.iter().map(|c| (c.text, c.value)).collect();
        assert_eq!(
            csm_lam_pairs,
            [("stock", 0.0), ("0.78", 0.78), ("0.85", 0.85)]
        );
        assert_eq!(csm_lam.target.layer_default(), Some("stock"));

        let raw_refl = find_setting("raw_reflections");
        assert_eq!(raw_refl.target, SettingTarget::RawReflections);
        assert_eq!(raw_refl.target.layer_default(), Some("on"));

        let imposter = find_setting("imposter_quality");
        assert_eq!(
            imposter.choices.iter().map(|c| c.value).collect::<Vec<_>>(),
            [0.0, 1.0, 2.0, 3.0]
        );
        let bvh = find_setting("bvh_quality");
        assert_eq!(
            bvh.choices.iter().map(|c| c.value).collect::<Vec<_>>(),
            [0.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn hidden_dials_unlocked_and_zero_backing_placebos_removed() {
        let unlocked = [
            ("ambient_lighting_quality", 0x494, FieldKind::I32, 4),
            ("volumetrics_raymarch_quality", 0x5E4, FieldKind::I32, 4),
            ("particle_lighting_quality", 0x578, FieldKind::I32, 4),
            ("hair_display_quality", 0x4B0, FieldKind::I32, 4),
            ("terrain_virtual_texture_quality", 0x5BC, FieldKind::I32, 3),
            ("internal_sharpen", 0x5B0, FieldKind::Bool, 2),
            ("sharpen_intensity", 0x2C8, FieldKind::F32, 11),
        ];
        for (key, offset, kind, count) in unlocked {
            let spec = find_setting(key);
            assert_eq!(
                spec.target,
                SettingTarget::Field { at: offset, kind },
                "{key}"
            );
            assert_eq!(spec.choices.len(), count, "{key}");
        }

        assert_eq!(LEGACY_IGNORED_KEYS.len(), 18);
        assert!(is_legacy_ignored_key("full_rt"));
        assert!(is_legacy_ignored_key("disable_local_exposure"));
        assert!(is_legacy_ignored_key("tree_tessellation_enabled"));
        for retired in LEGACY_IGNORED_KEYS {
            assert!(is_legacy_ignored_key(retired));
            assert!(
                !SETTINGS.iter().any(|s| s.key == *retired),
                "retired setting {retired} must not be exposed in SETTINGS"
            );
        }
    }

    #[test]
    fn live_apply_vs_restart_classification_matches_binary_truth() {
        for start_key in [
            "resolution",
            "console_profile",
            "vrs_enabled",
            "bvh_quality",
            "rt_directional_shadows",
            "rt_local_shadows",
            "rt_dynamic_shadows",
            "hair_gpu_memory_budget",
            "water_reflection_res_x",
            "water_reflection_res_y",
            "water_surface_wave_sim_quality",
            "water_tessellation_quality",
            "shadow_alpha_shadow_quality",
            "lens_flares_screen_res_div_exponent",
            "manual_mip_bias",
            "ped_prop_max_texture_quality",
            "vehicle_max_texture_quality",
            "vehicle_hd_count",
            "weapon_max_texture_quality",
        ] {
            assert!(
                matches!(find_setting(start_key).when, ApplyTiming::Start(_)),
                "{start_key} must require restart"
            );
        }
        for reset_key in [
            "ambient_lighting_quality",
            "volumetrics_raymarch_quality",
            "particle_lighting_quality",
            "hair_display_quality",
            "terrain_virtual_texture_quality",
            "directional_shadow_quality",
            "shadow_soft_shadows",
            "global_illumination_quality",
        ] {
            assert_eq!(
                find_setting(reset_key).when,
                ApplyTiming::Reset,
                "{reset_key}"
            );
        }
        for now_key in [
            "internal_sharpen",
            "sharpen_intensity",
            "lighting_quality",
            "directional_screen_space_shadow_quality",
            "world_height_shadow_quality",
            "alpha_transmission",
            "shadow_grass_shadows",
            "decal_quality",
            "imposter_quality",
            "tc_film_grain",
            "tc_chromatic_aberration",
            "tc_vignette",
            "tc_rt_reflection_roughness",
            "tc_gi_probe_bounce",
            "tc_crystal_water",
            "tc_smooth_slod_fade",
            "tc_rt_bvh_distance",
            "fg_rt_water",
            "fg_rt_lights",
        ] {
            assert_eq!(find_setting(now_key).when, ApplyTiming::Now, "{now_key}");
        }
    }

    #[test]
    fn all_eight_timecycle_dials_match_enum_keys_env_vars_and_console_defaults() {
        for dial in crate::timecycle::TimecycleDial::ALL {
            let spec = find_setting(dial.key());
            assert_eq!(spec.target, SettingTarget::Timecycle(dial));
            assert_eq!(spec.target.layer_default(), Some("console_default"));
            assert!(!spec.target.writes_title_block());
            assert_eq!(spec.env, Some(dial.env_var()));
            assert_eq!(spec.when, ApplyTiming::Now);
        }
    }

    #[test]
    fn pass31_mip_streaming_and_postfx_toggles_preserve_stock_console_defaults() {
        for (key, target, expected_default, env) in [
            (
                "upscaler_mip_scale",
                SettingTarget::UpscalerMipScale,
                "off",
                "PEGASUS_UPSCALER_MIP_SCALE",
            ),
            (
                "fast_drive_mip_popin",
                SettingTarget::FastDriveMipPopIn,
                "off",
                "PEGASUS_FAST_DRIVE_MIP_POPIN",
            ),
            (
                "postfx_vignette",
                SettingTarget::PostFxVignette,
                "on",
                "PEGASUS_POSTFX_VIGNETTE",
            ),
            (
                "postfx_dark_edges",
                SettingTarget::PostFxDarkEdges,
                "on",
                "PEGASUS_POSTFX_DARK_EDGES",
            ),
            (
                "postfx_lens_flare",
                SettingTarget::PostFxLensFlare,
                "on",
                "PEGASUS_POSTFX_LENS_FLARE",
            ),
            (
                "postfx_heat_haze",
                SettingTarget::PostFxHeatHaze,
                "on",
                "PEGASUS_POSTFX_HEAT_HAZE",
            ),
            (
                "cutscene_black_bars",
                SettingTarget::CutsceneBlackBars,
                "on",
                "PEGASUS_CUTSCENE_BLACK_BARS",
            ),
        ] {
            let spec = find_setting(key);
            assert_eq!(spec.target, target, "{key}");
            assert_eq!(spec.target.layer_default(), Some(expected_default), "{key}");
            assert!(!spec.target.writes_title_block(), "{key}");
            assert_eq!(spec.env, Some(env), "{key}");
            assert_eq!(spec.when, ApplyTiming::Now, "{key}");
            let pairs: Vec<(&str, f64)> = spec.choices.iter().map(|c| (c.text, c.value)).collect();
            assert_eq!(pairs, [("off", 0.0), ("on", 1.0)], "{key}");
        }
    }

    #[test]
    fn pass32_inquisitor_overlay_settings_default_off_and_match_launcher_ini_keys() {
        let mode = find_setting("inquisitor_mode");
        assert_eq!(mode.page, MenuTab::Overlay);
        assert_eq!(mode.target, SettingTarget::InquisitorMode);
        assert_eq!(mode.target.layer_default(), Some("off"));
        assert!(!mode.target.writes_title_block());
        assert_eq!(mode.when, ApplyTiming::Now);
        assert_eq!(mode.env, Some("PEGASUS_INQUISITOR"));
        assert_eq!(
            mode.choices
                .iter()
                .map(|c| (c.text, c.value))
                .collect::<Vec<_>>(),
            [("off", 0.0), ("on", 1.0)]
        );

        let pause = find_setting("inquisitor_pause");
        assert_eq!(pause.page, MenuTab::Overlay);
        assert_eq!(pause.target, SettingTarget::InquisitorPause);
        assert_eq!(pause.target.layer_default(), Some("off"));
        assert!(!pause.target.writes_title_block());
        assert_eq!(pause.when, ApplyTiming::Now);
        assert_eq!(pause.env, Some("PEGASUS_INQUISITOR_PAUSE"));
        assert_eq!(
            pause
                .choices
                .iter()
                .map(|c| (c.text, c.value))
                .collect::<Vec<_>>(),
            [("off", 0.0), ("on", 1.0)]
        );

        let sens = find_setting("inquisitor_sensitivity");
        assert_eq!(sens.page, MenuTab::Overlay);
        assert_eq!(sens.target, SettingTarget::InquisitorSensitivity);
        assert_eq!(sens.target.layer_default(), Some("standard"));
        assert!(!sens.target.writes_title_block());
        assert_eq!(sens.when, ApplyTiming::Now);
        assert_eq!(sens.env, Some("PEGASUS_INQUISITOR_SENSITIVITY"));
        assert_eq!(
            sens.choices
                .iter()
                .map(|c| (c.text, c.value))
                .collect::<Vec<_>>(),
            [("strict", 0.0), ("standard", 1.0), ("relaxed", 2.0)]
        );
    }

    #[test]
    fn crown_p3_lod4x_pc_ultra_dials_and_new_visual_controls_preserve_console_defaults() {
        let lod = find_setting("lod_scale");
        assert_eq!(lod.choices.last(), Some(&opt("4", 4.0)));
        assert_eq!(lod.when, ApplyTiming::Now);

        // Verify PC Ultra bundle maps 1:1 to real catalog fields and exact selectable choices.
        assert_eq!(PC_ULTRA_BASE_DIALS.len(), 18);
        for &(key, val) in PC_ULTRA_BASE_DIALS {
            let spec = find_setting(key);
            assert!(
                spec.target.writes_title_block(),
                "PC Ultra dial {key} must back a real native CSettings field"
            );
            assert!(
                spec.choices.iter().any(|c| (c.value - val).abs() < 1e-6),
                "PC Ultra dial {key}={val} must exist in catalog choices"
            );
        }
        // ssro_sample_count (+0x5B8) has 0 retail readers and stays retired (zero placebo).
        assert!(is_legacy_ignored_key("ssro_sample_count"));

        // Verify HDR paper-white 203 nits ITU-R BT.2408 default and tone-mapper control.
        let pw = find_setting("hdr_paper_white");
        assert_eq!(pw.target.layer_default(), Some("203"));
        assert!(pw.choices.contains(&opt("203", 203.0)));

        // Every new Phase 3 setting defaults to pure Xbox Series X stock NO-OP.
        for (key, target, expected_default, env) in [
            (
                "high_end_pc",
                SettingTarget::HighEndPcPreset,
                "off",
                "PEGASUS_HIGH_END_PC",
            ),
            (
                "aniso_16",
                SettingTarget::Aniso16,
                "off",
                "PEGASUS_ANISO_16",
            ),
            (
                "texture_bias",
                SettingTarget::TextureBias,
                "stock",
                "PEGASUS_TEXTURE_BIAS",
            ),
            (
                "rt_distant_full",
                SettingTarget::RtDistantFull,
                "off",
                "PEGASUS_RT_DISTANT_FULL",
            ),
            (
                "gi_probe_latch",
                SettingTarget::GiProbeLatch,
                "off",
                "PEGASUS_GI_PROBE_LATCH",
            ),
            (
                "rtao_enabled",
                SettingTarget::RtaoEnabled,
                "off",
                "PEGASUS_RTAO",
            ),
            (
                "rtao_quality",
                SettingTarget::RtaoQuality,
                "balanced",
                "PEGASUS_RTAO_QUALITY",
            ),
            (
                "solarius_gi",
                SettingTarget::SolariusGi,
                "off",
                "PEGASUS_SOLARIUS_GI",
            ),
            (
                "hdr_tonemapper",
                SettingTarget::HdrToneMapper,
                "game",
                "PEGASUS_HDR_TONEMAPPER",
            ),
        ] {
            let spec = find_setting(key);
            assert_eq!(spec.target, target, "{key}");
            assert_eq!(spec.target.layer_default(), Some(expected_default), "{key}");
            assert!(!spec.target.writes_title_block(), "{key}");
            assert_eq!(spec.env, Some(env), "{key}");
        }
    }

    #[test]
    fn solarius_gi_catalog_metadata_is_player_facing_and_opsec_clean() {
        let spec = find_setting("solarius_gi");
        assert_eq!(spec.page, MenuTab::Graphics);
        assert_eq!(spec.label, "Solarius RT Overdrive");
        let lower = format!("{} {}", spec.label, spec.about).to_ascii_lowercase();
        for forbidden in ["0x", "34fb51b8", "a53a7977", "rage", "rpp", "dxr", "tlas"] {
            assert!(
                !lower.contains(forbidden),
                "unexpected technical/internal token {forbidden:?} in solarius_gi copy: {lower:?}"
            );
        }
        assert_eq!(
            spec.choices.iter().map(|c| c.text).collect::<Vec<_>>(),
            vec!["off", "high", "overdrive"]
        );
    }
}
