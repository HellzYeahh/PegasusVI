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
    /// Render scale while DLSS or FSR answers the title's upscaler.
    UpscalerScale, // layer-owned upscaler quality preset
    /// NVIDIA Reflex low-latency mode (`pegasus_gpu::reflex`): 0 off, 1 on, 2 boost.
    Reflex, // layer-owned low-latency pacing mode
    /// Upscaler backend (`pegasus_gpu::dlss`): 0 title's own, 1 DLSS, 2 FSR.
    Upscaler, // layer-owned upscaler backend selector
    /// DLSS upscaler model preset (`pegasus_gpu::dlss`): 0 Auto, 1 CNN (E), 2 Transformer (M).
    UpscalerModel, // layer-owned DLSS model preset
    /// DLSS Ray Reconstruction in place of DLSS Super Resolution (`pegasus_gpu::dlss`): 0 off, 1 on.
    RayReconstruction, // layer-owned DLSS-RR toggle
    /// Full ray tracing (`pegasus_gpu::fullrt`): 0 off, 1 on.
    FullRt, // layer-owned full RT overdrive toggle
    /// Post-upscale sharpening strength (`pegasus_gpu::sharpen`): 0.0 to 1.0.
    Sharpening, // layer-owned sharpening intensity
    /// Live exposure brightness offset in EV (`pegasus_gpu::planes`): -2.0 to +2.0.
    Exposure, // layer-owned exposure EV bias
    /// Master frame generation switch (`pegasus_gpu::dlssfg`): 0 off, 1 on.
    FrameGenerationEnabled, // layer-owned FG master toggle
    /// Generated frames multiplier (`pegasus_gpu::dlssfg`): 1 (2x) to 5 (6x).
    FrameGeneration, // layer-owned FG multiplier
    /// Frame generator backend (`pegasus_gpu::dlssfg`): 1 DLSS, 2 FSR.
    FrameGenerator, // layer-owned FG backend selector
    /// Console hardware profile (`pegasus_hle::console`): 0 Series X, 1 Series S.
    ConsoleProfile, // layer-owned Scarlett SKU profile
    /// Streamed texture mip-drop levels (`pegasus_gpu::cardmem`): 0 to 2.
    TextureDetail, // layer-owned mip-drop bias
    /// Display language for PegasusVI UI and advisor (`pegasus_core::i18n`).
    Language, // layer-owned UI locale
    /// Performance HUD visibility (`pegasus_gpu::overlay::perf`): 0 off, 1 on.
    PerfOverlay, // layer-owned F2 HUD toggle
    /// Performance HUD style (`pegasus_gpu::overlay::perf`): 0 simple, 1 medium, 2 extended.
    OverlayStyle, // layer-owned F2 HUD layout style
    /// Two `u32` fields inside the title's settings block: output width and height.
    OutputSize {
        width_at: BlockOffset,
        height_at: BlockOffset,
    },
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
            | Self::FullRt
            | Self::Sharpening
            | Self::FrameGenerationEnabled
            | Self::PerfOverlay => Some("off"),
            Self::UpscalerScale => Some("performance"),
            Self::Exposure => Some("0.0 EV"),
            Self::Reflex => Some("on"),
            Self::FrameGeneration => Some("2x"),
            Self::ConsoleProfile => Some("series-x"),
            Self::TextureDetail => Some("full"),
            Self::OverlayStyle => Some("extended"),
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

const TOGGLE_CHOICES: &[OptionChoice] = &[opt("off", 0.0), opt("on", 1.0)];
const TIER_CHOICES: &[OptionChoice] = &[
    opt("low", 0.0),
    opt("medium", 1.0),
    opt("high", 2.0),
    opt("ultra", 3.0),
];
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
];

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

/// Complete catalog of options offered in `settings.ini` and the `F1` Settings Menu.
pub const SETTINGS: &[OptionSpec] = &[
    // =========================================================================
    // Display (Top 9 visible without scrolling: 0..=8)
    // =========================================================================
    make_opt(
        MenuTab::Display,
        "render_resolution",
        "Render resolution",
        "Internal render resolution before upscaling. Auto follows Upscaler quality; fixed sizes apply live via frame reset.",
        SettingTarget::RenderResolution,
        RENDER_RES_CHOICES,
        ApplyTiming::Reset,
        Some("PEGASUS_RENDER_RESOLUTION"),
    ),
    make_opt(
        MenuTab::Display,
        "upscaler",
        "Upscaler",
        "Upscaler backend: NVIDIA DLSS, AMD FSR, or Off (title's built-in upscaler).",
        SettingTarget::Upscaler,
        &[opt("dlss", 1.0), opt("fsr", 2.0), opt("off", 0.0)],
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
        "Internal render resolution ratio while DLSS or FSR is active: Native (DLAA) 1.0, Quality 0.667, Balanced 0.58, Performance 0.50, Ultra Performance 0.333.",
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
        "Enables or disables live AI frame generation between rendered frames (requires DLSS or FSR upscaling).",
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
        "Output size the title presents at: window, back buffers, and output-sized targets.",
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
    block_opt(
        MenuTab::Display,
        "desired_fps",
        "FPS Target",
        "Auxiliary desired frame-rate target in the title's settings block (30, 60, or Unlocked).",
        0x49C,
        FieldKind::U32,
        &[opt("30", 30.0), opt("60", 60.0), opt("unlocked", 0.0)],
        ApplyTiming::Now,
        Some("PEGASUS_DESIRED_FPS"),
    ),
    make_opt(
        MenuTab::Display,
        "frame_generator",
        "Frame generator",
        "Backend used for frame generation: NVIDIA DLSS Frame Generation or AMD FSR Frame Generation.",
        SettingTarget::FrameGenerator,
        &[opt("dlss", 1.0), opt("fsr", 2.0)],
        ApplyTiming::Now,
        Some("PEGASUS_FRAME_GENERATOR"),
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
        "upscaler_sharpening",
        "Upscaler sharpening",
        "Post-upscale sharpening strength (FSR RCAS under FSR, NVIDIA Image Scaling under DLSS).",
        SettingTarget::Sharpening,
        SHARPEN_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_SHARPENING"),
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
    block_opt(
        MenuTab::Display,
        "scaling_mode",
        "Render scale (title's)",
        "The title's native render ratio relative to output size (ignored when DLSS or FSR is active).",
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
        "Console hardware profile reported to the title (memory budgets, FidelityFX shader paths, and base preset).",
        SettingTarget::ConsoleProfile,
        &[opt("series-x", 0.0), opt("series-s", 1.0)],
        ApplyTiming::Start(
            "the title sets its console memory pools and base rendering profile once, at start",
        ),
        Some("PEGASUS_CONSOLE_PROFILE"),
    ),
    make_opt(
        MenuTab::Graphics,
        "full_rt",
        "Full ray tracing",
        "Ray tracing without the console's economies: every reflection ray, densest shadow rays, top dials. Best with DLSS-RR.",
        SettingTarget::FullRt,
        TOGGLE_CHOICES,
        ApplyTiming::Start("the title's ray tracing programs and dials are chosen once, at start"),
        Some("PEGASUS_FULL_RT"),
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
    gfx_field(
        "global_illumination_quality",
        "Global illumination quality",
        "Quality of the global illumination. Ultra traces at full resolution and smears in motion; High, at half, is the clean maximum.",
        0x4A8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "lighting_quality",
        "Lighting quality",
        "Quality of direct and indirect lighting.",
        0x4B4,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "directional_shadow_quality",
        "Sun shadow quality",
        "Quality of directional sunlight shadows.",
        0x4A0,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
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
        "Soft shadow penumbra filtering quality.",
        0x5AC,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Reset,
    ),
    gfx_field(
        "reflection_quality",
        "Reflection quality",
        "Quality of world and surface reflections.",
        0x4C4,
        FieldKind::I32,
        TIER_CHOICES,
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
        "volumetrics_quality",
        "Volumetrics quality",
        "Quality of volumetric fog, clouds, and light shafts.",
        0x4D8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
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
        "water_quality",
        "Water quality",
        "Overall water rendering quality.",
        0x4DC,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    gfx_field(
        "water_lighting_quality",
        "Water lighting quality",
        "Quality of lighting and shading on water surfaces.",
        0x5EC,
        FieldKind::I32,
        TIER_CHOICES,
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
        "subsurface_scatter_quality",
        "Subsurface scattering",
        "Quality of subsurface scattering on skin and foliage.",
        0x4C8,
        FieldKind::I32,
        TIER_CHOICES,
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
        "Quality of surface decals.",
        0x500,
        FieldKind::I32,
        TIER_CHOICES,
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
        "grass_lod",
        "Grass detail distance",
        "Distance scale for grass detail rendering.",
        0x518,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    gfx_field(
        "lod_scale",
        "Object detail distance",
        "Distance scale for world object level of detail.",
        0x524,
        FieldKind::F32,
        DIST_SCALE_STD,
        ApplyTiming::Now,
    ),
    // =========================================================================
    // Advanced
    // =========================================================================
    block_opt(
        MenuTab::Advanced,
        "async_compute_enabled",
        "Asynchronous compute",
        "Lets the title schedule work on its asynchronous compute queue.",
        0x4F0,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
        Some("PEGASUS_ASYNC_COMPUTE"),
    ),
    adv_field(
        "transfer_queues_enabled",
        "Transfer queues",
        "Lets the title use its copy/transfer queues.",
        0x5C4,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "vrs_enabled",
        "Variable-rate shading",
        "Enables variable-rate shading where supported.",
        0x619,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "bvh_quality",
        "Ray-tracing structure quality",
        "Quality of ray-tracing acceleration structures.",
        0x4F8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "rt_directional_shadows",
        "Ray-traced sun shadows",
        "Ray-traced directional sun shadows.",
        0x588,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "rt_local_shadows",
        "Ray-traced local shadows",
        "Ray-traced shadows from local lights.",
        0x58C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "rt_lod_light_shadows",
        "Ray-traced distant lights",
        "Ray-traced shadows from distant lights.",
        0x590,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "rt_dynamic_shadows",
        "Ray-traced moving shadows",
        "Ray-traced shadows for moving objects.",
        0x591,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "alpha_transmission",
        "Light through thin surfaces",
        "Quality of light transmission through foliage and cloth.",
        0x4F4,
        FieldKind::I32,
        TIER_CHOICES,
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
        "Quality of screen-space contact shadows from the sun.",
        0x50C,
        FieldKind::F32,
        STEPS_0_TO_3,
        ApplyTiming::Now,
    ),
    adv_field(
        "fur_display_quality",
        "Fur display quality",
        "Quality of fur rendering.",
        0x514,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "hair_gpu_memory_budget",
        "Hair memory budget",
        "GPU memory budget allocated to strand hair.",
        0x51C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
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
        "pom_quality",
        "Parallax occlusion quality",
        "Quality of parallax occlusion mapping.",
        0x584,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "ssro_sample_count",
        "Screen-space samples",
        "Sample count for screen-space reflections and occlusion.",
        0x5B8,
        FieldKind::I32,
        &[opt("1", 1.0), opt("2", 2.0), opt("4", 4.0), opt("8", 8.0)],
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
        "tree_tessellation_enabled",
        "Tree tessellation",
        "Geometric tessellation on tree trunks and branches.",
        0x5CC,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "imposter_quality",
        "Imposter quality",
        "Quality of distant imposter billboards.",
        0x5D0,
        FieldKind::I32,
        TIER_CHOICES,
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
        ApplyTiming::Now,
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
        ApplyTiming::Now,
    ),
    adv_field(
        "water_reflection_ssr",
        "Water screen-space reflection",
        "Enables screen-space reflections on water surfaces.",
        0x5F8,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "water_surface_wave_sim_quality",
        "Water wave simulation",
        "Quality of surface wave simulation.",
        0x608,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "water_tessellation_quality",
        "Water tessellation",
        "Tessellation detail of water geometry.",
        0x60C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "shadow_alpha_shadow_quality",
        "See-through shadow quality",
        "Quality of shadows cast by alpha-tested surfaces.",
        0x59C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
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
        "Quality of shadows cast onto grass.",
        0x5A4,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "shadow_long_shadows",
        "Long shadows",
        "Enables extended long sun shadows at low angles.",
        0x5A8,
        FieldKind::Bool,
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
        "Quality of distant terrain height-map shadows.",
        0x614,
        FieldKind::F32,
        STEPS_0_TO_3,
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
        ApplyTiming::Now,
    ),
    adv_field(
        "map_msaa",
        "Map multisampling",
        "Enables MSAA on the pause map.",
        0x618,
        FieldKind::Bool,
        TOGGLE_CHOICES,
        ApplyTiming::Now,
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
        ApplyTiming::Now,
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
        "ped_max_texture_quality",
        "People texture limit",
        "Maximum texture quality for characters.",
        0x57C,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "ped_prop_max_texture_quality",
        "People props texture limit",
        "Maximum texture quality for character props.",
        0x580,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "vehicle_max_texture_quality",
        "Vehicle texture limit",
        "Maximum texture quality for vehicles.",
        0x5D8,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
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
        ApplyTiming::Now,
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
        ApplyTiming::Now,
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
    adv_field(
        "graphics_quality_preset",
        "Graphics quality preset",
        "Numeric graphics preset slot stored in the title's block.",
        0x4AC,
        FieldKind::F32,
        STEPS_0_TO_3,
        ApplyTiming::Now,
    ),
    adv_field(
        "texture_quality",
        "Texture quality",
        "Auxiliary texture quality enum in the title's settings block.",
        0x4D4,
        FieldKind::I32,
        TIER_CHOICES,
        ApplyTiming::Now,
    ),
    adv_field(
        "sharpen_intensity",
        "Sharpening strength (adv.)",
        "Secondary sharpening intensity in the title's advanced block.",
        0x5B4,
        FieldKind::F32,
        &[
            opt("0", 0.0),
            opt("0.25", 0.25),
            opt("0.5", 0.5),
            opt("0.75", 0.75),
            opt("1", 1.0),
            opt("1.25", 1.25),
            opt("1.5", 1.5),
            opt("2", 2.0),
        ],
        ApplyTiming::Now,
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
    fn packed_resolution_round_trips_exact_dimensions() {
        for &(w, h) in &[(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(unpack_size(pack_size(w, h)), (w, h));
        }
    }
}
