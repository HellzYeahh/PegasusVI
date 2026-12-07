//! Title graphics settings exposed through `settings.ini` and the `F1` Settings Menu
//! (`pegasus_hle::settings`): field offsets in the title's `0x6F8`-byte settings block,
//! value types, offered choices, and effect timing.

/// The size of a title settings block.
pub const BLOCK_SIZE: usize = 0x6F8;

/// How a field is stored in the title's settings block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One byte, 0 or 1.
    Bool,
    U32,
    I32,
    F32,
}

/// What an option sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// A field of the title's settings block, at this byte offset.
    Field { at: usize, kind: Kind },
    /// Explicit internal render resolution `(w, h)` (`0` = follow `UpscalerScale`).
    RenderResolution,
    /// Render scale while DLSS or FSR answers the title's upscaler.
    UpscalerScale,
    /// NVIDIA Reflex low-latency mode (`pegasus_gpu::reflex`): 0 off, 1 on, 2 boost.
    Reflex,
    /// Upscaler backend (`pegasus_gpu::dlss`): 0 title's own, 1 DLSS, 2 FSR.
    Upscaler,
    /// DLSS upscaler model preset (`pegasus_gpu::dlss`): 0 Auto, 1 CNN (E), 2 Transformer (M).
    UpscalerModel,
    /// DLSS Ray Reconstruction in place of DLSS Super Resolution (`pegasus_gpu::dlss`): 0 off, 1 on.
    RayReconstruction,
    /// Full ray tracing (`pegasus_gpu::fullrt`): 0 off, 1 on.
    FullRt,
    /// Post-upscale sharpening strength (`pegasus_gpu::sharpen`): 0.0 to 1.0.
    Sharpening,
    /// Live exposure brightness offset in EV (`pegasus_gpu::planes`): -2.0 to +2.0.
    Exposure,
    /// Master frame generation switch (`pegasus_gpu::dlssfg`): 0 off, 1 on.
    FrameGenerationEnabled,
    /// Generated frames multiplier (`pegasus_gpu::dlssfg`): 1 (2x) to 5 (6x).
    FrameGeneration,
    /// Frame generator backend (`pegasus_gpu::dlssfg`): 1 DLSS, 2 FSR.
    FrameGenerator,
    /// Console hardware profile (`pegasus_hle::console`): 0 Series X, 1 Series S.
    ConsoleProfile,
    /// Streamed texture mip-drop levels (`pegasus_gpu::cardmem`): 0 to 2.
    TextureDetail,
    /// Display language for PegasusVI UI and advisor (`pegasus_core::i18n`).
    Language,
    /// Performance HUD visibility (`pegasus_gpu::overlay::perf`): 0 off, 1 on.
    PerfOverlay,
    /// Performance HUD style (`pegasus_gpu::overlay::perf`): 0 simple, 1 medium, 2 extended.
    OverlayStyle,
    /// Two `u32` fields in the title's settings block: width and height.
    OutputSize { width_at: usize, height_at: usize },
}

impl Target {
    /// Text description of the layer's default for layer-owned options (`None` for title fields).
    pub const fn layer_default(self) -> Option<&'static str> {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => None,
            Target::RenderResolution => Some("auto"),
            Target::Upscaler => Some("DLSS where available, else FSR"),
            Target::UpscalerModel => Some("auto"),
            Target::RayReconstruction => Some("off"),
            Target::FullRt => Some("off"),
            Target::UpscalerScale => Some("performance"),
            Target::Sharpening => Some("off"),
            Target::Exposure => Some("0.0 EV"),
            Target::Reflex => Some("on"),
            Target::FrameGenerationEnabled => Some("off"),
            Target::FrameGeneration => Some("2x"),
            Target::FrameGenerator => Some("DLSS where available, else FSR"),
            Target::ConsoleProfile => Some("series-x"),
            Target::TextureDetail => Some("full"),
            Target::Language => Some("auto"),
            Target::PerfOverlay => Some("off"),
            Target::OverlayStyle => Some("extended"),
        }
    }

    /// Whether this target writes into the title's native settings block.
    pub const fn in_block(self) -> bool {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => true,
            Target::RenderResolution
            | Target::UpscalerScale
            | Target::Reflex
            | Target::Upscaler
            | Target::UpscalerModel
            | Target::RayReconstruction
            | Target::FullRt
            | Target::Sharpening
            | Target::Exposure
            | Target::FrameGenerationEnabled
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::ConsoleProfile
            | Target::TextureDetail
            | Target::Language
            | Target::PerfOverlay
            | Target::OverlayStyle => false,
        }
    }
}

/// Encodes `(width, height)` into a single exact `f64` for [`Target::OutputSize`].
pub const fn size(width: u32, height: u32) -> f64 {
    (width as u64 * 65536 + height as u64) as f64
}

/// Decodes a `(width, height)` pair packed by [`size`].
pub fn size_of(v: f64) -> (u32, u32) {
    let n = v as u64;
    ((n >> 16) as u32, (n & 0xFFFF) as u32)
}

/// When a changed setting reaches the running game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    /// Takes effect immediately while running.
    Now,
    /// Takes effect immediately via the title's live renderer frame reset.
    Reset,
    /// Takes effect at the next launch, for the stated reason.
    Start(&'static str),
}

/// Category tab in the `F1` Settings Menu and section in `settings.ini`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Display,
    Overlay,
    Graphics,
    Advanced,
}

impl Page {
    pub const ALL: [Page; 4] = [Page::Display, Page::Overlay, Page::Graphics, Page::Advanced];
}

/// One selectable value offered for a [`Setting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub text: &'static str,
    pub value: f64,
}

/// One configurable option in `settings.ini` and the `F1` Settings Menu.
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    pub key: &'static str,
    pub page: Page,
    pub label: &'static str,
    pub about: &'static str,
    pub target: Target,
    pub choices: &'static [Choice],
    pub when: When,
    pub env: Option<&'static str>,
}

const fn c(text: &'static str, value: f64) -> Choice {
    Choice { text, value }
}

const SWITCH: &[Choice] = &[c("off", 0.0), c("on", 1.0)];
const QUALITY: &[Choice] = &[c("low", 0.0), c("medium", 1.0), c("high", 2.0), c("ultra", 3.0)];

const fn field(at: usize, kind: Kind) -> Target {
    Target::Field { at, kind }
}

const fn gfx(
    key: &'static str,
    label: &'static str,
    about: &'static str,
    at: usize,
    kind: Kind,
    choices: &'static [Choice],
    when: When,
) -> Setting {
    Setting {
        key,
        page: Page::Graphics,
        label,
        about,
        target: field(at, kind),
        choices,
        when,
        env: None,
    }
}

const fn adv(
    key: &'static str,
    label: &'static str,
    about: &'static str,
    at: usize,
    kind: Kind,
    choices: &'static [Choice],
    when: When,
) -> Setting {
    Setting {
        key,
        page: Page::Advanced,
        label,
        about,
        target: field(at, kind),
        choices,
        when,
        env: None,
    }
}

/// Every option offered in `settings.ini` and the `F1` Settings Menu, grouped by category.
pub const SETTINGS: &[Setting] = &[
    // -------------------------------------------------------------------------
    // Display (Top 9 visible without scrolling: 0..=8)
    // -------------------------------------------------------------------------
    Setting {
        key: "render_resolution",
        page: Page::Display,
        label: "Render resolution",
        about: "Internal render resolution before upscaling. Auto follows Upscaler quality; fixed sizes apply live via frame reset.",
        target: Target::RenderResolution,
        choices: &[
            c("auto", 0.0),
            c("3840x2160", size(3840, 2160)),
            c("2560x1440", size(2560, 1440)),
            c("1920x1080", size(1920, 1080)),
            c("1712x960", size(1712, 960)),
            c("1664x936", size(1664, 936)),
            c("1488x832", size(1488, 832)),
            c("1280x720", size(1280, 720)),
            c("960x544", size(960, 544)),
        ],
        when: When::Reset,
        env: Some("PEGASUS_RENDER_RESOLUTION"),
    },
    Setting {
        key: "upscaler",
        page: Page::Display,
        label: "Upscaler",
        about: "Upscaler backend: NVIDIA DLSS, AMD FSR, or Off (title's built-in upscaler).",
        target: Target::Upscaler,
        choices: &[c("dlss", 1.0), c("fsr", 2.0), c("off", 0.0)],
        when: When::Reset,
        env: Some("PEGASUS_UPSCALER"),
    },
    Setting {
        key: "upscaler_model",
        page: Page::Display,
        label: "Upscaler type",
        about: "DLSS model preset: Auto (default), CNN (Preset E), or Transformer (Preset M). Rebuilds DLSS live without restarting.",
        target: Target::UpscalerModel,
        choices: &[c("auto", 0.0), c("cnn", 1.0), c("transformer", 2.0)],
        when: When::Reset,
        env: Some("PEGASUS_UPSCALER_MODEL"),
    },
    Setting {
        key: "upscaler_mode",
        page: Page::Display,
        label: "Upscaler quality",
        about: "Internal render resolution ratio while DLSS or FSR is active: Native (DLAA) 1.0, Quality 0.667, Balanced 0.58, Performance 0.50, Ultra Performance 0.333.",
        target: Target::UpscalerScale,
        choices: &[
            c("native", 1.0),
            c("quality", 2.0 / 3.0),
            c("balanced", 0.58),
            c("performance", 0.5),
            c("ultra performance", 1.0 / 3.0),
        ],
        when: When::Reset,
        env: Some("PEGASUS_UPSCALER_SCALE"),
    },
    Setting {
        key: "ray_reconstruction",
        page: Page::Display,
        label: "DLSS Ray Reconstruction",
        about: "DLSS Ray Reconstruction replaces DLSS Super Resolution: an AI denoiser and upscaler in one. Needs DLSS, an RTX GPU and nvngx_dlssd.dll.",
        target: Target::RayReconstruction,
        choices: SWITCH,
        when: When::Reset,
        env: Some("PEGASUS_RAY_RECONSTRUCTION"),
    },
    Setting {
        key: "frame_generation_enabled",
        page: Page::Display,
        label: "Frame generation",
        about: "Enables or disables live AI frame generation between rendered frames (requires DLSS or FSR upscaling).",
        target: Target::FrameGenerationEnabled,
        choices: SWITCH,
        when: When::Now,
        env: None,
    },
    Setting {
        key: "frame_generation",
        page: Page::Display,
        label: "Frame gen multiplier",
        about: "Total frame rate multiplier when Frame generation is On (2x to 6x on supported GPUs; FSR clamps to 2x).",
        target: Target::FrameGeneration,
        choices: &[c("2x", 1.0), c("3x", 2.0), c("4x", 3.0), c("5x", 4.0), c("6x", 5.0)],
        when: When::Now,
        env: Some("PEGASUS_FRAME_GENERATION"),
    },
    Setting {
        key: "resolution",
        page: Page::Display,
        label: "Output resolution",
        about: "Output size the title presents at: window, back buffers, and output-sized targets.",
        target: Target::OutputSize { width_at: 0x654, height_at: 0x658 },
        choices: &[
            c("3840x2160", size(3840, 2160)),
            c("2560x1440", size(2560, 1440)),
            c("1920x1080", size(1920, 1080)),
            c("1664x936", size(1664, 936)),
            c("1280x720", size(1280, 720)),
        ],
        when: When::Start("the title makes its window and back buffers at this size once, at start"),
        env: Some("PEGASUS_RESOLUTION"),
    },
    Setting {
        key: "frame_rate",
        page: Page::Display,
        label: "FPS Cap",
        about: "Target frame rate cap for the title's frame pacing and game clock (Unlocked removes the cap).",
        target: field(0x660, Kind::U32),
        choices: &[c("30", 30.0), c("60", 60.0), c("90", 90.0), c("120", 120.0), c("unlocked", 0.0)],
        when: When::Now,
        env: Some("PEGASUS_FRAME_RATE"),
    },
    Setting {
        key: "desired_fps",
        page: Page::Display,
        label: "FPS Target",
        about: "Auxiliary desired frame-rate target in the title's settings block (30, 60, or Unlocked).",
        target: field(0x49c, Kind::U32),
        choices: &[c("30", 30.0), c("60", 60.0), c("unlocked", 0.0)],
        when: When::Now,
        env: Some("PEGASUS_DESIRED_FPS"),
    },
    Setting {
        key: "frame_generator",
        page: Page::Display,
        label: "Frame generator",
        about: "Backend used for frame generation: NVIDIA DLSS Frame Generation or AMD FSR Frame Generation.",
        target: Target::FrameGenerator,
        choices: &[c("dlss", 1.0), c("fsr", 2.0)],
        when: When::Now,
        env: Some("PEGASUS_FRAME_GENERATOR"),
    },
    Setting {
        key: "reflex",
        page: Page::Display,
        label: "NVIDIA Reflex",
        about: "Low-latency frame pacing on NVIDIA GPUs. Boost also holds higher GPU clocks for minimum input lag.",
        target: Target::Reflex,
        choices: &[c("off", 0.0), c("on", 1.0), c("boost", 2.0)],
        when: When::Now,
        env: Some("PEGASUS_REFLEX"),
    },
    Setting {
        key: "upscaler_sharpening",
        page: Page::Display,
        label: "Upscaler sharpening",
        about: "Post-upscale sharpening strength (FSR RCAS under FSR, NVIDIA Image Scaling under DLSS).",
        target: Target::Sharpening,
        choices: &[
            c("off", 0.0),
            c("0.1", 0.1),
            c("0.2", 0.2),
            c("0.3", 0.3),
            c("0.4", 0.4),
            c("0.5", 0.5),
            c("0.6", 0.6),
            c("0.7", 0.7),
            c("0.8", 0.8),
            c("0.9", 0.9),
            c("1", 1.0),
        ],
        when: When::Now,
        env: Some("PEGASUS_SHARPENING"),
    },
    Setting {
        key: "exposure",
        page: Page::Display,
        label: "Exposure (EV)",
        about: "Live brightness offset in EV for the presented picture (-2.0 to +2.0 EV). Works immediately without restarting.",
        target: Target::Exposure,
        choices: &[
            c("-2.0", -2.0),
            c("-1.5", -1.5),
            c("-1.0", -1.0),
            c("-0.75", -0.75),
            c("-0.5", -0.5),
            c("-0.25", -0.25),
            c("0.0", 0.0),
            c("+0.25", 0.25),
            c("+0.5", 0.5),
            c("+0.75", 0.75),
            c("+1.0", 1.0),
            c("+1.5", 1.5),
            c("+2.0", 2.0),
        ],
        when: When::Now,
        env: Some("PEGASUS_EXPOSURE"),
    },
    Setting {
        key: "scaling_mode",
        page: Page::Display,
        label: "Render scale (title's)",
        about: "The title's native render ratio relative to output size (ignored when DLSS or FSR is active).",
        target: field(0x594, Kind::I32),
        choices: &[
            c("1/1", 0.0),
            c("1/2", 1.0),
            c("2/3", 2.0),
            c("3/4", 3.0),
            c("4/5", 4.0),
            c("5/6", 5.0),
            c("7/8", 6.0),
            c("9/10", 7.0),
            c("11/12", 8.0),
            c("14/15", 9.0),
            c("29/30", 10.0),
        ],
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "taa",
        page: Page::Display,
        label: "Temporal anti-aliasing",
        about: "Title's temporal anti-aliasing: 0 disables it, 1 or 2 enables it (1 is the title's default).",
        target: field(0x4CC, Kind::I32),
        choices: &[c("0", 0.0), c("1", 1.0), c("2", 2.0)],
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "motion_blur",
        page: Page::Display,
        label: "Motion blur",
        about: "Enables or disables the title's per-object and camera motion blur.",
        target: field(0x56C, Kind::Bool),
        choices: SWITCH,
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "motion_blur_limit",
        page: Page::Display,
        label: "Motion blur limit",
        about: "Maximum motion blur streak length in pixels (title default is 16).",
        target: field(0x570, Kind::F32),
        choices: &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "motion_blur_scale",
        page: Page::Display,
        label: "Motion blur scale",
        about: "Strength multiplier for motion blur length (title default is 1).",
        target: field(0x574, Kind::F32),
        choices: &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "gamma",
        page: Page::Display,
        label: "Gamma",
        about: "Output gamma curve (2.4 at title default 15; formula: gamma x 0.0533 + 1.6).",
        target: field(0x490, Kind::U32),
        choices: &[
            c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("5", 5.0), c("6", 6.0), c("7", 7.0),
            c("8", 8.0), c("9", 9.0), c("10", 10.0), c("11", 11.0), c("12", 12.0), c("13", 13.0), c("14", 14.0),
            c("15", 15.0), c("16", 16.0), c("17", 17.0), c("18", 18.0), c("19", 19.0), c("20", 20.0), c("21", 21.0),
            c("22", 22.0), c("23", 23.0), c("24", 24.0), c("25", 25.0), c("26", 26.0), c("27", 27.0), c("28", 28.0),
            c("29", 29.0), c("30", 30.0),
        ],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "sync_interval",
        page: Page::Display,
        label: "Sync interval",
        about: "Display VSync interval (display refreshes per frame; effective when frame-rate cap is 0).",
        target: field(0x664, Kind::U32),
        choices: &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)],
        when: When::Reset,
        env: None,
    },
    // -------------------------------------------------------------------------
    // Overlay
    // -------------------------------------------------------------------------
    Setting {
        key: "perf_overlay",
        page: Page::Overlay,
        label: "Performance HUD",
        about: "Show or hide the F2 performance telemetry overlay in the top-left corner.",
        target: Target::PerfOverlay,
        choices: SWITCH,
        when: When::Now,
        env: None,
    },
    Setting {
        key: "overlay_style",
        page: Page::Overlay,
        label: "HUD style",
        about: "Performance HUD layout (F2): Simple pill, Medium card, or Extended telemetry with sparklines. Shift+F2 cycles live.",
        target: Target::OverlayStyle,
        choices: &[c("simple", 0.0), c("medium", 1.0), c("extended", 2.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "language",
        page: Page::Overlay,
        label: "Language",
        about: "Display language for the F1 settings menu, performance HUD, and startup advisor.",
        target: Target::Language,
        choices: &[
            c("en", 0.0),
            c("de", 1.0),
            c("fr", 2.0),
            c("pl", 3.0),
            c("tr", 4.0),
            c("zh-CN", 5.0),
            c("zh-TW", 6.0),
        ],
        when: When::Now,
        env: Some("PEGASUS_LANGUAGE"),
    },
    // -------------------------------------------------------------------------
    // Graphics
    // -------------------------------------------------------------------------
    Setting {
        key: "console_profile",
        page: Page::Graphics,
        label: "Profile Type",
        about: "Console hardware profile reported to the title (memory budgets, FidelityFX shader paths, and base preset).",
        target: Target::ConsoleProfile,
        choices: &[c("series-x", 0.0), c("series-s", 1.0)],
        when: When::Start("the title sets its console memory pools and base rendering profile once, at start"),
        env: Some("PEGASUS_CONSOLE_PROFILE"),
    },
    Setting {
        key: "full_rt",
        page: Page::Graphics,
        label: "Full ray tracing",
        about: "Ray tracing without the console's shadow economies: densest shadow rays, Ultra dials. Costs frame rate; best with DLSS-RR.",
        target: Target::FullRt,
        choices: SWITCH,
        when: When::Start("the title's ray tracing programs and dials are chosen once, at start"),
        env: Some("PEGASUS_FULL_RT"),
    },
    Setting {
        key: "texture_detail",
        page: Page::Graphics,
        label: "Texture detail",
        about: "Streamed textures one or two mip levels coarser to save VRAM on constrained GPUs (monitor in the F2 HUD).",
        target: Target::TextureDetail,
        choices: &[c("full", 0.0), c("1 level down", 1.0), c("2 levels down", 2.0)],
        when: When::Now,
        env: Some("PEGASUS_TEXTURE_DETAIL"),
    },
    gfx("global_illumination_quality", "Global illumination quality", "Quality of the global illumination. At Ultra the traced lighting (reflections included) is kept at full resolution; at High, at half.", 0x4a8, Kind::I32, QUALITY, When::Reset),
    gfx("lighting_quality", "Lighting quality", "Quality of direct and indirect lighting.", 0x4b4, Kind::I32, QUALITY, When::Now),
    gfx("directional_shadow_quality", "Sun shadow quality", "Quality of directional sunlight shadows.", 0x4a0, Kind::I32, QUALITY, When::Reset),
    gfx("local_shadow_quality", "Local shadow quality", "Quality of shadows cast by local lights.", 0x4b8, Kind::I32, QUALITY, When::Reset),
    gfx("shadow_soft_shadows", "Soft shadows", "Soft shadow penumbra filtering quality.", 0x5ac, Kind::I32, QUALITY, When::Reset),
    gfx("reflection_quality", "Reflection quality", "Quality of world and surface reflections.", 0x4c4, Kind::I32, QUALITY, When::Reset),
    gfx("mirror_quality", "Mirror quality", "Quality of mirror reflections.", 0x4bc, Kind::I32, QUALITY, When::Reset),
    gfx("volumetrics_quality", "Volumetrics quality", "Quality of volumetric fog, clouds, and light shafts.", 0x4d8, Kind::I32, QUALITY, When::Now),
    gfx("volumetrics_lighting_quality", "Volumetric lighting quality", "Quality of lighting inside volumetric effects.", 0x5e0, Kind::I32, QUALITY, When::Reset),
    gfx("water_quality", "Water quality", "Overall water rendering quality.", 0x4dc, Kind::I32, QUALITY, When::Now),
    gfx("water_lighting_quality", "Water lighting quality", "Quality of lighting and shading on water surfaces.", 0x5ec, Kind::I32, QUALITY, When::Reset),
    gfx("water_simulation_quality", "Water simulation quality", "Quality of water physics simulation.", 0x604, Kind::I32, QUALITY, When::Reset),
    gfx("particle_quality", "Particle quality", "Quality and density of particle effects.", 0x4c0, Kind::I32, QUALITY, When::Now),
    gfx("subsurface_scatter_quality", "Subsurface scattering", "Quality of subsurface scattering on skin and foliage.", 0x4c8, Kind::I32, QUALITY, When::Reset),
    gfx("tessellation", "Tessellation", "Geometric tessellation detail level.", 0x4d0, Kind::I32, QUALITY, When::Now),
    gfx("decal_quality", "Decal quality", "Quality of surface decals.", 0x500, Kind::I32, QUALITY, When::Now),
    gfx("tree_quality", "Tree quality", "Detail quality of trees and foliage.", 0x5c8, Kind::I32, QUALITY, When::Now),
    gfx("grass_lod", "Grass detail distance", "Distance scale for grass detail rendering.", 0x518, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    gfx("lod_scale", "Object detail distance", "Distance scale for world object level of detail.", 0x524, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    // -------------------------------------------------------------------------
    // Advanced
    // -------------------------------------------------------------------------
    Setting {
        key: "async_compute_enabled",
        page: Page::Advanced,
        label: "Asynchronous compute",
        about: "Lets the title schedule work on its asynchronous compute queue.",
        target: field(0x4f0, Kind::Bool),
        choices: SWITCH,
        when: When::Now,
        env: Some("PEGASUS_ASYNC_COMPUTE"),
    },
    adv("transfer_queues_enabled", "Transfer queues", "Lets the title use its copy/transfer queues.", 0x5c4, Kind::Bool, SWITCH, When::Now),
    adv("vrs_enabled", "Variable-rate shading", "Enables variable-rate shading where supported.", 0x619, Kind::Bool, SWITCH, When::Now),
    adv("bvh_quality", "Ray-tracing structure quality", "Quality of ray-tracing acceleration structures.", 0x4f8, Kind::I32, QUALITY, When::Now),
    adv("rt_directional_shadows", "Ray-traced sun shadows", "Ray-traced directional sun shadows.", 0x588, Kind::I32, QUALITY, When::Now),
    adv("rt_local_shadows", "Ray-traced local shadows", "Ray-traced shadows from local lights.", 0x58c, Kind::I32, QUALITY, When::Now),
    adv("rt_lod_light_shadows", "Ray-traced distant lights", "Ray-traced shadows from distant lights.", 0x590, Kind::Bool, SWITCH, When::Now),
    adv("rt_dynamic_shadows", "Ray-traced moving shadows", "Ray-traced shadows for moving objects.", 0x591, Kind::Bool, SWITCH, When::Now),
    adv("alpha_transmission", "Light through thin surfaces", "Quality of light transmission through foliage and cloth.", 0x4f4, Kind::I32, QUALITY, When::Now),
    adv("damage_models_enabled", "Damage models", "Deformation and damage models for vehicles and objects.", 0x4fc, Kind::Bool, SWITCH, When::Now),
    adv("deepsurface_quality", "Deep surface quality", "Quality of deformable surfaces (mud, sand, snow).", 0x508, Kind::I32, QUALITY, When::Reset),
    adv("directional_screen_space_shadow_quality", "Sun screen-space shadows", "Quality of screen-space contact shadows from the sun.", 0x50c, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    adv("fur_display_quality", "Fur display quality", "Quality of fur rendering.", 0x514, Kind::I32, QUALITY, When::Now),
    adv("hair_gpu_memory_budget", "Hair memory budget", "GPU memory budget allocated to strand hair.", 0x51c, Kind::I32, QUALITY, When::Now),
    adv("hair_simulation_quality", "Hair simulation quality", "Quality of hair physics simulation.", 0x520, Kind::I32, QUALITY, When::Now),
    adv("pom_quality", "Parallax occlusion quality", "Quality of parallax occlusion mapping.", 0x584, Kind::I32, QUALITY, When::Now),
    adv("ssro_sample_count", "Screen-space samples", "Sample count for screen-space reflections and occlusion.", 0x5b8, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("4", 4.0), c("8", 8.0)], When::Now),
    adv("timecycle_quality", "Time-of-day quality", "Quality of atmospheric time-of-day transitions.", 0x61c, Kind::I32, QUALITY, When::Now),
    adv("tree_tessellation_enabled", "Tree tessellation", "Geometric tessellation on tree trunks and branches.", 0x5cc, Kind::Bool, SWITCH, When::Now),
    adv("imposter_quality", "Imposter quality", "Quality of distant imposter billboards.", 0x5d0, Kind::I32, QUALITY, When::Now),
    adv("volumetrics_raymarch_resolution_unclamped", "Volumetric full resolution", "Unclamped ray-marching resolution for volumetric effects.", 0x5e8, Kind::Bool, SWITCH, When::Reset),
    adv("water_reflection_res_x", "Water reflection width", "Horizontal resolution of planar water reflections.", 0x5f0, Kind::I32, &[c("256", 256.0), c("512", 512.0), c("1024", 1024.0), c("2048", 2048.0)], When::Now),
    adv("water_reflection_res_y", "Water reflection height", "Vertical resolution of planar water reflections.", 0x5f4, Kind::I32, &[c("128", 128.0), c("256", 256.0), c("512", 512.0), c("1024", 1024.0)], When::Now),
    adv("water_reflection_ssr", "Water screen-space reflection", "Enables screen-space reflections on water surfaces.", 0x5f8, Kind::Bool, SWITCH, When::Now),
    adv("water_surface_wave_sim_quality", "Water wave simulation", "Quality of surface wave simulation.", 0x608, Kind::I32, QUALITY, When::Now),
    adv("water_tessellation_quality", "Water tessellation", "Tessellation detail of water geometry.", 0x60c, Kind::I32, QUALITY, When::Now),
    adv("shadow_alpha_shadow_quality", "See-through shadow quality", "Quality of shadows cast by alpha-tested surfaces.", 0x59c, Kind::I32, QUALITY, When::Now),
    adv("shadow_alpha_tinted_shadows", "Tinted see-through shadows", "Enables tinted shadows through translucent surfaces.", 0x5a0, Kind::Bool, SWITCH, When::Now),
    adv("shadow_grass_shadows", "Grass shadows", "Quality of shadows cast onto grass.", 0x5a4, Kind::I32, QUALITY, When::Now),
    adv("shadow_long_shadows", "Long shadows", "Enables extended long sun shadows at low angles.", 0x5a8, Kind::Bool, SWITCH, When::Now),
    adv("shadow_particle_shadows", "Particle shadows", "Enables shadows cast by particles.", 0x5a9, Kind::Bool, SWITCH, When::Now),
    adv("world_height_shadow_quality", "Height-map shadow quality", "Quality of distant terrain height-map shadows.", 0x614, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    adv("decoration_resolution_shift", "Decoration texture shift", "Power-of-two downscale shift for decoration textures.", 0x504, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Reset),
    adv("lens_flares_screen_res_div_exponent", "Lens flare resolution shift", "Power-of-two downscale shift for lens flare render targets.", 0x568, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)], When::Now),
    adv("map_msaa", "Map multisampling", "Enables MSAA on the pause map.", 0x618, Kind::Bool, SWITCH, When::Now),
    adv("manual_mip_bias", "Texture level bias", "Manual texture mip bias (negative sharper, positive softer).", 0x620, Kind::F32, &[c("-2", -2.0), c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
    adv("texture_streaming_quality", "Texture streaming quality", "Quality tier for background texture streaming.", 0x564, Kind::I32, QUALITY, When::Now),
    adv("max_tex_upgrades_per_frame", "Texture upgrades a frame", "Maximum texture mip upgrades performed per frame.", 0x560, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("5", 5.0), c("10", 10.0), c("20", 20.0), c("40", 40.0)], When::Now),
    adv("small_cull_threshold", "Small object cull size", "Screen-size threshold below which tiny objects are culled.", 0x55c, Kind::F32, &[c("0", 0.0), c("0.5", 0.5), c("1", 1.0), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("ped_max_texture_quality", "People texture limit", "Maximum texture quality for characters.", 0x57c, Kind::I32, QUALITY, When::Now),
    adv("ped_prop_max_texture_quality", "People props texture limit", "Maximum texture quality for character props.", 0x580, Kind::I32, QUALITY, When::Now),
    adv("vehicle_max_texture_quality", "Vehicle texture limit", "Maximum texture quality for vehicles.", 0x5d8, Kind::I32, QUALITY, When::Now),
    adv("vehicle_hd_count", "High-detail vehicles", "Maximum simultaneously loaded high-detail vehicles.", 0x5dc, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0)], When::Now),
    adv("vehicle_lod_bias", "Vehicle detail bias", "LOD distance bias for vehicles.", 0x5d4, Kind::F32, &[c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
    adv("weapon_max_texture_quality", "Weapon texture limit", "Maximum texture quality for weapons.", 0x610, Kind::I32, QUALITY, When::Now),
    adv("tex_lod_scale_global", "Texture distance, all", "Global texture streaming distance scale.", 0x528, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("tex_lod_scale_mat_high", "Texture distance, high mat.", "Texture streaming distance scale for high-detail materials.", 0x52c, Kind::F32, &[c("0.0625", 0.0625), c("0.125", 0.125), c("0.1875", 0.1875), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("1", 1.0)], When::Now),
    adv("tex_lod_scale_mat_med", "Texture distance, medium mat.", "Texture streaming distance scale for medium-detail materials.", 0x530, Kind::F32, &[c("0.125", 0.125), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("2", 2.0)], When::Now),
    adv("tex_lod_scale_mat_low", "Texture distance, low mat.", "Texture streaming distance scale for low-detail materials.", 0x534, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("tex_lod_scale_buildings", "Texture distance, buildings", "Texture streaming distance scale for buildings.", 0x538, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("tex_lod_scale_objects", "Texture distance, objects", "Texture streaming distance scale for props and objects.", 0x53c, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("tex_lod_scale_hd", "Texture distance, HD models", "Texture streaming distance scale for high-detail models.", 0x540, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("tex_lod_scale_orphan_hd", "Texture distance, lone HD", "Texture streaming distance scale for standalone HD models.", 0x544, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    adv("tex_lod_scale_lod", "Texture distance, distant", "Texture streaming distance scale for distant LOD models.", 0x548, Kind::F32, &[c("0.5", 0.5), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("8", 8.0)], When::Now),
    adv("tex_lod_scale_slod1", "Texture distance, far 1", "Texture streaming distance scale for far LOD level 1.", 0x54c, Kind::F32, &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("16", 16.0)], When::Now),
    adv("tex_lod_scale_slod2", "Texture distance, far 2", "Texture streaming distance scale for far LOD level 2.", 0x550, Kind::F32, &[c("2", 2.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("32", 32.0)], When::Now),
    adv("tex_lod_scale_slod3", "Texture distance, far 3", "Texture streaming distance scale for far LOD level 3.", 0x554, Kind::F32, &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("64", 64.0)], When::Now),
    adv("tex_lod_scale_slod4", "Texture distance, far 4", "Texture streaming distance scale for far LOD level 4.", 0x558, Kind::F32, &[c("8", 8.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("48", 48.0), c("64", 64.0), c("128", 128.0)], When::Now),
    adv("graphics_quality_preset", "Graphics quality preset", "Numeric graphics preset slot stored in the title's block.", 0x4ac, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    adv("texture_quality", "Texture quality", "Auxiliary texture quality enum in the title's settings block.", 0x4d4, Kind::I32, QUALITY, When::Now),
    adv("sharpen_intensity", "Sharpening strength (adv.)", "Secondary sharpening intensity in the title's advanced block.", 0x5b4, Kind::F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.25", 1.25), c("1.5", 1.5), c("2", 2.0)], When::Now),
];
