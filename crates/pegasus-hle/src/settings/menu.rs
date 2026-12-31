//! Interactive `F1` Settings Menu controller (mouse, keyboard, and gamepad).
//!
//! Renders through `pegasus_gpu::overlay::show_menu` using the Obsidian & Gold Glass
//! modal layout (`Display`, `Overlay`, `Graphics`, `Advanced`, `Controls` tabs) with
//! real floating dropdown popups, single-click boolean toggles, live keyboard/mouse
//! rebinding capture, scrollbar dragging, and live `settings.ini` / `controls.ini`
//! persistence.
//!
//! While open (and until buttons/keys release after closing), all title input is
//! swallowed and the Windows mouse cursor is unlocked and visible.

use std::cell::OnceCell;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use pegasus_game::prompts::PromptPreference;
use pegasus_game::settings::{Choice, Kind, Page, Setting, Target, When};
use pegasus_gpu::dlssfg::{self, FgProvider};
use pegasus_gpu::overlay::menu_ui::{MAX_DROPDOWN_VISIBLE, VISIBLE_ROWS};
use pegasus_gpu::overlay::{
    self, BadgeKind, ControlKind, DropdownPopupView, MenuHit, MenuRowView, MenuView, compute_layout,
};

use crate::modules::gameinput::mouse::{self, AutoCenterMode, ControlsMode, Profile};

use super::{
    ChoicePick, PENDING_PUSH, SettingSlot, SettingsRuntime, apply_layer_target, file, lock_runtime,
    write_ini_atomic,
};

/// Input action bitmask flags delivered by `gameinput` to the `F1` Settings Menu.
pub const UP: u32 = 1 << 0;
pub const DOWN: u32 = 1 << 1;
pub const LEFT: u32 = 1 << 2;
pub const RIGHT: u32 = 1 << 3;
pub const CONFIRM: u32 = 1 << 4;
pub const BACK: u32 = 1 << 5;
pub const PREV_PAGE: u32 = 1 << 6;
pub const NEXT_PAGE: u32 = 1 << 7;
pub const TOGGLE: u32 = 1 << 8;
pub const RESTART: u32 = 1 << 9;

const NAV_DIR_MASK: u32 = UP | DOWN | LEFT | RIGHT;
const KEY_REPEAT_INITIAL: Duration = Duration::from_millis(350);
const KEY_REPEAT_INTERVAL: Duration = Duration::from_millis(90);

const SETTINGS_TABS: [Page; 4] = Page::ALL;
const TAB_CONTROLS: usize = 4;
const TABS_COUNT: usize = 5;

const LOOK_SENS_CHOICES: [f32; 12] = [
    0.20, 0.35, 0.50, 0.75, 1.00, 1.25, // low-to-standard
    1.50, 2.00, 2.50, 3.00, 4.00, 5.00, // high-speed
];
const ADS_SENS_CHOICES: [f32; 10] = [0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 1.00, 1.25, 1.50, 2.00];

const VK_ESCAPE: u8 = 0x1B;
const VK_SPACE: u8 = 0x20;
const VK_DELETE: u8 = 0x2E;
const VK_F1: u8 = 0x70;
const VK_F4: u8 = 0x73;

/// Density mode of the F1 Settings Menu (`Simple` curated essentials vs `Advanced` full catalog).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MenuViewMode {
    Simple,
    #[default]
    Advanced,
}

impl MenuViewMode {
    fn toggle(self) -> Self {
        match self {
            Self::Simple => Self::Advanced,
            Self::Advanced => Self::Simple,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Simple => pegasus_core::i18n::text("menu.mode.simple"),
            Self::Advanced => pegasus_core::i18n::text("menu.mode.advanced"),
        }
    }
}

/// Curated high-impact player settings displayed in `Simple` F1 view mode.
const SIMPLE_SETTING_KEYS: &[&str] = &[
    // Display
    "console_profile",
    "resolution",
    "frame_rate",
    "upscaler",
    "upscaler_mode",
    "frame_gen",
    "frame_generation",
    "reflex",
    "hdr10",
    "hdr_tonemapper",
    "frame_warp",
    // Overlay
    "perf_overlay",
    "overlay_style",
    "menu_transparency",
    "hud_transparency",
    // Graphics
    "high_end_pc",
    "shadows",
    "reflections",
    "global_illumination",
    "rt_shadows",
    "rt_distant_full",
    "rtao_enabled",
    "solarius_gi",
    "lod_scale",
    "aniso_16",
    "ray_tracing",
    "ray_reconstruction",
    // Advanced
    "texture_bias",
    "gi_probe_latch",
    "high_vram_resident",
    "fast_drive_mip_pop_in",
    "upscaler_mip_scale",
    "visual_sentinel",
    "inquisitor_mode",
];

fn is_simple_setting_key(key: &str) -> bool {
    SIMPLE_SETTING_KEYS.contains(&key)
}

// F1 presentation only. The registry owns tab membership and slot identity.
fn setting_order(page: Page) -> &'static [&'static str] {
    match page {
        Page::Display => &[
            "resolution",
            "upscaler",
            "upscaler_mode",
            "render_resolution",
            "frame_rate",
            "frame_generation_enabled",
            "frame_generator",
            "frame_generation",
            "reflex",
            "sync_interval",
            "gameplay_view_width",
            "hud_safeframe",
            "ray_reconstruction",
            "raw_reflections",
            "upscaler_model",
            "upscaler_sharpening",
            "frame_warp",
            "warp_backend",
            "warp_draw_ahead",
            "warp_input_delay",
            "warp_sensitivity",
            "hdr_enabled",
            "hdr_tonemapper",
            "hdr_peak_nits",
            "hdr_paper_white",
            "gamma",
            "exposure",
            "scaling_mode",
            "taa",
            "internal_sharpen",
            "sharpen_intensity",
            "motion_blur",
            "motion_blur_scale",
            "motion_blur_limit",
            "tc_film_grain",
            "tc_chromatic_aberration",
            "tc_vignette",
            "postfx_vignette",
            "postfx_dark_edges",
            "postfx_lens_flare",
            "postfx_heat_haze",
            "cutscene_black_bars",
            "dlss_nr",
            "dlss_nr_preset",
            "dlss_nr_scale",
            "dlss_nr_style",
            "dlss_nr_intensity",
        ],
        Page::Overlay => &[
            "perf_overlay",
            "overlay_style",
            "hud_transparency",
            "menu_transparency",
            "language",
            "visual_sentinel",
            "inquisitor_mode",
            "inquisitor_sensitivity",
            "inquisitor_pause",
        ],
        Page::Graphics => &[
            "console_profile",
            "high_end_pc",
            "ray_tracing",
            "solarius_gi",
            "global_illumination_quality",
            "lod_scale",
            "texture_detail",
            "aniso_16",
            "fg_rt_lights",
            "rt_distant_full",
            "rtao_enabled",
            "rtao_quality",
            "tc_rt_reflection_roughness",
            "tc_gi_probe_bounce",
            "high_vram_resident",
            "volumetrics_raymarch_quality",
            "volumetrics_lighting_quality",
            "lighting_quality",
            "ambient_lighting_quality",
            "directional_shadow_quality",
            "local_shadow_quality",
            "shadow_soft_shadows",
            "csm_resolution",
            "csm_cascade_lambda",
            "reflection_quality",
            "mirror_quality",
            "tree_quality",
            "terrain_virtual_texture_quality",
            "tessellation",
            "fg_rt_water",
            "tc_crystal_water",
            "water_lighting_quality",
            "water_simulation_quality",
            "hair_display_quality",
            "subsurface_scatter_quality",
            "particle_quality",
            "particle_lighting_quality",
            "decal_quality",
        ],
        Page::Advanced => &[
            "texture_streaming_quality",
            "fast_drive_mip_popin",
            "max_tex_upgrades_per_frame",
            "upscaler_mip_scale",
            "texture_bias",
            "bvh_quality",
            "tc_rt_bvh_distance",
            "rt_directional_shadows",
            "rt_local_shadows",
            "rt_dynamic_shadows",
            "gi_probe_latch",
            "vrs_enabled",
            "tex_lod_scale_global",
            "manual_mip_bias",
            "tc_smooth_slod_fade",
            "imposter_quality",
            "small_cull_threshold",
            "vehicle_hd_count",
            "vehicle_lod_bias",
            "vehicle_max_texture_quality",
            "ped_prop_max_texture_quality",
            "weapon_max_texture_quality",
            "timecycle_quality",
            "volumetrics_raymarch_resolution_unclamped",
            "directional_screen_space_shadow_quality",
            "shadow_alpha_shadow_quality",
            "shadow_grass_shadows",
            "world_height_shadow_quality",
            "shadow_alpha_tinted_shadows",
            "shadow_particle_shadows",
            "alpha_transmission",
            "water_reflection_res_x",
            "water_reflection_res_y",
            "water_surface_wave_sim_quality",
            "water_tessellation_quality",
            "damage_models_enabled",
            "deepsurface_quality",
            "hair_gpu_memory_budget",
            "hair_simulation_quality",
            "fur_display_quality",
            "tex_lod_scale_mat_high",
            "tex_lod_scale_mat_med",
            "tex_lod_scale_mat_low",
            "tex_lod_scale_buildings",
            "tex_lod_scale_objects",
            "tex_lod_scale_hd",
            "tex_lod_scale_orphan_hd",
            "tex_lod_scale_lod",
            "tex_lod_scale_slod1",
            "tex_lod_scale_slod2",
            "tex_lod_scale_slod3",
            "tex_lod_scale_slod4",
            "decoration_resolution_shift",
            "lens_flares_screen_res_div_exponent",
        ],
    }
}

const BINDING_ORDER: &[&str] = &[
    "move_up",
    "move_down",
    "move_left",
    "move_right",
    "sprint",
    "jump",
    "walk",
    "crouch",
    "interact",
    "enter_vehicle",
    "aim_key",
    "shoot_key",
    "reload",
    "weapon_wheel",
    "cover",
    "focus",
    "map",
    "menu",
    "view",
    "dpad_up",
    "dpad_down",
    "dpad_left",
    "dpad_right",
    "handbrake",
    "look_behind",
    "horn",
    "radio_wheel",
    "headlights",
    "duck",
    "flight_throttle_up",
    "flight_throttle_down",
    "flight_pitch_down",
    "flight_pitch_up",
    "flight_roll_left",
    "flight_roll_right",
    "flight_yaw_left",
    "flight_yaw_right",
    "flight_fire",
    "flight_gear",
    "right_stick_mouse",
    "left_stick_drag",
    "right_stick_drag",
];

// Stable sorting leaves new, unlisted entries at the end in catalog order.
fn display_rank(order: &[&str], key: &str) -> usize {
    order.iter().position(|&k| k == key).unwrap_or(order.len())
}

/// Lock-free open flag checked on Win32 window messages.
static MENU_VISIBLE_FLAG: AtomicBool = AtomicBool::new(false);
/// Lock-free hover hint for switching between `IDC_ARROW` and `IDC_HAND`.
static CURSOR_HAND: AtomicBool = AtomicBool::new(false);

/// Returns `true` while the `F1` Settings Menu is open.
pub fn is_open() -> bool {
    MENU_VISIBLE_FLAG.load(Ordering::Acquire)
}

/// Returns `true` when the mouse cursor is hovering a clickable menu element.
pub fn cursor_is_hand() -> bool {
    CURSOR_HAND.load(Ordering::Relaxed)
}

pub(super) fn clear_overlay_flags() {
    CURSOR_HAND.store(false, Ordering::Relaxed);
    MENU_VISIBLE_FLAG.store(false, Ordering::Release);
    overlay::set_menu_peek(false);
    mouse::set_capturing_rebind(false, false);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlsEntry {
    InputMode,
    MouseCamera,
    Profile,
    LookSensitivity,
    AdsSensitivity,
    ButtonPrompts,
    KeyboardDrive,
    VehAutoCenter,
    LmbMelee,
    InvertY,
    WheelInvert,
    MapMouse,
    Bind(usize),
}

const CONTROL_SETTING_ROWS: [ControlsEntry; 12] = [
    ControlsEntry::InputMode,
    ControlsEntry::Profile,
    ControlsEntry::ButtonPrompts,
    ControlsEntry::MouseCamera,
    ControlsEntry::LookSensitivity,
    ControlsEntry::AdsSensitivity,
    ControlsEntry::KeyboardDrive,
    ControlsEntry::VehAutoCenter,
    ControlsEntry::InvertY,
    ControlsEntry::MapMouse,
    ControlsEntry::WheelInvert,
    ControlsEntry::LmbMelee,
];

const SIMPLE_CONTROL_ROWS_COUNT: usize = 8;

fn control_rows(mode: MenuViewMode) -> &'static [ControlsEntry] {
    // Bind always carries the catalog index, even when its display position changes.
    static FULL: LazyLock<Vec<ControlsEntry>> = LazyLock::new(|| {
        let mut bindings: Vec<_> = (0..mouse::CONTROLS.len()).collect();
        bindings.sort_by_cached_key(|&i| display_rank(BINDING_ORDER, mouse::CONTROLS[i].key));
        let mut rows = Vec::with_capacity(CONTROL_SETTING_ROWS.len() + bindings.len());
        rows.extend(CONTROL_SETTING_ROWS);
        rows.extend(bindings.into_iter().map(ControlsEntry::Bind));
        rows
    });
    match mode {
        MenuViewMode::Simple => &CONTROL_SETTING_ROWS[..SIMPLE_CONTROL_ROWS_COUNT],
        MenuViewMode::Advanced => &FULL,
    }
}

fn binding_row(mode: MenuViewMode, key: &str) -> Option<(usize, usize)> {
    let action = mouse::CONTROLS.iter().position(|meta| meta.key == key)?;
    let row = control_rows(mode)
        .iter()
        .position(|&entry| entry == ControlsEntry::Bind(action))?;
    Some((row, action))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DropdownTarget {
    Setting(usize),
    Control(ControlsEntry),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpenDropdown {
    target: DropdownTarget,
    /// Visible slot (`0..VISIBLE_ROWS`) that anchors the floating popup.
    row_slot: usize,
    /// Highlighted item index inside the dropdown list.
    highlighted: usize,
    /// First visible item index when the list exceeds `MAX_DROPDOWN_VISIBLE`.
    scroll_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RebindState {
    action_idx: usize,
    /// Wait for the triggering button/key press to release before capturing input.
    await_release: bool,
    /// Whether capture was initiated by a mouse click (release comes from `on_mouse_up`).
    started_by_mouse: bool,
}

/// Upper bound on post-close input suppression so a stuck button or key chord can
/// never permanently starve title input after closing the `F1` menu.
pub(crate) const SWALLOW_MAX: Duration = Duration::from_millis(2_000);

/// Tracks only the exact menu action bits, digital pad buttons, and virtual-key codes
/// that were pressed at menu close, expiring once all of them release or [`SWALLOW_MAX`]
/// elapses. Analog stick noise and unrelated newly pressed keys are ignored.
#[derive(Clone, Debug)]
pub(crate) struct CloseHold {
    // post-close input suppression guard
    held_actions: u32,
    held_pad_mask: u32,
    held_vks: Vec<u8>,
    expires_at: Instant,
}

impl CloseHold {
    // post-close input guard methods
    pub(crate) fn start(
        action_mask: u32,
        pad_mask: u32,
        down_vks: &[u8],
        opened_at: Instant,
    ) -> CloseHold {
        CloseHold {
            held_actions: action_mask,
            held_pad_mask: pad_mask,
            held_vks: down_vks.to_owned(),
            expires_at: opened_at + SWALLOW_MAX,
        }
    }

    pub(crate) fn active(
        &self,
        action_mask: u32,
        pad_mask: u32,
        down_vks: &[u8],
        poll_time: Instant,
    ) -> bool {
        if poll_time >= self.expires_at {
            return false;
        }
        let action_still_down = (action_mask & self.held_actions) != 0;
        let pad_still_down = (pad_mask & self.held_pad_mask) != 0;
        let vk_still_down = down_vks.iter().any(|code| self.held_vks.contains(code));
        action_still_down || pad_still_down || vk_still_down
    }
}

/// Evaluates one poll of post-close suppression, returning `(suppress_title, timed_out)`.
fn step_post_close_guard(
    guard: &mut Option<CloseHold>,
    held_actions: u32,
    pad_mask: u32,
    down_vks: &[u8],
    poll_time: Instant,
) -> (bool, bool) {
    let Some(active_guard) = guard.as_ref() else {
        return (false, false); // no suppression active
    };
    if active_guard.active(held_actions, pad_mask, down_vks, poll_time) {
        return (true, false);
    }
    let timed_out = poll_time >= active_guard.expires_at;
    *guard = None;
    (false, timed_out)
}

// Snapshot on open so drawing, navigation and hit testing all see the same
// choices. Presence permits a request. Only the GPU providers assess usability.
#[derive(Default, Clone, Copy)]
struct XessFiles {
    sr: bool,
    fg: bool,
    xell: bool,
}

impl XessFiles {
    fn detect() -> Self {
        let Ok(exe) = pegasus_core::runtime_exe_path() else {
            return Self::default();
        };
        Self::beside(&exe)
    }

    fn beside(exe: &std::path::Path) -> Self {
        let Some(bin) = exe.parent().filter(|p| p.is_absolute()) else {
            return Self::default();
        };
        let dir = bin.join("xess");
        let regular = |path: &std::path::Path| {
            let meta = std::fs::symlink_metadata(path).ok()?;
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
                if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                    return None;
                }
            }
            Some(meta.file_type())
        };
        if !regular(&dir).is_some_and(|kind| kind.is_dir()) {
            return Self::default();
        }
        let present = |name: &str| regular(&dir.join(name)).is_some_and(|kind| kind.is_file());
        Self {
            sr: present("libxess.dll"),
            fg: present("libxess_fg.dll"),
            xell: present("libxell.dll"),
        }
    }

    fn missing(self, target: Target) -> Option<&'static str> {
        match target {
            Target::Upscaler if !self.sr => Some("xess/libxess.dll"),
            Target::FrameGenerator if !self.fg && !self.xell => {
                Some("xess/libxess_fg.dll + xess/libxell.dll")
            }
            Target::FrameGenerator if !self.fg => Some("xess/libxess_fg.dll"),
            Target::FrameGenerator if !self.xell => Some("xess/libxell.dll"),
            _ => None,
        }
    }
}

struct TabRows {
    advanced: Vec<usize>,
    simple: Vec<usize>,
}

#[derive(Default)]
pub(super) struct MenuState {
    xess: XessFiles,
    // Slot identities are fixed for the lifetime of a SettingsRuntime.
    tab_rows: [OnceCell<TabRows>; SETTINGS_TABS.len()],
    // interactive F1 settings menu state
    pub(super) visible: bool,
    view_mode: MenuViewMode,
    peeking: bool,
    tab: usize,
    cursor: [usize; TABS_COUNT],
    top: [usize; TABS_COUNT],
    hovered_tab: Option<usize>,
    hovered_slot: Option<usize>,
    view_mode_hovered: bool,
    close_hovered: bool,
    reset_hovered: bool,
    export_hovered: bool,
    restart_hovered: bool,
    exit_hovered: bool,
    footer_close_hovered: bool,
    restart_needed: bool,
    profile_edited: bool,
    scrollbar_grab: Option<i32>,
    dropdown: Option<OpenDropdown>,
    rebind_capture: Option<RebindState>,
    swallow_rebind_release: bool,
    held: u32,
    prev_pad_mask: u32,
    prev_vks: Vec<u8>,
    nav_repeat: Option<(u32, Instant)>,
    close_guard: Option<CloseHold>,
    status_note: Option<String>,
}

fn on_tab(rt: &SettingsRuntime, tab: usize) -> &[usize] {
    let Some(&page) = SETTINGS_TABS.get(tab) else {
        return &[];
    };
    let rows = rt.menu.tab_rows[tab].get_or_init(|| {
        let mut advanced: Vec<_> = rt
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| (slot.spec.page == page).then_some(idx))
            .collect();
        let order = setting_order(page);
        advanced.sort_by_cached_key(|&idx| display_rank(order, rt.slots[idx].spec.key));
        let simple = advanced
            .iter()
            .copied()
            .filter(|&idx| is_simple_setting_key(rt.slots[idx].spec.key))
            .collect();
        TabRows { advanced, simple }
    });
    match rt.menu.view_mode {
        MenuViewMode::Simple if !rows.simple.is_empty() => &rows.simple,
        _ => &rows.advanced,
    }
}

fn tab_row_count(rt: &SettingsRuntime, tab: usize) -> usize {
    if tab == TAB_CONTROLS {
        control_rows(rt.menu.view_mode).len()
    } else {
        on_tab(rt, tab).len()
    }
}

fn toggle_view_mode(rt: &mut SettingsRuntime) {
    rt.menu.view_mode = rt.menu.view_mode.toggle();
    rt.menu.dropdown = None;
    rt.menu.hovered_slot = None;
    cancel_rebind(rt, false);
    for tab in 0..TABS_COUNT {
        let total = tab_row_count(rt, tab);
        let max_cursor = total.saturating_sub(1);
        let max_top = total.saturating_sub(VISIBLE_ROWS);
        rt.menu.cursor[tab] = rt.menu.cursor[tab].min(max_cursor);
        rt.menu.top[tab] = rt.menu.top[tab].min(max_top);
    }
}

fn pick_to_dropdown_idx(choice: ChoicePick) -> usize {
    match choice {
        None => 0,
        Some(idx) => idx + 1,
    }
}

// Transparency scales use explicit percentages (default 50%) instead of a duplicate "Default (50%)" entry.
fn first_choice(spec: &Setting) -> usize {
    usize::from(!matches!(
        spec.target,
        Target::MenuTransparency | Target::HudTransparency
    ))
}

fn select_dropdown_item(rt: &mut SettingsRuntime, opt_idx: usize, idx: usize) {
    let pick = idx.checked_sub(first_choice(rt.slots[opt_idx].spec));
    commit_setting_change(rt, opt_idx, pick);
}

fn closest_f32_idx(value: f32, choices: &[f32]) -> usize {
    choices
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - value).abs().total_cmp(&(*b - value).abs()))
        .map_or(0, |(i, _)| i)
}

/// Returns `true` for simple binary on/off switch settings rendered as a single-click toggle pill.
fn is_toggle_setting(def: &Setting) -> bool {
    let is_switch_choices =
        def.choices.len() == 2 && def.choices[0].text == "off" && def.choices[1].text == "on";
    if !is_switch_choices {
        return false;
    }
    matches!(
        def.target,
        Target::PerfOverlay
            | Target::VisualSentinel
            | Target::InquisitorMode
            | Target::InquisitorPause
            | Target::Field {
                kind: Kind::Bool,
                ..
            }
            | Target::FrameGenerationEnabled
            | Target::RayReconstruction
            | Target::RawReflections
            | Target::DlssNr
            | Target::Hdr10
            | Target::RayTracing
            | Target::HighVramResident
            | Target::FgRtWater
            | Target::FgRtLights
            | Target::FrameWarp
            | Target::UpscalerMipScale
            | Target::FastDriveMipPopIn
            | Target::PostFxVignette
            | Target::PostFxDarkEdges
            | Target::PostFxLensFlare
            | Target::PostFxHeatHaze
            | Target::CutsceneBlackBars
    )
}

fn toggle_is_on(opt: &SettingSlot) -> bool {
    if let Some((_, v)) = opt.env_override {
        return v >= 0.5;
    }
    match opt.spec.target {
        Target::PerfOverlay => pegasus_gpu::overlay::perf::is_shown(),
        Target::VisualSentinel => pegasus_gpu::sentinel::is_enabled(),
        Target::InquisitorMode => pegasus_core::inquisitor::is_enabled(),
        Target::InquisitorPause => pegasus_core::inquisitor::is_pause_enabled(),
        Target::RayTracing
        | Target::RawReflections
        | Target::PostFxVignette
        | Target::PostFxDarkEdges
        | Target::PostFxLensFlare
        | Target::PostFxHeatHaze
        | Target::CutsceneBlackBars => opt.saved.is_none_or(|i| opt.spec.choices[i].value >= 0.5),
        Target::FrameGenerationEnabled
        | Target::RayReconstruction
        | Target::DlssNr
        | Target::Hdr10
        | Target::HighVramResident
        | Target::FgRtWater
        | Target::FgRtLights
        | Target::FrameWarp
        | Target::UpscalerMipScale
        | Target::FastDriveMipPopIn => opt.saved.is_some_and(|i| opt.spec.choices[i].value >= 0.5),
        _ => match opt.saved {
            Some(i) => opt.spec.choices[i].value != 0.0,
            None => opt.default_value().is_some_and(|v| v != 0.0),
        },
    }
}

// An unsaved CLI profile is visible until F1 chooses the next boot profile,
// including an intentional reset to Default. Leave the INI pick untouched.
fn visible_pick(opt: &SettingSlot, menu: &MenuState) -> ChoicePick {
    if opt.spec.target == Target::ConsoleProfile && opt.saved.is_none() && !menu.profile_edited {
        return opt
            .active
            .filter(|&idx| Some(opt.spec.choices[idx].text) != opt.spec.target.layer_default());
    }
    opt.saved
}

fn selected_dropdown_index(opt: &SettingSlot, menu: &MenuState) -> usize {
    if let Some((_, v)) = opt.env_override {
        return pick_to_dropdown_idx(opt.choice_for_value(v));
    }
    match opt.spec.target {
        Target::PerfOverlay => usize::from(pegasus_gpu::overlay::perf::is_shown()) + 1,
        Target::OverlayStyle => pegasus_gpu::overlay::perf::style() as usize + 1,
        Target::MenuTransparency => opt
            .choice_for_value(overlay::menu_transparency() as f64)
            .unwrap_or_default(),
        Target::HudTransparency => opt
            .choice_for_value(overlay::hud_transparency() as f64)
            .unwrap_or_default(),
        _ => pick_to_dropdown_idx(visible_pick(opt, menu)),
    }
}

fn restart_needed(rt: &SettingsRuntime) -> bool {
    rt.menu.restart_needed || rt.slots.iter().any(SettingSlot::pending_upscaler)
}

/// Counts modified restart-required settings so the F1 pending-restart banner reports an
/// exact live tally and hides cleanly if nothing requires a relaunch.
fn pending_restart_count(rt: &SettingsRuntime) -> usize {
    if !restart_needed(rt) {
        return 0;
    }
    let sharpen_live = rt.sharpen_mirror_addr.is_some();
    let slot_count = rt
        .slots
        .iter()
        .filter(|slot| {
            let eff = slot.effective_when(rt.live_hooks, sharpen_live);
            if !matches!(eff, When::Start(_)) {
                return false;
            }
            match slot.spec.target {
                Target::ConsoleProfile => rt.menu.profile_edited,
                Target::Upscaler => slot.pending_upscaler(),
                _ => slot.saved != slot.active,
            }
        })
        .count();
    slot_count.max(1)
}

fn restart_banner_text(rt: &SettingsRuntime) -> Option<String> {
    let count = pending_restart_count(rt);
    (count > 0).then(|| pegasus_core::i18n::format("menu.banner.restart_pending", &[&count]))
}

/// Writes a clean, timestamped preset INI snapshot to `<PEGASUS_DATA_DIR>/presets/`
/// (or `<settings_dir>/presets/` when running in a test/temp directory) atomically.
fn export_preset_to_disk(rt: &SettingsRuntime) -> Result<std::path::PathBuf, String> {
    let in_temp = rt.path.starts_with(std::env::temp_dir());
    let presets_dir = if !in_temp
        && let Ok(data_dir) = pegasus_core::env::var("PEGASUS_DATA_DIR")
        && !data_dir.trim().is_empty()
    {
        std::path::PathBuf::from(data_dir.trim()).join("presets")
    } else {
        rt.path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .join("presets")
    };
    std::fs::create_dir_all(&presets_dir).map_err(|err| format!("Export dir failed: {err}"))?;
    let unix_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mode_tag = match rt.menu.view_mode {
        MenuViewMode::Simple => "simple",
        MenuViewMode::Advanced => "advanced",
    };
    let out_path = presets_dir.join(format!("pegasus_preset_{unix_s}.ini"));
    let mut payload = format!(
        "# PegasusVI Exported Preset (v{}, mode={mode_tag})\n# Generated from F1 Settings Menu\n\n",
        pegasus_core::VERSION
    );
    payload.push_str(&rt.doc.to_ini_string());
    write_ini_atomic(&out_path, &payload).map_err(|err| format!("Export failed: {err}"))?;
    Ok(out_path)
}

fn trigger_export_preset(rt: &mut SettingsRuntime) {
    match export_preset_to_disk(rt) {
        Ok(path) => {
            let display = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("preset.ini")
                .to_owned();
            rt.menu.status_note = Some(pegasus_core::i18n::format(
                "menu.note.preset_exported",
                &[&display],
            ));
            overlay::show_toast(
                pegasus_core::i18n::text("menu.btn.export_preset"),
                &display,
                Duration::from_secs(4),
            );
        }
        Err(err) => {
            rt.menu.status_note = Some(err);
        }
    }
}

// The SDK cap and catalog values count additional frames. Only a matching
// XeSS offer can raise the pre-probe limit of one extra frame (2x total).
fn xess_extra_limit(offer: Option<(FgProvider, u32)>) -> usize {
    match offer {
        Some((FgProvider::Xess, extra)) => extra.clamp(1, 3) as usize,
        _ => 1,
    }
}

fn xess_fg_limit(rt: &SettingsRuntime) -> Option<usize> {
    rt.slots
        .iter()
        .any(|s| s.spec.target == Target::FrameGenerator && s.requests_xess())
        .then(|| xess_extra_limit(dlssfg::provider_on_offer().ok()))
}

// Both filters remove only a suffix. Indices still match the full persisted
// catalog, including when an older request exceeds the current cap.
fn visible_choices(
    opt: &SettingSlot,
    menu: &MenuState,
    fg_limit: Option<usize>,
) -> &'static [Choice] {
    let choices = opt.spec.choices;
    if opt.spec.target == Target::FrameGeneration
        && let Some(limit) = fg_limit
    {
        return &choices[..limit.min(choices.len())];
    }
    if let Some((last, legacy)) = choices.split_last()
        && last.text == "xess"
        && menu.xess.missing(opt.spec.target).is_some()
    {
        return legacy;
    }
    choices
}

fn quality_label(opt: &SettingSlot, xess_sr: bool, text: String) -> String {
    // The catalog shares the native scale choice with DLSS in all languages.
    if xess_sr && opt.spec.target == Target::UpscalerScale && text.contains("DLAA") {
        text.replace("DLAA", "AA")
    } else {
        text
    }
}

fn dropdown_items(
    opt: &SettingSlot,
    menu: &MenuState,
    xess_sr: bool,
    fg_limit: Option<usize>,
) -> Vec<String> {
    let count = visible_choices(opt, menu, fg_limit).len();
    let mut items = Vec::with_capacity(count + 1);
    if first_choice(opt.spec) != 0 {
        items.push(opt.display_text(None));
    }
    for i in 0..count {
        items.push(quality_label(opt, xess_sr, opt.display_text(Some(i))));
    }
    items
}

fn control_dropdown_items(row: ControlsEntry) -> Vec<String> {
    let t = pegasus_core::i18n::text;
    match row {
        ControlsEntry::InputMode => vec![
            t("menu.choice.auto").to_owned(),
            t("controls.choice.kbm").to_owned(),
            t("controls.choice.gamepad").to_owned(),
        ],
        ControlsEntry::MouseCamera => vec![
            t("controls.choice.direct_1_1").to_owned(),
            t("controls.choice.stick").to_owned(),
        ],
        ControlsEntry::Profile => Profile::ALL
            .iter()
            .map(|p| t(p.i18n_key()).to_owned())
            .collect(),
        ControlsEntry::LookSensitivity => LOOK_SENS_CHOICES
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect(),
        ControlsEntry::AdsSensitivity => {
            ADS_SENS_CHOICES.iter().map(|v| format!("{v:.2}")).collect()
        }
        ControlsEntry::ButtonPrompts => vec![
            t("menu.choice.auto").to_owned(),
            t("controls.choice.pc").to_owned(),
            t("controls.choice.xbox").to_owned(),
            t("controls.choice.playstation").to_owned(),
        ],
        ControlsEntry::VehAutoCenter => vec![
            t("menu.choice.on").to_owned(),
            t("controls.choice.auto_1_5s").to_owned(),
            t("menu.choice.off").to_owned(),
        ],
        ControlsEntry::KeyboardDrive
        | ControlsEntry::LmbMelee
        | ControlsEntry::InvertY
        | ControlsEntry::WheelInvert
        | ControlsEntry::MapMouse
        | ControlsEntry::Bind(_) => Vec::new(),
    }
}

fn control_selected_index(row: ControlsEntry) -> usize {
    match row {
        ControlsEntry::InputMode => match mouse::controls_mode() {
            ControlsMode::Auto => 0,
            ControlsMode::Mnk => 1,
            ControlsMode::Pad => 2,
        },
        ControlsEntry::MouseCamera => usize::from(!mouse::mouse_camera_direct()),
        ControlsEntry::Profile => match mouse::profile() {
            Profile::Modern => 0,
            Profile::Classic => 1,
            Profile::Custom => 2,
        },
        ControlsEntry::LookSensitivity => {
            closest_f32_idx(mouse::look_sensitivity(), &LOOK_SENS_CHOICES)
        }
        ControlsEntry::AdsSensitivity => {
            closest_f32_idx(mouse::ads_sensitivity(), &ADS_SENS_CHOICES)
        }
        ControlsEntry::ButtonPrompts => match mouse::prompt_preference() {
            PromptPreference::Auto => 0,
            PromptPreference::Pc => 1,
            PromptPreference::Xbox => 2,
            PromptPreference::PlayStation => 3,
        },
        ControlsEntry::VehAutoCenter => match mouse::vehicle_auto_center_mode() {
            AutoCenterMode::On => 0,
            AutoCenterMode::Auto => 1,
            AutoCenterMode::Off => 2,
        },
        _ => 0,
    }
}

fn control_display_value(row: ControlsEntry) -> String {
    let t = pegasus_core::i18n::text;
    match row {
        ControlsEntry::InputMode => match mouse::controls_mode() {
            ControlsMode::Auto => t("menu.choice.auto").to_owned(),
            ControlsMode::Mnk => t("controls.choice.kbm").to_owned(),
            ControlsMode::Pad => t("controls.choice.gamepad").to_owned(),
        },
        ControlsEntry::MouseCamera => {
            if mouse::mouse_camera_direct() {
                t("controls.choice.direct_1_1").to_owned()
            } else {
                t("controls.choice.stick").to_owned()
            }
        }
        ControlsEntry::Profile => t(mouse::profile().i18n_key()).to_owned(),
        ControlsEntry::LookSensitivity => format!("{:.2}", mouse::look_sensitivity()),
        ControlsEntry::AdsSensitivity => format!("{:.2}", mouse::ads_sensitivity()),
        ControlsEntry::ButtonPrompts => match mouse::prompt_preference() {
            PromptPreference::Auto => t("menu.choice.auto").to_owned(),
            PromptPreference::Pc => t("controls.choice.pc").to_owned(),
            PromptPreference::Xbox => t("controls.choice.xbox").to_owned(),
            PromptPreference::PlayStation => t("controls.choice.playstation").to_owned(),
        },
        ControlsEntry::VehAutoCenter => match mouse::vehicle_auto_center_mode() {
            AutoCenterMode::On => t("menu.choice.on").to_owned(),
            AutoCenterMode::Auto => t("controls.choice.auto_1_5s").to_owned(),
            AutoCenterMode::Off => t("menu.choice.off").to_owned(),
        },
        ControlsEntry::KeyboardDrive
        | ControlsEntry::LmbMelee
        | ControlsEntry::InvertY
        | ControlsEntry::WheelInvert
        | ControlsEntry::MapMouse
        | ControlsEntry::Bind(_) => String::new(),
    }
}

fn control_is_toggle(row: ControlsEntry) -> bool {
    matches!(
        row,
        ControlsEntry::KeyboardDrive
            | ControlsEntry::LmbMelee
            | ControlsEntry::InvertY
            | ControlsEntry::WheelInvert
            | ControlsEntry::MapMouse
    )
}

fn control_toggle_on(row: ControlsEntry) -> bool {
    match row {
        ControlsEntry::KeyboardDrive => mouse::keyboard_driving_wanted(),
        ControlsEntry::LmbMelee => mouse::lmb_melee(),
        ControlsEntry::InvertY => mouse::look_invert_y(),
        ControlsEntry::WheelInvert => mouse::wheel_invert(),
        ControlsEntry::MapMouse => mouse::map_mouse_enabled(),
        _ => false,
    }
}

fn control_label(row: ControlsEntry) -> String {
    let t = pegasus_core::i18n::text;
    match row {
        ControlsEntry::InputMode => t("controls.input_mode.label").to_owned(),
        ControlsEntry::MouseCamera => t("controls.mouse_camera.label").to_owned(),
        ControlsEntry::Profile => t("controls.profile.label").to_owned(),
        ControlsEntry::LookSensitivity => t("controls.look_sensitivity.label").to_owned(),
        ControlsEntry::AdsSensitivity => t("controls.ads_sensitivity.label").to_owned(),
        ControlsEntry::ButtonPrompts => t("controls.button_prompts.label").to_owned(),
        ControlsEntry::KeyboardDrive => t("controls.keyboard_driving.label").to_owned(),
        ControlsEntry::VehAutoCenter => t("controls.vehicle_auto_center.label").to_owned(),
        ControlsEntry::LmbMelee => t("controls.lmb_melee.label").to_owned(),
        ControlsEntry::InvertY => t("controls.invert_y.label").to_owned(),
        ControlsEntry::WheelInvert => t("controls.wheel_invert.label").to_owned(),
        ControlsEntry::MapMouse => t("controls.map_mouse.label").to_owned(),
        ControlsEntry::Bind(idx) => {
            let meta = &mouse::CONTROLS[idx];
            let key = format!("controls.bind.{}.label", meta.key);
            pegasus_core::i18n::lookup(&key)
                .unwrap_or(meta.label)
                .into()
        }
    }
}

fn control_about(row: ControlsEntry) -> String {
    let t = pegasus_core::i18n::text;
    match row {
        ControlsEntry::InputMode => t("controls.input_mode.about").to_owned(),
        ControlsEntry::MouseCamera => t("controls.mouse_camera.about").to_owned(),
        ControlsEntry::Profile => t("controls.profile.about").to_owned(),
        ControlsEntry::LookSensitivity => t("controls.look_sensitivity.about").to_owned(),
        ControlsEntry::AdsSensitivity => t("controls.ads_sensitivity.about").to_owned(),
        ControlsEntry::ButtonPrompts => t("controls.button_prompts.about").to_owned(),
        ControlsEntry::KeyboardDrive => t("controls.keyboard_driving.about").to_owned(),
        ControlsEntry::VehAutoCenter => t("controls.vehicle_auto_center.about").to_owned(),
        ControlsEntry::LmbMelee => t("controls.lmb_melee.about").to_owned(),
        ControlsEntry::InvertY => t("controls.invert_y.about").to_owned(),
        ControlsEntry::WheelInvert => t("controls.wheel_invert.about").to_owned(),
        ControlsEntry::MapMouse => t("controls.map_mouse.about").to_owned(),
        ControlsEntry::Bind(idx) => {
            let meta = &mouse::CONTROLS[idx];
            let key = format!("controls.bind.{}.about", meta.key);
            pegasus_core::i18n::lookup(&key)
                .unwrap_or(meta.about)
                .into()
        }
    }
}

fn control_status(row: ControlsEntry) -> Option<String> {
    let t = pegasus_core::i18n::text;
    match row {
        ControlsEntry::MouseCamera => {
            if !mouse::mouse_camera_direct() {
                Some(t("controls.status.stick_active").to_owned())
            } else if crate::mousehook::hook_installed() {
                Some(t("controls.status.direct_active").to_owned())
            } else {
                Some(t("controls.status.direct_fallback").to_owned())
            }
        }
        ControlsEntry::MapMouse => {
            crate::mapmouse::hook_installed().then(|| t("controls.status.map_active").to_owned())
        }
        ControlsEntry::ButtonPrompts => {
            #[cfg(windows)]
            let active = match pegasus_game::prompts::hook::active_style() {
                Some(pegasus_game::prompts::Style::KeyCaps) => t("controls.choice.pc"),
                Some(pegasus_game::prompts::Style::PlayStation) => t("controls.choice.playstation"),
                None => t("controls.choice.xbox"),
            };
            #[cfg(not(windows))]
            let active = match mouse::prompt_preference() {
                PromptPreference::Auto | PromptPreference::Pc => t("controls.choice.pc"),
                PromptPreference::PlayStation => t("controls.choice.playstation"),
                PromptPreference::Xbox => t("controls.choice.xbox"),
            };
            Some(pegasus_core::i18n::format(
                "controls.status.prompts_active",
                &[&active],
            ))
        }
        ControlsEntry::VehAutoCenter => Some(t("controls.status.vehicle_f8").to_owned()),
        _ => None,
    }
}

/// Whether `ControlsEntry::ButtonPrompts` swaps live without requiring a restart.
///
/// Live whenever the Scaleform GFx 4 prompt hot-swap hooks are active; falls back
/// gracefully to `[RESTART]` if an unknown title build refused the live hooks.
fn button_prompts_are_live(s: &SettingsRuntime) -> bool {
    #[cfg(windows)]
    {
        pegasus_game::prompts::hook::live_refresh_active()
            || (s.live_hooks && !pegasus_game::prompts::hook::is_installed())
    }
    #[cfg(not(windows))]
    {
        s.live_hooks
    }
}

fn apply_control_choice(s: &mut SettingsRuntime, row: ControlsEntry, idx: usize) {
    let outcome = match row {
        ControlsEntry::InputMode => {
            let mode = ControlsMode::ALL
                .get(idx)
                .copied()
                .unwrap_or(ControlsMode::Auto);
            let res = mouse::set_controls_mode(mode);
            if mode != ControlsMode::Pad
                && !crate::mousehook::hook_installed()
                && s.first_apply_seen
            {
                s.menu.status_note =
                    Some(pegasus_core::i18n::text("controls.note.hooks_restart").to_owned());
            }
            res
        }
        ControlsEntry::MouseCamera => mouse::set_mouse_camera_direct(idx == 0),
        ControlsEntry::Profile => {
            let prof = Profile::ALL.get(idx).copied().unwrap_or(Profile::Modern);
            mouse::set_profile(prof)
        }
        ControlsEntry::LookSensitivity => {
            let sens = LOOK_SENS_CHOICES.get(idx).copied().unwrap_or(1.0);
            mouse::set_sensitivity(sens)
        }
        ControlsEntry::AdsSensitivity => {
            let sens = ADS_SENS_CHOICES.get(idx).copied().unwrap_or(1.0);
            mouse::set_ads_sensitivity(sens)
        }
        ControlsEntry::ButtonPrompts => {
            let prev = mouse::prompt_preference();
            let pref = PromptPreference::ALL
                .get(idx)
                .copied()
                .unwrap_or(PromptPreference::Auto);
            let res = mouse::set_prompt_preference(pref);
            if res.is_ok() && pref != prev && !button_prompts_are_live(s) {
                s.menu.restart_needed = true;
                s.menu.status_note =
                    Some(pegasus_core::i18n::text("menu.note.saved_restart").to_owned());
            }
            res
        }
        ControlsEntry::VehAutoCenter => {
            let mode = AutoCenterMode::ALL
                .get(idx)
                .copied()
                .unwrap_or(AutoCenterMode::On);
            mouse::set_vehicle_auto_center_mode(mode)
        }
        _ => return,
    };
    if let Err(err) = outcome {
        s.menu.status_note = Some(err);
    }
}

fn toggle_control(s: &mut SettingsRuntime, row: ControlsEntry) {
    let next = !control_toggle_on(row);
    let outcome = match row {
        ControlsEntry::KeyboardDrive => mouse::set_keyboard_driving(next),
        ControlsEntry::LmbMelee => mouse::set_lmb_melee(next),
        ControlsEntry::InvertY => mouse::set_invert_y(next),
        ControlsEntry::WheelInvert => mouse::set_wheel_invert(next),
        ControlsEntry::MapMouse => mouse::set_map_mouse(next),
        _ => return,
    };
    if let Err(err) = outcome {
        s.menu.status_note = Some(err);
    }
}

fn start_rebind(s: &mut SettingsRuntime, action_idx: usize, started_by_mouse: bool) {
    s.menu.dropdown = None;
    s.menu.rebind_capture = Some(RebindState {
        action_idx,
        await_release: true,
        started_by_mouse,
    });
    mouse::set_capturing_rebind(true, false);
    s.menu.status_note = Some(pegasus_core::i18n::text("controls.rebind.prompt").to_owned());
}

fn cancel_rebind(s: &mut SettingsRuntime, show_note: bool) {
    s.menu.rebind_capture = None;
    mouse::set_capturing_rebind(false, false);
    if show_note {
        s.menu.status_note = Some(pegasus_core::i18n::text("controls.note.cancelled").to_owned());
    }
}

fn commit_rebind_vk(s: &mut SettingsRuntime, action_idx: usize, vk: u8) {
    let meta = &mouse::CONTROLS[action_idx];
    let label = control_label(ControlsEntry::Bind(action_idx));
    s.menu.rebind_capture = None;
    s.menu.swallow_rebind_release = true;
    mouse::set_capturing_rebind(false, false);
    let rebind_res = mouse::rebind_control(meta.key, vk);
    match rebind_res {
        Ok((bound_name, _)) => {
            s.menu.status_note = Some(pegasus_core::i18n::format(
                "controls.note.bound",
                &[&label, &bound_name],
            ));
        }
        Err(err) => s.menu.status_note = Some(err),
    }
}

fn clear_rebind(s: &mut SettingsRuntime, action_idx: usize) {
    let meta = &mouse::CONTROLS[action_idx];
    let label = control_label(ControlsEntry::Bind(action_idx));
    s.menu.rebind_capture = None;
    s.menu.swallow_rebind_release = true;
    mouse::set_capturing_rebind(false, false);
    let clear_res = mouse::clear_control(meta.key);
    match clear_res {
        Ok(_) => {
            s.menu.status_note = Some(pegasus_core::i18n::format(
                "controls.note.cleared",
                &[&label],
            ));
        }
        Err(err) => s.menu.status_note = Some(err),
    }
}

fn open_menu(rt: &mut SettingsRuntime) {
    rt.menu.xess = XessFiles::detect();
    rt.menu.visible = true;
    rt.menu.peeking = false;
    rt.menu.close_guard = None;
    rt.menu.rebind_capture = None;
    rt.menu.swallow_rebind_release = false;
    rt.menu.scrollbar_grab = None;
    overlay::set_menu_peek(false);
    mouse::set_capturing_rebind(false, false);
    MENU_VISIBLE_FLAG.store(true, Ordering::Release);
    present_menu(rt);
    mouse::notify_menu_state_changed(true);
}

fn close_menu(rt: &mut SettingsRuntime) {
    rt.menu.visible = false;
    rt.menu.peeking = false;
    rt.menu.dropdown = None;
    rt.menu.rebind_capture = None;
    rt.menu.swallow_rebind_release = false;
    rt.menu.nav_repeat = None;
    rt.menu.status_note = None;
    rt.menu.hovered_tab = None;
    rt.menu.hovered_slot = None;
    rt.menu.view_mode_hovered = false;
    rt.menu.close_hovered = false;
    rt.menu.reset_hovered = false;
    rt.menu.export_hovered = false;
    rt.menu.restart_hovered = false;
    rt.menu.exit_hovered = false;
    rt.menu.footer_close_hovered = false;
    rt.menu.scrollbar_grab = None;
    let closed_at = Instant::now();
    rt.menu.close_guard = Some(CloseHold::start(
        rt.menu.held,
        rt.menu.prev_pad_mask,
        &rt.menu.prev_vks,
        closed_at,
    ));
    overlay::set_menu_peek(false);
    mouse::set_capturing_rebind(false, false);
    CURSOR_HAND.store(false, Ordering::Relaxed);
    MENU_VISIBLE_FLAG.store(false, Ordering::Release);
    pegasus_gpu::overlay::hide_all();
    mouse::notify_menu_state_changed(false);
}

/// Optional automated startup open hook for headless/live visual verification
/// (`PEGASUS_START_MENU=1|dropdown|frame_warp|controls|controls_dropdown|controls_rebind`).
pub(super) fn maybe_auto_open(rt: &mut SettingsRuntime) {
    let Ok(val) = pegasus_core::env::var("PEGASUS_START_MENU") else {
        return;
    };
    let mode = val.trim().to_ascii_lowercase();
    if mode.is_empty() || mode == "0" || mode == "false" || mode == "off" {
        return;
    }
    rt.menu.xess = XessFiles::detect();
    rt.menu.visible = true;
    rt.menu.tab = 0;
    MENU_VISIBLE_FLAG.store(true, Ordering::Release);
    select_start_view(rt, &mode);
    present_menu(rt);
}

fn select_start_view(rt: &mut SettingsRuntime, mode: &str) {
    match mode {
        "frame_warp" | "warp" => {
            scroll_display_to_frame_warp(rt);
        }
        "dropdown" => {
            let list = on_tab(rt, 0);
            if let Some(pos) = list
                .iter()
                .position(|&i| rt.slots[i].spec.key == "upscaler_mode")
            {
                let opt_idx = list[pos];
                rt.menu.cursor[0] = pos;
                rt.menu.top[0] = 0;
                rt.menu.dropdown = Some(OpenDropdown {
                    target: DropdownTarget::Setting(opt_idx),
                    row_slot: pos,
                    highlighted: 1,
                    scroll_offset: 0,
                });
            }
        }
        "controls" => {
            rt.menu.tab = TAB_CONTROLS;
            rt.menu.cursor[TAB_CONTROLS] = 0;
            rt.menu.top[TAB_CONTROLS] = 0;
        }
        "controls_dropdown" => {
            rt.menu.tab = TAB_CONTROLS;
            let Some(pos) = control_rows(rt.menu.view_mode)
                .iter()
                .position(|&row| row == ControlsEntry::Profile)
            else {
                return;
            };
            rt.menu.cursor[TAB_CONTROLS] = pos;
            rt.menu.top[TAB_CONTROLS] = 0;
            rt.menu.dropdown = Some(OpenDropdown {
                target: DropdownTarget::Control(ControlsEntry::Profile),
                row_slot: pos,
                highlighted: 1,
                scroll_offset: 0,
            });
        }
        "controls_rebind" => {
            rt.menu.tab = TAB_CONTROLS;
            let Some((bind_row, action_idx)) = binding_row(rt.menu.view_mode, "walk") else {
                return;
            };
            rt.menu.top[TAB_CONTROLS] = bind_row.saturating_sub(2);
            rt.menu.cursor[TAB_CONTROLS] = bind_row;
            rt.menu.rebind_capture = Some(RebindState {
                action_idx,
                await_release: false,
                started_by_mouse: false,
            });
            rt.menu.status_note =
                Some(pegasus_core::i18n::text("controls.rebind.prompt").to_owned());
        }
        _ => {}
    }
}

/// Rebuilds and pushes the overlay view if the `F1` menu is already open
/// (for example when opened at startup before GPU and settings hooks finish).
pub(super) fn refresh_if_open(rt: &SettingsRuntime) {
    if rt.menu.visible {
        present_menu(rt);
    }
}

fn scroll_display_to_frame_warp(rt: &mut SettingsRuntime) {
    rt.menu.tab = 0;
    let list = on_tab(rt, 0);
    if let Some(pos) = list
        .iter()
        .position(|&i| rt.slots[i].spec.key == "frame_warp")
    {
        let max_top = list.len().saturating_sub(VISIBLE_ROWS);
        rt.menu.cursor[0] = pos;
        rt.menu.top[0] = pos.saturating_sub(2).min(max_top);
    }
}

/// Programmatic F1 Settings Menu view helper used by automated `PEGASUS_INPUT_SCRIPT`
/// directives (`None` closes menu; `Some(false)` opens Display; `Some(true)` opens
/// Display scrolled directly onto the 5 Frame Warp rows).
pub(crate) fn set_script_menu_view(open_frame_warp: Option<bool>) {
    let mut guard = lock_runtime();
    let Some(rt) = guard.as_mut() else { return };
    match open_frame_warp {
        None => {
            if rt.menu.visible {
                close_menu(rt);
            }
        }
        Some(focus_warp) => {
            rt.menu.tab = 0;
            if focus_warp {
                scroll_display_to_frame_warp(rt);
            }
            open_menu(rt);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MouseDownAction {
    Unchanged,
    Redraw,
    SaveAndRestart,
    ExitGame,
}

fn finish_save_and_restart(snapshot: (std::path::PathBuf, String)) {
    match super::save_and_restart_unlocked(Some(snapshot)) {
        Ok(()) => {
            let mut rt_guard = lock_runtime();
            if let Some(rt) = rt_guard.as_mut() {
                close_menu(rt);
            }
        }
        Err(err) => {
            let mut rt_guard = lock_runtime();
            if let Some(rt) = rt_guard.as_mut() {
                rt.menu.status_note = Some(err);
                if rt.menu.visible {
                    present_menu(rt);
                }
            }
        }
    }
}

/// Persists settings cleanly, closes the F1 overlay, and requests graceful title shutdown
/// (running suspend hooks, flushing game saves and PSO caches, then exiting cleanly).
fn finish_exit_game(snapshot: (std::path::PathBuf, String)) {
    {
        let mut rt_guard = lock_runtime();
        if let Some(rt) = rt_guard.as_mut() {
            close_menu(rt);
        }
    }
    let (ini_path, ini_contents) = snapshot;
    crate::modules::lifecycle::request_clean_exit(
        "exit game from F1 menu",
        Box::new(move || {
            if let Err(err) = write_ini_atomic(&ini_path, &ini_contents) {
                tracing::warn!(error = %err, path = %ini_path.display(), "exit game: failed to flush settings.ini");
            }
        }),
    );
}

/// Evaluates Space peek hold and F4 Exit Game rising-edge detection for raw held virtual keys.
/// Returns `true` when `F4` (`VK_F4`) cleanly requests game exit.
fn update_special_vks(rt: &mut SettingsRuntime, prev_vks: &[u8], down_vks: &[u8]) -> bool {
    let allow_peek =
        rt.menu.visible && rt.menu.rebind_capture.is_none() && rt.menu.dropdown.is_none();
    let want_peek = allow_peek && down_vks.contains(&VK_SPACE);
    if rt.menu.peeking != want_peek {
        rt.menu.peeking = want_peek;
        overlay::set_menu_peek(want_peek);
    }
    allow_peek && !want_peek && down_vks.contains(&VK_F4) && !prev_vks.contains(&VK_F4)
}

/// Polled keyboard + gamepad input handler (backwards-compatible wrapper with no raw VKs).
pub fn input(action_bits: u32, any_down: bool) -> bool {
    let synthesized_pad = if any_down { action_bits.max(1) } else { 0 };
    input_with_state(action_bits, synthesized_pad, &[])
}

/// Polled keyboard + gamepad handler passing raw virtual-key codes for live rebinding.
pub fn input_with_keys(action_bits: u32, any_down: bool, down_vks: &[u8]) -> bool {
    let synthesized_pad = if any_down && down_vks.is_empty() {
        action_bits.max(1)
    } else {
        0
    };
    input_with_state(action_bits, synthesized_pad, down_vks)
}

/// Main `gameinput` polling entry point carrying digital pad buttons (excluding analog
/// stick noise) and raw keyboard VKs for live `F1 -> Controls` rebinding. Returns `true`
/// whenever title input should remain suppressed.
pub fn input_with_state(action_bits: u32, digital_pad: u32, down_vks: &[u8]) -> bool {
    let mut pending_restart = None;
    let mut pending_exit = None;
    {
        let mut rt_guard = lock_runtime();
        let Some(rt) = rt_guard.as_mut() else {
            return false;
        };

        let prior_vks = rt.menu.prev_vks.clone();
        rt.menu.prev_pad_mask = digital_pad;
        rt.menu.prev_vks.clear();
        rt.menu.prev_vks.extend_from_slice(down_vks);

        // Active live key/mouse rebind capture intercepts all raw keys and mouse buttons.
        if rt.menu.visible
            && let Some(rb) = rt.menu.rebind_capture
        {
            rt.menu.held = action_bits;
            if let Some(mouse_vk) = mouse::take_rebind_mouse_vk() {
                commit_rebind_vk(rt, rb.action_idx, mouse_vk);
                present_menu(rt);
                return true;
            }
            if rb.await_release {
                if !rb.started_by_mouse && down_vks.is_empty() && action_bits == 0 {
                    if let Some(live_rb) = rt.menu.rebind_capture.as_mut() {
                        live_rb.await_release = false;
                    }
                    mouse::set_capturing_rebind(true, true);
                }
                return true;
            }
            if let Some(&vk) = down_vks.first() {
                if vk == VK_ESCAPE || vk == VK_F1 {
                    cancel_rebind(rt, true);
                    rt.menu.swallow_rebind_release = true;
                } else if vk == VK_DELETE {
                    clear_rebind(rt, rb.action_idx);
                } else {
                    commit_rebind_vk(rt, rb.action_idx, vk);
                }
                present_menu(rt);
            }
            return true;
        }

        if rt.menu.swallow_rebind_release {
            rt.menu.held = action_bits;
            if !down_vks.is_empty() || action_bits != 0 {
                return true;
            }
            rt.menu.swallow_rebind_release = false;
        }

        let newly_pressed = action_bits & !rt.menu.held;
        rt.menu.held = action_bits;
        if (newly_pressed & TOGGLE) != 0 {
            if rt.menu.visible {
                close_menu(rt);
            } else {
                open_menu(rt);
            }
            return true;
        }
        if !rt.menu.visible {
            let poll_now = Instant::now();
            let (suppress, timed_out) = step_post_close_guard(
                &mut rt.menu.close_guard,
                action_bits,
                digital_pad,
                down_vks,
                poll_now,
            );
            if timed_out {
                tracing::debug!("settings menu post-close suppression hit 2s safety cap");
            }
            return suppress;
        }

        if update_special_vks(rt, &prior_vks, down_vks) {
            pending_exit = Some(super::restart_snapshot(rt));
        } else if !rt.menu.peeking {
            let now = Instant::now();
            let mut effective_actions = newly_pressed;
            let newly_nav = newly_pressed & NAV_DIR_MASK;
            if newly_nav != 0 {
                let lowest_bit = newly_nav & newly_nav.wrapping_neg();
                rt.menu.nav_repeat = Some((lowest_bit, now + KEY_REPEAT_INITIAL));
            } else if let Some((dir_bit, next_tick)) = rt.menu.nav_repeat {
                if (action_bits & dir_bit) == 0 {
                    rt.menu.nav_repeat = None;
                } else if now >= next_tick {
                    effective_actions |= dir_bit;
                    rt.menu.nav_repeat = Some((dir_bit, now + KEY_REPEAT_INTERVAL));
                }
            }

            if effective_actions != 0 {
                if handle_menu_actions(rt, effective_actions) {
                    pending_restart = Some(super::restart_snapshot(rt));
                } else if rt.menu.visible {
                    present_menu(rt);
                }
            }
        }
    }
    if let Some(snapshot) = pending_exit {
        finish_exit_game(snapshot);
    } else if let Some(snapshot) = pending_restart {
        finish_save_and_restart(snapshot);
    }
    true
}

/// Mouse pointer move in logical modal coordinates `(lx, ly)`.
pub fn on_mouse_move(lx: i32, ly: i32) {
    let mut rt_guard = lock_runtime();
    let Some(rt) = rt_guard.as_mut() else {
        return;
    };
    if !rt.menu.visible || rt.menu.peeking || rt.menu.rebind_capture.is_some() {
        return;
    }
    if apply_mouse_move(rt, lx, ly) && rt.menu.visible {
        present_menu(rt);
    }
}

/// Mouse left-button press in logical modal coordinates `(lx, ly)`.
pub fn on_mouse_down(lx: i32, ly: i32) {
    let mut pending_restart = None;
    let mut pending_exit = None;
    {
        let mut rt_guard = lock_runtime();
        let Some(rt) = rt_guard.as_mut() else {
            return;
        };
        if !rt.menu.visible || rt.menu.peeking {
            return;
        }
        match apply_mouse_down_action(rt, lx, ly) {
            MouseDownAction::Unchanged => {}
            MouseDownAction::Redraw => {
                if rt.menu.visible {
                    present_menu(rt);
                }
            }
            MouseDownAction::SaveAndRestart => {
                pending_restart = Some(super::restart_snapshot(rt));
            }
            MouseDownAction::ExitGame => {
                pending_exit = Some(super::restart_snapshot(rt));
            }
        }
    }
    if let Some(snapshot) = pending_exit {
        finish_exit_game(snapshot);
    } else if let Some(snapshot) = pending_restart {
        finish_save_and_restart(snapshot);
    }
}

/// Mouse left-button release.
pub fn on_mouse_up() {
    let mut rt_guard = lock_runtime();
    let Some(rt) = rt_guard.as_mut() else {
        return;
    };
    rt.menu.scrollbar_grab = None;
    if let Some(rb) = rt.menu.rebind_capture.as_mut()
        && rb.await_release
    {
        rb.await_release = false;
        mouse::set_capturing_rebind(true, true);
    }
}

/// Mouse right-button press: dismisses an open dropdown (or cancels rebind) cleanly without closing the menu.
pub fn on_right_click() {
    let mut rt_guard = lock_runtime();
    let Some(rt) = rt_guard.as_mut() else {
        return;
    };
    if !rt.menu.visible {
        return;
    }
    if rt.menu.rebind_capture.is_some() {
        cancel_rebind(rt, true);
        present_menu(rt);
    } else if rt.menu.dropdown.take().is_some() {
        present_menu(rt);
    }
}

/// Mouse wheel scroll in logical modal coordinates `(lx, ly)` with Win32 wheel `delta` (`+120` = up).
pub fn on_mouse_wheel(lx: i32, ly: i32, delta: i16) {
    let mut rt_guard = lock_runtime();
    let Some(rt) = rt_guard.as_mut() else {
        return;
    };
    if !rt.menu.visible || delta == 0 || rt.menu.rebind_capture.is_some() {
        return;
    }
    if apply_mouse_wheel(rt, lx, ly, delta) && rt.menu.visible {
        present_menu(rt);
    }
}

fn scroll_list(s: &mut SettingsRuntime, top: usize) -> bool {
    let tab = s.menu.tab;
    let total = tab_row_count(s, tab);
    let next_top = top.min(total.saturating_sub(VISIBLE_ROWS));
    if s.menu.top[tab] == next_top {
        return false;
    }
    s.menu.top[tab] = next_top;
    // Confirm must always activate a visible row after switching input devices.
    s.menu.cursor[tab] = s.menu.cursor[tab].clamp(next_top, next_top + VISIBLE_ROWS - 1);
    s.menu.dropdown = None;
    true
}

fn scroll_from_track_y(s: &mut SettingsRuntime, travel: i32, rel_y: i32) -> bool {
    let max_scroll = tab_row_count(s, s.menu.tab).saturating_sub(VISIBLE_ROWS);
    let ratio = ((rel_y - s.menu.scrollbar_grab.unwrap_or_default()) as f32 / travel.max(1) as f32)
        .clamp(0.0, 1.0);
    scroll_list(s, (ratio * max_scroll as f32).round() as usize)
}

fn dropdown_item_count(rt: &SettingsRuntime, dd_target: DropdownTarget) -> usize {
    match dd_target {
        DropdownTarget::Setting(opt_idx) => {
            let opt = &rt.slots[opt_idx];
            let limit = if opt.spec.target == Target::FrameGeneration {
                xess_fg_limit(rt)
            } else {
                None
            };
            visible_choices(opt, &rt.menu, limit).len() + first_choice(opt.spec)
        }
        DropdownTarget::Control(row) => control_dropdown_items(row).len(),
    }
}

fn apply_mouse_move(s: &mut SettingsRuntime, lx: i32, ly: i32) -> bool {
    let view = build_view(s);
    let layout = compute_layout(&view);

    if s.menu.scrollbar_grab.is_some()
        && let (Some(track), Some(thumb)) = (layout.scrollbar_track, layout.scrollbar_thumb)
    {
        CURSOR_HAND.store(true, Ordering::Relaxed);
        return scroll_from_track_y(s, track.h - thumb.h, ly - track.y);
    }

    let hit = layout.hit_test(lx, ly);
    CURSOR_HAND.store(layout.is_interactive(lx, ly), Ordering::Relaxed);

    let mut changed = false;

    if let Some(dd) = s.menu.dropdown.as_mut() {
        if let MenuHit::DropdownItem(idx) = hit
            && dd.highlighted != idx
        {
            dd.highlighted = idx;
            changed = true;
        }
        return changed;
    }

    let next_mode = hit == MenuHit::ViewModeToggle;
    let next_close = hit == MenuHit::HeaderClose;
    let next_reset = hit == MenuHit::ResetTab;
    let next_export = hit == MenuHit::ExportPreset;
    let next_restart = hit == MenuHit::SaveAndRestart;
    let next_exit = hit == MenuHit::ExitGame;
    let next_fclose = hit == MenuHit::FooterClose;
    let next_tab = match hit {
        MenuHit::Tab(i) => Some(i),
        _ => None,
    };
    let next_slot = match hit {
        MenuHit::Row(slot) | MenuHit::RowControl(slot) => Some(slot),
        _ => None,
    };

    if s.menu.view_mode_hovered != next_mode {
        s.menu.view_mode_hovered = next_mode;
        changed = true;
    }
    if s.menu.close_hovered != next_close {
        s.menu.close_hovered = next_close;
        changed = true;
    }
    if s.menu.reset_hovered != next_reset {
        s.menu.reset_hovered = next_reset;
        changed = true;
    }
    if s.menu.export_hovered != next_export {
        s.menu.export_hovered = next_export;
        changed = true;
    }
    if s.menu.restart_hovered != next_restart {
        s.menu.restart_hovered = next_restart;
        changed = true;
    }
    if s.menu.exit_hovered != next_exit {
        s.menu.exit_hovered = next_exit;
        changed = true;
    }
    if s.menu.footer_close_hovered != next_fclose {
        s.menu.footer_close_hovered = next_fclose;
        changed = true;
    }
    if s.menu.hovered_tab != next_tab {
        s.menu.hovered_tab = next_tab;
        changed = true;
    }
    if s.menu.hovered_slot != next_slot {
        s.menu.hovered_slot = next_slot;
        changed = true;
    }
    changed
}

#[cfg(test)]
fn apply_mouse_down(s: &mut SettingsRuntime, lx: i32, ly: i32) -> bool {
    !matches!(
        apply_mouse_down_action(s, lx, ly),
        MouseDownAction::Unchanged
    )
}

fn apply_mouse_down_action(s: &mut SettingsRuntime, lx: i32, ly: i32) -> MouseDownAction {
    if s.menu.rebind_capture.is_some() {
        cancel_rebind(s, true);
        return MouseDownAction::Redraw;
    }

    let view = build_view(s);
    let layout = compute_layout(&view);
    let hit_target = layout.hit_test(lx, ly);

    // Clicking while a floating dropdown is open either selects an item or dismisses the popup.
    if let Some(dd) = s.menu.dropdown {
        return match hit_target {
            MenuHit::DropdownItem(idx) => {
                s.menu.dropdown = None;
                s.menu.status_note = None;
                match dd.target {
                    DropdownTarget::Setting(opt_idx) => {
                        select_dropdown_item(s, opt_idx, idx);
                    }
                    DropdownTarget::Control(row) => apply_control_choice(s, row, idx),
                }
                MouseDownAction::Redraw
            }
            MenuHit::DropdownBackground => MouseDownAction::Unchanged,
            _ => {
                s.menu.dropdown = None;
                MouseDownAction::Redraw
            }
        };
    }

    s.menu.status_note = None;
    match hit_target {
        MenuHit::ViewModeToggle => {
            toggle_view_mode(s);
            MouseDownAction::Redraw
        }
        MenuHit::HeaderClose | MenuHit::FooterClose => {
            close_menu(s);
            MouseDownAction::Unchanged
        }
        MenuHit::Tab(i) => {
            if i < TABS_COUNT && s.menu.tab != i {
                s.menu.tab = i;
                s.menu.hovered_slot = None;
                s.menu.dropdown = None;
                cancel_rebind(s, false);
                return MouseDownAction::Redraw;
            }
            MouseDownAction::Unchanged
        }
        MenuHit::ResetTab => {
            reset_active_tab(s);
            MouseDownAction::Redraw
        }
        MenuHit::ExportPreset => {
            trigger_export_preset(s);
            MouseDownAction::Redraw
        }
        MenuHit::SaveAndRestart => MouseDownAction::SaveAndRestart,
        MenuHit::ExitGame => MouseDownAction::ExitGame,
        MenuHit::ScrollbarTrack(rel_y) => {
            if let (Some(track), Some(thumb)) = (layout.scrollbar_track, layout.scrollbar_thumb) {
                s.menu.scrollbar_grab = Some(if (thumb.y..thumb.bottom()).contains(&ly) {
                    ly - thumb.y
                } else {
                    thumb.h / 2
                });
                if scroll_from_track_y(s, track.h - thumb.h, rel_y) {
                    MouseDownAction::Redraw
                } else {
                    MouseDownAction::Unchanged
                }
            } else {
                MouseDownAction::Unchanged
            }
        }
        MenuHit::Row(slot) | MenuHit::RowControl(slot) => {
            let tab = s.menu.tab;
            let idx = view.scroll_offset + slot;
            s.menu.hovered_slot = Some(slot);
            if tab == TAB_CONTROLS {
                let Some(&row) = control_rows(s.menu.view_mode).get(idx) else {
                    return MouseDownAction::Unchanged;
                };
                s.menu.cursor[tab] = idx;
                activate_control(s, row, slot, true);
                return MouseDownAction::Redraw;
            }
            let list = on_tab(s, tab);
            let Some(&opt_idx) = list.get(idx) else {
                return MouseDownAction::Unchanged;
            };
            s.menu.cursor[tab] = idx;
            activate_option(s, opt_idx, slot);
            MouseDownAction::Redraw
        }
        MenuHit::DropdownItem(_)
        | MenuHit::DropdownBackground
        | MenuHit::ModalBody
        | MenuHit::Outside => MouseDownAction::Unchanged,
    }
}

fn apply_mouse_wheel(s: &mut SettingsRuntime, _lx: i32, _ly: i32, delta: i16) -> bool {
    let up = delta > 0;
    if let Some(dd) = s.menu.dropdown {
        let total = dropdown_item_count(s, dd.target);
        let max_scroll = total.saturating_sub(MAX_DROPDOWN_VISIBLE);
        if max_scroll == 0 {
            return false;
        }
        let step = if total > 16 { 2 } else { 1 };
        let next = if up {
            dd.scroll_offset.saturating_sub(step)
        } else {
            (dd.scroll_offset + step).min(max_scroll)
        };
        let scrolled = next != dd.scroll_offset;
        if scrolled {
            let mut updated = dd;
            updated.scroll_offset = next;
            if updated.highlighted < next {
                updated.highlighted = next;
            } else if updated.highlighted >= next + MAX_DROPDOWN_VISIBLE {
                updated.highlighted = next + MAX_DROPDOWN_VISIBLE - 1;
            }
            s.menu.dropdown = Some(updated);
        }
        return scrolled;
    }

    let tab = s.menu.tab;
    let total = tab_row_count(s, tab);
    let max_scroll = total.saturating_sub(VISIBLE_ROWS);
    if max_scroll == 0 {
        return false;
    }
    let next = if up {
        s.menu.top[tab].saturating_sub(2)
    } else {
        (s.menu.top[tab] + 2).min(max_scroll)
    };
    scroll_list(s, next)
}

fn activate_option(s: &mut SettingsRuntime, opt_idx: usize, row_slot: usize) {
    if is_toggle_setting(s.slots[opt_idx].spec) {
        let now_on = toggle_is_on(&s.slots[opt_idx]);
        let next_choice = usize::from(!now_on); // 0 = off, 1 = on
        commit_setting_change(s, opt_idx, Some(next_choice));
        return;
    }
    let sel = selected_dropdown_index(&s.slots[opt_idx], &s.menu);
    let total = dropdown_item_count(s, DropdownTarget::Setting(opt_idx));
    // A hidden request has no checkmark. Focus Default for explicit recovery.
    let sel = if sel < total { sel } else { 0 };
    let max_scroll = total.saturating_sub(MAX_DROPDOWN_VISIBLE);
    let scroll_offset = sel.saturating_sub(MAX_DROPDOWN_VISIBLE / 2).min(max_scroll);
    s.menu.dropdown = Some(OpenDropdown {
        target: DropdownTarget::Setting(opt_idx),
        row_slot,
        highlighted: sel,
        scroll_offset,
    });
}

fn activate_control(
    s: &mut SettingsRuntime,
    row: ControlsEntry,
    row_slot: usize,
    started_by_mouse: bool,
) {
    if control_is_toggle(row) {
        toggle_control(s, row);
        return;
    }
    if let ControlsEntry::Bind(ctrl_idx) = row {
        start_rebind(s, ctrl_idx, started_by_mouse);
        return;
    }
    let items = control_dropdown_items(row);
    if items.is_empty() {
        return;
    }
    let sel = control_selected_index(row).min(items.len() - 1);
    let max_scroll = items.len().saturating_sub(MAX_DROPDOWN_VISIBLE);
    let scroll_offset = sel.saturating_sub(MAX_DROPDOWN_VISIBLE / 2).min(max_scroll);
    s.menu.dropdown = Some(OpenDropdown {
        target: DropdownTarget::Control(row),
        row_slot,
        highlighted: sel,
        scroll_offset,
    });
}

fn reset_active_tab(s: &mut SettingsRuntime) {
    let tab = s.menu.tab;
    s.menu.dropdown = None;
    cancel_rebind(s, false);
    if tab == TAB_CONTROLS {
        let prev_prompts = mouse::prompt_preference();
        match mouse::reset_defaults() {
            Ok(_) => {
                if prev_prompts != PromptPreference::Auto && !button_prompts_are_live(s) {
                    s.menu.restart_needed = true;
                    s.menu.status_note =
                        Some(pegasus_core::i18n::text("menu.note.saved_restart").to_owned());
                } else {
                    s.menu.status_note =
                        Some(pegasus_core::i18n::text("controls.note.reset").to_owned());
                }
            }
            Err(err) => s.menu.status_note = Some(err),
        }
        return;
    }
    // Preserve the original registry order for coupled settings and INI writes.
    let mut list = on_tab(s, tab).to_vec();
    list.sort_unstable();
    let mut reset_count = 0usize;
    for opt_idx in list {
        if s.slots[opt_idx].env_override.is_some()
            || s.slots[opt_idx].saved.is_some()
            || (s.slots[opt_idx].spec.target == Target::MenuTransparency
                && overlay::menu_transparency() != overlay::DEFAULT_TRANSPARENCY)
            || (s.slots[opt_idx].spec.target == Target::HudTransparency
                && overlay::hud_transparency() != overlay::DEFAULT_TRANSPARENCY)
            || (s.slots[opt_idx].spec.target == Target::PerfOverlay
                && pegasus_gpu::overlay::perf::is_shown())
            || (s.slots[opt_idx].spec.target == Target::OverlayStyle
                && pegasus_gpu::overlay::perf::style()
                    != pegasus_gpu::overlay::perf::OverlayStyle::Extended)
        {
            commit_setting_change(s, opt_idx, None);
            reset_count += 1;
        }
    }
    if reset_count > 0 && !s.menu.restart_needed {
        s.menu.status_note = Some(format!("Reset {reset_count} option(s) to default."));
    }
}

fn handle_menu_actions(rt: &mut SettingsRuntime, action_bits: u32) -> bool {
    let cur_tab = rt.menu.tab;
    let total = tab_row_count(rt, cur_tab);
    if total == 0 {
        return false;
    }
    let row_idx = rt.menu.cursor[cur_tab].min(total - 1);
    rt.menu.hovered_slot = None;
    rt.menu.hovered_tab = None;
    rt.menu.scrollbar_grab = None;
    rt.menu.status_note = None;

    if let Some(mut dd) = rt.menu.dropdown {
        let dd_total = dropdown_item_count(rt, dd.target).max(1);
        if (action_bits & (UP | LEFT)) != 0 {
            dd.highlighted = (dd.highlighted + dd_total - 1) % dd_total;
        } else if (action_bits & (DOWN | RIGHT)) != 0 {
            dd.highlighted = (dd.highlighted + 1) % dd_total;
        } else if (action_bits & CONFIRM) != 0 {
            rt.menu.dropdown = None;
            match dd.target {
                DropdownTarget::Setting(opt_idx) => {
                    select_dropdown_item(rt, opt_idx, dd.highlighted);
                }
                DropdownTarget::Control(row) => apply_control_choice(rt, row, dd.highlighted),
            }
            return false;
        } else if (action_bits & BACK) != 0 {
            rt.menu.dropdown = None;
            return false;
        }
        if dd.highlighted < dd.scroll_offset {
            dd.scroll_offset = dd.highlighted;
        } else if dd.highlighted >= dd.scroll_offset + MAX_DROPDOWN_VISIBLE {
            dd.scroll_offset = dd.highlighted + 1 - MAX_DROPDOWN_VISIBLE;
        }
        rt.menu.dropdown = Some(dd);
        return false;
    }

    if (action_bits & UP) != 0 {
        rt.menu.cursor[cur_tab] = (row_idx + total - 1) % total;
    } else if (action_bits & DOWN) != 0 {
        rt.menu.cursor[cur_tab] = (row_idx + 1) % total;
    } else if (action_bits & (LEFT | PREV_PAGE)) != 0 {
        rt.menu.tab = (cur_tab + TABS_COUNT - 1) % TABS_COUNT;
        rt.menu.hovered_slot = None;
    } else if (action_bits & (RIGHT | NEXT_PAGE)) != 0 {
        rt.menu.tab = (cur_tab + 1) % TABS_COUNT;
        rt.menu.hovered_slot = None;
    } else if (action_bits & CONFIRM) != 0 {
        let slot = row_idx
            .saturating_sub(rt.menu.top[cur_tab])
            .min(VISIBLE_ROWS - 1);
        if cur_tab == TAB_CONTROLS {
            if let Some(&row) = control_rows(rt.menu.view_mode).get(row_idx) {
                activate_control(rt, row, slot, false);
            }
        } else {
            let list = on_tab(rt, cur_tab);
            if let Some(&opt_idx) = list.get(row_idx) {
                activate_option(rt, opt_idx, slot);
            }
        }
    } else if (action_bits & RESTART) != 0 {
        return true;
    } else if (action_bits & BACK) != 0 {
        close_menu(rt);
        return false;
    }

    let next_tab = rt.menu.tab;
    let cursor_row = rt.menu.cursor[next_tab];
    let scroll_top = &mut rt.menu.top[next_tab];
    if cursor_row < *scroll_top {
        *scroll_top = cursor_row;
    } else if cursor_row >= *scroll_top + VISIBLE_ROWS {
        *scroll_top = cursor_row + 1 - VISIBLE_ROWS;
    }
    false
}

fn commit_setting_change(rt: &mut SettingsRuntime, slot_idx: usize, new_pick: ChoicePick) {
    // Reject stale mouse or keyboard indices before discarding an override.
    if new_pick.is_some_and(|i| {
        i >= dropdown_item_count(rt, DropdownTarget::Setting(slot_idx))
            - first_choice(rt.slots[slot_idx].spec)
    }) {
        return;
    }
    let slot = &mut rt.slots[slot_idx];
    let previous_env = slot.env_override.take();
    let live_override = matches!(
        slot.spec.target,
        Target::PerfOverlay
            | Target::OverlayStyle
            | Target::MenuTransparency
            | Target::HudTransparency
    );
    if previous_env.is_none()
        && slot.saved == new_pick
        && !live_override
        && visible_pick(slot, &rt.menu) == new_pick
    {
        return;
    }
    let prev_label = slot.log_label(slot.saved);
    let spec = slot.spec;
    if spec.target == Target::ConsoleProfile {
        rt.menu.profile_edited = true;
    }
    // Keep the prior request and its override if saving fails, before offering restart.
    let prior_selection = matches!(
        spec.target,
        Target::Upscaler
            | Target::FrameGenerator
            | Target::OutputSize { .. }
            | Target::MenuTransparency
            | Target::HudTransparency
            | Target::GameplayViewWidth
            | Target::HudSafeframe
    )
    .then(|| (slot.saved, rt.doc.clone()));
    slot.saved = new_pick;
    let ini_val = match new_pick {
        Some(idx) => spec.choices[idx].text,
        None if matches!(
            spec.target,
            Target::MenuTransparency | Target::HudTransparency
        ) =>
        {
            "50"
        }
        None => "default",
    };
    rt.doc.upsert(spec.key, ini_val, spec.page);

    // Changing Upscaler quality while Render resolution had a fixed size automatically resets
    // Render resolution back to Auto (Upscaler) and persists so scaling takes effect immediately.
    if spec.target == Target::UpscalerScale
        && new_pick.is_some()
        && let Some(rr) = rt
            .slots
            .iter_mut()
            .find(|item| item.spec.target == Target::RenderResolution)
    {
        let had_fixed =
            rr.env_override.is_some() || rr.saved.is_some_and(|i| rr.spec.choices[i].value != 0.0);
        if had_fixed {
            rr.env_override = None;
            rr.saved = Some(0);
            rr.active = Some(0);
            rt.doc.upsert(rr.spec.key, "auto", rr.spec.page);
            apply_layer_target(Target::RenderResolution, Some(0.0));
        }
    }

    let write_outcome = match write_ini_atomic(&rt.path, &rt.doc.to_ini_string()) {
        Ok(()) => format!("saved {}", rt.path.display()),
        Err(err) => {
            if let Some((prior_pick, doc)) = prior_selection {
                rt.doc = doc;
                rt.slots[slot_idx].saved = prior_pick;
                rt.slots[slot_idx].env_override = previous_env;
                rt.menu.status_note = Some(format!("settings.ini — {err}"));
                return;
            }
            format!("save failed {} ({err})", rt.path.display())
        }
    };
    let sharpen_live = rt.sharpen_mirror_addr.is_some();
    let slot = &mut rt.slots[slot_idx];
    let timing = slot.effective_when(rt.live_hooks, sharpen_live);
    let timing_desc = match timing {
        when @ (When::Now | When::Reset) if !spec.target.writes_title_block() => {
            slot.active = new_pick;
            if matches!(
                spec.target,
                Target::FrameGeneration | Target::FrameGenerationEnabled
            ) {
                super::sync_frame_generation(&rt.slots);
            } else {
                let val = match (spec.target, new_pick) {
                    (Target::PerfOverlay, None) => Some(0.0),
                    (Target::OverlayStyle, None) => Some(2.0),
                    (_, pick) => pick.map(|i| spec.choices[i].value),
                };
                apply_layer_target(spec.target, val);
            }
            if when == When::Now {
                String::from("applied immediately by layer")
            } else {
                String::from("applied on next layer-requested frame reset")
            }
        }
        when @ (When::Now | When::Reset) => {
            slot.pending_edit = Some(new_pick);
            PENDING_PUSH.store(true, Ordering::Release);
            if when == When::Now {
                String::from("queued for live engine apply")
            } else {
                String::from("queued for engine frame reset")
            }
        }
        When::Start(why) => {
            if spec.target == Target::Upscaler && !slot.pending_upscaler() {
                rt.menu.status_note = None;
                String::from("kept current upscaler request")
            } else {
                // Derive SR restart state from its picks so reverting it cancels
                // only this pending change and preserves other restart reasons.
                if spec.target != Target::Upscaler {
                    rt.menu.restart_needed = true;
                }
                rt.menu.status_note =
                    Some(pegasus_core::i18n::text("menu.note.saved_restart").to_owned());
                format!("pending restart ({why})")
            }
        }
    };
    let next_label = rt.slots[slot_idx].log_label(new_pick);
    println!(
        "settings       edit {} ({prev_label} -> {next_label}), {timing_desc}; {write_outcome}",
        spec.key
    );
}

fn setting_label(def: &Setting) -> &str {
    let i18n_key = format!("setting.{}.label", def.key);
    pegasus_core::i18n::lookup(&i18n_key).unwrap_or(def.label)
}

fn setting_about(def: &Setting) -> &str {
    let i18n_key = format!("setting.{}.about", def.key);
    pegasus_core::i18n::lookup(&i18n_key).unwrap_or(def.about)
}

fn live_display_text(opt: &SettingSlot, menu: &MenuState) -> String {
    if opt.requests_xess() && menu.xess.missing(opt.spec.target).is_some() {
        return format!("{} (!)", pegasus_core::i18n::text("menu.choice.xess"));
    }
    if let Some((_, v)) = opt.env_override {
        return opt.display_number(v);
    }
    match opt.spec.target {
        Target::MenuTransparency => {
            let live = overlay::menu_transparency();
            if opt.saved.is_none() && live == overlay::DEFAULT_TRANSPARENCY {
                opt.display_text(None)
            } else {
                format!("{live}%")
            }
        }
        Target::HudTransparency => {
            let live = overlay::hud_transparency();
            if opt.saved.is_none() && live == overlay::DEFAULT_TRANSPARENCY {
                opt.display_text(None)
            } else {
                format!("{live}%")
            }
        }
        Target::PerfOverlay => {
            let live = pegasus_gpu::overlay::perf::is_shown();
            super::display_choice(Target::PerfOverlay, if live { "on" } else { "off" })
        }
        Target::OverlayStyle => {
            use pegasus_gpu::overlay::perf::OverlayStyle;
            let live = pegasus_gpu::overlay::perf::style();
            let wanted_style = opt.saved.map_or(OverlayStyle::Extended, |i| {
                OverlayStyle::from_u8(opt.spec.choices[i].value as u8)
            });
            if live == wanted_style {
                opt.display_text(opt.saved)
            } else {
                super::display_choice(Target::OverlayStyle, live.as_str())
            }
        }
        _ => opt.display_text(visible_pick(opt, menu)),
    }
}

fn tab_name(tab: usize) -> &'static str {
    match tab {
        0 => pegasus_core::i18n::text("menu.tab.display"),
        1 => pegasus_core::i18n::text("menu.tab.overlay"),
        2 => pegasus_core::i18n::text("menu.tab.graphics"),
        3 => pegasus_core::i18n::text("menu.tab.advanced"),
        _ => pegasus_core::i18n::text("menu.tab.controls"),
    }
}

fn badge_for(opt: &SettingSlot, live: bool, sharpen_live: bool) -> (BadgeKind, String) {
    match opt.effective_when(live, sharpen_live) {
        When::Now => (
            BadgeKind::Live,
            pegasus_core::i18n::text("menu.badge.live").to_owned(),
        ),
        When::Reset => (
            BadgeKind::ResetsFrame,
            pegasus_core::i18n::text("menu.badge.resets_frame").to_owned(),
        ),
        When::Start(_) => (
            BadgeKind::Restart,
            pegasus_core::i18n::text("menu.badge.restart").to_owned(),
        ),
    }
}

fn present_menu(rt: &SettingsRuntime) {
    overlay::show_menu(build_view(rt));
}

fn build_controls_view(s: &SettingsRuntime, tabs: Vec<String>) -> MenuView {
    let tab = TAB_CONTROLS;
    let controls = control_rows(s.menu.view_mode);
    let total_rows = controls.len();
    let top = s.menu.top[tab].min(total_rows.saturating_sub(VISIBLE_ROWS));
    let cursor = s.menu.cursor[tab].min(total_rows.saturating_sub(1));
    let live_badge = pegasus_core::i18n::text("menu.badge.live").to_owned();
    let restart_badge = pegasus_core::i18n::text("menu.badge.restart").to_owned();
    let bind_badge = pegasus_core::i18n::text("menu.badge.bind").to_owned();
    let on_label = pegasus_core::i18n::text("menu.choice.on").to_owned();
    let off_label = pegasus_core::i18n::text("menu.choice.off").to_owned();
    let unbound_label = pegasus_core::i18n::text("controls.choice.unbound").to_owned();
    let waiting_label = pegasus_core::i18n::text("controls.rebind.waiting").to_owned();

    let prompts_live = button_prompts_are_live(s);
    let mut rows = Vec::with_capacity(VISIBLE_ROWS);
    for (slot, &row) in controls.iter().skip(top).take(VISIBLE_ROWS).enumerate() {
        let focused = top + slot == cursor;
        let hovered = s.menu.hovered_slot == Some(slot);
        let (badge, badge_text, control) = match row {
            ControlsEntry::Bind(ctrl_idx) => {
                let capturing = s
                    .menu
                    .rebind_capture
                    .is_some_and(|rb| rb.action_idx == ctrl_idx);
                let raw_bind = mouse::format_binding(mouse::CONTROLS[ctrl_idx].key);
                let is_unbound = raw_bind == "(unbound)";
                let display = if capturing {
                    waiting_label.clone()
                } else if is_unbound {
                    unbound_label.clone()
                } else {
                    raw_bind
                };
                (
                    BadgeKind::Bind,
                    bind_badge.clone(),
                    ControlKind::Keybind {
                        value: display,
                        capturing,
                        unbound: is_unbound,
                    },
                )
            }
            _ if control_is_toggle(row) => {
                let on = control_toggle_on(row);
                (
                    BadgeKind::Live,
                    live_badge.clone(),
                    ControlKind::Toggle {
                        on,
                        label: if on {
                            on_label.clone()
                        } else {
                            off_label.clone()
                        },
                    },
                )
            }
            _ => {
                let dd_open = s
                    .menu
                    .dropdown
                    .is_some_and(|dd| dd.target == DropdownTarget::Control(row));
                let (badge_kind, badge_lbl) =
                    if row == ControlsEntry::ButtonPrompts && !prompts_live {
                        (BadgeKind::Restart, restart_badge.clone())
                    } else {
                        (BadgeKind::Live, live_badge.clone())
                    };
                (
                    badge_kind,
                    badge_lbl,
                    ControlKind::Dropdown {
                        value: control_display_value(row),
                        open: dd_open,
                    },
                )
            }
        };
        rows.push(MenuRowView {
            label: control_label(row),
            badge,
            badge_text,
            control,
            focused,
            hovered,
        });
    }

    let dropdown = s.menu.dropdown.and_then(|dd| match dd.target {
        DropdownTarget::Control(row) => Some(DropdownPopupView {
            row_slot: dd.row_slot,
            items: control_dropdown_items(row),
            selected_index: control_selected_index(row),
            highlighted_index: dd.highlighted,
            scroll_offset: dd.scroll_offset,
        }),
        DropdownTarget::Setting(_) => None,
    });

    let inspected = s
        .menu
        .hovered_slot
        .and_then(|slot| controls.get(top + slot))
        .or_else(|| controls.get(cursor))
        .copied();
    let footer_description = inspected.map_or_else(String::new, control_about);
    let is_restart_row = inspected == Some(ControlsEntry::ButtonPrompts) && !prompts_live;
    let footer_effect = if is_restart_row {
        pegasus_core::i18n::format(
            "menu.effect.start",
            &[&pegasus_core::i18n::text(
                "controls.start_reason.button_prompts",
            )],
        )
    } else {
        pegasus_core::i18n::text("menu.effect.now").to_owned()
    };
    let mut status = inspected.and_then(control_status);
    let mut status_amber = false;

    let saved_restart_note = pegasus_core::i18n::text("menu.note.saved_restart");
    if let Some(note) = &s.menu.status_note {
        status = Some(note.clone());
        status_amber = s.menu.rebind_capture.is_some()
            || *note == pegasus_core::i18n::text("controls.note.hooks_restart")
            || (restart_needed(s) && *note == saved_restart_note);
    }

    let footer_hint = if s.menu.rebind_capture.is_some() {
        pegasus_core::i18n::text("menu.hints.rebind").to_owned()
    } else if s.menu.dropdown.is_some() {
        pegasus_core::i18n::text("menu.hints.edit").to_owned()
    } else {
        pegasus_core::i18n::text("menu.hints.browse").to_owned()
    };

    MenuView {
        title: "PegasusVI".to_owned(),
        subtitle: pegasus_core::i18n::text("menu.title").to_owned(),
        version_badge: format!("v{}", pegasus_core::VERSION),
        tabs,
        active_tab: tab,
        hovered_tab: s.menu.hovered_tab,
        view_mode_label: s.menu.view_mode.label().to_owned(),
        view_mode_simple: s.menu.view_mode == MenuViewMode::Simple,
        view_mode_hovered: s.menu.view_mode_hovered,
        close_hovered: s.menu.close_hovered,
        rows,
        scroll_offset: top,
        total_rows,
        dropdown,
        restart_banner: restart_banner_text(s),
        footer_description,
        footer_effect,
        footer_effect_is_live: !is_restart_row,
        footer_status: status,
        footer_status_amber: status_amber,
        footer_hint,
        reset_label: pegasus_core::i18n::text("menu.btn.reset_tab").to_owned(),
        export_label: pegasus_core::i18n::text("menu.btn.export_preset").to_owned(),
        restart_label: pegasus_core::i18n::text("menu.btn.save_restart").to_owned(),
        exit_label: pegasus_core::i18n::text("menu.btn.exit_game").to_owned(),
        close_label: pegasus_core::i18n::text("menu.btn.close").to_owned(),
        reset_hovered: s.menu.reset_hovered,
        export_hovered: s.menu.export_hovered,
        restart_hovered: s.menu.restart_hovered,
        exit_hovered: s.menu.exit_hovered,
        footer_close_hovered: s.menu.footer_close_hovered,
        restart_needed: restart_needed(s),
    }
}

fn build_view(s: &SettingsRuntime) -> MenuView {
    let tab = s.menu.tab.min(TABS_COUNT - 1);
    let tabs: Vec<String> = (0..TABS_COUNT).map(|i| tab_name(i).to_owned()).collect();
    if tab == TAB_CONTROLS {
        return build_controls_view(s, tabs);
    }

    let fg_limit = xess_fg_limit(s);
    let xess_sr = s
        .slots
        .iter()
        .any(|slot| slot.spec.target == Target::Upscaler && slot.requests_xess());
    let list = on_tab(s, tab);
    let total_rows = list.len();
    let top = s.menu.top[tab].min(total_rows.saturating_sub(VISIBLE_ROWS));
    let cursor = s.menu.cursor[tab].min(total_rows.saturating_sub(1));

    let mut rows = Vec::with_capacity(VISIBLE_ROWS);

    for slot in 0..VISIBLE_ROWS {
        let Some(&opt_idx) = list.get(top + slot) else {
            break;
        };
        let opt = &s.slots[opt_idx];
        let focused = top + slot == cursor;
        let hovered = s.menu.hovered_slot == Some(slot);
        let (badge, badge_text) = badge_for(opt, s.live_hooks, s.sharpen_mirror_addr.is_some());
        let dd_open = s
            .menu
            .dropdown
            .is_some_and(|dd| dd.target == DropdownTarget::Setting(opt_idx));

        let control = if is_toggle_setting(opt.spec) {
            let on = toggle_is_on(opt);
            let label = super::display_choice(opt.spec.target, if on { "on" } else { "off" });
            ControlKind::Toggle { on, label }
        } else {
            let mut value = quality_label(opt, xess_sr, live_display_text(opt, &s.menu));
            if opt.spec.target == Target::FrameGeneration
                && let Some(limit) = fg_limit
            {
                let selected = selected_dropdown_index(opt, &s.menu);
                if selected != 0 {
                    // Keep the request visible. Provider status and F2 report actual output.
                    let source = if opt.env_override.is_some() {
                        "ENV"
                    } else {
                        "INI"
                    };
                    let warning = if selected > limit { " !" } else { "" };
                    value = format!("{value} ({source}{warning})");
                }
            }
            ControlKind::Dropdown {
                value,
                open: dd_open,
            }
        };

        rows.push(MenuRowView {
            label: setting_label(opt.spec).to_owned(),
            badge,
            badge_text,
            control,
            focused,
            hovered,
        });
    }

    let dropdown = s.menu.dropdown.and_then(|dd| match dd.target {
        DropdownTarget::Setting(opt_idx) => {
            let opt = &s.slots[opt_idx];
            Some(DropdownPopupView {
                row_slot: dd.row_slot,
                items: dropdown_items(opt, &s.menu, xess_sr, fg_limit),
                selected_index: selected_dropdown_index(opt, &s.menu),
                highlighted_index: dd.highlighted,
                scroll_offset: dd.scroll_offset,
            })
        }
        DropdownTarget::Control(_) => None,
    });

    // Describe hovered row if present, else focused row.
    let inspected_idx = s
        .menu
        .hovered_slot
        .and_then(|slot| list.get(top + slot).copied())
        .or_else(|| list.get(cursor).copied());
    let inspected = inspected_idx.map(|i| &s.slots[i]);

    let footer_description = inspected.map_or_else(String::new, |o| {
        if o.spec.target == Target::FrameGeneration && fg_limit.is_some() {
            let rates = visible_choices(o, &s.menu, fg_limit)
                .iter()
                .map(|c| c.text)
                .collect::<Vec<_>>()
                .join(" / ");
            format!("XeSS FG · {rates}")
        } else {
            quality_label(o, xess_sr, setting_about(o.spec).to_owned())
        }
    });
    let saved_restart_note = pegasus_core::i18n::text("menu.note.saved_restart").to_owned();
    let (footer_effect, footer_effect_is_live, mut status, mut status_amber) = match inspected {
        Some(slot) => {
            let eff_when = slot.effective_when(s.live_hooks, s.sharpen_mirror_addr.is_some());
            let is_live = matches!(eff_when, When::Now | When::Reset);
            let mut amber = false;
            // Startup always sets an active console, even for an untouched default INI.
            let pending = match slot.spec.target {
                Target::ConsoleProfile => s.menu.profile_edited,
                Target::Upscaler => slot.pending_upscaler(),
                _ => slot.saved != slot.active || s.menu.restart_needed,
            };
            let st = if !is_live && pending {
                amber = true;
                saved_restart_note.clone()
            } else if matches!(
                slot.spec.target,
                Target::FrameGenerator | Target::FrameGeneration
            ) && fg_limit.is_some()
                && let Some(toggle) = s
                    .slots
                    .iter()
                    .find(|o| o.spec.target == Target::FrameGenerationEnabled)
                && !toggle_is_on(toggle)
            {
                // With generation off, the provider may never have been probed.
                format!(
                    "{} — {}",
                    setting_label(toggle.spec),
                    super::display_choice(toggle.spec.target, "off")
                )
            } else {
                super::status_of(slot.spec)
            };
            (
                file::when_localized(eff_when),
                is_live,
                (!st.is_empty()).then_some(st),
                amber,
            )
        }
        None => (String::new(), true, None, false),
    };

    // Keep the selector usable so the output and HUD can be queued in either order.
    if inspected.is_some_and(|slot| slot.spec.target == Target::HudSafeframe)
        && !s.extended_output_selected(restart_needed(s))
        && s.menu
            .status_note
            .as_ref()
            .is_none_or(|note| *note == saved_restart_note)
    {
        status = Some(pegasus_core::i18n::text("status.hud_needs_output").to_owned());
        status_amber = true;
    } else if let Some(note) = &s.menu.status_note {
        status = Some(note.clone());
        status_amber =
            (restart_needed(s) && *note == saved_restart_note) || note.starts_with("settings.ini");
    } else if let Some(slot) = inspected.filter(|slot| slot.requests_xess())
        && let Some(missing) = s.menu.xess.missing(slot.spec.target)
    {
        let provider = if slot.spec.target == Target::FrameGenerator {
            "XeSS FG"
        } else {
            "XeSS"
        };
        status = Some(pegasus_core::i18n::format(
            "status.upscaler_missing",
            &[&provider, &missing],
        ));
        status_amber = true;
    } else if s.mgr_hooks.is_none() && inspected.is_some_and(|o| o.spec.target.writes_title_block())
    {
        status = Some(pegasus_core::i18n::text("menu.status.no_hooks").to_owned());
        status_amber = true;
    }

    let footer_hint = if s.menu.dropdown.is_some() {
        pegasus_core::i18n::text("menu.hints.edit").to_owned()
    } else {
        pegasus_core::i18n::text("menu.hints.browse").to_owned()
    };

    MenuView {
        title: "PegasusVI".to_owned(),
        subtitle: pegasus_core::i18n::text("menu.title").to_owned(),
        version_badge: format!("v{}", pegasus_core::VERSION),
        tabs,
        active_tab: tab,
        hovered_tab: s.menu.hovered_tab,
        view_mode_label: s.menu.view_mode.label().to_owned(),
        view_mode_simple: s.menu.view_mode == MenuViewMode::Simple,
        view_mode_hovered: s.menu.view_mode_hovered,
        close_hovered: s.menu.close_hovered,
        rows,
        scroll_offset: top,
        total_rows,
        dropdown,
        restart_banner: restart_banner_text(s),
        footer_description,
        footer_effect,
        footer_effect_is_live,
        footer_status: status,
        footer_status_amber: status_amber,
        footer_hint,
        reset_label: pegasus_core::i18n::text("menu.btn.reset_tab").to_owned(),
        export_label: pegasus_core::i18n::text("menu.btn.export_preset").to_owned(),
        restart_label: pegasus_core::i18n::text("menu.btn.save_restart").to_owned(),
        exit_label: pegasus_core::i18n::text("menu.btn.exit_game").to_owned(),
        close_label: pegasus_core::i18n::text("menu.btn.close").to_owned(),
        reset_hovered: s.menu.reset_hovered,
        export_hovered: s.menu.export_hovered,
        restart_hovered: s.menu.restart_hovered,
        exit_hovered: s.menu.exit_hovered,
        footer_close_hovered: s.menu.footer_close_hovered,
        restart_needed: restart_needed(s),
    }
}

#[cfg(test)]
mod unit_tests {
    use std::path::Path;

    use super::*;

    fn test_state() -> SettingsRuntime {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("pegasus_menu_test_{pid}_{nanos}.ini"));
        SettingsRuntime {
            path: tmp,
            doc: file::IniDoc::from_str(""),
            slots: pegasus_game::settings::SETTINGS
                .iter()
                .map(|def| SettingSlot::new_empty(def, None))
                .collect(),
            menu: MenuState {
                visible: true,
                tab: 0,
                ..Default::default()
            },
            mgr_hooks: None,
            live_hooks: true,
            sharpen_mirror_addr: None,
            first_apply_seen: true,
        }
    }

    #[test]
    fn hud_can_queue_before_output_and_view_changes_wait_for_restart() {
        use super::super::{TEST_STATE_SERIAL, gameplay_view_width_percent, hud_safeframe};
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let index = |key: &str| s.slots.iter().position(|o| o.spec.key == key).unwrap();
        let output = index("resolution");
        let width = index("gameplay_view_width");
        let hud = index("hud_safeframe");
        let display = on_tab(&s, 0);
        s.menu.cursor[0] = display.iter().position(|&idx| idx == hud).unwrap();
        s.menu.top[0] = s.menu.cursor[0].saturating_sub(VISIBLE_ROWS - 1);
        s.slots[output].active = Some(1); // 2560x1440
        s.slots[hud].active = Some(2); // Dormant full-width preference.
        commit_setting_change(&mut s, hud, Some(1));
        let hint = pegasus_core::i18n::text("status.hud_needs_output");
        let view = build_view(&s);
        assert_eq!(view.footer_status.as_deref(), Some(hint));
        assert!(!view.footer_effect_is_live);
        assert_eq!(s.slots[hud].saved, Some(1));
        commit_setting_change(&mut s, output, Some(9)); // 3440x1440
        assert_ne!(build_view(&s).footer_status.as_deref(), Some(hint));
        commit_setting_change(&mut s, width, Some(2));
        let saved = std::fs::read_to_string(&s.path).unwrap();
        std::fs::remove_file(&s.path).unwrap();
        assert!(saved.contains("hud_safeframe = centered"));
        assert!(saved.contains("gameplay_view_width = 110"));
        assert!(s.menu.restart_needed);

        let previous = lock_runtime().replace(s);
        let before = (gameplay_view_width_percent(), hud_safeframe());
        {
            let mut guard = lock_runtime();
            let rt = guard.as_mut().unwrap();
            for idx in [output, width, hud] {
                let slot = &mut rt.slots[idx];
                slot.active = slot.saved;
            }
        }
        let after = (gameplay_view_width_percent(), hud_safeframe());
        *lock_runtime() = previous;
        assert_eq!(before, (100, 0));
        assert_eq!(after, (110, 1));
    }

    #[test]
    fn output_dropdown_scrolls_and_saves_only_the_next_start_size() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "resolution")
            .unwrap();
        let original = "[display]\n; keep\nresolution = 1920x1080\nrender_resolution = 1280x720\n";
        s.doc = file::IniDoc::from_str(original);
        let running = pegasus_game::settings::pack_size(2560, 1440);
        s.slots[idx].saved = Some(2);
        s.slots[idx].active = Some(1);
        s.slots[idx].env_override = Some(("2560x1440".into(), running));

        let path = s.path.clone();
        s.path = path.join("missing.ini");
        commit_setting_change(&mut s, idx, Some(11));
        assert_eq!(s.slots[idx].saved, Some(2));
        assert!(s.slots[idx].env_override.is_some());
        assert_eq!(s.doc.to_ini_string(), original);
        assert!(!s.menu.restart_needed);

        s.path = path;
        activate_option(&mut s, idx, 0);
        // From the active override, wrap past Default to the last preset.
        for _ in 0..3 {
            handle_menu_actions(&mut s, UP);
        }
        let dd = s.menu.dropdown.unwrap();
        let items = dropdown_items(&s.slots[idx], &s.menu, false, None);
        assert_eq!(items[dd.highlighted], "5120x1440");
        assert_eq!(dd.scroll_offset + MAX_DROPDOWN_VISIBLE, items.len());
        handle_menu_actions(&mut s, CONFIRM);
        let saved = std::fs::read_to_string(&s.path).unwrap();
        std::fs::remove_file(&s.path).unwrap();
        assert_eq!(saved, original.replace("1920x1080", "5120x1440"));
        assert_eq!(s.slots[idx].saved, Some(11));
        assert_eq!(s.slots[idx].effective_value(), Some(running));
        assert!(s.slots[idx].pending_edit.is_none());
        assert!(s.menu.restart_needed);
    }

    #[test]
    fn xess_rates_only_expand_for_a_matching_extra_frame_cap() {
        let s = test_state();
        let rate = s
            .slots
            .iter()
            .find(|o| o.spec.target == Target::FrameGeneration)
            .unwrap();
        for (offer, count) in [
            (None, 1),
            (Some((FgProvider::Dlss, 5)), 1),
            (Some((FgProvider::Fsr, 3)), 1),
            (Some((FgProvider::Xess, 0)), 1),
            (Some((FgProvider::Xess, 1)), 1),
            (Some((FgProvider::Xess, 2)), 2),
            (Some((FgProvider::Xess, 3)), 3),
            (Some((FgProvider::Xess, u32::MAX)), 3),
        ] {
            let limit = xess_extra_limit(offer);
            assert_eq!(limit, count);
            let choices = visible_choices(rate, &s.menu, Some(limit));
            assert!(
                choices
                    .iter()
                    .enumerate()
                    .all(|(i, c)| c.value == (i + 1) as f64)
            );
            let items = dropdown_items(rate, &s.menu, false, Some(limit));
            assert_eq!(&items[1..], &["2x", "3x", "4x"][..count]);
        }
        assert_eq!(dropdown_items(rate, &s.menu, false, None).len(), 6);
    }

    #[test]
    fn xess_rate_filter_preserves_ini_and_override_until_an_explicit_edit() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        s.doc = file::IniDoc::from_str(
            "[display]\nframe_generator = dlss\nframe_generation_enabled = on\nframe_generation = 6x\n",
        );
        let index = |target| {
            s.slots
                .iter()
                .position(|o| o.spec.target == target)
                .unwrap()
        };
        let generator = index(Target::FrameGenerator);
        let master = index(Target::FrameGenerationEnabled);
        let rate = index(Target::FrameGeneration);
        s.slots[generator].saved = Some(0);
        s.slots[generator].env_override = Some(("xess".into(), 3.0));
        s.slots[master].saved = Some(1);
        s.slots[master].active = Some(1);
        s.slots[rate].saved = Some(4);
        s.slots[rate].active = Some(4);
        let row = on_tab(&s, 0).iter().position(|&i| i == rate).unwrap();
        s.menu.cursor[0] = row;
        let view = build_view(&s);
        assert!(
            matches!(&view.rows[row].control, ControlKind::Dropdown { value, .. } if value == "6x (INI !)")
        );
        s.slots[rate].env_override = Some(("5x".into(), 4.0));
        activate_option(&mut s, rate, row);
        let view = build_view(&s);
        assert!(
            matches!(&view.rows[row].control, ControlKind::Dropdown { value, .. } if value == "5x (ENV !)")
        );
        let dd = view.dropdown.unwrap();
        assert_eq!(dd.items[1], "2x");
        assert_eq!(
            dd.items.len(),
            dropdown_item_count(&s, DropdownTarget::Setting(rate))
        );
        assert!(dd.selected_index >= dd.items.len());
        assert_eq!(dd.highlighted_index, 0);
        assert!(!view.footer_description.contains("6x"));
        commit_setting_change(&mut s, rate, Some(4)); // stale 6x hit
        assert!(!s.path.exists());
        assert_eq!(s.slots[rate].effective_value(), Some(4.0));
        handle_menu_actions(&mut s, BACK);
        let master_row = on_tab(&s, 0).iter().position(|&i| i == master).unwrap();
        activate_option(&mut s, master, master_row);
        assert!(!toggle_is_on(&s.slots[master]));
        let ini = std::fs::read_to_string(&s.path).unwrap();
        assert!(ini.contains("frame_generation = 6x"));
        assert!(ini.contains("frame_generator = dlss"));
        assert_eq!(s.slots[rate].effective_value(), Some(4.0));
        activate_option(&mut s, rate, row);
        handle_menu_actions(&mut s, DOWN);
        handle_menu_actions(&mut s, CONFIRM);
        assert!(s.slots[rate].env_override.is_none());
        assert_eq!(s.slots[rate].saved, Some(0));
        assert!(!toggle_is_on(&s.slots[master]));
        assert!(
            std::fs::read_to_string(&s.path)
                .unwrap()
                .contains("frame_generation = 2x")
        );
        s.slots[generator].env_override = Some(("fsr".into(), 2.0));
        assert_eq!(dropdown_item_count(&s, DropdownTarget::Setting(rate)), 6);
        std::fs::remove_file(&s.path).unwrap();
    }

    #[test]
    fn xess_menu_needs_only_the_files_for_the_requested_provider() {
        let mut s = test_state();
        assert!(
            XessFiles::beside(Path::new("runner.exe"))
                .missing(Target::Upscaler)
                .is_some()
        );
        for bits in 0..8 {
            s.menu.xess = XessFiles {
                sr: bits & 1 != 0,
                fg: bits & 2 != 0,
                xell: bits & 4 != 0,
            };
            for (target, present) in [
                (Target::Upscaler, bits & 1 != 0),
                (Target::FrameGenerator, bits & 6 == 6),
            ] {
                let idx = s
                    .slots
                    .iter()
                    .position(|o| o.spec.target == target)
                    .unwrap();
                let slot = &s.slots[idx];
                let choices = visible_choices(slot, &s.menu, None);
                assert_eq!(choices.last().unwrap().text == "xess", present);
                let count = dropdown_item_count(&s, DropdownTarget::Setting(idx));
                assert_eq!(count, choices.len() + 1);
                assert_eq!(count, dropdown_items(slot, &s.menu, false, None).len());
            }
        }
        let quality = s
            .slots
            .iter()
            .find(|o| o.spec.target == Target::UpscalerScale)
            .unwrap();
        assert_eq!(
            quality_label(quality, true, "Native (DLAA)".into()),
            "Native (AA)"
        );
        assert_eq!(
            quality_label(quality, false, "Native (DLAA)".into()),
            "Native (DLAA)"
        );
    }

    #[test]
    fn missing_xess_keeps_the_override_and_explicit_recovery_choices() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let idx = s
            .slots
            .iter()
            .position(|o| o.spec.target == Target::Upscaler)
            .unwrap();
        let xess = s.slots[idx].choice_for_value(3.0).unwrap();
        let fsr = s.slots[idx].choice_for_value(2.0).unwrap();
        s.slots[idx].saved = Some(fsr);
        s.slots[idx].active = Some(xess);
        s.slots[idx].env_override = Some(("XeSS".into(), 3.0));
        let row = on_tab(&s, 0).iter().position(|&i| i == idx).unwrap();
        s.menu.cursor[0] = row;
        activate_option(&mut s, idx, row);
        let view = build_view(&s);
        let dd = view.dropdown.unwrap();
        assert!(dd.selected_index >= dd.items.len());
        assert_eq!(dd.highlighted_index, 0);
        assert!(view.footer_status_amber);
        assert!(view.footer_status.unwrap().contains("libxess.dll"));
        assert_eq!(dd.items[fsr + 1], "FSR");
        commit_setting_change(&mut s, idx, Some(xess));
        assert!(s.slots[idx].env_override.is_some());
        assert!(!s.path.exists());
        // An explicit recovery must survive a failed save without losing the override.
        s.path = s.path.join("missing.ini");
        commit_setting_change(&mut s, idx, None);
        assert_eq!(s.slots[idx].saved, Some(fsr));
        assert!(s.slots[idx].requests_xess());
        assert!(!s.menu.restart_needed);
        assert!(
            build_view(&s)
                .footer_status
                .unwrap()
                .contains("settings.ini")
        );
    }

    #[test]
    fn xess_sr_restart_is_cancelled_by_restoring_the_running_choice() {
        let mut s = test_state();
        let idx = s
            .slots
            .iter()
            .position(|o| o.spec.target == Target::Upscaler)
            .unwrap();
        s.menu.xess.sr = true;
        s.menu.cursor[0] = on_tab(&s, 0).iter().position(|&i| i == idx).unwrap();
        let slot = &mut s.slots[idx];
        slot.active = slot.choice_for_value(2.0);
        slot.saved = slot.choice_for_value(3.0);
        let view = build_view(&s);
        assert!(view.restart_needed && view.footer_status_amber);
        assert_eq!(
            view.footer_status.as_deref(),
            Some(pegasus_core::i18n::text("menu.note.saved_restart"))
        );
        s.slots[idx].saved = s.slots[idx].active;
        assert!(!build_view(&s).restart_needed);
        s.menu.restart_needed = true;
        assert!(build_view(&s).restart_needed);
    }

    #[test]
    fn xess_fg_selection_round_trips_without_enabling_generation_or_changing_sr() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        s.doc = file::IniDoc::from_str(
            "[display]\nupscaler = fsr\nframe_generation_enabled = off\nframe_generator = dlss\n",
        );
        let idx = s
            .slots
            .iter()
            .position(|o| o.spec.target == Target::FrameGenerator)
            .unwrap();
        let xess = s.slots[idx].choice_for_value(3.0).unwrap();
        s.slots[idx].saved = Some(0);
        s.slots[idx].active = Some(0);
        s.menu.xess.fg = true;
        s.menu.xess.xell = true;
        activate_option(&mut s, idx, 0);
        handle_menu_actions(&mut s, UP);
        handle_menu_actions(&mut s, UP);
        assert_eq!(s.menu.dropdown.unwrap().highlighted, xess + 1);
        handle_menu_actions(&mut s, CONFIRM);
        assert_eq!(s.slots[idx].saved, Some(xess));
        assert_eq!(s.slots[idx].effective_value(), Some(3.0));
        s.menu.cursor[0] = on_tab(&s, 0).iter().position(|&i| i == idx).unwrap();
        let view = build_view(&s);
        assert!(!view.restart_needed);
        assert!(
            view.footer_status
                .unwrap()
                .contains(pegasus_core::i18n::text("menu.choice.off"))
        );
        let ini = std::fs::read_to_string(&s.path).unwrap();
        assert!(ini.contains("frame_generator = xess"));
        assert!(ini.contains("frame_generation_enabled = off"));
        assert!(ini.contains("upscaler = fsr"));
        s.menu.xess.xell = false;
        activate_option(&mut s, idx, 0);
        assert_eq!(s.menu.dropdown.unwrap().highlighted, 0);
        handle_menu_actions(&mut s, CONFIRM);
        assert_eq!(s.slots[idx].saved, None);
        assert!(!build_view(&s).restart_needed);
        assert!(
            std::fs::read_to_string(&s.path)
                .unwrap()
                .contains("frame_generator = default")
        );
        std::fs::remove_file(&s.path).unwrap();
    }

    #[test]
    fn mouse_switches_tabs_opens_dropdown_scrolls_selects_and_dismisses() {
        let mut s = test_state();

        // 1. Click the Overlay tab (index 1).
        let layout = compute_layout(&build_view(&s));
        assert_eq!(layout.tabs.len(), TABS_COUNT);
        let tab1 = layout.tabs[1];
        assert!(apply_mouse_down(
            &mut s,
            tab1.x + tab1.w / 2,
            tab1.y + tab1.h / 2
        ));
        assert_eq!(s.menu.tab, 1, "Overlay tab selected");

        // 2. Single-click Performance HUD toggle (slot 0 on Overlay tab).
        let layout = compute_layout(&build_view(&s));
        let toggle_ctrl = layout.control_rects[0];
        let before = pegasus_gpu::overlay::perf::is_shown();
        assert!(apply_mouse_down(
            &mut s,
            toggle_ctrl.x + toggle_ctrl.w / 2,
            toggle_ctrl.y + toggle_ctrl.h / 2
        ));
        assert_ne!(pegasus_gpu::overlay::perf::is_shown(), before);
        // Restore HUD visibility after test.
        pegasus_gpu::overlay::perf::set_shown(before);

        // 3. Switch back to Display and open the Upscaler mode dropdown.
        let tab0 = layout.tabs[0];
        assert!(apply_mouse_down(
            &mut s,
            tab0.x + tab0.w / 2,
            tab0.y + tab0.h / 2
        ));
        assert_eq!(s.menu.tab, 0);
        let layout = compute_layout(&build_view(&s));
        let mode_row = on_tab(&s, 0)
            .iter()
            .position(|&i| s.slots[i].spec.key == "upscaler_mode")
            .unwrap();
        let mode_ctrl = layout.control_rects[mode_row];
        assert!(apply_mouse_down(
            &mut s,
            mode_ctrl.x + mode_ctrl.w / 2,
            mode_ctrl.y + mode_ctrl.h / 2
        ));
        let dd = s.menu.dropdown.expect("dropdown opened for upscaler_mode");
        let DropdownTarget::Setting(opt_idx) = dd.target else {
            panic!("expected Setting dropdown target");
        };
        assert_eq!(s.slots[opt_idx].spec.key, "upscaler_mode");

        // 4. Hover item 1 ("Native (DLAA)") and click it.
        let layout = compute_layout(&build_view(&s));
        let (_, item1_rect) = layout
            .dropdown_items
            .iter()
            .copied()
            .find(|&(idx, _)| idx == 1)
            .expect("item 1 visible");
        assert!(apply_mouse_move(
            &mut s,
            item1_rect.x + 12,
            item1_rect.y + 10
        ));
        assert_eq!(s.menu.dropdown.unwrap().highlighted, 1);
        assert!(apply_mouse_down(
            &mut s,
            item1_rect.x + 12,
            item1_rect.y + 10
        ));
        assert!(s.menu.dropdown.is_none(), "dropdown closes on selection");
        assert_eq!(
            s.slots[opt_idx].saved,
            Some(0),
            "first choice (`Native (DLAA)`) applied"
        );

        // 5. Scroll Display tab to reach Gamma (31 choices), open its dropdown, wheel-scroll, and dismiss via outside click.
        assert!(apply_mouse_wheel(&mut s, 300, 300, -120));
        assert!(s.menu.top[0] > 0);
        let list = on_tab(&s, 0);
        let gamma_pos = list
            .iter()
            .position(|&i| s.slots[i].spec.key == "gamma")
            .unwrap();
        s.menu.top[0] = gamma_pos.saturating_sub(4);
        let slot = gamma_pos - s.menu.top[0];
        let layout = compute_layout(&build_view(&s));
        let gamma_ctrl = layout.control_rects[slot];
        assert!(apply_mouse_down(
            &mut s,
            gamma_ctrl.x + 10,
            gamma_ctrl.y + 10
        ));
        let dd_gamma = s.menu.dropdown.expect("gamma dropdown opened");
        let before_scroll = dd_gamma.scroll_offset;
        assert!(apply_mouse_wheel(
            &mut s,
            gamma_ctrl.x + 10,
            gamma_ctrl.y + 10,
            -120
        ));
        assert!(s.menu.dropdown.unwrap().scroll_offset > before_scroll);

        // Clicking outside dropdown dismisses dropdown without closing the menu.
        assert!(apply_mouse_down(&mut s, 30, 30));
        assert!(s.menu.dropdown.is_none());
        assert!(s.menu.visible, "menu stays open after dismissing dropdown");

        // 6. Save & Restart button hits cleanly in the footer layout.
        let layout = compute_layout(&build_view(&s));
        let rb = layout.restart_btn;
        assert_eq!(
            layout.hit_test(rb.x + rb.w / 2, rb.y + rb.h / 2),
            MenuHit::SaveAndRestart
        );
        assert!(layout.is_interactive(rb.x + rb.w / 2, rb.y + rb.h / 2));

        // 7. Clicking header [ x ] closes the menu cleanly.
        let hc = layout.header_close;
        apply_mouse_down(&mut s, hc.x + hc.w / 2, hc.y + hc.h / 2);
        assert!(!s.menu.visible);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn zero_locked_options_even_when_env_vars_set_and_restart_flag_highlights() {
        use super::super::TEST_STATE_SERIAL;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        pegasus_core::i18n::set_language(Some("en"));
        let mut s = test_state();
        for slot in &mut s.slots {
            if slot.spec.env.is_some() {
                let first = slot.spec.choices[0];
                slot.env_override = Some((first.text.to_owned(), first.value));
            }
        }
        // Check every tab has zero LOCKED badges and every row can open/toggle.
        for tab in 0..SETTINGS_TABS.len() {
            s.menu.tab = tab;
            s.menu.top[tab] = 0;
            let list = on_tab(&s, tab).to_vec();
            let view = build_view(&s);
            for r in &view.rows {
                assert_ne!(r.badge_text.to_ascii_uppercase(), "LOCKED");
            }
            for &opt_idx in &list {
                s.menu.dropdown = None;
                activate_option(&mut s, opt_idx, 0);
                if !is_toggle_setting(s.slots[opt_idx].spec) {
                    assert!(
                        s.menu.dropdown.is_some(),
                        "{} should open dropdown",
                        s.slots[opt_idx].spec.key
                    );
                }
            }
        }
        s.menu.dropdown = None;

        // Changing a When::Start setting (resolution) clears env, writes INI, and marks restart_needed + amber note.
        let res_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "resolution")
            .unwrap();
        assert!(s.slots[res_idx].env_override.is_some());
        commit_setting_change(&mut s, res_idx, Some(1));
        assert!(s.slots[res_idx].env_override.is_none());
        assert_eq!(s.slots[res_idx].saved, Some(1));
        assert!(s.menu.restart_needed);
        s.menu.tab = 0;
        let view = build_view(&s);
        assert!(view.restart_needed);
        assert!(view.footer_status_amber);
        assert_eq!(
            view.footer_status.as_deref(),
            Some(pegasus_core::i18n::text("menu.note.saved_restart"))
        );
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn implicit_console_has_no_restart_note_and_cli_profile_yields_to_f1_reset() {
        let mut s = test_state();
        s.menu.tab = 2;
        let idx = on_tab(&s, s.menu.tab)[0];
        assert_eq!(s.slots[idx].spec.target, Target::ConsoleProfile);
        s.slots[idx].active = s.slots[idx].choice_for_value(0.0);
        let view = build_view(&s);
        assert!(!view.footer_status_amber && !view.restart_needed);
        assert_eq!(selected_dropdown_index(&s.slots[idx], &s.menu), 0);

        let pro = s.slots[idx].choice_for_value(2.0);
        s.slots[idx].active = pro;
        let view = build_view(&s);
        assert!(!view.footer_status_amber && !view.restart_needed);
        assert_eq!(
            live_display_text(&s.slots[idx], &s.menu),
            s.slots[idx].display_text(pro)
        );
        assert_eq!(
            selected_dropdown_index(&s.slots[idx], &s.menu),
            pick_to_dropdown_idx(pro)
        );
        assert_eq!(s.slots[idx].saved, None);
        commit_setting_change(&mut s, idx, None);
        let view = build_view(&s);
        assert!(view.footer_status_amber && view.restart_needed);
        assert_eq!(s.slots[idx].active, pro);
        assert_eq!(s.slots[idx].saved, None);
        assert_eq!(selected_dropdown_index(&s.slots[idx], &s.menu), 0);
        let _ = std::fs::remove_file(&s.path);
    }

    // One-based positions in each original tab, independent of the F1 priority lists.
    #[test]
    fn full_view_defaults_to_the_approved_order_without_changing_slot_ids() {
        let positions: [&[usize]; 4] = [
            // Display
            &[
                8, 2, 4, 1, 9, 6, 10, 7, 12, 36, 40, 41, 5, 11, 3, 18, 13, 14, 15, 16, 17, 22, 47,
                24, 23, 35, 21, 30, 31, 19, 20, 32, 34, 33, 37, 38, 39, 42, 43, 44, 45, 46, 25, 26,
                27, 28, 29,
            ],
            // Overlay
            &[1, 6, 8, 7, 9, 2, 3, 5, 4],
            // Graphics
            &[
                1, 33, 2, 38, 7, 29, 3, 34, 6, 35, 36, 37, 30, 31, 4, 17, 18, 9, 8, 10, 13, 14, 11,
                12, 15, 16, 28, 24, 26, 5, 32, 19, 20, 23, 25, 21, 22, 27,
            ],
            // Advanced
            &[
                28, 52, 29, 51, 53, 2, 50, 3, 4, 5, 54, 1, 36, 27, 49, 14, 30, 33, 34, 32, 31, 35,
                13, 15, 9, 20, 22, 24, 21, 23, 6, 16, 17, 18, 19, 7, 8, 11, 12, 10, 37, 38, 39, 40,
                41, 42, 43, 44, 45, 46, 47, 48, 25, 26,
            ],
        ];
        let s = test_state();
        assert_eq!(s.menu.view_mode, MenuViewMode::Advanced);
        for (tab, page) in SETTINGS_TABS.into_iter().enumerate() {
            let registry: Vec<_> = s
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| (slot.spec.page == page).then_some(i))
                .collect();
            let expected: Vec<_> = positions[tab]
                .iter()
                .map(|&pos| registry[pos - 1])
                .collect();
            let actual = on_tab(&s, tab);
            assert_eq!(actual, expected, "{page:?}");
            let keys: Vec<_> = actual.iter().map(|&i| s.slots[i].spec.key).collect();
            assert_eq!(keys, setting_order(page));
            let mut members = actual.to_vec();
            members.sort_unstable();
            assert_eq!(members, registry, "{page:?} lost or duplicated a slot");
        }
        assert_eq!(
            (0..TABS_COUNT)
                .map(|tab| tab_row_count(&s, tab))
                .sum::<usize>(),
            202
        );
    }

    #[test]
    fn unlisted_settings_stay_on_their_page_in_registry_order() {
        const FIRST: Setting = Setting {
            key: "future_z",
            ..pegasus_game::settings::SETTINGS[0]
        };
        const SECOND: Setting = Setting {
            key: "future_a",
            ..FIRST
        };
        let mut s = test_state();
        s.slots.insert(0, SettingSlot::new_empty(&FIRST, None));
        s.slots.insert(1, SettingSlot::new_empty(&SECOND, None));
        let display = on_tab(&s, 0);
        assert_eq!(s.slots[display[0]].spec.key, "resolution");
        assert!(display.ends_with(&[0, 1]));
    }

    #[test]
    fn simple_is_opt_in_and_keeps_the_same_35_rows_in_full_view_order() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let expected: [&[&str]; 4] = [
            &[
                "resolution",
                "upscaler",
                "upscaler_mode",
                "frame_rate",
                "frame_generation",
                "reflex",
                "ray_reconstruction",
                "frame_warp",
                "hdr_tonemapper",
            ],
            &[
                "perf_overlay",
                "overlay_style",
                "hud_transparency",
                "menu_transparency",
                "visual_sentinel",
                "inquisitor_mode",
            ],
            &[
                "console_profile",
                "high_end_pc",
                "ray_tracing",
                "solarius_gi",
                "lod_scale",
                "aniso_16",
                "rt_distant_full",
                "rtao_enabled",
                "high_vram_resident",
            ],
            &["upscaler_mip_scale", "texture_bias", "gi_probe_latch"],
        ];
        s.menu.tab = TAB_CONTROLS;
        handle_menu_actions(&mut s, UP);
        let ninth = compute_layout(&build_view(&s)).control_rects[8];
        toggle_view_mode(&mut s);
        assert_eq!(s.menu.view_mode, MenuViewMode::Simple);
        for (tab, expected_keys) in expected.iter().enumerate() {
            let keys: Vec<_> = on_tab(&s, tab)
                .iter()
                .map(|&i| s.slots[i].spec.key)
                .collect();
            assert_eq!(&keys, expected_keys);
        }
        assert_eq!(
            control_rows(s.menu.view_mode),
            &control_rows(MenuViewMode::Advanced)[..8]
        );
        assert_eq!(
            (0..TABS_COUNT)
                .map(|tab| tab_row_count(&s, tab))
                .sum::<usize>(),
            35
        );
        let view = build_view(&s);
        assert_eq!((view.rows.len(), view.total_rows), (8, 8));
        assert!(view.rows[7].focused);
        assert_eq!(view.scroll_offset, 0);
        assert!(!apply_mouse_down(&mut s, ninth.x + 10, ninth.y + 10));
        assert_eq!(s.menu.cursor[TAB_CONTROLS], 7);
        handle_menu_actions(&mut s, DOWN);
        assert_eq!(s.menu.cursor[TAB_CONTROLS], 0);
        assert!(s.menu.dropdown.is_none() && s.menu.rebind_capture.is_none());
        assert!(!s.path.exists());
    }

    #[test]
    fn f1_order_and_preferences_survive_series_x_ps5_pro_and_high_ultra() {
        use super::super::{populate_slots_from_ini, update_profile_defaults};
        use crate::console::Console;
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let high_ultra = "[graphics]\nconsole_profile = ps5-pro\nhigh_end_pc = on\n\
            global_illumination_quality = high\nvolumetrics_raymarch_quality = ultra\n\
            [advanced]\nbvh_quality = ultra\nrt_directional_shadows = on\nrt_local_shadows = on\n";
        for (console, ini, overrides) in [
            (Console::SeriesX, "", 0),
            (
                Console::Ps5Pro,
                "[graphics]\nconsole_profile = ps5-pro\n",
                1,
            ),
            (Console::Ps5Pro, high_ultra, 7),
        ] {
            let mut s = test_state();
            s.doc = file::IniDoc::from_str(ini);
            populate_slots_from_ini(&s.path, &s.doc, &mut s.slots);
            for slot in &mut s.slots {
                slot.active = slot.saved;
            }
            update_profile_defaults(&mut s.slots, console);
            assert_eq!(
                s.slots.iter().filter(|slot| slot.saved.is_some()).count(),
                overrides
            );
            let snapshot = |s: &SettingsRuntime| {
                s.slots
                    .iter()
                    .map(|slot| (slot.spec.key, slot.saved, slot.active, slot.profile_base))
                    .collect::<Vec<_>>()
            };
            let before = snapshot(&s);
            let doc = s.doc.to_ini_string();
            for mode in [MenuViewMode::Advanced, MenuViewMode::Simple] {
                assert_eq!(s.menu.view_mode, mode);
                for (tab, page) in SETTINGS_TABS.into_iter().enumerate() {
                    s.menu.tab = tab;
                    let expected: Vec<_> = setting_order(page)
                        .iter()
                        .copied()
                        .filter(|key| mode == MenuViewMode::Advanced || is_simple_setting_key(key))
                        .collect();
                    for top in (0..expected.len()).step_by(VISIBLE_ROWS) {
                        s.menu.top[tab] = top;
                        let view = build_view(&s);
                        assert_eq!(view.total_rows, expected.len());
                        assert_eq!(view.rows.len(), expected.len().min(VISIBLE_ROWS));
                        for (offset, row) in view.rows.iter().enumerate() {
                            let pos = view.scroll_offset + offset;
                            let spec = s.slots[on_tab(&s, tab)[pos]].spec;
                            assert_eq!(spec.key, expected[pos]);
                            assert_eq!(row.label, setting_label(spec));
                        }
                    }
                }
                toggle_view_mode(&mut s);
            }
            assert_eq!(s.menu.view_mode, MenuViewMode::Advanced);
            assert_eq!(snapshot(&s), before);
            assert_eq!(s.doc.to_ini_string(), doc);
            assert!(!s.path.exists());
        }
    }

    #[test]
    fn display_and_graphics_tab_exact_order_and_choices() {
        let s = test_state();
        let display: Vec<&str> = on_tab(&s, 0).iter().map(|&i| s.slots[i].spec.key).collect();
        assert_eq!(
            &display[..10],
            &[
                "resolution",
                "upscaler",
                "upscaler_mode",
                "render_resolution",
                "frame_rate",
                "frame_generation_enabled",
                "frame_generator",
                "frame_generation",
                "reflex",
                "sync_interval",
            ]
        );
        let graphics: Vec<&str> = on_tab(&s, 2).iter().map(|&i| s.slots[i].spec.key).collect();
        assert_eq!(graphics[0], "console_profile");
        let adv: Vec<&str> = on_tab(&s, 3).iter().map(|&i| s.slots[i].spec.key).collect();
        assert!(!display.contains(&"desired_fps"));
        assert!(!adv.contains(&"desired_fps"));

        let fg_mult = s
            .slots
            .iter()
            .find(|o| o.spec.key == "frame_generation")
            .unwrap()
            .spec;
        assert_eq!(
            fg_mult.choices.iter().map(|c| c.text).collect::<Vec<_>>(),
            ["2x", "3x", "4x", "5x", "6x"]
        );
        let fps_cap = s
            .slots
            .iter()
            .find(|o| o.spec.key == "frame_rate")
            .unwrap()
            .spec;
        assert_eq!(
            fps_cap.choices.iter().map(|c| c.text).collect::<Vec<_>>(),
            ["30", "60", "90", "120", "unlocked"]
        );
        let sun = s
            .slots
            .iter()
            .find(|o| o.spec.key == "directional_shadow_quality")
            .unwrap()
            .spec;
        assert_eq!(
            sun.choices.iter().map(|c| c.text).collect::<Vec<_>>(),
            ["1280", "1536", "2048", "4096"]
        );
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn upscaler_quality_resets_fixed_render_resolution_and_fg_toggle_couples_multiplier() {
        use super::super::TEST_STATE_SERIAL;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let rr_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "render_resolution")
            .unwrap();
        let mode_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "upscaler_mode")
            .unwrap();

        commit_setting_change(&mut s, rr_idx, Some(3)); // 1920x1080
        assert_eq!(s.slots[rr_idx].saved, Some(3));

        commit_setting_change(&mut s, mode_idx, Some(1)); // Quality
        assert_eq!(
            s.slots[rr_idx].saved,
            Some(0),
            "render_resolution auto-reset to Auto (Upscaler)"
        );
        assert!(s.doc.to_ini_string().contains("render_resolution = auto"));

        // Frame generation Off/On coupling + legacy INI compat.
        let fg_en_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "frame_generation_enabled")
            .unwrap();
        let fg_mult_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "frame_generation")
            .unwrap();
        commit_setting_change(&mut s, fg_mult_idx, Some(2)); // 4x (3 generated) while Off
        super::super::sync_frame_generation(&s.slots);
        commit_setting_change(&mut s, fg_en_idx, Some(1)); // On -> 4x active
        commit_setting_change(&mut s, fg_en_idx, None); // Reset global FG state for sibling tests
        let _ = std::fs::remove_file(&s.path);
    }

    fn control_position(entry: ControlsEntry) -> usize {
        control_rows(MenuViewMode::Advanced)
            .iter()
            .position(|&row| row == entry)
            .unwrap()
    }

    #[test]
    fn controls_preserve_every_action_through_navigation_and_mouse_capture() {
        use ControlsEntry::*;
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        handle_menu_actions(&mut s, PREV_PAGE);
        let rows = control_rows(s.menu.view_mode);
        let settings = [
            InputMode,
            Profile,
            ButtonPrompts,
            MouseCamera,
            LookSensitivity,
            AdsSensitivity,
            KeyboardDrive,
            VehAutoCenter,
            InvertY,
            MapMouse,
            WheelInvert,
            LmbMelee,
        ];
        assert_eq!(&rows[..settings.len()], &settings);

        // Original one-based Controls positions include the 12 non-binding rows.
        let positions = [
            14, 15, 16, 17, 18, 19, 13, 25, 22, 21, 35, 34, 20, 23, 24, 27, 37, 36, 38, 39, 40, 41,
            42, 28, 26, 29, 30, 31, 32, 45, 46, 49, 50, 51, 52, 47, 48, 53, 54, 33, 43, 44,
        ];
        assert_eq!(positions.len(), mouse::CONTROLS.len());
        assert_eq!(rows.len(), settings.len() + positions.len());
        let mut seen = vec![false; mouse::CONTROLS.len()];
        for _ in settings {
            handle_menu_actions(&mut s, DOWN);
        }
        for (offset, pos) in positions.into_iter().enumerate() {
            let action = pos - settings.len() - 1;
            assert!(!seen[action], "duplicate binding {action}");
            seen[action] = true;
            assert_eq!(mouse::CONTROLS[action].key, BINDING_ORDER[offset]);
            let row = settings.len() + offset;
            assert_eq!(rows[row], Bind(action));
            assert_eq!(s.menu.cursor[TAB_CONTROLS], row);
            let view = build_view(&s);
            let slot = row - view.scroll_offset;
            assert!(view.rows[slot].focused);
            assert_eq!(view.rows[slot].label, control_label(Bind(action)));
            assert_eq!(view.footer_description, control_about(Bind(action)));

            handle_menu_actions(&mut s, CONFIRM);
            let capture = s.menu.rebind_capture.unwrap();
            assert_eq!(capture.action_idx, action);
            assert!(!capture.started_by_mouse);
            cancel_rebind(&mut s, false);

            let rect = compute_layout(&view).control_rects[slot];
            assert!(apply_mouse_down(&mut s, rect.x + 12, rect.y + 10));
            let capture = s.menu.rebind_capture.unwrap();
            assert_eq!(capture.action_idx, action);
            assert!(capture.started_by_mouse);
            assert!(matches!(
                build_view(&s).rows[slot].control,
                ControlKind::Keybind {
                    capturing: true,
                    ..
                }
            ));
            cancel_rebind(&mut s, false);
            handle_menu_actions(&mut s, DOWN);
        }
        assert!(seen.iter().all(|&present| present));
        assert_eq!(s.menu.cursor[TAB_CONTROLS], 0);
    }

    #[test]
    fn controls_tab_exposes_all_settings_dropdowns_toggles_and_live_rebinding() {
        use super::super::TEST_STATE_SERIAL;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = mouse::reset_defaults();

        let mut s = test_state();
        // 1. Click Controls tab (index 4).
        let layout = compute_layout(&build_view(&s));
        let tab4 = layout.tabs[TAB_CONTROLS];
        assert!(apply_mouse_down(
            &mut s,
            tab4.x + tab4.w / 2,
            tab4.y + tab4.h / 2
        ));
        assert_eq!(s.menu.tab, TAB_CONTROLS);

        let view = build_view(&s);
        assert_eq!(
            view.total_rows,
            CONTROL_SETTING_ROWS.len() + mouse::CONTROLS.len()
        );
        assert_eq!(view.rows.len(), VISIBLE_ROWS);
        // Button prompts applies live when Scaleform hooks are active.
        let prompts = control_position(ControlsEntry::ButtonPrompts);
        assert_eq!(view.rows[prompts].badge, BadgeKind::Live);
        assert!(!s.menu.restart_needed);
        apply_control_choice(&mut s, ControlsEntry::ButtonPrompts, 1); // PC
        assert_eq!(mouse::prompt_preference(), PromptPreference::Pc);
        assert!(!s.menu.restart_needed);
        let live_view = build_view(&s);
        assert!(!live_view.restart_needed);
        assert!(live_view.footer_effect_is_live);
        let _ = mouse::set_prompt_preference(PromptPreference::Auto);

        // Graceful fallback: when live hooks are unavailable, Button Prompts preserves [RESTART].
        s.live_hooks = false;
        let fallback_view = build_view(&s);
        assert_eq!(fallback_view.rows[prompts].badge, BadgeKind::Restart);
        apply_control_choice(&mut s, ControlsEntry::ButtonPrompts, 1); // PC
        assert!(s.menu.restart_needed);
        let restart_view = build_view(&s);
        assert!(restart_view.restart_needed);
        assert!(restart_view.footer_status_amber);
        assert_eq!(
            restart_view.footer_status.as_deref(),
            Some(pegasus_core::i18n::text("menu.note.saved_restart"))
        );
        s.live_hooks = true;
        s.menu.restart_needed = false;
        s.menu.status_note = None;
        let _ = mouse::set_prompt_preference(PromptPreference::Auto);

        // Open Map (`map`, default `M`) is visible and live-rebindable in F1 -> Controls.
        let (map_row, map_action) = binding_row(s.menu.view_mode, "map").unwrap();
        s.menu.cursor[TAB_CONTROLS] = map_row;
        s.menu.top[TAB_CONTROLS] = map_row - 4;
        handle_menu_actions(&mut s, CONFIRM);
        let captured = s.menu.rebind_capture.unwrap().action_idx;
        assert_eq!(captured, map_action);
        assert!(matches!(
            build_view(&s).rows[4].control,
            ControlKind::Keybind {
                capturing: true,
                ..
            }
        ));
        assert_eq!(mouse::format_binding("map"), "M");
        commit_rebind_vk(&mut s, captured, b'N');
        assert_eq!(mouse::format_binding("map"), "N");
        let _ = mouse::reset_defaults();
        assert_eq!(mouse::format_binding("map"), "M");
        s.menu.top[TAB_CONTROLS] = 0;
        s.menu.cursor[TAB_CONTROLS] = 0;
        s.menu.swallow_rebind_release = false;

        // 2. Open Profile dropdown and pick Classic PC (index 1).
        let layout = compute_layout(&build_view(&s));
        let prof_ctrl = layout.control_rects[control_position(ControlsEntry::Profile)];
        assert!(apply_mouse_down(&mut s, prof_ctrl.x + 12, prof_ctrl.y + 10));
        assert_eq!(
            s.menu.dropdown.expect("profile dropdown").target,
            DropdownTarget::Control(ControlsEntry::Profile)
        );
        let layout = compute_layout(&build_view(&s));
        let (_, classic_rect) = layout
            .dropdown_items
            .iter()
            .copied()
            .find(|&(idx, _)| idx == 1)
            .expect("Classic PC item visible");
        assert!(apply_mouse_down(
            &mut s,
            classic_rect.x + 10,
            classic_rect.y + 10
        ));
        assert_eq!(mouse::profile(), Profile::Classic);
        assert_eq!(mouse::format_binding("walk"), "G");

        // 3. Toggle Mouse Camera to Stick and back to Direct 1:1.
        let layout = compute_layout(&build_view(&s));
        let cam_ctrl = layout.control_rects[control_position(ControlsEntry::MouseCamera)];
        assert!(apply_mouse_down(&mut s, cam_ctrl.x + 12, cam_ctrl.y + 10));
        let layout = compute_layout(&build_view(&s));
        let (_, stick_rect) = layout.dropdown_items[1];
        assert!(apply_mouse_down(
            &mut s,
            stick_rect.x + 10,
            stick_rect.y + 10
        ));
        assert!(!mouse::mouse_camera_direct());
        assert!(mouse::set_mouse_camera_direct(true).is_ok());

        // 4. Single-click Keyboard Driving toggle.
        let layout = compute_layout(&build_view(&s));
        let kd_ctrl = layout.control_rects[control_position(ControlsEntry::KeyboardDrive)];
        let before_kd = mouse::keyboard_driving_wanted();
        assert!(apply_mouse_down(&mut s, kd_ctrl.x + 12, kd_ctrl.y + 10));
        assert_ne!(mouse::keyboard_driving_wanted(), before_kd);

        // 5. Scroll to Walk (hold) bind row, click to enter live rebind capture, release, bind 'B', then clear with Del.
        let (walk_row, walk_action) = binding_row(s.menu.view_mode, "walk").unwrap();
        s.menu.top[TAB_CONTROLS] = walk_row;
        let layout = compute_layout(&build_view(&s));
        let walk_ctrl = layout.control_rects[0];
        assert!(apply_mouse_down(&mut s, walk_ctrl.x + 12, walk_ctrl.y + 10));
        assert_eq!(s.menu.rebind_capture.unwrap().action_idx, walk_action);
        assert_eq!(s.menu.cursor[TAB_CONTROLS], walk_row);
        let cap_view = build_view(&s);
        let is_capturing = matches!(
            cap_view.rows[0].control,
            ControlKind::Keybind {
                capturing: true,
                ..
            }
        );
        assert!(is_capturing);

        // Put state in global STATE to exercise public on_mouse_up + input_with_keys.
        MENU_VISIBLE_FLAG.store(true, Ordering::Release);
        *lock_runtime() = Some(s);
        on_mouse_up();
        assert!(input_with_keys(0, true, b"B"));
        assert_eq!(mouse::format_binding("walk"), "B");
        assert_eq!(mouse::profile(), Profile::Custom);
        // Release swallowed key.
        assert!(input_with_keys(0, false, &[]));

        // Re-enter rebind via keyboard CONFIRM (Enter) and clear with Delete (0x2E).
        assert!(input_with_keys(CONFIRM, true, &[0x0D]));
        assert!(input_with_keys(0, false, &[])); // release Enter
        assert!(input_with_keys(0, true, &[VK_DELETE]));
        assert_eq!(mouse::format_binding("walk"), "(unbound)");
        assert!(input_with_keys(0, false, &[]));

        // Re-enter rebind and cancel with Esc (0x1B).
        assert!(input_with_keys(CONFIRM, true, &[0x0D]));
        assert!(input_with_keys(0, false, &[]));
        assert!(input_with_keys(BACK, true, &[VK_ESCAPE]));
        assert!(
            lock_runtime()
                .as_ref()
                .unwrap()
                .menu
                .rebind_capture
                .is_none()
        );
        assert!(
            is_open(),
            "Esc during rebind cancels rebind without closing menu"
        );

        // Reset Tab restores PC Native defaults.
        {
            let mut rt_guard = lock_runtime();
            let rt = rt_guard.as_mut().unwrap();
            reset_active_tab(rt);
        }
        assert_eq!(mouse::profile(), Profile::Modern);
        assert!(mouse::keyboard_driving_wanted());
        assert!(mouse::lmb_melee());
        assert_eq!(mouse::format_binding("walk"), "(unbound)");

        let path = lock_runtime().take().unwrap().path;
        clear_overlay_flags();
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn transparency_round_trips_live_through_mouse_pad_reset_and_startup() {
        use super::super::{
            Console, TEST_STATE_SERIAL, activate_initial_slots, parse_setting_value,
            populate_slots_from_ini,
        };
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let initial = overlay::menu_transparency();
        let saved = file::generate_default_ini();
        assert!(saved.contains("menu_transparency = 50\n"));
        s.doc = file::IniDoc::from_str("[overlay]\n; keep\n");
        let idx = s
            .slots
            .iter()
            .position(|o| o.spec.target == Target::MenuTransparency)
            .unwrap();
        let spec = s.slots[idx].spec;
        assert_eq!(spec.target.layer_default(), Some("50"));
        assert_eq!(spec.when, When::Now);
        for invalid in ["7", "10%", "80", "-10", "50.0"] {
            assert!(parse_setting_value(spec, invalid).is_none());
        }
        apply_layer_target(spec.target, None);
        assert_eq!(overlay::menu_transparency(), 50);
        assert_eq!(
            live_display_text(&s.slots[idx], &s.menu),
            s.slots[idx].display_text(None)
        );
        assert!(live_display_text(&s.slots[idx], &s.menu).contains("50%"));
        handle_menu_actions(&mut s, NEXT_PAGE);
        let pos = on_tab(&s, 1).iter().position(|&i| i == idx).unwrap();
        s.menu.cursor[1] = pos;
        handle_menu_actions(&mut s, CONFIRM);
        let popup = build_view(&s).dropdown.unwrap();
        assert_eq!(
            popup.items,
            ["0%", "10%", "20%", "30%", "40%", "50%", "60%", "70%"]
        );
        assert_eq!(popup.selected_index, 5);
        handle_menu_actions(&mut s, UP);
        let layout = compute_layout(&build_view(&s));
        let &(item, cell) = layout.dropdown_items.last().unwrap();
        assert_eq!(item, 7);
        assert!(apply_mouse_down(&mut s, cell.x + 5, cell.y + 5));
        assert_eq!(overlay::menu_transparency(), 70);
        for step in 0..8 {
            handle_menu_actions(&mut s, CONFIRM);
            handle_menu_actions(&mut s, RIGHT);
            handle_menu_actions(&mut s, CONFIRM);
            assert_eq!(overlay::menu_transparency(), step * 10);
            assert_eq!(s.slots[idx].active, Some(step as usize));
            assert!(!restart_needed(&s));
            let payload = std::fs::read_to_string(&s.path).unwrap();
            assert!(payload.contains(&format!("menu_transparency = {}\n", step * 10)));
            assert!(payload.contains("; keep"));
            let mut slots = [SettingSlot::new_empty(spec, None)];
            populate_slots_from_ini(&s.path, &file::IniDoc::from_str(&payload), &mut slots);
            overlay::set_menu_transparency(0);
            activate_initial_slots(&mut slots, Console::SeriesX);
            assert_eq!(overlay::menu_transparency(), step * 10);
        }
        let path = s.path.clone();
        s.path = path.join("missing.ini");
        commit_setting_change(&mut s, idx, Some(1));
        assert_eq!(overlay::menu_transparency(), 70);
        assert_eq!(s.slots[idx].saved, Some(7));
        assert!(s.doc.to_ini_string().contains("menu_transparency = 70"));
        s.path = path;
        reset_active_tab(&mut s);
        assert_eq!(overlay::menu_transparency(), 50);
        assert!(
            std::fs::read_to_string(&s.path)
                .unwrap()
                .contains("menu_transparency = 50\n")
        );
        overlay::set_menu_transparency(initial);
        std::fs::remove_file(&s.path).unwrap();
    }

    #[test]
    fn hud_transparency_round_trips_live_and_stays_independent_from_menu() {
        use super::super::{
            Console, TEST_STATE_SERIAL, activate_initial_slots, parse_setting_value,
            populate_slots_from_ini,
        };
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let initial_menu = overlay::menu_transparency();
        let initial_hud = overlay::hud_transparency();
        let saved = file::generate_default_ini();
        assert!(saved.contains("hud_transparency = 50\n"));
        s.doc = file::IniDoc::from_str("[overlay]\n; keep-hud\n");

        let menu_idx = s
            .slots
            .iter()
            .position(|o| o.spec.target == Target::MenuTransparency)
            .unwrap();
        let hud_idx = s
            .slots
            .iter()
            .position(|o| o.spec.target == Target::HudTransparency)
            .unwrap();
        let overlay_rows = on_tab(&s, 1);
        let menu_pos = overlay_rows.iter().position(|&i| i == menu_idx).unwrap();
        let hud_pos = overlay_rows.iter().position(|&i| i == hud_idx).unwrap();
        assert_eq!(
            menu_pos,
            hud_pos + 1,
            "Stats Overlay Transparency must sit directly above Menu Transparency"
        );

        let spec = s.slots[hud_idx].spec;
        assert_eq!(spec.key, "hud_transparency");
        assert_eq!(spec.target.layer_default(), Some("50"));
        assert_eq!(spec.when, When::Now);
        for invalid in ["7", "10%", "80", "-10", "50.0"] {
            assert!(parse_setting_value(spec, invalid).is_none());
        }

        // Seed menu transparency to verify strict independence in both directions.
        overlay::set_menu_transparency(60);
        apply_layer_target(spec.target, None);
        assert_eq!(overlay::hud_transparency(), 50);
        assert_eq!(overlay::menu_transparency(), 60);
        assert_eq!(
            live_display_text(&s.slots[hud_idx], &s.menu),
            s.slots[hud_idx].display_text(None)
        );
        assert!(live_display_text(&s.slots[hud_idx], &s.menu).contains("50%"));

        handle_menu_actions(&mut s, NEXT_PAGE);
        s.menu.cursor[1] = hud_pos;
        handle_menu_actions(&mut s, CONFIRM);
        let popup = build_view(&s).dropdown.unwrap();
        assert_eq!(
            popup.items,
            ["0%", "10%", "20%", "30%", "40%", "50%", "60%", "70%"]
        );
        assert_eq!(popup.selected_index, 5);
        handle_menu_actions(&mut s, UP);
        let layout = compute_layout(&build_view(&s));
        let &(item, cell) = layout.dropdown_items.last().unwrap();
        assert_eq!(item, 7);
        assert!(apply_mouse_down(&mut s, cell.x + 5, cell.y + 5));
        assert_eq!(overlay::hud_transparency(), 70);
        assert_eq!(overlay::menu_transparency(), 60);

        for step in 0..8 {
            handle_menu_actions(&mut s, CONFIRM);
            handle_menu_actions(&mut s, RIGHT);
            handle_menu_actions(&mut s, CONFIRM);
            assert_eq!(overlay::hud_transparency(), step * 10);
            assert_eq!(overlay::menu_transparency(), 60);
            assert_eq!(s.slots[hud_idx].active, Some(step as usize));
            assert!(!restart_needed(&s));
            let payload = std::fs::read_to_string(&s.path).unwrap();
            assert!(payload.contains(&format!("hud_transparency = {}\n", step * 10)));
            assert!(payload.contains("; keep-hud"));
            let mut slots = [SettingSlot::new_empty(spec, None)];
            populate_slots_from_ini(&s.path, &file::IniDoc::from_str(&payload), &mut slots);
            overlay::set_hud_transparency(0);
            activate_initial_slots(&mut slots, Console::SeriesX);
            assert_eq!(overlay::hud_transparency(), step * 10);
            assert_eq!(overlay::menu_transparency(), 60);
        }

        // Write failure must roll back cleanly without mutating live HUD transparency.
        let path = s.path.clone();
        s.path = path.join("missing.ini");
        commit_setting_change(&mut s, hud_idx, Some(1));
        assert_eq!(overlay::hud_transparency(), 70);
        assert_eq!(s.slots[hud_idx].saved, Some(7));
        assert!(s.doc.to_ini_string().contains("hud_transparency = 70"));
        s.path = path;

        // Resetting Overlay tab resets both transparency sliders cleanly to 50%.
        reset_active_tab(&mut s);
        assert_eq!(overlay::hud_transparency(), 50);
        assert_eq!(overlay::menu_transparency(), 50);
        assert!(
            std::fs::read_to_string(&s.path)
                .unwrap()
                .contains("hud_transparency = 50\n")
        );

        overlay::set_menu_transparency(initial_menu);
        overlay::set_hud_transparency(initial_hud);
        std::fs::remove_file(&s.path).unwrap();
    }

    #[test]
    fn portrait_scroll_drag_and_keyboard_focus_remain_in_sync() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        handle_menu_actions(&mut s, PREV_PAGE);
        assert_eq!(s.menu.tab, TAB_CONTROLS);
        let tab = s.menu.tab;
        let last = tab_row_count(&s, tab) - 1;
        handle_menu_actions(&mut s, UP);
        assert_eq!(s.menu.cursor[tab], last);
        assert_eq!(s.menu.top[tab], last + 1 - VISIBLE_ROWS);
        handle_menu_actions(&mut s, DOWN);
        assert_eq!(s.menu.top[tab], 0);
        let l = compute_layout(&build_view(&s));
        let thumb = l.scrollbar_thumb.unwrap();
        let track = l.scrollbar_track.unwrap();
        let x = thumb.x + thumb.w / 2;
        apply_mouse_down(&mut s, x, thumb.bottom() - 2);
        assert_eq!(s.menu.top[tab], 0);
        assert!(apply_mouse_move(&mut s, x, track.bottom() + 90));
        assert_eq!(s.menu.top[tab], last + 1 - VISIBLE_ROWS);
        assert_eq!(s.menu.cursor[tab], s.menu.top[tab]);
        assert!(apply_mouse_move(&mut s, x, track.y - 80));
        assert_eq!(s.menu.top[tab], 0);
        assert_eq!(s.menu.cursor[tab], VISIBLE_ROWS - 1);
        s.menu.scrollbar_grab = None;
        assert!(!apply_mouse_wheel(&mut s, x, track.y, 120));
        let row = l.row_rects[0];
        apply_mouse_move(&mut s, row.x + 2, row.y + 2);
        handle_menu_actions(&mut s, UP);
        let v = build_view(&s);
        assert!(v.rows[VISIBLE_ROWS - 2].focused);
        assert!(v.rows.iter().all(|r| !r.hovered));
        handle_menu_actions(&mut s, NEXT_PAGE);
        assert_eq!(s.menu.tab, 0);
        assert!(apply_mouse_wheel(&mut s, 30, 250, -120));
        assert_eq!(s.menu.cursor[0], 2);
        handle_menu_actions(&mut s, CONFIRM);
        assert_eq!(s.menu.dropdown.unwrap().row_slot, 0);
        handle_menu_actions(&mut s, BACK);
        assert!(s.menu.visible && s.menu.dropdown.is_none());
    }

    #[test]
    fn all_seven_locales_fit_five_tabs_without_clipping_or_counter_overlap() {
        use super::super::TEST_STATE_SERIAL;
        use pegasus_gpu::overlay::menu_ui::LOGICAL_W;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        s.menu.tab = TAB_CONTROLS;

        for tag in ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW"] {
            pegasus_core::i18n::set_language(Some(tag));
            let view = build_view(&s);
            assert_eq!(
                view.tabs.len(),
                TABS_COUNT,
                "locale {tag} must expose 5 tabs"
            );
            let layout = compute_layout(&view);
            for pair in layout.tabs.windows(2) {
                assert!(
                    pair[0].bottom() + 6 <= pair[1].y || pair[0].right() + 6 <= pair[1].x,
                    "locale {tag}: overlapping tabs {:?} and {:?}",
                    pair[0],
                    pair[1]
                );
            }
            assert_eq!(layout.tabs[0].y, layout.tabs[2].y);
            assert_eq!(layout.tabs[3].x, layout.tabs[0].x);
            for (i, (r, label)) in layout.tabs.iter().zip(&view.tabs).enumerate() {
                assert_eq!(
                    layout.hit_test(r.x + r.w / 2, r.y + r.h / 2),
                    MenuHit::Tab(i)
                );
                for scale in menu_scales() {
                    use pegasus_gpu::overlay::font::{FontRole, measure_text};
                    let width =
                        measure_text(FontRole::UiSemibold, (18. * scale).round() as u32, label).0;
                    assert!(
                        width <= ((r.w - 8) as f32 * scale).round() as u32,
                        "{tag} {label} {width} at {scale}"
                    );
                }
            }
            let last_tab = layout.tabs.last().expect("5 tabs");
            assert!(
                last_tab.right() + 20 < LOGICAL_W - 105,
                "locale {tag}: 5th tab right {} encroaches on row counter area (LOGICAL_W={})",
                last_tab.right(),
                LOGICAL_W
            );
        }
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }

    const LOCALES: [&str; 7] = ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW"];

    /// Every supported output height, including both 16:10 and ultrawide.
    fn menu_scales() -> impl Iterator<Item = f32> {
        [720, 936, 1080, 1200, 1440, 1600, 2160, 2400]
            .into_iter()
            .map(|h| h as f32 / 1080.)
    }

    #[test]
    fn the_scales_measured_are_the_ones_the_titles_outputs_give() {
        use pegasus_gpu::overlay::menu_ui::{LOGICAL_H, LOGICAL_W, MenuScreenRect};
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let output = pegasus_game::settings::SETTINGS
            .iter()
            .find(|spec| spec.key == "resolution")
            .unwrap();
        for choice in output.choices {
            let (w, h) = pegasus_game::settings::unpack_size(choice.value);
            let scale = overlay::menu_scale(w, h);
            assert!(menu_scales().any(|s| s == scale), "{w}x{h} gives {scale}");
            let screen = MenuScreenRect {
                back_w: w,
                back_h: h,
                modal_x: 0,
                modal_y: 0,
                modal_w: (LOGICAL_W as f32 * scale).round() as u32,
                modal_h: (LOGICAL_H as f32 * scale).round() as u32,
                scale,
            };
            assert_eq!(screen.modal_h, h);
            assert!(screen.modal_w < w);
            let pixel = |v: i32| (v as f32 * scale).round() as i32;
            for slot in 0..VISIBLE_ROWS {
                s.menu.dropdown = Some(OpenDropdown {
                    target: DropdownTarget::Setting(
                        s.slots
                            .iter()
                            .position(|o| o.spec.key == "resolution")
                            .unwrap(),
                    ),
                    row_slot: slot,
                    highlighted: 3,
                    scroll_offset: 3,
                });
                let l = compute_layout(&build_view(&s));
                let popup = l.dropdown_box.unwrap();
                let c = l.control_rects[slot];
                assert!(popup.bottom() <= c.y || popup.y >= c.bottom());
                assert!(
                    popup.x >= 0
                        && popup.y >= l.list_viewport.y
                        && popup.right() <= LOGICAL_W
                        && popup.bottom() <= l.footer.y
                );
                let hit = |x, y| {
                    let (lx, ly) = screen.to_logical(x, y);
                    l.hit_test(lx, ly)
                };
                assert_eq!(
                    hit(pixel(c.x + 10), pixel(c.y + 8)),
                    MenuHit::RowControl(slot)
                );
                assert_eq!(hit(screen.modal_w as i32, 0), MenuHit::Outside);
                assert_eq!(l.dropdown_items.len(), MAX_DROPDOWN_VISIBLE);
                for &(index, r) in &l.dropdown_items {
                    assert_eq!(hit(pixel(r.x), pixel(r.y)), MenuHit::DropdownItem(index));
                    assert_eq!(
                        hit(pixel(r.right()) - 1, pixel(r.bottom()) - 1),
                        MenuHit::DropdownItem(index)
                    );
                }
                for (r, expected) in [
                    (l.view_mode_btn, MenuHit::ViewModeToggle),
                    (l.reset_btn, MenuHit::ResetTab),
                    (l.export_btn, MenuHit::ExportPreset),
                    (l.restart_btn, MenuHit::SaveAndRestart),
                    (l.exit_btn, MenuHit::ExitGame),
                    (l.footer_close_btn, MenuHit::FooterClose),
                    (l.header_close, MenuHit::HeaderClose),
                ] {
                    assert_eq!(hit(pixel(r.x + r.w / 2), pixel(r.y + r.h / 2)), expected);
                }
            }
        }
        assert_eq!(overlay::menu_scale(1280, 720), 2.0 / 3.0);
    }

    /// Exercise the measured portrait layout with each row's actual contextual help.
    #[test]
    fn every_rows_footer_texts_fit_in_every_locale_at_every_scale() {
        use super::super::TEST_STATE_SERIAL;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let mut lost = Vec::new();
        let mut rows_seen = 0;
        for tag in LOCALES {
            pegasus_core::i18n::set_language(Some(tag));
            for tab in 0..TABS_COUNT {
                s.menu.tab = tab;
                let rows = tab_row_count(&s, tab);
                for pos in 0..rows {
                    s.menu.cursor[tab] = pos;
                    let view = build_view(&s);
                    assert!(
                        !view.footer_description.is_empty(),
                        "locale {tag}, tab {tab}, row {pos}"
                    );
                    rows_seen += 1;
                    if let Some((scale, fit)) = menu_scales()
                        .map(|scale| (scale, overlay::footer_fit(&view, scale)))
                        .find(|(_, fit)| !fit.whole())
                    {
                        lost.push(format!(
                            "{tag}, tab {tab}, row {pos} at scale {scale}: {fit:?}\n    {}\n    {}",
                            view.footer_description, view.footer_effect
                        ));
                    }
                }
                s.menu.cursor[tab] = 0;
            }
        }
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
        assert!(rows_seen >= LOCALES.len() * 60, "{rows_seen} rows seen");
        assert!(
            lost.is_empty(),
            "{} footers lose text:\n{}",
            lost.len(),
            lost.join("\n")
        );
    }

    /// Check wrapped effects, status notices and hints in every locale, using
    /// stand-in arguments for messages that depend on runtime state.
    #[test]
    fn every_effect_status_and_hint_text_fits_the_footer_in_every_locale() {
        use super::super::TEST_STATE_SERIAL;
        use pegasus_core::i18n::{format, keys, text};
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let s = test_state();
        const STAND_IN: &str = "0123456789abcdef";
        let fill = |key: &str| format(key, &[&STAND_IN, &STAND_IN, &STAND_IN, &STAND_IN]);
        let status_key = |key: &str| {
            [
                "status.",
                "controls.status.",
                "controls.note.",
                "menu.note.",
                "menu.status.",
            ]
            .iter()
            .any(|p| key.starts_with(p))
                || key == "controls.rebind.prompt"
        };
        let mut lost = Vec::new();
        let mut seen = [0usize; 3];
        for tag in LOCALES {
            pegasus_core::i18n::set_language(Some(tag));
            let mut view = build_view(&s);
            let mut effects = vec![
                text("menu.effect.now").to_owned(),
                text("menu.effect.reset").to_owned(),
            ];
            effects.extend(
                pegasus_core::i18n::keys()
                    .filter(|k| {
                        k.starts_with("setting.start_reason.")
                            || k.starts_with("controls.start_reason.")
                    })
                    .map(|reason| format("menu.effect.start", &[&text(reason)])),
            );
            let statuses: Vec<String> = keys().filter(|k| status_key(k)).map(fill).collect();
            let hints: Vec<String> = keys()
                .filter(|k| k.starts_with("menu.hints."))
                .map(fill)
                .collect();
            for (kind, texts) in [&effects, &statuses, &hints].into_iter().enumerate() {
                for line in texts {
                    seen[kind] += 1;
                    view.footer_effect = if kind == 0 {
                        line.clone()
                    } else {
                        String::new()
                    };
                    view.footer_status = (kind == 1).then(|| line.clone());
                    view.footer_hint = if kind == 2 {
                        line.clone()
                    } else {
                        String::new()
                    };
                    if let Some(scale) = menu_scales().find(|&scale| {
                        let fit = overlay::footer_fit(&view, scale);
                        !fit.whole()
                    }) {
                        lost.push(format!("{tag} at scale {scale}: {line}"));
                    }
                }
            }
        }
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
        assert!(
            seen[0] >= 7 * 8 && seen[1] >= 7 * 40 && seen[2] >= 7 * 3,
            "{seen:?} texts seen"
        );
        assert!(
            lost.is_empty(),
            "{} footer lines are cut:\n{}",
            lost.len(),
            lost.join("\n")
        );
    }

    /// The effect and the status share the footer's line while both fit it; where they do
    /// not, each takes a line of its own, in either order, and neither is cut.
    #[test]
    fn a_status_that_does_not_fit_beside_the_effect_takes_a_line_of_its_own() {
        use super::super::TEST_STATE_SERIAL;
        use pegasus_core::i18n::{format, text};
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let s = test_state();
        for tag in LOCALES {
            pegasus_core::i18n::set_language(Some(tag));
            let mut view = build_view(&s);
            // A short status stands beside the effect, as it always has.
            view.footer_effect = text("menu.effect.now").to_owned();
            view.footer_status = Some(text("status.sharpen_off").to_owned());
            assert!(
                menu_scales().all(|scale| overlay::footer_fit(&view, scale).one_line),
                "locale {tag}"
            );
            let beside = overlay::encode_menu_png(&view, 1.0);
            // A long restart reason paired with a long status or saved-restart note:
            // in English too long for one line together at every scale. Whether a locale's
            // pair shares the line or not, nothing of it is cut.
            let profile_reason = format(
                "menu.effect.start",
                &[&text("setting.start_reason.console_profile")],
            );
            for (status, amber) in [
                (text("status.hdr10_unavailable").to_owned(), false),
                (text("menu.note.saved_restart").to_owned(), true),
            ] {
                view.footer_effect = profile_reason.clone();
                view.footer_status = Some(status);
                view.footer_status_amber = amber;
                for scale in menu_scales() {
                    let fit = overlay::footer_fit(&view, scale);
                    assert!(fit.whole(), "locale {tag} at scale {scale}: {fit:?}");
                    assert!(tag != "en" || !fit.one_line, "scale {scale}: {fit:?}");
                }
                assert_ne!(overlay::encode_menu_png(&view, 1.0), beside, "locale {tag}");
            }
        }
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn portrait_proofs_use_output_scale_and_real_menu_views() {
        let Some(dir) = std::env::var_os("PEGASUS_VISUAL_PROOF_DIR") else {
            return;
        };
        let dir = Path::new(&dir);
        std::fs::create_dir_all(dir).unwrap();
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let render = |s: &SettingsRuntime, name: &str, w, h| {
            let view = build_view(s);
            let scale = overlay::menu_scale(w, h);
            assert!(overlay::footer_fit(&view, scale).whole());
            let png = overlay::encode_menu_png(&view, scale);
            assert_eq!(u32::from_be_bytes(png[20..24].try_into().unwrap()), h);
            std::fs::write(dir.join(format!("f1-{name}-{h}.png")), png).unwrap();
        };
        pegasus_core::i18n::set_language(Some("en"));
        render(&s, "display", 1280, 720);
        render(&s, "display", 1920, 1080);
        handle_menu_actions(&mut s, NEXT_PAGE);
        let idx = on_tab(&s, 1)
            .iter()
            .position(|&i| s.slots[i].spec.target == Target::MenuTransparency)
            .unwrap();
        s.menu.cursor[1] = idx;
        handle_menu_actions(&mut s, CONFIRM);
        for _ in 0..3 {
            handle_menu_actions(&mut s, DOWN);
        }
        render(&s, "transparency", 1920, 1080);
        handle_menu_actions(&mut s, BACK);
        s.menu.tab = TAB_CONTROLS;
        let (walk_row, _) = binding_row(s.menu.view_mode, "walk").unwrap();
        s.menu.cursor[TAB_CONTROLS] = walk_row;
        s.menu.top[TAB_CONTROLS] = walk_row.saturating_sub(2);
        render(&s, "bindings", 3440, 1440);
        pegasus_core::i18n::set_language(Some("de"));
        s.menu.tab = 0;
        s.menu.cursor[0] = on_tab(&s, 0)
            .iter()
            .position(|&i| s.slots[i].spec.key == "upscaler")
            .unwrap();
        render(&s, "de", 1280, 720);
        pegasus_core::i18n::set_language(Some("zh-TW"));
        s.menu.tab = 2;
        s.menu.restart_needed = true;
        render(&s, "zh-TW", 3840, 2160);
        pegasus_core::i18n::set_language(None);
    }

    #[test]
    fn f1_menu_renders_clean_truetype_png_proofs_with_open_dropdown() {
        use super::super::TEST_STATE_SERIAL;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        pegasus_core::i18n::set_language(Some("en"));
        let _ = mouse::reset_defaults();

        let mut s = test_state();
        let png_top9 = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_top9.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Restart highlight proof on Display tab after changing Output resolution.
        let res_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "resolution")
            .unwrap();
        s.menu.cursor[0] = on_tab(&s, 0).iter().position(|&i| i == res_idx).unwrap();
        commit_setting_change(&mut s, res_idx, Some(0)); // 3840x2160 -> marks restart_needed + amber note
        let png_restart = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_restart.starts_with(b"\x89PNG\r\n\x1a\n"));
        s.menu.status_note = None;

        // Exercise the startup shortcut against the same rows used by the renderer.
        select_start_view(&mut s, "dropdown");
        let dropdown = s.menu.dropdown.unwrap();
        let mode_idx = on_tab(&s, 0)[dropdown.row_slot];
        assert_eq!(s.slots[mode_idx].spec.key, "upscaler_mode");
        assert_eq!(dropdown.target, DropdownTarget::Setting(mode_idx));
        let png_dd = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_dd.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Overlay & Graphics tabs.
        s.menu.dropdown = None;
        s.menu.restart_needed = false;
        s.menu.tab = 1;
        let png_overlay = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_overlay.starts_with(b"\x89PNG\r\n\x1a\n"));

        s.menu.tab = 2;
        s.menu.cursor[2] = 0;
        let png_graphics = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_graphics.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Console profile [RESTART] highlighted on the Graphics tab, its text shown.
        let list = on_tab(&s, 2);
        assert!(
            !list.iter().any(|&i| s.slots[i].spec.key == "full_rt"),
            "retired full_rt must not appear on the Graphics tab"
        );
        let pos = list
            .iter()
            .position(|&i| s.slots[i].spec.key == "console_profile")
            .expect("console_profile on Graphics tab");
        s.menu.cursor[2] = pos;
        let png_profile = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_profile.starts_with(b"\x89PNG\r\n\x1a\n"));
        s.menu.cursor[2] = 0;

        // New Tab 4: Controls tab (default top 9, open Profile dropdown, active keybind capture).
        s.menu.tab = TAB_CONTROLS;
        s.menu.top[TAB_CONTROLS] = 0;
        s.menu.cursor[TAB_CONTROLS] = control_position(ControlsEntry::ButtonPrompts);
        let top = build_view(&s);
        let focused = top.rows.iter().find(|row| row.focused).unwrap();
        assert_eq!(focused.label, control_label(ControlsEntry::ButtonPrompts));
        let png_controls_top = overlay::encode_menu_png(&top, 1.25);
        assert!(png_controls_top.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Open Map (`M`) row scrolled into view on Controls tab.
        let (map_row, map_action) = binding_row(s.menu.view_mode, "map").unwrap();
        s.menu.top[TAB_CONTROLS] = map_row.saturating_sub(4);
        s.menu.cursor[TAB_CONTROLS] = map_row;
        let map = build_view(&s);
        let focused = map.rows.iter().find(|row| row.focused).unwrap();
        assert_eq!(
            focused.label,
            control_label(ControlsEntry::Bind(map_action))
        );
        assert_eq!(mouse::CONTROLS[map_action].key, "map");
        let png_controls_map = overlay::encode_menu_png(&map, 1.25);
        assert!(png_controls_map.starts_with(b"\x89PNG\r\n\x1a\n"));

        select_start_view(&mut s, "controls_dropdown");
        let profile = build_view(&s);
        let anchor = profile.dropdown.as_ref().unwrap().row_slot;
        assert!(profile.rows[anchor].focused);
        assert_eq!(
            profile.rows[anchor].label,
            control_label(ControlsEntry::Profile)
        );
        assert_eq!(
            s.menu.dropdown.unwrap().target,
            DropdownTarget::Control(ControlsEntry::Profile)
        );
        let png_controls_dd = overlay::encode_menu_png(&profile, 1.25);
        assert!(png_controls_dd.starts_with(b"\x89PNG\r\n\x1a\n"));

        s.menu.dropdown = None;
        select_start_view(&mut s, "controls_rebind");
        let walk = build_view(&s);
        let action = s.menu.rebind_capture.unwrap().action_idx;
        assert_eq!(mouse::CONTROLS[action].key, "walk");
        let focused = walk.rows.iter().find(|row| row.focused).unwrap();
        assert_eq!(focused.label, control_label(ControlsEntry::Bind(action)));
        assert!(matches!(
            focused.control,
            ControlKind::Keybind {
                capturing: true,
                ..
            }
        ));
        let png_controls_rebind = overlay::encode_menu_png(&walk, 1.25);
        assert!(png_controls_rebind.starts_with(b"\x89PNG\r\n\x1a\n"));

        if let Some(dir) = std::env::var_os("PEGASUS_VISUAL_PROOF_DIR") {
            let dir = Path::new(&dir);
            std::fs::create_dir_all(dir).expect("create visual proof dir");
            std::fs::write(dir.join("menu_f1_display_top9.png"), &png_top9)
                .expect("write top9 png");
            std::fs::write(dir.join("menu_f1_display_restart.png"), &png_restart)
                .expect("write restart png");
            std::fs::write(dir.join("menu_f1_display_dropdown.png"), &png_dd)
                .expect("write dropdown png");
            std::fs::write(dir.join("menu_f1_overlay.png"), &png_overlay)
                .expect("write overlay tab png");
            std::fs::write(dir.join("menu_f1_graphics.png"), &png_graphics)
                .expect("write graphics tab png");
            std::fs::write(dir.join("menu_f1_graphics_profile.png"), &png_profile)
                .expect("write profile png");
            std::fs::write(dir.join("menu_f1_controls_top.png"), &png_controls_top)
                .expect("write controls top png");
            std::fs::write(dir.join("menu_f1_controls_map.png"), &png_controls_map)
                .expect("write controls map png");
            std::fs::write(dir.join("menu_f1_controls_dropdown.png"), &png_controls_dd)
                .expect("write controls dropdown png");
            std::fs::write(
                dir.join("menu_f1_controls_rebind.png"),
                &png_controls_rebind,
            )
            .expect("write controls rebind png");
        }
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn refresh_if_open_updates_early_start_menu_badges_once_hooks_mark_live() {
        use super::super::TEST_STATE_SERIAL;
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        pegasus_core::i18n::set_language(Some("en"));
        let mut s = test_state();
        s.live_hooks = false;
        let pre_hook = build_view(&s);
        let fps_label = pegasus_core::i18n::text("setting.frame_rate.label");
        let fps_cap_pre = pre_hook.rows.iter().find(|r| r.label == fps_label).unwrap();
        assert_eq!(fps_cap_pre.badge, BadgeKind::Restart);

        s.live_hooks = true;
        refresh_if_open(&s);
        let post_hook = build_view(&s);
        let fps_cap_post = post_hook
            .rows
            .iter()
            .find(|r| r.label == fps_label)
            .unwrap();
        assert_eq!(fps_cap_post.badge, BadgeKind::Live);
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn save_and_restart_from_mouse_down_and_input_never_relocks_state() {
        use super::super::{LAST_RESTART_CAPTURE, TEST_STATE_SERIAL};
        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        let path = s.path.clone();
        let res_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "resolution")
            .unwrap();
        commit_setting_change(&mut s, res_idx, Some(0)); // 3840x2160
        let _ = std::fs::remove_file(&path); // Prove Save & Restart itself flushes to disk.

        let layout = compute_layout(&build_view(&s));
        let rb = layout.restart_btn;
        let click_x = rb.x + rb.w / 2;
        let click_y = rb.y + rb.h / 2;

        // 1. Mouse click Save & Restart while STATE is populated (would deadlock if guard stayed held).
        MENU_VISIBLE_FLAG.store(true, Ordering::Release);
        *lock_runtime() = Some(s);
        *LAST_RESTART_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        on_mouse_down(click_x, click_y);
        assert!(
            LAST_RESTART_CAPTURE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .is_some(),
            "on_mouse_down Save & Restart must trigger unlocked restart handoff"
        );
        assert!(!is_open(), "menu closes cleanly after restart handoff");
        let saved = std::fs::read_to_string(&path).expect("settings.ini flushed to disk");
        assert!(
            saved.contains("resolution = 3840x2160"),
            "saved INI: {saved}"
        );

        // 2. Keyboard/gamepad RESTART (F3 / Y) through public input() also drops STATE before restarting.
        {
            let mut rt_guard = lock_runtime();
            let rt = rt_guard.as_mut().unwrap();
            rt.menu.visible = true;
            rt.menu.held = 0;
        }
        MENU_VISIBLE_FLAG.store(true, Ordering::Release);
        let _ = std::fs::remove_file(&path);
        assert!(input(RESTART, true));
        assert!(
            LAST_RESTART_CAPTURE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .is_some(),
            "input(RESTART) must trigger unlocked restart handoff"
        );
        assert!(!is_open(), "menu closes cleanly after F3/Y restart handoff");
        assert!(path.is_file(), "input(RESTART) flushed settings.ini");

        // 3. Error path keeps menu open and displays note cleanly without holding lock across save().
        let missing_dir = path
            .with_file_name("missing_restart_dir_nonexistent")
            .join("settings.ini");
        {
            let mut rt_guard = lock_runtime();
            let rt = rt_guard.as_mut().unwrap();
            rt.menu.visible = true;
            rt.menu.held = 0;
            rt.path = missing_dir;
        }
        MENU_VISIBLE_FLAG.store(true, Ordering::Release);
        on_mouse_down(click_x, click_y);
        assert!(
            LAST_RESTART_CAPTURE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .is_none(),
            "failed flush must not trigger restart"
        );
        assert!(is_open(), "menu stays open so user sees error note");
        {
            let rt_guard = lock_runtime();
            let note = rt_guard
                .as_ref()
                .unwrap()
                .menu
                .status_note
                .as_deref()
                .unwrap_or_default();
            assert!(
                note.starts_with("failed to write "),
                "unexpected note: {note}"
            );
        }

        *lock_runtime() = None;
        clear_overlay_flags();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn close_suppression_releases_on_key_up_ignores_new_keys_and_times_out() {
        let base_t = Instant::now();
        let mut active_guard = Some(CloseHold::start(TOGGLE, 0x3, &[0x70], base_t));
        let mid_step = step_post_close_guard(
            &mut active_guard,
            TOGGLE,
            0x3,
            &[0x70],
            base_t + Duration::from_millis(50),
        );
        assert_eq!(mid_step, (true, false));

        // Once close-time inputs release, unrelated pad bits and keys pass straight through.
        let release_step = step_post_close_guard(
            &mut active_guard,
            0,
            0x4,
            b"W",
            base_t + Duration::from_millis(80),
        );
        assert_eq!(release_step, (false, false));
        assert!(active_guard.is_none());

        // Permanently held close input still expires at SWALLOW_MAX.
        let mut jammed = Some(CloseHold::start(TOGGLE, 0, &[0x70], base_t));
        let expired_step =
            step_post_close_guard(&mut jammed, TOGGLE, 0, &[0x70], base_t + SWALLOW_MAX);
        assert_eq!(expired_step, (false, true));
        assert!(jammed.is_none());
    }

    #[test]
    fn timecycle_dials_appear_live_with_console_default_and_reset_cleanly() {
        use pegasus_game::timecycle::TimecycleDial;

        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pegasus_core::i18n::set_language(Some("en"));
        crate::timecycle::reset_all();
        crate::timecycle::set_hook_state(true, false);

        let mut s = test_state();
        for dial in TimecycleDial::ALL {
            let idx = s
                .slots
                .iter()
                .position(|o| o.spec.target == Target::Timecycle(dial))
                .unwrap_or_else(|| panic!("missing menu slot for {}", dial.key()));
            let slot = &s.slots[idx];
            assert_eq!(badge_for(slot, true, true).0, BadgeKind::Live);
            let items = dropdown_items(slot, &s.menu, false, None);
            assert_eq!(
                items[0],
                pegasus_core::i18n::text("menu.choice.console_default")
            );

            commit_setting_change(&mut s, idx, Some(0));
            assert!(crate::timecycle::get_dial(dial).is_some());
            assert!(!s.menu.restart_needed);
        }

        // Reset Display, Graphics, and Advanced tabs -> all 8 dials return to Console Default.
        for tab in [0usize, 2, 3] {
            s.menu.tab = tab;
            reset_active_tab(&mut s);
        }
        assert!(!crate::timecycle::has_active_overrides());
        assert!(crate::timecycle::snapshot().is_all_default());

        crate::timecycle::set_hook_state(false, false);
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn f1_exit_game_peek_simple_advanced_pills_banner_and_export_preset_work_cleanly() {
        let _serial = super::super::TEST_STATE_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pegasus_core::i18n::set_language(Some("en"));
        let mut s = test_state();

        // 1. Per-row status pills distinguish Live (`When::Now`), ResetsFrame (`When::Reset`),
        // and Restart (`When::Start`).
        let mut saw_live = false;
        let mut saw_reset = false;
        let mut saw_restart = false;
        for slot in &s.slots {
            let (kind, text) = badge_for(slot, true, true);
            assert!(!text.is_empty());
            match kind {
                BadgeKind::Live => saw_live = true,
                BadgeKind::ResetsFrame => saw_reset = true,
                BadgeKind::Restart => saw_restart = true,
                BadgeKind::Bind => {}
            }
        }
        assert!(saw_live, "expected at least one Live setting");
        assert!(saw_reset, "expected at least one Resets frame setting");
        assert!(saw_restart, "expected at least one Restart setting");

        // 2. Simple / Advanced header pill toggles view density & clamps scroll safely.
        let adv_count = on_tab(&s, 0).len();
        let adv_ctrl_count = tab_row_count(&s, TAB_CONTROLS);
        let view_adv = build_view(&s);
        assert!(!view_adv.view_mode_simple);
        let layout_adv = compute_layout(&view_adv);
        let mode_btn = layout_adv.view_mode_btn;
        assert_eq!(
            apply_mouse_down_action(
                &mut s,
                mode_btn.x + mode_btn.w / 2,
                mode_btn.y + mode_btn.h / 2
            ),
            MouseDownAction::Redraw
        );
        let view_simple = build_view(&s);
        assert!(view_simple.view_mode_simple);
        assert!(on_tab(&s, 0).len() < adv_count);
        assert!(tab_row_count(&s, TAB_CONTROLS) < adv_ctrl_count);
        // Toggle back to Advanced cleanly.
        toggle_view_mode(&mut s);
        assert_eq!(s.menu.view_mode, MenuViewMode::Advanced);

        // 3. Hold Space to peek toggles overlay peek on press and clears on release / close.
        assert!(!overlay::is_menu_peeking());
        assert!(!update_special_vks(&mut s, &[], &[VK_SPACE]));
        assert!(s.menu.peeking);
        assert!(overlay::is_menu_peeking());
        // Releasing Space exits peek cleanly.
        assert!(!update_special_vks(&mut s, &[VK_SPACE], &[]));
        assert!(!s.menu.peeking);
        assert!(!overlay::is_menu_peeking());

        // 4. Exit Game button click + F4 keyboard shortcut both trigger clean ExitGame action.
        let view_now = build_view(&s);
        let layout_now = compute_layout(&view_now);
        let exit_r = layout_now.exit_btn;
        assert_eq!(
            apply_mouse_down_action(&mut s, exit_r.x + exit_r.w / 2, exit_r.y + exit_r.h / 2),
            MouseDownAction::ExitGame
        );
        assert!(update_special_vks(&mut s, &[], &[VK_F4]));
        // Held F4 does not double-fire on repeat frame.
        assert!(!update_special_vks(&mut s, &[VK_F4], &[VK_F4]));

        // 5. Pending-restart banner appears when a restart-required setting is modified
        // and renders cleanly within footer_fit at every scale.
        assert!(build_view(&s).restart_banner.is_none());
        let res_idx = s
            .slots
            .iter()
            .position(|o| o.spec.key == "resolution")
            .expect("resolution slot");
        commit_setting_change(&mut s, res_idx, Some(1));
        let view_restart = build_view(&s);
        assert!(view_restart.restart_needed);
        assert!(
            view_restart
                .restart_banner
                .as_deref()
                .is_some_and(|b| b.contains("1"))
        );
        for scale in menu_scales() {
            assert!(overlay::footer_fit(&view_restart, scale).whole());
        }
        let png = overlay::encode_menu_png(&view_restart, 1.0);
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 6. Export Preset writes a valid preset INI file atomically to `presets/`.
        let isolated_dir =
            std::env::temp_dir().join(format!("pegasus_preset_export_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&isolated_dir);
        std::fs::create_dir_all(&isolated_dir).expect("create isolated test dir");
        let orig_path = std::mem::replace(&mut s.path, isolated_dir.join("settings.ini"));
        let export_r = compute_layout(&view_restart).export_btn;
        assert_eq!(
            apply_mouse_down_action(
                &mut s,
                export_r.x + export_r.w / 2,
                export_r.y + export_r.h / 2
            ),
            MouseDownAction::Redraw
        );
        let presets_dir = isolated_dir.join("presets");
        let exported: Vec<_> = std::fs::read_dir(&presets_dir)
            .expect("presets dir created")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .collect();
        assert!(!exported.is_empty(), "expected exported preset INI");
        let content = std::fs::read_to_string(&exported[0]).expect("read exported preset");
        assert!(content.contains("# PegasusVI Exported Preset"));
        assert!(content.contains("resolution = "));

        let _ = std::fs::remove_dir_all(&isolated_dir);
        let _ = std::fs::remove_file(&orig_path);
        pegasus_core::i18n::set_language(None);
    }

    #[test]
    fn solarius_gi_in_graphics_tab_cycles_modes_live_and_fits_all_locales() {
        use super::super::TEST_STATE_SERIAL;
        use pegasus_gpu::rt_solarius::{self, SolariusMode};

        let _serial = TEST_STATE_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = test_state();
        s.menu.tab = 2;

        // Both views keep Solarius GI immediately after Ray Tracing.
        let solarius_position = |s: &SettingsRuntime| {
            let list = on_tab(s, 2);
            let pos = list
                .iter()
                .position(|&i| s.slots[i].spec.key == "solarius_gi")
                .unwrap();
            assert_eq!(s.slots[list[pos - 1]].spec.key, "ray_tracing");
            pos
        };
        let sol_adv_pos = solarius_position(&s);
        s.menu.view_mode = MenuViewMode::Simple;
        solarius_position(&s);

        // Locate slot and focus it in Advanced mode.
        s.menu.view_mode = MenuViewMode::Advanced;
        let list = on_tab(&s, 2);
        let opt_idx = list[sol_adv_pos];
        s.menu.cursor[2] = sol_adv_pos;
        s.menu.top[2] = sol_adv_pos.saturating_sub(VISIBLE_ROWS - 1);
        assert!(!is_toggle_setting(s.slots[opt_idx].spec));
        assert_eq!(
            dropdown_items(&s.slots[opt_idx], &s.menu, false, None)[1..],
            ["Off", "High (2-Bounce)", "Overdrive (4-Bounce)"]
        );

        // Cycle Off -> High -> Overdrive -> Off live (When::Now).
        for (dd_idx, expected_mode, expected_label) in [
            (1usize, SolariusMode::Off, "Off"),
            (2usize, SolariusMode::High, "High (2-Bounce)"),
            (3usize, SolariusMode::Overdrive, "Overdrive (4-Bounce)"),
            (1usize, SolariusMode::Off, "Off"),
        ] {
            select_dropdown_item(&mut s, opt_idx, dd_idx);
            assert_eq!(rt_solarius::mode(), expected_mode);
            let view = build_view(&s);
            assert!(view.footer_effect_is_live);
            assert_eq!(
                live_display_text(&s.slots[opt_idx], &s.menu),
                expected_label
            );
            let expected_status = rt_solarius::status_text();
            assert_eq!(
                view.footer_status.as_deref(),
                (!expected_status.is_empty()).then_some(expected_status.as_str())
            );
            if expected_mode == SolariusMode::Off {
                assert!(view.footer_status.is_none());
            } else {
                assert!(view.footer_status.is_some());
            }
        }

        // Verify localized label/about and all live status strings fit footer across all 7 locales & 8 scales.
        let mut en_about = String::new();
        let all_statuses = [
            "Active (High, 2-Bounce)",
            "Active (Overdrive, 4-Bounce)",
            "Armed (High, 2-Bounce)",
            "Armed (Overdrive, 4-Bounce)",
            "Requires Ray Tracing ON",
            "Requires DXR 1.1+",
        ];
        for tag in LOCALES {
            pegasus_core::i18n::set_language(Some(tag));
            let label = setting_label(s.slots[opt_idx].spec);
            let about = setting_about(s.slots[opt_idx].spec);
            if tag == "en" {
                assert_eq!(label, "Solarius RT Overdrive");
                en_about = about.to_owned();
            } else {
                assert_ne!(about, en_about, "{tag}: about fell back to English");
            }
            let mut view = build_view(&s);
            for status in all_statuses {
                view.footer_status = Some(status.to_owned());
                for scale in menu_scales() {
                    let fit = overlay::footer_fit(&view, scale);
                    assert!(
                        fit.whole(),
                        "{tag} scale {scale} clipped for status {status:?}: {fit:?}"
                    );
                }
            }
        }

        rt_solarius::set_mode(SolariusMode::Off);
        pegasus_core::i18n::set_language(None);
        let _ = std::fs::remove_file(&s.path);
    }
}
