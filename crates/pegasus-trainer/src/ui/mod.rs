//! 6-tab Obsidian & Gold Cheat & Director Menu controller:
//! - Tab 0: Player (Jason & Lucia)
//! - Tab 1: Teleports (The Vault Nightclub + Landmarks + Waypoint + Custom Saved Coords)
//! - Tab 2: Vehicles (361 Categorized 1.0.2.1 Vehicles + Search + Modifiers)
//! - Tab 3: Weapons (Validated 1.0.2.1 Arsenal + Search + Combat Cheats)
//! - Tab 4: World (Weather, Time, Gravity, Freecam, Ghost Observer, Bodyguards, NPC Inspector)
//! - Tab 5: Settings (Hotkey, Controller Chord, Theme, Scale, Position, Diagnostics, INI)

mod crest;
pub mod draw;
pub mod font;
mod motion;
pub mod render;
#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::time::{Duration, Instant};

use crate::catalog::{
    self, BRAKE_MODES, COLLECTIBLES, CRIMINAL_TEMPERAMENTS, FEATURED_TELEPORTS, KEYPAD_CODES,
    LEONIDA_LANDMARKS, PED_MODELS, QUICK_MORPH_MODELS, TELEPORT_CATEGORIES, VEHICLE_CATEGORIES,
    VEHICLES, WEAPON_IMPACT_MODES, WEATHER_PRESETS,
};
use crate::config::{
    self, HOTKEY_CHOICES, PositionMode, SCALE_CHOICES, SavedWaypoint, ThemeKind, TrainerPrefs,
};
use crate::hash;
use crate::host_bridge::{self, ModInputSnapshot};
use crate::rage::features::{self, CheatToggles, TelemetrySnapshot, TrainerCommand};
use crate::rage::script_hook;

use render::{HitTarget, Layout, MenuGeometry, MenuViewModel, RowControl, UiRowView};

const TABS: &[&str] = &[
    "Player",
    "Teleports",
    "Vehicles",
    "Weapons",
    "World",
    "Settings",
];

// GameInput gamepad button bits (matching `crates/pegasus-hle/src/modules/gameinput.rs`)
const PAD_A: u32 = 1 << 2;
const PAD_B: u32 = 1 << 3;
const PAD_UP: u32 = 1 << 6;
const PAD_DOWN: u32 = 1 << 7;
const PAD_LEFT: u32 = 1 << 8;
const PAD_RIGHT: u32 = 1 << 9;
const PAD_LB: u32 = 1 << 10;
const PAD_RB: u32 = 1 << 11;

#[derive(Clone)]
enum RowAction {
    None,
    // Player
    ToggleGod,
    ToggleFastRegen,
    ToggleNeverWanted,
    WantedLevel,
    ClearWanted,
    ToggleStamina,
    ToggleFocus,
    ToggleInvisible,
    ToggleSeeThrough,
    ToggleNoRagdoll,
    ToggleFreezePlayer,
    ToggleFirstPerson,
    ToggleNoClip,
    NoClipSpeed,
    SuperRunMult,
    SuperJumpMult,
    HealArmor,
    CashWalletAdd(i64),
    CashWalletSet(i64),
    CashBankAdd(i64),
    Relationship,
    CriminalMode,
    JasonStat(usize),
    JasonMaxStats,
    LuciaStat(usize),
    LuciaMaxStats,
    EquipBodyArmorVest,
    MorphQuick(usize),
    RestoreStoryChar,
    // Teleports & Collectibles
    TeleportCategory,
    TeleportWaypoint,
    SaveCurrentWaypoint,
    UndoTeleport,
    NudgeForward,
    NudgeUp,
    TeleportFeatured(usize),
    TeleportSaved(usize),
    DeleteSaved(usize),
    TeleportCollectible(usize),
    TeleportLeonida(usize),
    // Vehicles
    VehicleCategory,
    ToggleSpawnInside,
    ToggleDespawnPrev,
    ToggleVehGod,
    ToggleVehAutoRepair,
    VehSpeedMult,
    VehGrip,
    VehBrakeMode,
    VehJumpHeight,
    VehHop,
    ToggleVehInfFuel,
    ToggleVehDoors,
    AutoDriveWaypoint,
    AutoDriveWander,
    AutoDriveStop,
    ToggleHornBoost,
    ToggleSeatbelt,
    RepairWashVeh,
    FlipVeh,
    BringNearestVeh,
    DeleteVeh,
    SpawnVehicle(usize),
    // Weapons
    GiveTacticalLoadout,
    ToggleInfAmmo,
    ToggleNoReload,
    WeaponImpactMode,
    ToggleExplosiveMelee,
    ToggleOneHit,
    RefillAmmo,
    GiveWeapon { hash: u32, name: String },
    // World & Director
    WeatherSelect,
    ToggleFreezeWeather,
    ReleaseWeather,
    SnowLevel,
    ClockHour,
    ClockMin,
    ClockPreset(i32),
    ToggleFreezeTime,
    TimeScale,
    ToggleMoonGravity,
    ToggleFreezeWorld,
    NukeWaypoint,
    ToggleFreecam,
    FreecamSpeed,
    FreecamFov,
    ToggleGhostObserver,
    MovePlayerToCam,
    SpawnBodyguard(usize),
    DismissBodyguards,
    SpawnPedModel(usize),
    NpcHeal,
    NpcFreeze,
    NpcPlayAs,
    NpcDelete,
    ClearRadius,
    ClearArea(u8),
    TrafficDensity,
    PedDensity,
    RevealMap,
    // Settings & Keypad Reference
    PrefHotkey,
    PrefControllerChord,
    PrefTheme,
    PrefPosition,
    PrefScale,
    SavePrefs,
    ReloadPrefs,
    ShowKeypadCode(usize),
}

struct MenuEntry {
    label: String,
    tag: Option<&'static str>,
    tag_emerald: bool,
    control: RowControl,
    desc: String,
    action: RowAction,
}

pub struct TrainerUi {
    open: bool,
    dirty: bool,
    tab: usize,
    cursor: [usize; 6],
    scroll: [usize; 6],
    hover: HitTarget,
    motion: motion::Motion,
    view: Option<MenuViewModel>,
    geometry: Option<MenuGeometry>,
    scratch_surface: draw::Surface,
    // Filters & selections
    search_active: bool,
    search_queries: [String; 6],
    tp_cat_idx: usize,
    veh_cat_idx: usize,
    // Saved prefs, custom waypoints & collectibles progress
    prefs: TrainerPrefs,
    waypoints: Vec<SavedWaypoint>,
    collected: HashSet<String>,
    // Edge-detection state
    prev_keys: [bool; 256],
    prev_pad: u32,
    prev_lclick_seq: u32,
    prev_rclick_seq: u32,
    prev_wheel_accum: i32,
    last_output_size: (u32, u32),
    last_toast_seq: u64,
    last_refresh: Instant,
    auto_open_pending: bool,
}

impl TrainerUi {
    pub fn new() -> Self {
        let prefs = config::load_prefs();
        let waypoints = config::load_waypoints();
        let collected = config::load_collected();
        features::with_toggles(|t| {
            t.spawn_inside_vehicle = prefs.spawn_inside_vehicle;
            t.despawn_prev_vehicle = prefs.despawn_prev_vehicle;
            t.noclip_speed = prefs.noclip_speed;
            t.freecam_speed = prefs.freecam_speed;
        });

        let open_on_boot =
            std::env::var_os("PEGASUS_TRAINER_OPEN_ON_BOOT").is_some_and(|v| v == "1");
        let open_tab = std::env::var("PEGASUS_TRAINER_OPEN_TAB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.min(TABS.len() - 1))
            .unwrap_or(0);

        if open_on_boot {
            host_bridge::log_line(&format!(
                "ui: PEGASUS_TRAINER_OPEN_ON_BOOT=1 armed (tab={open_tab})"
            ));
        }

        Self::with_state(prefs, waypoints, collected, open_tab, open_on_boot)
    }

    fn with_state(
        prefs: TrainerPrefs,
        waypoints: Vec<SavedWaypoint>,
        collected: HashSet<String>,
        open_tab: usize,
        open_on_boot: bool,
    ) -> Self {
        Self {
            open: false,
            dirty: true,
            tab: open_tab,
            cursor: [0; 6],
            scroll: [0; 6],
            hover: HitTarget::None,
            motion: motion::Motion::default(),
            view: None,
            geometry: None,
            scratch_surface: draw::Surface::new(0, 0, [0, 0, 0]),
            search_active: false,
            search_queries: Default::default(),
            tp_cat_idx: 0,
            veh_cat_idx: 0,
            prefs,
            waypoints,
            collected,
            prev_keys: [false; 256],
            prev_pad: 0,
            prev_lclick_seq: 0,
            prev_rclick_seq: 0,
            prev_wheel_accum: 0,
            last_output_size: (0, 0),
            last_toast_seq: 0,
            last_refresh: Instant::now(),
            auto_open_pending: open_on_boot,
        }
    }

    pub fn tick(&mut self) {
        self.tick_input(host_bridge::poll_input());
    }

    fn tick_input(&mut self, snap: ModInputSnapshot) {
        // F1 owns the frame. Dismiss once, then consume edges until F1 yields.
        // Keep the selection and filters for the next deliberate trainer open.
        if snap.settings_menu_open() {
            if self.open {
                self.dismiss();
            }
            self.record_input_edges(&snap);
            return;
        }

        let tel = features::telemetry_snapshot();
        let was_open = self.open;
        let now = Instant::now();
        // Automated verification open trigger (strictly opt-in via PEGASUS_TRAINER_OPEN_ON_BOOT=1).
        // Waits until `tel.in_world` is true so boot/account-picker prompts are never blocked.
        if self.auto_open_pending && tel.in_world {
            self.auto_open_pending = false;
            self.open = true;
            self.dirty = true;
            host_bridge::log_line("ui: auto-opened F5 Cheat & Director Menu in live 3D world");
        }

        let hk = self.prefs.hotkey_vk();
        let hk_down = snap.has_key(hk)
            || (!snap.hidden_window() && host_bridge::async_key_down(i32::from(hk)));
        let chord_down = self.prefs.controller_chord
            && (snap.pad_buttons & (PAD_RB | PAD_LEFT)) == (PAD_RB | PAD_LEFT);
        let prev_chord = (self.prev_pad & (PAD_RB | PAD_LEFT)) == (PAD_RB | PAD_LEFT);
        if (hk_down && !self.prev_keys[hk as usize]) || (chord_down && !prev_chord) {
            self.open = !self.open;
            self.search_active = false;
            self.dirty = true;
        }

        if !self.open {
            if was_open {
                self.dismiss();
            }
            self.record_input_edges(&snap);
            return;
        }

        host_bridge::sync_input_capture(true);
        let output = host_bridge::output_size();
        if !was_open {
            // Consume the opening chord so RB + Left cannot also activate the next tab.
            self.motion.opened = Some(now);
        } else {
            let hit = self.pointer(&snap, output, host_bridge::mod_overlay_rect());
            host_bridge::set_cursor_hand(hit != HitTarget::None);
            if self.hover != hit {
                self.hover = hit;
                self.motion.hover = Some(now);
                self.dirty = true;
            }
            let input = snap
                .keys
                .iter()
                .take(snap.key_count as usize)
                .any(|&vk| !self.prev_keys[vk as usize])
                || snap.pad_buttons & !self.prev_pad != 0
                || snap.mouse_lclick_seq != self.prev_lclick_seq
                || snap.mouse_rclick_seq != self.prev_rclick_seq
                || snap.mouse_wheel_accum != self.prev_wheel_accum;
            if input {
                let toggles = features::toggles_snapshot();
                let entries = self.build_entries(&toggles, &tel);
                self.handle_navigation(&snap, &entries, &toggles, &tel);
            }
        }
        self.record_input_edges(&snap);
        if !self.open {
            self.dismiss();
            return;
        }

        let resized = output != self.last_output_size;
        self.last_output_size = output;
        // Sample live values at 4 Hz. Idle panels keep the submitted RGB bitmap.
        let mut refresh = resized;
        if self.dirty
            || resized
            || tel.status_seq != self.last_toast_seq
            || now.duration_since(self.last_refresh) >= Duration::from_millis(250)
        {
            let current = features::telemetry_snapshot();
            let entries = self.build_entries(&features::toggles_snapshot(), &current);
            refresh |= self.update_view(&entries, &current, now);
        }
        if let Some((x, y)) = self.paint_scratch(now, refresh) {
            host_bridge::submit_overlay_rgb(
                &self.scratch_surface.rgb,
                self.scratch_surface.width,
                self.scratch_surface.height,
                render::MENU_MODE,
                x,
                y,
            );
        }
    }

    fn dismiss(&mut self) {
        self.open = false;
        self.view = None;
        self.geometry = None;
        self.scratch_surface = draw::Surface::new(0, 0, [0, 0, 0]);
        self.hover = HitTarget::None;
        self.motion = motion::Motion::default();
        self.search_active = false;
        host_bridge::clear_overlay();
        host_bridge::set_cursor_hand(false);
        host_bridge::sync_input_capture(false);
    }

    fn layout(&self) -> Layout {
        Layout::new(self.last_output_size, self.prefs.scale_override())
    }

    fn visible(&self) -> usize {
        self.layout()
            .capacity(Self::search_enabled_for_tab(self.tab))
    }

    fn update_view(
        &mut self,
        entries: &[MenuEntry],
        tel: &TelemetrySnapshot,
        now: Instant,
    ) -> bool {
        self.move_cursor(entries, 0);
        if self.cursor[self.tab] != self.motion.pressed_index {
            self.motion.press = None;
        }
        let vm = self.build_view_model(entries, tel);
        self.last_refresh = now;
        self.dirty = false;
        if tel.status_seq != self.last_toast_seq && !vm.footer_toast.is_empty() {
            self.motion.toast = Some(now);
        }
        self.last_toast_seq = tel.status_seq;
        if let Some(old) = &self.view {
            if old == &vm {
                return false;
            }
            if old.active_tab != vm.active_tab {
                self.motion.previous_tab = old.active_tab;
                self.motion.tab = Some(now);
                self.motion.focus = None;
                self.motion.press = None;
            } else {
                let before = old.rows.iter().position(|r| r.focused);
                if before != vm.rows.iter().position(|r| r.focused) {
                    self.motion.previous_slot = before;
                    self.motion.focus = Some(now);
                }
            }
            if old.search_active != vm.search_active {
                self.motion.search = Some(now);
            }
        }
        self.view = Some(vm);
        true
    }

    fn paint_scratch(&mut self, now: Instant, refresh: bool) -> Option<(i32, i32)> {
        if !self.open || (!refresh && !self.motion.active()) {
            return None;
        }
        let layout = self.layout();
        let frame = self.motion.sample(now, self.tab);
        let vm = self.view.as_ref()?;
        let geo = render::compute_geometry(vm, layout, frame);
        render::render_menu_into(vm, &geo, frame, &mut self.scratch_surface);
        let (x, y) = layout.origin(self.last_output_size, self.prefs.position);
        self.geometry = Some(geo);
        Some((x, y))
    }

    #[cfg(test)]
    fn paint(&mut self, now: Instant, refresh: bool) -> Option<(draw::Surface, i32, i32)> {
        let (x, y) = self.paint_scratch(now, refresh)?;
        Some((self.scratch_surface.clone(), x, y))
    }

    fn pointer(
        &self,
        snap: &ModInputSnapshot,
        output: (u32, u32),
        bounds: Option<(i32, i32, u32, u32)>,
    ) -> HitTarget {
        let (Some(vm), Some(geo), Some((x, y, w, h))) = (&self.view, &self.geometry, bounds) else {
            return HitTarget::None;
        };
        if snap.client_w == 0 || snap.client_h == 0 || w == 0 || h == 0 {
            return HitTarget::None;
        }
        let project = |v: i32, client: u32, out: u32, start: i32, span: u32, bitmap: u32| {
            let local = f64::from(v) * f64::from(out) / f64::from(client) - f64::from(start);
            (local * f64::from(bitmap) / f64::from(span)).floor() as i32
        };
        render::hit_test(
            vm,
            geo,
            project(
                snap.mouse_x,
                snap.client_w,
                output.0,
                x,
                w,
                geo.layout.width,
            ),
            project(
                snap.mouse_y,
                snap.client_h,
                output.1,
                y,
                h,
                geo.layout.height,
            ),
        )
    }

    fn record_input_edges(&mut self, snap: &ModInputSnapshot) {
        self.prev_keys = [false; 256];
        let n = (snap.key_count as usize).min(snap.keys.len());
        for &vk in &snap.keys[..n] {
            self.prev_keys[vk as usize] = true;
        }
        // Also sample hotkey/navigation keys directly when visible window isn't hidden.
        if !snap.hidden_window() {
            let hk = self.prefs.hotkey_vk();
            if host_bridge::async_key_down(i32::from(hk)) {
                self.prev_keys[hk as usize] = true;
            }
        }
        self.prev_pad = snap.pad_buttons;
        self.prev_lclick_seq = snap.mouse_lclick_seq;
        self.prev_rclick_seq = snap.mouse_rclick_seq;
        self.prev_wheel_accum = snap.mouse_wheel_accum;
    }

    fn key_pressed(&self, snap: &ModInputSnapshot, vk: u8) -> bool {
        snap.has_key(vk) && !self.prev_keys[vk as usize]
    }

    fn pad_pressed(&self, snap: &ModInputSnapshot, bit: u32) -> bool {
        (snap.pad_buttons & bit) != 0 && (self.prev_pad & bit) == 0
    }

    fn search_enabled_for_tab(tab: usize) -> bool {
        matches!(tab, 1..=4)
    }

    fn handle_navigation(
        &mut self,
        snap: &ModInputSnapshot,
        entries: &[MenuEntry],
        toggles: &CheatToggles,
        tel: &TelemetrySnapshot,
    ) {
        let visible = self.visible();
        self.move_cursor(entries, 0);

        // Handle search typing mode first
        if self.search_active && Self::search_enabled_for_tab(self.tab) {
            if self.key_pressed(snap, 0x1B)
                || self.key_pressed(snap, 0x0D)
                || self.pad_pressed(snap, PAD_B)
                || self.pad_pressed(snap, PAD_A)
            {
                self.search_active = false;
                self.dirty = true;
                return;
            }
            if self.key_pressed(snap, 0x08) {
                self.search_queries[self.tab].pop();
                self.cursor[self.tab] = 0;
                self.scroll[self.tab] = 0;
                self.dirty = true;
            }
            let n = (snap.key_count as usize).min(snap.keys.len());
            for &vk in &snap.keys[..n] {
                if self.prev_keys[vk as usize] {
                    continue;
                }
                let ch = match vk {
                    b'A'..=b'Z' => Some((vk + 32) as char),
                    b'0'..=b'9' => Some(vk as char),
                    0x20 => Some(' '),
                    0xBD => Some('-'),
                    _ => None,
                };
                if let Some(c) = ch
                    && self.search_queries[self.tab].len() < 32
                {
                    self.search_queries[self.tab].push(c);
                    self.cursor[self.tab] = 0;
                    self.scroll[self.tab] = 0;
                    self.dirty = true;
                }
            }
            // Still allow clicking outside search box with mouse
        } else {
            // Close on Escape or Pad B
            if self.key_pressed(snap, 0x1B) || self.pad_pressed(snap, PAD_B) {
                self.open = false;
                return;
            }

            // Activate search on '/' (VK_OEM_2 = 0xBF)
            if Self::search_enabled_for_tab(self.tab) && self.key_pressed(snap, 0xBF) {
                self.search_active = true;
                self.dirty = true;
                return;
            }

            // Tab switching: Tab / Q / E / LB / RB
            if self.key_pressed(snap, 0x09)
                || self.key_pressed(snap, b'E')
                || self.pad_pressed(snap, PAD_RB)
            {
                self.tab = (self.tab + 1) % TABS.len();
                self.search_active = false;
                self.dirty = true;
                return;
            }
            if self.key_pressed(snap, b'Q') || self.pad_pressed(snap, PAD_LB) {
                self.tab = (self.tab + TABS.len() - 1) % TABS.len();
                self.search_active = false;
                self.dirty = true;
                return;
            }

            // Up / Down navigation (skipping section headers)
            if self.key_pressed(snap, 0x26)
                || self.key_pressed(snap, b'W')
                || self.pad_pressed(snap, PAD_UP)
            {
                self.move_cursor(entries, -1);
                self.dirty = true;
            }
            if self.key_pressed(snap, 0x28)
                || self.key_pressed(snap, b'S')
                || self.pad_pressed(snap, PAD_DOWN)
            {
                self.move_cursor(entries, 1);
                self.dirty = true;
            }
            if self.key_pressed(snap, 0x21) {
                self.move_cursor(entries, -(visible as isize));
                self.dirty = true;
            }
            if self.key_pressed(snap, 0x22) {
                self.move_cursor(entries, visible as isize);
                self.dirty = true;
            }

            // Left / Right / Enter / Pad A activation
            if let Some(focused) = entries.get(self.cursor[self.tab]) {
                if self.key_pressed(snap, 0x25)
                    || self.key_pressed(snap, b'A')
                    || self.pad_pressed(snap, PAD_LEFT)
                {
                    self.activate_action(&focused.action, -1, toggles, tel);
                    self.dirty = true;
                } else if self.key_pressed(snap, 0x27)
                    || self.key_pressed(snap, b'D')
                    || self.pad_pressed(snap, PAD_RIGHT)
                {
                    self.activate_action(&focused.action, 1, toggles, tel);
                    self.dirty = true;
                } else if self.key_pressed(snap, 0x0D)
                    || self.key_pressed(snap, 0x20)
                    || self.pad_pressed(snap, PAD_A)
                {
                    self.activate_action(&focused.action, 0, toggles, tel);
                    self.dirty = true;
                }
            }
        }

        let wheel = snap.mouse_wheel_accum.wrapping_sub(self.prev_wheel_accum);
        if wheel != 0 {
            self.move_cursor(entries, if wheel > 0 { -2 } else { 2 });
            self.dirty = true;
        }

        let click = snap.mouse_lclick_seq != self.prev_lclick_seq;
        let right = snap.mouse_rclick_seq != self.prev_rclick_seq;
        if click || right {
            // Resolve the click against the rows that were actually on screen.
            let top = self
                .view
                .as_ref()
                .map_or(self.scroll[self.tab], |v| v.scroll_offset);
            match self.hover {
                HitTarget::Close if click => self.open = false,
                HitTarget::Tab(tab) if click => {
                    self.tab = tab;
                    self.search_active = false;
                }
                HitTarget::SearchBox if click => self.search_active = true,
                HitTarget::Page(direction) if click => {
                    self.search_active = false;
                    self.move_cursor(entries, visible as isize * direction as isize);
                }
                HitTarget::Scroll(offset) if click => {
                    self.scroll[self.tab] = offset;
                    self.cursor[self.tab] = offset + visible / 2;
                    self.move_cursor(entries, 0);
                }
                HitTarget::Row(slot, dir) => {
                    let idx = top + slot;
                    if let Some(entry) = entries.get(idx) {
                        let mark =
                            right && matches!(entry.action, RowAction::TeleportCollectible(_));
                        if (click || mark) && !matches!(entry.control, RowControl::SectionHeader) {
                            self.search_active = false;
                            self.cursor[self.tab] = idx;
                            self.activate_action(
                                &entry.action,
                                if mark { 1 } else { dir },
                                toggles,
                                tel,
                            );
                        }
                    }
                }
                HitTarget::None if click => self.search_active = false,
                _ => {}
            }
            self.dirty = true;
        }
    }

    fn move_cursor(&mut self, entries: &[MenuEntry], delta: isize) {
        let visible = self.visible();
        if entries.is_empty() {
            self.cursor[self.tab] = 0;
            self.scroll[self.tab] = 0;
            return;
        }
        let last = entries.len() - 1;
        let start = self.cursor[self.tab].saturating_add_signed(delta).min(last);
        let selectable = |&i: &usize| !matches!(entries[i].control, RowControl::SectionHeader);
        let mut forward = start..entries.len();
        let mut backward = (0..=start).rev();
        let selected = if delta < 0 {
            backward
                .find(selectable)
                .or_else(|| forward.find(selectable))
        } else {
            forward
                .find(selectable)
                .or_else(|| backward.find(selectable))
        }
        .unwrap_or(0);
        self.cursor[self.tab] = selected;
        let max_top = entries.len().saturating_sub(visible);
        let top = &mut self.scroll[self.tab];
        *top = (*top).clamp(
            (selected + 1).saturating_sub(visible),
            selected.min(max_top),
        );
        if selected < visible && !(0..selected).any(|i| selectable(&i)) {
            *top = 0;
        }
    }

    fn activate_action(
        &mut self,
        action: &RowAction,
        dir: i32,
        toggles: &CheatToggles,
        tel: &TelemetrySnapshot,
    ) {
        if !matches!(action, RowAction::None) {
            self.motion.press = Some(Instant::now());
            self.motion.pressed_index = self.cursor[self.tab];
            self.motion.direction = dir;
        }
        match action {
            RowAction::None => {}
            // ---- Tab 0: Player ----
            RowAction::ToggleGod => features::with_toggles(|t| t.god_mode = !t.god_mode),
            RowAction::ToggleFastRegen => features::with_toggles(|t| t.fast_regen = !t.fast_regen),
            RowAction::ToggleNeverWanted => {
                features::with_toggles(|t| t.never_wanted = !t.never_wanted)
            }
            RowAction::WantedLevel => {
                let step = if dir == 0 { 1 } else { dir };
                let mut next = 0;
                features::with_toggles(|t| {
                    t.wanted_target = (t.wanted_target + step).rem_euclid(7);
                    next = t.wanted_target;
                });
                features::enqueue(TrainerCommand::SetWanted(next));
            }
            RowAction::ClearWanted => features::enqueue(TrainerCommand::ClearWanted),
            RowAction::ToggleStamina => {
                features::with_toggles(|t| t.unlimited_stamina = !t.unlimited_stamina)
            }
            RowAction::ToggleFocus => {
                features::with_toggles(|t| t.unlimited_focus = !t.unlimited_focus)
            }
            RowAction::ToggleInvisible => features::with_toggles(|t| t.invisible = !t.invisible),
            RowAction::ToggleSeeThrough => {
                features::with_toggles(|t| t.see_through = !t.see_through)
            }
            RowAction::ToggleNoRagdoll => features::with_toggles(|t| t.no_ragdoll = !t.no_ragdoll),
            RowAction::ToggleFreezePlayer => {
                features::with_toggles(|t| t.freeze_player = !t.freeze_player)
            }
            RowAction::ToggleFirstPerson => {
                features::with_toggles(|t| t.first_person = !t.first_person)
            }
            RowAction::ToggleNoClip => features::with_toggles(|t| t.noclip = !t.noclip),
            RowAction::NoClipSpeed => {
                let d = if dir < 0 { -0.5 } else { 0.5 };
                features::with_toggles(|t| {
                    t.noclip_speed = (t.noclip_speed + d).clamp(0.5, 10.0);
                    self.prefs.noclip_speed = t.noclip_speed;
                });
            }
            RowAction::SuperRunMult => {
                let d = if dir < 0 { -0.5 } else { 0.5 };
                features::with_toggles(|t| {
                    t.super_run_mult = (t.super_run_mult + d).clamp(1.0, 5.0);
                });
            }
            RowAction::SuperJumpMult => {
                let d = if dir < 0 { -0.5 } else { 0.5 };
                features::with_toggles(|t| {
                    t.super_jump_mult = (t.super_jump_mult + d).clamp(1.0, 5.0);
                });
            }
            RowAction::HealArmor => features::enqueue(TrainerCommand::HealAndArmor),
            RowAction::CashWalletAdd(delta) => {
                features::enqueue(TrainerCommand::AdjustCash {
                    bank: false,
                    delta: *delta,
                });
            }
            RowAction::CashWalletSet(amount) => {
                features::enqueue(TrainerCommand::SetCash {
                    bank: false,
                    amount: *amount,
                });
            }
            RowAction::CashBankAdd(delta) => {
                features::enqueue(TrainerCommand::AdjustCash {
                    bank: true,
                    delta: *delta,
                });
            }
            RowAction::Relationship => {
                let step = if dir < 0 {
                    -10
                } else if dir > 0 {
                    10
                } else {
                    0
                };
                let mut val = toggles.relationship_target;
                if step != 0 {
                    features::with_toggles(|t| {
                        t.relationship_target = (t.relationship_target + step).clamp(0, 100);
                        val = t.relationship_target;
                    });
                }
                features::enqueue(TrainerCommand::ApplyRelationship(val));
            }
            RowAction::CriminalMode => {
                let n = CRIMINAL_TEMPERAMENTS.len();
                let mut next = toggles.criminal_mode;
                if dir != 0 {
                    next = if dir < 0 {
                        (next + n - 1) % n
                    } else {
                        (next + 1) % n
                    };
                    features::with_toggles(|t| t.criminal_mode = next);
                }
                features::enqueue(TrainerCommand::ApplyCriminalMode(next));
            }
            RowAction::JasonStat(slot) => {
                let step = if dir < 0 {
                    -10
                } else if dir > 0 {
                    10
                } else {
                    0
                };
                let mut ranks = toggles.jason_stats;
                if step != 0 && *slot < 4 {
                    features::with_toggles(|t| {
                        t.jason_stats[*slot] = (t.jason_stats[*slot] + step).clamp(0, 100);
                        ranks = t.jason_stats;
                    });
                }
                features::enqueue(TrainerCommand::ApplyCharStats {
                    is_lucia: false,
                    ranks,
                });
            }
            RowAction::JasonMaxStats => {
                features::with_toggles(|t| t.jason_stats = [100, 100, 100, 100]);
                features::enqueue(TrainerCommand::ApplyCharStats {
                    is_lucia: false,
                    ranks: [100, 100, 100, 100],
                });
            }
            RowAction::LuciaStat(slot) => {
                let step = if dir < 0 {
                    -10
                } else if dir > 0 {
                    10
                } else {
                    0
                };
                let mut ranks = toggles.lucia_stats;
                if step != 0 && *slot < 4 {
                    features::with_toggles(|t| {
                        t.lucia_stats[*slot] = (t.lucia_stats[*slot] + step).clamp(0, 100);
                        ranks = t.lucia_stats;
                    });
                }
                features::enqueue(TrainerCommand::ApplyCharStats {
                    is_lucia: true,
                    ranks,
                });
            }
            RowAction::LuciaMaxStats => {
                features::with_toggles(|t| t.lucia_stats = [100, 100, 100, 100]);
                features::enqueue(TrainerCommand::ApplyCharStats {
                    is_lucia: true,
                    ranks: [100, 100, 100, 100],
                });
            }
            RowAction::EquipBodyArmorVest => {
                features::enqueue(TrainerCommand::EquipBodyArmorVest);
            }
            RowAction::MorphQuick(i) => {
                if let Some(&(label, model)) = QUICK_MORPH_MODELS.get(*i) {
                    features::enqueue(TrainerCommand::MorphModel {
                        model_key: hash::model_key(model),
                        label: label.to_owned(),
                    });
                }
            }
            RowAction::RestoreStoryChar => {
                features::enqueue(TrainerCommand::RestoreStoryCharacter);
            }

            // ---- Tab 1: Teleports & Collectibles ----
            RowAction::TeleportCategory => {
                let n = TELEPORT_CATEGORIES.len();
                let step = if dir < 0 { n - 1 } else { 1 };
                self.tp_cat_idx = (self.tp_cat_idx + step) % n;
            }
            RowAction::TeleportWaypoint => features::enqueue(TrainerCommand::TeleportWaypoint),
            RowAction::SaveCurrentWaypoint => {
                let name = format!("Saved Spot #{}", self.waypoints.len() + 1);
                self.waypoints.push(SavedWaypoint {
                    name: name.clone(),
                    pos: tel.player_pos,
                });
                let _ = config::save_waypoints(&self.waypoints);
                features::push_toast(format!(
                    "Saved {name} ({:.0}, {:.0}, {:.1})",
                    tel.player_pos[0], tel.player_pos[1], tel.player_pos[2]
                ));
            }
            RowAction::UndoTeleport => features::enqueue(TrainerCommand::UndoTeleport),
            RowAction::NudgeForward => features::enqueue(TrainerCommand::NudgeForward(50.0)),
            RowAction::NudgeUp => features::enqueue(TrainerCommand::NudgeUp(20.0)),
            RowAction::TeleportFeatured(i) => {
                if let Some(lm) = FEATURED_TELEPORTS.get(*i) {
                    if lm.exact_z {
                        features::enqueue(TrainerCommand::TeleportExact {
                            pos: lm.pos,
                            label: lm.name.to_owned(),
                        });
                    } else {
                        features::enqueue(TrainerCommand::TeleportGround {
                            pos: lm.pos,
                            label: lm.name.to_owned(),
                        });
                    }
                }
            }
            RowAction::TeleportSaved(i) => {
                if let Some(wp) = self.waypoints.get(*i) {
                    features::enqueue(TrainerCommand::TeleportExact {
                        pos: wp.pos,
                        label: wp.name.clone(),
                    });
                }
            }
            RowAction::DeleteSaved(i) => {
                if *i < self.waypoints.len() {
                    let removed = self.waypoints.remove(*i);
                    let _ = config::save_waypoints(&self.waypoints);
                    features::push_toast(format!("Deleted waypoint {}", removed.name));
                }
            }
            RowAction::TeleportCollectible(i) => {
                if let Some(c) = COLLECTIBLES.get(*i) {
                    if dir != 0 {
                        // Left/Right arrow or Right-click toggles collected tracking state.
                        if self.collected.contains(c.id) {
                            self.collected.remove(c.id);
                            features::push_toast(format!("Unmarked collectible: {}", c.name));
                        } else {
                            self.collected.insert(c.id.to_owned());
                            features::push_toast(format!("Marked [DONE]: {}", c.name));
                        }
                        let _ = config::save_collected(&self.collected);
                    } else {
                        features::enqueue(TrainerCommand::TeleportExact {
                            pos: c.pos,
                            label: format!("{} ({})", c.name, c.category),
                        });
                    }
                }
            }
            RowAction::TeleportLeonida(i) => {
                if let Some(lm) = LEONIDA_LANDMARKS.get(*i) {
                    if lm.exact_z {
                        features::enqueue(TrainerCommand::TeleportExact {
                            pos: lm.pos,
                            label: lm.name.to_owned(),
                        });
                    } else {
                        features::enqueue(TrainerCommand::TeleportGround {
                            pos: lm.pos,
                            label: lm.name.to_owned(),
                        });
                    }
                }
            }

            // ---- Tab 2: Vehicles ----
            RowAction::VehicleCategory => {
                let step = if dir < 0 {
                    VEHICLE_CATEGORIES.len() - 1
                } else {
                    1
                };
                self.veh_cat_idx = (self.veh_cat_idx + step) % VEHICLE_CATEGORIES.len();
            }
            RowAction::ToggleSpawnInside => features::with_toggles(|t| {
                t.spawn_inside_vehicle = !t.spawn_inside_vehicle;
                self.prefs.spawn_inside_vehicle = t.spawn_inside_vehicle;
            }),
            RowAction::ToggleDespawnPrev => features::with_toggles(|t| {
                t.despawn_prev_vehicle = !t.despawn_prev_vehicle;
                self.prefs.despawn_prev_vehicle = t.despawn_prev_vehicle;
            }),
            RowAction::ToggleVehGod => features::with_toggles(|t| t.vehicle_god = !t.vehicle_god),
            RowAction::ToggleVehAutoRepair => {
                features::with_toggles(|t| t.vehicle_auto_repair = !t.vehicle_auto_repair)
            }
            RowAction::VehSpeedMult => {
                const SPEEDS: &[f32] = &[1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0, 50.0];
                features::with_toggles(|t| {
                    let cur = SPEEDS
                        .iter()
                        .position(|&v| (v - t.vehicle_speed_mult).abs() < 0.05)
                        .unwrap_or(0);
                    let next = if dir < 0 {
                        (cur + SPEEDS.len() - 1) % SPEEDS.len()
                    } else {
                        (cur + 1) % SPEEDS.len()
                    };
                    t.vehicle_speed_mult = SPEEDS[next];
                });
            }
            RowAction::VehGrip => {
                const GRIPS: &[f32] = &[1.0, 1.5, 2.0, 3.0, 5.0];
                features::with_toggles(|t| {
                    let cur = GRIPS
                        .iter()
                        .position(|&v| (v - t.vehicle_grip).abs() < 0.05)
                        .unwrap_or(0);
                    let next = if dir < 0 {
                        (cur + GRIPS.len() - 1) % GRIPS.len()
                    } else {
                        (cur + 1) % GRIPS.len()
                    };
                    t.vehicle_grip = GRIPS[next];
                });
            }
            RowAction::VehBrakeMode => {
                let n = BRAKE_MODES.len();
                features::with_toggles(|t| {
                    t.vehicle_brake_mode = if dir < 0 {
                        (t.vehicle_brake_mode + n - 1) % n
                    } else {
                        (t.vehicle_brake_mode + 1) % n
                    };
                });
            }
            RowAction::VehJumpHeight => {
                const JUMPS: &[f32] = &[2.0, 4.0, 6.0, 10.0, 15.0, 20.0];
                features::with_toggles(|t| {
                    let cur = JUMPS
                        .iter()
                        .position(|&v| (v - t.vehicle_jump_height).abs() < 0.1)
                        .unwrap_or(1);
                    let next = if dir < 0 {
                        (cur + JUMPS.len() - 1) % JUMPS.len()
                    } else {
                        (cur + 1) % JUMPS.len()
                    };
                    t.vehicle_jump_height = JUMPS[next];
                });
            }
            RowAction::VehHop => features::enqueue(TrainerCommand::VehicleHop),
            RowAction::ToggleVehInfFuel => {
                features::with_toggles(|t| t.vehicle_inf_fuel = !t.vehicle_inf_fuel)
            }
            RowAction::ToggleVehDoors => features::enqueue(TrainerCommand::ToggleVehicleDoors),
            RowAction::AutoDriveWaypoint => features::enqueue(TrainerCommand::AutoDriveWaypoint),
            RowAction::AutoDriveWander => features::enqueue(TrainerCommand::AutoDriveWander),
            RowAction::AutoDriveStop => features::enqueue(TrainerCommand::AutoDriveStop),
            RowAction::ToggleHornBoost => features::with_toggles(|t| t.horn_boost = !t.horn_boost),
            RowAction::ToggleSeatbelt => features::with_toggles(|t| t.seatbelt = !t.seatbelt),
            RowAction::RepairWashVeh => features::enqueue(TrainerCommand::RepairAndWashVehicle),
            RowAction::FlipVeh => features::enqueue(TrainerCommand::FlipVehicleUpright),
            RowAction::BringNearestVeh => features::enqueue(TrainerCommand::BringNearestVehicle),
            RowAction::DeleteVeh => features::enqueue(TrainerCommand::DeleteCurrentVehicle),
            RowAction::SpawnVehicle(i) => {
                if let Some(v) = VEHICLES.get(*i) {
                    features::enqueue(TrainerCommand::SpawnVehicle {
                        model_key: catalog::vehicle_key(v),
                        label: v.label.to_owned(),
                    });
                }
            }

            // ---- Tab 3: Weapons ----
            RowAction::GiveTacticalLoadout => {
                features::enqueue(TrainerCommand::GiveTacticalLoadout)
            }
            RowAction::ToggleInfAmmo => {
                features::with_toggles(|t| t.infinite_ammo = !t.infinite_ammo)
            }
            RowAction::ToggleNoReload => features::with_toggles(|t| t.no_reload = !t.no_reload),
            RowAction::WeaponImpactMode => {
                let n = WEAPON_IMPACT_MODES.len();
                features::with_toggles(|t| {
                    t.impact_mode = if dir < 0 {
                        (t.impact_mode + n - 1) % n
                    } else {
                        (t.impact_mode + 1) % n
                    };
                });
            }
            RowAction::ToggleExplosiveMelee => {
                features::with_toggles(|t| t.explosive_melee = !t.explosive_melee)
            }
            RowAction::ToggleOneHit => features::with_toggles(|t| t.one_hit_kill = !t.one_hit_kill),
            RowAction::RefillAmmo => features::enqueue(TrainerCommand::RefillAmmo),
            RowAction::GiveWeapon { hash, name } => {
                features::enqueue(TrainerCommand::GiveWeapon {
                    hash: *hash,
                    name: name.clone(),
                });
            }

            // ---- Tab 4: World & Director ----
            RowAction::WeatherSelect => {
                let mut next = toggles.weather_idx;
                if dir != 0 {
                    next = if dir < 0 {
                        (next + WEATHER_PRESETS.len() - 1) % WEATHER_PRESETS.len()
                    } else {
                        (next + 1) % WEATHER_PRESETS.len()
                    };
                    features::with_toggles(|t| t.weather_idx = next);
                }
                features::enqueue(TrainerCommand::ApplyWeather { idx: next });
            }
            RowAction::ToggleFreezeWeather => {
                features::with_toggles(|t| t.freeze_weather = !t.freeze_weather)
            }
            RowAction::ReleaseWeather => features::enqueue(TrainerCommand::ReleaseWeather),
            RowAction::SnowLevel => {
                const SNOW: &[f32] = &[-0.01, 0.35, 0.65, 1.0];
                let mut next_val = -0.01;
                features::with_toggles(|t| {
                    let cur = SNOW
                        .iter()
                        .position(|&v| (v - t.snow_level).abs() < 0.05)
                        .unwrap_or(0);
                    let next = if dir < 0 {
                        (cur + SNOW.len() - 1) % SNOW.len()
                    } else {
                        (cur + 1) % SNOW.len()
                    };
                    t.snow_level = SNOW[next];
                    next_val = t.snow_level;
                });
                features::enqueue(TrainerCommand::ApplySnow(next_val));
            }
            RowAction::ClockHour => {
                let step = if dir < 0 { -1 } else { 1 };
                let (mut h, mut m) = (0, 0);
                features::with_toggles(|t| {
                    t.clock_hour = (t.clock_hour + step).rem_euclid(24);
                    h = t.clock_hour;
                    m = t.clock_min;
                });
                features::enqueue(TrainerCommand::ApplyClock { hour: h, min: m });
            }
            RowAction::ClockMin => {
                let step = if dir < 0 { -10 } else { 10 };
                let (mut h, mut m) = (0, 0);
                features::with_toggles(|t| {
                    t.clock_min = (t.clock_min + step).rem_euclid(60);
                    h = t.clock_hour;
                    m = t.clock_min;
                });
                features::enqueue(TrainerCommand::ApplyClock { hour: h, min: m });
            }
            RowAction::ClockPreset(hr) => {
                features::with_toggles(|t| {
                    t.clock_hour = *hr;
                    t.clock_min = 0;
                });
                features::enqueue(TrainerCommand::ApplyClock { hour: *hr, min: 0 });
            }
            RowAction::ToggleFreezeTime => {
                features::with_toggles(|t| t.freeze_time = !t.freeze_time)
            }
            RowAction::TimeScale => {
                const SCALES: &[f32] = &[0.1, 0.25, 0.5, 0.75, 1.0];
                features::with_toggles(|t| {
                    let cur = SCALES
                        .iter()
                        .position(|&v| (v - t.time_scale).abs() < 0.03)
                        .unwrap_or(4);
                    let next = if dir < 0 {
                        (cur + SCALES.len() - 1) % SCALES.len()
                    } else {
                        (cur + 1) % SCALES.len()
                    };
                    t.time_scale = SCALES[next];
                });
            }
            RowAction::ToggleMoonGravity => {
                features::with_toggles(|t| t.moon_gravity = !t.moon_gravity)
            }
            RowAction::ToggleFreezeWorld => {
                features::with_toggles(|t| t.freeze_world = !t.freeze_world)
            }
            RowAction::NukeWaypoint => features::enqueue(TrainerCommand::NukeWaypoint),
            RowAction::ToggleFreecam => features::with_toggles(|t| t.freecam = !t.freecam),
            RowAction::FreecamSpeed => {
                let d = if dir < 0 { -0.5 } else { 0.5 };
                features::with_toggles(|t| {
                    t.freecam_speed = (t.freecam_speed + d).clamp(0.5, 10.0);
                    self.prefs.freecam_speed = t.freecam_speed;
                });
            }
            RowAction::FreecamFov => {
                let d = if dir < 0 { -5.0 } else { 5.0 };
                features::with_toggles(|t| t.freecam_fov = (t.freecam_fov + d).clamp(20.0, 120.0));
            }
            RowAction::ToggleGhostObserver => {
                features::with_toggles(|t| t.ghost_observer = !t.ghost_observer)
            }
            RowAction::MovePlayerToCam => features::enqueue(TrainerCommand::MovePlayerToCamera),
            RowAction::SpawnBodyguard(i) => {
                if let Some(&(label, model)) = QUICK_MORPH_MODELS.get(*i) {
                    features::enqueue(TrainerCommand::SpawnBodyguard {
                        model_key: hash::model_key(model),
                        label: label.to_owned(),
                    });
                }
            }
            RowAction::DismissBodyguards => features::enqueue(TrainerCommand::DismissBodyguards),
            RowAction::SpawnPedModel(i) => {
                if let Some(p) = PED_MODELS.get(*i) {
                    features::enqueue(TrainerCommand::SpawnAmbientPed {
                        model_key: hash::model_key(p.model),
                        label: p.label.to_owned(),
                    });
                }
            }
            RowAction::NpcHeal => features::enqueue(TrainerCommand::NearestNpcHeal),
            RowAction::NpcFreeze => features::enqueue(TrainerCommand::NearestNpcFreezeToggle),
            RowAction::NpcPlayAs => features::enqueue(TrainerCommand::NearestNpcPlayAs),
            RowAction::NpcDelete => features::enqueue(TrainerCommand::NearestNpcDelete),
            RowAction::ClearRadius => {
                const RADII: &[f32] = &[25.0, 50.0, 100.0, 250.0];
                features::with_toggles(|t| {
                    let cur = RADII
                        .iter()
                        .position(|&v| (v - t.clear_radius).abs() < 1.0)
                        .unwrap_or(2);
                    let next = if dir < 0 {
                        (cur + RADII.len() - 1) % RADII.len()
                    } else {
                        (cur + 1) % RADII.len()
                    };
                    t.clear_radius = RADII[next];
                });
            }
            RowAction::ClearArea(mode) => {
                features::enqueue(TrainerCommand::ClearArea { mode: *mode })
            }
            RowAction::TrafficDensity => {
                const DENS: &[f32] = &[0.0, 0.25, 0.5, 1.0, 1.5, 2.0];
                features::with_toggles(|t| {
                    let cur = DENS
                        .iter()
                        .position(|&v| (v - t.traffic_density).abs() < 0.05)
                        .unwrap_or(3);
                    let next = if dir < 0 {
                        (cur + DENS.len() - 1) % DENS.len()
                    } else {
                        (cur + 1) % DENS.len()
                    };
                    t.traffic_density = DENS[next];
                });
            }
            RowAction::PedDensity => {
                const DENS: &[f32] = &[0.0, 0.25, 0.5, 1.0, 1.5, 2.0];
                features::with_toggles(|t| {
                    let cur = DENS
                        .iter()
                        .position(|&v| (v - t.ped_density).abs() < 0.05)
                        .unwrap_or(3);
                    let next = if dir < 0 {
                        (cur + DENS.len() - 1) % DENS.len()
                    } else {
                        (cur + 1) % DENS.len()
                    };
                    t.ped_density = DENS[next];
                });
            }
            RowAction::RevealMap => features::enqueue(TrainerCommand::RevealMapFow),

            // ---- Tab 5: Settings ----
            RowAction::PrefHotkey => {
                let n = HOTKEY_CHOICES.len();
                self.prefs.hotkey_idx = if dir < 0 {
                    (self.prefs.hotkey_idx + n - 1) % n
                } else {
                    (self.prefs.hotkey_idx + 1) % n
                };
            }
            RowAction::PrefControllerChord => {
                self.prefs.controller_chord = !self.prefs.controller_chord;
            }
            RowAction::PrefTheme => {
                let n = ThemeKind::ALL.len();
                let next = if dir < 0 {
                    (self.prefs.theme as usize + n - 1) % n
                } else {
                    (self.prefs.theme as usize + 1) % n
                };
                self.prefs.theme = ThemeKind::from_index(next);
            }
            RowAction::PrefPosition => {
                let n = PositionMode::ALL.len();
                let next = if dir < 0 {
                    (self.prefs.position as usize + n - 1) % n
                } else {
                    (self.prefs.position as usize + 1) % n
                };
                self.prefs.position = PositionMode::from_index(next);
            }
            RowAction::PrefScale => {
                let n = SCALE_CHOICES.len();
                self.prefs.scale_idx = if dir < 0 {
                    (self.prefs.scale_idx + n - 1) % n
                } else {
                    (self.prefs.scale_idx + 1) % n
                };
            }
            RowAction::SavePrefs => {
                if config::save_prefs(&self.prefs) {
                    features::push_toast("Saved preferences -> mods\\pegasus_trainer.ini");
                } else {
                    features::push_toast("Failed to write pegasus_trainer.ini");
                }
            }
            RowAction::ReloadPrefs => {
                self.prefs = config::load_prefs();
                self.waypoints = config::load_waypoints();
                self.collected = config::load_collected();
                features::push_toast("Reloaded pegasus_trainer.ini, waypoints & collectibles");
            }
            RowAction::ShowKeypadCode(i) => {
                if let Some(&(loc, code)) = KEYPAD_CODES.get(*i) {
                    features::push_toast(format!("Keypad Code — {loc}: {code}"));
                }
            }
        }
    }

    fn build_entries(&self, t: &CheatToggles, tel: &TelemetrySnapshot) -> Vec<MenuEntry> {
        let mut out = Vec::new();
        let sec = |title: &str| MenuEntry {
            label: title.to_owned(),
            tag: None,
            tag_emerald: false,
            control: RowControl::SectionHeader,
            desc: String::new(),
            action: RowAction::None,
        };
        let q = self.search_queries[self.tab].to_ascii_lowercase();

        match self.tab {
            // ================= TAB 0: PLAYER (JASON & LUCIA) =================
            0 => {
                out.push(sec("CORE SURVIVAL & WANTED"));
                out.push(MenuEntry {
                    label: "God Mode (Invincible + Damage Proofs)".into(),
                    tag: Some("LIVE"),
                    tag_emerald: true,
                    control: RowControl::Toggle(t.god_mode),
                    desc: "Full invincibility, bullet/fire/blast proofs, and zero fall damage."
                        .into(),
                    action: RowAction::ToggleGod,
                });
                out.push(MenuEntry {
                    label: "Fast Health Regeneration".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Toggle(t.fast_regen),
                    desc: "Rapidly restores health when damaged without full god-mode lock.".into(),
                    action: RowAction::ToggleFastRegen,
                });
                out.push(MenuEntry {
                    label: "Never Wanted (Suppress Law)".into(),
                    tag: Some("LIVE"),
                    tag_emerald: true,
                    control: RowControl::Toggle(t.never_wanted),
                    desc: "Clears wanted level, disables police dispatch, and suppresses crimes."
                        .into(),
                    action: RowAction::ToggleNeverWanted,
                });
                out.push(MenuEntry {
                    label: "Set Wanted Level (0 - 6 Stars)".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(format!(
                        "{} Stars (Now: {})",
                        t.wanted_target, tel.wanted_level
                    )),
                    desc: "Left/Right or Enter to apply wanted level (supports 6-star heat cap)."
                        .into(),
                    action: RowAction::WantedLevel,
                });
                out.push(MenuEntry {
                    label: "Clear Wanted Level Now".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Action("CLEAR"),
                    desc: "Instantly drops active police pursuit.".into(),
                    action: RowAction::ClearWanted,
                });
                out.push(MenuEntry {
                    label: "Heal & Refill Armor / Vitals".into(),
                    tag: Some("HP/ARMOR"),
                    tag_emerald: true,
                    control: RowControl::Action("HEAL"),
                    desc: format!(
                        "Refills health ({}/{}) and all 6 ped vitals + player armor profile.",
                        tel.health, tel.max_health
                    ),
                    action: RowAction::HealArmor,
                });
                out.push(MenuEntry {
                    label: "Unlimited Stamina".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Toggle(t.unlimited_stamina),
                    desc:
                        "Sets stamina depletion multiplier to 0.0 for endless sprinting & swimming."
                            .into(),
                    action: RowAction::ToggleStamina,
                });
                out.push(MenuEntry {
                    label: "Unlimited Focus / Special Ability".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Toggle(t.unlimited_focus),
                    desc: "Keeps protagonist focus meter continuously topped to 100%.".into(),
                    action: RowAction::ToggleFocus,
                });
                out.push(MenuEntry {
                    label: "Invisibility".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Toggle(t.invisible),
                    desc: "Hides player character model cleanly via SET_ENTITY_VISIBLE.".into(),
                    action: RowAction::ToggleInvisible,
                });
                out.push(MenuEntry {
                    label: "See-Through Mode (Ghost Opacity)".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Toggle(t.see_through),
                    desc: "Sets protagonist entity alpha to semi-transparent ghost visibility."
                        .into(),
                    action: RowAction::ToggleSeeThrough,
                });
                out.push(MenuEntry {
                    label: "No Ragdoll / Unflinching".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Toggle(t.no_ragdoll),
                    desc: "Prevents knockdowns, impacts, and staggers.".into(),
                    action: RowAction::ToggleNoRagdoll,
                });
                out.push(MenuEntry {
                    label: "Freeze Player Position".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Toggle(t.freeze_player),
                    desc: "Locks protagonist coordinates in place cleanly.".into(),
                    action: RowAction::ToggleFreezePlayer,
                });
                out.push(MenuEntry {
                    label: "First-Person Camera Lock".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Toggle(t.first_person),
                    desc: "Forces on-foot / vehicle camera view into first-person mode.".into(),
                    action: RowAction::ToggleFirstPerson,
                });

                out.push(sec("MOVEMENT & NOCLIP"));
                out.push(MenuEntry {
                    label: "NoClip Flight (WASD + Space/Ctrl + Shift)".into(),
                    tag: Some("FLY"),
                    tag_emerald: true,
                    control: RowControl::Toggle(t.noclip),
                    desc: "Fly player or current vehicle through walls with safe post-landing invincibility.".into(),
                    action: RowAction::ToggleNoClip,
                });
                out.push(MenuEntry {
                    label: "NoClip Flight Speed".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(format!("{:.1}x", t.noclip_speed)),
                    desc: "Adjusts base NoClip speed multiplier (hold Shift for 4x boost).".into(),
                    action: RowAction::NoClipSpeed,
                });
                out.push(MenuEntry {
                    label: "Super Run Speed".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(format!("{:.1}x", t.super_run_mult)),
                    desc:
                        "Root-motion sprint force controller (1.0x stock up to 5.0x super sprint)."
                            .into(),
                    action: RowAction::SuperRunMult,
                });
                out.push(MenuEntry {
                    label: "Super Jump Height".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(format!("{:.1}x", t.super_jump_mult)),
                    desc: "Boosts vertical jump impulse with automatic landing fall protection."
                        .into(),
                    action: RowAction::SuperJumpMult,
                });

                out.push(sec("CASH, RELATIONSHIP & STATS (JASON & LUCIA)"));
                out.push(MenuEntry {
                    label: format!(
                        "Wallet: ${}  |  Bank: ${}",
                        tel.balances.cash, tel.balances.bank
                    ),
                    tag: if tel.wallet_supported { Some("1.0.2.1") } else { Some("WAIT") },
                    tag_emerald: tel.wallet_supported,
                    control: RowControl::Info(format!("Stash: ${}", tel.balances.stash)),
                    desc: "Live story-mode currency read directly from verified 1.0.2.1 inventory getters.".into(),
                    action: RowAction::None,
                });
                out.push(MenuEntry {
                    label: "Add +$10,000 to Wallet Cash".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Action("+$10K"),
                    desc: "Adds $10,000 directly to pocket wallet stack (max $20,000 cap).".into(),
                    action: RowAction::CashWalletAdd(10_000),
                });
                out.push(MenuEntry {
                    label: "Max Pocket Wallet ($20,000)".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Action("SET $20K"),
                    desc: "Sets pocket wallet directly to the $20,000 story carry cap.".into(),
                    action: RowAction::CashWalletSet(20_000),
                });
                out.push(MenuEntry {
                    label: "Add +$1,000,000 to Bank Account".into(),
                    tag: Some("BANK"),
                    tag_emerald: true,
                    control: RowControl::Action("+$1M"),
                    desc: "Adds $1,000,000 to bank currency stack (up to $999,999,999).".into(),
                    action: RowAction::CashBankAdd(1_000_000),
                });
                out.push(MenuEntry {
                    label: "Add +$10,000,000 to Bank Account".into(),
                    tag: Some("BANK"),
                    tag_emerald: true,
                    control: RowControl::Action("+$10M"),
                    desc: "Adds $10,000,000 directly to protagonist bank account.".into(),
                    action: RowAction::CashBankAdd(10_000_000),
                });
                out.push(MenuEntry {
                    label: "Jason - Lucia Relationship (0 - 100)".into(),
                    tag: Some("STORY"),
                    tag_emerald: true,
                    control: RowControl::Stepper(format!(
                        "Set {} (Now: {})",
                        t.relationship_target,
                        if tel.relationship >= 0 {
                            tel.relationship.to_string()
                        } else {
                            "-".into()
                        }
                    )),
                    desc: "Safely unlocks story bounds to apply exact relationship points & grade."
                        .into(),
                    action: RowAction::Relationship,
                });
                let crim_label =
                    CRIMINAL_TEMPERAMENTS[t.criminal_mode % CRIMINAL_TEMPERAMENTS.len()];
                out.push(MenuEntry {
                    label: "Criminal Temperament Profile".into(),
                    tag: Some("STYLE"),
                    tag_emerald: false,
                    control: RowControl::Stepper(crim_label.to_owned()),
                    desc: "Applies story temperament (Natural / Psycho / Violent / Hardened / Professional).".into(),
                    action: RowAction::CriminalMode,
                });
                const STAT_NAMES: [&str; 4] = [
                    "Max Health Rank",
                    "Max Stamina Rank",
                    "Combat / Strength Rank",
                    "Stealth / Focus Rank",
                ];
                out.push(MenuEntry {
                    label: "Max Jason Core Attributes (100/100)".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Action("MAX ALL"),
                    desc: "Sets all 4 protagonist ranks & stats for Jason to 100.".into(),
                    action: RowAction::JasonMaxStats,
                });
                for (slot, stat_name) in STAT_NAMES.iter().enumerate() {
                    out.push(MenuEntry {
                        label: format!("  Jason — {stat_name}"),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{}/100", t.jason_stats[slot])),
                        desc: "Left/Right adjusts Jason's individual attribute rank (0-100) and applies immediately.".into(),
                        action: RowAction::JasonStat(slot),
                    });
                }
                out.push(MenuEntry {
                    label: "Max Lucia Core Attributes (100/100)".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Action("MAX ALL"),
                    desc: "Sets all 4 protagonist ranks & stats for Lucia to 100.".into(),
                    action: RowAction::LuciaMaxStats,
                });
                for (slot, stat_name) in STAT_NAMES.iter().enumerate() {
                    out.push(MenuEntry {
                        label: format!("  Lucia — {stat_name}"),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{}/100", t.lucia_stats[slot])),
                        desc: "Left/Right adjusts Lucia's individual attribute rank (0-100) and applies immediately.".into(),
                        action: RowAction::LuciaStat(slot),
                    });
                }

                out.push(sec("WARDROBE & MODEL / ANIMAL MORPH"));
                out.push(MenuEntry {
                    label: "Equip Black Body Armor Vest".into(),
                    tag: Some("WARDROBE"),
                    tag_emerald: true,
                    control: RowControl::Action("EQUIP"),
                    desc: "Equips Black Body Armor vest & activates standard player armor vital."
                        .into(),
                    action: RowAction::EquipBodyArmorVest,
                });
                out.push(MenuEntry {
                    label: "Restore Story Character (Jason / Lucia)".into(),
                    tag: Some("SAFE"),
                    tag_emerald: true,
                    control: RowControl::Action("RESTORE"),
                    desc: "Switches control cleanly back to your preserved story protagonist."
                        .into(),
                    action: RowAction::RestoreStoryChar,
                });
                for (i, &(label, model)) in QUICK_MORPH_MODELS.iter().enumerate() {
                    out.push(MenuEntry {
                        label: format!("Morph -> {label}"),
                        tag: Some("MORPH"),
                        tag_emerald: false,
                        control: RowControl::Action("BECOME"),
                        desc: format!("Async spawns {model} and transfers player control cleanly."),
                        action: RowAction::MorphQuick(i),
                    });
                }
            }

            // ================= TAB 1: TELEPORTS & LANDMARKS =================
            1 => {
                if q.is_empty() {
                    out.push(sec("QUICK TELEPORT ACTIONS"));
                    out.push(MenuEntry {
                        label: "Teleport to Map Waypoint".into(),
                        tag: Some("GPS"),
                        tag_emerald: true,
                        control: RowControl::Action("TELEPORT"),
                        desc: "Streams collision & lands safely on ground/water at your active map waypoint.".into(),
                        action: RowAction::TeleportWaypoint,
                    });
                    out.push(MenuEntry {
                        label: "Save Current Coordinates to Waypoints".into(),
                        tag: Some("INI"),
                        tag_emerald: true,
                        control: RowControl::Action("SAVE POS"),
                        desc:
                            "Persists current (X, Y, Z) into mods\\pegasus_trainer_waypoints.ini."
                                .into(),
                        action: RowAction::SaveCurrentWaypoint,
                    });
                    out.push(MenuEntry {
                        label: "Undo Last Teleport".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("RETURN"),
                        desc: "Returns player/vehicle to coordinates before your last teleport."
                            .into(),
                        action: RowAction::UndoTeleport,
                    });
                    out.push(MenuEntry {
                        label: "Nudge Forward 50m (Through Walls)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("+50M"),
                        desc: "Steps 50 metres forward along current heading.".into(),
                        action: RowAction::NudgeForward,
                    });
                    out.push(MenuEntry {
                        label: "Nudge Straight Up 20m".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("+20M UP"),
                        desc: "Lifts player/vehicle 20 metres vertically.".into(),
                        action: RowAction::NudgeUp,
                    });

                    if !self.waypoints.is_empty() {
                        out.push(sec("SAVED CUSTOM COORDINATES"));
                        for (i, wp) in self.waypoints.iter().enumerate() {
                            out.push(MenuEntry {
                                label: format!(
                                    "{} ({:.0}, {:.0}, {:.1})",
                                    wp.name, wp.pos[0], wp.pos[1], wp.pos[2]
                                ),
                                tag: Some("SAVED"),
                                tag_emerald: true,
                                control: RowControl::Action("TELEPORT"),
                                desc: "Saved custom waypoint from pegasus_trainer_waypoints.ini."
                                    .into(),
                                action: RowAction::TeleportSaved(i),
                            });
                            out.push(MenuEntry {
                                label: format!("  Remove {}", wp.name),
                                tag: None,
                                tag_emerald: false,
                                control: RowControl::Action("DELETE"),
                                desc: "Removes this saved coordinate from pegasus_trainer_waypoints.ini.".into(),
                                action: RowAction::DeleteSaved(i),
                            });
                        }
                    }

                    out.push(sec("LANDMARKS, INTERIORS & COLLECTIBLES TRACKER"));
                    let cat_label =
                        TELEPORT_CATEGORIES[self.tp_cat_idx % TELEPORT_CATEGORIES.len()];
                    out.push(MenuEntry {
                        label: "Browse Category / Collectibles".into(),
                        tag: Some("1,948+"),
                        tag_emerald: true,
                        control: RowControl::Stepper(cat_label.to_owned()),
                        desc: "Cycle Featured (Vault Nightclub), Interiors, 13 Collectible sets (1,948 tracked), or All 1,414 Landmarks.".into(),
                        action: RowAction::TeleportCategory,
                    });

                    match cat_label {
                        "Featured & Clubs" => {
                            for (i, lm) in FEATURED_TELEPORTS.iter().enumerate() {
                                out.push(MenuEntry {
                                    label: lm.name.to_owned(),
                                    tag: if i < 2 {
                                        Some("VAULT")
                                    } else if lm.exact_z {
                                        Some("EXACT")
                                    } else {
                                        Some("GROUND")
                                    },
                                    tag_emerald: i < 2 || lm.exact_z,
                                    control: RowControl::Action("TELEPORT"),
                                    desc: format!(
                                        "{}  ({:.1}, {:.1}, {:.1})",
                                        lm.area, lm.pos[0], lm.pos[1], lm.pos[2]
                                    ),
                                    action: RowAction::TeleportFeatured(i),
                                });
                            }
                        }
                        "Interiors" => {
                            for (i, lm) in LEONIDA_LANDMARKS.iter().enumerate() {
                                if lm.category != "Interiors" {
                                    continue;
                                }
                                out.push(MenuEntry {
                                    label: format!("{} ({})", lm.name, lm.area),
                                    tag: Some("INTERIOR"),
                                    tag_emerald: true,
                                    control: RowControl::Action("TELEPORT"),
                                    desc: format!(
                                        "{} | ({:.1}, {:.1}, {:.1})",
                                        lm.area, lm.pos[0], lm.pos[1], lm.pos[2]
                                    ),
                                    action: RowAction::TeleportLeonida(i),
                                });
                            }
                        }
                        "All Leonida (1,414)" => {
                            for (i, lm) in LEONIDA_LANDMARKS.iter().enumerate() {
                                out.push(MenuEntry {
                                    label: format!("{} ({})", lm.name, lm.area),
                                    tag: if lm.category == "Interiors" {
                                        Some("INTERIOR")
                                    } else {
                                        None
                                    },
                                    tag_emerald: lm.category == "Interiors",
                                    control: RowControl::Action("TELEPORT"),
                                    desc: format!(
                                        "{} | ({:.1}, {:.1})",
                                        lm.category, lm.pos[0], lm.pos[1]
                                    ),
                                    action: RowAction::TeleportLeonida(i),
                                });
                            }
                        }
                        collectible_cat => {
                            let mut total_in_cat = 0usize;
                            let mut done_in_cat = 0usize;
                            for c in COLLECTIBLES.iter() {
                                if c.category == collectible_cat {
                                    total_in_cat += 1;
                                    if self.collected.contains(c.id) {
                                        done_in_cat += 1;
                                    }
                                }
                            }
                            out.push(sec(&format!(
                                "{} — TRACKED {}/{} (ENTER=TP | L/R OR R-CLICK=MARK DONE)",
                                collectible_cat.to_ascii_uppercase(),
                                done_in_cat,
                                total_in_cat
                            )));
                            for (i, c) in COLLECTIBLES.iter().enumerate() {
                                if c.category != collectible_cat {
                                    continue;
                                }
                                let is_done = self.collected.contains(c.id);
                                out.push(MenuEntry {
                                    label: c.name.to_owned(),
                                    tag: if is_done { Some("DONE") } else { Some("OPEN") },
                                    tag_emerald: is_done,
                                    control: RowControl::Action(if is_done { "TP [DONE]" } else { "TELEPORT" }),
                                    desc: format!(
                                        "{} ({:.1}, {:.1}, {:.1}) — Enter/L-Click teleports, Left/Right or R-Click marks collected.",
                                        c.category, c.pos[0], c.pos[1], c.pos[2]
                                    ),
                                    action: RowAction::TeleportCollectible(i),
                                });
                            }
                        }
                    }
                } else {
                    out.push(sec(
                        "SEARCH RESULTS: FEATURED + COLLECTIBLES + 1,414 LANDMARKS",
                    ));
                    for (i, lm) in FEATURED_TELEPORTS.iter().enumerate() {
                        if lm.name.to_ascii_lowercase().contains(&q)
                            || lm.area.to_ascii_lowercase().contains(&q)
                        {
                            out.push(MenuEntry {
                                label: format!("{} ({})", lm.name, lm.area),
                                tag: Some("FEATURED"),
                                tag_emerald: true,
                                control: RowControl::Action("TELEPORT"),
                                desc: format!(
                                    "Featured spot ({:.1}, {:.1}, {:.1})",
                                    lm.pos[0], lm.pos[1], lm.pos[2]
                                ),
                                action: RowAction::TeleportFeatured(i),
                            });
                        }
                    }
                    for (i, c) in COLLECTIBLES.iter().enumerate() {
                        if c.name.to_ascii_lowercase().contains(&q)
                            || c.category.to_ascii_lowercase().contains(&q)
                        {
                            let is_done = self.collected.contains(c.id);
                            out.push(MenuEntry {
                                label: format!("{} [{}]", c.name, c.category),
                                tag: if is_done { Some("DONE") } else { Some("COLL") },
                                tag_emerald: is_done,
                                control: RowControl::Action("TELEPORT"),
                                desc: format!("Collectible ({:.1}, {:.1}, {:.1}) — R-Click or L/R toggles DONE.", c.pos[0], c.pos[1], c.pos[2]),
                                action: RowAction::TeleportCollectible(i),
                            });
                            if out.len() >= 100 {
                                break;
                            }
                        }
                    }
                    for (i, lm) in LEONIDA_LANDMARKS.iter().enumerate() {
                        if lm.name.to_ascii_lowercase().contains(&q)
                            || lm.area.to_ascii_lowercase().contains(&q)
                            || lm.category.to_ascii_lowercase().contains(&q)
                        {
                            out.push(MenuEntry {
                                label: format!("{} ({})", lm.name, lm.area),
                                tag: if lm.category == "Interiors" {
                                    Some("INTERIOR")
                                } else {
                                    None
                                },
                                tag_emerald: lm.category == "Interiors",
                                control: RowControl::Action("TELEPORT"),
                                desc: format!(
                                    "{} | ({:.1}, {:.1})",
                                    lm.category, lm.pos[0], lm.pos[1]
                                ),
                                action: RowAction::TeleportLeonida(i),
                            });
                            if out.len() >= 180 {
                                break;
                            }
                        }
                    }
                }
            }

            // ================= TAB 2: VEHICLES (361 1.0.2.1 VEHICLES) =================
            2 => {
                if q.is_empty() {
                    out.push(sec("VEHICLE MODIFIERS & UTILITIES"));
                    out.push(MenuEntry {
                        label: "Vehicle God Mode".into(),
                        tag: Some("LIVE"),
                        tag_emerald: true,
                        control: RowControl::Toggle(t.vehicle_god),
                        desc: "Disables vehicle damage and makes current vehicle indestructible."
                            .into(),
                        action: RowAction::ToggleVehGod,
                    });
                    out.push(MenuEntry {
                        label: "Auto Repair Vehicle".into(),
                        tag: None,
                        tag_emerald: true,
                        control: RowControl::Toggle(t.vehicle_auto_repair),
                        desc: "Continuously fixes engine, body, and burst tires.".into(),
                        action: RowAction::ToggleVehAutoRepair,
                    });
                    out.push(MenuEntry {
                        label: "Repair & Wash Now".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("REPAIR"),
                        desc: "Restores full vehicle health and removes all dirt layers.".into(),
                        action: RowAction::RepairWashVeh,
                    });
                    out.push(MenuEntry {
                        label: "Flip Vehicle Upright".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("FLIP"),
                        desc: "Places current vehicle squarely on its wheels.".into(),
                        action: RowAction::FlipVeh,
                    });
                    out.push(MenuEntry {
                        label: "Engine Power / Top Speed Multiplier".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.1}x", t.vehicle_speed_mult)),
                        desc: "Boosts vehicle top speed via MODIFY_VEHICLE_TOP_SPEED (1x - 50x)."
                            .into(),
                        action: RowAction::VehSpeedMult,
                    });
                    out.push(MenuEntry {
                        label: "Downforce / Tire Grip Multiplier".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.1}x", t.vehicle_grip)),
                        desc: "Applies smooth downward traction force at speed for glued cornering (1x - 5x).".into(),
                        action: RowAction::VehGrip,
                    });
                    let brake_label = BRAKE_MODES[t.vehicle_brake_mode % BRAKE_MODES.len()];
                    out.push(MenuEntry {
                        label: "Brake Assist Power".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(brake_label.to_owned()),
                        desc: "Enhances braking deceleration while holding Space/S (Stock, 2x, 5x, or Instant).".into(),
                        action: RowAction::VehBrakeMode,
                    });
                    out.push(MenuEntry {
                        label: "Vehicle Jump Hop".into(),
                        tag: Some("HOP"),
                        tag_emerald: false,
                        control: RowControl::Action("JUMP"),
                        desc: "Launches current vehicle straight up using configured Jump Height."
                            .into(),
                        action: RowAction::VehHop,
                    });
                    out.push(MenuEntry {
                        label: "Vehicle Jump Height".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.0} m", t.vehicle_jump_height)),
                        desc: "Vertical impulse height for Vehicle Jump Hop (2m - 20m).".into(),
                        action: RowAction::VehJumpHeight,
                    });
                    out.push(MenuEntry {
                        label: "Horn Boost (Hold H / Shift While Driving)".into(),
                        tag: Some("BOOST"),
                        tag_emerald: true,
                        control: RowControl::Toggle(t.horn_boost),
                        desc: "Accelerates forward smoothly while holding H or Shift in a vehicle."
                            .into(),
                        action: RowAction::ToggleHornBoost,
                    });
                    out.push(MenuEntry {
                        label: "Infinite Fuel".into(),
                        tag: None,
                        tag_emerald: true,
                        control: RowControl::Toggle(t.vehicle_inf_fuel),
                        desc: "Keeps fuel tank level topped up continuously.".into(),
                        action: RowAction::ToggleVehInfFuel,
                    });
                    out.push(MenuEntry {
                        label: "Seatbelt (Never Ejected)".into(),
                        tag: None,
                        tag_emerald: true,
                        control: RowControl::Toggle(t.seatbelt),
                        desc:
                            "Prevents being thrown off bikes or through windshields on collision."
                                .into(),
                        action: RowAction::ToggleSeatbelt,
                    });
                    out.push(MenuEntry {
                        label: "Open / Close All Doors & Trunk".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("TOGGLE"),
                        desc: "Swings open or shuts all 6 doors, hood, and trunk on your current vehicle.".into(),
                        action: RowAction::ToggleVehDoors,
                    });
                    out.push(MenuEntry {
                        label: "Auto-Drive -> Map Waypoint".into(),
                        tag: Some("PILOT"),
                        tag_emerald: t.auto_drive_active,
                        control: RowControl::Action("DRIVE"),
                        desc: "Engages AI chauffeur to drive your vehicle directly to the active map waypoint.".into(),
                        action: RowAction::AutoDriveWaypoint,
                    });
                    out.push(MenuEntry {
                        label: "Auto-Drive -> Cruise Leonida".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("CRUISE"),
                        desc: "Engages relaxed scenic AI wandering through Leonida roads.".into(),
                        action: RowAction::AutoDriveWander,
                    });
                    out.push(MenuEntry {
                        label: "Stop Auto-Drive (Manual Control)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("STOP"),
                        desc: "Clears AI driving task immediately and returns steering to you."
                            .into(),
                        action: RowAction::AutoDriveStop,
                    });
                    out.push(MenuEntry {
                        label: "Bring Nearest Vehicle".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("BRING"),
                        desc: "Teleports closest world vehicle ahead of you on its wheels.".into(),
                        action: RowAction::BringNearestVeh,
                    });
                    out.push(MenuEntry {
                        label: "Delete Current Vehicle".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("DELETE"),
                        desc: "Removes the vehicle you are currently occupying.".into(),
                        action: RowAction::DeleteVeh,
                    });
                }

                out.push(sec("SPAWNER OPTIONS & 1.0.2.1 VEHICLE CATALOG"));
                out.push(MenuEntry {
                    label: "Category Filter".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(
                        VEHICLE_CATEGORIES[self.veh_cat_idx % VEHICLE_CATEGORIES.len()].to_owned(),
                    ),
                    desc: "Filter 361 GTA VI 1.0.2.1 vehicles by class (Super, Sports, Boats, Aircraft, Trains...).".into(),
                    action: RowAction::VehicleCategory,
                });
                out.push(MenuEntry {
                    label: "Spawn Inside Vehicle".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Toggle(t.spawn_inside_vehicle),
                    desc: "Automatically seats player in the driver seat on spawn.".into(),
                    action: RowAction::ToggleSpawnInside,
                });
                out.push(MenuEntry {
                    label: "Despawn Previous Spawned Vehicle".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Toggle(t.despawn_prev_vehicle),
                    desc: "Cleans up your last spawned vehicle when spawning a new one.".into(),
                    action: RowAction::ToggleDespawnPrev,
                });

                let cat_sel = VEHICLE_CATEGORIES[self.veh_cat_idx % VEHICLE_CATEGORIES.len()];
                for (i, v) in VEHICLES.iter().enumerate() {
                    if cat_sel != "All" && v.category != cat_sel {
                        continue;
                    }
                    if !q.is_empty()
                        && !v.label.to_ascii_lowercase().contains(&q)
                        && !v.model.to_ascii_lowercase().contains(&q)
                        && !v.category.to_ascii_lowercase().contains(&q)
                    {
                        continue;
                    }
                    out.push(MenuEntry {
                        label: format!("{}  [{}]", v.label, v.category),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("SPAWN"),
                        desc: format!(
                            "Model '{}' (key {:#018x})",
                            v.model,
                            catalog::vehicle_key(v)
                        ),
                        action: RowAction::SpawnVehicle(i),
                    });
                }
            }

            // ================= TAB 3: WEAPONS =================
            3 => {
                if q.is_empty() {
                    out.push(sec("COMBAT & AMMO CHEATS"));
                    out.push(MenuEntry {
                        label: "Give Tactical Arsenal Loadout".into(),
                        tag: Some("LOADOUT"),
                        tag_emerald: true,
                        control: RowControl::Action("GIVE ALL"),
                        desc: "Grants verified Klose K17, Assault Rifle, Auto Shotgun, Sniper, and Bat + max ammo.".into(),
                        action: RowAction::GiveTacticalLoadout,
                    });
                    out.push(MenuEntry {
                        label: "Refill Current Weapon Ammo".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("REFILL"),
                        desc: "Fills ammo reserve of currently equipped weapon to maximum.".into(),
                        action: RowAction::RefillAmmo,
                    });
                    out.push(MenuEntry {
                        label: "Infinite Ammo".into(),
                        tag: Some("LIVE"),
                        tag_emerald: true,
                        control: RowControl::Toggle(t.infinite_ammo),
                        desc: "Unlimited reserve ammunition across all weapons.".into(),
                        action: RowAction::ToggleInfAmmo,
                    });
                    out.push(MenuEntry {
                        label: "No Reload (Bottomless Clip)".into(),
                        tag: Some("LIVE"),
                        tag_emerald: true,
                        control: RowControl::Toggle(t.no_reload),
                        desc: "Fire continuously without reloading.".into(),
                        action: RowAction::ToggleNoReload,
                    });
                    let imp_label = WEAPON_IMPACT_MODES[t.impact_mode % WEAPON_IMPACT_MODES.len()];
                    out.push(MenuEntry {
                        label: "Weapon Impact Mode (Special Rounds)".into(),
                        tag: if t.impact_mode > 0 { Some("ACTIVE") } else { Some("UNIFIED") },
                        tag_emerald: t.impact_mode > 0,
                        control: RowControl::Stepper(imp_label.to_owned()),
                        desc: "Unified single selector: Off / Explosive / Incendiary / Teleport Gun / Delete Gun / Force Gun.".into(),
                        action: RowAction::WeaponImpactMode,
                    });
                    out.push(MenuEntry {
                        label: "Explosive Melee Strikes".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Toggle(t.explosive_melee),
                        desc: "Melee strikes detonate an explosion on contact.".into(),
                        action: RowAction::ToggleExplosiveMelee,
                    });
                    out.push(MenuEntry {
                        label: "One-Hit Kill (100x Weapon Damage)".into(),
                        tag: Some("OP"),
                        tag_emerald: false,
                        control: RowControl::Toggle(t.one_hit_kill),
                        desc: "Multiplies equipped weapon damage output 100x.".into(),
                        action: RowAction::ToggleOneHit,
                    });
                }

                out.push(sec("1.0.2.1 WEAPON SPAWNER (SEARCHABLE)"));
                let list: Vec<(u32, &str)> = if !tel.valid_weapons.is_empty() {
                    tel.valid_weapons.clone()
                } else {
                    catalog::WEAPONS_RAW
                        .iter()
                        .map(|w| (w.hash, w.name))
                        .collect()
                };
                for (h, name) in list {
                    if !q.is_empty() && !name.to_ascii_lowercase().contains(&q) {
                        continue;
                    }
                    out.push(MenuEntry {
                        label: name.to_owned(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("GIVE"),
                        desc: format!("Async grants weapon hash {h:#010x} via VI_GIVE_ITEM_TO_PED_ASYNC + equips."),
                        action: RowAction::GiveWeapon {
                            hash: h,
                            name: name.to_owned(),
                        },
                    });
                }
            }

            // ================= TAB 4: WORLD, PEDS & DIRECTOR =================
            4 => {
                if q.is_empty() {
                    out.push(sec("DIRECTOR CAMERA & GHOST OBSERVER"));
                    out.push(MenuEntry {
                        label: "Ghost Observer Mode (1-Click)".into(),
                        tag: Some("DIRECTOR"),
                        tag_emerald: true,
                        control: RowControl::Toggle(t.ghost_observer),
                        desc: "Invisible + frozen + ignored by police/NPCs + detached Freecam in one click.".into(),
                        action: RowAction::ToggleGhostObserver,
                    });
                    out.push(MenuEntry {
                        label: "Detached Freecam (WASD + Space/Ctrl + Mouse)".into(),
                        tag: Some("CAM"),
                        tag_emerald: true,
                        control: RowControl::Toggle(t.freecam),
                        desc: "Detaches camera from character using scripted cam (with smooth noclip fallback).".into(),
                        action: RowAction::ToggleFreecam,
                    });
                    out.push(MenuEntry {
                        label: "Freecam Flight Speed".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.1}x", t.freecam_speed)),
                        desc: "Adjusts Freecam movement speed (Shift = 4x boost).".into(),
                        action: RowAction::FreecamSpeed,
                    });
                    out.push(MenuEntry {
                        label: "Freecam Field of View (FOV)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.0} deg", t.freecam_fov)),
                        desc: "Adjusts scripted Freecam vertical FOV (20 - 120 deg).".into(),
                        action: RowAction::FreecamFov,
                    });
                    out.push(MenuEntry {
                        label: "Move Player to Camera Position".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("WARP HERE"),
                        desc: "Teleports protagonist directly to current Freecam location.".into(),
                        action: RowAction::MovePlayerToCam,
                    });

                    out.push(sec("WEATHER, TIME & PHYSICS"));
                    let wlabel = WEATHER_PRESETS[t.weather_idx % WEATHER_PRESETS.len()].1;
                    out.push(MenuEntry {
                        label: "Weather Preset".into(),
                        tag: Some("LIVE"),
                        tag_emerald: true,
                        control: RowControl::Stepper(wlabel.to_owned()),
                        desc: "Left/Right or Enter to switch Leonida weather immediately & persistently.".into(),
                        action: RowAction::WeatherSelect,
                    });
                    out.push(MenuEntry {
                        label: "Freeze Weather".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Toggle(t.freeze_weather),
                        desc: "Stops natural weather cycle & script transitions.".into(),
                        action: RowAction::ToggleFreezeWeather,
                    });
                    out.push(MenuEntry {
                        label: "Release Weather to Natural Cycle".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("RELEASE"),
                        desc: "Clears forced weather lock and restores dynamic Leonida weather."
                            .into(),
                        action: RowAction::ReleaseWeather,
                    });
                    out.push(MenuEntry {
                        label: "Snow Ground Coverage (1.0.2.1)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(if t.snow_level < 0.0 {
                            "Off".into()
                        } else {
                            format!("{:.0}%", t.snow_level * 100.0)
                        }),
                        desc: "Overrides 1.0.2.1 ground & vehicle snow accumulation float.".into(),
                        action: RowAction::SnowLevel,
                    });
                    out.push(MenuEntry {
                        label: "Time of Day — Hour".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!(
                            "{:02}:{:02} (Game {:02}:{:02})",
                            t.clock_hour, t.clock_min, tel.clock_hour, tel.clock_min
                        )),
                        desc: "Steps world clock hour (00 - 23).".into(),
                        action: RowAction::ClockHour,
                    });
                    out.push(MenuEntry {
                        label: "Time of Day — Minute".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!(":{:02}", t.clock_min)),
                        desc: "Steps world clock minutes in 10-minute increments.".into(),
                        action: RowAction::ClockMin,
                    });
                    out.push(MenuEntry {
                        label: "Quick Time: Golden Sunset (19:00)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("19:00"),
                        desc: "Jumps directly to Vice City golden-hour sunset lighting.".into(),
                        action: RowAction::ClockPreset(19),
                    });
                    out.push(MenuEntry {
                        label: "Quick Time: Neon Midnight (00:00)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("00:00"),
                        desc: "Jumps directly to midnight neon city atmosphere.".into(),
                        action: RowAction::ClockPreset(0),
                    });
                    out.push(MenuEntry {
                        label: "Freeze Clock".into(),
                        tag: None,
                        tag_emerald: true,
                        control: RowControl::Toggle(t.freeze_time),
                        desc: "Pauses world time-of-day progression.".into(),
                        action: RowAction::ToggleFreezeTime,
                    });
                    out.push(MenuEntry {
                        label: "Slow Motion / Time Scale".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.2}x", t.time_scale)),
                        desc: "Scales global simulation speed (0.10x bullet-time to 1.00x normal)."
                            .into(),
                        action: RowAction::TimeScale,
                    });
                    out.push(MenuEntry {
                        label: "Moon Gravity".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Toggle(t.moon_gravity),
                        desc: "Activates low lunar gravity for leaps and vehicle jumps.".into(),
                        action: RowAction::ToggleMoonGravity,
                    });
                    out.push(MenuEntry {
                        label: "Freeze Nearby World (Peds & Traffic)".into(),
                        tag: Some("TIME"),
                        tag_emerald: false,
                        control: RowControl::Toggle(t.freeze_world),
                        desc: "Freezes nearby NPCs and ambient vehicles in place while you move freely.".into(),
                        action: RowAction::ToggleFreezeWorld,
                    });
                    out.push(MenuEntry {
                        label: "Nuke Active Map Waypoint (9x Blast)".into(),
                        tag: Some("CHAOS"),
                        tag_emerald: false,
                        control: RowControl::Action("DETONATE"),
                        desc: "Calls a 9-point orbital strike detonation ring at your active map waypoint.".into(),
                        action: RowAction::NukeWaypoint,
                    });

                    out.push(sec("BODYGUARDS & NEAREST NPC INSPECTOR"));
                    out.push(MenuEntry {
                        label: format!("Spawn Armed SWAT Bodyguard (Active: {}/7)", tel.bodyguard_count),
                        tag: Some("SQUAD"),
                        tag_emerald: true,
                        control: RowControl::Action("SPAWN"),
                        desc: "Spawns a loyal professional-combat bodyguard that follows & defends you.".into(),
                        action: RowAction::SpawnBodyguard(12),
                    });
                    out.push(MenuEntry {
                        label: "Dismiss All Bodyguards".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("DISMISS"),
                        desc: "Cleanly despawns all active trainer bodyguards.".into(),
                        action: RowAction::DismissBodyguards,
                    });
                    let npc_summary = if tel.nearest_npc_dist >= 0.0 {
                        format!(
                            "{:.1}m | HP {} | {:#x}",
                            tel.nearest_npc_dist,
                            tel.nearest_npc_hp,
                            tel.nearest_npc_model & 0xFFFF_FFFF
                        )
                    } else {
                        "None nearby".into()
                    };
                    out.push(MenuEntry {
                        label: "Nearest NPC Inspector".into(),
                        tag: Some("LIVE"),
                        tag_emerald: tel.nearest_npc_dist >= 0.0,
                        control: RowControl::Info(npc_summary),
                        desc: "Live distance, health, and model key of the closest non-player ped."
                            .into(),
                        action: RowAction::None,
                    });
                    out.push(MenuEntry {
                        label: "Nearest NPC -> Heal to Full".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("HEAL"),
                        desc: "Restores health of the closest NPC.".into(),
                        action: RowAction::NpcHeal,
                    });
                    out.push(MenuEntry {
                        label: "Nearest NPC -> Freeze / Unfreeze".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("TOGGLE"),
                        desc: "Toggles position freeze on the closest NPC.".into(),
                        action: RowAction::NpcFreeze,
                    });
                    out.push(MenuEntry {
                        label: "Nearest NPC -> Play As This NPC".into(),
                        tag: Some("SWAP"),
                        tag_emerald: true,
                        control: RowControl::Action("TAKE OVER"),
                        desc: "Transfers player control into the nearest world NPC (Restore in Player tab).".into(),
                        action: RowAction::NpcPlayAs,
                    });
                    out.push(MenuEntry {
                        label: "Nearest NPC -> Delete".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("DELETE"),
                        desc: "Deletes the closest non-player ped.".into(),
                        action: RowAction::NpcDelete,
                    });

                    out.push(sec("POPULATION, CLEANUP & MAP"));
                    out.push(MenuEntry {
                        label: "Clear Area Radius".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.0} m", t.clear_radius)),
                        desc: "Radius used for Clear Area / Peds / Vehicles / Police actions."
                            .into(),
                        action: RowAction::ClearRadius,
                    });
                    out.push(MenuEntry {
                        label: "Clear Entire Area (Peds + Vehicles + Decals)".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("CLEAR ALL"),
                        desc: "Clears nearby ambient traffic, peds, and chaos while sparing you & bodyguards.".into(),
                        action: RowAction::ClearArea(0),
                    });
                    out.push(MenuEntry {
                        label: "Clear Nearby Peds Only".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("CLEAR PEDS"),
                        desc: "Removes non-player ambient peds within radius.".into(),
                        action: RowAction::ClearArea(1),
                    });
                    out.push(MenuEntry {
                        label: "Clear Police & Pursuit".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Action("CLEAR COPS"),
                        desc: "Clears law enforcement around you and wipes wanted level.".into(),
                        action: RowAction::ClearArea(3),
                    });
                    out.push(MenuEntry {
                        label: "Traffic Density Multiplier".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.2}x", t.traffic_density)),
                        desc: "Scales ambient vehicle density (0.00x empty streets to 2.00x rush hour).".into(),
                        action: RowAction::TrafficDensity,
                    });
                    out.push(MenuEntry {
                        label: "Pedestrian Density Multiplier".into(),
                        tag: None,
                        tag_emerald: false,
                        control: RowControl::Stepper(format!("{:.2}x", t.ped_density)),
                        desc:
                            "Scales ambient crowd density (0.00x ghost town to 2.00x dense crowds)."
                                .into(),
                        action: RowAction::PedDensity,
                    });
                    out.push(MenuEntry {
                        label: "Reveal Full Leonida Map (Clear Fog-of-War)".into(),
                        tag: Some("MAP"),
                        tag_emerald: true,
                        control: RowControl::Action("REVEAL"),
                        desc: "Incrementally reveals the entire pause map fog-of-war without hitching.".into(),
                        action: RowAction::RevealMap,
                    });
                } else {
                    out.push(sec("PED & ANIMAL SPAWNER SEARCH RESULTS"));
                    for (i, p) in PED_MODELS.iter().enumerate() {
                        if p.label.to_ascii_lowercase().contains(&q)
                            || p.model.to_ascii_lowercase().contains(&q)
                            || p.category.to_ascii_lowercase().contains(&q)
                        {
                            out.push(MenuEntry {
                                label: format!("{}  [{}]", p.label, p.category),
                                tag: None,
                                tag_emerald: false,
                                control: RowControl::Action("SPAWN PED"),
                                desc: format!("Spawns ped model '{}' nearby.", p.model),
                                action: RowAction::SpawnPedModel(i),
                            });
                            if out.len() >= 120 {
                                break;
                            }
                        }
                    }
                }
            }

            // ================= TAB 5: MENU SETTINGS & DIAGNOSTICS =================
            5 => {
                out.push(sec("MENU APPEARANCE & CONTROLS"));
                out.push(MenuEntry {
                    label: "Toggle Hotkey".into(),
                    tag: Some("KEY"),
                    tag_emerald: true,
                    control: RowControl::Stepper(self.prefs.hotkey_name().to_owned()),
                    desc: "Keyboard key to open/close the Cheat & Director Menu (default: F5)."
                        .into(),
                    action: RowAction::PrefHotkey,
                });
                out.push(MenuEntry {
                    label: "Controller Shortcut (RB + D-Pad Left)".into(),
                    tag: None,
                    tag_emerald: true,
                    control: RowControl::Toggle(self.prefs.controller_chord),
                    desc: "Opens/closes the trainer on gamepad via Right Bumper + D-Pad Left."
                        .into(),
                    action: RowAction::PrefControllerChord,
                });
                out.push(MenuEntry {
                    label: "Visual Theme".into(),
                    tag: Some("STYLE"),
                    tag_emerald: true,
                    control: RowControl::Stepper(self.prefs.theme.label().to_owned()),
                    desc: "Matches PegasusVI F1/F2 & Launcher Obsidian & Gold glass styling."
                        .into(),
                    action: RowAction::PrefTheme,
                });
                out.push(MenuEntry {
                    label: "Screen Position".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(self.prefs.position.label().to_owned()),
                    desc: "Anchors the trainer panel at Center, Top-Left, or Top-Right.".into(),
                    action: RowAction::PrefPosition,
                });
                out.push(MenuEntry {
                    label: "UI Scale".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Stepper(self.prefs.scale_label().to_owned()),
                    desc: "DPI scaling factor across 1080p, 1440p, and 4K displays.".into(),
                    action: RowAction::PrefScale,
                });
                out.push(MenuEntry {
                    label: "Save Preferences to pegasus_trainer.ini".into(),
                    tag: Some("INI"),
                    tag_emerald: true,
                    control: RowControl::Action("SAVE INI"),
                    desc: "Writes hotkey, theme, position, scale & spawner preferences to mods\\pegasus_trainer.ini.".into(),
                    action: RowAction::SavePrefs,
                });
                out.push(MenuEntry {
                    label: "Reload Preferences & Saved Waypoints".into(),
                    tag: None,
                    tag_emerald: false,
                    control: RowControl::Action("RELOAD"),
                    desc:
                        "Reloads pegasus_trainer.ini and pegasus_trainer_waypoints.ini from disk."
                            .into(),
                    action: RowAction::ReloadPrefs,
                });

                out.push(sec("LIVE ENGINE & HOOK DIAGNOSTICS"));
                let (base, natives, spawn_ok, is_1021) = script_hook::runtime_stats();
                let tid = script_hook::elected_thread_id();
                let ticks = script_hook::tick_count();
                out.push(MenuEntry {
                    label: "Title Image Base".into(),
                    tag: if is_1021 { Some("1.0.2.1") } else { None },
                    tag_emerald: is_1021,
                    control: RowControl::Info(format!("{base:#014x}")),
                    desc: "Mapped base address of game_scarlett_master.exe inside PegasusVI."
                        .into(),
                    action: RowAction::None,
                });
                out.push(MenuEntry {
                    label: "Resolved RAGE Natives".into(),
                    tag: Some("SCAN"),
                    tag_emerald: natives > 6000,
                    control: RowControl::Info(format!("{natives} handlers")),
                    desc: "Runtime .pdata + .text native handlers resolved cleanly without hardcoded RVAs.".into(),
                    action: RowAction::None,
                });
                out.push(MenuEntry {
                    label: "Script Thread Hook".into(),
                    tag: if script_hook::is_hook_active() {
                        Some("ACTIVE")
                    } else {
                        Some("WAIT")
                    },
                    tag_emerald: script_hook::is_hook_active(),
                    control: RowControl::Info(format!("TID {tid} | {ticks} ticks")),
                    desc: "Elected per-frame game script thread driving native execution safely."
                        .into(),
                    action: RowAction::None,
                });
                out.push(MenuEntry {
                    label: "Async Entity Spawner (Pin/Unpin)".into(),
                    tag: if spawn_ok { Some("READY") } else { Some("OFF") },
                    tag_emerald: spawn_ok,
                    control: RowControl::Info(if spawn_ok {
                        "Pattern Verified".into()
                    } else {
                        "Unavailable".into()
                    }),
                    desc:
                        "Strong-handle pin/unpin engine helpers for vehicle, ped & weapon creation."
                            .into(),
                    action: RowAction::None,
                });
                out.push(MenuEntry {
                    label: "Compositor & Multi-FG Safety".into(),
                    tag: Some("D3D12"),
                    tag_emerald: true,
                    control: RowControl::Info("PegasusVI Overlay Ring".into()),
                    desc: "Rendered via PegasusVI CustomMod overlay layer — 100% HDR & DLSS 2x-6x FG safe.".into(),
                    action: RowAction::None,
                });

                out.push(sec("VERIFIED 1.0.2.1 KEYPAD & SAFE CODES (21)"));
                for (i, &(loc, code)) in KEYPAD_CODES.iter().enumerate() {
                    out.push(MenuEntry {
                        label: loc.to_owned(),
                        tag: Some("CODE"),
                        tag_emerald: true,
                        control: RowControl::Info(code.to_owned()),
                        desc: format!("Verified 1.0.2.1 keypad / safe combination for {loc}: {code} (Enter to toast)."),
                        action: RowAction::ShowKeypadCode(i),
                    });
                }
            }
            _ => {}
        }

        out
    }

    fn build_view_model(&self, entries: &[MenuEntry], tel: &TelemetrySnapshot) -> MenuViewModel {
        let total = entries.len();
        let visible = self.visible();
        let top = self.scroll[self.tab].min(total.saturating_sub(visible));
        let focused_idx = self.cursor[self.tab].min(total.saturating_sub(1));

        let mut rows = Vec::with_capacity(visible);
        for (slot, entry) in entries.iter().skip(top).take(visible).enumerate() {
            let abs = top + slot;
            rows.push(UiRowView {
                label: entry.label.clone(),
                tag: entry.tag,
                tag_emerald: entry.tag_emerald,
                control: entry.control.clone(),
                focused: abs == focused_idx && !matches!(entry.control, RowControl::SectionHeader),
                hovered: matches!(self.hover, HitTarget::Row(i, _) if i == slot)
                    && !matches!(entry.control, RowControl::SectionHeader),
            });
        }

        let (_, natives, _, _) = script_hook::runtime_stats();
        let tid = script_hook::elected_thread_id();
        let hook_state = if tid >= 0 {
            format!("SCRIPT THREAD #{tid}")
        } else if script_hook::is_hook_active() {
            "HOOKED (LOADING)".into()
        } else {
            "INITIALIZING".into()
        };
        let subtitle =
            format!("GTA VI 1.0.2.1  ·  {natives} natives  ·  {hook_state}  ·  Built-in mod");
        let footer_desc = entries
            .get(focused_idx)
            .filter(|e| !matches!(e.control, RowControl::SectionHeader))
            .map(|e| e.desc.clone())
            .unwrap_or_else(|| {
                "No matches. Edit the search or press Backspace to remove a character.".into()
            });
        let footer_coords = format!(
            "XYZ: {:.1}, {:.1}, {:.1}",
            tel.player_pos[0], tel.player_pos[1], tel.player_pos[2]
        );
        let placeholder = match self.tab {
            1 => "Search 1,948 collectibles and 1,414 landmarks",
            2 => "Search 361 vehicles by name or class",
            3 => "Search 1.0.2.1 weapons by name",
            _ => "Search 761 ped and animal models",
        };

        MenuViewModel {
            theme: self.prefs.theme,
            subtitle,
            badge_text: if self.prefs.controller_chord {
                format!("{}   /   RB + Left", self.prefs.hotkey_name())
            } else {
                self.prefs.hotkey_name().to_owned()
            },
            tabs: TABS,
            active_tab: self.tab,
            hovered_tab: if let HitTarget::Tab(i) = self.hover {
                Some(i)
            } else {
                None
            },
            search_hovered: self.hover == HitTarget::SearchBox,
            search_enabled: Self::search_enabled_for_tab(self.tab),
            search_active: self.search_active,
            search_query: self.search_queries[self.tab].clone(),
            search_placeholder: placeholder,
            rows,
            total_rows: total,
            scroll_offset: top,
            footer_desc,
            footer_toast: tel.status_toast.clone(),
            footer_coords,
            footer_hint: if self.search_active {
                "Type to search       Backspace   Delete       Enter / A   Done"
            } else {
                "WASD / D-pad   Move      ← →   Adjust      Enter / Click / A   Apply"
            },
            close_hovered: self.hover == HitTarget::Close,
            hotkey: self.prefs.hotkey_name(),
            hovered_page: if let HitTarget::Page(i) = self.hover {
                Some(i)
            } else {
                None
            },
        }
    }
}
