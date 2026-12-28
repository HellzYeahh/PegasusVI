//! One monotonic sample per paint. Interactive bounds stay fixed during motion.
use std::time::{Duration, Instant};

use super::{ActionId, LauncherState, Tab};

pub(super) const STRIP_MS: u32 = 33;
const PAGE: Duration = Duration::from_millis(172);
const RAIL: Duration = Duration::from_millis(184);
const MENU: Duration = Duration::from_millis(116);
const SCROLL: Duration = Duration::from_millis(96);
const CONTROL: Duration = Duration::from_millis(74);
const SELECT: Duration = Duration::from_millis(112);
const PRESS: Duration = Duration::from_millis(60);
const SHINE: Duration = Duration::from_millis(520);

struct Tween {
    from: f32,
    to: f32,
    start: Instant,
}

impl Tween {
    fn at(value: f32, now: Instant) -> Self {
        Self {
            from: value,
            to: value,
            start: now,
        }
    }

    fn sample(&self, now: Instant, duration: Duration) -> f32 {
        let t = now.duration_since(self.start).as_secs_f32() / duration.as_secs_f32();
        if t >= 1.0 || self.from == self.to {
            return self.to;
        }
        self.to + (self.from - self.to) * (1.0 - t).powi(3)
    }

    fn follow(&mut self, target: f32, now: Instant, duration: Duration, active: &mut bool) -> f32 {
        let value = self.sample(now, duration);
        if self.to != target {
            self.from = value;
            self.to = target;
            self.start = now;
        }
        *active |= value != target;
        value
    }
}

// Two damped responses share a destination. Velocity is in tabs per RAIL duration.
// This polynomial has the supplied initial slope and reaches exact rest at t = 1.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Edge {
    x: f32,
    v: f32,
}

impl Edge {
    fn sample(self, target: f32, t: f32, damping: i32) -> Self {
        if t == 0.0 {
            return self;
        }
        let d = self.x - target;
        let k = self.v + damping as f32 * d;
        let decay = (1.0 - t).powi(damping - 1);
        Self {
            x: target + (d + k * t) * (1.0 - t) * decay,
            v: (self.v - (damping + 1) as f32 * k * t) * decay,
        }
    }
}

struct Rail {
    start: Instant,
    target: f32,
    from: [Edge; 2],
}

impl Rail {
    fn at(x: f32, now: Instant) -> Self {
        Self {
            start: now,
            target: x,
            from: [Edge { x, v: 0.0 }; 2],
        }
    }

    fn sample(&self, now: Instant) -> [Edge; 2] {
        let t =
            (now.saturating_duration_since(self.start).as_secs_f32() / RAIL.as_secs_f32()).min(1.0);
        [
            self.from[0].sample(self.target, t, 9),
            self.from[1].sample(self.target, t, 4),
        ]
    }

    fn follow(&mut self, index: f32, now: Instant) -> bool {
        if index != self.target {
            self.from = self.sample(now);
            self.start = now;
            self.target = index;
        }
        now.saturating_duration_since(self.start) < RAIL
            && self.from != [Edge { x: index, v: 0.0 }; 2]
    }

    fn edges(&self, now: Instant) -> (f32, f32) {
        let [fast, slow] = self.sample(now);
        let center = (fast.x + slow.x) * 0.5;
        // Smooth even at a reversal, with at most 0.48 extra tab widths on a long jump.
        let gap2 = (fast.x - slow.x).powi(2);
        let extra = 0.24 * gap2 / (gap2 + 0.24 * 0.24);
        (center - extra, center + extra)
    }
}

#[derive(PartialEq)]
enum Page {
    Tab(Tab, Option<super::QuickPage>),
    Setup,
    Review,
    Files(usize),
    NativeBakePrompt,
}

struct Control {
    action: ActionId,
    enabled: bool,
    hover: Tween,
    press: Tween,
    selection: Tween,
}

pub(super) struct Feedback {
    pub hover: f32,
    pub press: f32,
    pub selection: f32,
}

pub(super) struct Motion {
    now: Instant,
    page: Option<Page>,
    animate: bool,
    pub(super) skyline: Option<super::golden_sky::Skyline>,
    sky_elapsed: Duration,
    glow_elapsed: Duration,
    ambient: Option<(Instant, bool)>,
    entrance: Tween,
    direction: f32,
    menu: Tween,
    menu_open: bool,
    scroll: Tween,
    pub(super) scroll_y: f32,
    rail: Rail,
    controls: Vec<Control>,
    pub hover: Option<usize>,
    pub down: Option<usize>,
    pub active: bool,
}

impl Default for Motion {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            now,
            page: None,
            animate: true,
            skyline: None,
            sky_elapsed: Duration::ZERO,
            glow_elapsed: Duration::ZERO,
            ambient: None,
            entrance: Tween::at(1.0, now),
            direction: 0.0,
            menu: Tween::at(1.0, now),
            menu_open: false,
            scroll: Tween::at(0.0, now),
            scroll_y: 0.0,
            rail: Rail::at(0.0, now),
            controls: Vec::new(),
            hover: None,
            down: None,
            active: false,
        }
    }
}

impl Motion {
    // Only the window advances this clock. Offscreen frames have a fixed phase.
    pub fn live_frame(&mut self, state: &LauncherState, now: Instant, animate: bool) {
        self.animate = animate;
        let run = animate
            && !state.has_modal()
            && state.picker.is_none()
            && !state.closing
            && !state.game_running
            && !state.prewarm.running;
        if !run {
            self.ambient = None;
            return;
        }
        let home = state.play_home();
        if let Some((last, was_home)) = self.ambient.replace((now, home)) {
            let elapsed = now.saturating_duration_since(last);
            self.glow_elapsed += elapsed;
            if home && was_home {
                self.sky_elapsed += elapsed;
            }
        }
    }

    pub fn pause(&mut self) {
        self.ambient = None;
        self.active = false;
    }

    pub fn breath(&self) -> f32 {
        if !self.animate {
            return 0.5;
        }
        let phase = self.glow_elapsed.as_secs_f32() * std::f32::consts::TAU / 7.5;
        0.5 - 0.5 * phase.cos()
    }

    pub fn sky_seconds(&self) -> f32 {
        self.sky_elapsed.as_secs_f32()
    }

    #[cfg(test)]
    pub fn set_preview_seconds(&mut self, phase: f32) {
        self.sky_elapsed = Duration::from_secs_f32(phase);
        self.glow_elapsed = self.sky_elapsed;
    }

    pub fn interval_ms(&self) -> u32 {
        match self.ambient {
            _ if self.active => 8,
            Some((_, true)) => 16,
            Some((_, false)) => STRIP_MS,
            None => 0,
        }
    }

    // Called after scroll_by, while the original delta still distinguishes a wheel
    // step from Home, End, Page Up/Down or a step truncated at a boundary.
    pub fn scroll_input(&mut self, state: &LauncherState, delta: f32, now: Instant) {
        let to = state.current_scroll();
        if !self.animate || delta.abs() > 56.0 || (to - self.scroll.to - delta).abs() > 0.01 {
            self.scroll = Tween::at(to, now);
        } else if to != self.scroll.to {
            let from = if self.menu_open {
                self.scroll_y
            } else {
                self.scroll.sample(now, SCROLL)
            };
            // Give the initial wheel notch a small head start, even on a same-tick paint.
            let start = if from == self.scroll.to {
                now.checked_sub(Duration::from_millis(6)).unwrap_or(now)
            } else {
                now
            };
            self.scroll = Tween { from, to, start };
        }
    }

    fn sample_scroll(&mut self, state: &LauncherState, page: &Page, now: Instant) {
        let to = state.current_scroll();
        if !self.animate
            || self.page.as_ref() != Some(page)
            || self.scroll.to != to
            || self.scroll.from > state.max_scroll_y[state.active_tab.index()]
        {
            self.scroll = Tween::at(to, now);
        } else if self.scroll.from != to && (state.picker.is_some() || self.down.is_some()) {
            // Hold the last presented row under a pressed pointer or an open picker.
            self.scroll.from = self.scroll_y;
            self.scroll.start = now;
            return;
        } else if self.menu_open && self.scroll.from != to {
            self.scroll.start = now;
        }
        self.scroll_y = self.scroll.sample(now, SCROLL);
        self.active |= self.scroll_y != to;
    }

    pub fn begin(&mut self, state: &LauncherState, now: Instant) {
        self.now = now;
        self.active = false;
        let page = if state.hyperion.native_bake_prompt.is_some() {
            Page::NativeBakePrompt
        } else if !state.setup.visible() {
            Page::Tab(state.active_tab, state.quick_page)
        } else if let Some(n) = state.setup.file_page {
            Page::Files(n)
        } else if state.setup.preview.is_some() {
            Page::Review
        } else {
            Page::Setup
        };
        self.sample_scroll(state, &page, now);
        let index = state.active_tab.index() as f32;
        let was_open = self.menu_open;
        self.menu_open = state.picker.is_some();
        if self.menu_open && !was_open && self.page.is_some() {
            self.menu = Tween::at(0.0, now);
        }
        if self.page.is_none() {
            self.rail = Rail::at(index, now);
        } else if self.page.as_ref() != Some(&page) {
            self.direction = match (&self.page, &page) {
                (Some(Page::Tab(old, _)), Page::Tab(new, sub))
                    if new.index() < old.index() || (old == new && sub.is_none()) =>
                {
                    -1.0
                }
                _ => 1.0,
            };
            self.entrance = Tween::at(0.0, now);
            // A second tab press can land on the retained header before this paint.
            // Never carry a page control, picker or modal press into a new layout.
            if was_open
                || self.menu_open
                || state.closing
                || !matches!((&self.page, &page), (Some(Page::Tab(..)), Page::Tab(..)))
            {
                self.hover = None;
                self.down = None;
            } else {
                self.hover = self.hover.filter(|&slot| slot < Tab::ALL.len());
                self.down = self.down.filter(|&slot| {
                    self.hover == Some(slot)
                        && self.controls.get(slot).is_some_and(|c| {
                            c.enabled && c.action == ActionId::SelectTab(Tab::ALL[slot])
                        })
                });
            }
        }
        self.page = Some(page);
        if !self.animate {
            self.entrance = Tween::at(1.0, now);
            self.menu = Tween::at(1.0, now);
            self.rail = Rail::at(index, now);
            return;
        }
        self.entrance.follow(1.0, now, PAGE, &mut self.active);
        if self.menu_open {
            self.menu.follow(1.0, now, MENU, &mut self.active);
        }
        self.active |= self.rail.follow(index, now);
    }

    pub fn rail_edges(&self) -> (f32, f32) {
        self.rail.edges(self.now)
    }

    pub fn glide(&self) -> f32 {
        self.direction * self.remaining()
    }

    pub fn menu_remaining(&self) -> f32 {
        if self.menu_open {
            1.0 - self.menu.sample(self.now, MENU)
        } else {
            0.0
        }
    }

    pub fn remaining(&self) -> f32 {
        1.0 - self.entrance.sample(self.now, PAGE)
    }

    // Preserve a perceptible response even for a complete tap between two WM_PAINTs.
    pub fn tap(&mut self, index: usize, now: Instant) {
        if let Some(control) = self.controls.get_mut(index) {
            let intensity = control.press.sample(now, PRESS).max(0.7);
            control.press = Tween {
                from: intensity,
                to: 0.0,
                start: now,
            };
        }
    }

    // The hover tween starts exactly once per entry. Only gold buttons request
    // the longer highlight and keep scheduling frames beyond the base hover.
    pub fn shine(&mut self, slot: usize) -> Option<f32> {
        let hover = &self.controls.get(slot)?.hover;
        if !self.animate || self.hover != Some(slot) || hover.to == 0.0 {
            return None;
        }
        let t = self
            .now
            .saturating_duration_since(hover.start)
            .as_secs_f32()
            / SHINE.as_secs_f32();
        if t >= 1.0 {
            return None;
        }
        self.active = true;
        Some(t)
    }

    pub fn finish(&mut self, count: usize) {
        self.controls.truncate(count);
    }

    // A command can have multiple buttons (e.g. Play in the header and the hero).
    // Track individual hit slots, dropping history when their binding changes.
    pub fn feedback(
        &mut self,
        slot: usize,
        action: &ActionId,
        enabled: bool,
        selected: bool,
    ) -> Feedback {
        let now = self.now;
        let selected = f32::from(selected);
        let new_control = || Control {
            action: action.clone(),
            enabled,
            hover: Tween::at(0.0, now),
            press: Tween::at(0.0, now),
            selection: Tween::at(selected, now),
        };
        if slot == self.controls.len() {
            self.controls.push(new_control());
        }
        let c = &mut self.controls[slot];
        if &c.action != action {
            *c = new_control();
        }
        c.enabled = enabled;
        let hot = enabled && self.hover == Some(slot);
        let pressed = hot && self.down == Some(slot);
        if !self.animate {
            c.hover = Tween::at(f32::from(hot), now);
            c.press = Tween::at(f32::from(pressed), now);
            c.selection = Tween::at(selected, now);
        }
        Feedback {
            hover: c
                .hover
                .follow(f32::from(hot), now, CONTROL, &mut self.active),
            press: c
                .press
                .follow(f32::from(pressed), now, PRESS, &mut self.active),
            selection: c.selection.follow(selected, now, SELECT, &mut self.active),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sky_ticks_only_on_an_active_home_surface() {
        let root = std::env::temp_dir().join(format!("launcher-clock-{}", std::process::id()));
        let mut state = crate::ui::preview::tests::fixture(root);
        let mut motion = Motion::default();
        let start = motion.now;
        let at = |ms| start + Duration::from_millis(ms);
        motion.begin(&state, start);
        assert_eq!(motion.interval_ms(), 0);
        motion.live_frame(&state, start, true);
        motion.live_frame(&state, at(250), true);
        assert_eq!(motion.interval_ms(), 16);
        assert_eq!(motion.sky_seconds(), 0.25);
        motion.pause();
        assert_eq!(motion.interval_ms(), 0);
        motion.live_frame(&state, at(5000), true);
        assert_eq!(motion.sky_seconds(), 0.25);
        state.show_play(Some(crate::ui::QuickPage::All));
        motion.live_frame(&state, at(5100), true);
        motion.begin(&state, at(5100));
        assert_eq!(motion.interval_ms(), 8);
        motion.begin(&state, at(5400));
        assert_eq!(motion.interval_ms(), STRIP_MS);
        state.active_tab = Tab::Health;
        motion.live_frame(&state, at(5500), true);
        assert_eq!(motion.interval_ms(), STRIP_MS);
        assert_eq!(motion.sky_seconds(), 0.25);
        state.show_play(None);
        state.open_setup();
        motion.live_frame(&state, at(5700), true);
        assert_eq!(motion.interval_ms(), 0);
        state.setup.open = false;
        state.game_running = true;
        motion.live_frame(&state, at(5800), true);
        assert_eq!(motion.interval_ms(), 0);
        state.game_running = false;
        motion.live_frame(&state, at(6000), false);
        motion.begin(&state, at(6000));
        assert_eq!(motion.remaining(), 0.0);
        assert_eq!(motion.interval_ms(), 0);
        assert_eq!(motion.sky_seconds(), 0.25);
        motion.set_preview_seconds(2.5);
        motion.begin(&state, at(7000));
        assert_eq!(motion.sky_seconds(), 2.5);
        assert_eq!(motion.breath(), 0.5);
        let mut preview = Motion::default();
        for (phase, expected) in [(0.0, 0.0), (3.75, 1.0), (7.5, 0.0)] {
            preview.set_preview_seconds(phase);
            assert!((preview.breath() - expected).abs() < 0.0001);
            assert_eq!(preview.interval_ms(), 0);
        }
    }

    #[test]
    fn only_a_valid_second_tab_press_survives_the_first_repaint() {
        let mut state = crate::ui::preview::tests::fixture(std::env::temp_dir().join("rapid-tabs"));
        let mut m = Motion::default();
        let now = m.now;
        m.begin(&state, now);
        for tab in Tab::ALL {
            m.feedback(tab.index(), &ActionId::SelectTab(tab), true, false);
        }
        let slot = Tab::Shaders.index();
        // Click Health, then press Shaders before Health's first paint.
        state.active_tab = Tab::Health;
        m.hover = Some(slot);
        m.down = Some(slot);
        m.begin(&state, now);
        assert_eq!(m.down.take(), Some(slot));
        state.active_tab = Tab::Shaders;
        m.begin(&state, now);
        assert_eq!(m.down, None, "hover alone must not invent another press");

        for (i, action, enabled) in [
            (Tab::ALL.len(), ActionId::LaunchGame, true),
            (slot, ActionId::SelectTab(Tab::Play), true),
            (slot, ActionId::SelectTab(Tab::Shaders), false),
        ] {
            m.feedback(i, &action, enabled, false);
            m.hover = Some(i);
            m.down = Some(i);
            state.active_tab = if state.active_tab == Tab::Play {
                Tab::Health
            } else {
                Tab::Play
            };
            m.begin(&state, now);
            assert_eq!(m.down, None);
        }

        m.feedback(slot, &ActionId::SelectTab(Tab::Shaders), true, false);
        m.hover = Some(slot);
        m.down = Some(slot);
        state.active_tab = Tab::Diagnostics;
        state.picker = Some((ActionId::ToggleInquisitorMode, 0));
        m.begin(&state, now);
        assert_eq!(m.down, None);
        state.picker = None;
        m.begin(&state, now);
        m.hover = Some(slot);
        m.down = Some(slot);
        state.open_setup();
        m.begin(&state, now);
        assert_eq!((m.hover, m.down), (None, None));
    }

    #[test]
    fn rail_stretches_catches_up_and_retargets_with_momentum() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut rail = Rail::at(0.0, start);
        assert!(!rail.follow(0.0, start));
        assert!(rail.follow(1.0, start));
        let (left, right) = rail.edges(at(8));
        assert!(right > left && left > 0.0);
        let (left, right) = rail.edges(at(40));
        assert!(right - left > 0.25 && right < 1.0);
        let (left, right) = rail.edges(at(125));
        assert!(left > 0.96 && right - left < 0.03);
        assert_eq!(rail.edges(start + RAIL), (1.0, 1.0));

        rail.follow(6.0, at(200));
        for (ms, target) in [(232, 0.0), (252, 4.0), (271, 1.0), (315, 6.0)] {
            let before = rail.sample(at(ms));
            let bounds = rail.edges(at(ms));
            assert!(before.iter().any(|e| e.v.abs() > 0.1));
            assert!(rail.follow(target, at(ms)));
            assert_eq!(rail.sample(at(ms)), before, "position and velocity at {ms}");
            assert_eq!(rail.edges(at(ms)), bounds);
            for tick in 0..=184 {
                let (l, r) = rail.edges(at(ms + tick));
                assert!(l <= r && r - l <= 0.481);
            }
        }
        assert!(!rail.follow(6.0, at(315) + RAIL));
        assert_eq!(rail.edges(at(315) + RAIL), (6.0, 6.0));
    }

    #[test]
    fn wheel_retargets_from_the_visible_value_and_holds_for_a_picker() {
        let mut state =
            crate::ui::preview::tests::fixture(std::env::temp_dir().join("wheel-fixture"));
        state.active_tab = Tab::Diagnostics;
        state.max_scroll_y[Tab::Diagnostics.index()] = 500.0;
        let mut m = Motion::default();
        let start = m.now;
        let at = |ms| start + Duration::from_millis(ms);
        m.begin(&state, start);
        state.scroll_by(56.0);
        m.scroll_input(&state, 56.0, at(1));
        m.begin(&state, at(1));
        assert!((5.0..16.0).contains(&m.scroll_y));
        assert_eq!(m.interval_ms(), 8);
        m.begin(&state, at(25));
        let displayed = m.scroll_y;
        assert!((32.0..56.0).contains(&displayed));
        state.scroll_by(-56.0);
        m.scroll_input(&state, -56.0, at(25));
        m.begin(&state, at(25));
        assert_eq!(m.scroll_y, displayed);
        m.begin(&state, at(41));
        assert!((0.0..displayed).contains(&m.scroll_y));
        let held = m.scroll_y;
        m.down = Some(9);
        m.begin(&state, at(49));
        assert_eq!(m.scroll_y, held);
        m.down = None;
        state.picker = Some((ActionId::ToggleInquisitorMode, 0));
        m.begin(&state, at(70));
        m.begin(&state, at(500));
        assert_eq!(m.scroll_y, held);
        assert_eq!(m.interval_ms(), 0);
        state.picker = None;
        m.begin(&state, at(501));
        assert_eq!(m.scroll_y, held);
        m.begin(&state, at(597));
        assert_eq!((m.scroll_y, m.interval_ms()), (0.0, 0));
    }

    #[test]
    fn jumps_clamps_page_restoration_and_reduced_motion_skip_scroll_easing() {
        let mut state = crate::ui::preview::tests::fixture(std::env::temp_dir().join("wheel-jump"));
        state.active_tab = Tab::Shaders;
        state.max_scroll_y[Tab::Shaders.index()] = 380.0;
        let mut m = Motion::default();
        let now = m.now;
        m.begin(&state, now);
        for delta in [360.0, 56.0, -f32::MAX, 324.0, f32::MAX] {
            state.scroll_by(delta);
            m.scroll_input(&state, delta, now);
            m.begin(&state, now);
            assert_eq!(m.scroll_y, state.current_scroll());
            assert!(!m.active);
        }
        state.scroll_by(-56.0);
        m.scroll_input(&state, -56.0, now);
        m.begin(&state, now);
        assert!(m.scroll_y > state.current_scroll());
        state.active_tab = Tab::Health;
        m.begin(&state, now);
        assert_eq!(m.scroll_y, 0.0);
        state.active_tab = Tab::Shaders;
        m.begin(&state, now);
        assert_eq!(m.scroll_y, 324.0);
        state.scroll_by(-56.0);
        m.scroll_input(&state, -56.0, now);
        m.live_frame(&state, now, false);
        m.begin(&state, now);
        assert_eq!((m.scroll_y, m.interval_ms()), (268.0, 0));
    }

    #[test]
    fn pages_and_menus_respond_immediately_and_snap_when_motion_is_off() {
        let mut state =
            crate::ui::preview::tests::fixture(std::env::temp_dir().join("fluid-fixture"));
        let mut m = Motion::default();
        let start = m.now;
        let at = |ms| start + Duration::from_millis(ms);
        m.begin(&state, start);
        state.active_tab = Tab::Updates;
        m.live_frame(&state, at(1), true);
        m.begin(&state, at(1));
        assert_eq!((m.glide(), m.interval_ms()), (1.0, 8));
        m.begin(&state, at(9));
        assert!(m.glide() < 0.9 && m.rail_edges().1 > 0.0);
        m.begin(&state, at(90));
        assert!((0.0..0.15).contains(&m.glide()));
        m.begin(&state, at(185));
        assert_eq!((m.glide(), m.interval_ms()), (0.0, 33));
        state.active_tab = Tab::Diagnostics;
        m.begin(&state, at(190));
        assert_eq!(m.glide(), -1.0);
        m.begin(&state, at(390));
        state.picker = Some((ActionId::ToggleInquisitorMode, 0));
        m.live_frame(&state, at(400), true);
        m.begin(&state, at(400));
        assert_eq!((m.menu_remaining(), m.interval_ms()), (1.0, 8));
        m.begin(&state, at(440));
        assert!((0.0..0.4).contains(&m.menu_remaining()));
        m.begin(&state, at(516));
        assert_eq!((m.menu_remaining(), m.interval_ms()), (0.0, 0));
        state.show_play(None);
        m.live_frame(&state, at(520), false);
        m.begin(&state, at(520));
        assert_eq!(m.rail_edges(), (0.0, 0.0));
        assert_eq!(m.glide(), 0.0);
        state.picker = Some((ActionId::ToggleSkipIntro, 0));
        m.begin(&state, at(530));
        assert_eq!((m.menu_remaining(), m.interval_ms()), (0.0, 0));
    }

    #[test]
    fn shine_follows_one_hover_entry_and_respects_disabled_controls() {
        let mut m = Motion::default();
        let start = m.now;
        let sample = |m: &mut Motion, ms, hot: bool, enabled| {
            m.now = start + Duration::from_millis(ms);
            m.active = false;
            m.hover = hot.then_some(0);
            m.feedback(0, &ActionId::LaunchGame, enabled, false);
            m.shine(0)
        };
        assert_eq!(sample(&mut m, 0, true, true), Some(0.0));
        assert_eq!(sample(&mut m, 260, true, true), Some(0.5));
        assert_eq!(m.interval_ms(), 8);
        assert_eq!(sample(&mut m, 520, true, true), None);
        assert_eq!(m.interval_ms(), 0);
        assert_eq!(sample(&mut m, 720, true, true), None);
        assert_eq!(sample(&mut m, 820, false, true), None);
        assert_eq!(sample(&mut m, 930, true, true), Some(0.0));
        assert_eq!(sample(&mut m, 950, true, false), None);
        m.animate = false;
        assert_eq!(sample(&mut m, 970, true, true), None);
        assert_eq!(m.interval_ms(), 0);
    }

    #[test]
    fn reversal_samples_current_ink_and_settles_without_more_ticks() {
        let now = Instant::now();
        let mut active = false;
        let mut tween = Tween::at(0.0, now);
        assert_eq!(tween.follow(1.0, now, CONTROL, &mut active), 0.0);
        assert!(active);
        let reverse = now + CONTROL / 3;
        let value = tween.sample(reverse, CONTROL);
        assert!(value > 0.5 && value < 1.0);
        assert_eq!(tween.follow(0.0, reverse, CONTROL, &mut active), value);
        active = false;
        assert_eq!(
            tween.follow(0.0, reverse + CONTROL, CONTROL, &mut active),
            0.0
        );
        assert!(!active);
    }

    #[test]
    fn subframe_click_lights_only_the_pressed_instance() {
        let mut motion = Motion::default();
        let action = ActionId::LaunchGame;
        for i in 0..2 {
            motion.feedback(i, &action, true, false);
        }
        motion.tap(1, motion.now);
        assert_eq!(motion.feedback(0, &action, true, false).press, 0.0);
        assert!(motion.feedback(1, &action, true, false).press > 0.5);
        assert_eq!(
            motion
                .feedback(1, &ActionId::PrepareGame, true, false)
                .press,
            0.0
        );
    }
}
