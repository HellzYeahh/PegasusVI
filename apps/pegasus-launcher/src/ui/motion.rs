//! Sample the same monotonic timestamp for all controls in a paint. Only ink moves.
use std::time::{Duration, Instant};

use super::{ActionId, LauncherState, Tab};

const PAGE: Duration = Duration::from_millis(180);
const CONTROL: Duration = Duration::from_millis(110);
const PRESS: Duration = Duration::from_millis(90);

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

#[derive(PartialEq)]
enum Page {
    Tab(Tab),
    Setup,
    Review,
    Files(usize),
    NativeBakePrompt,
}

struct Control {
    action: ActionId,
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
    entrance: Tween,
    rail: Tween,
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
            entrance: Tween::at(1.0, now),
            rail: Tween::at(0.0, now),
            controls: Vec::new(),
            hover: None,
            down: None,
            active: false,
        }
    }
}

impl Motion {
    pub fn begin(&mut self, state: &LauncherState, now: Instant) {
        self.now = now;
        self.active = false;
        let page = if state.hyperion.native_bake_prompt.is_some() {
            Page::NativeBakePrompt
        } else if !state.setup.visible() {
            Page::Tab(state.active_tab)
        } else if let Some(n) = state.setup.file_page {
            Page::Files(n)
        } else if state.setup.preview.is_some() {
            Page::Review
        } else {
            Page::Setup
        };
        let index = state.active_tab.index() as f32;
        if self.page.is_none() {
            self.rail = Tween::at(index, now);
        } else if self.page.as_ref() != Some(&page) {
            self.entrance = Tween::at(0.0, now);
            self.down = None;
            // The sidebar controls stay fixed across tab changes.
            if state.has_modal()
                || !matches!(self.page, Some(Page::Tab(_)))
                || self.hover.is_some_and(|slot| slot >= Tab::ALL.len())
            {
                self.hover = None;
            }
        }
        self.page = Some(page);
        self.entrance.follow(1.0, now, PAGE, &mut self.active);
        self.rail.follow(index, now, PAGE, &mut self.active);
    }

    pub fn rail(&self) -> f32 {
        self.rail.sample(self.now, PAGE)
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
        let hot = enabled && self.hover == Some(slot);
        let pressed = hot && self.down == Some(slot);
        Feedback {
            hover: c
                .hover
                .follow(f32::from(hot), now, CONTROL, &mut self.active),
            press: c
                .press
                .follow(f32::from(pressed), now, PRESS, &mut self.active),
            selection: c.selection.follow(selected, now, CONTROL, &mut self.active),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
