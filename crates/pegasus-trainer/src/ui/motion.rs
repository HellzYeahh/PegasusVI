//! Short event-driven transitions. Sampling consumes the final frame exactly once.
use std::time::Instant;

#[derive(Default)]
pub(super) struct Motion {
    pub opened: Option<Instant>,
    pub tab: Option<Instant>,
    pub previous_tab: usize,
    pub focus: Option<Instant>,
    pub previous_slot: Option<usize>,
    pub press: Option<Instant>,
    pub pressed_index: usize,
    pub direction: i32,
    pub search: Option<Instant>,
    pub toast: Option<Instant>,
    pub hover: Option<Instant>,
}

#[derive(Clone, Copy)]
pub(super) struct Frame {
    pub open: f32,
    pub tab: f32,
    pub previous_tab: usize,
    pub direction: f32,
    pub focus: f32,
    pub previous_slot: Option<usize>,
    pub press: f32,
    pub step: i32,
    pub search: f32,
    pub toast: f32,
    pub hover: f32,
}

impl Frame {
    pub fn offset(self) -> f32 {
        ((self.open - 1.0) + (1.0 - self.tab) * self.direction).clamp(-1.0, 1.0) * 10.0
    }
}

impl Motion {
    pub fn active(&self) -> bool {
        self.opened.is_some()
            || self.tab.is_some()
            || self.focus.is_some()
            || self.press.is_some()
            || self.search.is_some()
            || self.toast.is_some()
            || self.hover.is_some()
    }

    pub fn sample(&mut self, now: Instant, current: usize) -> Frame {
        let ease = |start: &mut Option<Instant>, ms: f32| {
            let Some(at) = *start else { return 1.0 };
            let t = (now.saturating_duration_since(at).as_secs_f32() * 1000.0 / ms).min(1.0);
            if t >= 1.0 {
                *start = None;
            }
            1.0 - (1.0 - t).powi(3)
        };
        let n = super::TABS.len();
        Frame {
            open: ease(&mut self.opened, 180.0),
            tab: ease(&mut self.tab, 175.0),
            previous_tab: self.previous_tab,
            direction: if (current + n - self.previous_tab) % n <= n / 2 {
                1.0
            } else {
                -1.0
            },
            focus: ease(&mut self.focus, 110.0),
            previous_slot: self.previous_slot,
            press: ease(&mut self.press, 125.0),
            step: self.direction,
            search: ease(&mut self.search, 115.0),
            toast: ease(&mut self.toast, 160.0),
            hover: ease(&mut self.hover, 100.0),
        }
    }
}
