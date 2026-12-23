//! Live-only transition clock. The renderer gets a value snapshot and never
//! holds this lock while measuring glyphs or drawing a frame.
use super::*;
use std::time::{Duration, Instant};

const PAGE: Duration = Duration::from_millis(180);
const FEEDBACK: Duration = Duration::from_millis(110);

#[derive(Default)]
struct Motion {
    last: Option<MenuView>,
    page: Option<Instant>,
    popup: Option<Instant>,
    choice: Option<Instant>,
    row: Option<Instant>,
    row_slot: Option<usize>,
    direction: i32,
}

#[derive(Clone, Copy)]
pub(in super::super) struct Frame {
    pub slide: i32,
    pub page: f32,
    pub popup: f32,
    pub choice: f32,
    pub row: f32,
    pub row_slot: Option<usize>,
}

impl Frame {
    pub const STILL: Self = Self {
        slide: 0,
        page: 1.,
        popup: 1.,
        choice: 1.,
        row: 1.,
        row_slot: None,
    };
}

fn progress(start: &mut Option<Instant>, now: Instant, duration: Duration) -> f32 {
    let Some(t) = *start else { return 1. };
    let elapsed = now.saturating_duration_since(t);
    if elapsed >= duration {
        *start = None;
        return 1.;
    }
    let remaining = 1. - elapsed.as_secs_f32() / duration.as_secs_f32();
    1. - remaining * remaining * remaining
}

impl Motion {
    fn sample(&mut self, view: &MenuView, now: Instant) -> Frame {
        if let Some(prev) = &self.last {
            let changed = prev.active_tab != view.active_tab;
            if changed {
                self.direction = if view.active_tab > prev.active_tab {
                    1
                } else {
                    -1
                };
                self.page = Some(now);
                self.row = None;
            } else if prev.scroll_offset == view.scroll_offset {
                if let Some(slot) = view.rows.iter().zip(&prev.rows).position(|(new, old)| {
                    new.control != old.control
                        || (new.hovered && !old.hovered)
                        || (new.focused && !old.focused)
                }) {
                    self.row_slot = Some(slot);
                    self.row = Some(now);
                }
            } else {
                self.row = None;
            }
            match (&prev.dropdown, &view.dropdown) {
                (_, None) => {
                    self.popup = None;
                    self.choice = None;
                }
                (Some(old), Some(new)) if !changed && old.row_slot == new.row_slot => {
                    if old.highlighted_index != new.highlighted_index
                        || old.scroll_offset != new.scroll_offset
                    {
                        self.choice = Some(now);
                    }
                }
                _ => {
                    self.popup = Some(now);
                    self.choice = None;
                }
            }
        }
        if self.last.as_ref() != Some(view) {
            self.last = Some(view.clone());
        }
        let page = progress(&mut self.page, now, PAGE);
        Frame {
            slide: self.direction * ((1. - page) * 8.).round() as i32,
            page,
            popup: progress(&mut self.popup, now, FEEDBACK),
            choice: progress(&mut self.choice, now, FEEDBACK),
            row: progress(&mut self.row, now, FEEDBACK),
            row_slot: self.row_slot,
        }
    }

    fn active(&self) -> bool {
        self.page.is_some() || self.popup.is_some() || self.choice.is_some() || self.row.is_some()
    }
}

pub(in super::super) struct LiveMotion(Mutex<Option<Motion>>);

impl LiveMotion {
    pub(in super::super) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub(in super::super) fn sample_if(
        &self,
        view: &MenuView,
        is_current: impl FnOnce() -> bool,
    ) -> Option<(Frame, bool)> {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !is_current() {
            return None;
        }
        let motion = guard.get_or_insert_with(Motion::default);
        let frame = motion.sample(view, Instant::now());
        let active = motion.active();
        Some((frame, active))
    }

    pub(in super::super) fn active(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(Motion::active)
    }

    pub(in super::super) fn reset(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

pub(in super::super) static LIVE: LiveMotion = LiveMotion::new();

pub(in super::super) fn raster_menu_live(view: &MenuView, scale: f32) -> Bitmap {
    let (frame, _) = LIVE
        .sample_if(view, || true)
        .expect("unconditional sample always returns a frame");
    paint::render(view, scale, frame)
}

/// Keep requesting frames until the settled endpoint has actually been drawn.
pub(in super::super) fn animation_active() -> bool {
    LIVE.active()
}

pub(in super::super) fn reset_animation() {
    LIVE.reset();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitions_follow_elapsed_time_and_stop_on_the_final_frame() {
        let mut motion = Motion::default();
        let t = Instant::now();
        let mut v = MenuView {
            title: "PegasusVI".into(),
            tabs: vec!["Display".into(), "Overlay".into()],
            rows: vec![MenuRowView {
                label: "Menu transparency".into(),
                badge: BadgeKind::Live,
                badge_text: "INSTANT".into(),
                control: ControlKind::Dropdown {
                    value: "0%".into(),
                    open: false,
                },
                focused: true,
                hovered: false,
            }],
            total_rows: 1,
            ..MenuView::default()
        };
        let scale = menu_scale(1280, 720);
        assert_eq!(motion.sample(&v, t).page, 1.);
        assert!(!motion.active());
        v.active_tab = 1;
        let start = motion.sample(&v, t);
        let mid = motion.sample(&v, t + PAGE / 2);
        assert!(motion.active() && mid.page > 0.5 && mid.page < 1. && start.slide > mid.slide);
        let end = motion.sample(&v, t + PAGE);
        assert!(!motion.active());
        let still = raster_menu(&v, scale);
        assert_ne!(paint::render(&v, scale, start).texels, still.texels);
        assert_eq!(paint::render(&v, scale, end).texels, still.texels);
        let t = t + PAGE;
        v.dropdown = Some(DropdownPopupView {
            row_slot: 0,
            items: vec!["0%".into(), "10%".into()],
            selected_index: 0,
            highlighted_index: 0,
            scroll_offset: 0,
        });
        let open = motion.sample(&v, t);
        assert_eq!(open.popup, 0.);
        let target = compute_layout(&v).dropdown_items[1].1;
        let t = t + FEEDBACK / 2;
        v.dropdown.as_mut().unwrap().highlighted_index = 1;
        let pick = motion.sample(&v, t);
        assert!(pick.popup > 0. && pick.popup < 1. && pick.choice == 0.);
        assert_ne!(
            paint::render(&v, scale, pick).texels,
            raster_menu(&v, scale).texels
        );
        assert_eq!(
            compute_layout(&v).hit_test(target.x, target.y),
            MenuHit::DropdownItem(1)
        );
        motion.sample(&v, t + FEEDBACK);
        assert!(!motion.active());

        reset_animation();
        let before = raster_menu_live(&v, scale);
        assert!(!animation_active());
        v.active_tab = 0;
        v.dropdown = None;
        raster_menu_live(&v, scale);
        assert!(animation_active());
        reset_animation();
        assert!(!animation_active());
        assert_ne!(before.texels, raster_menu(&v, scale).texels);
        assert_eq!(
            raster_menu_live(&v, scale).texels,
            raster_menu(&v, scale).texels
        );
        reset_animation();
    }
}
