//! Obsidian & Gold Glass 6-tab Cheat & Director Menu layout, hit-testing, and rasterizer.

use super::motion::Frame;
use crate::config::{PositionMode, ThemeKind};

use super::draw::{Rect, Surface, lerp_rgb};
use super::font::{
    self,
    FontFace::{self, MonoSemibold, UiBold, UiRegular, UiSemibold},
};

const WIDTH: i32 = 528;
const HEADER: i32 = 84;
const TAB_H: i32 = 40;
const TAB_TOP: i32 = HEADER + 12;
const LIST_TOP: i32 = TAB_TOP + TAB_H * 2 + 20;
const FOOTER: i32 = 254;
const ARROW: i32 = 34;
const GUTTER: i32 = 28;
type Color = [u8; 3];

#[derive(Clone, Copy)]
pub struct Palette {
    pub frame_bg: [u8; 3],
    pub card_bg: [u8; 3],
    pub header_bg: [u8; 3],
    pub row_bg: [u8; 3],
    pub row_focus_bg: [u8; 3],
    pub row_hover_bg: [u8; 3],
    pub border: [u8; 3],
    pub accent_dark: [u8; 3],
    pub accent: [u8; 3],
    pub accent_light: [u8; 3],
    pub accent_wash: [u8; 3],
    pub text_primary: [u8; 3],
    pub text_muted: [u8; 3],
    pub emerald_bg: [u8; 3],
    pub emerald_fg: [u8; 3],
    pub amber_bg: [u8; 3],
    pub amber_fg: [u8; 3],
    pub toggle_off_bg: [u8; 3],
    pub toggle_knob_off: [u8; 3],
    pub toggle_knob_on: [u8; 3],
}

pub fn palette_for(theme: ThemeKind) -> Palette {
    match theme {
        ThemeKind::ObsidianGold => Palette {
            frame_bg: [8, 10, 13],
            card_bg: [14, 16, 20],
            header_bg: [20, 24, 31],
            row_bg: [18, 22, 29],
            row_focus_bg: [32, 36, 46],
            row_hover_bg: [26, 31, 41],
            border: [44, 51, 64],
            accent_dark: [158, 118, 56],
            accent: [229, 184, 105],
            accent_light: [248, 232, 198],
            accent_wash: [44, 36, 22],
            text_primary: [242, 244, 248],
            text_muted: [142, 152, 170],
            emerald_bg: [18, 46, 36],
            emerald_fg: [110, 231, 183],
            amber_bg: [48, 36, 18],
            amber_fg: [251, 191, 36],
            toggle_off_bg: [36, 42, 54],
            toggle_knob_off: [164, 174, 192],
            toggle_knob_on: [14, 16, 20],
        },
        ThemeKind::MidnightNeon => Palette {
            frame_bg: [7, 9, 15],
            card_bg: [12, 15, 24],
            header_bg: [18, 23, 36],
            row_bg: [16, 21, 33],
            row_focus_bg: [26, 36, 56],
            row_hover_bg: [22, 30, 48],
            border: [40, 56, 82],
            accent_dark: [26, 132, 168],
            accent: [56, 212, 248],
            accent_light: [188, 242, 255],
            accent_wash: [18, 42, 54],
            text_primary: [240, 246, 255],
            text_muted: [136, 154, 180],
            emerald_bg: [16, 46, 40],
            emerald_fg: [94, 234, 212],
            amber_bg: [48, 34, 20],
            amber_fg: [251, 191, 36],
            toggle_off_bg: [32, 42, 58],
            toggle_knob_off: [158, 176, 198],
            toggle_knob_on: [10, 14, 22],
        },
        ThemeKind::ViceSunset => Palette {
            frame_bg: [12, 8, 15],
            card_bg: [18, 13, 23],
            header_bg: [27, 19, 34],
            row_bg: [23, 17, 30],
            row_focus_bg: [42, 27, 48],
            row_hover_bg: [34, 23, 41],
            border: [62, 42, 72],
            accent_dark: [186, 62, 128],
            accent: [248, 116, 176],
            accent_light: [255, 206, 168],
            accent_wash: [52, 24, 42],
            text_primary: [248, 242, 250],
            text_muted: [168, 146, 178],
            emerald_bg: [20, 48, 40],
            emerald_fg: [110, 231, 183],
            amber_bg: [54, 34, 20],
            amber_fg: [253, 186, 116],
            toggle_off_bg: [44, 34, 54],
            toggle_knob_off: [176, 160, 190],
            toggle_knob_on: [18, 13, 23],
        },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RowControl {
    Toggle(bool),
    Stepper(String),
    Action(&'static str),
    Info(String),
    SectionHeader,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UiRowView {
    pub label: String,
    pub tag: Option<&'static str>,
    pub tag_emerald: bool,
    pub control: RowControl,
    pub focused: bool,
    pub hovered: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MenuViewModel {
    pub theme: ThemeKind,
    pub subtitle: String,
    pub badge_text: String,
    pub tabs: &'static [&'static str],
    pub active_tab: usize,
    pub hovered_tab: Option<usize>,
    pub search_enabled: bool,
    pub search_active: bool,
    pub search_query: String,
    pub search_placeholder: &'static str,
    pub rows: Vec<UiRowView>,
    pub total_rows: usize,
    pub scroll_offset: usize,
    pub footer_desc: String,
    pub footer_toast: String,
    pub footer_coords: String,
    pub footer_hint: &'static str,
    pub search_hovered: bool,
    pub close_hovered: bool,
    pub hotkey: &'static str,
    pub hovered_page: Option<i32>,
}

/// Host menu mode uses absolute output pixels, regardless of the saved anchor.
pub const MENU_MODE: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub scale: f32,
    pub width: u32,
    pub height: u32,
}

impl Layout {
    pub fn new((w, h): (u32, u32), preference: f32) -> Self {
        let w = w.clamp(1, 4096);
        let h = h.clamp(1, 2160);
        let ideal = if preference > 0.0 {
            preference
        } else {
            (h as f32 / 1080.0).clamp(2.0 / 3.0, 2.0)
        };
        // Preserve a readable minimum viewport even with a large explicit zoom.
        let scale = ideal
            .min(w as f32 / WIDTH as f32)
            .min(h as f32 / 690.0)
            .max(0.5);
        Self {
            scale,
            width: ((WIDTH as f32 * scale).round() as u32).min(w),
            height: h,
        }
    }

    pub fn origin(self, output: (u32, u32), position: PositionMode) -> (i32, i32) {
        let dx = output.0.saturating_sub(self.width).min(i32::MAX as u32) as i32;
        match position {
            PositionMode::TopLeft => (0, 0),
            PositionMode::TopRight => (dx, 0),
            PositionMode::Center => (dx / 2, (output.1.saturating_sub(self.height) / 2) as i32),
        }
    }

    fn px(self, n: i32) -> i32 {
        (n as f32 * self.scale).round() as i32
    }

    fn rect(self, x: i32, y: i32, w: i32, h: i32) -> Rect {
        Rect::new(
            self.px(x),
            self.px(y),
            self.px(x + w) - self.px(x),
            self.px(y + h) - self.px(y),
        )
    }

    fn size(self, n: i32) -> u32 {
        self.px(n).max(10) as u32
    }

    pub(super) fn footer(self) -> i32 {
        self.height as i32 - self.px(FOOTER)
    }

    fn list_top(self, search: bool) -> i32 {
        self.px(LIST_TOP + if search { 52 } else { 0 })
    }

    fn list_height(self, search: bool) -> i32 {
        self.footer() - self.px(18) - self.list_top(search)
    }

    pub fn capacity(self, search: bool) -> usize {
        let row_height = if search { 62.0 } else { 68.0 };
        (self.list_height(search) as f32 / (row_height * self.scale))
            .round()
            .max(1.0) as usize
    }
}

/// All input uses the most recently submitted frame, including the slide offset.
pub struct MenuGeometry {
    pub layout: Layout,
    pub close_btn: Rect,
    pub buttons: [Rect; 3],
    pub tabs: Vec<Rect>,
    pub search_box: Option<Rect>,
    pub rows: Vec<(Rect, Rect)>,
    pub scrollbar: Option<(Rect, Rect)>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HitTarget {
    Close,
    Tab(usize),
    SearchBox,
    Row(usize, i32),
    Scroll(usize),
    Page(i32),
    #[default]
    None,
}

pub(super) fn compute_geometry(vm: &MenuViewModel, l: Layout, frame: Frame) -> MenuGeometry {
    let tabs = (0..vm.tabs.len())
        .map(|i| {
            l.rect(
                20 + (i % 3) as i32 * 165,
                TAB_TOP + (i / 3) as i32 * (TAB_H + 6),
                158,
                TAB_H,
            )
        })
        .collect();
    let count = l.capacity(vm.search_enabled);
    let top = l.list_top(vm.search_enabled);
    let height = l.list_height(vm.search_enabled);
    let dx = (frame.offset() * l.scale).round() as i32;
    let search_box = vm.search_enabled.then(|| {
        let mut r = l.rect(20, LIST_TOP, WIDTH - 40, 40);
        r.x += dx;
        r
    });
    let edge = |n: usize| top + (height * n as i32 / count as i32);
    let rows = vm
        .rows
        .iter()
        .take(count)
        .enumerate()
        .map(|(slot, row)| {
            let r = Rect::new(
                l.px(12) + dx,
                edge(slot),
                l.px(WIDTH - 24),
                edge(slot + 1) - edge(slot),
            );
            let width = match row.control {
                RowControl::Stepper(_) => 224,
                RowControl::Toggle(_) => 92,
                RowControl::Action(_) => 110,
                RowControl::Info(_) => 216,
                RowControl::SectionHeader => 0,
            };
            let ctrl = Rect::new(
                l.px(WIDTH - GUTTER - width) + dx,
                r.y + (r.h - l.px(44)) / 2,
                l.px(width),
                l.px(44),
            );
            (r, ctrl)
        })
        .collect();
    let scrollbar = (vm.total_rows > count).then(|| {
        let track = Rect::new(l.px(WIDTH - 7), top, l.px(3).max(2), height);
        let thumb = (height * count as i32 / vm.total_rows as i32).max(l.px(28));
        let y = (height - thumb) * vm.scroll_offset.min(vm.total_rows - count) as i32
            / (vm.total_rows - count) as i32;
        (track, Rect::new(track.x, top + y, track.w, thumb))
    });
    MenuGeometry {
        layout: l,
        close_btn: Rect::new(WIDTH - 62, 20, 42, 42).scaled(l.scale),
        buttons: std::array::from_fn(|i| {
            Rect::new(
                l.px(20 + 165 * i as i32),
                l.height as i32 - l.px(64),
                l.px(158),
                l.px(44),
            )
        }),
        tabs,
        search_box,
        rows,
        scrollbar,
    }
}

pub fn hit_test(vm: &MenuViewModel, geo: &MenuGeometry, x: i32, y: i32) -> HitTarget {
    if geo.layout.width < 264 || geo.layout.height < 345 {
        return HitTarget::None;
    }
    for (button, hit) in
        geo.buttons
            .iter()
            .zip([HitTarget::Page(-1), HitTarget::Page(1), HitTarget::Close])
    {
        if button.contains(x, y) {
            return hit;
        }
    }
    if geo.close_btn.contains(x, y) {
        return HitTarget::Close;
    }
    for (idx, r) in geo.tabs.iter().enumerate() {
        if r.contains(x, y) {
            return HitTarget::Tab(idx);
        }
    }
    if geo.search_box.is_some_and(|sb| sb.contains(x, y)) {
        return HitTarget::SearchBox;
    }
    if let Some((track, thumb)) = geo.scrollbar {
        let gutter = geo.layout.px(5);
        if Rect::new(track.x - gutter, track.y, track.w + 2 * gutter, track.h).contains(x, y) {
            let travel = (track.h - thumb.h).max(1);
            let ratio = (y - track.y - thumb.h / 2).clamp(0, travel) as f32 / travel as f32;
            return HitTarget::Scroll(
                (ratio * (vm.total_rows - geo.rows.len()) as f32).round() as usize
            );
        }
    }
    for (slot, &(r, c)) in geo.rows.iter().enumerate() {
        let control = &vm.rows[slot].control;
        if !r.contains(x, y) || matches!(control, RowControl::SectionHeader) {
            continue;
        }
        let dir = if matches!(control, RowControl::Stepper(_)) && c.contains(x, y) {
            let arrow = geo.layout.px(ARROW);
            if x < c.x + arrow {
                -1
            } else if x >= c.right() - arrow {
                1
            } else {
                0
            }
        } else {
            0
        };
        return HitTarget::Row(slot, dir);
    }
    HitTarget::None
}

#[derive(Clone, Copy)]
enum Align {
    Left,
    Center,
    Right,
}

/// Split only at UTF-8 boundaries, preferring a word break for wrapped text.
fn split_line(face: FontFace, size: u32, s: &str, width: i32) -> (&str, &str) {
    let fits = |text: &str| font::measure(face, size, text).0 as i32 <= width;
    if fits(s) {
        return (s, "");
    }
    let mut end = 0;
    for (i, ch) in s.char_indices() {
        if ch.is_whitespace() {
            if !fits(&s[..i]) {
                break;
            }
            end = i;
        }
    }
    if end == 0 {
        end = s
            .char_indices()
            .map(|(i, ch)| i + ch.len_utf8())
            .take_while(|&i| fits(&s[..i]))
            .last()
            .unwrap_or(0);
    }
    (s[..end].trim_end(), s[end..].trim_start())
}

struct Painter<'a> {
    canvas: &'a mut Surface,
    layout: Layout,
    p: Palette,
}

impl Painter<'_> {
    fn text(
        &mut self,
        area: Rect,
        face: FontFace,
        size: i32,
        text: &str,
        color: Color,
        align: Align,
    ) {
        let size = self.layout.size(size);
        let (w, h) = font::measure(face, size, text);
        if area.w <= 0 || text.is_empty() {
            return;
        }
        let shortened;
        let (text, w) = if w as i32 > area.w {
            if area.w < 16 {
                return;
            }
            shortened = font::truncate(face, size, text, area.w as u32);
            (shortened.as_str(), font::measure(face, size, &shortened).0)
        } else {
            (text, w)
        };
        let gap = area.w - w as i32;
        #[cfg(test)]
        assert!(gap >= 0, "text wider than its slot: {text:?} / {area:?}");
        let x = area.x
            + match align {
                Align::Left => 0,
                Align::Center => gap / 2,
                Align::Right => gap,
            };
        self.canvas
            .draw_text(x, area.y + (area.h - h as i32) / 2, face, size, text, color);
    }

    fn lines(
        &mut self,
        area: Rect,
        face: FontFace,
        size: i32,
        text: &str,
        color: Color,
        align: Align,
    ) {
        let (a, b) = split_line(face, self.layout.size(size), text, area.w);
        if b.is_empty() {
            self.text(area, face, size, a, color, align);
        } else {
            let mut size = size.min(16);
            let (mut a, mut b) = split_line(face, self.layout.size(size), text, area.w);
            while size > 14 && font::measure(face, self.layout.size(size), b).0 as i32 > area.w {
                size -= 1;
                (a, b) = split_line(face, self.layout.size(size), text, area.w);
            }
            if b.is_empty() {
                self.text(area, face, size, a, color, align);
                return;
            }
            let h = self.layout.px(size + 5).min(area.h / 2);
            self.text(
                Rect::new(area.x, area.y + area.h / 2 - h, area.w, h),
                face,
                size,
                a,
                color,
                align,
            );
            self.text(
                Rect::new(area.x, area.y + area.h / 2, area.w, h),
                face,
                size,
                b,
                color,
                align,
            );
        }
    }

    fn header(&mut self, vm: &MenuViewModel, geo: &MenuGeometry, f: Frame) {
        use Align::*;
        let l = self.layout;
        let p = self.p;
        let bg = p.header_bg;
        self.canvas.fill_rect(l.rect(0, 0, WIDTH, HEADER), bg, 1.0);
        self.canvas.fill_gradient_h(
            l.rect(0, 0, WIDTH, 3),
            p.accent_dark,
            p.accent_light,
            p.accent,
        );
        super::crest::draw(
            include_bytes!("../../../../assets/pegasus.ico"),
            l.px(17),
            l.px(18),
            l.px(48),
            |x, y, rgb, alpha| {
                self.canvas
                    .fill_rect(Rect::new(x, y, 1, 1), rgb, alpha * f.open);
            },
        );
        self.text(
            l.rect(78, 9, 216, 40),
            UiBold,
            29,
            "PegasusVI",
            lerp_rgb(p.text_muted, p.text_primary, f.open),
            Left,
        );
        self.text(
            l.rect(78, 45, 216, 25),
            UiBold,
            16,
            "Cheat & Director",
            p.accent,
            Left,
        );
        self.text(
            l.rect(290, 21, 158, 42),
            UiSemibold,
            15,
            &vm.badge_text,
            lerp_rgb(p.text_muted, p.text_primary, 0.35),
            Right,
        );
        self.canvas
            .fill_rect(l.rect(0, HEADER - 1, WIDTH, 1), p.border, 1.0);
        let b = geo.close_btn;
        if vm.close_hovered {
            self.canvas
                .fill_rounded(b, l.px(5) as f32, p.accent_wash, f.hover);
        }
        self.text(
            b,
            UiRegular,
            29,
            "×",
            if vm.close_hovered {
                p.accent
            } else {
                p.text_muted
            },
            Center,
        );
        for (idx, (&label, &r)) in vm.tabs.iter().zip(&geo.tabs).enumerate() {
            let active = vm.active_tab == idx;
            let hover = vm.hovered_tab == Some(idx);
            let amount = if active {
                f.tab
            } else if idx == f.previous_tab {
                1.0 - f.tab
            } else {
                0.0
            };
            let base = if hover {
                lerp_rgb(p.header_bg, p.row_hover_bg, f.hover)
            } else {
                p.header_bg
            };
            self.canvas.fill_rounded(
                r,
                l.px(4) as f32,
                lerp_rgb(base, p.accent_wash, amount),
                1.0,
            );
            self.text(
                r,
                UiBold,
                17,
                label,
                lerp_rgb(
                    if hover {
                        p.text_primary
                    } else {
                        lerp_rgb(p.text_muted, p.text_primary, 0.43)
                    },
                    p.accent_light,
                    amount,
                ),
                Center,
            );
        }
        let active = geo.tabs[vm.active_tab];
        let from = geo.tabs[f.previous_tab];
        let h = l.px(3).max(2);
        let x = active.x + ((from.x - active.x) as f32 * (1.0 - f.tab)) as i32;
        if from.y != active.y {
            self.canvas.fill_rect(
                Rect::new(from.x, from.bottom() - h, from.w, h),
                p.accent,
                1.0 - f.tab,
            );
        }
        self.canvas.fill_rect(
            Rect::new(x, active.bottom() - h, active.w, h),
            p.accent,
            if from.y == active.y { f.open } else { f.tab },
        );
        if let Some(r) = geo.search_box {
            let level = if vm.search_active {
                f.search
            } else if vm.search_hovered {
                0.5
            } else {
                1.0 - f.search
            };
            self.canvas
                .fill_rounded(r, l.px(5) as f32, p.header_bg, 1.0);
            self.canvas.stroke_rounded(
                r,
                l.px(5) as f32,
                l.scale.max(1.0),
                lerp_rgb(p.border, p.accent, level),
                1.0,
            );
            let query = if vm.search_active {
                format!("{}│", vm.search_query)
            } else if vm.search_query.is_empty() {
                vm.search_placeholder.to_owned()
            } else {
                vm.search_query.clone()
            };
            self.text(
                Rect::new(r.x + l.px(13), r.y, r.w - l.px(70), r.h),
                UiRegular,
                16,
                &query,
                if vm.search_active || !vm.search_query.is_empty() {
                    p.text_primary
                } else {
                    p.text_muted
                },
                Left,
            );
            self.text(
                Rect::new(r.right() - l.px(62), r.y, l.px(48), r.h),
                UiSemibold,
                15,
                if vm.search_active { "Enter" } else { "/" },
                p.accent,
                Right,
            );
        }
    }

    fn row(&mut self, row: &UiRowView, slot: usize, (r, c): (Rect, Rect), f: Frame) {
        use Align::*;
        let l = self.layout;
        let p = self.p;
        let fade = 0.24 + 0.76 * (f.open * f.tab);
        let tint = |color| lerp_rgb(p.card_bg, color, fade);
        let left = r.x + l.px(GUTTER - 12);
        if matches!(row.control, RowControl::SectionHeader) {
            let label = Rect::new(left, r.y, r.w - l.px(32), r.h);
            self.lines(label, UiBold, 14, &row.label, tint(p.accent), Left);
            self.canvas.fill_rect(
                Rect::new(left, r.bottom() - 1, label.w, 1),
                p.accent_dark,
                0.55 * fade,
            );
            return;
        }
        let level = if row.focused {
            f.focus
        } else if f.previous_slot == Some(slot) {
            1.0 - f.focus
        } else {
            0.0
        };
        let pulse = if row.focused { 1.0 - f.press } else { 0.0 };
        let base = if row.hovered {
            lerp_rgb(p.row_bg, p.row_hover_bg, f.hover)
        } else {
            p.row_bg
        };
        let bg = lerp_rgb(
            lerp_rgb(base, p.row_focus_bg, level),
            p.accent,
            0.14 * pulse,
        );
        self.canvas.fill_rect(r, tint(bg), 1.0);
        self.canvas.fill_rect(
            Rect::new(left, r.bottom() - 1, r.w - l.px(32), 1),
            p.border,
            0.63 * fade,
        );
        if level > 0.0 {
            self.canvas
                .fill_rect(Rect::new(r.x, r.y, l.px(4), r.h), p.accent, level * fade);
        }
        let mut label = Rect::new(left, r.y, c.x - left - l.px(12), r.h);
        if let Some(tag) = row.tag {
            let tw = font::measure(UiSemibold, l.size(12), tag).0 as i32 + l.px(14);
            let lw = font::measure(UiSemibold, l.size(17), &row.label).0 as i32;
            let x = (left + lw + l.px(10)).min(label.right() - tw);
            let b = Rect::new(x, r.y + (r.h - l.px(23)) / 2, tw, l.px(23));
            let (bg, fg) = if row.tag_emerald {
                (p.emerald_bg, p.emerald_fg)
            } else {
                (p.amber_bg, p.amber_fg)
            };
            self.canvas.fill_rounded(b, l.px(4) as f32, tint(bg), 1.0);
            self.text(b, UiSemibold, 12, tag, tint(fg), Center);
            label.w = x - left - l.px(8);
        }
        self.lines(
            label,
            UiSemibold,
            17,
            &row.label,
            tint(lerp_rgb(p.text_primary, p.accent_light, level)),
            Left,
        );
        match &row.control {
            RowControl::Toggle(on) => {
                let w = l.px(46);
                let h = l.px(24);
                let b = Rect::new(c.right() - w, c.y + (c.h - h) / 2, w, h);
                let t = if *on { 1.0 - pulse } else { pulse };
                self.canvas.fill_rounded(
                    b,
                    h as f32 / 2.0,
                    tint(lerp_rgb(p.toggle_off_bg, p.accent, t)),
                    1.0,
                );
                let pad = l.px(3);
                let d = h - 2 * pad;
                let knob = Rect::new(
                    b.x + pad + ((w - h) as f32 * t).round() as i32,
                    b.y + pad,
                    d,
                    d,
                );
                self.canvas.fill_rounded(
                    knob,
                    d as f32 / 2.0,
                    tint(lerp_rgb(p.toggle_knob_off, p.toggle_knob_on, t)),
                    1.0,
                );
                self.text(
                    Rect::new(c.x, c.y, c.w - w - l.px(8), c.h),
                    UiSemibold,
                    13,
                    if *on { "ON" } else { "OFF" },
                    tint(if *on { p.accent } else { p.text_muted }),
                    Right,
                );
            }
            RowControl::Action(s) => {
                self.canvas.fill_rounded(
                    c,
                    l.px(5) as f32,
                    tint(lerp_rgb(p.accent_wash, p.accent, level)),
                    1.0,
                );
                self.canvas.stroke_rounded(
                    c,
                    l.px(5) as f32,
                    l.scale.max(1.0),
                    p.accent_dark,
                    fade * 0.65,
                );
                self.text(
                    Rect {
                        y: c.y + (pulse * l.px(3) as f32) as i32,
                        ..c
                    },
                    UiBold,
                    13,
                    s,
                    tint(lerp_rgb(p.accent_light, p.card_bg, level)),
                    Center,
                );
            }
            RowControl::Stepper(s) => {
                let w = l.px(ARROW);
                let dy = (pulse * l.px(3) as f32) as i32;
                self.canvas
                    .fill_rounded(c, l.px(5) as f32, tint(p.frame_bg), 1.0);
                for (dir, x) in [(-1, c.x), (1, c.right() - w)] {
                    let b = Rect::new(x, c.y, w, c.h);
                    let active = if f.step == dir { pulse } else { 0.0 };
                    self.canvas.fill_rounded(
                        b,
                        l.px(4) as f32,
                        tint(lerp_rgb(p.header_bg, p.accent_dark, active)),
                        1.0,
                    );
                    self.text(
                        b,
                        UiSemibold,
                        23,
                        if dir < 0 { "‹" } else { "›" },
                        tint(p.accent),
                        Center,
                    );
                }
                let value = Rect::new(c.x + w, c.y + dy, c.w - 2 * w, c.h);
                self.lines(value, UiSemibold, 15, s, tint(p.accent_light), Center);
            }
            RowControl::Info(s) => self.lines(c, MonoSemibold, 14, s, tint(p.text_muted), Right),
            RowControl::SectionHeader => {}
        }
    }

    fn footer(&mut self, vm: &MenuViewModel, geo: &MenuGeometry, f: Frame) {
        use Align::*;
        let p = self.p;
        let l = self.layout;
        let y = l.footer();
        let band = |x, dy, w, h| Rect::new(l.px(x), y + l.px(dy), l.px(w), l.px(h));
        let line = |dy, h| band(GUTTER, dy, WIDTH - 2 * GUTTER, h);
        self.canvas
            .fill_rect(band(0, 0, WIDTH, FOOTER), p.header_bg, 1.0);
        self.canvas.fill_rect(band(0, 0, WIDTH, 1), p.border, 1.0);
        let index = vm
            .rows
            .iter()
            .position(|r| r.focused)
            .map_or(0, |i| vm.scroll_offset + i + 1);
        let status = if vm.footer_toast.is_empty() {
            vm.tabs[vm.active_tab]
        } else {
            &vm.footer_toast
        };
        let t = if vm.footer_toast.is_empty() {
            1.0
        } else {
            f.toast
        };
        self.lines(
            band(GUTTER, 5 + ((1.0 - t) * 4.0) as i32, 360, 34),
            UiSemibold,
            14,
            status,
            lerp_rgb(
                p.header_bg,
                if vm.footer_toast.is_empty() {
                    p.accent
                } else {
                    p.emerald_fg
                },
                t,
            ),
            Left,
        );
        self.text(
            band(WIDTH - GUTTER - 108, 8, 108, 30),
            MonoSemibold,
            14,
            &format!("{index} / {}", vm.total_rows),
            p.text_muted,
            Right,
        );
        self.lines(
            line(38, 46),
            UiRegular,
            16,
            &vm.footer_desc,
            p.text_primary,
            Left,
        );
        self.text(
            line(87, 24),
            MonoSemibold,
            14,
            &vm.footer_coords,
            p.accent_light,
            Left,
        );
        self.text(
            line(111, 23),
            UiRegular,
            14,
            &vm.subtitle,
            p.text_muted,
            Left,
        );
        self.canvas.fill_rect(line(138, 1), p.border, 1.0);
        self.text(
            line(143, 22),
            UiSemibold,
            14,
            vm.footer_hint,
            p.text_primary,
            Left,
        );
        self.text(
            line(165, 22),
            UiRegular,
            14,
            "Tab / Q E / LB RB   Tabs      Esc / B   Back      Wheel   Scroll",
            p.text_muted,
            Left,
        );
        let close = format!("Close  [{}]", vm.hotkey);
        for (i, (r, label)) in geo
            .buttons
            .iter()
            .zip(["Page Up", "Page Down", &close])
            .enumerate()
        {
            let hover = if i == 2 {
                vm.close_hovered
            } else {
                vm.hovered_page == Some(if i == 0 { -1 } else { 1 })
            };
            self.canvas.fill_rounded(
                *r,
                l.px(5) as f32,
                if hover { p.accent_wash } else { p.card_bg },
                1.0,
            );
            self.canvas.stroke_rounded(
                *r,
                l.px(5) as f32,
                l.scale.max(1.0),
                if hover { p.accent } else { p.border },
                1.0,
            );
            self.text(
                *r,
                UiBold,
                15,
                label,
                if hover {
                    p.accent_light
                } else {
                    p.text_primary
                },
                Center,
            );
        }
    }
}

pub(super) fn render_menu_into(
    vm: &MenuViewModel,
    geo: &MenuGeometry,
    frame: Frame,
    canvas: &mut Surface,
) {
    let l = geo.layout;
    let p = palette_for(vm.theme);
    canvas.reset(l.width, l.height, p.card_bg);
    let mut paint = Painter {
        canvas,
        layout: l,
        p,
    };
    // A minimized host can temporarily report an unusable output.
    if l.width < 264 || l.height < 345 {
        return;
    }
    paint.header(vm, geo, frame);
    for (slot, (row, &rects)) in vm.rows.iter().zip(&geo.rows).enumerate() {
        paint.row(row, slot, rects, frame);
    }
    if let Some((track, thumb)) = geo.scrollbar {
        paint.canvas.fill_rect(track, p.border, 0.6);
        paint.canvas.fill_rect(thumb, p.accent, 1.0);
    }
    paint.footer(vm, geo, frame);
    paint.canvas.fill_rect(
        Rect::new(l.width as i32 - 1, 0, 1, l.height as i32),
        p.border,
        1.0,
    );
}
