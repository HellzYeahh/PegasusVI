//! Obsidian & Gold Glass interactive Settings Menu (`F1`) model, deterministic layout
//! geometry (shared between renderer and mouse hit-testing), and rasterizer.

use std::sync::Mutex;

use super::Bitmap;
use super::draw::{
    Rect, draw_checkmark, draw_chevron, draw_close_x, draw_drop_shadow, fill_gradient_bar,
    fill_rounded_rect, stroke_rounded_rect,
};
use super::font::{self, FontRole};

/// Base logical dimensions of the F1 Settings Modal before output DPI scaling.
pub const LOGICAL_W: i32 = 900;
pub const LOGICAL_H: i32 = 660;
/// Maximum visible setting rows inside the scrollable option viewport.
pub const VISIBLE_ROWS: usize = 9;
/// Maximum visible choices inside a floating dropdown popup before its own scrollbar appears.
pub const MAX_DROPDOWN_VISIBLE: usize = 7;

// Obsidian & Gold Glass palette
const FRAME_BG: [u8; 3] = [9, 11, 14];
const CARD_BG: [u8; 3] = [14, 16, 20]; // #0E1014
const SURFACE_ELEVATED: [u8; 3] = [22, 26, 33]; // #161A21
const SURFACE_HOVER: [u8; 3] = [30, 36, 46]; // #1E242E
const ROW_BG: [u8; 3] = [18, 21, 27];
const ROW_HOVER_BG: [u8; 3] = [26, 32, 42];
const ROW_FOCUSED_BG: [u8; 3] = [30, 35, 45];
const BORDER_SUBTLE: [u8; 3] = [42, 48, 60]; // #2A303C
const ACCENT_GOLD: [u8; 3] = [229, 184, 105]; // #E5B869
const ACCENT_GOLD_LIGHT: [u8; 3] = [248, 232, 198];
const ACCENT_GOLD_DARK: [u8; 3] = [158, 118, 56];
const GOLD_WASH: [u8; 3] = [42, 35, 23];
const TEXT_PRIMARY: [u8; 3] = [242, 244, 248]; // #F2F4F8
const TEXT_MUTED: [u8; 3] = [140, 149, 166]; // #8C95A6
const POPUP_BG: [u8; 3] = [20, 24, 32];
const POPUP_HOVER_BG: [u8; 3] = [40, 34, 24];

const BADGE_LIVE_BG: [u8; 3] = [18, 43, 35];
const BADGE_LIVE_BORDER: [u8; 3] = [31, 84, 66];
const BADGE_LIVE_FG: [u8; 3] = [110, 231, 183];

const BADGE_RESTART_BG: [u8; 3] = [46, 35, 18];
const BADGE_RESTART_BORDER: [u8; 3] = [92, 67, 28];
const BADGE_RESTART_FG: [u8; 3] = [251, 191, 36];

const BADGE_BIND_BG: [u8; 3] = [22, 29, 44];
const BADGE_BIND_BORDER: [u8; 3] = [56, 72, 102];
const BADGE_BIND_FG: [u8; 3] = [176, 194, 224];

const TOGGLE_OFF_BG: [u8; 3] = [34, 40, 52];
const TOGGLE_ON_BG: [u8; 3] = [229, 184, 105];
const TOGGLE_KNOB_OFF: [u8; 3] = [164, 174, 192];
const TOGGLE_KNOB_ON: [u8; 3] = [14, 16, 20];

/// Status badge rendered beside a setting label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadgeKind {
    Live,
    Restart,
    Bind, // keybind input badge
}

/// Interactive right-hand control inside an option row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlKind {
    /// Interactive dropdown box (`[ Value   v ]`).
    Dropdown { value: String, open: bool },
    /// Single-click boolean toggle pill (`[ ON ]` / `[ OFF ]`).
    Toggle { on: bool, label: String },
    /// Click-to-rebind keyboard/mouse keycap button (`[ Shift ]` or active capture state).
    Keybind {
        value: String,
        capturing: bool,
        unbound: bool,
    },
}

/// One visible row in the Settings Menu option list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuRowView {
    pub label: String,
    pub badge: BadgeKind,
    pub badge_text: String,
    pub control: ControlKind,
    pub focused: bool,
    pub hovered: bool,
}

/// State of an open floating dropdown popup anchored to a visible row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropdownPopupView {
    /// Visible slot index (`0..VISIBLE_ROWS`) whose control owns the dropdown.
    pub row_slot: usize,
    /// Full list of selectable items (`Default (...)` + all choices).
    pub items: Vec<String>,
    /// Currently applied item index (receives checkmark).
    pub selected_index: usize,
    /// Currently hovered or keyboard-highlighted item index.
    pub highlighted_index: usize,
    /// Top scrolled item index when `items.len() > MAX_DROPDOWN_VISIBLE`.
    pub scroll_offset: usize,
}

/// Complete view model for the F1 Obsidian & Gold Settings Menu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuView {
    pub title: String,
    pub subtitle: String,
    pub version_badge: String,
    pub tabs: Vec<String>,
    pub active_tab: usize,
    pub hovered_tab: Option<usize>,
    pub close_hovered: bool,
    pub rows: Vec<MenuRowView>,
    pub scroll_offset: usize,
    pub total_rows: usize,
    pub dropdown: Option<DropdownPopupView>,
    pub footer_description: String,
    pub footer_effect: String,
    pub footer_effect_is_live: bool,
    pub footer_status: Option<String>,
    pub footer_status_amber: bool,
    pub footer_hint: String,
    pub reset_label: String,
    pub restart_label: String,
    pub close_label: String,
    pub reset_hovered: bool,
    pub restart_hovered: bool,
    pub footer_close_hovered: bool,
    pub restart_needed: bool,
}

/// Live screen placement of the rendered F1 modal in backbuffer coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenuScreenRect {
    pub back_w: u32,
    pub back_h: u32,
    pub modal_x: i32,
    pub modal_y: i32,
    pub modal_w: u32,
    pub modal_h: u32,
    pub scale: f32,
}

impl MenuScreenRect {
    /// Converts a backbuffer pixel coordinate `(bx, by)` into logical modal coordinates `(lx, ly)`.
    pub fn to_logical(&self, bx: i32, by: i32) -> (i32, i32) {
        let lx = ((bx - self.modal_x) as f32 / self.scale).floor() as i32;
        let ly = ((by - self.modal_y) as f32 / self.scale).floor() as i32;
        (lx, ly)
    }
}

static LIVE_MENU_RECT: Mutex<Option<MenuScreenRect>> = Mutex::new(None);

pub(super) fn set_live_menu_rect(rect: Option<MenuScreenRect>) {
    *LIVE_MENU_RECT.lock().unwrap_or_else(|e| e.into_inner()) = rect;
}

/// Returns the live backbuffer placement of the open F1 modal, if currently displayed.
pub fn live_menu_rect() -> Option<MenuScreenRect> {
    *LIVE_MENU_RECT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Deterministic layout boxes in logical `LOGICAL_W × LOGICAL_H` modal space.
#[derive(Debug, Clone)]
pub struct MenuLayout {
    pub card: Rect,
    pub header: Rect,
    pub header_close: Rect,
    pub tabs: Vec<Rect>,
    pub list_viewport: Rect,
    pub row_rects: Vec<Rect>,
    pub control_rects: Vec<Rect>,
    pub scrollbar_track: Option<Rect>,
    pub scrollbar_thumb: Option<Rect>,
    pub dropdown_box: Option<Rect>,
    pub dropdown_items: Vec<(usize, Rect)>,
    pub dropdown_scrollbar: Option<Rect>,
    pub footer: Rect,
    pub reset_btn: Rect,
    pub restart_btn: Rect,
    pub footer_close_btn: Rect,
}

/// Result of hit-testing a logical modal point `(lx, ly)` against [`MenuLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuHit {
    HeaderClose,
    Tab(usize),
    DropdownItem(usize),
    DropdownBackground,
    RowControl(usize),
    Row(usize),
    ScrollbarTrack(i32),
    ResetTab,
    SaveAndRestart,
    FooterClose,
    ModalBody,
    Outside, // outside modal bounds
}

/// Computes the crisp DPI-appropriate scale factor for the modal given output dimensions.
pub fn menu_scale(output_w: u32, output_h: u32) -> f32 {
    if output_w == 0 || output_h == 0 {
        return 1.0;
    }
    // Target clean legible scale proportional to 1080p baseline, capped inside 90% of output.
    let ideal = (output_h as f32 / 1080.0).clamp(0.75, 2.0);
    let max_w = (output_w as f32 * 0.90) / LOGICAL_W as f32;
    let max_h = (output_h as f32 * 0.90) / LOGICAL_H as f32;
    let s = ideal.min(max_w).min(max_h).clamp(0.55, 2.0);
    // Snap to 1/16 increments for razor-sharp alignment.
    (s * 16.0).round() / 16.0
}

/// Computes deterministic logical rects for every interactive element in `view`.
pub fn compute_layout(view: &MenuView) -> MenuLayout {
    let card = Rect::new(2, 2, LOGICAL_W - 4, LOGICAL_H - 4);
    let header = Rect::new(card.x + 1, card.y + 4, card.w - 2, 56);
    let header_close = Rect::new(header.right() - 48, header.y + 12, 34, 32);

    // Category pill tabs directly below header.
    let tab_y = header.bottom() + 12;
    let tab_h = 34;
    let mut tabs = Vec::with_capacity(view.tabs.len());
    let mut tx = card.x + 22;
    for label in &view.tabs {
        let tw = font::measure_text(FontRole::UiSemibold, 15, label).0 as i32;
        let pill_w = (tw + 32).clamp(84, 175);
        tabs.push(Rect::new(tx, tab_y, pill_w, tab_h));
        tx += pill_w + 10;
    }

    // Option list viewport.
    let list_x = card.x + 22;
    let list_y = tab_y + tab_h + 14;
    let has_scroll = view.total_rows > VISIBLE_ROWS;
    let scroll_w = if has_scroll { 14 } else { 0 };
    let list_w = card.w - 44 - if has_scroll { scroll_w + 10 } else { 0 };
    let row_h = 42;
    let row_gap = 4;
    let list_h = VISIBLE_ROWS as i32 * row_h + (VISIBLE_ROWS as i32 - 1) * row_gap;
    let list_viewport = Rect::new(list_x, list_y, list_w, list_h);

    let mut row_rects = Vec::with_capacity(view.rows.len());
    let mut control_rects = Vec::with_capacity(view.rows.len());
    let ctrl_w = 276;
    let ctrl_h = 30;
    for slot in 0..view.rows.len().min(VISIBLE_ROWS) {
        let ry = list_y + slot as i32 * (row_h + row_gap);
        let r = Rect::new(list_x, ry, list_w, row_h);
        let c = Rect::new(
            r.right() - ctrl_w - 12,
            ry + (row_h - ctrl_h) / 2,
            ctrl_w,
            ctrl_h,
        );
        row_rects.push(r);
        control_rects.push(c);
    }

    let (scrollbar_track, scrollbar_thumb) = if has_scroll {
        let track = Rect::new(list_viewport.right() + 10, list_y, 10, list_h);
        let max_scroll = view.total_rows.saturating_sub(VISIBLE_ROWS).max(1);
        let thumb_h = ((VISIBLE_ROWS as f32 / view.total_rows as f32) * track.h as f32)
            .round()
            .clamp(32.0, track.h as f32) as i32;
        let travel = (track.h - thumb_h).max(0);
        let ratio = (view.scroll_offset.min(max_scroll) as f32) / (max_scroll as f32);
        let thumb_y = track.y + (ratio * travel as f32).round() as i32;
        (
            Some(track),
            Some(Rect::new(track.x, thumb_y, track.w, thumb_h)),
        )
    } else {
        (None, None)
    };

    // Footer bar.
    let footer_y = list_viewport.bottom() + 14;
    let footer = Rect::new(
        card.x + 1,
        footer_y,
        card.w - 2,
        card.bottom() - footer_y - 1,
    );
    let btn_h = 32;
    let btn_y = footer.y + 14;
    let btn_w = |label: &str, min_w: i32| {
        let tw = font::measure_text(FontRole::UiSemibold, 14, label).0 as i32;
        (tw + 24).clamp(min_w, 210)
    };
    let close_w = btn_w(&view.close_label, 96);
    let restart_w = btn_w(&view.restart_label, 128);
    let reset_w = btn_w(&view.reset_label, 96);
    let footer_close_btn = Rect::new(footer.right() - 22 - close_w, btn_y, close_w, btn_h);
    let restart_btn = Rect::new(footer_close_btn.x - 8 - restart_w, btn_y, restart_w, btn_h);
    let reset_btn = Rect::new(restart_btn.x - 8 - reset_w, btn_y, reset_w, btn_h);

    // Floating dropdown popup geometry.
    let mut dropdown_box = None;
    let mut dropdown_items = Vec::new();
    let mut dropdown_scrollbar = None;
    if let Some(dd) = &view.dropdown
        && let Some(&anchor) = control_rects.get(dd.row_slot)
    {
        let visible_n = dd.items.len().min(MAX_DROPDOWN_VISIBLE).max(1);
        let item_h = 31;
        let pad_y = 6;
        let pop_h = visible_n as i32 * item_h + pad_y * 2;
        let pop_w = anchor.w;
        // Open downward when it fits above the bottom edge of the modal; otherwise flip upward.
        let down_y = anchor.bottom() + 4;
        let pop_y = if down_y + pop_h <= card.bottom() - 10 {
            down_y
        } else {
            (anchor.y - 4 - pop_h).max(card.y + 8)
        };
        let box_rect = Rect::new(anchor.x, pop_y, pop_w, pop_h);
        let dd_has_scroll = dd.items.len() > MAX_DROPDOWN_VISIBLE;
        let item_w = pop_w - 12 - if dd_has_scroll { 12 } else { 0 };
        for i in 0..visible_n {
            let item_idx = dd.scroll_offset + i;
            if item_idx >= dd.items.len() {
                break;
            }
            let ir = Rect::new(
                box_rect.x + 6,
                box_rect.y + pad_y + i as i32 * item_h,
                item_w,
                item_h,
            );
            dropdown_items.push((item_idx, ir));
        }
        if dd_has_scroll {
            let track = Rect::new(
                box_rect.right() - 10,
                box_rect.y + pad_y,
                6,
                pop_h - pad_y * 2,
            );
            dropdown_scrollbar = Some(track);
        }
        dropdown_box = Some(box_rect);
    }

    MenuLayout {
        card,
        header,
        header_close,
        tabs,
        list_viewport,
        row_rects,
        control_rects,
        scrollbar_track,
        scrollbar_thumb,
        dropdown_box,
        dropdown_items,
        dropdown_scrollbar,
        footer,
        reset_btn,
        restart_btn,
        footer_close_btn,
    }
}

impl MenuLayout {
    /// Hit-tests logical point `(lx, ly)` against the modal, prioritizing an open floating dropdown.
    pub fn hit_test(&self, lx: i32, ly: i32) -> MenuHit {
        if !self.card.contains(lx, ly) {
            return MenuHit::Outside;
        }
        // Floating dropdown popup intercepts pointer first.
        if let Some(dd_box) = self.dropdown_box
            && dd_box.contains(lx, ly)
        {
            for &(idx, rect) in &self.dropdown_items {
                if rect.contains(lx, ly) {
                    return MenuHit::DropdownItem(idx);
                }
            }
            return MenuHit::DropdownBackground;
        }
        if self.header_close.contains(lx, ly) {
            return MenuHit::HeaderClose;
        }
        for (i, rect) in self.tabs.iter().enumerate() {
            if rect.contains(lx, ly) {
                return MenuHit::Tab(i);
            }
        }
        if let Some(track) = self.scrollbar_track {
            let wide = Rect::new(track.x - 4, track.y, track.w + 8, track.h);
            if wide.contains(lx, ly) {
                return MenuHit::ScrollbarTrack(ly - track.y);
            }
        }
        for (slot, (&row_r, &ctrl_r)) in self
            .row_rects
            .iter()
            .zip(self.control_rects.iter())
            .enumerate()
        {
            if ctrl_r.contains(lx, ly) {
                return MenuHit::RowControl(slot);
            }
            if row_r.contains(lx, ly) {
                return MenuHit::Row(slot);
            }
        }
        if self.reset_btn.contains(lx, ly) {
            return MenuHit::ResetTab;
        }
        if self.restart_btn.contains(lx, ly) {
            return MenuHit::SaveAndRestart;
        }
        if self.footer_close_btn.contains(lx, ly) {
            return MenuHit::FooterClose;
        }
        MenuHit::ModalBody
    }

    /// Returns `true` if `(lx, ly)` is over an interactive clickable control (for hand cursor).
    pub fn is_interactive(&self, lx: i32, ly: i32) -> bool {
        matches!(
            self.hit_test(lx, ly),
            MenuHit::HeaderClose
                | MenuHit::Tab(_)
                | MenuHit::DropdownItem(_)
                | MenuHit::RowControl(_)
                | MenuHit::Row(_)
                | MenuHit::ScrollbarTrack(_)
                | MenuHit::ResetTab
                | MenuHit::SaveAndRestart
                | MenuHit::FooterClose
        )
    }
}

/// What stands between the footer's effect text and its status where the two share a line.
const FOOTER_SEPARATOR: &str = "  ·  ";

/// The widths the footer's texts have at scale `s`: the description's (left of the
/// buttons, which are as wide as their words) and that of the lines below it.
fn footer_rooms(layout: &MenuLayout, s: f32) -> (u32, u32) {
    let spx = |v: f32| (v * s).round().max(1.0) as u32;
    let (footer, reset) = (layout.footer.scale(s), layout.reset_btn.scale(s));
    let description = (reset.x - footer.x - spx(34.0) as i32).max(120) as u32;
    let line = (footer.w - spx(44.0) as i32).max(120) as u32;
    (description, line)
}

/// Whether the footer's two texts below the description (the effect and the status, in
/// either order) fit one line of `room` pixels together at text height `px`.
fn shares_line(px: u32, first: &str, second: &str, room: u32) -> bool {
    let w = |text: &str| font::measure_text(FontRole::UiSemibold, px, text).0;
    w(first) + w(FOOTER_SEPARATOR) + w(second) <= room
}

/// How a view's footer texts fit at a scale, as [`raster_menu`] draws them. What does
/// not fit is lost: the description past its second line is not drawn, and a line
/// wider than its room is cut with `...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FooterFit {
    /// The lines the description wraps to; the first two are drawn.
    pub description_lines: usize,
    /// The effect text fits a line.
    pub effect_fits: bool,
    /// The status (if there is one) fits a line.
    pub status_fits: bool,
    /// The effect and the status share one line; else the second of them is drawn on a
    /// line of its own below the first.
    pub one_line: bool,
    /// The hint fits its line.
    pub hint_fits: bool,
}

impl FooterFit {
    /// Nothing of the footer's texts is lost.
    pub fn whole(&self) -> bool {
        self.description_lines <= 2 && self.effect_fits && self.status_fits && self.hint_fits
    }
}

/// How `view`'s footer texts fit at output scale `scale` (clamped as the menu's is).
pub fn footer_fit(view: &MenuView, scale: f32) -> FooterFit {
    let s = scale.clamp(0.55, 2.0);
    let spx = |v: f32| (v * s).round().max(1.0) as u32;
    let (description, line) = footer_rooms(&compute_layout(view), s);
    let fits = |role, px, text: &str| font::measure_text(role, px, text).0 <= line;
    let status = view.footer_status.as_deref().filter(|t| !t.is_empty());
    FooterFit {
        description_lines: font::wrap_text(
            FontRole::UiRegular,
            spx(14.0),
            &view.footer_description,
            description,
        )
        .len(),
        effect_fits: fits(FontRole::UiSemibold, spx(13.0), &view.footer_effect),
        status_fits: status.is_none_or(|t| fits(FontRole::UiSemibold, spx(13.0), t)),
        one_line: status.is_none_or(|t| shares_line(spx(13.0), &view.footer_effect, t, line)),
        hint_fits: fits(FontRole::UiRegular, spx(12.0), &view.footer_hint),
    }
}

/// Rasterizes the full Obsidian & Gold Settings Modal at output scale `scale`.
pub(crate) fn raster_menu(view: &MenuView, scale: f32) -> Bitmap {
    let s = scale.clamp(0.55, 2.0);
    let width = (LOGICAL_W as f32 * s).round().max(1.0) as u32;
    let height = (LOGICAL_H as f32 * s).round().max(1.0) as u32;
    let mut canvas = vec![FRAME_BG; (width * height) as usize];
    let layout = compute_layout(view);
    let sc = |r: Rect| r.scale(s);
    let spx = |v: f32| (v * s).round().max(1.0) as u32;

    // 1. Main rounded Obsidian Glass card + border + top gold gradient strip.
    let card = sc(layout.card);
    fill_rounded_rect(&mut canvas, width, height, card, 10.0 * s, CARD_BG, 1.0);
    stroke_rounded_rect(
        &mut canvas,
        width,
        height,
        card,
        10.0 * s,
        (1.25 * s).max(1.0),
        BORDER_SUBTLE,
        1.0,
    );

    let accent_bar = Rect::new(
        card.x + (8.0 * s) as i32,
        card.y + 1,
        card.w - (16.0 * s) as i32,
        spx(3.0) as i32,
    );
    fill_gradient_bar(
        &mut canvas,
        width,
        height,
        accent_bar,
        ACCENT_GOLD_DARK,
        ACCENT_GOLD,
        ACCENT_GOLD_LIGHT,
    );

    // 2. Elevated Header Bar.
    let header = sc(layout.header);
    fill_rounded_rect(
        &mut canvas,
        width,
        height,
        header,
        8.0 * s,
        SURFACE_ELEVATED,
        1.0,
    );
    // Subtle hairline bottom separator under header.
    let sep = Rect::new(card.x + 1, header.bottom(), card.w - 2, spx(1.0) as i32);
    fill_rounded_rect(&mut canvas, width, height, sep, 0.0, BORDER_SUBTLE, 0.85);

    // Title + version pill + subtitle.
    let title_px = spx(22.0);
    let (tw, th) = font::draw_text(
        &mut canvas,
        width,
        height,
        header.x + spx(22.0) as i32,
        header.y + (header.h - title_px as i32) / 2,
        0,
        FontRole::UiBold,
        title_px,
        &view.title,
        TEXT_PRIMARY,
    );
    let _ = th;
    let ver_px = spx(12.0);
    let (vw, vh) = font::measure_text(FontRole::MonoSemibold, ver_px, &view.version_badge);
    let pill_x = header.x + spx(22.0) as i32 + tw as i32 + spx(12.0) as i32;
    let pill_h = (vh + spx(6.0)) as i32;
    let pill_w = (vw + spx(14.0)) as i32;
    let pill = Rect::new(pill_x, header.y + (header.h - pill_h) / 2, pill_w, pill_h);
    fill_rounded_rect(&mut canvas, width, height, pill, 6.0 * s, GOLD_WASH, 1.0);
    stroke_rounded_rect(
        &mut canvas,
        width,
        height,
        pill,
        6.0 * s,
        (1.0 * s).max(1.0),
        ACCENT_GOLD,
        0.85,
    );
    font::draw_text(
        &mut canvas,
        width,
        height,
        pill.x + (pill.w - vw as i32) / 2,
        pill.y + (pill.h - vh as i32) / 2,
        0,
        FontRole::MonoSemibold,
        ver_px,
        &view.version_badge,
        ACCENT_GOLD,
    );

    if !view.subtitle.is_empty() {
        let sub_px = spx(15.0);
        let (_, sh) = font::measure_text(FontRole::UiRegular, sub_px, &view.subtitle);
        font::draw_text(
            &mut canvas,
            width,
            height,
            pill.right() + spx(14.0) as i32,
            header.y + (header.h - sh as i32) / 2 + 1,
            0,
            FontRole::UiRegular,
            sub_px,
            &view.subtitle,
            TEXT_MUTED,
        );
    }

    // Header Close `[ x ]` button.
    let hc = sc(layout.header_close);
    let hc_bg = if view.close_hovered {
        [58, 28, 32]
    } else {
        CARD_BG
    };
    let hc_border = if view.close_hovered {
        [224, 96, 102]
    } else {
        BORDER_SUBTLE
    };
    let hc_fg = if view.close_hovered {
        TEXT_PRIMARY
    } else {
        TEXT_MUTED
    };
    fill_rounded_rect(&mut canvas, width, height, hc, 7.0 * s, hc_bg, 1.0);
    stroke_rounded_rect(
        &mut canvas,
        width,
        height,
        hc,
        7.0 * s,
        (1.0 * s).max(1.0),
        hc_border,
        1.0,
    );
    draw_close_x(
        &mut canvas,
        width,
        height,
        hc.x as f32 + hc.w as f32 * 0.5,
        hc.y as f32 + hc.h as f32 * 0.5,
        12.0 * s,
        hc_fg,
    );

    // 3. Category Tab Pills.
    let tab_px = spx(15.0);
    for (i, (label, &tab_r_log)) in view.tabs.iter().zip(layout.tabs.iter()).enumerate() {
        let r = sc(tab_r_log);
        let active = i == view.active_tab;
        let hovered = view.hovered_tab == Some(i);
        let (bg, border, fg) = if active {
            (GOLD_WASH, ACCENT_GOLD, ACCENT_GOLD)
        } else if hovered {
            (SURFACE_HOVER, BORDER_SUBTLE, TEXT_PRIMARY)
        } else {
            (SURFACE_ELEVATED, BORDER_SUBTLE, TEXT_MUTED)
        };
        fill_rounded_rect(&mut canvas, width, height, r, 15.0 * s, bg, 1.0);
        stroke_rounded_rect(
            &mut canvas,
            width,
            height,
            r,
            15.0 * s,
            (1.15 * s).max(1.0),
            border,
            1.0,
        );
        let (lw, lh) = font::measure_text(FontRole::UiSemibold, tab_px, label);
        font::draw_text(
            &mut canvas,
            width,
            height,
            r.x + (r.w - lw as i32) / 2,
            r.y + (r.h - lh as i32) / 2,
            (r.w - 10).max(1) as u32,
            FontRole::UiSemibold,
            tab_px,
            label,
            fg,
        );
    }

    // Option counter pill aligned on right of tab row.
    if view.total_rows > 0 {
        let first = (view.scroll_offset + 1).min(view.total_rows);
        let last = (view.scroll_offset + view.rows.len()).min(view.total_rows);
        let count_text = format!("{first}-{last} / {}", view.total_rows);
        let cnt_px = spx(13.0);
        let (cw_t, ch_t) = font::measure_text(FontRole::MonoRegular, cnt_px, &count_text);
        let tab_mid_y = layout
            .tabs
            .first()
            .map_or(header.bottom() + spx(28.0) as i32, |t| {
                let st = sc(*t);
                st.y + (st.h - ch_t as i32) / 2
            });
        font::draw_text(
            &mut canvas,
            width,
            height,
            card.right() - spx(24.0) as i32 - cw_t as i32,
            tab_mid_y,
            0,
            FontRole::MonoRegular,
            cnt_px,
            &count_text,
            TEXT_MUTED,
        );
    }

    // 4. Option Rows.
    let label_px = spx(16.0);
    let badge_px = spx(11.0);
    let value_px = spx(15.0);
    for (row, (&row_r_log, &ctrl_r_log)) in view
        .rows
        .iter()
        .zip(layout.row_rects.iter().zip(layout.control_rects.iter()))
    {
        let rr = sc(row_r_log);
        let cr = sc(ctrl_r_log);
        let row_bg = if row.focused {
            ROW_FOCUSED_BG
        } else if row.hovered {
            ROW_HOVER_BG
        } else {
            ROW_BG
        };
        let row_border = if row.focused {
            [70, 62, 46]
        } else if row.hovered {
            [52, 60, 74]
        } else {
            [28, 33, 42]
        };
        fill_rounded_rect(&mut canvas, width, height, rr, 7.0 * s, row_bg, 1.0);
        stroke_rounded_rect(
            &mut canvas,
            width,
            height,
            rr,
            7.0 * s,
            (1.0 * s).max(1.0),
            row_border,
            1.0,
        );

        if row.focused {
            let accent = Rect::new(
                rr.x + 2,
                rr.y + spx(7.0) as i32,
                spx(3.0) as i32,
                rr.h - spx(14.0) as i32,
            );
            fill_rounded_rect(
                &mut canvas,
                width,
                height,
                accent,
                2.0 * s,
                ACCENT_GOLD,
                1.0,
            );
        }

        // Badge measurement so label never collides with it.
        let (bw_txt, bh_txt) = font::measure_text(FontRole::UiSemibold, badge_px, &row.badge_text);
        let badge_w = (bw_txt + spx(14.0)) as i32;
        let badge_h = (bh_txt + spx(4.0)) as i32;
        let label_x = rr.x + spx(16.0) as i32;
        let max_label_w = (cr.x - label_x - badge_w - spx(22.0) as i32).max(40) as u32;
        let (lw, lh) = font::draw_text(
            &mut canvas,
            width,
            height,
            label_x,
            rr.y + (rr.h - label_px as i32) / 2,
            max_label_w,
            if row.focused {
                FontRole::UiSemibold
            } else {
                FontRole::UiRegular
            },
            label_px,
            &row.label,
            if row.focused || row.hovered {
                TEXT_PRIMARY
            } else {
                [214, 220, 232]
            },
        );
        let _ = lh;

        // Status pill badge beside label.
        let (b_bg, b_border, b_fg) = match row.badge {
            BadgeKind::Live => (BADGE_LIVE_BG, BADGE_LIVE_BORDER, BADGE_LIVE_FG),
            BadgeKind::Restart => (BADGE_RESTART_BG, BADGE_RESTART_BORDER, BADGE_RESTART_FG),
            BadgeKind::Bind => (BADGE_BIND_BG, BADGE_BIND_BORDER, BADGE_BIND_FG),
        };
        let badge_r = Rect::new(
            label_x + lw as i32 + spx(10.0) as i32,
            rr.y + (rr.h - badge_h) / 2,
            badge_w,
            badge_h,
        );
        fill_rounded_rect(&mut canvas, width, height, badge_r, 5.0 * s, b_bg, 1.0);
        stroke_rounded_rect(
            &mut canvas,
            width,
            height,
            badge_r,
            5.0 * s,
            (1.0 * s).max(1.0),
            b_border,
            1.0,
        );
        font::draw_text(
            &mut canvas,
            width,
            height,
            badge_r.x + (badge_r.w - bw_txt as i32) / 2,
            badge_r.y + (badge_r.h - bh_txt as i32) / 2,
            0,
            FontRole::UiSemibold,
            badge_px,
            &row.badge_text,
            b_fg,
        );

        // Right-hand interactive control.
        match &row.control {
            ControlKind::Dropdown { value, open } => {
                let bg = if *open {
                    GOLD_WASH
                } else if row.hovered || row.focused {
                    SURFACE_HOVER
                } else {
                    SURFACE_ELEVATED
                };
                let border = if *open {
                    ACCENT_GOLD
                } else if row.hovered || row.focused {
                    [78, 88, 108]
                } else {
                    BORDER_SUBTLE
                };
                fill_rounded_rect(&mut canvas, width, height, cr, 6.0 * s, bg, 1.0);
                stroke_rounded_rect(
                    &mut canvas,
                    width,
                    height,
                    cr,
                    6.0 * s,
                    (1.15 * s).max(1.0),
                    border,
                    1.0,
                );
                let text_max = (cr.w - spx(34.0) as i32).max(20) as u32;
                let (_, vh) = font::measure_text(FontRole::UiSemibold, value_px, value);
                font::draw_text(
                    &mut canvas,
                    width,
                    height,
                    cr.x + spx(12.0) as i32,
                    cr.y + (cr.h - vh as i32) / 2,
                    text_max,
                    FontRole::UiSemibold,
                    value_px,
                    value,
                    if *open { ACCENT_GOLD } else { TEXT_PRIMARY },
                );
                draw_chevron(
                    &mut canvas,
                    width,
                    height,
                    cr.right() as f32 - 15.0 * s,
                    cr.y as f32 + cr.h as f32 * 0.5,
                    9.0 * s,
                    *open,
                    if *open { ACCENT_GOLD } else { TEXT_MUTED },
                );
            }
            ControlKind::Toggle { on, label } => {
                // Sleek right-aligned toggle pill + status text.
                let track_w = spx(50.0) as i32;
                let track_h = spx(24.0) as i32;
                let track = Rect::new(
                    cr.right() - track_w - spx(4.0) as i32,
                    cr.y + (cr.h - track_h) / 2,
                    track_w,
                    track_h,
                );
                let track_bg = if *on { TOGGLE_ON_BG } else { TOGGLE_OFF_BG };
                let track_border = if *on {
                    ACCENT_GOLD_LIGHT
                } else {
                    BORDER_SUBTLE
                };
                fill_rounded_rect(
                    &mut canvas,
                    width,
                    height,
                    track,
                    track_h as f32 * 0.5,
                    track_bg,
                    1.0,
                );
                stroke_rounded_rect(
                    &mut canvas,
                    width,
                    height,
                    track,
                    track_h as f32 * 0.5,
                    (1.0 * s).max(1.0),
                    track_border,
                    0.9,
                );
                let knob_d = (track_h - spx(6.0) as i32).max(8);
                let knob_x = if *on {
                    track.right() - knob_d - spx(3.0) as i32
                } else {
                    track.x + spx(3.0) as i32
                };
                let knob = Rect::new(knob_x, track.y + (track.h - knob_d) / 2, knob_d, knob_d);
                fill_rounded_rect(
                    &mut canvas,
                    width,
                    height,
                    knob,
                    knob_d as f32 * 0.5,
                    if *on { TOGGLE_KNOB_ON } else { TOGGLE_KNOB_OFF },
                    1.0,
                );
                let (lw, lh) = font::measure_text(FontRole::UiSemibold, value_px, label);
                font::draw_text(
                    &mut canvas,
                    width,
                    height,
                    track.x - spx(12.0) as i32 - lw as i32,
                    cr.y + (cr.h - lh as i32) / 2,
                    (cr.w - track_w - spx(18.0) as i32).max(20) as u32,
                    FontRole::UiSemibold,
                    value_px,
                    label,
                    if *on { ACCENT_GOLD } else { TEXT_MUTED },
                );
            }
            ControlKind::Keybind {
                value,
                capturing,
                unbound,
            } => {
                let (bg, border, fg, stroke_px, role) = if *capturing {
                    (
                        GOLD_WASH,
                        ACCENT_GOLD,
                        ACCENT_GOLD_LIGHT,
                        (1.5 * s).max(1.0),
                        FontRole::UiSemibold,
                    )
                } else {
                    let bg = if row.hovered || row.focused {
                        SURFACE_HOVER
                    } else {
                        CARD_BG
                    };
                    let border = if row.focused {
                        ACCENT_GOLD_DARK
                    } else if row.hovered {
                        [78, 88, 108]
                    } else {
                        BORDER_SUBTLE
                    };
                    let fg = if *unbound {
                        TEXT_MUTED
                    } else {
                        ACCENT_GOLD_LIGHT
                    };
                    (bg, border, fg, (1.15 * s).max(1.0), FontRole::MonoSemibold)
                };
                fill_rounded_rect(&mut canvas, width, height, cr, 6.0 * s, bg, 1.0);
                // Subtle bottom keycap bevel when idle so bound keys feel tactile.
                if !*capturing {
                    let bevel = Rect::new(
                        cr.x + spx(3.0) as i32,
                        cr.bottom() - spx(3.0) as i32,
                        (cr.w - spx(6.0) as i32).max(4),
                        spx(2.0) as i32,
                    );
                    fill_rounded_rect(
                        &mut canvas,
                        width,
                        height,
                        bevel,
                        1.0 * s,
                        [10, 12, 16],
                        0.85,
                    );
                }
                stroke_rounded_rect(
                    &mut canvas,
                    width,
                    height,
                    cr,
                    6.0 * s,
                    stroke_px,
                    border,
                    1.0,
                );
                let key_px = if *capturing { spx(13.5) } else { spx(14.0) };
                let text_max = (cr.w - spx(20.0) as i32).max(24) as u32;
                let (kw, kh) = font::measure_text(role, key_px, value);
                let tx = if kw as i32 <= text_max as i32 {
                    cr.x + (cr.w - kw as i32) / 2
                } else {
                    cr.x + spx(10.0) as i32
                };
                font::draw_text(
                    &mut canvas,
                    width,
                    height,
                    tx,
                    cr.y + (cr.h - kh as i32) / 2,
                    text_max,
                    role, // keycap font role
                    key_px,
                    value,
                    fg,
                );
            }
        }
    }

    // 5. Right-edge Scrollbar.
    if let (Some(track_l), Some(thumb_l)) = (layout.scrollbar_track, layout.scrollbar_thumb) {
        let track = sc(track_l);
        let thumb = sc(thumb_l);
        fill_rounded_rect(
            &mut canvas,
            width,
            height,
            track,
            track.w as f32 * 0.5,
            SURFACE_ELEVATED,
            1.0,
        );
        fill_rounded_rect(
            &mut canvas,
            width,
            height,
            thumb,
            thumb.w as f32 * 0.5,
            [90, 100, 118],
            1.0,
        );
    }

    // 6. Elevated Footer Bar.
    let footer = sc(layout.footer);
    let fsep = Rect::new(card.x + 1, footer.y, card.w - 2, spx(1.0) as i32);
    fill_rounded_rect(
        &mut canvas,
        width,
        height,
        footer,
        8.0 * s,
        SURFACE_ELEVATED,
        1.0,
    );
    fill_rounded_rect(&mut canvas, width, height, fsep, 0.0, BORDER_SUBTLE, 0.9);

    let reset_r = sc(layout.reset_btn);
    let restart_r = sc(layout.restart_btn);
    let fclose_r = sc(layout.footer_close_btn);
    let (desc_max_w, full_footer_w) = footer_rooms(&layout, s);
    let desc_px = spx(14.0);
    let desc_lines = font::wrap_text(
        FontRole::UiRegular,
        desc_px,
        &view.footer_description,
        desc_max_w,
    );
    let mut fy = footer.y + spx(10.0) as i32;
    for line in desc_lines.iter().take(2) {
        font::draw_text(
            &mut canvas,
            width,
            height,
            footer.x + spx(22.0) as i32,
            fy,
            desc_max_w,
            FontRole::UiRegular,
            desc_px,
            line,
            TEXT_PRIMARY,
        );
        fy += spx(18.0) as i32;
    }

    // Effect timing + optional live status (spans full footer width below buttons).
    let eff_px = spx(13.0);
    let eff_x = footer.x + spx(22.0) as i32;
    let eff_y = footer.y + spx(54.0) as i32;
    let eff_colour = if view.footer_effect_is_live {
        BADGE_LIVE_FG
    } else {
        BADGE_RESTART_FG
    };
    let st = view.footer_status.as_deref().filter(|s| !s.is_empty());
    let (first_txt, first_col, second_txt, second_col) = match st {
        Some(status) if view.footer_status_amber => (
            status,
            BADGE_RESTART_FG,
            Some(view.footer_effect.as_str()),
            TEXT_MUTED,
        ),
        Some(status) => (
            view.footer_effect.as_str(),
            eff_colour,
            Some(status),
            eff_colour,
        ),
        None => (view.footer_effect.as_str(), eff_colour, None, eff_colour),
    };
    let second_txt = second_txt.filter(|t| !t.is_empty());
    // Where the two do not fit the line together, the second takes a line of its own
    // instead of being cut short: both a little higher then, to stand evenly between the
    // description and the hint.
    let own_line = second_txt.filter(|tail| !shares_line(eff_px, first_txt, tail, full_footer_w));
    let eff_y = if own_line.is_some() {
        eff_y - spx(2.0) as i32
    } else {
        eff_y
    };
    let (ew, _) = font::draw_text(
        &mut canvas,
        width,
        height,
        eff_x,
        eff_y,
        full_footer_w,
        FontRole::UiSemibold,
        eff_px,
        first_txt,
        first_col,
    );
    if let Some(tail) = own_line {
        font::draw_text(
            &mut canvas,
            width,
            height,
            eff_x,
            eff_y + spx(17.0) as i32,
            full_footer_w,
            FontRole::UiSemibold,
            eff_px,
            tail,
            second_col,
        );
    } else if let Some(tail) = second_txt {
        let sep = FOOTER_SEPARATOR;
        let (sw, _) = font::draw_text(
            &mut canvas,
            width,
            height,
            eff_x + ew as i32,
            eff_y,
            full_footer_w.saturating_sub(ew),
            FontRole::UiSemibold,
            eff_px,
            sep,
            TEXT_MUTED,
        );
        let st_x = eff_x + ew as i32 + sw as i32;
        let rem_w = full_footer_w.saturating_sub(ew + sw);
        if rem_w > 24 {
            font::draw_text(
                &mut canvas,
                width,
                height,
                st_x,
                eff_y,
                rem_w,
                FontRole::UiSemibold,
                eff_px,
                tail,
                second_col,
            );
        }
    }

    // Bottom navigation hint.
    let hint_px = spx(12.0);
    font::draw_text(
        &mut canvas,
        width,
        height,
        footer.x + spx(22.0) as i32,
        footer.bottom() - spx(22.0) as i32,
        full_footer_w,
        FontRole::UiRegular,
        hint_px,
        &view.footer_hint,
        TEXT_MUTED,
    );

    // Footer buttons (`Reset Tab`, `Save & Restart`, `Close (F1)`).
    let btn_px = spx(14.0);
    let draw_btn = |canvas: &mut [[u8; 3]],
                    rect: Rect,
                    label: &str,
                    bg: [u8; 3],
                    border: [u8; 3],
                    fg: [u8; 3],
                    border_px: f32| {
        fill_rounded_rect(canvas, width, height, rect, 7.0 * s, bg, 1.0);
        stroke_rounded_rect(canvas, width, height, rect, 7.0 * s, border_px, border, 1.0);
        let (bw, bh) = font::measure_text(FontRole::UiSemibold, btn_px, label);
        font::draw_text(
            canvas,
            width,
            height,
            rect.x + (rect.w - bw as i32) / 2,
            rect.y + (rect.h - bh as i32) / 2,
            (rect.w - 8).max(10) as u32,
            FontRole::UiSemibold,
            btn_px,
            label,
            fg,
        );
    };

    let (r_bg, r_border, r_fg) = if view.reset_hovered {
        (SURFACE_HOVER, [110, 122, 142], TEXT_PRIMARY)
    } else {
        (CARD_BG, BORDER_SUBTLE, TEXT_MUTED)
    };
    draw_btn(
        &mut canvas,
        reset_r,
        &view.reset_label,
        r_bg,
        r_border,
        r_fg,
        (1.1 * s).max(1.0),
    );

    let (sr_bg, sr_border, sr_fg, sr_stroke) = if view.restart_needed {
        if view.restart_hovered {
            (ACCENT_GOLD, ACCENT_GOLD_LIGHT, CARD_BG, (1.4 * s).max(1.0))
        } else {
            (GOLD_WASH, ACCENT_GOLD, ACCENT_GOLD, (1.4 * s).max(1.0))
        }
    } else if view.restart_hovered {
        (
            SURFACE_HOVER,
            [110, 122, 142],
            TEXT_PRIMARY,
            (1.15 * s).max(1.0),
        )
    } else {
        (
            SURFACE_ELEVATED,
            BORDER_SUBTLE,
            TEXT_PRIMARY,
            (1.1 * s).max(1.0),
        )
    };
    draw_btn(
        &mut canvas,
        restart_r,
        &view.restart_label,
        sr_bg,
        sr_border,
        sr_fg,
        sr_stroke,
    );

    let (c_bg, c_border, c_fg) = if view.restart_needed {
        if view.footer_close_hovered {
            (SURFACE_HOVER, [110, 122, 142], TEXT_PRIMARY)
        } else {
            (CARD_BG, BORDER_SUBTLE, TEXT_MUTED)
        }
    } else if view.footer_close_hovered {
        (ACCENT_GOLD, ACCENT_GOLD_LIGHT, CARD_BG)
    } else {
        (GOLD_WASH, ACCENT_GOLD, ACCENT_GOLD)
    };
    draw_btn(
        &mut canvas,
        fclose_r,
        &view.close_label,
        c_bg,
        c_border,
        c_fg,
        (1.2 * s).max(1.0),
    );

    // 7. Floating Dropdown Popup (rendered last with soft drop shadow & gold border).
    if let (Some(dd), Some(pop_l)) = (&view.dropdown, layout.dropdown_box) {
        let pop = sc(pop_l);
        draw_drop_shadow(
            &mut canvas,
            width,
            height,
            pop,
            8.0 * s,
            14.0 * s,
            spx(6.0) as i32,
            0.72,
        );
        fill_rounded_rect(&mut canvas, width, height, pop, 8.0 * s, POPUP_BG, 1.0);
        stroke_rounded_rect(
            &mut canvas,
            width,
            height,
            pop,
            8.0 * s,
            (1.4 * s).max(1.0),
            ACCENT_GOLD,
            1.0,
        );

        let item_px = spx(15.0);
        for &(item_idx, ir_log) in &layout.dropdown_items {
            let ir = sc(ir_log);
            let is_hl = item_idx == dd.highlighted_index;
            let is_sel = item_idx == dd.selected_index;
            if is_hl {
                fill_rounded_rect(&mut canvas, width, height, ir, 5.0 * s, POPUP_HOVER_BG, 1.0);
                stroke_rounded_rect(
                    &mut canvas,
                    width,
                    height,
                    ir,
                    5.0 * s,
                    (1.0 * s).max(1.0),
                    [118, 94, 52],
                    0.9,
                );
            }
            if is_sel {
                draw_checkmark(
                    &mut canvas,
                    width,
                    height,
                    ir.x as f32 + 14.0 * s,
                    ir.y as f32 + ir.h as f32 * 0.5,
                    10.0 * s,
                    ACCENT_GOLD,
                );
            }
            let text_x = ir.x + spx(28.0) as i32;
            let text_max = (ir.right() - text_x - spx(8.0) as i32).max(20) as u32;
            let text = &dd.items[item_idx];
            let (_, th) = font::measure_text(FontRole::UiSemibold, item_px, text);
            font::draw_text(
                &mut canvas,
                width,
                height,
                text_x,
                ir.y + (ir.h - th as i32) / 2,
                text_max,
                if is_sel || is_hl {
                    FontRole::UiSemibold
                } else {
                    FontRole::UiRegular
                },
                item_px,
                text,
                if is_hl || is_sel {
                    ACCENT_GOLD
                } else {
                    TEXT_PRIMARY
                },
            );
        }

        if let Some(track_l) = layout.dropdown_scrollbar {
            let track = sc(track_l);
            fill_rounded_rect(
                &mut canvas,
                width,
                height,
                track,
                track.w as f32 * 0.5,
                SURFACE_ELEVATED,
                1.0,
            );
            let total = dd.items.len().max(1);
            let max_s = total.saturating_sub(MAX_DROPDOWN_VISIBLE).max(1);
            let th = ((MAX_DROPDOWN_VISIBLE as f32 / total as f32) * track.h as f32)
                .round()
                .clamp(22.0 * s, track.h as f32) as i32;
            let ty = track.y
                + ((dd.scroll_offset.min(max_s) as f32 / max_s as f32) * (track.h - th) as f32)
                    .round() as i32;
            let thumb = Rect::new(track.x, ty, track.w, th);
            fill_rounded_rect(
                &mut canvas,
                width,
                height,
                thumb,
                thumb.w as f32 * 0.5,
                ACCENT_GOLD,
                0.85,
            );
        }
    }

    Bitmap {
        width,
        height,
        texels: canvas,
    }
}
