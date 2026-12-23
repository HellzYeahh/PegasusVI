//! Obsidian & Gold Glass interactive Settings Menu (`F1`) model, deterministic layout
//! geometry (shared between renderer and mouse hit-testing), and rasterizer.

use std::sync::Mutex;

mod motion;
mod paint;
#[cfg(test)]
pub(super) use motion::LiveMotion;
pub(super) use motion::{
    Frame as MotionFrame, LIVE as LIVE_MOTION, animation_active, raster_menu_live, reset_animation,
};
pub(crate) use paint::raster_menu;
pub(super) use paint::render_into as render_menu_frame_into;
pub use paint::{FooterFit, footer_fit};

use super::Bitmap;
use super::draw::Rect;

/// Base logical dimensions of the F1 Settings Modal before output DPI scaling.
pub const LOGICAL_W: i32 = 528;
pub const LOGICAL_H: i32 = 1080;
/// Maximum visible setting rows inside the scrollable option viewport.
pub const VISIBLE_ROWS: usize = 9;
/// Maximum visible choices inside a floating dropdown popup before its own scrollbar appears.
pub const MAX_DROPDOWN_VISIBLE: usize = 8;

// Obsidian & Gold Glass palette
const CARD_BG: [u8; 3] = [14, 16, 20]; // #0E1014
const SURFACE_ELEVATED: [u8; 3] = [22, 26, 33]; // #161A21
const SURFACE_HOVER: [u8; 3] = [30, 36, 46]; // #1E242E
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

const BADGE_LIVE_FG: [u8; 3] = [110, 231, 183];

const BADGE_RESTART_FG: [u8; 3] = [251, 191, 36];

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
#[cfg_attr(test, derive(Default))]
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
        // A rounded edge at pixel k includes k, never k-1. Invert that same
        // edge rule for fractional scales, including the half-pixel tie.
        let axis = |pixel: i32| (((pixel as f32 + 0.5) / self.scale).ceil() as i32) - 1;
        (axis(bx - self.modal_x), axis(by - self.modal_y))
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
    // Use the actual height, including 720p, 16:10 and ultrawide. The aspect
    // constraint matters only on a surface narrower than the portrait menu.
    (output_h as f32 / LOGICAL_H as f32).min(output_w as f32 / LOGICAL_W as f32)
}

const TAB_W: i32 = 158;
const ROW_H: i32 = 68;
const MARGIN: i32 = 20;

fn tab_cell(i: usize) -> Rect {
    Rect::new(
        MARGIN + i as i32 % 3 * (TAB_W + 7),
        96 + i as i32 / 3 * 46,
        TAB_W,
        40,
    )
}

/// All interactive boxes stay fixed while the contents ease into place.
pub fn compute_layout(view: &MenuView) -> MenuLayout {
    let card = Rect::new(0, 0, LOGICAL_W, LOGICAL_H);
    let header = Rect::new(0, 0, LOGICAL_W, 84);
    let header_close = Rect::new(LOGICAL_W - MARGIN - 40, 22, 40, 40);
    let tabs = (0..view.tabs.len()).map(tab_cell).collect();
    let list_y = 196;
    let list_h = VISIBLE_ROWS as i32 * ROW_H;
    let list_viewport = Rect::new(12, list_y, LOGICAL_W - 32, list_h);
    let has_scroll = view.total_rows > VISIBLE_ROWS;
    let mut row_rects = Vec::with_capacity(VISIBLE_ROWS);
    let mut control_rects = Vec::with_capacity(VISIBLE_ROWS);
    for slot in 0..view.rows.len().min(VISIBLE_ROWS) {
        let y = list_y + slot as i32 * ROW_H;
        let row = Rect::new(list_viewport.x, y, list_viewport.w, ROW_H);
        control_rects.push(Rect::new(row.right() - 244, y + 12, 234, 44));
        row_rects.push(row);
    }

    let (scrollbar_track, scrollbar_thumb) = if has_scroll {
        let track = Rect::new(list_viewport.right() + 6, list_y, 8, list_h);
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

    let footer_y = list_viewport.bottom() + 8;
    let footer = Rect::new(0, footer_y, LOGICAL_W, LOGICAL_H - footer_y);
    let btn_y = LOGICAL_H - 64;
    let reset_btn = Rect::new(MARGIN, btn_y, 138, 44);
    let restart_btn = Rect::new(reset_btn.right() + 8, btn_y, 207, 44);
    let footer_close_btn = Rect::new(restart_btn.right() + 8, btn_y, 127, 44);

    // Floating dropdown popup geometry.
    let mut dropdown_box = None;
    let mut dropdown_items = Vec::new();
    let mut dropdown_scrollbar = None;
    if let Some(dd) = &view.dropdown
        && let Some(&anchor) = control_rects.get(dd.row_slot)
    {
        let visible_n = dd.items.len().clamp(1, MAX_DROPDOWN_VISIBLE);
        let pad_y = 6;
        // A middle-row popup has less vertical room. Keep the whole list of
        // eight percentages visible without covering the tabs or footer.
        let space = (anchor.y - list_y).max(footer.y - anchor.bottom()) - 4;
        let item_h = ((space - pad_y * 2) / visible_n as i32).min(44);
        let pop_h = visible_n as i32 * item_h + pad_y * 2;
        let pop_w = if dd.items.iter().all(|item| item.len() <= 12) {
            anchor.w
        } else {
            356
        };
        let top = dd
            .scroll_offset
            .min(dd.items.len().saturating_sub(visible_n));
        // Open downward when possible, otherwise flip upward.
        let down_y = anchor.bottom() + 4;
        let pop_y = if down_y + pop_h <= footer.y {
            down_y
        } else {
            (anchor.y - 4 - pop_h).max(card.y + 8)
        };
        let box_rect = Rect::new(anchor.right() - pop_w, pop_y, pop_w, pop_h);
        let dd_has_scroll = dd.items.len() > MAX_DROPDOWN_VISIBLE;
        let item_w = pop_w - 12 - if dd_has_scroll { 12 } else { 0 };
        for i in 0..visible_n {
            let item_idx = top + i;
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
