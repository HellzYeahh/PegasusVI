//! PegasusVI on-screen overlay compositor (`F1` Settings Menu, `F2` Perf HUD,
//! and top pipeline compilation bar).
//!
//! Renders anti-aliased TrueType UI panels into RGB surfaces, packs them into
//! the swap-chain back-buffer format on a background worker thread (for the
//! corner HUD) or on change (for modal/top layers), and blits via an async
//! D3D12 upload ring with zero overhead when hidden.

pub mod draw;
pub mod font;
pub mod menu_ui;
pub mod perf; // F2 performance telemetry HUD
mod specs;

pub(crate) use specs::snapshot as specs_snapshot;

use std::sync::Mutex;
use std::sync::atomic::{self, Ordering};
use std::time::{Duration, Instant};

use draw::{Rect, draw_sparkline, fill_gradient_bar, fill_rounded_rect, stroke_rounded_rect};
use font::FontRole;
pub use menu_ui::{
    BadgeKind, ControlKind, DropdownPopupView, FooterFit, MenuHit, MenuLayout, MenuRowView,
    MenuScreenRect, MenuView, compute_layout, footer_fit, live_menu_rect, menu_scale,
};

/// Semantic text color token for HUD / status panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shade {
    // overlay semantic color palette
    Heading, // bright title text
    Text,    // primary label text
    Dim,     // subdued secondary text
    /// Primary highlighted metric value (warm gold).
    Value, // warm gold value
    /// Warning / elevated state (amber).
    Fixed, // amber warning
    /// Active / healthy state (emerald mint).
    Active, // emerald active
    /// Secondary notice (amber).
    Later, // deferred restart notice
    /// Explicit RGB color (e.g. VRAM pool or alert crimson).
    Rgb([u8; 3]), // explicit sRGB triplet
}

/// One labeled metric segment inside the sleek horizontal `Simple` HUD pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PillSegment {
    pub label: String,
    pub value: String,
    pub value_tone: Shade,
}

/// Row layout variants for HUD and progress panels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowStyle {
    // panel row style
    Body,
    /// Card title band.
    Title,
    /// Subtle horizontal divider rule.
    Divider, // horizontal hairline divider
    /// Hero FPS header row (`big_value`, optional `(fg_fps)`, `"FPS"`, optional right badge).
    Head, // large FPS header banner
    /// Single-row sleek horizontal telemetry pill (`Simple` F2 HUD).
    Pill(Vec<PillSegment>),
    /// Stacked horizontal meter bar (parts in 1/65535ths of width, optional vertical mark).
    Meter {
        parts: Vec<(u16, [u8; 3])>,
        mark: Option<u16>,
        thick: u8,
    },
    /// Smooth anti-aliased rolling sparkline area + trace graph.
    StripGraph {
        label: String,    // graph corner chip
        samples: Vec<u8>, // normalized 0..=255 samples
        capacity: usize,
        colour: [u8; 3],
    },
    /// Obsidian & Gold auto-expiring notification banner (e.g. `F10` Forensic Snapshot toast).
    Toast {
        title: String,
        detail: String,
    },
}

/// Text span inside a panel row (`column == 0` left-aligned, `column > 0` right-aligned or positioned).
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    // positioned text run
    pub column: u16,  // logical column index
    pub text: String, // display text
    pub tone: Shade,  // semantic color token
}

#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    // single panel row
    pub look: RowStyle,     // row layout variant
    pub pieces: Vec<Piece>, // text spans in row
}

/// A corner HUD or top progress panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Card {
    // structured overlay panel
    pub columns: u16,    // logical width in columns
    pub rows: Vec<Line>, // ordered row list
}

#[derive(Debug, Clone, PartialEq)]
enum OverlayPayload {
    Card(Card),
    Menu(MenuView),
    RawBitmap {
        width: u32,
        height: u32,
        texels: Vec<[u8; 3]>,
        pos_mode: u32,
        offset_x: i32,
        offset_y: i32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnchorSlot {
    Center = 0,
    TopLeft = 1,
    TopCenter = 2,
    CustomMod = 3,
    BottomCenter = 4,
}

const ALL_ANCHORS: [AnchorSlot; 5] = [
    AnchorSlot::Center,
    AnchorSlot::TopLeft,
    AnchorSlot::TopCenter,
    AnchorSlot::CustomMod,
    AnchorSlot::BottomCenter,
];

struct LayerSlot {
    visible: atomic::AtomicBool,
    revision: atomic::AtomicU64,
    payload: Mutex<Option<(u64, OverlayPayload)>>,
}

static LAYERS: [LayerSlot; 5] = [
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        payload: Mutex::new(None),
    },
];
static ANY_VISIBLE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static VISIBILITY_LOCK: Mutex<()> = Mutex::new(());
static NEXT_REVISION: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_OUTPUT_SIZE: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LIVE_MOD_RECT: Mutex<Option<(i32, i32, u32, u32, u32, u32)>> = Mutex::new(None);
static TOAST_ACTIVE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static TOAST_EXPIRES_AT: Mutex<Option<Instant>> = Mutex::new(None);

fn publish_layer(anchor: AnchorSlot, payload: OverlayPayload) {
    let layer = &LAYERS[anchor as usize];
    let rev = NEXT_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    *layer.payload.lock().unwrap_or_else(|p| p.into_inner()) = Some((rev, payload));
    layer.revision.store(rev, Ordering::Release);
    let _vis = VISIBILITY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    layer.visible.store(true, Ordering::Release);
    ANY_VISIBLE.store(true, Ordering::Release);
}

fn clear_layer(anchor: AnchorSlot) {
    let _vis = VISIBILITY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    LAYERS[anchor as usize]
        .visible
        .store(false, Ordering::Release);
    if anchor == AnchorSlot::Center {
        menu_ui::set_live_menu_rect(None);
    } else if anchor == AnchorSlot::CustomMod {
        *LIVE_MOD_RECT.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
    let still_any = LAYERS.iter().any(|l| l.visible.load(Ordering::Acquire));
    ANY_VISIBLE.store(still_any, Ordering::Release);
}

/// Shows the interactive `F1` Settings Menu in the center of the output.
pub fn show_menu(view: MenuView) {
    publish_layer(AnchorSlot::Center, OverlayPayload::Menu(view));
}

/// Hides the `F1` Settings Menu.
pub fn hide_all() {
    clear_layer(AnchorSlot::Center);
}

/// Shows `panel` in the top-left corner (`F2` Performance HUD).
pub(crate) fn pin_corner_card(panel: Card) {
    publish_layer(AnchorSlot::TopLeft, OverlayPayload::Card(panel));
}

/// Hides the top-left corner panel.
pub(crate) fn clear_corner_card() {
    clear_layer(AnchorSlot::TopLeft);
}

/// Shows `panel` centered at the top edge (pipeline compilation bar).
pub(crate) fn pin_top_card(panel: Card) {
    publish_layer(AnchorSlot::TopCenter, OverlayPayload::Card(panel));
}

/// Hides the top progress panel.
pub(crate) fn clear_top_card() {
    clear_layer(AnchorSlot::TopCenter);
}

/// Shows a crisp Obsidian & Gold bottom-center HUD toast notification for `duration`.
pub fn show_toast(title: &str, detail: &str, duration: Duration) {
    let card = Card {
        columns: 72,
        rows: vec![Line {
            look: RowStyle::Toast {
                title: title.to_owned(),
                detail: detail.to_owned(),
            },
            pieces: Vec::new(),
        }],
    };
    *TOAST_EXPIRES_AT.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now() + duration);
    TOAST_ACTIVE.store(true, Ordering::Release);
    publish_layer(AnchorSlot::BottomCenter, OverlayPayload::Card(card));
}

/// Auto-clears the HUD toast once its expiry time elapses (single relaxed atomic check when idle).
#[inline]
pub(crate) fn tick_toast() {
    if !TOAST_ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let expired = {
        let guard = TOAST_EXPIRES_AT.lock().unwrap_or_else(|p| p.into_inner());
        guard.is_none_or(|deadline| Instant::now() >= deadline)
    };
    if expired {
        TOAST_ACTIVE.store(false, Ordering::Release);
        *TOAST_EXPIRES_AT.lock().unwrap_or_else(|p| p.into_inner()) = None;
        clear_layer(AnchorSlot::BottomCenter);
    }
}

/// Returns `true` if any overlay is currently visible.
pub(crate) fn menu_visible() -> bool {
    tick_toast();
    ANY_VISIBLE.load(Ordering::Acquire)
}

/// Records the active swapchain output dimensions for external overlay consumers.
#[inline]
pub(crate) fn note_output_size(width: u32, height: u32) {
    if width > 0 && height > 0 {
        let packed = (u64::from(width) << 32) | u64::from(height);
        LAST_OUTPUT_SIZE.store(packed, Ordering::Relaxed);
    }
}

/// Returns the latest observed swapchain output dimensions `(width, height)`.
pub fn output_size() -> Option<(u32, u32)> {
    let packed = LAST_OUTPUT_SIZE.load(Ordering::Relaxed);
    let w = (packed >> 32) as u32;
    let h = packed as u32;
    (w > 0 && h > 0).then_some((w, h))
}

/// Submits a generic pre-rasterized RGB8 surface from a loaded native mod DLL
/// onto the swapchain overlay compositor (`pos_mode`: `0` = center, `1` = top-left,
/// `2` = top-right, `3` = exact `(offset_x, offset_y)`).
pub fn show_mod_bitmap(
    width: u32,
    height: u32,
    rgb: &[u8],
    pos_mode: u32,
    offset_x: i32,
    offset_y: i32,
) {
    if width == 0 || height == 0 || width > 4096 || height > 2160 {
        return;
    }
    let Some(pixel_count) = (width as usize).checked_mul(height as usize) else {
        return;
    };
    let Some(byte_len) = pixel_count.checked_mul(3) else {
        return;
    };
    if rgb.len() < byte_len {
        return;
    }
    let mut texels = Vec::with_capacity(pixel_count);
    for chunk in rgb[..byte_len].chunks_exact(3) {
        texels.push([chunk[0], chunk[1], chunk[2]]);
    }
    publish_layer(
        AnchorSlot::CustomMod,
        OverlayPayload::RawBitmap {
            width,
            height,
            texels,
            pos_mode,
            offset_x,
            offset_y,
        },
    );
}

/// Hides the external mod overlay layer.
pub fn hide_mod_bitmap() {
    clear_layer(AnchorSlot::CustomMod);
}

/// Returns the live backbuffer placement `(dst_x, dst_y, surf_w, surf_h, back_w, back_h)`
/// of the external mod overlay layer when visible.
pub fn mod_overlay_rect() -> Option<(i32, i32, u32, u32, u32, u32)> {
    *LIVE_MOD_RECT.lock().unwrap_or_else(|p| p.into_inner())
}

// Obsidian & Gold Glass HUD palette (matches menu_ui.rs)
const FRAME_BG: [u8; 3] = [9, 11, 14];
const CARD_BG: [u8; 3] = [14, 16, 20];
const HEADER_BG: [u8; 3] = [22, 26, 33];
const BORDER: [u8; 3] = [42, 48, 60];
const RULE: [u8; 3] = [38, 44, 56];
const TRACK_BG: [u8; 3] = [24, 29, 38];
const MARK: [u8; 3] = [242, 244, 248];
const ACCENT_LEFT: [u8; 3] = [158, 118, 56];
const ACCENT_MID: [u8; 3] = [229, 184, 105];
const ACCENT_RIGHT: [u8; 3] = [248, 232, 198];
const GRAPH_BG: [u8; 3] = [17, 21, 28];
const GRAPH_BORDER: [u8; 3] = [42, 48, 60];
const CHIP_BG: [u8; 3] = [14, 17, 22];

fn tone_rgb(t: Shade) -> [u8; 3] {
    match t {
        Shade::Heading => [242, 244, 248],
        Shade::Text => [216, 222, 234],
        Shade::Dim => [140, 149, 166],
        Shade::Value => [229, 184, 105],
        Shade::Fixed => [251, 191, 36],
        Shade::Active => [110, 231, 183],
        Shade::Later => [251, 191, 36],
        Shade::Rgb(rgb) => rgb,
    }
}

/// Rasterized RGB image ready for upload to D3D12 or PNG export.
pub(crate) struct Bitmap {
    // CPU RGB raster image
    pub(crate) width: u32,           // pixel width
    pub(crate) height: u32,          // pixel height
    pub(crate) texels: Vec<[u8; 3]>, // row-major RGB8 buffer
}

const HUD_PAD_X: i32 = 16;
const HUD_PAD_Y: i32 = 12;
const HUD_ROW_H: i32 = 22;
const HUD_HEAD_H: i32 = 38;
const HUD_RULE_H: i32 = 10;
const HUD_STRIP_H: i32 = 36;
const HUD_PILL_H: i32 = 38;

fn panel_logical_size(panel: &Card) -> (i32, i32) {
    if panel.rows.len() == 1
        && let RowStyle::Toast { title, detail } = &panel.rows[0].look
    {
        let title_w = font::measure_text(FontRole::UiSemibold, 13, title).0 as i32;
        let detail_w = font::measure_text(FontRole::MonoSemibold, 13, detail).0 as i32;
        let w = (title_w.max(detail_w) + 52).clamp(320, 860);
        return (w, 60);
    }
    if panel.rows.len() == 1
        && let RowStyle::Pill(segments) = &panel.rows[0].look
    {
        let mut w = 24;
        for (idx, seg) in segments.iter().enumerate() {
            if idx != 0 {
                w += 14;
            }
            if !seg.label.is_empty() {
                w += font::measure_text(FontRole::UiSemibold, 11, &seg.label).0 as i32 + 5;
            }
            w += font::measure_text(FontRole::MonoSemibold, 14, &seg.value).0 as i32;
        }
        return (w.clamp(220, 680), HUD_PILL_H + 6);
    }

    let base_w = (i32::from(panel.columns) * 9 + HUD_PAD_X * 2).clamp(280, 460);
    let mut h = 6 + HUD_PAD_Y;
    for item in &panel.rows {
        h += match &item.look {
            RowStyle::Title => 30,
            RowStyle::Head => HUD_HEAD_H,
            RowStyle::Divider => HUD_RULE_H,
            RowStyle::Pill(_) => HUD_PILL_H,
            RowStyle::Meter { thick, .. } => i32::from(*thick) + 8,
            RowStyle::StripGraph { .. } => HUD_STRIP_H + 4,
            RowStyle::Toast { .. } => 52,
            RowStyle::Body => HUD_ROW_H,
        };
    }
    h += HUD_PAD_Y + 2;
    (base_w, h)
}

fn raster_panel(panel: &Card, scale: f32) -> Bitmap {
    let s = scale.clamp(0.65, 2.25);
    let (lw, lh) = panel_logical_size(panel);
    let width = (lw as f32 * s).round().max(1.0) as u32;
    let height = (lh as f32 * s).round().max(1.0) as u32;
    let mut pixels = vec![FRAME_BG; (width * height) as usize];
    let spx = |v: f32| (v * s).round().max(1.0) as u32;
    let si = |v: i32| (v as f32 * s).round() as i32;

    let card = Rect::new(1, 1, width as i32 - 2, height as i32 - 2);
    let is_toast = panel.rows.len() == 1 && matches!(panel.rows[0].look, RowStyle::Toast { .. });
    let is_pill = panel.rows.len() == 1 && matches!(panel.rows[0].look, RowStyle::Pill(_));
    let radius = if is_pill || is_toast {
        12.0 * s
    } else {
        9.0 * s
    };
    fill_rounded_rect(&mut pixels, width, height, card, radius, CARD_BG, 1.0);
    stroke_rounded_rect(
        &mut pixels,
        width,
        height,
        card,
        radius,
        (1.15 * s).max(1.0),
        if is_toast { ACCENT_MID } else { BORDER },
        1.0,
    );

    let accent = Rect::new(card.x + si(8), card.y + 1, card.w - si(16), spx(2.5) as i32);
    fill_gradient_bar(
        &mut pixels,
        width,
        height,
        accent,
        ACCENT_LEFT,
        ACCENT_MID,
        ACCENT_RIGHT,
    );

    if is_toast && let RowStyle::Toast { title, detail } = &panel.rows[0].look {
        let badge = Rect::new(card.x + si(14), card.y + si(14), si(4), card.h - si(26));
        fill_rounded_rect(
            &mut pixels,
            width,
            height,
            badge,
            2.0 * s,
            tone_rgb(Shade::Active),
            1.0,
        );
        let text_x = card.x + si(28);
        let avail_w = (card.w - si(42)).max(40) as u32;
        font::draw_text(
            &mut pixels,
            width,
            height,
            text_x,
            card.y + si(12),
            avail_w,
            FontRole::UiSemibold,
            spx(13.0),
            title,
            tone_rgb(Shade::Value),
        );
        font::draw_text(
            &mut pixels,
            width,
            height,
            text_x,
            card.y + si(32),
            avail_w,
            FontRole::MonoSemibold,
            spx(13.0),
            detail,
            tone_rgb(Shade::Heading),
        );
        return Bitmap {
            width,
            height,
            texels: pixels,
        };
    }

    if is_pill && let RowStyle::Pill(segments) = &panel.rows[0].look {
        let lbl_px = spx(11.0);
        let val_px = spx(14.0);
        let mut x = card.x + si(12);
        let mid_y = card.y + card.h / 2 + 1;
        for (idx, seg) in segments.iter().enumerate() {
            if idx != 0 {
                let div_x = x + si(6);
                let div = Rect::new(div_x, card.y + si(10), spx(1.0) as i32, card.h - si(20));
                fill_rounded_rect(&mut pixels, width, height, div, 0.0, BORDER, 0.9);
                x += si(14);
            }
            if !seg.label.is_empty() {
                let (w_l, _) = font::draw_text(
                    &mut pixels,
                    width,
                    height,
                    x,
                    mid_y - h_from(FontRole::UiSemibold, lbl_px, &seg.label) / 2,
                    0,
                    FontRole::UiSemibold,
                    lbl_px,
                    &seg.label,
                    tone_rgb(Shade::Dim),
                );
                x += w_l as i32 + si(5);
            }
            let (w_v, _) = font::draw_text(
                &mut pixels,
                width,
                height,
                x,
                mid_y - h_from(FontRole::MonoSemibold, val_px, &seg.value) / 2,
                0,
                FontRole::MonoSemibold,
                val_px,
                &seg.value,
                tone_rgb(seg.value_tone),
            );
            x += w_v as i32;
        }
        return Bitmap {
            width,
            height,
            texels: pixels,
        };
    }

    let pad_x = si(HUD_PAD_X);
    let inner_l = card.x + pad_x;
    let inner_r = card.right() - pad_x;
    let inner_w = (inner_r - inner_l).max(16);
    let mut cursor_y = card.y + si(6) + si(HUD_PAD_Y / 2);

    let label_px = spx(14.0);
    let value_px = spx(14.0);
    let head_px = spx(28.0);
    let sub_head_px = spx(15.0);
    let chip_px = spx(11.0);

    for item in &panel.rows {
        let step_h = match &item.look {
            RowStyle::Title => {
                let rh = si(30);
                let band_r = Rect::new(card.x + 2, cursor_y, card.w - 4, rh);
                fill_rounded_rect(&mut pixels, width, height, band_r, 4.0 * s, HEADER_BG, 1.0);
                draw_row_spans(
                    &mut pixels,
                    width,
                    height,
                    inner_l,
                    inner_r,
                    cursor_y,
                    rh,
                    &item.pieces,
                    spx(15.0),
                    spx(14.0),
                    true,
                );
                rh
            }
            RowStyle::Head => {
                let rh = si(HUD_HEAD_H);
                let head_bg = Rect::new(card.x + si(6), cursor_y, card.w - si(12), rh);
                fill_rounded_rect(
                    &mut pixels,
                    width,
                    height,
                    head_bg,
                    6.0 * s,
                    HEADER_BG,
                    0.88,
                );
                let mut x = inner_l + si(4);
                let baseline_center = cursor_y + rh / 2;
                for (i, sp) in item.pieces.iter().enumerate() {
                    if i == 0 {
                        let (w, h) = font::measure_text(FontRole::MonoBold, head_px, &sp.text);
                        font::draw_text(
                            &mut pixels,
                            width,
                            height,
                            x,
                            baseline_center - h as i32 / 2,
                            0,
                            FontRole::MonoBold,
                            head_px,
                            &sp.text,
                            tone_rgb(sp.tone),
                        );
                        x += w as i32 + si(8);
                    } else if i == item.pieces.len() - 1 && sp.column > panel.columns / 2 {
                        let (bw, bh) =
                            font::measure_text(FontRole::UiSemibold, spx(12.0), &sp.text);
                        let pill_w = bw as i32 + si(14);
                        let pill_h = bh as i32 + si(6);
                        let pill = Rect::new(
                            inner_r - pill_w - si(4),
                            baseline_center - pill_h / 2,
                            pill_w,
                            pill_h,
                        );
                        fill_rounded_rect(
                            &mut pixels,
                            width,
                            height,
                            pill,
                            5.0 * s,
                            [18, 43, 35],
                            1.0,
                        );
                        stroke_rounded_rect(
                            &mut pixels,
                            width,
                            height,
                            pill,
                            5.0 * s,
                            (1.0 * s).max(1.0),
                            [31, 84, 66],
                            1.0,
                        );
                        font::draw_text(
                            &mut pixels,
                            width,
                            height,
                            pill.x + (pill.w - bw as i32) / 2,
                            pill.y + (pill.h - bh as i32) / 2,
                            0,
                            FontRole::UiSemibold,
                            spx(12.0),
                            &sp.text,
                            tone_rgb(sp.tone),
                        );
                    } else {
                        let font_role = if sp.text.starts_with('(') {
                            FontRole::MonoSemibold
                        } else {
                            FontRole::UiSemibold
                        };
                        let (w, h) = font::measure_text(font_role, sub_head_px, &sp.text);
                        font::draw_text(
                            &mut pixels,
                            width,
                            height,
                            x,
                            baseline_center - h as i32 / 2 + si(3),
                            0,
                            font_role,
                            sub_head_px,
                            &sp.text,
                            tone_rgb(sp.tone),
                        );
                        x += w as i32 + si(6);
                    }
                }
                rh
            }
            RowStyle::Divider => {
                // horizontal rule band
                let rh = si(HUD_RULE_H);
                let line = Rect::new(inner_l, cursor_y + rh / 2, inner_w, spx(1.0) as i32);
                fill_rounded_rect(&mut pixels, width, height, line, 0.0, RULE, 0.9);
                rh
            }
            RowStyle::Meter {
                parts: segs,
                mark: marker,
                thick: px_h,
            } => {
                let rh = si(i32::from(*px_h) + 8);
                let bar_h = si(i32::from(*px_h).max(3)).max(3);
                let bar_y = cursor_y + (rh - bar_h) / 2;
                let track = Rect::new(inner_l, bar_y, inner_w, bar_h);
                let rad = (bar_h as f32 * 0.45).min(4.0 * s);
                fill_rounded_rect(&mut pixels, width, height, track, rad, TRACK_BG, 1.0);
                let x_for =
                    |pos: u64| inner_l + (pos * inner_w as u64 / u64::from(u16::MAX)) as i32;
                let mut accum = 0u64;
                for &(span_len, rgb) in segs {
                    let end_pos = (accum + u64::from(span_len)).min(u64::from(u16::MAX));
                    let x0 = x_for(accum);
                    let x1 = x_for(end_pos);
                    if x1 > x0 {
                        fill_rounded_rect(
                            &mut pixels,
                            width,
                            height,
                            Rect::new(x0, bar_y, x1 - x0, bar_h),
                            rad,
                            rgb,
                            1.0,
                        );
                    }
                    accum = end_pos;
                }
                if let Some(m) = marker {
                    let mx = x_for(u64::from(*m)).clamp(inner_l, inner_r - 2);
                    fill_rounded_rect(
                        &mut pixels,
                        width,
                        height,
                        Rect::new(mx, bar_y - 2, spx(1.5) as i32, bar_h + 4),
                        1.0,
                        MARK,
                        0.95,
                    );
                }
                rh
            }
            RowStyle::StripGraph {
                label,
                samples: pts,
                capacity,
                colour,
            } => {
                let rh = si(HUD_STRIP_H + 4);
                let box_r = Rect::new(inner_l, cursor_y + si(2), inner_w, si(HUD_STRIP_H));
                fill_rounded_rect(&mut pixels, width, height, box_r, 5.0 * s, GRAPH_BG, 1.0);
                stroke_rounded_rect(
                    &mut pixels,
                    width,
                    height,
                    box_r,
                    5.0 * s,
                    (1.0 * s).max(1.0),
                    GRAPH_BORDER,
                    1.0,
                );
                draw_sparkline(&mut pixels, width, height, box_r, pts, *capacity, *colour);

                let (cw, ch) = font::measure_text(FontRole::UiSemibold, chip_px, label);
                let chip = Rect::new(
                    box_r.x + si(4),
                    box_r.y + si(3),
                    cw as i32 + si(10),
                    ch as i32 + si(3),
                );
                fill_rounded_rect(&mut pixels, width, height, chip, 4.0 * s, CHIP_BG, 0.88);
                font::draw_text(
                    &mut pixels,
                    width,
                    height,
                    chip.x + si(5),
                    chip.y + (chip.h - ch as i32) / 2,
                    0,
                    FontRole::UiSemibold,
                    chip_px,
                    label,
                    tone_rgb(Shade::Heading),
                );
                rh
            }
            RowStyle::Body | RowStyle::Pill(_) | RowStyle::Toast { .. } => {
                let rh = si(HUD_ROW_H);
                draw_row_spans(
                    &mut pixels,
                    width,
                    height,
                    inner_l,
                    inner_r,
                    cursor_y,
                    rh,
                    &item.pieces,
                    label_px,
                    value_px,
                    false,
                );
                rh
            }
        };
        cursor_y += step_h;
    }

    Bitmap {
        width,
        height,
        texels: pixels,
    }
}

fn h_from(role: FontRole, px: u32, text: &str) -> i32 {
    font::measure_text(role, px, text).1 as i32
}

#[allow(clippy::too_many_arguments)]
fn draw_row_spans(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    inner_l: i32,
    inner_r: i32,
    y: i32,
    rh: i32,
    spans: &[Piece],
    label_px: u32,
    value_px: u32,
    bold_left: bool,
) {
    if spans.is_empty() {
        return;
    }
    let avail = (inner_r - inner_l).max(20) as u32;
    if spans.len() == 1 {
        let sp = &spans[0];
        let face = if bold_left {
            FontRole::UiSemibold
        } else {
            FontRole::UiRegular
        };
        let h = h_from(face, label_px, &sp.text);
        font::draw_text(
            canvas,
            cw,
            ch,
            inner_l,
            y + (rh - h) / 2,
            avail,
            face,
            label_px,
            &sp.text,
            tone_rgb(sp.tone),
        );
        return;
    }

    let left = &spans[0];
    let right = &spans[spans.len() - 1];
    let (rw, rh_txt) = font::measure_text(FontRole::MonoSemibold, value_px, &right.text);
    let max_left = avail.saturating_sub(rw + 10).max(40);
    let l_role = if bold_left {
        FontRole::UiSemibold
    } else {
        FontRole::UiRegular
    };
    let lh_txt = h_from(l_role, label_px, &left.text);
    font::draw_text(
        canvas,
        cw,
        ch,
        inner_l,
        y + (rh - lh_txt) / 2,
        max_left,
        l_role,
        label_px,
        &left.text,
        tone_rgb(left.tone),
    );
    font::draw_text(
        canvas,
        cw,
        ch,
        (inner_r - rw as i32).max(inner_l),
        y + (rh - rh_txt as i32) / 2,
        avail,
        FontRole::MonoSemibold,
        value_px,
        &right.text,
        tone_rgb(right.tone),
    );
}

/// Returns `(inner_w_px, label_px, value_px)` for a rendered `Card` at `scale`,
/// matching `raster_panel` / `draw_row_spans` geometry for layout overflow tests.
#[cfg(test)]
pub(crate) fn card_row_metrics_px(panel: &Card, scale: f32) -> (u32, u32, u32) {
    let s = scale.clamp(0.65, 2.25);
    let (lw, _) = panel_logical_size(panel);
    let width = (lw as f32 * s).round().max(1.0) as i32;
    let pad_x = (HUD_PAD_X as f32 * s).round() as i32;
    let inner_l = 1 + pad_x;
    let inner_r = (width - 1) - pad_x;
    let avail = (inner_r - inner_l).max(20) as u32;
    let px = (14.0 * s).round().max(1.0) as u32;
    (avail, px, px)
}

/// Rasterizes a HUD/progress `Card` and encodes it as an 8-bit RGB PNG.
pub fn encode_png(panel: &Card, scale: f32) -> Vec<u8> {
    let pic = raster_panel(panel, scale);
    encode_picture_png(&pic)
}

/// Rasterizes an interactive `F1` `MenuView` and encodes it as an 8-bit RGB PNG.
pub fn encode_menu_png(view: &MenuView, scale: f32) -> Vec<u8> {
    let pic = menu_ui::raster_menu(view, scale);
    encode_picture_png(&pic)
}

fn encode_picture_png(pic: &Bitmap) -> Vec<u8> {
    let stride = pic.width as usize * 3;
    let mut raw = Vec::with_capacity((1 + stride) * pic.height as usize);
    for y in 0..pic.height as usize {
        raw.push(0);
        for &[r, g, b] in &pic.texels[y * pic.width as usize..(y + 1) * pic.width as usize] {
            raw.extend_from_slice(&[r, g, b]);
        }
    }
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&pic.width.to_be_bytes());
    ihdr.extend_from_slice(&pic.height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", idat);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

fn png_chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend_from_slice(kind);
    png.extend_from_slice(data);
    let crc = png_crc32(&png[start..]);
    png.extend_from_slice(&crc.to_be_bytes());
}

fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceFormat {
    Rgba8Unorm,
    Bgra8Unorm,
    Rgb10A2Unorm,
    /// `R10G10B10A2_UNORM` on an HDR10 chain: BT.2020 PQ at this UI paper white (`f32` bits).
    Rgb10A2Pq(u32),
    Rgba16Float,
}

impl SurfaceFormat {
    fn stride_bytes(self) -> usize {
        match self {
            Self::Rgba16Float => 8,
            Self::Rgba8Unorm | Self::Bgra8Unorm | Self::Rgb10A2Unorm | Self::Rgb10A2Pq(_) => 4,
        }
    }

    /// Distinguishes surfaces packed for different HDR placements of the same format.
    fn encoding_tag(self) -> u32 {
        match self {
            Self::Rgb10A2Pq(paper_white_bits) => paper_white_bits,
            _ => 0,
        }
    }
}

/// The sRGB8 -> PQ packer for `paper_white_bits`, rebuilt only when the calibration changes.
fn pq_packer(paper_white_bits: u32) -> std::sync::Arc<crate::hdr_color::Srgb8ToPq10> {
    type Cached = Option<(u32, std::sync::Arc<crate::hdr_color::Srgb8ToPq10>)>;
    static PACKER: std::sync::Mutex<Cached> = std::sync::Mutex::new(None);
    let mut guard = PACKER.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((bits, packer)) = guard.as_ref()
        && *bits == paper_white_bits
    {
        return std::sync::Arc::clone(packer);
    }
    let packer = std::sync::Arc::new(crate::hdr_color::Srgb8ToPq10::new(f32::from_bits(
        paper_white_bits,
    )));
    *guard = Some((paper_white_bits, std::sync::Arc::clone(&packer)));
    packer
}

fn f32_to_ieee_f16(val: f32) -> u16 {
    if val <= 0.0f32 {
        return 0;
    }
    let raw = val.to_bits();
    let biased_exp = ((raw >> 23) & 0xFF) as i32 - 112;
    if biased_exp <= 0 {
        return 0;
    }
    let mantissa = ((raw >> 13) & 0x3FF) as u16;
    ((biased_exp as u16) << 10) | mantissa
}

fn srgb8_to_linear_f16_table() -> &'static [u16; 256] {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut lut = [0u16; 256];
        for (idx, slot) in lut.iter_mut().enumerate() {
            let srgb = idx as f32 / 255.0;
            let linear = if srgb <= 0.04045 {
                srgb * (1.0 / 12.92)
            } else {
                ((srgb + 0.055) / 1.055).powf(2.4f32)
            };
            *slot = f32_to_ieee_f16(linear);
        }
        lut
    })
}

/// Packs an RGB `Bitmap` into a D3D12 upload buffer row-by-row in `fmt`.
///
/// # Safety
/// `dst` must be valid for writes across `row_pitch * pic.height` bytes, and
/// `row_pitch >= pic.width * fmt.stride_bytes()`.
unsafe fn pack_rgb_surface(pic: &Bitmap, fmt: SurfaceFormat, dst: *mut u8, row_pitch: usize) {
    let w = pic.width as usize;
    let h = pic.height as usize;
    for row_idx in 0..h {
        let src_row = &pic.texels[row_idx * w..(row_idx + 1) * w];
        // SAFETY: `row_idx < h` stays within caller-guaranteed `row_pitch * h` allocation.
        let dst_row = unsafe { dst.add(row_idx * row_pitch) };
        match fmt {
            SurfaceFormat::Rgba8Unorm => {
                for (col, &[r, g, b]) in src_row.iter().enumerate() {
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        std::ptr::write_unaligned(dst_row.add(col * 4).cast(), [r, g, b, 0xFF])
                    };
                }
            }
            SurfaceFormat::Bgra8Unorm => {
                for (col, &[r, g, b]) in src_row.iter().enumerate() {
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        std::ptr::write_unaligned(dst_row.add(col * 4).cast(), [b, g, r, 0xFF])
                    };
                }
            }
            SurfaceFormat::Rgb10A2Unorm => {
                for (col, &[r, g, b]) in src_row.iter().enumerate() {
                    let packed = (u32::from(r) * 1023 / 255)
                        | ((u32::from(g) * 1023 / 255) << 10)
                        | ((u32::from(b) * 1023 / 255) << 20)
                        | (0x3u32 << 30);
                    // SAFETY: `col < w` stays within row stride.
                    unsafe { dst_row.add(col * 4).cast::<u32>().write_unaligned(packed) };
                }
            }
            SurfaceFormat::Rgb10A2Pq(paper_white_bits) => {
                let packer = pq_packer(paper_white_bits);
                for (col, &rgb) in src_row.iter().enumerate() {
                    let packed = packer.pack(rgb);
                    // SAFETY: `col < w` stays within row stride.
                    unsafe { dst_row.add(col * 4).cast::<u32>().write_unaligned(packed) };
                }
            }
            SurfaceFormat::Rgba16Float => {
                let lut = srgb8_to_linear_f16_table();
                let alpha_one = f32_to_ieee_f16(1.0);
                for (col, &[r, g, b]) in src_row.iter().enumerate() {
                    let half4 = [
                        lut[usize::from(r)],
                        lut[usize::from(g)],
                        lut[usize::from(b)],
                        alpha_one,
                    ];
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        let dst_texel = dst_row.add(col * 8).cast::<[u16; 4]>();
                        dst_texel.write_unaligned(half4);
                    }
                }
            }
        }
    }
}

pub(crate) use uploader::record_overlays as record;

mod uploader {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12 as d3d12;
    use windows::Win32::Graphics::Dxgi::Common as dxgi;

    use super::{
        ALL_ANCHORS, AnchorSlot, Bitmap, LAYERS, MenuScreenRect, OverlayPayload, SurfaceFormat,
        menu_ui, pack_rgb_surface, panel_logical_size, raster_panel,
    };

    /// Keep-alive token retired when the GPU finishes executing an overlay copy.
    pub(crate) struct OverlayHold(
        #[allow(dead_code)] d3d12::ID3D12Resource,
        #[allow(dead_code)] Arc<()>,
    );

    struct RingBuffer {
        backing: d3d12::ID3D12Resource,
        mapped: *mut u8,
        capacity: u64,
        lease: Arc<()>,
    }

    // SAFETY: `mapped` is persistently mapped from `backing` and only mutated under mutex when `strong_count == 1`.
    unsafe impl Send for RingBuffer {}

    struct AnchorSurface {
        target_key: (u32, u32, i32, u32),
        ring: Vec<RingBuffer>,
        active: Option<(usize, d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        drawn_rev: u64,
        requested_rev: u64,
        margin_px: u32,
        ui_scale: f32,
        custom_pos: (u32, i32, i32),
    }

    const CORNER_MARGIN: f32 = 16.0;
    const MAX_RING_BUFFERS: usize = 4;

    fn compute_hud_scale(back_h: u32) -> f32 {
        let (dpi, client_h) = crate::host::window_dpi().unwrap_or((96u32, back_h));
        let stretch = if client_h > 0 {
            back_h as f32 / client_h as f32
        } else {
            1.0
        };
        let raw = (dpi as f32 / 96.0) * stretch;
        ((raw * 8.0).round() / 8.0).clamp(0.75, 2.25)
    }

    static SURFACES: [Mutex<Option<AnchorSurface>>; 5] = [const { Mutex::new(None) }; 5];

    struct HudRasterJob {
        rev: u64,
        width: u32,
        height: u32,
        dxgi_fmt: dxgi::DXGI_FORMAT,
        surf_fmt: SurfaceFormat,
        payload: OverlayPayload,
    }

    struct HudPackedFrame {
        rev: u64,
        target_key: (u32, u32, i32, u32),
        pic_w: u32,
        pic_h: u32,
        row_pitch: u64,
        ui_scale: f32,
        margin_px: u32,
        staging: Vec<u8>,
    }

    struct HudWorkerState {
        pending: Mutex<Option<HudRasterJob>>,
        signal: Condvar,
        ready: Mutex<Option<HudPackedFrame>>,
        recycle: Mutex<Option<Vec<u8>>>,
    }

    fn hud_worker() -> &'static Arc<HudWorkerState> {
        static WORKER: OnceLock<Arc<HudWorkerState>> = OnceLock::new();
        WORKER.get_or_init(|| {
            let shared = Arc::new(HudWorkerState {
                pending: Mutex::new(None),
                signal: Condvar::new(),
                ready: Mutex::new(None),
                recycle: Mutex::new(None),
            });
            let bg = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name("pegasus-overlay".into())
                .spawn(move || hud_worker_loop(bg));
            shared
        })
    }

    fn hud_worker_loop(state: Arc<HudWorkerState>) {
        let mut scratch: Vec<u8> = Vec::new();
        loop {
            let job = {
                let mut guard = state.pending.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if let Some(j) = guard.take() {
                        break j;
                    }
                    guard = state.signal.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
            };
            let (pic, ui_scale, _) = rasterize_payload(&job.payload, job.width, job.height);
            let align = u64::from(d3d12::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let pitch =
                (u64::from(pic.width) * job.surf_fmt.stride_bytes() as u64).next_multiple_of(align);
            let total = (pitch * u64::from(pic.height)) as usize;
            if let Ok(mut rec) = state.recycle.try_lock()
                && let Some(buf) = rec.take()
            {
                scratch = buf;
            }
            if scratch.len() < total {
                scratch.resize(total, 0);
            } else {
                scratch.truncate(total);
            }
            // SAFETY: `scratch` holds at least `pitch * pic.height` bytes.
            unsafe { pack_rgb_surface(&pic, job.surf_fmt, scratch.as_mut_ptr(), pitch as usize) };
            let packed = HudPackedFrame {
                rev: job.rev,
                target_key: (
                    job.width,
                    job.height,
                    job.dxgi_fmt.0,
                    job.surf_fmt.encoding_tag(),
                ),
                pic_w: pic.width,
                pic_h: pic.height,
                row_pitch: pitch,
                ui_scale,
                margin_px: (CORNER_MARGIN * ui_scale).round() as u32,
                staging: std::mem::take(&mut scratch),
            };
            let prev = state
                .ready
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .replace(packed);
            if let Some(old) = prev {
                scratch = old.staging;
            }
        }
    }

    fn rasterize_payload(
        payload: &OverlayPayload,
        width: u32,
        height: u32,
    ) -> (Bitmap, f32, (u32, i32, i32)) {
        match payload {
            OverlayPayload::Menu(view) => {
                let s = menu_ui::menu_scale(width, height);
                (menu_ui::raster_menu(view, s), s, (0, 0, 0))
            }
            OverlayPayload::Card(panel) => {
                let (lw, lh) = panel_logical_size(panel);
                let mut s = compute_hud_scale(height);
                let max_w = width.saturating_sub(32) as f32 / lw.max(1) as f32;
                let max_h = height.saturating_sub(32) as f32 / lh.max(1) as f32;
                s = s.min(max_w).min(max_h).clamp(0.65, 2.25);
                (raster_panel(panel, s), s, (0, 0, 0))
            }
            OverlayPayload::RawBitmap {
                width: bw,
                height: bh,
                texels,
                pos_mode,
                offset_x,
                offset_y,
            } => (
                Bitmap {
                    width: *bw,
                    height: *bh,
                    texels: texels.clone(),
                },
                1.0,
                (*pos_mode, *offset_x, *offset_y),
            ),
        }
    }

    fn surface_format_for(fmt: dxgi::DXGI_FORMAT) -> Option<SurfaceFormat> {
        match fmt {
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM => Some(SurfaceFormat::Rgba8Unorm),
            dxgi::DXGI_FORMAT_B8G8R8A8_UNORM => Some(SurfaceFormat::Bgra8Unorm),
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM if crate::planes::back_buffer_is_pq() => Some(
                SurfaceFormat::Rgb10A2Pq(crate::hdr::paper_white().to_bits()),
            ),
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM => Some(SurfaceFormat::Rgb10A2Unorm),
            dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT => Some(SurfaceFormat::Rgba16Float),
            _ => None,
        }
    }

    /// Records D3D12 copy commands for every currently visible overlay layer.
    pub(crate) fn record_overlays(
        host: &crate::host::Host,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        back: &d3d12::ID3D12Resource,
        dxgi_fmt: dxgi::DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<OverlayHold>> {
        let surf_fmt = surface_format_for(dxgi_fmt)?;
        let mut holds = Vec::new();
        for &anchor in &ALL_ANCHORS {
            if LAYERS[anchor as usize].visible.load(Ordering::Acquire)
                && let Some(h) = record_anchor(
                    host, cmd_list, back, dxgi_fmt, surf_fmt, width, height, anchor,
                )
            {
                holds.push(h);
            }
        }
        (!holds.is_empty()).then_some(holds)
    }

    fn acquire_ring_slot(
        host: &crate::host::Host,
        surf: &mut AnchorSurface,
        needed: u64,
    ) -> Option<usize> {
        let active_idx = surf.active.map(|(i, _)| i);
        if let Some(idx) = surf.ring.iter().enumerate().position(|(i, s)| {
            Some(i) != active_idx && Arc::strong_count(&s.lease) == 1 && s.capacity >= needed
        }) {
            return Some(idx);
        }
        if let Some(idx) = surf
            .ring
            .iter()
            .enumerate()
            .position(|(i, s)| Some(i) != active_idx && Arc::strong_count(&s.lease) == 1)
        {
            let alloc_bytes = needed.next_multiple_of(64 << 10);
            let (backing, mapped) =
                host.upload_buffer(crate::hostmem::HostPool::Upload, alloc_bytes)?;
            surf.ring[idx] = RingBuffer {
                backing,
                mapped,
                capacity: alloc_bytes,
                lease: Arc::new(()),
            };
            return Some(idx);
        }
        if surf.ring.len() < MAX_RING_BUFFERS {
            let alloc_bytes = needed.next_multiple_of(64 << 10);
            let (backing, mapped) =
                host.upload_buffer(crate::hostmem::HostPool::Upload, alloc_bytes)?;
            surf.ring.push(RingBuffer {
                backing,
                mapped,
                capacity: alloc_bytes,
                lease: Arc::new(()),
            });
            return Some(surf.ring.len() - 1);
        }
        None
    }

    fn raster_if_dirty(
        anchor: AnchorSlot,
        drawn_rev: u64,
        width: u32,
        height: u32,
    ) -> Option<(u64, Bitmap, f32, (u32, i32, i32))> {
        if LAYERS[anchor as usize].revision.load(Ordering::Acquire) == drawn_rev {
            return None;
        }
        let (rev, payload) = {
            let guard = LAYERS[anchor as usize]
                .payload
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let (r, p) = guard.as_ref()?;
            if *r == drawn_rev {
                return None;
            }
            (*r, p.clone())
        };
        let (pic, scale, custom_pos) = rasterize_payload(&payload, width, height);
        Some((rev, pic, scale, custom_pos))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_anchor(
        host: &crate::host::Host,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        back: &d3d12::ID3D12Resource,
        dxgi_fmt: dxgi::DXGI_FORMAT,
        surf_fmt: SurfaceFormat,
        width: u32,
        height: u32,
        anchor: AnchorSlot,
    ) -> Option<OverlayHold> {
        let mut guard = SURFACES[anchor as usize]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let target_key = (width, height, dxgi_fmt.0, surf_fmt.encoding_tag());
        if guard.as_ref().is_some_and(|s| s.target_key != target_key) {
            *guard = None;
        }
        let surf = guard.get_or_insert_with(|| AnchorSurface {
            target_key,
            ring: Vec::new(),
            active: None,
            drawn_rev: 0,
            requested_rev: 0,
            margin_px: 0,
            ui_scale: 1.0,
            custom_pos: (0, 0, 0),
        });

        if anchor == AnchorSlot::TopLeft {
            let worker = hud_worker();
            if let Ok(mut ready) = worker.ready.try_lock()
                && let Some(enc) = ready.take()
            {
                if enc.target_key == target_key && enc.rev > surf.drawn_rev {
                    let needed = enc.staging.len() as u64;
                    if let Some(slot_idx) = acquire_ring_slot(host, surf, needed) {
                        // SAFETY: idle slot with `capacity >= needed`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                enc.staging.as_ptr(),
                                surf.ring[slot_idx].mapped,
                                enc.staging.len(),
                            );
                        }
                        let footprint = d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: d3d12::D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: dxgi_fmt,
                                Width: enc.pic_w,
                                Height: enc.pic_h,
                                Depth: 1,
                                RowPitch: enc.row_pitch as u32,
                            },
                        };
                        surf.active = Some((slot_idx, footprint));
                        surf.drawn_rev = enc.rev;
                        surf.ui_scale = enc.ui_scale;
                        surf.margin_px = enc.margin_px;
                    } else {
                        *ready = Some(enc);
                        return emit_copy(surf, cmd_list, back, width, height, anchor);
                    }
                }
                if let Ok(mut rec) = worker.recycle.try_lock() {
                    *rec = Some(enc.staging);
                }
            }
            let latest = LAYERS[anchor as usize].revision.load(Ordering::Acquire);
            if latest != surf.requested_rev && latest != 0 {
                let snap = LAYERS[anchor as usize]
                    .payload
                    .try_lock()
                    .ok()
                    .and_then(|g| g.clone());
                if let Some((rev, payload)) = snap {
                    surf.requested_rev = rev;
                    let mut pend = worker.pending.lock().unwrap_or_else(|p| p.into_inner());
                    *pend = Some(HudRasterJob {
                        rev,
                        width,
                        height,
                        dxgi_fmt,
                        surf_fmt,
                        payload,
                    });
                    worker.signal.notify_one();
                }
            }
        } else if let Some((rev, pic, scale, custom_pos)) =
            raster_if_dirty(anchor, surf.drawn_rev, width, height)
        {
            let align = u64::from(d3d12::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let row_pitch =
                (u64::from(pic.width) * surf_fmt.stride_bytes() as u64).next_multiple_of(align);
            let needed = row_pitch * u64::from(pic.height);
            if let Some(slot_idx) = acquire_ring_slot(host, surf, needed) {
                // SAFETY: idle slot with `capacity >= needed`.
                unsafe {
                    pack_rgb_surface(
                        &pic,
                        surf_fmt,
                        surf.ring[slot_idx].mapped,
                        row_pitch as usize,
                    )
                };
                let footprint = d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: d3d12::D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: dxgi_fmt,
                        Width: pic.width,
                        Height: pic.height,
                        Depth: 1,
                        RowPitch: row_pitch as u32,
                    },
                };
                surf.active = Some((slot_idx, footprint));
                surf.drawn_rev = rev;
                surf.ui_scale = scale;
                surf.custom_pos = custom_pos;
                surf.margin_px = match anchor {
                    AnchorSlot::Center | AnchorSlot::CustomMod => 0,
                    _ => (CORNER_MARGIN * scale).round() as u32,
                };
            }
        }

        emit_copy(surf, cmd_list, back, width, height, anchor)
    }

    fn emit_copy(
        surf: &AnchorSurface,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        back: &d3d12::ID3D12Resource,
        width: u32,
        height: u32,
        anchor: AnchorSlot,
    ) -> Option<OverlayHold> {
        let (slot_idx, footprint) = surf.active?;
        let slot = &surf.ring[slot_idx];
        let sub = footprint.Footprint;
        let pad = surf.margin_px;
        if sub.Width > width || sub.Height > height {
            return None;
        }
        if anchor != AnchorSlot::CustomMod
            && (sub.Width.saturating_add(pad) > width || sub.Height.saturating_add(pad) > height)
        {
            return None;
        }
        let (dst_x, dst_y) = match anchor {
            AnchorSlot::Center => ((width - sub.Width) / 2, (height - sub.Height) / 2),
            AnchorSlot::TopLeft => (pad, pad),
            AnchorSlot::TopCenter => ((width - sub.Width) / 2, pad),
            AnchorSlot::BottomCenter => {
                let y = height
                    .saturating_sub(sub.Height)
                    .saturating_sub(pad.max(20));
                ((width - sub.Width) / 2, y)
            }
            AnchorSlot::CustomMod => {
                let (mode, ox, oy) = surf.custom_pos;
                let max_x = (width - sub.Width) as i32;
                let max_y = (height - sub.Height) as i32;
                let (raw_x, raw_y) = match mode {
                    1 => (ox.max(0), oy.max(0)),
                    2 => (max_x - ox.max(0), oy.max(0)),
                    3 => (ox, oy),
                    _ => (max_x / 2 + ox, max_y / 2 + oy),
                };
                (raw_x.clamp(0, max_x) as u32, raw_y.clamp(0, max_y) as u32)
            }
        };
        if anchor == AnchorSlot::Center {
            menu_ui::set_live_menu_rect(Some(MenuScreenRect {
                back_w: width,
                back_h: height,
                modal_x: dst_x as i32,
                modal_y: dst_y as i32,
                modal_w: sub.Width,
                modal_h: sub.Height,
                scale: surf.ui_scale,
            }));
        } else if anchor == AnchorSlot::CustomMod {
            *super::LIVE_MOD_RECT
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = Some((
                dst_x as i32,
                dst_y as i32,
                sub.Width,
                sub.Height,
                width,
                height,
            ));
        }
        let src_loc = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed non-owning COM pointer for the CopyTextureRegion call.
            pResource: unsafe { std::mem::transmute_copy(&slot.backing) },
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let dst_loc = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed non-owning COM pointer for the CopyTextureRegion call.
            pResource: unsafe { std::mem::transmute_copy::<d3d12::ID3D12Resource, _>(back) },
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        // SAFETY: open command list; back buffer in COPY_DEST state and destination rect bounds-checked.
        unsafe { cmd_list.CopyTextureRegion(&dst_loc, dst_x, dst_y, 0, &src_loc, None) };
        Some(OverlayHold(slot.backing.clone(), Arc::clone(&slot.lease)))
    }
}

// Unit test for HDR10 PQ RGB10A2 overlay surface packing.
#[cfg(test)]
mod overlay_unit_tests {
    use super::{Bitmap, SurfaceFormat, pack_rgb_surface};

    #[test]
    fn overlay_pq_packer_targets_calibrated_paper_white_and_tracks_changes() {
        let bmp = Bitmap {
            width: 2,
            height: 1,
            texels: vec![[255, 255, 255], [0, 0, 0]],
        };
        let mut buf = [0u8; 8];
        for pw in [100.0f32, 200.0, 400.0] {
            let fmt = SurfaceFormat::Rgb10A2Pq(pw.to_bits());
            assert_eq!(fmt.encoding_tag(), pw.to_bits());
            assert_ne!(
                fmt.encoding_tag(),
                SurfaceFormat::Rgb10A2Unorm.encoding_tag()
            );
            // SAFETY: `buf` holds 2 * 4 = 8 bytes matching `bmp` and `row_pitch = 8`.
            unsafe { pack_rgb_surface(&bmp, fmt, buf.as_mut_ptr(), 8) };
            let white = u32::from_le_bytes(buf[0..4].try_into().unwrap());
            let black = u32::from_le_bytes(buf[4..8].try_into().unwrap());
            assert_eq!(white >> 30, 3, "alpha must be opaque");
            assert_eq!(black >> 30, 3, "alpha must be opaque");
            for ch in crate::hdr_color::unpack_rgb10(white) {
                let nits = crate::hdr_color::pq_decode_nits(f32::from(ch) / 1023.0);
                assert!((nits - pw).abs() <= pw * 0.02, "pw={pw} got {nits}");
            }
            assert_eq!(crate::hdr_color::unpack_rgb10(black), [0, 0, 0]);
        }
    }
}
