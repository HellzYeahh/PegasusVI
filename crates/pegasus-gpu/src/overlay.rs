//! PegasusVI on-screen overlay compositor (`F1` Settings Menu, `F2` Perf HUD,
//! and top pipeline compilation bar).
//!
//! Renders anti-aliased TrueType UI panels into RGB surfaces, packs them into
//! the swap-chain back-buffer format on a background worker thread (for the
//! corner HUD) or on change and during live menu transitions. Copies and
//! blended menu draws share the same fenced D3D12 upload ring.

mod blend;
pub mod draw;
pub mod font;
pub mod menu_ui;
pub mod perf; // F2 performance telemetry HUD
mod placement;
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

#[derive(Clone)]
enum OverlayPayload {
    Card(Card),
    Menu(std::sync::Arc<MenuView>),
    RawBitmap {
        picture: std::sync::Arc<Bitmap>,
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
static MENU_TRANSPARENCY: atomic::AtomicU8 = atomic::AtomicU8::new(0);
static HUD_TRANSPARENCY: atomic::AtomicU8 = atomic::AtomicU8::new(0);

fn quantize_transparency(percent: u8) -> u8 {
    (percent.min(70) + 5) / 10 * 10
}

/// Percentage of scene visible through the dark menu backing, in ten-point steps.
pub fn set_menu_transparency(percent: u8) {
    MENU_TRANSPARENCY.store(quantize_transparency(percent), Ordering::Relaxed);
}

/// Read at composition time, so opacity changes never invalidate the RGB raster.
pub fn menu_transparency() -> u8 {
    MENU_TRANSPARENCY.load(Ordering::Relaxed)
}

/// Percentage of scene visible through the F2 performance HUD backing, in ten-point steps.
pub fn set_hud_transparency(percent: u8) {
    HUD_TRANSPARENCY.store(quantize_transparency(percent), Ordering::Relaxed);
}

/// Read at composition time, so opacity changes never invalidate the RGB raster.
pub fn hud_transparency() -> u8 {
    HUD_TRANSPARENCY.load(Ordering::Relaxed)
}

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
        menu_ui::reset_animation();
    } else if anchor == AnchorSlot::CustomMod {
        *LIVE_MOD_RECT.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
    let still_any = LAYERS.iter().any(|l| l.visible.load(Ordering::Acquire));
    ANY_VISIBLE.store(still_any, Ordering::Release);
}

/// Shows the interactive `F1` Settings Menu along the left edge of the output.
pub fn show_menu(view: MenuView) {
    publish_layer(
        AnchorSlot::Center,
        OverlayPayload::Menu(std::sync::Arc::new(view)),
    );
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
/// `2` = top-right, `3` = exact `(offset_x, offset_y)`). Mode 4 opts the F5
/// menu into the same offsets as mode 3 plus menu transparency and HUD avoidance.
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
    let picture = std::sync::Arc::new(Bitmap {
        width,
        height,
        texels: rgb[..byte_len].as_chunks::<3>().0.to_vec(),
    });
    publish_layer(
        AnchorSlot::CustomMod,
        OverlayPayload::RawBitmap {
            picture,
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

mod hud;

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
const HUD_PILL_H: i32 = 42;

fn panel_row_height(item: &Line, dense: bool) -> i32 {
    match &item.look {
        RowStyle::Title => 30,
        RowStyle::Head => 52,
        RowStyle::Divider => 10,
        RowStyle::Pill(_) => HUD_PILL_H,
        RowStyle::Meter { thick, .. } if item.pieces.is_empty() => i32::from(*thick) + 8,
        RowStyle::StripGraph { .. } => 32,
        RowStyle::Toast { .. } => 52,
        RowStyle::Body | RowStyle::Meter { .. } => {
            if dense {
                20
            } else {
                22
            }
        }
    }
}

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
        return (hud::pill_width(segments), HUD_PILL_H);
    }

    let width = (i32::from(panel.columns) * 9 + HUD_PAD_X * 2).clamp(280, 460);
    let stats = matches!(panel.rows.first().map(|r| &r.look), Some(RowStyle::Head));
    let dense = matches!(
        panel.rows.last().map(|r| &r.look),
        Some(RowStyle::StripGraph { .. })
    );
    let padding = if stats { HUD_PAD_Y } else { HUD_PAD_Y * 2 + 8 };
    let rows: i32 = panel.rows.iter().map(|r| panel_row_height(r, dense)).sum();
    (width, rows + padding)
}

fn raster_panel(panel: &Card, scale: f32) -> Bitmap {
    let s = scale.clamp(0.65, 2.25);
    let (lw, lh) = panel_logical_size(panel);
    let width = (lw as f32 * s).round().max(1.0) as u32;
    let height = (lh as f32 * s).round().max(1.0) as u32;
    let stats = matches!(panel.rows.first().map(|r| &r.look), Some(RowStyle::Head));
    let dense = matches!(
        panel.rows.last().map(|r| &r.look),
        Some(RowStyle::StripGraph { .. })
    );
    let spx = |v: f32| (v * s).round().max(1.0) as u32;
    let si = |v: i32| (v as f32 * s).round() as i32;

    let card = Rect::new(1, 1, width as i32 - 2, height as i32 - 2);
    let is_toast = panel.rows.len() == 1 && matches!(panel.rows[0].look, RowStyle::Toast { .. });
    let is_pill = panel.rows.len() == 1 && matches!(panel.rows[0].look, RowStyle::Pill(_));
    let background = if stats || is_pill { CARD_BG } else { FRAME_BG };
    let mut pixels = vec![background; (width * height) as usize];
    if !stats && !is_pill {
        let radius = if is_toast { 12.0 * s } else { 9.0 * s };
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
    }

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

    let mut pic = Bitmap {
        width,
        height,
        texels: pixels,
    };
    if is_pill && let RowStyle::Pill(segments) = &panel.rows[0].look {
        hud::pill(&mut pic, segments, s);
        return pic;
    }

    let inner_l = card.x + si(HUD_PAD_X);
    let inner_r = card.right() - si(HUD_PAD_X);
    let inner_w = (inner_r - inner_l).max(16);
    let mut y = if stats { 0 } else { 6 + HUD_PAD_Y / 2 };
    for item in &panel.rows {
        // Scale absolute edges. Rounding each row height separately drifts by
        // multiple pixels at fractional DPI, especially on the last graph.
        let cursor_y = si(y) + i32::from(!stats);
        y += panel_row_height(item, dense);
        let rh = si(y) + i32::from(!stats) - cursor_y;
        let row = Rect::new(inner_l, cursor_y, inner_w, rh);
        match &item.look {
            RowStyle::Title => {
                let band_r = Rect::new(card.x + 2, cursor_y, card.w - 4, rh);
                fill_rounded_rect(
                    &mut pic.texels,
                    width,
                    height,
                    band_r,
                    4.0 * s,
                    HEADER_BG,
                    1.0,
                );
                draw_row_spans(
                    &mut pic.texels,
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
            }
            RowStyle::Head => hud::head(&mut pic, row, &item.pieces, s),
            RowStyle::Divider => {
                let line = Rect::new(inner_l, cursor_y + rh / 2, inner_w, spx(1.0) as i32);
                fill_rounded_rect(&mut pic.texels, width, height, line, 0.0, RULE, 0.9);
            }
            RowStyle::Meter {
                parts: segs,
                mark: marker,
                thick: px_h,
            } => {
                let (inner_l, inner_w) = if item.pieces.is_empty() {
                    (inner_l, inner_w)
                } else {
                    hud::body(&mut pic, row, item, s);
                    hud::pool_track(row)
                };
                let bar_h = si(i32::from(*px_h).max(3)).max(3);
                let bar_y = cursor_y + (rh - bar_h) / 2;
                let track = Rect::new(inner_l, bar_y, inner_w, bar_h);
                let rad = (bar_h as f32 * 0.45).min(4.0 * s);
                fill_rounded_rect(&mut pic.texels, width, height, track, rad, TRACK_BG, 1.0);
                let x_for =
                    |pos: u64| inner_l + (pos * inner_w as u64 / u64::from(u16::MAX)) as i32;
                let mut accum = 0u64;
                for &(span_len, rgb) in segs {
                    let end_pos = (accum + u64::from(span_len)).min(u64::from(u16::MAX));
                    let x0 = x_for(accum);
                    // Preserve subpixel nonzero pools on the compact individual tracks.
                    let x1 = if !item.pieces.is_empty() && span_len > 0 {
                        x_for(end_pos).max(x0 + 1)
                    } else {
                        x_for(end_pos)
                    };
                    if x1 > x0 {
                        fill_rounded_rect(
                            &mut pic.texels,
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
                        &mut pic.texels,
                        width,
                        height,
                        Rect::new(mx, bar_y - 2, spx(1.5) as i32, bar_h + 4),
                        1.0,
                        MARK,
                        0.95,
                    );
                }
            }
            RowStyle::StripGraph {
                label,
                samples,
                capacity,
                colour,
            } => {
                hud::graph(&mut pic, row, s, label, samples, *capacity, *colour);
            }
            RowStyle::Body if stats => hud::body(&mut pic, row, item, s),
            RowStyle::Body | RowStyle::Pill(_) | RowStyle::Toast { .. } => {
                draw_row_spans(
                    &mut pic.texels,
                    width,
                    height,
                    inner_l,
                    inner_r,
                    cursor_y,
                    rh,
                    &item.pieces,
                    spx(14.0),
                    spx(14.0),
                    false,
                );
            }
        }
    }
    pic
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
/// matching the F2 body geometry for layout overflow tests.
#[cfg(test)]
pub(crate) fn card_row_metrics_px(panel: &Card, scale: f32) -> (u32, u32, u32) {
    let s = scale.clamp(0.65, 2.25);
    let (lw, _) = panel_logical_size(panel);
    let width = (lw as f32 * s).round().max(1.0) as i32;
    let pad_x = (HUD_PAD_X as f32 * s).round() as i32;
    let inner_l = 1 + pad_x;
    let inner_r = (width - 1) - pad_x;
    let avail = (inner_r - inner_l).max(20) as u32;
    let (label, value) = hud::type_sizes(s);
    (avail, label, value)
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
    #[cfg(test)]
    mod compositor_tests;

    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12 as d3d12;
    use windows::Win32::Graphics::Dxgi::Common as dxgi;

    use super::placement::{self, Content, clear_panels};
    use super::{
        ALL_ANCHORS, AnchorSlot, Bitmap, LAYERS, MenuScreenRect, OverlayPayload, Rect,
        SurfaceFormat, blend, menu_ui, pack_rgb_surface, panel_logical_size, raster_panel,
    };

    /// The present fence retires these together, including on the FG queue.
    pub(crate) struct OverlayHold {
        backing: d3d12::ID3D12Resource,
        _lease: Arc<()>,
        pipeline: Option<Arc<blend::Pipeline>>,
    }

    struct Prepared {
        hold: OverlayHold,
        footprint: d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        anchor: AnchorSlot,
        content: Content,
        dest: Rect,
        scale: f32,
    }

    struct RingBuffer {
        backing: d3d12::ID3D12Resource,
        mapped: *mut u8,
        capacity: u64,
        lease: Arc<()>,
    }

    // SAFETY: Only inactive, unleased slots are selected under the surface mutex.
    // HUD copies hold it. Unlocked packing reserves the slot with an exclusive
    // ticket, pins the mapping with a backing clone and rechecks the ticket
    // under the mutex before publishing, even if a resize replaced the surface.
    unsafe impl Send for RingBuffer {}

    struct AnchorSurface {
        target_key: (u32, u32, i32, u32),
        ring: Vec<RingBuffer>,
        active: Option<(usize, d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        drawn_rev: u64,
        requested_rev: u64,
        margin_px: u32,
        ui_scale: f32,
        content: Content,
    }

    pub(super) const CORNER_MARGIN: f32 = 16.0;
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

    pub(super) fn rasterize_card(
        panel: &super::Card,
        requested: f32,
        output: [u32; 2],
    ) -> (Bitmap, f32) {
        let size = panel_logical_size(panel);
        // A centered trainer can leave less than a minimum-scale strip on either side.
        // clear_panels also tries a zero gutter, so compare the actual rounded width.
        if (size.0 as f32 * 0.65).round() as u32 > output[0]
            && panel.rows.len() == 1
            && let super::RowStyle::Pill(segments) = &panel.rows[0].look
            && segments.len() == 7
        {
            return super::hud::wrapped_pill(segments, requested, output);
        }
        let scale = placement::card_scale(requested, output, size);
        (raster_panel(panel, scale), scale)
    }

    fn rasterize_payload(
        payload: &OverlayPayload,
        width: u32,
        height: u32,
    ) -> (Arc<Bitmap>, f32, Content) {
        match payload {
            OverlayPayload::Menu(view) => {
                let s = menu_ui::menu_scale(width, height);
                (
                    Arc::new(menu_ui::raster_menu_live(view, s)),
                    s,
                    Content::Menu,
                )
            }
            OverlayPayload::Card(panel) => {
                let (pic, s) = rasterize_card(panel, compute_hud_scale(height), [width, height]);
                (Arc::new(pic), s, Content::Card)
            }
            OverlayPayload::RawBitmap {
                picture,
                pos_mode,
                offset_x,
                offset_y,
            } => (
                Arc::clone(picture),
                1.0,
                Content::Bitmap(*pos_mode, *offset_x, *offset_y),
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

    /// Prepare in output pixels first. F2 needs the current F5 destination even
    /// though it is drawn earlier. Preserve the original painter's order.
    pub(crate) fn record_overlays(
        host: &crate::host::Host,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        back: &d3d12::ID3D12Resource,
        dxgi_fmt: dxgi::DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<OverlayHold>> {
        let output = [width, height];
        let Some(fmt) = surface_format_for(dxgi_fmt) else {
            update_hitboxes(output, None, None);
            return None;
        };
        let prepare = |anchor: AnchorSlot, budget| {
            if !LAYERS[anchor as usize].visible.load(Ordering::Acquire) {
                return None;
            }
            prepare_anchor(host, dxgi_fmt, fmt, output, budget, anchor)
        };
        let mut layers = ALL_ANCHORS.map(|anchor| {
            if anchor == AnchorSlot::TopLeft {
                None
            } else {
                prepare(anchor, width)
            }
        });
        let panel =
            |frame: &Option<Prepared>| frame.as_ref().filter(|f| f.content.panel()).map(|f| f.dest);
        let menu = panel(&layers[AnchorSlot::Center as usize]);
        let custom = &mut layers[AnchorSlot::CustomMod as usize];
        if custom
            .as_ref()
            .is_some_and(|f| placement::yields_to_menu(f.content, menu))
        {
            *custom = None;
        }
        let trainer = panel(custom);
        update_hitboxes(
            output,
            layers[AnchorSlot::Center as usize].as_ref(),
            layers[AnchorSlot::CustomMod as usize].as_ref(),
        );
        let corner = &mut layers[AnchorSlot::TopLeft as usize];
        *corner = prepare(
            AnchorSlot::TopLeft,
            placement::hud_width(width, menu.or(trainer)),
        );
        if let Some(hud) = corner {
            if let Some(rect) = clear_panels(hud.dest, output, [menu, trainer]) {
                hud.dest = rect;
            } else {
                *corner = None;
            }
        }
        let menu_transparency = super::menu_transparency();
        let hud_transparency = super::hud_transparency();
        let mut holds = Vec::new();
        for frame in layers.into_iter().flatten() {
            holds.push(draw(
                frame,
                &host.device,
                cmd_list,
                back,
                fmt,
                menu_transparency,
                hud_transparency,
            ));
        }
        (!holds.is_empty()).then_some(holds)
    }

    pub(super) fn layer_transparency(
        anchor: AnchorSlot,
        content: Content,
        menu_transparency: u8,
        hud_transparency: u8,
    ) -> u8 {
        if content.panel() {
            menu_transparency
        } else if anchor == AnchorSlot::TopLeft && matches!(content, Content::Card) {
            hud_transparency
        } else {
            0
        }
    }

    fn draw(
        mut frame: Prepared,
        device: &d3d12::ID3D12Device,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        back: &d3d12::ID3D12Resource,
        fmt: SurfaceFormat,
        menu_transparency: u8,
        hud_transparency: u8,
    ) -> OverlayHold {
        let transparency = layer_transparency(
            frame.anchor,
            frame.content,
            menu_transparency,
            hud_transparency,
        );
        if transparency != 0 {
            frame.hold.pipeline = blend::record(
                device,
                cmd_list,
                back,
                &frame.hold.backing,
                frame.footprint.Footprint,
                fmt,
                frame.dest,
                transparency,
            );
        }
        if frame.hold.pipeline.is_none() {
            emit_copy(&frame, cmd_list, back);
        }
        frame.hold
    }

    fn update_hitboxes(
        [width, height]: [u32; 2],
        menu: Option<&Prepared>,
        custom: Option<&Prepared>,
    ) {
        // A close racing the raster must not republish the old input rectangle.
        // Never hold this lock through rasterization, upload or GPU recording.
        let _vis = super::VISIBILITY_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if LAYERS[AnchorSlot::Center as usize]
            .visible
            .load(Ordering::Acquire)
        {
            menu_ui::set_live_menu_rect(menu.filter(|f| matches!(f.content, Content::Menu)).map(
                |f| MenuScreenRect {
                    back_w: width,
                    back_h: height,
                    modal_x: f.dest.x,
                    modal_y: f.dest.y,
                    modal_w: f.dest.w as u32,
                    modal_h: f.dest.h as u32,
                    scale: f.scale,
                },
            ));
        }
        if LAYERS[AnchorSlot::CustomMod as usize]
            .visible
            .load(Ordering::Acquire)
        {
            *super::LIVE_MOD_RECT
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = custom.map(|f| {
                let r = f.dest;
                (r.x, r.y, r.w as u32, r.h as u32, width, height)
            });
        }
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

    fn prepare_anchor(
        host: &crate::host::Host,
        dxgi_fmt: dxgi::DXGI_FORMAT,
        surf_fmt: SurfaceFormat,
        [width, height]: [u32; 2],
        budget: u32,
        anchor: AnchorSlot,
    ) -> Option<Prepared> {
        let mut guard = SURFACES[anchor as usize]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let target_key = (budget, height, dxgi_fmt.0, surf_fmt.encoding_tag());
        // On a menu toggle, let a fitting F2 surface stay visible until the
        // worker returns the same revision scaled for the new free strip.
        if anchor == AnchorSlot::TopLeft
            && let Some(s) = guard.as_mut()
            && s.target_key.0 != budget
        {
            s.target_key.0 = budget;
            s.requested_rev = 0;
            s.drawn_rev = 0;
        }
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
            content: Content::Card,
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
                        return snapshot(surf, width, height, anchor);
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
                        width: budget,
                        height,
                        dxgi_fmt,
                        surf_fmt,
                        payload,
                    });
                    worker.signal.notify_one();
                }
            }
        } else {
            // Don't consume the last animation tick until an upload can take it.
            // A concurrent present can lease the previous frame during a redraw.
            let room = surf.ring.len() < MAX_RING_BUFFERS
                || surf.ring.iter().enumerate().any(|(i, slot)| {
                    Some(i) != surf.active.map(|(j, _)| j) && Arc::strong_count(&slot.lease) == 1
                });
            if !room || surf.requested_rev != 0 {
                return snapshot(surf, width, height, anchor);
            }
            let layer = &LAYERS[anchor as usize];
            if layer.revision.load(Ordering::Acquire) == surf.drawn_rev
                && !(anchor == AnchorSlot::Center && menu_ui::animation_active())
            {
                return snapshot(surf, width, height, anchor);
            }
            let Some((rev, payload)) = layer.payload.try_lock().ok().and_then(|g| g.clone()) else {
                return snapshot(surf, width, height, anchor);
            };
            // A resize away and back can request the same payload revision.
            // Give each in-progress raster a unique ticket, including motion ticks.
            let ticket = super::NEXT_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
            surf.requested_rev = ticket;
            drop(guard);
            let (pic, scale, content) = rasterize_payload(&payload, width, height);
            let align = u64::from(d3d12::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let row_pitch =
                (u64::from(pic.width) * surf_fmt.stride_bytes() as u64).next_multiple_of(align);
            let needed = row_pitch * u64::from(pic.height);
            let lock_surface = || {
                SURFACES[anchor as usize]
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
            };
            let mut guard = lock_surface();
            let surf = guard.as_mut().filter(|s| s.requested_rev == ticket)?;
            if let Some(slot_idx) = acquire_ring_slot(host, surf, needed) {
                let slot = &surf.ring[slot_idx];
                let _backing = slot.backing.clone();
                let mapped = slot.mapped;
                drop(guard);
                // SAFETY: requested_rev reserves this idle slot exclusively.
                // The COM reference pins its mapping even across a resize.
                unsafe { pack_rgb_surface(&pic, surf_fmt, mapped, row_pitch as usize) };
                let mut guard = lock_surface();
                let surf = guard.as_mut().filter(|s| s.requested_rev == ticket)?;
                surf.requested_rev = 0;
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
                surf.content = content;
                surf.margin_px = match anchor {
                    AnchorSlot::Center | AnchorSlot::CustomMod => 0,
                    _ => (CORNER_MARGIN * scale).round() as u32,
                };
                return snapshot(surf, width, height, anchor);
            }
            surf.requested_rev = 0;
            if matches!(content, Content::Menu) {
                // Retry even if the animation clock settled during allocation.
                surf.drawn_rev = 0;
            }
            return snapshot(surf, width, height, anchor);
        }

        snapshot(surf, width, height, anchor)
    }

    fn snapshot(
        surf: &AnchorSurface,
        width: u32,
        height: u32,
        anchor: AnchorSlot,
    ) -> Option<Prepared> {
        let (slot_idx, footprint) = surf.active?;
        let slot = &surf.ring[slot_idx];
        let sub = footprint.Footprint;
        let dest = surf.content.destination(
            anchor,
            [width, height],
            [sub.Width, sub.Height],
            surf.margin_px,
        )?;
        Some(Prepared {
            hold: OverlayHold {
                backing: slot.backing.clone(),
                _lease: Arc::clone(&slot.lease),
                pipeline: None,
            },
            footprint,
            anchor,
            content: surf.content,
            dest,
            scale: surf.ui_scale,
        })
    }

    fn emit_copy(
        frame: &Prepared,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        back: &d3d12::ID3D12Resource,
    ) {
        let (dst_x, dst_y) = (frame.dest.x as u32, frame.dest.y as u32);
        let src_loc = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed non-owning COM pointer for the CopyTextureRegion call.
            pResource: unsafe { std::mem::transmute_copy(&frame.hold.backing) },
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: frame.footprint,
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
