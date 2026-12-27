//! PegasusVI on-screen overlay compositor (`F1` Settings Menu, `F2` Perf HUD,
//! and top pipeline compilation bar).
//!
//! Renders anti-aliased TrueType UI panels into RGB surfaces and packs them into
//! the swap-chain back-buffer format on dedicated background worker threads
//! (`pegasus-overlay` for the F2 corner HUD, `pegasus-overlay-panel` for F1/F5
//! menus, progress bars, and toasts). Present only copies pre-packed DDR5 staging
//! buffers into the fenced D3D12 upload ring in one contiguous burst.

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

/// One color-coded stage readout inside the Extended HUD pipeline latency legend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageLegendItem {
    pub label: String,
    pub value: String,
    pub colour: [u8; 3],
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
    /// Compact 2x3 color-coded stage legend matching a stacked latency bar above it.
    StageLegend(Vec<StageLegendItem>),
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
    /// Incremented on every `clear_layer` so stale in-flight or ready worker outputs
    /// from a closed session are discarded and can never flash back onto screen.
    epoch: atomic::AtomicU64,
    payload: Mutex<Option<(u64, OverlayPayload)>>,
}

static LAYERS: [LayerSlot; 5] = [
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        epoch: atomic::AtomicU64::new(1),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        epoch: atomic::AtomicU64::new(1),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        epoch: atomic::AtomicU64::new(1),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        epoch: atomic::AtomicU64::new(1),
        payload: Mutex::new(None),
    },
    LayerSlot {
        visible: atomic::AtomicBool::new(false),
        revision: atomic::AtomicU64::new(0),
        epoch: atomic::AtomicU64::new(1),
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
/// Temporarily hides the F1 menu panel while the user holds Space to peek at live visuals.
static MENU_PEEKING: atomic::AtomicBool = atomic::AtomicBool::new(false);

/// Enables or disables `Hold Space to peek`, temporarily hiding the F1 Settings Menu
/// without closing it or discarding its state.
pub fn set_menu_peek(peeking: bool) {
    MENU_PEEKING.store(peeking, Ordering::Release);
}

/// Returns `true` while the user is holding Space to peek through the F1 Settings Menu.
#[inline]
pub fn is_menu_peeking() -> bool {
    MENU_PEEKING.load(Ordering::Acquire)
}
/// Default panel and performance HUD translucency (`50%`; `0%` = opaque, `70%` = max).
pub const DEFAULT_TRANSPARENCY: u8 = 50;

static MENU_TRANSPARENCY: atomic::AtomicU8 = atomic::AtomicU8::new(DEFAULT_TRANSPARENCY);
static HUD_TRANSPARENCY: atomic::AtomicU8 = atomic::AtomicU8::new(DEFAULT_TRANSPARENCY);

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
    let layer = &LAYERS[anchor as usize];
    layer.visible.store(false, Ordering::Release);
    layer.epoch.fetch_add(1, Ordering::AcqRel);
    if anchor == AnchorSlot::Center {
        MENU_PEEKING.store(false, Ordering::Release);
        menu_ui::set_live_menu_rect(None);
        menu_ui::reset_animation();
    } else if anchor == AnchorSlot::CustomMod {
        *LIVE_MOD_RECT.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
    uploader::discard_anchor(anchor);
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
        RowStyle::Divider => {
            if dense {
                8
            } else {
                10
            }
        }
        RowStyle::Pill(_) => HUD_PILL_H,
        RowStyle::Meter { thick, .. } if item.pieces.is_empty() => i32::from(*thick) + 8,
        RowStyle::StageLegend(items) => {
            if items.len() > 3 {
                28
            } else {
                15
            }
        }
        RowStyle::StripGraph { .. } => 32,
        RowStyle::Toast { .. } => 52,
        RowStyle::Body | RowStyle::Meter { .. } => {
            if dense {
                19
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
                    // Preserve subpixel nonzero segments without overflowing the track right edge.
                    let x1 = if span_len > 0 {
                        x_for(end_pos).max(x0 + 1).min(inner_l + inner_w)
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
            RowStyle::StageLegend(items) => {
                hud::stage_legend(&mut pic, row, items, s);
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

/// Packs an RGB `Bitmap` into a D3D12 upload or staging buffer row-by-row in `fmt`.
///
/// Reuses the last packed pixel across flat horizontal runs and maintains a small
/// stack-resident color cache for `Rgb10A2Pq` so repeated background, border, and
/// anti-aliased glyph tones skip redundant BT.2020/PQ math while staying bit-for-bit
/// identical to per-pixel conversion.
///
/// # Safety
/// `dst` must be valid for writes across `row_pitch * pic.height` bytes, and
/// `row_pitch >= pic.width * fmt.stride_bytes()`.
unsafe fn pack_rgb_surface(pic: &Bitmap, fmt: SurfaceFormat, dst: *mut u8, row_pitch: usize) {
    let w = pic.width as usize;
    let h = pic.height as usize;
    if w == 0 || h == 0 {
        return;
    }
    match fmt {
        SurfaceFormat::Rgba8Unorm => {
            let mut prev_rgb = pic.texels[0];
            let mut prev_packed = u32::from_le_bytes([prev_rgb[0], prev_rgb[1], prev_rgb[2], 0xFF]);
            for row_idx in 0..h {
                let src_row = &pic.texels[row_idx * w..(row_idx + 1) * w];
                // SAFETY: `row_idx < h` stays within caller-guaranteed `row_pitch * h` allocation.
                let dst_row = unsafe { dst.add(row_idx * row_pitch) };
                for (col, &rgb) in src_row.iter().enumerate() {
                    if rgb != prev_rgb {
                        prev_rgb = rgb;
                        prev_packed = u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 0xFF]);
                    }
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        dst_row
                            .add(col * 4)
                            .cast::<u32>()
                            .write_unaligned(prev_packed)
                    };
                }
            }
        }
        SurfaceFormat::Bgra8Unorm => {
            let mut prev_rgb = pic.texels[0];
            let mut prev_packed = u32::from_le_bytes([prev_rgb[2], prev_rgb[1], prev_rgb[0], 0xFF]);
            for row_idx in 0..h {
                let src_row = &pic.texels[row_idx * w..(row_idx + 1) * w];
                // SAFETY: `row_idx < h` stays within caller-guaranteed `row_pitch * h` allocation.
                let dst_row = unsafe { dst.add(row_idx * row_pitch) };
                for (col, &rgb) in src_row.iter().enumerate() {
                    if rgb != prev_rgb {
                        prev_rgb = rgb;
                        prev_packed = u32::from_le_bytes([rgb[2], rgb[1], rgb[0], 0xFF]);
                    }
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        dst_row
                            .add(col * 4)
                            .cast::<u32>()
                            .write_unaligned(prev_packed)
                    };
                }
            }
        }
        SurfaceFormat::Rgb10A2Unorm => {
            #[inline]
            fn pack_10([r, g, b]: [u8; 3]) -> u32 {
                (u32::from(r) * 1023 / 255)
                    | ((u32::from(g) * 1023 / 255) << 10)
                    | ((u32::from(b) * 1023 / 255) << 20)
                    | (0x3u32 << 30)
            }
            let mut prev_rgb = pic.texels[0];
            let mut prev_packed = pack_10(prev_rgb);
            for row_idx in 0..h {
                let src_row = &pic.texels[row_idx * w..(row_idx + 1) * w];
                // SAFETY: `row_idx < h` stays within caller-guaranteed `row_pitch * h` allocation.
                let dst_row = unsafe { dst.add(row_idx * row_pitch) };
                for (col, &rgb) in src_row.iter().enumerate() {
                    if rgb != prev_rgb {
                        prev_rgb = rgb;
                        prev_packed = pack_10(rgb);
                    }
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        dst_row
                            .add(col * 4)
                            .cast::<u32>()
                            .write_unaligned(prev_packed)
                    };
                }
            }
        }
        SurfaceFormat::Rgb10A2Pq(paper_white_bits) => {
            let packer = pq_packer(paper_white_bits);
            let mut cache_keys = [0u32; 256];
            let mut cache_vals = [0u32; 256];
            let mut prev_rgb = pic.texels[0];
            let mut prev_packed = packer.pack(prev_rgb);
            let first_key = u32::from(prev_rgb[0])
                | (u32::from(prev_rgb[1]) << 8)
                | (u32::from(prev_rgb[2]) << 16)
                | 0x0100_0000;
            let first_slot = (usize::from(prev_rgb[0]).wrapping_mul(31)
                ^ usize::from(prev_rgb[1]).wrapping_mul(17)
                ^ usize::from(prev_rgb[2]))
                & 0xFF;
            cache_keys[first_slot] = first_key;
            cache_vals[first_slot] = prev_packed;

            for row_idx in 0..h {
                let src_row = &pic.texels[row_idx * w..(row_idx + 1) * w];
                // SAFETY: `row_idx < h` stays within caller-guaranteed `row_pitch * h` allocation.
                let dst_row = unsafe { dst.add(row_idx * row_pitch) };
                for (col, &rgb) in src_row.iter().enumerate() {
                    if rgb != prev_rgb {
                        prev_rgb = rgb;
                        let key = u32::from(rgb[0])
                            | (u32::from(rgb[1]) << 8)
                            | (u32::from(rgb[2]) << 16)
                            | 0x0100_0000;
                        let slot = (usize::from(rgb[0]).wrapping_mul(31)
                            ^ usize::from(rgb[1]).wrapping_mul(17)
                            ^ usize::from(rgb[2]))
                            & 0xFF;
                        if cache_keys[slot] == key {
                            prev_packed = cache_vals[slot];
                        } else {
                            let packed = packer.pack(rgb);
                            cache_keys[slot] = key;
                            cache_vals[slot] = packed;
                            prev_packed = packed;
                        }
                    }
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        dst_row
                            .add(col * 4)
                            .cast::<u32>()
                            .write_unaligned(prev_packed)
                    };
                }
            }
        }
        SurfaceFormat::Rgba16Float => {
            let lut = srgb8_to_linear_f16_table();
            let alpha_one = f32_to_ieee_f16(1.0);
            let mut prev_rgb = pic.texels[0];
            let mut prev_half4 = [
                lut[usize::from(prev_rgb[0])],
                lut[usize::from(prev_rgb[1])],
                lut[usize::from(prev_rgb[2])],
                alpha_one,
            ];
            for row_idx in 0..h {
                let src_row = &pic.texels[row_idx * w..(row_idx + 1) * w];
                // SAFETY: `row_idx < h` stays within caller-guaranteed `row_pitch * h` allocation.
                let dst_row = unsafe { dst.add(row_idx * row_pitch) };
                for (col, &rgb) in src_row.iter().enumerate() {
                    if rgb != prev_rgb {
                        prev_rgb = rgb;
                        prev_half4 = [
                            lut[usize::from(rgb[0])],
                            lut[usize::from(rgb[1])],
                            lut[usize::from(rgb[2])],
                            alpha_one,
                        ];
                    }
                    // SAFETY: `col < w` stays within row stride.
                    unsafe {
                        dst_row
                            .add(col * 8)
                            .cast::<[u16; 4]>()
                            .write_unaligned(prev_half4);
                    }
                }
            }
        }
    }
}

/// Packs `pic` into a reusable cached DDR5 staging buffer (`row_pitch * pic.height` bytes).
fn pack_into_staging(pic: &Bitmap, fmt: SurfaceFormat, row_pitch: usize, staging: &mut Vec<u8>) {
    let total = row_pitch * pic.height as usize;
    if staging.len() < total {
        staging.resize(total, 0);
    } else {
        staging.truncate(total);
    }
    if total == 0 {
        return;
    }
    // SAFETY: `staging` holds exactly `row_pitch * pic.height` writable bytes.
    unsafe { pack_rgb_surface(pic, fmt, staging.as_mut_ptr(), row_pitch) };
}

/// Copies a pre-packed DDR5 staging buffer into mapped write-combined upload memory in one burst.
///
/// # Safety
/// `dst_wc` must be valid for writes across `src.len()` non-overlapping bytes.
#[inline]
unsafe fn copy_packed_to_upload(src: &[u8], dst_wc: *mut u8) {
    if src.is_empty() {
        return;
    }
    // SAFETY: caller guarantees `dst_wc` has at least `src.len()` non-overlapping writable bytes.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_wc, src.len()) };
}

pub(crate) use uploader::record_overlays as record;

mod uploader {
    #[cfg(test)]
    mod compositor_tests;

    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12 as d3d12;
    use windows::Win32::Graphics::Dxgi::Common as dxgi;

    #[cfg(test)]
    use super::pack_rgb_surface;
    use super::placement::{self, Content, clear_panels};
    use super::{
        ALL_ANCHORS, AnchorSlot, Bitmap, LAYERS, MenuScreenRect, OverlayPayload, Rect,
        SurfaceFormat, blend, copy_packed_to_upload, menu_ui, pack_into_staging,
        panel_logical_size, raster_panel,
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
    // All rasterization and pixel packing runs off the Present thread into cached
    // DDR5 staging buffers; Present copies ready staging buffers into an idle ring
    // slot while holding the surface mutex.
    unsafe impl Send for RingBuffer {}

    struct AnchorSurface {
        target_key: (u32, u32, i32, u32),
        epoch: u64,
        ring: Vec<RingBuffer>,
        active: Option<(usize, d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        drawn_rev: u64,
        drawn_job_id: u64,
        requested_rev: u64,
        requested_job_id: u64,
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
    static NEXT_PANEL_JOB_ID: AtomicU64 = AtomicU64::new(0);
    static HUD_WORKER: OnceLock<Arc<HudWorkerState>> = OnceLock::new();
    static PANEL_WORKER: OnceLock<Arc<PanelWorkerState>> = OnceLock::new();

    struct HudRasterJob {
        rev: u64,
        epoch: u64,
        width: u32,
        height: u32,
        dxgi_fmt: dxgi::DXGI_FORMAT,
        surf_fmt: SurfaceFormat,
        payload: OverlayPayload,
    }

    struct HudPackedFrame {
        rev: u64,
        epoch: u64,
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
        HUD_WORKER.get_or_init(|| {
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
            let current_epoch = || {
                LAYERS[AnchorSlot::TopLeft as usize]
                    .epoch
                    .load(Ordering::Acquire)
            };
            if current_epoch() != job.epoch {
                continue;
            }
            let (pic, ui_scale, _) = rasterize_payload(&job.payload, job.width, job.height);
            if current_epoch() != job.epoch {
                continue;
            }
            let align = u64::from(d3d12::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let pitch =
                (u64::from(pic.width) * job.surf_fmt.stride_bytes() as u64).next_multiple_of(align);
            if let Ok(mut rec) = state.recycle.try_lock()
                && let Some(buf) = rec.take()
            {
                scratch = buf;
            }
            pack_into_staging(&pic, job.surf_fmt, pitch as usize, &mut scratch);
            if current_epoch() != job.epoch {
                continue;
            }
            let packed = HudPackedFrame {
                rev: job.rev,
                epoch: job.epoch,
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
            let prev = {
                let mut ready = state.ready.lock().unwrap_or_else(|p| p.into_inner());
                if current_epoch() != job.epoch {
                    Some(packed)
                } else {
                    ready.replace(packed)
                }
            };
            if let Some(old) = prev {
                scratch = old.staging;
            }
        }
    }

    enum EpochSource {
        Global,
        #[cfg(test)]
        Custom(Arc<[AtomicU64; 5]>),
    }

    enum MotionSource {
        Global,
        #[cfg(test)]
        Custom(Arc<menu_ui::LiveMotion>),
    }

    pub(super) struct PanelRasterJob {
        pub(super) anchor: AnchorSlot,
        pub(super) job_id: u64,
        pub(super) rev: u64,
        pub(super) epoch: u64,
        pub(super) width: u32,
        pub(super) height: u32,
        pub(super) dxgi_fmt: dxgi::DXGI_FORMAT,
        pub(super) surf_fmt: SurfaceFormat,
        pub(super) payload: OverlayPayload,
    }

    pub(super) struct PanelPackedFrame {
        pub(super) job_id: u64,
        pub(super) rev: u64,
        pub(super) epoch: u64,
        pub(super) target_key: (u32, u32, i32, u32),
        pub(super) pic_w: u32,
        pub(super) pic_h: u32,
        pub(super) row_pitch: u64,
        pub(super) ui_scale: f32,
        pub(super) margin_px: u32,
        pub(super) content: Content,
        pub(super) staging: Vec<u8>,
    }

    pub(super) struct PanelWorkerState {
        pending: Mutex<[Option<PanelRasterJob>; 5]>,
        signal: Condvar,
        ready: Mutex<[Option<PanelPackedFrame>; 5]>,
        recycle: Mutex<[Option<Vec<u8>>; 5]>,
        completed_job: [AtomicU64; 5],
        shutdown: AtomicBool,
        epochs: EpochSource,
        motion: MotionSource,
    }

    impl PanelWorkerState {
        fn new(epochs: EpochSource, motion: MotionSource) -> Arc<Self> {
            Arc::new(Self {
                pending: Mutex::new([const { None }; 5]),
                signal: Condvar::new(),
                ready: Mutex::new([const { None }; 5]),
                recycle: Mutex::new([const { None }; 5]),
                completed_job: [const { AtomicU64::new(0) }; 5],
                shutdown: AtomicBool::new(false),
                epochs,
                motion,
            })
        }

        #[inline]
        fn current_epoch(&self, anchor: AnchorSlot) -> u64 {
            match &self.epochs {
                EpochSource::Global => LAYERS[anchor as usize].epoch.load(Ordering::Acquire),
                #[cfg(test)]
                EpochSource::Custom(arr) => arr[anchor as usize].load(Ordering::Acquire),
            }
        }

        #[inline]
        fn sample_menu_motion(
            &self,
            view: &super::MenuView,
            is_current: impl FnOnce() -> bool,
        ) -> Option<(menu_ui::MotionFrame, bool)> {
            match &self.motion {
                MotionSource::Global => menu_ui::LIVE_MOTION.sample_if(view, is_current),
                #[cfg(test)]
                MotionSource::Custom(m) => m.sample_if(view, is_current),
            }
        }

        #[inline]
        fn animation_active(&self) -> bool {
            match &self.motion {
                MotionSource::Global => menu_ui::animation_active(),
                #[cfg(test)]
                MotionSource::Custom(m) => m.active(),
            }
        }

        #[inline]
        fn mark_completed(&self, anchor_idx: usize, job_id: u64) {
            self.completed_job[anchor_idx].fetch_max(job_id, Ordering::Release);
        }

        #[inline]
        pub(super) fn completed_job_id(&self, anchor: AnchorSlot) -> u64 {
            self.completed_job[anchor as usize].load(Ordering::Acquire)
        }

        pub(super) fn enqueue(&self, job: PanelRasterJob) {
            let idx = job.anchor as usize;
            let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            guard[idx] = Some(job);
            self.signal.notify_one();
        }

        pub(super) fn take_ready(&self, anchor: AnchorSlot) -> Option<PanelPackedFrame> {
            self.ready.lock().unwrap_or_else(|p| p.into_inner())[anchor as usize].take()
        }

        pub(super) fn recycle_staging(&self, anchor: AnchorSlot, staging: Vec<u8>) {
            if let Ok(mut rec) = self.recycle.try_lock() {
                rec[anchor as usize] = Some(staging);
            }
        }

        fn restore_ready_or_recycle(&self, anchor: AnchorSlot, enc: PanelPackedFrame) {
            let idx = anchor as usize;
            let mut ready = self.ready.lock().unwrap_or_else(|p| p.into_inner());
            if ready[idx].is_none() && self.current_epoch(anchor) == enc.epoch {
                ready[idx] = Some(enc);
            } else {
                drop(ready);
                self.recycle_staging(anchor, enc.staging);
            }
        }

        pub(super) fn discard(&self, anchor: AnchorSlot) {
            let idx = anchor as usize;
            let cancelled = {
                let mut pend = self.pending.lock().unwrap_or_else(|p| p.into_inner());
                pend[idx].take()
            };
            if let Some(job) = cancelled {
                self.mark_completed(idx, job.job_id);
            }
            let dropped = {
                let mut ready = self.ready.lock().unwrap_or_else(|p| p.into_inner());
                ready[idx].take()
            };
            if let Some(old) = dropped {
                self.recycle_staging(anchor, old.staging);
            }
        }

        #[inline]
        pub(super) fn should_accept_frame(
            enc: &PanelPackedFrame,
            current_epoch: u64,
            target_key: (u32, u32, i32, u32),
            drawn_job_id: u64,
        ) -> bool {
            enc.epoch == current_epoch && enc.target_key == target_key && enc.job_id > drawn_job_id
        }

        #[inline]
        pub(super) fn is_in_flight(
            &self,
            anchor: AnchorSlot,
            requested_job_id: u64,
            drawn_job_id: u64,
        ) -> bool {
            requested_job_id > drawn_job_id && self.completed_job_id(anchor) < requested_job_id
        }

        #[inline]
        pub(super) fn should_dispatch(
            &self,
            anchor: AnchorSlot,
            latest_rev: u64,
            requested_rev: u64,
            requested_job_id: u64,
            drawn_job_id: u64,
        ) -> bool {
            if latest_rev == 0 {
                return false;
            }
            if latest_rev != requested_rev {
                return true;
            }
            anchor == AnchorSlot::Center
                && !self.is_in_flight(anchor, requested_job_id, drawn_job_id)
                && self.animation_active()
        }

        #[cfg(test)]
        pub(super) fn spawn_for_test(
            epochs: Arc<[AtomicU64; 5]>,
            motion: Arc<menu_ui::LiveMotion>,
        ) -> (Arc<Self>, std::thread::JoinHandle<()>) {
            let shared = Self::new(EpochSource::Custom(epochs), MotionSource::Custom(motion));
            let bg = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name("pegasus-overlay-panel-test".into())
                .spawn(move || panel_worker_loop(bg))
                .expect("spawn test panel worker");
            (shared, handle)
        }

        #[cfg(test)]
        pub(super) fn stop(&self) {
            let _guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            self.shutdown.store(true, Ordering::Release);
            self.signal.notify_one();
        }
    }

    fn panel_worker() -> &'static Arc<PanelWorkerState> {
        PANEL_WORKER.get_or_init(|| {
            let shared = PanelWorkerState::new(EpochSource::Global, MotionSource::Global);
            let bg = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name("pegasus-overlay-panel".into())
                .spawn(move || panel_worker_loop(bg));
            shared
        })
    }

    pub(super) fn discard_anchor(anchor: AnchorSlot) {
        if anchor == AnchorSlot::TopLeft {
            if let Some(worker) = HUD_WORKER.get() {
                {
                    let mut pend = worker.pending.lock().unwrap_or_else(|p| p.into_inner());
                    *pend = None;
                }
                let dropped = {
                    let mut ready = worker.ready.lock().unwrap_or_else(|p| p.into_inner());
                    ready.take()
                };
                if let Some(old) = dropped
                    && let Ok(mut rec) = worker.recycle.try_lock()
                {
                    *rec = Some(old.staging);
                }
            }
        } else if let Some(worker) = PANEL_WORKER.get() {
            worker.discard(anchor);
        }
    }

    enum RasterPixels {
        MenuScratch,
        Owned(Bitmap),
        Shared(Arc<Bitmap>),
    }

    fn rasterize_panel_job(
        state: &PanelWorkerState,
        job: &PanelRasterJob,
        menu_texels: &mut Vec<[u8; 3]>,
    ) -> Option<(u32, u32, f32, Content, RasterPixels)> {
        match &job.payload {
            OverlayPayload::Menu(view) => {
                let (frame, _) = state
                    .sample_menu_motion(view, || state.current_epoch(job.anchor) == job.epoch)?;
                let s = menu_ui::menu_scale(job.width, job.height);
                let (w, h) = menu_ui::render_menu_frame_into(view, s, frame, menu_texels);
                Some((w, h, s, Content::Menu, RasterPixels::MenuScratch))
            }
            OverlayPayload::Card(panel) => {
                let (pic, s) = rasterize_card(
                    panel,
                    compute_hud_scale(job.height),
                    [job.width, job.height],
                );
                let (w, h) = (pic.width, pic.height);
                Some((w, h, s, Content::Card, RasterPixels::Owned(pic)))
            }
            OverlayPayload::RawBitmap {
                picture,
                pos_mode,
                offset_x,
                offset_y,
            } => Some((
                picture.width,
                picture.height,
                1.0,
                Content::Bitmap(*pos_mode, *offset_x, *offset_y),
                RasterPixels::Shared(Arc::clone(picture)),
            )),
        }
    }

    fn panel_worker_loop(state: Arc<PanelWorkerState>) {
        let mut scratches: [Vec<u8>; 5] = std::array::from_fn(|_| Vec::new());
        let mut menu_texels: Vec<[u8; 3]> = Vec::new();
        let mut next_idx: usize = 0;

        loop {
            let job = {
                let mut guard = state.pending.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    let mut picked = None;
                    for offset in 0..5 {
                        let idx = (next_idx + offset) % 5;
                        if let Some(j) = guard[idx].take() {
                            next_idx = (idx + 1) % 5;
                            picked = Some(j);
                            break;
                        }
                    }
                    if let Some(j) = picked {
                        break j;
                    }
                    if state.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    guard = state.signal.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
            };

            let anchor_idx = job.anchor as usize;
            if state.current_epoch(job.anchor) != job.epoch {
                state.mark_completed(anchor_idx, job.job_id);
                continue;
            }

            let raster_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rasterize_panel_job(&state, &job, &mut menu_texels)
            }));
            let Some((pic_w, pic_h, ui_scale, content, pixels)) = raster_result.ok().flatten()
            else {
                state.mark_completed(anchor_idx, job.job_id);
                continue;
            };

            if state.current_epoch(job.anchor) != job.epoch {
                state.mark_completed(anchor_idx, job.job_id);
                continue;
            }

            let align = u64::from(d3d12::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let pitch =
                (u64::from(pic_w) * job.surf_fmt.stride_bytes() as u64).next_multiple_of(align);
            let scratch = &mut scratches[anchor_idx];
            if let Ok(mut rec) = state.recycle.try_lock()
                && let Some(buf) = rec[anchor_idx].take()
            {
                *scratch = buf;
            }
            match pixels {
                RasterPixels::MenuScratch => {
                    let bmp = Bitmap {
                        width: pic_w,
                        height: pic_h,
                        texels: std::mem::take(&mut menu_texels),
                    };
                    pack_into_staging(&bmp, job.surf_fmt, pitch as usize, scratch);
                    menu_texels = bmp.texels;
                }
                RasterPixels::Owned(bmp) => {
                    pack_into_staging(&bmp, job.surf_fmt, pitch as usize, scratch);
                }
                RasterPixels::Shared(bmp) => {
                    pack_into_staging(&bmp, job.surf_fmt, pitch as usize, scratch);
                }
            }

            if state.current_epoch(job.anchor) != job.epoch {
                state.mark_completed(anchor_idx, job.job_id);
                continue;
            }

            let margin_px = match job.anchor {
                AnchorSlot::Center | AnchorSlot::CustomMod => 0,
                _ => (CORNER_MARGIN * ui_scale).round() as u32,
            };
            let packed = PanelPackedFrame {
                job_id: job.job_id,
                rev: job.rev,
                epoch: job.epoch,
                target_key: (
                    job.width,
                    job.height,
                    job.dxgi_fmt.0,
                    job.surf_fmt.encoding_tag(),
                ),
                pic_w,
                pic_h,
                row_pitch: pitch,
                ui_scale,
                margin_px,
                content,
                staging: std::mem::take(scratch),
            };
            let prev = {
                let mut ready = state.ready.lock().unwrap_or_else(|p| p.into_inner());
                if state.current_epoch(job.anchor) != job.epoch {
                    Some(packed)
                } else {
                    ready[anchor_idx].replace(packed)
                }
            };
            if let Some(old) = prev {
                *scratch = old.staging;
            }
            state.mark_completed(anchor_idx, job.job_id);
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
        let _inq_hud = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::HudOverlay,
            "overlay::record_overlays",
            (u64::from(width) << 16) | u64::from(height),
        );
        let output = [width, height];
        let Some(fmt) = surface_format_for(dxgi_fmt) else {
            update_hitboxes(output, None, None);
            return None;
        };
        let prepare = |anchor: AnchorSlot, budget| {
            if !LAYERS[anchor as usize].visible.load(Ordering::Acquire) {
                return None;
            }
            if anchor == AnchorSlot::Center && super::is_menu_peeking() {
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
        let current_epoch = LAYERS[anchor as usize].epoch.load(Ordering::Acquire);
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
        if let Some(s) = guard.as_mut()
            && s.epoch != current_epoch
        {
            s.epoch = current_epoch;
            s.active = None;
            s.drawn_rev = 0;
            s.drawn_job_id = 0;
            s.requested_rev = 0;
            s.requested_job_id = 0;
        }
        let surf = guard.get_or_insert_with(|| AnchorSurface {
            target_key,
            epoch: current_epoch,
            ring: Vec::new(),
            active: None,
            drawn_rev: 0,
            drawn_job_id: 0,
            requested_rev: 0,
            requested_job_id: 0,
            margin_px: 0,
            ui_scale: 1.0,
            content: Content::Card,
        });

        if anchor == AnchorSlot::TopLeft {
            let worker = hud_worker();
            if let Ok(mut ready) = worker.ready.try_lock()
                && let Some(enc) = ready.take()
            {
                if enc.epoch == current_epoch
                    && enc.target_key == target_key
                    && enc.rev > surf.drawn_rev
                {
                    let needed = enc.staging.len() as u64;
                    if let Some(slot_idx) = acquire_ring_slot(host, surf, needed) {
                        // SAFETY: idle slot with `capacity >= needed`.
                        unsafe { copy_packed_to_upload(&enc.staging, surf.ring[slot_idx].mapped) };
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
                        epoch: current_epoch,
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
            let worker = panel_worker();
            if let Some(enc) = worker.take_ready(anchor) {
                if PanelWorkerState::should_accept_frame(
                    &enc,
                    current_epoch,
                    target_key,
                    surf.drawn_job_id,
                ) {
                    let needed = enc.staging.len() as u64;
                    if let Some(slot_idx) = acquire_ring_slot(host, surf, needed) {
                        // SAFETY: idle unleased ring slot with `capacity >= needed`.
                        unsafe { copy_packed_to_upload(&enc.staging, surf.ring[slot_idx].mapped) };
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
                        surf.drawn_job_id = enc.job_id;
                        surf.ui_scale = enc.ui_scale;
                        surf.content = enc.content;
                        surf.margin_px = enc.margin_px;
                        worker.recycle_staging(anchor, enc.staging);
                    } else {
                        worker.restore_ready_or_recycle(anchor, enc);
                        return snapshot(surf, width, height, anchor);
                    }
                } else {
                    worker.recycle_staging(anchor, enc.staging);
                }
            }

            let layer = &LAYERS[anchor as usize];
            let latest = layer.revision.load(Ordering::Acquire);
            if worker.should_dispatch(
                anchor,
                latest,
                surf.requested_rev,
                surf.requested_job_id,
                surf.drawn_job_id,
            ) && let Some((rev, payload)) = layer.payload.try_lock().ok().and_then(|g| g.clone())
            {
                let job_id = NEXT_PANEL_JOB_ID.fetch_add(1, Ordering::Relaxed) + 1;
                surf.requested_rev = rev;
                surf.requested_job_id = job_id;
                worker.enqueue(PanelRasterJob {
                    anchor,
                    job_id,
                    rev,
                    epoch: current_epoch,
                    width,
                    height,
                    dxgi_fmt,
                    surf_fmt,
                    payload,
                });
            }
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

    fn realistic_4k_menu_view(hovered_slot: usize) -> super::MenuView {
        use super::{BadgeKind, ControlKind, MenuRowView, MenuView};
        let specs = [
            (
                "Upscaler Mode",
                BadgeKind::Restart,
                "RESTART",
                ControlKind::Dropdown {
                    value: "DLSS Quality".into(),
                    open: false,
                },
            ),
            (
                "Frame Generation",
                BadgeKind::Restart,
                "RESTART",
                ControlKind::Dropdown {
                    value: "2x DLSS".into(),
                    open: false,
                },
            ),
            (
                "Full-Rate RT Shadows",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Toggle {
                    on: true,
                    label: "ON".into(),
                },
            ),
            (
                "Ray-Traced Reflections",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Dropdown {
                    value: "High".into(),
                    open: false,
                },
            ),
            (
                "Menu Transparency",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Dropdown {
                    value: "40%".into(),
                    open: false,
                },
            ),
            (
                "HUD Transparency",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Dropdown {
                    value: "30%".into(),
                    open: false,
                },
            ),
            (
                "Anisotropic Filtering",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Dropdown {
                    value: "16x".into(),
                    open: false,
                },
            ),
            (
                "HDR UI Paper White",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Dropdown {
                    value: "200 nits".into(),
                    open: false,
                },
            ),
            (
                "Performance Overlay",
                BadgeKind::Live,
                "INSTANT",
                ControlKind::Toggle {
                    on: true,
                    label: "ON".into(),
                },
            ),
        ];
        let rows = specs
            .into_iter()
            .enumerate()
            .map(|(i, (label, badge, badge_text, control))| MenuRowView {
                label: label.into(),
                badge,
                badge_text: badge_text.into(),
                control,
                focused: i == hovered_slot,
                hovered: i == hovered_slot,
            })
            .collect();
        MenuView {
            title: "PegasusVI".into(),
            subtitle: "PegasusVI Settings".into(),
            version_badge: "v3.0-dev".into(),
            tabs: vec![
                "Display".into(),
                "Overlay".into(),
                "Graphics".into(),
                "Advanced".into(),
                "Controls".into(),
            ],
            active_tab: 2,
            hovered_tab: None,
            view_mode_label: "Advanced".into(),
            view_mode_simple: false,
            view_mode_hovered: false,
            close_hovered: false,
            rows,
            scroll_offset: 0,
            total_rows: 14,
            dropdown: None,
            restart_banner: None,
            footer_description: "Renders ray-traced shadows at full internal resolution instead of half-rate checkerboard for crisp contact edges.".into(),
            footer_effect: "Applies immediately in live gameplay".into(),
            footer_effect_is_live: true,
            footer_status: Some("All changes saved to settings.ini".into()),
            footer_status_amber: false,
            footer_hint: "Arrows / Wheel Navigate   Enter Toggle   Esc Close".into(),
            reset_label: "Reset Tab".into(),
            export_label: "Export Preset".into(),
            restart_label: "Save & Restart".into(),
            exit_label: "Exit Game [F4]".into(),
            close_label: "Close [F1]".into(),
            reset_hovered: false,
            export_hovered: false,
            restart_hovered: false,
            exit_hovered: false,
            footer_close_hovered: false,
            restart_needed: false,
        }
    }

    #[test]
    fn microbench_4k_menu_raster_and_pq_pack() {
        let scale = super::menu_scale(3840, 2160);
        let v0 = realistic_4k_menu_view(2);
        let v1 = realistic_4k_menu_view(3);
        let fmt = SurfaceFormat::Rgb10A2Pq(200.0f32.to_bits());

        // Warm font & crest caches with an isolated LiveMotion so parallel tests never race.
        let motion = super::menu_ui::LiveMotion::new();
        let (warm_frame, _) = motion.sample_if(&v0, || true).expect("sample_if");
        let mut scratch_texels = Vec::new();
        let (warm_w, warm_h) =
            super::menu_ui::render_menu_frame_into(&v0, scale, warm_frame, &mut scratch_texels);
        assert_eq!((warm_w, warm_h), (1056, 2160));
        let pitch = (warm_w as usize * fmt.stride_bytes()).next_multiple_of(256);
        let total = pitch * warm_h as usize;
        let mut packed = vec![0u8; total];
        let mut upload_sim = vec![0u8; total];

        // Trigger live hover transition so animation_active() is true.
        let _ = motion.sample_if(&v1, || true);
        let iters = if cfg!(debug_assertions) { 2u32 } else { 20u32 };

        let t_raster = std::time::Instant::now();
        let mut last_w = warm_w;
        let mut last_h = warm_h;
        for i in 0..iters {
            let v = if i % 2 == 0 { &v0 } else { &v1 };
            let (frame, _) = motion.sample_if(v, || true).expect("sample_if");
            (last_w, last_h) =
                super::menu_ui::render_menu_frame_into(v, scale, frame, &mut scratch_texels);
        }
        let raster_ms = t_raster.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        let last_pic = Bitmap {
            width: last_w,
            height: last_h,
            texels: scratch_texels,
        };

        let mut naive_packed = vec![0u8; total];
        let t_naive = std::time::Instant::now();
        for _ in 0..iters {
            // SAFETY: `naive_packed` has `pitch * height` bytes.
            unsafe { pack_rgb_surface_naive_ref(&last_pic, fmt, naive_packed.as_mut_ptr(), pitch) };
        }
        let naive_pack_ms = t_naive.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        let t_pack = std::time::Instant::now();
        for _ in 0..iters {
            super::pack_into_staging(&last_pic, fmt, pitch, &mut packed);
        }
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        assert_eq!(packed, naive_packed, "4K PQ packed bytes must be bit-exact");

        let t_copy = std::time::Instant::now();
        for _ in 0..iters {
            // SAFETY: distinct allocations of length `total`.
            unsafe {
                super::copy_packed_to_upload(&packed, upload_sim.as_mut_ptr());
            }
        }
        let copy_ms = t_copy.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        let checksum: u64 = upload_sim.iter().step_by(4096).map(|&b| u64::from(b)).sum();

        eprintln!(
            "[BENCH 4K Rgb10A2Pq 1056x2160] raster={raster_ms:.3} ms, pack_naive={naive_pack_ms:.3} ms -> pack_fast={pack_ms:.3} ms, worker_total={:.3} ms, present_copy={copy_ms:.3} ms (bytes={total}, chk={checksum})",
            raster_ms + pack_ms
        );
    }

    /// Naive per-pixel reference implementation matching the pre-Pass-24.4A packer.
    unsafe fn pack_rgb_surface_naive_ref(
        pic: &Bitmap,
        fmt: SurfaceFormat,
        dst: *mut u8,
        row_pitch: usize,
    ) {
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
                            std::ptr::write_unaligned(dst_row.add(col * 4).cast(), [r, g, b, 0xFF]);
                        }
                    }
                }
                SurfaceFormat::Bgra8Unorm => {
                    for (col, &[r, g, b]) in src_row.iter().enumerate() {
                        // SAFETY: `col < w` stays within row stride.
                        unsafe {
                            std::ptr::write_unaligned(dst_row.add(col * 4).cast(), [b, g, r, 0xFF]);
                        }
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
                    let packer = super::pq_packer(paper_white_bits);
                    for (col, &rgb) in src_row.iter().enumerate() {
                        let packed = packer.pack(rgb);
                        // SAFETY: `col < w` stays within row stride.
                        unsafe { dst_row.add(col * 4).cast::<u32>().write_unaligned(packed) };
                    }
                }
                SurfaceFormat::Rgba16Float => {
                    let lut = super::srgb8_to_linear_f16_table();
                    let alpha_one = super::f32_to_ieee_f16(1.0);
                    for (col, &[r, g, b]) in src_row.iter().enumerate() {
                        let half4 = [
                            lut[usize::from(r)],
                            lut[usize::from(g)],
                            lut[usize::from(b)],
                            alpha_one,
                        ];
                        // SAFETY: `col < w` stays within row stride.
                        unsafe {
                            dst_row
                                .add(col * 8)
                                .cast::<[u16; 4]>()
                                .write_unaligned(half4);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pack_rgb_surface_matches_naive_reference_bit_exact_all_formats() {
        // Synthetic surface with flat runs, smooth gradients, repeating alternating pairs,
        // and deliberate color-cache hash collisions.
        let (sw, sh) = (97u32, 33u32);
        let mut texels = Vec::with_capacity((sw * sh) as usize);
        for y in 0..sh {
            for x in 0..sw {
                let px = match y % 5 {
                    0 => [14, 16, 20], // flat background run
                    1 => [
                        (x * 7 % 256) as u8,
                        (y * 13 % 256) as u8,
                        ((x + y) * 5 % 256) as u8,
                    ], // gradient
                    2 => {
                        if x % 3 == 0 {
                            [229, 184, 105]
                        } else if x % 3 == 1 {
                            [14, 16, 20]
                        } else {
                            [242, 244, 248]
                        }
                    }
                    3 => {
                        // Force collisions on `((r*31) ^ (g*17) ^ b) & 0xFF`.
                        let base = (x % 4) as u8;
                        [base, base.wrapping_mul(3), (x as u8).wrapping_mul(31)]
                    }
                    _ => [
                        if x < 16 {
                            0
                        } else if x > 80 {
                            255
                        } else {
                            (x * 3) as u8
                        },
                        if y < 16 { 0 } else { 255 },
                        ((x ^ y) * 9 % 256) as u8,
                    ],
                };
                texels.push(px);
            }
        }
        let synth = Bitmap {
            width: sw,
            height: sh,
            texels,
        };
        let real_menu = super::menu_ui::raster_menu(&realistic_4k_menu_view(2), 1.0);
        let single = Bitmap {
            width: 1,
            height: 1,
            texels: vec![[123, 45, 210]],
        };

        let formats = [
            SurfaceFormat::Rgba8Unorm,
            SurfaceFormat::Bgra8Unorm,
            SurfaceFormat::Rgb10A2Unorm,
            SurfaceFormat::Rgb10A2Pq(100.0f32.to_bits()),
            SurfaceFormat::Rgb10A2Pq(200.0f32.to_bits()),
            SurfaceFormat::Rgb10A2Pq(400.0f32.to_bits()),
            SurfaceFormat::Rgba16Float,
        ];

        for (label, bmp) in [("synth", &synth), ("menu_1x", &real_menu), ("1x1", &single)] {
            for fmt in formats {
                let pitch = (bmp.width as usize * fmt.stride_bytes()).next_multiple_of(256);
                let total = pitch * bmp.height as usize;
                let mut ref_buf = vec![0xA5u8; total];
                let mut fast_buf = vec![0xA5u8; total];
                // SAFETY: both buffers hold `pitch * bmp.height` bytes.
                unsafe {
                    pack_rgb_surface_naive_ref(bmp, fmt, ref_buf.as_mut_ptr(), pitch);
                    pack_rgb_surface(bmp, fmt, fast_buf.as_mut_ptr(), pitch);
                }
                assert_eq!(
                    fast_buf, ref_buf,
                    "bit-exact mismatch on {label} for {fmt:?}"
                );
            }
        }
    }

    fn wait_completed(
        worker: &super::uploader::PanelWorkerState,
        anchor: super::AnchorSlot,
        target: u64,
    ) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while worker.completed_job_id(anchor) < target {
            assert!(
                std::time::Instant::now() < deadline,
                "panel worker timeout waiting for job {target} on {anchor:?}"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn panel_worker_discards_stale_close_outputs_for_center_and_custom_mod() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows::Win32::Graphics::Dxgi::Common as dxgi;

        let epochs = Arc::new([const { AtomicU64::new(1) }; 5]);
        let motion = Arc::new(super::menu_ui::LiveMotion::new());
        let (worker, handle) = super::uploader::PanelWorkerState::spawn_for_test(
            Arc::clone(&epochs),
            Arc::clone(&motion),
        );

        // 1. Center (F1): finish job at epoch 1, then close (epoch -> 2 + discard + reset).
        let view = Arc::new(realistic_4k_menu_view(1));
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::Center,
            job_id: 1,
            rev: 1,
            epoch: 1,
            width: 1920,
            height: 1080,
            dxgi_fmt: dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            surf_fmt: SurfaceFormat::Rgb10A2Pq(200.0f32.to_bits()),
            payload: super::OverlayPayload::Menu(Arc::clone(&view)),
        });
        wait_completed(&worker, super::AnchorSlot::Center, 1);

        // Close before Present drains: epoch bumps, motion resets, ready slot discarded.
        epochs[super::AnchorSlot::Center as usize].fetch_add(1, Ordering::AcqRel);
        motion.reset();
        worker.discard(super::AnchorSlot::Center);
        assert!(
            worker.take_ready(super::AnchorSlot::Center).is_none(),
            "closed Center ready output must be dropped"
        );

        // A stale job enqueued with epoch 1 while epoch is already 2 must be discarded
        // without repopulating ready or LiveMotion.
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::Center,
            job_id: 2,
            rev: 1,
            epoch: 1,
            width: 1920,
            height: 1080,
            dxgi_fmt: dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            surf_fmt: SurfaceFormat::Rgb10A2Pq(200.0f32.to_bits()),
            payload: super::OverlayPayload::Menu(Arc::clone(&view)),
        });
        wait_completed(&worker, super::AnchorSlot::Center, 2);
        assert!(worker.take_ready(super::AnchorSlot::Center).is_none());
        assert!(!motion.active());

        // 2. CustomMod (F5): stale close while epoch advances discards output; reopened epoch 2 succeeds.
        let bmp = Arc::new(Bitmap {
            width: 256,
            height: 256,
            texels: vec![[40, 50, 60]; 256 * 256],
        });
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::CustomMod,
            job_id: 3,
            rev: 10,
            epoch: 1,
            width: 1920,
            height: 1080,
            dxgi_fmt: dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            surf_fmt: SurfaceFormat::Rgba8Unorm,
            payload: super::OverlayPayload::RawBitmap {
                picture: Arc::clone(&bmp),
                pos_mode: 4,
                offset_x: 0,
                offset_y: 0,
            },
        });
        epochs[super::AnchorSlot::CustomMod as usize].fetch_add(1, Ordering::AcqRel);
        worker.discard(super::AnchorSlot::CustomMod);
        wait_completed(&worker, super::AnchorSlot::CustomMod, 3);
        if let Some(stale) = worker.take_ready(super::AnchorSlot::CustomMod) {
            assert!(!super::uploader::PanelWorkerState::should_accept_frame(
                &stale,
                2,
                (1920, 1080, dxgi::DXGI_FORMAT_R8G8B8A8_UNORM.0, 0),
                0,
            ));
        }

        // Reopen at epoch 2 -> frame is delivered and accepted.
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::CustomMod,
            job_id: 4,
            rev: 11,
            epoch: 2,
            width: 1920,
            height: 1080,
            dxgi_fmt: dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            surf_fmt: SurfaceFormat::Rgba8Unorm,
            payload: super::OverlayPayload::RawBitmap {
                picture: bmp,
                pos_mode: 4,
                offset_x: 0,
                offset_y: 0,
            },
        });
        wait_completed(&worker, super::AnchorSlot::CustomMod, 4);
        let ready = worker
            .take_ready(super::AnchorSlot::CustomMod)
            .expect("reopened CustomMod frame must be ready");
        assert!(super::uploader::PanelWorkerState::should_accept_frame(
            &ready,
            2,
            (1920, 1080, dxgi::DXGI_FORMAT_R8G8B8A8_UNORM.0, 0),
            0,
        ));
        assert_eq!((ready.pic_w, ready.pic_h, ready.rev), (256, 256, 11));

        worker.stop();
        handle.join().unwrap();
    }

    #[test]
    fn panel_worker_discards_resize_and_format_mismatch_frames() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicU64;
        use windows::Win32::Graphics::Dxgi::Common as dxgi;

        let epochs = Arc::new([const { AtomicU64::new(1) }; 5]);
        let motion = Arc::new(super::menu_ui::LiveMotion::new());
        let (worker, handle) = super::uploader::PanelWorkerState::spawn_for_test(
            Arc::clone(&epochs),
            Arc::clone(&motion),
        );

        let view = Arc::new(realistic_4k_menu_view(2));
        // Produce a 1080p RGBA8 frame.
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::Center,
            job_id: 1,
            rev: 1,
            epoch: 1,
            width: 1920,
            height: 1080,
            dxgi_fmt: dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
            surf_fmt: SurfaceFormat::Rgba8Unorm,
            payload: super::OverlayPayload::Menu(Arc::clone(&view)),
        });
        wait_completed(&worker, super::AnchorSlot::Center, 1);

        let old_frame = worker
            .take_ready(super::AnchorSlot::Center)
            .expect("1080p frame ready");
        let pq_200 = SurfaceFormat::Rgb10A2Pq(200.0f32.to_bits());
        let pq_300 = SurfaceFormat::Rgb10A2Pq(300.0f32.to_bits());
        let key_4k_pq200 = (
            3840,
            2160,
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM.0,
            pq_200.encoding_tag(),
        );
        let key_4k_pq300 = (
            3840,
            2160,
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM.0,
            pq_300.encoding_tag(),
        );
        // Old 1080p RGBA8 frame must be rejected against the new 4K HDR10 target key.
        assert!(!super::uploader::PanelWorkerState::should_accept_frame(
            &old_frame,
            1,
            key_4k_pq200,
            0,
        ));
        worker.recycle_staging(super::AnchorSlot::Center, old_frame.staging);

        // Dispatch fresh 4K HDR10 PQ200 frame.
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::Center,
            job_id: 2,
            rev: 1,
            epoch: 1,
            width: 3840,
            height: 2160,
            dxgi_fmt: dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            surf_fmt: pq_200,
            payload: super::OverlayPayload::Menu(view),
        });
        wait_completed(&worker, super::AnchorSlot::Center, 2);

        let fresh = worker
            .take_ready(super::AnchorSlot::Center)
            .expect("4K PQ200 frame ready");
        assert!(super::uploader::PanelWorkerState::should_accept_frame(
            &fresh,
            1,
            key_4k_pq200,
            0,
        ));
        // Must also reject if paper white calibration changed (200 -> 300 nits).
        assert!(!super::uploader::PanelWorkerState::should_accept_frame(
            &fresh,
            1,
            key_4k_pq300,
            0,
        ));
        assert_eq!((fresh.pic_w, fresh.pic_h), (1056, 2160));
        assert_eq!(fresh.row_pitch, 4352);
        assert_eq!(fresh.staging.len(), 4352 * 2160);

        worker.stop();
        handle.join().unwrap();
    }

    #[test]
    fn panel_worker_delivers_final_settled_animation_frame_and_coalesces_bursts() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicU64;
        use windows::Win32::Graphics::Dxgi::Common as dxgi;

        let epochs = Arc::new([const { AtomicU64::new(1) }; 5]);
        let motion = Arc::new(super::menu_ui::LiveMotion::new());
        let (worker, handle) = super::uploader::PanelWorkerState::spawn_for_test(
            Arc::clone(&epochs),
            Arc::clone(&motion),
        );

        let (w, h) = (1280u32, 720u32);
        let fmt = SurfaceFormat::Rgb10A2Pq(200.0f32.to_bits());
        let dxgi_fmt = dxgi::DXGI_FORMAT_R10G10B10A2_UNORM;
        let target_key = (w, h, dxgi_fmt.0, fmt.encoding_tag());

        let v0 = Arc::new(realistic_4k_menu_view(1));
        let v1 = Arc::new(realistic_4k_menu_view(4));

        // Open initial menu (rev 1) -> settles immediately with no transition.
        let mut next_job = 1u64;
        let mut requested_rev = 1u64;
        let mut requested_job = next_job;
        let mut drawn_job = 0u64;
        worker.enqueue(super::uploader::PanelRasterJob {
            anchor: super::AnchorSlot::Center,
            job_id: requested_job,
            rev: requested_rev,
            epoch: 1,
            width: w,
            height: h,
            dxgi_fmt,
            surf_fmt: fmt,
            payload: super::OverlayPayload::Menu(Arc::clone(&v0)),
        });
        wait_completed(&worker, super::AnchorSlot::Center, requested_job);
        let init = worker
            .take_ready(super::AnchorSlot::Center)
            .expect("initial frame");
        assert!(super::uploader::PanelWorkerState::should_accept_frame(
            &init, 1, target_key, drawn_job
        ));
        drawn_job = init.job_id;
        worker.recycle_staging(super::AnchorSlot::Center, init.staging);

        // Burst rapid hover revisions 2..=12; pending coalesces to latest (rev 12, v1).
        for rev in 2..=12u64 {
            next_job += 1;
            requested_rev = rev;
            requested_job = next_job;
            let payload_view = if rev == 12 {
                Arc::clone(&v1)
            } else {
                Arc::new(realistic_4k_menu_view((rev as usize) % 9))
            };
            worker.enqueue(super::uploader::PanelRasterJob {
                anchor: super::AnchorSlot::Center,
                job_id: requested_job,
                rev,
                epoch: 1,
                width: w,
                height: h,
                dxgi_fmt,
                surf_fmt: fmt,
                payload: super::OverlayPayload::Menu(payload_view),
            });
        }

        // Simulate Present loop polling until animation settles and final frame is drained.
        let mut frames_delivered = 0u32;
        let mut final_staging = Vec::new();
        let mut final_pitch = 0usize;
        let mut final_rev = 0u64;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            if let Some(enc) = worker.take_ready(super::AnchorSlot::Center) {
                if super::uploader::PanelWorkerState::should_accept_frame(
                    &enc, 1, target_key, drawn_job,
                ) {
                    drawn_job = enc.job_id;
                    final_rev = enc.rev;
                    final_pitch = enc.row_pitch as usize;
                    final_staging = enc.staging;
                    frames_delivered += 1;
                } else {
                    worker.recycle_staging(super::AnchorSlot::Center, enc.staging);
                }
            }
            if worker.should_dispatch(
                super::AnchorSlot::Center,
                12,
                requested_rev,
                requested_job,
                drawn_job,
            ) {
                next_job += 1;
                requested_job = next_job;
                worker.enqueue(super::uploader::PanelRasterJob {
                    anchor: super::AnchorSlot::Center,
                    job_id: requested_job,
                    rev: 12,
                    epoch: 1,
                    width: w,
                    height: h,
                    dxgi_fmt,
                    surf_fmt: fmt,
                    payload: super::OverlayPayload::Menu(Arc::clone(&v1)),
                });
            } else if drawn_job == requested_job && !motion.active() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "animation failed to settle (drawn={drawn_job}, req={requested_job}, active={})",
                motion.active()
            );
            std::thread::sleep(std::time::Duration::from_millis(12));
        }

        assert_eq!(final_rev, 12, "coalesced final revision must be latest");
        assert!(
            frames_delivered >= 2,
            "expected animated transition frames + final settled frame, got {frames_delivered}"
        );
        assert!(
            !worker.should_dispatch(
                super::AnchorSlot::Center,
                12,
                requested_rev,
                requested_job,
                drawn_job,
            ),
            "settled menu must not dispatch further work while idle"
        );

        // Final delivered staging bytes must match the static settled raster bit-for-bit.
        let scale = super::menu_scale(w, h);
        let expected_bmp = super::menu_ui::raster_menu(&v1, scale);
        let mut expected_staging = Vec::new();
        super::pack_into_staging(&expected_bmp, fmt, final_pitch, &mut expected_staging);
        assert_eq!(
            final_staging, expected_staging,
            "final settled animated frame must match static raster bit-for-bit"
        );

        worker.stop();
        handle.join().unwrap();
    }
}
