//! On-screen overlays rendered on the host over the presented swap-chain buffer:
//! - `F1` Settings Menu ([`menu_ui`]) centered on screen (`Place::Middle`)
//! - `F2` Performance HUD ([`perf`]) in the top-left corner (`Place::Corner`)
//! - Pipeline compilation progress pill (`crate::pipeline`) centered at top (`Place::Top`)
//!
//! All text uses the anti-aliased TrueType engine ([`font`]: `Bahnschrift` for UI and
//! `Cascadia Mono` / `Consolas` for tabular numeric telemetry). When no overlay is shown,
//! present checks a single atomic flag with zero overhead.

pub mod draw;
pub mod font;
pub mod menu_ui;
pub mod perf;
mod specs;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use draw::{
    Rect, draw_sparkline, fill_gradient_bar, fill_rounded_rect, stroke_rounded_rect,
};
use font::FontRole;
pub use menu_ui::{
    BadgeKind, ControlKind, DropdownPopupView, FooterFit, MenuHit, MenuLayout, MenuRowView, MenuScreenRect,
    MenuView, compute_layout, footer_fit, live_menu_rect, menu_scale,
};

/// Semantic text color token for HUD / status panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// Primary highlighted metric value (warm gold).
    Value,
    /// Warning / elevated state (amber).
    Fixed,
    /// Active / healthy state (emerald mint).
    Now,
    /// Secondary notice (amber).
    Later,
    /// Explicit RGB color (e.g. VRAM pool or alert crimson).
    Rgb([u8; 3]),
}

/// One labeled metric segment inside the sleek horizontal `Simple` HUD pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PillSegment {
    pub label: String,
    pub value: String,
    pub value_tone: Tone,
}

/// Row layout variants for HUD and progress panels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// Panel title band.
    Title,
    /// Subtle horizontal divider rule.
    Rule,
    /// Hero FPS header row (`big_value`, optional `(fg_fps)`, `"FPS"`, optional right badge).
    Head,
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
        label: String,
        samples: Vec<u8>,
        capacity: usize,
        colour: [u8; 3],
    },
}

/// Text span inside a panel row (`column == 0` left-aligned, `column > 0` right-aligned or positioned).
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A corner HUD or top progress panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

#[derive(Debug, Clone, PartialEq)]
enum Content {
    Panel(Panel),
    Menu(MenuView),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
}

const PLACES: [Place; 3] = [Place::Middle, Place::Corner, Place::Top];

struct Slot {
    shown: AtomicBool,
    content: Mutex<Option<(u64, Content)>>,
}

static SLOTS: [Slot; 3] = [const {
    Slot {
        shown: AtomicBool::new(false),
        content: Mutex::new(None),
    }
}; 3];
static SHOWN: AtomicBool = AtomicBool::new(false);
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, content: Content) {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.content.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, content));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    if place == Place::Middle {
        menu_ui::set_live_menu_rect(None);
    }
    SHOWN.store(
        SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)),
        Ordering::Release,
    );
}

/// Shows the interactive `F1` Settings Menu in the center of the output.
pub fn show_menu(view: MenuView) {
    put(Place::Middle, Content::Menu(view));
}

/// Hides the `F1` Settings Menu.
pub fn hide() {
    take_away(Place::Middle);
}

/// Shows `panel` in the top-left corner (`F2` Performance HUD).
pub(crate) fn show_in_corner(panel: Panel) {
    put(Place::Corner, Content::Panel(panel));
}

/// Hides the top-left corner panel.
pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

/// Shows `panel` centered at the top edge (pipeline compilation bar).
pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, Content::Panel(panel));
}

/// Hides the top progress panel.
pub(crate) fn hide_top() {
    take_away(Place::Top);
}

/// Returns `true` if any overlay is currently visible.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

// Obsidian & Gold Glass HUD palette (matches menu_ui.rs)
const FRAME_BG: [u8; 3] = [9, 11, 14];
const CARD_BG: [u8; 3] = [14, 16, 20]; // #0E1014
const HEADER_BG: [u8; 3] = [22, 26, 33]; // #161A21
const BORDER: [u8; 3] = [42, 48, 60]; // #2A303C
const RULE: [u8; 3] = [38, 44, 56];
const TRACK_BG: [u8; 3] = [24, 29, 38];
const MARK: [u8; 3] = [242, 244, 248];
const ACCENT_LEFT: [u8; 3] = [158, 118, 56];
const ACCENT_MID: [u8; 3] = [229, 184, 105]; // #E5B869
const ACCENT_RIGHT: [u8; 3] = [248, 232, 198];
const GRAPH_BG: [u8; 3] = [17, 21, 28];
const GRAPH_BORDER: [u8; 3] = [42, 48, 60];
const CHIP_BG: [u8; 3] = [14, 17, 22];

fn tone(t: Tone) -> [u8; 3] {
    match t {
        Tone::Heading => [242, 244, 248],
        Tone::Text => [216, 222, 234],
        Tone::Dim => [140, 149, 166],
        Tone::Value => [229, 184, 105],
        Tone::Fixed => [251, 191, 36],
        Tone::Now => [110, 231, 183],
        Tone::Later => [251, 191, 36],
        Tone::Rgb(colour) => colour,
    }
}

/// Rasterized RGB image ready for upload to D3D12 or PNG export.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
}

const HUD_PAD_X: i32 = 16;
const HUD_PAD_Y: i32 = 12;
const HUD_ROW_H: i32 = 22;
const HUD_HEAD_H: i32 = 38;
const HUD_RULE_H: i32 = 10;
const HUD_STRIP_H: i32 = 36;
const HUD_PILL_H: i32 = 38;

fn panel_logical_size(panel: &Panel) -> (i32, i32) {
    // Sleek horizontal pill layout for Simple F2 HUD.
    if panel.rows.len() == 1
        && let Band::Pill(segments) = &panel.rows[0].band
    {
        let mut w = 24; // 12px left + 12px right padding
        for (i, seg) in segments.iter().enumerate() {
            if i > 0 {
                w += 14; // divider spacing
            }
            if !seg.label.is_empty() {
                w += font::measure_text(FontRole::UiSemibold, 11, &seg.label).0 as i32 + 5;
            }
            w += font::measure_text(FontRole::MonoSemibold, 14, &seg.value).0 as i32;
        }
        return (w.clamp(220, 680), HUD_PILL_H + 6);
    }

    let base_w = (i32::from(panel.columns) * 9 + HUD_PAD_X * 2).clamp(280, 460);
    let mut h = 6 + HUD_PAD_Y; // frame + top accent + top pad
    for row in &panel.rows {
        h += match &row.band {
            Band::Title => 30,
            Band::Head => HUD_HEAD_H,
            Band::Rule => HUD_RULE_H,
            Band::Pill(_) => HUD_PILL_H,
            Band::Meter { thick, .. } => i32::from(*thick) + 8,
            Band::StripGraph { .. } => HUD_STRIP_H + 4,
            Band::Plain => HUD_ROW_H,
        };
    }
    h += HUD_PAD_Y + 2;
    (base_w, h)
}

fn raster_panel(panel: &Panel, scale: f32) -> Picture {
    let s = scale.clamp(0.65, 2.25);
    let (lw, lh) = panel_logical_size(panel);
    let width = (lw as f32 * s).round().max(1.0) as u32;
    let height = (lh as f32 * s).round().max(1.0) as u32;
    let mut pixels = vec![FRAME_BG; (width * height) as usize];
    let spx = |v: f32| (v * s).round().max(1.0) as u32;
    let si = |v: i32| (v as f32 * s).round() as i32;

    let card = Rect::new(1, 1, width as i32 - 2, height as i32 - 2);
    let is_pill = panel.rows.len() == 1 && matches!(panel.rows[0].band, Band::Pill(_));
    let radius = if is_pill { 12.0 * s } else { 9.0 * s };
    fill_rounded_rect(&mut pixels, width, height, card, radius, CARD_BG, 1.0);
    stroke_rounded_rect(&mut pixels, width, height, card, radius, (1.15 * s).max(1.0), BORDER, 1.0);

    // Top warm-gold accent strip.
    let accent = Rect::new(card.x + si(8), card.y + 1, card.w - si(16), spx(2.5) as i32);
    fill_gradient_bar(&mut pixels, width, height, accent, ACCENT_LEFT, ACCENT_MID, ACCENT_RIGHT);

    if is_pill && let Band::Pill(segments) = &panel.rows[0].band {
        let lbl_px = spx(11.0);
        let val_px = spx(14.0);
        let mut x = card.x + si(12);
        let mid_y = card.y + card.h / 2 + 1;
        for (i, seg) in segments.iter().enumerate() {
            if i > 0 {
                let div_x = x + si(6);
                let div = Rect::new(div_x, card.y + si(10), spx(1.0) as i32, card.h - si(20));
                fill_rounded_rect(&mut pixels, width, height, div, 0.0, BORDER, 0.9);
                x += si(14);
            }
            if !seg.label.is_empty() {
                let (w_l, h_l) = font::draw_text(
                    &mut pixels,
                    width,
                    height,
                    x,
                    mid_y - h_from(FontRole::UiSemibold, lbl_px, &seg.label) / 2,
                    0,
                    FontRole::UiSemibold,
                    lbl_px,
                    &seg.label,
                    tone(Tone::Dim),
                );
                let _ = h_l;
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
                tone(seg.value_tone),
            );
            x += w_v as i32;
        }
        return Picture { width, height, pixels };
    }

    let pad_x = si(HUD_PAD_X);
    let inner_l = card.x + pad_x;
    let inner_r = card.right() - pad_x;
    let inner_w = (inner_r - inner_l).max(16);
    let mut y = card.y + si(6) + si(HUD_PAD_Y / 2);

    let label_px = spx(14.0);
    let value_px = spx(14.0);
    let head_px = spx(28.0);
    let sub_head_px = spx(15.0);
    let chip_px = spx(11.0);

    for row in &panel.rows {
        match &row.band {
            Band::Title => {
                let rh = si(30);
                let band_r = Rect::new(card.x + 2, y, card.w - 4, rh);
                fill_rounded_rect(&mut pixels, width, height, band_r, 4.0 * s, HEADER_BG, 1.0);
                draw_row_spans(&mut pixels, width, height, inner_l, inner_r, y, rh, &row.spans, spx(15.0), spx(14.0), true);
                y += rh;
            }
            Band::Head => {
                let rh = si(HUD_HEAD_H);
                let head_bg = Rect::new(card.x + si(6), y, card.w - si(12), rh);
                fill_rounded_rect(&mut pixels, width, height, head_bg, 6.0 * s, HEADER_BG, 0.88);
                let mut x = inner_l + si(4);
                let baseline_center = y + rh / 2;
                for (i, sp) in row.spans.iter().enumerate() {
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
                            tone(sp.tone),
                        );
                        x += w as i32 + si(8);
                    } else if i == row.spans.len() - 1 && sp.column > panel.columns / 2 {
                        // Right-aligned status badge (e.g., `FG 2X (DLSS)`).
                        let (bw, bh) = font::measure_text(FontRole::UiSemibold, spx(12.0), &sp.text);
                        let pill_w = bw as i32 + si(14);
                        let pill_h = bh as i32 + si(6);
                        let pill = Rect::new(inner_r - pill_w - si(4), baseline_center - pill_h / 2, pill_w, pill_h);
                        fill_rounded_rect(&mut pixels, width, height, pill, 5.0 * s, [18, 43, 35], 1.0);
                        stroke_rounded_rect(&mut pixels, width, height, pill, 5.0 * s, (1.0 * s).max(1.0), [31, 84, 66], 1.0);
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
                            tone(sp.tone),
                        );
                    } else {
                        let role = if sp.text.starts_with('(') { FontRole::MonoSemibold } else { FontRole::UiSemibold };
                        let (w, h) = font::measure_text(role, sub_head_px, &sp.text);
                        font::draw_text(
                            &mut pixels,
                            width,
                            height,
                            x,
                            baseline_center - h as i32 / 2 + si(3),
                            0,
                            role,
                            sub_head_px,
                            &sp.text,
                            tone(sp.tone),
                        );
                        x += w as i32 + si(6);
                    }
                }
                y += rh;
            }
            Band::Rule => {
                let rh = si(HUD_RULE_H);
                let line = Rect::new(inner_l, y + rh / 2, inner_w, spx(1.0) as i32);
                fill_rounded_rect(&mut pixels, width, height, line, 0.0, RULE, 0.9);
                y += rh;
            }
            Band::Meter { parts, mark, thick } => {
                let rh = si(i32::from(*thick) + 8);
                let bar_h = si(i32::from(*thick).max(3)).max(3);
                let bar_y = y + (rh - bar_h) / 2;
                let track = Rect::new(inner_l, bar_y, inner_w, bar_h);
                let rad = (bar_h as f32 * 0.45).min(4.0 * s);
                fill_rounded_rect(&mut pixels, width, height, track, rad, TRACK_BG, 1.0);
                let along = |at: u64| inner_l + (at * inner_w as u64 / u64::from(u16::MAX)) as i32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    let x0 = along(at);
                    let x1 = along(next);
                    if x1 > x0 {
                        fill_rounded_rect(&mut pixels, width, height, Rect::new(x0, bar_y, x1 - x0, bar_h), rad, colour, 1.0);
                    }
                    at = next;
                }
                if let Some(m) = mark {
                    let mx = along(u64::from(*m)).clamp(inner_l, inner_r - 2);
                    fill_rounded_rect(&mut pixels, width, height, Rect::new(mx, bar_y - 2, spx(1.5) as i32, bar_h + 4), 1.0, MARK, 0.95);
                }
                y += rh;
            }
            Band::StripGraph {
                label,
                samples,
                capacity,
                colour,
            } => {
                let rh = si(HUD_STRIP_H + 4);
                let box_r = Rect::new(inner_l, y + si(2), inner_w, si(HUD_STRIP_H));
                fill_rounded_rect(&mut pixels, width, height, box_r, 5.0 * s, GRAPH_BG, 1.0);
                stroke_rounded_rect(&mut pixels, width, height, box_r, 5.0 * s, (1.0 * s).max(1.0), GRAPH_BORDER, 1.0);
                draw_sparkline(&mut pixels, width, height, box_r, samples, *capacity, *colour);

                // Crisp top-left TrueType label chip.
                let (cw, ch) = font::measure_text(FontRole::UiSemibold, chip_px, label);
                let chip = Rect::new(box_r.x + si(4), box_r.y + si(3), cw as i32 + si(10), ch as i32 + si(3));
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
                    tone(Tone::Heading),
                );
                y += rh;
            }
            Band::Plain | Band::Pill(_) => {
                let rh = si(HUD_ROW_H);
                draw_row_spans(&mut pixels, width, height, inner_l, inner_r, y, rh, &row.spans, label_px, value_px, false);
                y += rh;
            }
        }
    }

    Picture { width, height, pixels }
}

fn h_from(role: FontRole, px: u32, text: &str) -> i32 {
    font::measure_text(role, px, text).1 as i32
}

#[allow(clippy::too_many_arguments)]
fn draw_row_spans(
    pixels: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    inner_l: i32,
    inner_r: i32,
    y: i32,
    rh: i32,
    spans: &[Span],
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
        let role = if bold_left { FontRole::UiSemibold } else { FontRole::UiRegular };
        let h = h_from(role, label_px, &sp.text);
        font::draw_text(pixels, cw, ch, inner_l, y + (rh - h) / 2, avail, role, label_px, &sp.text, tone(sp.tone));
        return;
    }

    // Two-column telemetry row: left Bahnschrift label, right Cascadia Mono tabular readout.
    let left = &spans[0];
    let right = &spans[spans.len() - 1];
    let (rw, rh_txt) = font::measure_text(FontRole::MonoSemibold, value_px, &right.text);
    let max_left = avail.saturating_sub(rw + 10).max(40);
    let l_role = if bold_left { FontRole::UiSemibold } else { FontRole::UiRegular };
    let lh_txt = h_from(l_role, label_px, &left.text);
    font::draw_text(
        pixels,
        cw,
        ch,
        inner_l,
        y + (rh - lh_txt) / 2,
        max_left,
        l_role,
        label_px,
        &left.text,
        tone(left.tone),
    );
    font::draw_text(
        pixels,
        cw,
        ch,
        (inner_r - rw as i32).max(inner_l),
        y + (rh - rh_txt as i32) / 2,
        avail,
        FontRole::MonoSemibold,
        value_px,
        &right.text,
        tone(right.tone),
    );
}

/// Rasterizes a HUD/progress `Panel` and encodes it as an 8-bit RGB PNG.
pub fn encode_png(panel: &Panel, scale: f32) -> Vec<u8> {
    let pic = raster_panel(panel, scale);
    encode_picture_png(&pic)
}

/// Rasterizes an interactive `F1` `MenuView` and encodes it as an 8-bit RGB PNG.
pub fn encode_menu_png(view: &MenuView, scale: f32) -> Vec<u8> {
    let pic = menu_ui::raster_menu(view, scale);
    encode_picture_png(&pic)
}

fn encode_picture_png(pic: &Picture) -> Vec<u8> {
    let stride = pic.width as usize * 3;
    let mut raw = Vec::with_capacity((1 + stride) * pic.height as usize);
    for y in 0..pic.height as usize {
        raw.push(0);
        for &[r, g, b] in &pic.pixels[y * pic.width as usize..(y + 1) * pic.width as usize] {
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

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: `x` is below picture width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out.add(4 * x).cast::<[u8; 4]>().write_unaligned([r, g, b, 255]),
                    Texel::Bgra8 => out.add(4 * x).cast::<[u8; 4]>().write_unaligned([b, g, r, 255]),
                    Texel::Rgb10a2 => {
                        let ten = |v: u8| u32::from(v) * 1023 / 255;
                        let v = ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30;
                        out.add(4 * x).cast::<u32>().write_unaligned(v);
                    }
                    Texel::Rgba16f => {
                        let v = [half(linear(r)), half(linear(g)), half(linear(b)), half(1.0)];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

pub(crate) use copy::record;

mod copy {
    use std::sync::Mutex;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{
        Content, MenuScreenRect, PLACES, Picture, Place, SLOTS, Texel, encode, menu_ui, panel_logical_size,
        raster_panel,
    };

    struct Drawn {
        output: (u32, u32, i32),
        buffer: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        number: u64,
        inset: u32,
        scale: f32,
    }

    const CORNER_INSET: f32 = 16.0;

    fn hud_scale(back_height: u32) -> f32 {
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 {
            back_height as f32 / client_height as f32
        } else {
            1.0
        };
        let raw = (dpi as f32 / 96.0) * stretch;
        ((raw * 8.0).round() / 8.0).clamp(0.75, 2.25)
    }

    static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<ID3D12Resource>> {
        let texel = texel(format)?;
        let buffers: Vec<ID3D12Resource> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            .filter_map(|&place| record_one(host, list, back, format, texel, width, height, place))
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    fn raster_if_changed(place: Place, drawn_num: u64, width: u32, height: u32) -> Option<(u64, Picture, f32)> {
        let (number, content) = {
            let guard = SLOTS[place as usize].content.lock().unwrap_or_else(|e| e.into_inner());
            let (n, c) = guard.as_ref()?;
            if *n == drawn_num {
                return None;
            }
            (*n, c.clone())
        };
        match content {
            Content::Menu(view) => {
                let s = menu_ui::menu_scale(width, height);
                let pic = menu_ui::raster_menu(&view, s);
                Some((number, pic, s))
            }
            Content::Panel(panel) => {
                let (lw, lh) = panel_logical_size(&panel);
                let mut s = hud_scale(height);
                let max_w = width.saturating_sub(32) as f32 / lw.max(1) as f32;
                let max_h = height.saturating_sub(32) as f32 / lh.max(1) as f32;
                s = s.min(max_w).min(max_h).clamp(0.65, 2.25);
                let pic = raster_panel(&panel, s);
                Some((number, pic, s))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<ID3D12Resource> {
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let output = (width, height, format.0);
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
        let d = drawn.get_or_insert_with(|| Drawn {
            output,
            buffer: None,
            number: 0,
            inset: 0,
            scale: 1.0,
        });
        if let Some((number, picture, s)) = raster_if_changed(place, d.number, width, height) {
            let pitch = (picture.width as u64 * texel.bytes() as u64)
                .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: picture.width,
                    Height: picture.height,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            // SAFETY: fresh mapped upload buffer sized for `pitch * picture.height`.
            unsafe { encode(&picture, texel, data, pitch as usize) };
            d.buffer = Some((resource, footprint));
            d.number = number;
            d.scale = s;
            d.inset = if place == Place::Middle {
                0
            } else {
                (CORNER_INSET * s).round() as u32
            };
        }
        let (buffer, footprint) = d.buffer.as_ref()?;
        let f = footprint.Footprint;
        let inset = d.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => (inset, inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
        if place == Place::Middle {
            menu_ui::set_live_menu_rect(Some(MenuScreenRect {
                back_w: width,
                back_h: height,
                modal_x: x as i32,
                modal_y: y as i32,
                modal_w: f.Width,
                modal_h: f.Height,
                scale: d.scale,
            }));
        }
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer not released by the copy location.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed pointer not released by the copy location.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: open command list; back buffer is in copy-destination state and bounds-checked.
        unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
        Some(buffer.clone())
    }
}
