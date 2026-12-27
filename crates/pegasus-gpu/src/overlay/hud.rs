//! F2-only typography and geometry. All coordinates here are local to the RGB card.

use super::{
    ACCENT_MID, Bitmap, FontRole, GRAPH_BG, HEADER_BG, Line, Piece, PillSegment, RULE, Rect,
    RowStyle, Shade, StageLegendItem, draw_sparkline, fill_rounded_rect, font, tone_rgb,
};
use font::RasterRun;

// Reserve the same space through warmup, digit changes and memory pressure.
fn slots(segments: &[PillSegment]) -> impl Iterator<Item = i32> {
    segments.iter().map(|segment| match segment.label.as_str() {
        "" => 152,
        "FT" => 104,
        "FG" => 106,
        "FRAME" => 134,
        "CPU" | "GPU" => 82,
        "RAM" => 96,
        "VRAM" => 146,
        _ => 120,
    })
}

pub(super) fn pill_width(segments: &[PillSegment]) -> i32 {
    slots(segments).sum::<i32>().max(220)
}

// Reuse the measured mask directly. A font-cache lookup takes a lock and owns a
// copy of the key, so avoid repeating it to measure, ellipsize and draw.
fn fit(role: FontRole, px: u32, text: &str, width: i32) -> RasterRun {
    let mut run = font::rasterize_text(role, px, text);
    let mut size = px;
    while run.width as i32 > width && size > 8 {
        size = (size * width.max(1) as u32 / run.width).clamp(8, size - 1);
        run = font::rasterize_text(role, size, text);
    }
    #[cfg(test)]
    assert!(
        run.width as i32 <= width,
        "{text:?} needs {} px in {width} px at {size}",
        run.width
    );
    run
}

fn ink(pic: &mut Bitmap, x: i32, center: i32, run: &RasterRun, color: [u8; 3]) {
    let y = center - run.height as i32 / 2;
    #[cfg(test)]
    assert!(
        x >= 0
            && y >= 0
            && x + run.width as i32 <= pic.width as i32
            && y + run.height as i32 <= pic.height as i32
    );
    font::blit_alpha(&mut pic.texels, pic.width, pic.height, x, y, run, color);
}

fn fill(pic: &mut Bitmap, rect: Rect, color: [u8; 3]) {
    fill_rounded_rect(
        &mut pic.texels,
        pic.width,
        pic.height,
        rect,
        0.0,
        color,
        1.0,
    );
}

fn rail(pic: &mut Bitmap, rect: Rect, scale: f32) {
    fill(pic, rect, HEADER_BG);
    fill(
        pic,
        Rect::new(rect.x, rect.y, (3.0 * scale).round() as i32, rect.h),
        ACCENT_MID,
    );
}

pub(super) fn pill(pic: &mut Bitmap, segments: &[PillSegment], scale: f32) {
    pill_row(pic, segments, scale, 0, pic.height as i32);
}

pub(super) fn wrapped_pill(
    segments: &[PillSegment],
    requested: f32,
    output: [u32; 2],
) -> (Bitmap, f32) {
    // FPS / FG / FRAME above CPU / GPU / RAM / VRAM. Keep the original cell widths.
    let (timing, resources) = segments.split_at(3);
    let w = pill_width(timing).max(pill_width(resources));
    let h = super::HUD_PILL_H * 2;
    let scale = super::placement::card_scale(requested, output, (w, h));
    let width = (w as f32 * scale).round() as u32;
    let height = (h as f32 * scale).round() as u32;
    let mut pic = Bitmap {
        width,
        height,
        texels: vec![super::CARD_BG; (width * height) as usize],
    };
    let split = height as i32 / 2;
    pill_row(&mut pic, timing, scale, 0, split);
    pill_row(&mut pic, resources, scale, split, height as i32);
    fill(&mut pic, Rect::new(1, split, width as i32 - 2, 1), RULE);
    (pic, scale)
}

fn pill_row(pic: &mut Bitmap, segments: &[PillSegment], scale: f32, top: i32, bottom: i32) {
    let px = |v: i32| (v as f32 * scale).round() as i32;
    let mid = (top + bottom) / 2;
    let mut cursor = 0;
    for (i, (segment, width)) in segments.iter().zip(slots(segments)).enumerate() {
        let start = px(cursor);
        cursor += width;
        let end = if i + 1 == segments.len() {
            pic.width as i32
        } else {
            px(cursor)
        };
        let inset = if scale < 0.875 { px(4) } else { px(9) };
        let left = start + inset;
        let right = end - inset;
        let color = tone_rgb(segment.value_tone);
        if segment.label.is_empty() {
            rail(pic, Rect::new(1, top + 1, end - 1, bottom - top - 2), scale);
            let value = fit(
                FontRole::MonoBold,
                px(17) as u32,
                &segment.value,
                right - left,
            );
            ink(
                pic,
                (start + end - value.width as i32) / 2,
                mid,
                &value,
                color,
            );
            continue;
        }
        if start != 0 {
            fill(pic, Rect::new(start, mid - px(9), px(1), 2 * px(9)), RULE);
        }
        let label = font::rasterize_text(FontRole::UiSemibold, px(12) as u32, &segment.label);
        let room = right - left - label.width as i32 - px(4);
        let value = fit(FontRole::MonoSemibold, px(14) as u32, &segment.value, room);
        ink(pic, left, mid, &label, tone_rgb(Shade::Dim));
        ink(pic, right - value.width as i32, mid, &value, color);
    }
}

pub(super) fn head(pic: &mut Bitmap, row: Rect, pieces: &[Piece], scale: f32) {
    let Some(rate) = pieces.first() else { return };
    let px = |v: i32| (v as f32 * scale).round() as i32;
    let mid = row.y + row.h / 2;
    rail(
        pic,
        Rect::new(1, 1, pic.width as i32 - 2, row.bottom() - 1),
        scale,
    );

    let fps = font::rasterize_text(FontRole::UiSemibold, px(14) as u32, "FPS");
    let mut end = row.right();
    // Keep presented FPS with its provider, distinct from native render FPS.
    if let Some(shown) = pieces.get(1).filter(|p| p.text.starts_with('(')) {
        end -= fps.width as i32;
        ink(pic, end, mid + px(2), &fps, tone_rgb(shown.tone));
        end -= px(5);
        let number = shown.text.trim_matches(['(', ')']);
        let run = fit(FontRole::MonoSemibold, px(20) as u32, number, px(60));
        end -= run.width as i32;
        ink(pic, end, mid, &run, tone_rgb(shown.tone));
        end -= px(10);
    }
    if let Some(tag) = pieces.last().filter(|p| p.tone == Shade::Active) {
        let badge = font::rasterize_text(FontRole::UiSemibold, px(12) as u32, &tag.text);
        end -= badge.width as i32;
        ink(pic, end, mid, &badge, tone_rgb(Shade::Text));
        end -= px(14);
    }
    let space = end - row.x - fps.width as i32 - px(10);
    let native = fit(FontRole::MonoBold, px(30) as u32, &rate.text, space);
    ink(pic, row.x, mid, &native, tone_rgb(rate.tone));
    ink(
        pic,
        row.x + native.width as i32 + px(8),
        mid + px(4),
        &fps,
        tone_rgb(Shade::Text),
    );
}

#[test]
fn simple_fits_beside_centered_f5_at_default_and_large_zoom() {
    use crate::overlay::{
        AnchorSlot, Card,
        placement::{self, Content},
        uploader,
    };
    let segments = [
        ("", "120 (480) FPS"),
        ("FG", "4x DLSS"),
        ("FRAME", "100.0 ms"),
        ("CPU", "100%"),
        ("GPU", "100%"),
        ("RAM", "15.0G"),
        ("VRAM", "11.2/30.2G"),
    ]
    .map(|(label, value)| PillSegment {
        label: label.into(),
        value: value.into(),
        value_tone: match label {
            "" | "VRAM" => Shade::Value,
            "FG" => Shade::Active,
            _ => Shade::Text,
        },
    });
    let card = Card {
        columns: 34,
        rows: vec![Line {
            look: RowStyle::Pill(segments.into()),
            pieces: vec![],
        }],
    };
    // F5 is 528 logical pixels wide, capped at height / 690 for explicit zoom.
    for (w, h, menu_w) in [
        (1280, 720, 352),
        (1280, 720, 551),
        (1366, 768, 375),
        (1366, 768, 588),
    ] {
        let menu = Rect::new((w - menu_w) / 2, 0, menu_w, h);
        let output = [w as u32, h as u32];
        let budget = placement::hud_width(output[0], Some(menu));
        for requested in [1.0, 2.25] {
            let (pic, scale) = uploader::rasterize_card(&card, requested, [budget, output[1]]);
            assert!(scale >= 0.65 && pic.width <= budget);
            assert_eq!(pic.height, (84.0 * scale).round() as u32);
            let pad = (uploader::CORNER_MARGIN * scale).round() as u32;
            let hud = Content::Card
                .destination(AnchorSlot::TopLeft, output, [pic.width, pic.height], pad)
                .unwrap();
            let placed = placement::clear_panels(hud, output, [None, Some(menu)]).unwrap();
            assert!(placed.right() <= menu.x || placed.x >= menu.right());
            if h == 720
                && requested == 1.0
                && let Some(dir) = std::env::var_os("PEGASUS_VISUAL_PROOF_DIR")
            {
                let dir = std::path::PathBuf::from(dir);
                std::fs::create_dir_all(&dir).unwrap();
                let path = dir.join(format!("hud_simple_centered_f5_{menu_w}.png"));
                std::fs::write(path, super::encode_picture_png(&pic)).unwrap();
            }
        }
    }
    // The original strip must still fit exactly at the rounded minimum, without a gutter.
    for budget in [519, 928, 1280] {
        let (pic, scale) = uploader::rasterize_card(&card, 1.0, [budget, 720]);
        assert_eq!(pic.height, (42.0 * scale).round() as u32);
        assert_eq!(pic.texels, super::raster_panel(&card, scale).texels);
    }
}

pub(super) fn pool_track(row: Rect) -> (i32, i32) {
    (row.x + row.w * 55 / 100, row.w * 23 / 100)
}

pub(super) fn body(pic: &mut Bitmap, row: Rect, item: &Line, scale: f32) {
    let spans = &item.pieces;
    let pool = matches!(item.look, RowStyle::Meter { .. });
    let Some(left) = spans.first() else { return };
    let mid = row.y + row.h / 2;
    let (label_px, value_px) = type_sizes(scale);
    let mut room = row.w;
    if let Some(right) = spans.get(1) {
        let gap = (9.0 * scale).round() as i32;
        let limit = if pool { row.w / 5 } else { row.w * 3 / 4 };
        let value = fit(FontRole::MonoSemibold, value_px, &right.text, limit);
        let x = row.right() - value.width as i32;
        let color = if right.tone == Shade::Text {
            Shade::Heading
        } else {
            right.tone
        };
        ink(pic, x, mid, &value, tone_rgb(color));
        room = if pool {
            pool_track(row).0 - row.x - gap
        } else {
            x - gap - row.x
        };
    }
    let label = fit(FontRole::UiRegular, label_px, &left.text, room);
    ink(pic, row.x, mid, &label, tone_rgb(left.tone));
}

pub(super) fn type_sizes(scale: f32) -> (u32, u32) {
    (
        (13.0 * scale).round().max(10.0) as u32,
        (14.0 * scale).round().max(11.0) as u32,
    )
}

/// Renders a compact 2x3 color-coded stage legend (colored swatch + short stage tag + ms readout)
/// directly beneath the Extended HUD stacked pipeline latency meter.
pub(super) fn stage_legend(pic: &mut Bitmap, row: Rect, items: &[StageLegendItem], scale: f32) {
    if items.is_empty() || row.w <= 12 || row.h <= 6 {
        return;
    }
    const COLS: usize = 3;
    let lines = if items.len() > COLS { 2 } else { 1 };
    let line_h = (row.h / lines as i32).max(6);
    let col_w = row.w / COLS as i32;
    let gutter = (8.0 * scale).round().max(4.0) as i32;
    let swatch = (5.0 * scale).round().max(3.0) as i32;
    let swatch_gap = (4.0 * scale).round().max(2.0) as i32;
    let label_px = (10.5 * scale).round().max(8.0) as u32;
    let value_px = (11.0 * scale).round().max(8.0) as u32;

    for (idx, item) in items.iter().take(COLS * lines).enumerate() {
        let r = (idx / COLS) as i32;
        let c = (idx % COLS) as i32;
        let cell_x = row.x + c * col_w;
        let cell_right = if c + 1 == COLS as i32 {
            row.right()
        } else {
            cell_x + col_w - gutter
        };
        let cell_w = (cell_right - cell_x).max(swatch + 4);
        let mid_y = row.y + r * line_h + line_h / 2;

        let dot = Rect::new(cell_x, mid_y - swatch / 2, swatch, swatch);
        fill_rounded_rect(
            &mut pic.texels,
            pic.width,
            pic.height,
            dot,
            (1.4 * scale).max(0.8),
            item.colour,
            1.0,
        );

        let val_limit = (cell_w / 2).max(10);
        let val_run = fit(FontRole::MonoSemibold, value_px, &item.value, val_limit);
        let val_x = (cell_right - val_run.width as i32).max(cell_x + swatch + swatch_gap);
        let val_color = if item.value == "-" {
            tone_rgb(Shade::Dim)
        } else {
            tone_rgb(Shade::Heading)
        };
        ink(pic, val_x, mid_y, &val_run, val_color);

        let lbl_x = cell_x + swatch + swatch_gap;
        let lbl_room = (val_x - lbl_x - 2).max(8);
        let lbl_run = fit(FontRole::UiSemibold, label_px, &item.label, lbl_room);
        ink(pic, lbl_x, mid_y, &lbl_run, tone_rgb(Shade::Dim));
    }
}

pub(super) fn graph(
    pic: &mut Bitmap,
    row: Rect,
    scale: f32,
    label: &str,
    samples: &[u8],
    capacity: usize,
    color: [u8; 3],
) {
    // A shared gutter keeps time aligned across plots and leaves the oldest samples visible.
    let gutter = (68.0 * scale).round() as i32;
    let run = fit(
        FontRole::UiSemibold,
        (12.0 * scale).round().max(10.0) as u32,
        label,
        gutter - 4,
    );
    ink(pic, row.x, row.y + row.h / 2, &run, color);
    let pad = scale.round() as i32;
    let plot = Rect::new(row.x + gutter, row.y + pad, row.w - gutter, row.h - 2 * pad);
    fill(pic, plot, GRAPH_BG);
    // Keep the common 50% guide. Join the actual samples directly instead of
    // resampling at integer x, which can shave off an isolated peak between pixels.
    draw_sparkline(
        &mut pic.texels,
        pic.width,
        pic.height,
        plot,
        &[],
        capacity,
        color,
    );
    if plot.w <= 5 || plot.h <= 6 {
        return;
    }
    let dx = (plot.w - 5) as f32 / capacity.saturating_sub(1).max(1) as f32;
    let floor = plot.bottom() - 2;
    let mut prev = None;
    for (i, &sample) in samples.iter().rev().take(capacity).enumerate() {
        let x = (plot.right() - 3) as f32 - i as f32 * dx;
        let y = (floor - 1) as f32 - f32::from(sample) * (plot.h - 6) as f32 / 255.0;
        let (x1, y1) = prev.unwrap_or((x, y));
        let end = if i == 0 {
            x as i32 + 1
        } else {
            x1.ceil() as i32
        };
        for col in x.ceil() as i32..end {
            let top = y + (y1 - y) * ((col as f32 - x) / dx);
            for py in top.ceil() as i32..floor {
                let idx = py as usize * pic.width as usize + col as usize;
                let falloff = (py as f32 - top) / plot.h as f32;
                super::draw::blend_pixel(&mut pic.texels[idx], color, 0.28 - 0.2 * falloff);
            }
        }
        super::draw::draw_line(
            &mut pic.texels,
            pic.width,
            pic.height,
            x,
            y,
            x1,
            y1,
            1.6,
            color,
            0.96,
        );
        prev = Some((x, y));
    }
}

#[cfg(test)]
mod transparency_tests {
    use super::super::{
        ACCENT_MID, AnchorSlot, CARD_BG, GRAPH_BG, HEADER_BG, RowStyle, SurfaceFormat, blend, perf,
        placement::Content, raster_panel, uploader,
    };

    const ALL_FORMATS: [SurfaceFormat; 5] = [
        SurfaceFormat::Rgba8Unorm,
        SurfaceFormat::Bgra8Unorm,
        SurfaceFormat::Rgb10A2Unorm,
        SurfaceFormat::Rgb10A2Pq(200f32.to_bits()),
        SurfaceFormat::Rgba16Float,
    ];

    #[test]
    fn hud_modes_lower_background_alpha_and_keep_foreground_crisp() {
        let mini = perf::sample_card(perf::OverlayStyle::Mini);
        let simple = perf::sample_card(perf::OverlayStyle::Simple);
        let medium = perf::sample_card(perf::OverlayStyle::Medium);
        let extended = perf::sample_card(perf::OverlayStyle::Extended);
        let wrapped = match &simple.rows[0].look {
            RowStyle::Pill(segs) => super::wrapped_pill(segs, 1.0, [500, 720]).0,
            _ => unreachable!("Simple style must render a Pill row"),
        };

        let surfaces = [
            ("Mini", raster_panel(&mini, 1.0)),
            ("Simple", raster_panel(&simple, 1.0)),
            ("Simple-wrapped", wrapped),
            ("Medium", raster_panel(&medium, 1.0)),
            ("Extended", raster_panel(&extended, 1.0)),
        ];

        for fmt in ALL_FORMATS {
            // Backing surfaces must become translucent while ink stays opaque.
            for percent in [40u8, 70u8] {
                let want_bg = 1.0 - f32::from(percent) / 100.0;
                for bg in [CARD_BG, HEADER_BG, GRAPH_BG] {
                    let a = blend::pixel_alpha(bg, fmt, percent);
                    assert!(
                        (a - want_bg).abs() < 1e-4,
                        "{fmt:?} bg {bg:?} @ {percent}%: got {a}, expected {want_bg}"
                    );
                }
                assert!(
                    (blend::pixel_alpha(ACCENT_MID, fmt, percent) - 1.0).abs() < 1e-4,
                    "{fmt:?} gold accent must remain opaque @ {percent}%"
                );
            }

            for (name, pic) in &surfaces {
                // At 0% transparency, every pixel is fully opaque.
                assert!(
                    pic.texels
                        .iter()
                        .all(|&px| (blend::pixel_alpha(px, fmt, 0) - 1.0).abs() < 1e-6),
                    "{name} {fmt:?}: 0% must stay fully opaque"
                );
                assert_eq!(
                    uploader::layer_transparency(AnchorSlot::TopLeft, Content::Card, 70, 0),
                    0
                );

                // At > 0% transparency, panel backing lowers to 1 - t while bright glyphs/rails stay opaque.
                for percent in [40u8, 70u8] {
                    assert_eq!(
                        uploader::layer_transparency(
                            AnchorSlot::TopLeft,
                            Content::Card,
                            0,
                            percent
                        ),
                        percent
                    );
                    let want_bg = 1.0 - f32::from(percent) / 100.0;
                    let mut bg_pixels = 0usize;
                    let mut bright_ink_pixels = 0usize;
                    for &px in &pic.texels {
                        let alpha = blend::pixel_alpha(px, fmt, percent);
                        if px == CARD_BG || px == HEADER_BG || px == GRAPH_BG {
                            assert!(
                                (alpha - want_bg).abs() < 1e-4,
                                "{name} {fmt:?} @ {percent}%: bg {px:?} got {alpha}, expected {want_bg}"
                            );
                            bg_pixels += 1;
                        } else if px[0].max(px[1]).max(px[2]) >= 140 {
                            assert!(
                                alpha >= 0.999,
                                "{name} {fmt:?} @ {percent}%: bright ink {px:?} lost opacity ({alpha})"
                            );
                            bright_ink_pixels += 1;
                        }
                    }
                    assert!(
                        bg_pixels > 100,
                        "{name}: expected translucent background pixels"
                    );
                    assert!(
                        bright_ink_pixels > 50,
                        "{name}: expected crisp foreground text/rail/bar pixels"
                    );
                }
            }
        }
    }
}
