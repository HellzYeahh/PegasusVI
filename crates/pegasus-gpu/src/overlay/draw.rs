//! Anti-aliased 2D vector drawing primitives for PegasusVI overlays.

/// Axis-aligned rectangle in logical or physical pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn right(self) -> i32 {
        self.x + self.w
    }

    pub const fn bottom(self) -> i32 {
        self.y + self.h
    }

    pub const fn contains(self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    pub fn scale(self, s: f32) -> Self {
        Self {
            x: (self.x as f32 * s).round() as i32,
            y: (self.y as f32 * s).round() as i32,
            w: (self.w as f32 * s).round().max(1.0) as i32,
            h: (self.h as f32 * s).round().max(1.0) as i32,
        }
    }
}

#[inline]
pub fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t).round() as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t).round() as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t).round() as u8,
    ]
}

#[inline]
pub fn blend_pixel(dst: &mut [u8; 3], src: [u8; 3], alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.001 {
        return;
    }
    if a >= 0.999 {
        *dst = src;
        return;
    }
    let inv = 1.0 - a;
    dst[0] = (f32::from(dst[0]) * inv + f32::from(src[0]) * a).round() as u8;
    dst[1] = (f32::from(dst[1]) * inv + f32::from(src[1]) * a).round() as u8;
    dst[2] = (f32::from(dst[2]) * inv + f32::from(src[2]) * a).round() as u8;
}

/// Signed distance from point `(px, py)` to a rounded rectangle (`< 0` inside).
#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

/// Draws an anti-aliased filled rounded rectangle.
#[allow(clippy::too_many_arguments)]
pub fn fill_rounded_rect(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    rect: Rect,
    radius: f32,
    colour: [u8; 3],
    alpha: f32,
) {
    if rect.w <= 0 || rect.h <= 0 || alpha <= 0.001 {
        return;
    }
    let x0 = (rect.x - 1).max(0) as u32;
    let y0 = (rect.y - 1).max(0) as u32;
    let x1 = (rect.right() + 1).min(cw as i32).max(0) as u32;
    let y1 = (rect.bottom() + 1).min(ch as i32).max(0) as u32;
    let hx = rect.w as f32 * 0.5;
    let hy = rect.h as f32 * 0.5;
    let cx = rect.x as f32 + hx;
    let cy = rect.y as f32 + hy;
    let r = radius.min(hx).min(hy).max(0.0);

    // Interior band where `d <= -0.5` identically (full coverage = `alpha`), avoiding per-pixel SDF.
    let y_in0 =
        ((rect.y as f32 + r.max(1.0) + 1.0).ceil() as i32).clamp(y0 as i32, y1 as i32) as u32;
    let y_in1 = ((rect.bottom() as f32 - r.max(1.0) - 1.0).floor() as i32)
        .clamp(y_in0 as i32, y1 as i32) as u32;
    let x_in0 = (rect.x + 1).clamp(x0 as i32, x1 as i32) as u32;
    let x_in1 = (rect.right() - 1).clamp(x_in0 as i32, x1 as i32) as u32;
    let opaque = alpha >= 0.999;

    for py_u in y0..y1 {
        let py = py_u as f32 + 0.5;
        let row = (py_u * cw) as usize;
        if py_u >= y_in0 && py_u < y_in1 && x_in0 < x_in1 {
            for px_u in x0..x_in0 {
                let d = sd_rounded_box(px_u as f32 + 0.5, py, cx, cy, hx, hy, r);
                if d < 0.5 {
                    let cov = (0.5 - d).clamp(0.0, 1.0) * alpha;
                    if cov > 0.001 {
                        blend_pixel(&mut canvas[row + px_u as usize], colour, cov);
                    }
                }
            }
            if opaque {
                canvas[row + x_in0 as usize..row + x_in1 as usize].fill(colour);
            } else {
                for px in &mut canvas[row + x_in0 as usize..row + x_in1 as usize] {
                    blend_pixel(px, colour, alpha);
                }
            }
            for px_u in x_in1..x1 {
                let d = sd_rounded_box(px_u as f32 + 0.5, py, cx, cy, hx, hy, r);
                if d < 0.5 {
                    let cov = (0.5 - d).clamp(0.0, 1.0) * alpha;
                    if cov > 0.001 {
                        blend_pixel(&mut canvas[row + px_u as usize], colour, cov);
                    }
                }
            }
        } else {
            for px_u in x0..x1 {
                let d = sd_rounded_box(px_u as f32 + 0.5, py, cx, cy, hx, hy, r);
                if d < 0.5 {
                    let cov = (0.5 - d).clamp(0.0, 1.0) * alpha;
                    if cov > 0.001 {
                        blend_pixel(&mut canvas[row + px_u as usize], colour, cov);
                    }
                }
            }
        }
    }
}

/// Draws an anti-aliased rounded rectangle outline of thickness `stroke_px`.
#[allow(clippy::too_many_arguments)]
pub fn stroke_rounded_rect(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    rect: Rect,
    radius: f32,
    stroke_px: f32,
    colour: [u8; 3],
    alpha: f32,
) {
    if rect.w <= 0 || rect.h <= 0 || stroke_px <= 0.0 || alpha <= 0.001 {
        return;
    }
    let pad = stroke_px.ceil() as i32 + 1;
    let x0 = (rect.x - pad).max(0) as u32;
    let y0 = (rect.y - pad).max(0) as u32;
    let x1 = (rect.right() + pad).min(cw as i32).max(0) as u32;
    let y1 = (rect.bottom() + pad).min(ch as i32).max(0) as u32;
    let hx = rect.w as f32 * 0.5;
    let hy = rect.h as f32 * 0.5;
    let cx = rect.x as f32 + hx;
    let cy = rect.y as f32 + hy;
    let r = radius.min(hx).min(hy).max(0.0);

    // Hollow interior guaranteed to satisfy `d < -(stroke_px + 0.5)`: skip completely.
    let margin = r.max(stroke_px) + 1.5;
    let hol_x0 = ((rect.x as f32 + margin).ceil() as i32).clamp(x0 as i32, x1 as i32) as u32;
    let hol_x1 =
        ((rect.right() as f32 - margin).floor() as i32).clamp(hol_x0 as i32, x1 as i32) as u32;
    let hol_y0 = ((rect.y as f32 + margin).ceil() as i32).clamp(y0 as i32, y1 as i32) as u32;
    let hol_y1 =
        ((rect.bottom() as f32 - margin).floor() as i32).clamp(hol_y0 as i32, y1 as i32) as u32;

    let mut eval = |row: usize, x: u32, py: f32| {
        let d = sd_rounded_box(x as f32 + 0.5, py, cx, cy, hx, hy, r);
        // Stroke spans inside edge [ -stroke_px, 0 ].
        if d < 0.5 && d > -(stroke_px + 0.5) {
            let outer = (0.5 - d).clamp(0.0, 1.0);
            let inner = (d + stroke_px + 0.5).clamp(0.0, 1.0);
            let cov = outer.min(inner) * alpha;
            if cov > 0.001 {
                blend_pixel(&mut canvas[row + x as usize], colour, cov);
            }
        }
    };

    for py_u in y0..y1 {
        let py = py_u as f32 + 0.5;
        let row = (py_u * cw) as usize;
        if py_u >= hol_y0 && py_u < hol_y1 && hol_x0 < hol_x1 {
            for px_u in x0..hol_x0 {
                eval(row, px_u, py);
            }
            for px_u in hol_x1..x1 {
                eval(row, px_u, py);
            }
        } else {
            for px_u in x0..x1 {
                eval(row, px_u, py);
            }
        }
    }
}

/// Draws a soft drop shadow behind an elevated rounded surface (e.g. dropdown popup).
#[allow(clippy::too_many_arguments)]
pub fn draw_drop_shadow(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    rect: Rect,
    radius: f32,
    spread: f32,
    offset_y: i32,
    max_alpha: f32,
) {
    if rect.w <= 0 || rect.h <= 0 || spread <= 0.5 {
        return;
    }
    let shifted = Rect::new(rect.x, rect.y + offset_y, rect.w, rect.h);
    let pad = spread.ceil() as i32 + 1;
    let x0 = (shifted.x - pad).max(0) as u32;
    let y0 = (shifted.y - pad).max(0) as u32;
    let x1 = (shifted.right() + pad).min(cw as i32).max(0) as u32;
    let y1 = (shifted.bottom() + pad).min(ch as i32).max(0) as u32;
    let hx = shifted.w as f32 * 0.5;
    let hy = shifted.h as f32 * 0.5;
    let cx = shifted.x as f32 + hx;
    let cy = shifted.y as f32 + hy;
    let r = radius.min(hx).min(hy).max(0.0);

    for py_u in y0..y1 {
        let py = py_u as f32 + 0.5;
        let row = (py_u * cw) as usize;
        for px_u in x0..x1 {
            let px = px_u as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, r);
            if d < spread {
                let t = (1.0 - (d.max(0.0) / spread)).clamp(0.0, 1.0);
                let cov = t * t * max_alpha;
                if cov > 0.001 {
                    blend_pixel(&mut canvas[row + px_u as usize], [2, 3, 5], cov);
                }
            }
        }
    }
}

/// Draws a horizontal three-stop gradient bar (used for the top Obsidian & Gold accent).
pub fn fill_gradient_bar(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    rect: Rect,
    left: [u8; 3],
    mid: [u8; 3],
    right: [u8; 3],
) {
    if rect.w <= 0 || rect.h <= 0 {
        return;
    }
    let x0 = rect.x.max(0) as u32;
    let y0 = rect.y.max(0) as u32;
    let x1 = rect.right().min(cw as i32).max(0) as u32;
    let y1 = rect.bottom().min(ch as i32).max(0) as u32;
    let span = (x1.saturating_sub(x0).saturating_sub(1)).max(1) as f32;
    for px_u in x0..x1 {
        let t = (px_u - x0) as f32 / span;
        let colour = if t <= 0.5 {
            lerp_rgb(left, mid, t * 2.0)
        } else {
            lerp_rgb(mid, right, (t - 0.5) * 2.0)
        };
        for py_u in y0..y1 {
            canvas[(py_u * cw + px_u) as usize] = colour;
        }
    }
}

/// Draws an anti-aliased line segment of thickness `thickness` pixels.
#[allow(clippy::too_many_arguments)]
pub fn draw_line(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    thickness: f32,
    colour: [u8; 3],
    alpha: f32,
) {
    let half = (thickness * 0.5).max(0.5);
    let pad = half.ceil() as i32 + 1;
    let min_x = (x0.min(x1).floor() as i32 - pad).max(0) as u32;
    let max_x = (x0.max(x1).ceil() as i32 + pad).min(cw as i32 - 1).max(0) as u32;
    let min_y = (y0.min(y1).floor() as i32 - pad).max(0) as u32;
    let max_y = (y0.max(y1).ceil() as i32 + pad).min(ch as i32 - 1).max(0) as u32;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len2 = dx * dx + dy * dy;
    let inv_len2 = if len2 > 1e-6 { 1.0 / len2 } else { 0.0 };
    let max_d = half + 0.5;
    let max_d2 = max_d * max_d;

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row = (y * cw) as usize;
        let oy0 = py - y0;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let ox0 = px - x0;
            let dist2 = if inv_len2 == 0.0 {
                ox0 * ox0 + oy0 * oy0
            } else {
                let t = ((ox0 * dx + oy0 * dy) * inv_len2).clamp(0.0, 1.0);
                let rx = ox0 - t * dx;
                let ry = oy0 - t * dy;
                rx * rx + ry * ry
            };
            if dist2 < max_d2 {
                let cov = (max_d - dist2.sqrt()).clamp(0.0, 1.0) * alpha;
                if cov > 0.001 {
                    blend_pixel(&mut canvas[row + x as usize], colour, cov);
                }
            }
        }
    }
}

/// Draws a crisp anti-aliased dropdown chevron (`up == false` points down `v`).
#[allow(clippy::too_many_arguments)]
pub fn draw_chevron(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    cx: f32,
    cy: f32,
    size: f32,
    up: bool,
    colour: [u8; 3],
) {
    let half_w = size * 0.52;
    let half_h = size * 0.28;
    let stroke = (size * 0.17).clamp(1.3, 2.4);
    if up {
        draw_line(
            canvas,
            cw,
            ch,
            cx - half_w,
            cy + half_h,
            cx,
            cy - half_h,
            stroke,
            colour,
            1.0,
        );
        draw_line(
            canvas,
            cw,
            ch,
            cx,
            cy - half_h,
            cx + half_w,
            cy + half_h,
            stroke,
            colour,
            1.0,
        );
    } else {
        draw_line(
            canvas,
            cw,
            ch,
            cx - half_w,
            cy - half_h,
            cx,
            cy + half_h,
            stroke,
            colour,
            1.0,
        );
        draw_line(
            canvas,
            cw,
            ch,
            cx,
            cy + half_h,
            cx + half_w,
            cy - half_h,
            stroke,
            colour,
            1.0,
        );
    }
}

/// Draws a crisp anti-aliased `×` icon centered at `(cx, cy)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_close_x(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    cx: f32,
    cy: f32,
    size: f32,
    colour: [u8; 3],
) {
    let half = size * 0.42;
    let stroke = (size * 0.16).clamp(1.4, 2.4);
    draw_line(
        canvas,
        cw,
        ch,
        cx - half,
        cy - half,
        cx + half,
        cy + half,
        stroke,
        colour,
        1.0,
    );
    draw_line(
        canvas,
        cw,
        ch,
        cx + half,
        cy - half,
        cx - half,
        cy + half,
        stroke,
        colour,
        1.0,
    );
}

/// Draws a crisp anti-aliased checkmark centered at `(cx, cy)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_checkmark(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    cx: f32,
    cy: f32,
    size: f32,
    colour: [u8; 3],
) {
    let stroke = (size * 0.18).clamp(1.4, 2.4);
    let x0 = cx - size * 0.42;
    let y0 = cy + size * 0.04;
    let x1 = cx - size * 0.10;
    let y1 = cy + size * 0.36;
    let x2 = cx + size * 0.46;
    let y2 = cy - size * 0.34;
    draw_line(canvas, cw, ch, x0, y0, x1, y1, stroke, colour, 1.0);
    draw_line(canvas, cw, ch, x1, y1, x2, y2, stroke, colour, 1.0);
}

/// Draws a smooth anti-aliased rolling sparkline area + trace graph inside `rect`.
#[allow(clippy::too_many_arguments)]
pub fn draw_sparkline(
    canvas: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    rect: Rect,
    samples: &[u8],
    capacity: usize,
    line_colour: [u8; 3],
) {
    if rect.w <= 4 || rect.h <= 4 {
        return;
    }
    let cap = capacity.max(2);
    let inner = Rect::new(rect.x + 2, rect.y + 2, rect.w - 4, rect.h - 4);
    if inner.w <= 2 || inner.h <= 2 {
        return;
    }

    // Subtle 50% horizontal guide line.
    let mid_y = inner.y + inner.h / 2;
    if mid_y >= 0 && (mid_y as u32) < ch {
        let row = (mid_y as u32 * cw) as usize;
        for x in inner.x.max(0)..inner.right().min(cw as i32) {
            if (x - inner.x) % 4 < 2 {
                blend_pixel(&mut canvas[row + x as usize], [56, 64, 78], 0.45);
            }
        }
    }

    if samples.is_empty() {
        return;
    }

    // Compute per-column sample heights (newest aligned on right edge).
    let w = inner.w as usize;
    let mut ys: Vec<Option<f32>> = vec![None; w];
    for dx in 0..w {
        let frac = (w - 1 - dx) as f32 / (w.saturating_sub(1).max(1) as f32);
        let back_f = frac * (cap - 1) as f32;
        let idx_lo = back_f.floor() as usize;
        let idx_hi = (idx_lo + 1).min(cap - 1);
        let t = back_f - idx_lo as f32;
        let get = |back: usize| -> Option<f32> {
            samples
                .iter()
                .rev()
                .nth(back)
                .map(|&v| f32::from(v) / 255.0)
        };
        let norm = match (get(idx_lo), get(idx_hi)) {
            (Some(a), Some(b)) => Some(a + (b - a) * t),
            (Some(a), None) => Some(a),
            _ => None,
        };
        if let Some(n) = norm {
            let y = inner.bottom() as f32 - 1.0 - n.clamp(0.0, 1.0) * (inner.h as f32 - 2.0);
            ys[dx] = Some(y);
        }
    }

    // Soft translucent area gradient fill under the curve.
    for (dx, y_opt) in ys.iter().enumerate() {
        let Some(top_y) = y_opt else { continue };
        let px = inner.x + dx as i32;
        if px < 0 || px >= cw as i32 {
            continue;
        }
        let y_start = (top_y.ceil() as i32).max(inner.y);
        let y_end = inner.bottom().min(ch as i32);
        let span = (inner.bottom() - inner.y).max(1) as f32;
        for py in y_start..y_end {
            let depth = ((py as f32 - top_y) / span).clamp(0.0, 1.0);
            let alpha = 0.28 * (1.0 - depth * 0.72);
            blend_pixel(
                &mut canvas[(py as u32 * cw + px as u32) as usize],
                line_colour,
                alpha,
            );
        }
    }

    // Crisp anti-aliased top trace curve.
    for dx in 1..w {
        if let (Some(y0), Some(y1)) = (ys[dx - 1], ys[dx]) {
            let x0 = (inner.x + dx as i32 - 1) as f32;
            let x1 = (inner.x + dx as i32) as f32;
            draw_line(canvas, cw, ch, x0, y0, x1, y1, 1.6, line_colour, 0.96);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
        let r = r.min(hx).min(hy).max(0.0);
        let qx = (px - cx).abs() - (hx - r);
        let qy = (py - cy).abs() - (hy - r);
        qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
    }

    #[test]
    fn fast_fill_and_stroke_rounded_rect_match_reference() {
        let (cw, ch) = (120u32, 96u32);
        let area = Rect::new(8, 10, 96, 72);
        let radius = 12.0;
        let stroke_px = 2.0;
        let bg = [10, 12, 16];

        let mut fast_fill = vec![bg; (cw * ch) as usize];
        let mut ref_fill = vec![bg; (cw * ch) as usize];
        fill_rounded_rect(&mut fast_fill, cw, ch, area, radius, [229, 184, 105], 0.85);
        let (hx, hy) = (area.w as f32 * 0.5, area.h as f32 * 0.5);
        let (cx, cy) = (area.x as f32 + hx, area.y as f32 + hy);
        let r = radius.min(hx).min(hy).max(0.0);
        for y in 0..ch {
            for x in 0..cw {
                let d = ref_sd_rounded_box(x as f32 + 0.5, y as f32 + 0.5, cx, cy, hx, hy, r);
                if d < 0.5 {
                    let cov = (0.5 - d).clamp(0.0, 1.0) * 0.85;
                    if cov > 0.001 {
                        blend_pixel(&mut ref_fill[(y * cw + x) as usize], [229, 184, 105], cov);
                    }
                }
            }
        }
        assert_eq!(fast_fill, ref_fill);

        let mut fast_stroke = vec![bg; (cw * ch) as usize];
        let mut ref_stroke = vec![bg; (cw * ch) as usize];
        stroke_rounded_rect(
            &mut fast_stroke,
            cw,
            ch,
            area,
            radius,
            stroke_px,
            [42, 48, 60],
            1.0,
        );
        for y in 0..ch {
            for x in 0..cw {
                let d = ref_sd_rounded_box(x as f32 + 0.5, y as f32 + 0.5, cx, cy, hx, hy, r);
                if d < 0.5 && d > -(stroke_px + 0.5) {
                    let cov = (0.5 - d)
                        .clamp(0.0, 1.0)
                        .min((d + stroke_px + 0.5).clamp(0.0, 1.0));
                    if cov > 0.001 {
                        blend_pixel(&mut ref_stroke[(y * cw + x) as usize], [42, 48, 60], cov);
                    }
                }
            }
        }
        assert_eq!(fast_stroke, ref_stroke);
    }
}
