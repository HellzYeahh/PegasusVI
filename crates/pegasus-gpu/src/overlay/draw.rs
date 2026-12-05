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
    let r = r.min(hx).min(hy).max(0.0);
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
}

/// Draws an anti-aliased filled rounded rectangle.
#[allow(clippy::too_many_arguments)]
pub fn fill_rounded_rect(
    pixels: &mut [[u8; 3]],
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

    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let row = (y * cw) as usize;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, r);
            if d < 0.5 {
                let cov = (0.5 - d).clamp(0.0, 1.0) * alpha;
                if cov > 0.001 {
                    blend_pixel(&mut pixels[row + x as usize], colour, cov);
                }
            }
        }
    }
}

/// Draws an anti-aliased rounded rectangle outline of thickness `stroke_px`.
#[allow(clippy::too_many_arguments)]
pub fn stroke_rounded_rect(
    pixels: &mut [[u8; 3]],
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

    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let row = (y * cw) as usize;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, r);
            // Stroke spans inside edge [ -stroke_px, 0 ].
            if d < 0.5 && d > -(stroke_px + 0.5) {
                let outer = (0.5 - d).clamp(0.0, 1.0);
                let inner = (d + stroke_px + 0.5).clamp(0.0, 1.0);
                let cov = outer.min(inner) * alpha;
                if cov > 0.001 {
                    blend_pixel(&mut pixels[row + x as usize], colour, cov);
                }
            }
        }
    }
}

/// Draws a soft drop shadow behind an elevated rounded surface (e.g. dropdown popup).
#[allow(clippy::too_many_arguments)]
pub fn draw_drop_shadow(
    pixels: &mut [[u8; 3]],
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

    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let row = (y * cw) as usize;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, r);
            if d < spread {
                let t = (1.0 - (d.max(0.0) / spread)).clamp(0.0, 1.0);
                let cov = t * t * max_alpha;
                if cov > 0.001 {
                    blend_pixel(&mut pixels[row + x as usize], [2, 3, 5], cov);
                }
            }
        }
    }
}

/// Draws a horizontal three-stop gradient bar (used for the top Obsidian & Gold accent).
pub fn fill_gradient_bar(
    pixels: &mut [[u8; 3]],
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
    for x in x0..x1 {
        let t = (x - x0) as f32 / span;
        let colour = if t <= 0.5 {
            lerp_rgb(left, mid, t * 2.0)
        } else {
            lerp_rgb(mid, right, (t - 0.5) * 2.0)
        };
        for y in y0..y1 {
            pixels[(y * cw + x) as usize] = colour;
        }
    }
}

/// Draws an anti-aliased line segment of thickness `thickness` pixels.
#[allow(clippy::too_many_arguments)]
pub fn draw_line(
    pixels: &mut [[u8; 3]],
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

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row = (y * cw) as usize;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let dist = if len2 <= 1e-6 {
                (px - x0).hypot(py - y0)
            } else {
                let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
                (px - (x0 + t * dx)).hypot(py - (y0 + t * dy))
            };
            let cov = (half + 0.5 - dist).clamp(0.0, 1.0) * alpha;
            if cov > 0.001 {
                blend_pixel(&mut pixels[row + x as usize], colour, cov);
            }
        }
    }
}

/// Draws a crisp anti-aliased dropdown chevron (`up == false` points down `v`).
#[allow(clippy::too_many_arguments)]
pub fn draw_chevron(
    pixels: &mut [[u8; 3]],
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
        draw_line(pixels, cw, ch, cx - half_w, cy + half_h, cx, cy - half_h, stroke, colour, 1.0);
        draw_line(pixels, cw, ch, cx, cy - half_h, cx + half_w, cy + half_h, stroke, colour, 1.0);
    } else {
        draw_line(pixels, cw, ch, cx - half_w, cy - half_h, cx, cy + half_h, stroke, colour, 1.0);
        draw_line(pixels, cw, ch, cx, cy + half_h, cx + half_w, cy - half_h, stroke, colour, 1.0);
    }
}

/// Draws a crisp anti-aliased `×` icon centered at `(cx, cy)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_close_x(
    pixels: &mut [[u8; 3]],
    cw: u32,
    ch: u32,
    cx: f32,
    cy: f32,
    size: f32,
    colour: [u8; 3],
) {
    let half = size * 0.42;
    let stroke = (size * 0.16).clamp(1.4, 2.4);
    draw_line(pixels, cw, ch, cx - half, cy - half, cx + half, cy + half, stroke, colour, 1.0);
    draw_line(pixels, cw, ch, cx + half, cy - half, cx - half, cy + half, stroke, colour, 1.0);
}

/// Draws a crisp anti-aliased checkmark centered at `(cx, cy)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_checkmark(
    pixels: &mut [[u8; 3]],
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
    draw_line(pixels, cw, ch, x0, y0, x1, y1, stroke, colour, 1.0);
    draw_line(pixels, cw, ch, x1, y1, x2, y2, stroke, colour, 1.0);
}

/// Draws a smooth anti-aliased rolling sparkline area + trace graph inside `rect`.
#[allow(clippy::too_many_arguments)]
pub fn draw_sparkline(
    pixels: &mut [[u8; 3]],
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
                blend_pixel(&mut pixels[row + x as usize], [56, 64, 78], 0.45);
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
                .len()
                .checked_sub(1 + back)
                .and_then(|k| samples.get(k))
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
            blend_pixel(&mut pixels[(py as u32 * cw + px as u32) as usize], line_colour, alpha);
        }
    }

    // Crisp anti-aliased top trace curve.
    for dx in 1..w {
        if let (Some(y0), Some(y1)) = (ys[dx - 1], ys[dx]) {
            let x0 = (inner.x + dx as i32 - 1) as f32;
            let x1 = (inner.x + dx as i32) as f32;
            draw_line(pixels, cw, ch, x0, y0, x1, y1, 1.6, line_colour, 0.96);
        }
    }
}
