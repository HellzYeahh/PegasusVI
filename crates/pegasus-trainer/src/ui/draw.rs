//! Clean-room 2D SDF vector drawing primitives onto flat RGB8 byte buffers.

use super::font::{self, FontFace};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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

    #[inline]
    pub const fn right(self) -> i32 {
        self.x + self.w
    }

    #[inline]
    pub const fn bottom(self) -> i32 {
        self.y + self.h
    }

    #[inline]
    pub const fn contains(self, px: i32, py: i32) -> bool {
        px >= self.x && px < self.x + self.w && py >= self.y && py < self.y + self.h
    }

    pub fn scaled(self, s: f32) -> Self {
        Self {
            x: (self.x as f32 * s).round() as i32,
            y: (self.y as f32 * s).round() as i32,
            w: (self.w as f32 * s).round().max(1.0) as i32,
            h: (self.h as f32 * s).round().max(1.0) as i32,
        }
    }
}

/// Flat row-major RGB8 surface (`width * height * 3` bytes) ready for host upload.
#[derive(Clone)]
pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl Surface {
    pub fn new(width: u32, height: u32, bg: [u8; 3]) -> Self {
        let mut surf = Self {
            width: 0,
            height: 0,
            rgb: Vec::new(),
        };
        surf.reset(width, height, bg);
        surf
    }

    /// Reuses this surface's backing RGB allocation when dimensions match,
    /// resizing only when the panel geometry changes, and clears all pixels to `bg`.
    pub fn reset(&mut self, width: u32, height: u32, bg: [u8; 3]) {
        let bytes = (width as usize) * (height as usize) * 3;
        self.width = width;
        self.height = height;
        if self.rgb.len() != bytes {
            self.rgb.resize(bytes, 0);
        }
        for px in self.rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
    }

    #[inline]
    fn blend_at(&mut self, x: u32, y: u32, col: [u8; 3], alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 0.002 {
            return;
        }
        let idx = ((y * self.width + x) as usize) * 3;
        if a >= 0.998 {
            self.rgb[idx] = col[0];
            self.rgb[idx + 1] = col[1];
            self.rgb[idx + 2] = col[2];
        } else {
            let inv = 1.0 - a;
            self.rgb[idx] = (f32::from(self.rgb[idx]) * inv + f32::from(col[0]) * a).round() as u8;
            self.rgb[idx + 1] =
                (f32::from(self.rgb[idx + 1]) * inv + f32::from(col[1]) * a).round() as u8;
            self.rgb[idx + 2] =
                (f32::from(self.rgb[idx + 2]) * inv + f32::from(col[2]) * a).round() as u8;
        }
    }

    pub fn fill_rect(&mut self, rect: Rect, col: [u8; 3], alpha: f32) {
        if rect.w <= 0 || rect.h <= 0 || alpha <= 0.002 {
            return;
        }
        let x0 = rect.x.max(0) as u32;
        let y0 = rect.y.max(0) as u32;
        let x1 = rect.right().min(self.width as i32).max(0) as u32;
        let y1 = rect.bottom().min(self.height as i32).max(0) as u32;
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        if alpha >= 0.998 {
            let stride = self.width as usize * 3;
            let start_b = x0 as usize * 3;
            let end_b = x1 as usize * 3;
            for y in y0..y1 {
                let row = y as usize * stride;
                for px in self.rgb[row + start_b..row + end_b].chunks_exact_mut(3) {
                    px.copy_from_slice(&col);
                }
            }
            return;
        }
        for y in y0..y1 {
            for x in x0..x1 {
                self.blend_at(x, y, col, alpha);
            }
        }
    }

    pub fn fill_gradient_h(&mut self, rect: Rect, left: [u8; 3], mid: [u8; 3], right: [u8; 3]) {
        if rect.w <= 0 || rect.h <= 0 {
            return;
        }
        let x0 = rect.x.max(0) as u32;
        let y0 = rect.y.max(0) as u32;
        let x1 = rect.right().min(self.width as i32).max(0) as u32;
        let y1 = rect.bottom().min(self.height as i32).max(0) as u32;
        let span = rect.w.max(1) as f32;
        for x in x0..x1 {
            let t = ((x as i32 - rect.x) as f32 / span).clamp(0.0, 1.0);
            let c = if t < 0.5 {
                lerp_rgb(left, mid, t * 2.0)
            } else {
                lerp_rgb(mid, right, (t - 0.5) * 2.0)
            };
            for y in y0..y1 {
                self.blend_at(x, y, c, 1.0);
            }
        }
    }

    pub fn fill_rounded(&mut self, rect: Rect, radius: f32, col: [u8; 3], alpha: f32) {
        if rect.w <= 0 || rect.h <= 0 || alpha <= 0.002 {
            return;
        }
        let x0 = (rect.x - 1).max(0) as u32;
        let y0 = (rect.y - 1).max(0) as u32;
        let x1 = (rect.right() + 1).min(self.width as i32).max(0) as u32;
        let y1 = (rect.bottom() + 1).min(self.height as i32).max(0) as u32;
        let hx = rect.w as f32 * 0.5;
        let hy = rect.h as f32 * 0.5;
        let cx = rect.x as f32 + hx;
        let cy = rect.y as f32 + hy;
        let r = radius.min(hx).min(hy).max(0.0);

        let y_in0 = ((rect.y as f32 + r + 1.5).ceil() as i32).clamp(y0 as i32, y1 as i32) as u32;
        let y_in1 =
            ((rect.bottom() as f32 - r - 1.5).floor() as i32).clamp(y_in0 as i32, y1 as i32) as u32;
        let x_in0 = (rect.x + 1).clamp(x0 as i32, x1 as i32) as u32;
        let x_in1 = (rect.right() - 1).clamp(x_in0 as i32, x1 as i32) as u32;

        for y in y0..y1 {
            let py = y as f32 + 0.5;
            if y >= y_in0 && y < y_in1 && x_in0 < x_in1 {
                for x in x0..x_in0 {
                    let d = sd_rounded_box(x as f32 + 0.5, py, cx, cy, hx, hy, r);
                    if d < 0.5 {
                        self.blend_at(x, y, col, (0.5 - d).clamp(0.0, 1.0) * alpha);
                    }
                }
                if alpha >= 0.998 {
                    let row = y as usize * self.width as usize * 3;
                    for px in self.rgb[row + x_in0 as usize * 3..row + x_in1 as usize * 3]
                        .chunks_exact_mut(3)
                    {
                        px.copy_from_slice(&col);
                    }
                } else {
                    for x in x_in0..x_in1 {
                        self.blend_at(x, y, col, alpha);
                    }
                }
                for x in x_in1..x1 {
                    let d = sd_rounded_box(x as f32 + 0.5, py, cx, cy, hx, hy, r);
                    if d < 0.5 {
                        self.blend_at(x, y, col, (0.5 - d).clamp(0.0, 1.0) * alpha);
                    }
                }
            } else {
                for x in x0..x1 {
                    let d = sd_rounded_box(x as f32 + 0.5, py, cx, cy, hx, hy, r);
                    if d < 0.5 {
                        self.blend_at(x, y, col, (0.5 - d).clamp(0.0, 1.0) * alpha);
                    }
                }
            }
        }
    }

    pub fn stroke_rounded(
        &mut self,
        rect: Rect,
        radius: f32,
        stroke: f32,
        col: [u8; 3],
        alpha: f32,
    ) {
        if rect.w <= 0 || rect.h <= 0 || stroke <= 0.0 || alpha <= 0.002 {
            return;
        }
        let pad = stroke.ceil() as i32 + 1;
        let x0 = (rect.x - pad).max(0) as u32;
        let y0 = (rect.y - pad).max(0) as u32;
        let x1 = (rect.right() + pad).min(self.width as i32).max(0) as u32;
        let y1 = (rect.bottom() + pad).min(self.height as i32).max(0) as u32;
        let hx = rect.w as f32 * 0.5;
        let hy = rect.h as f32 * 0.5;
        let cx = rect.x as f32 + hx;
        let cy = rect.y as f32 + hy;
        let r = radius.min(hx).min(hy).max(0.0);

        let margin = r.max(stroke) + 1.5;
        let hx0 = ((rect.x as f32 + margin).ceil() as i32).clamp(x0 as i32, x1 as i32) as u32;
        let hx1 =
            ((rect.right() as f32 - margin).floor() as i32).clamp(hx0 as i32, x1 as i32) as u32;
        let hy0 = ((rect.y as f32 + margin).ceil() as i32).clamp(y0 as i32, y1 as i32) as u32;
        let hy1 =
            ((rect.bottom() as f32 - margin).floor() as i32).clamp(hy0 as i32, y1 as i32) as u32;

        for y in y0..y1 {
            let py = y as f32 + 0.5;
            if y >= hy0 && y < hy1 && hx0 < hx1 {
                for x in x0..hx0 {
                    self.stroke_px(x, y, py, cx, cy, hx, hy, r, stroke, col, alpha);
                }
                for x in hx1..x1 {
                    self.stroke_px(x, y, py, cx, cy, hx, hy, r, stroke, col, alpha);
                }
            } else {
                for x in x0..x1 {
                    self.stroke_px(x, y, py, cx, cy, hx, hy, r, stroke, col, alpha);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn stroke_px(
        &mut self,
        x: u32,
        y: u32,
        py: f32,
        cx: f32,
        cy: f32,
        hx: f32,
        hy: f32,
        r: f32,
        stroke: f32,
        col: [u8; 3],
        alpha: f32,
    ) {
        let d = sd_rounded_box(x as f32 + 0.5, py, cx, cy, hx, hy, r);
        if d < 0.5 && d > -(stroke + 0.5) {
            let cov = (0.5 - d)
                .clamp(0.0, 1.0)
                .min((d + stroke + 0.5).clamp(0.0, 1.0))
                * alpha;
            if cov > 0.002 {
                self.blend_at(x, y, col, cov);
            }
        }
    }

    pub fn draw_text(&mut self, x: i32, y: i32, face: FontFace, px: u32, text: &str, col: [u8; 3]) {
        if text.is_empty() {
            return;
        }
        let run = font::rasterize(face, px, text);
        let cw = self.width as i32;
        let ch = self.height as i32;
        for gy in 0..run.height as i32 {
            let dy = y + gy;
            if dy < 0 || dy >= ch {
                continue;
            }
            let src_row = (gy as u32 * run.width) as usize;
            for gx in 0..run.width as i32 {
                let dx = x + gx;
                if dx < 0 || dx >= cw {
                    continue;
                }
                let a = run.alpha[src_row + gx as usize];
                if a > 0 {
                    self.blend_at(dx as u32, dy as u32, col, f32::from(a) / 255.0);
                }
            }
        }
    }
}

#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    (qx.max(0.0).hypot(qy.max(0.0))) + qx.max(qy).min(0.0) - r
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
