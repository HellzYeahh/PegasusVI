//! Golden Hour. The waterfront stretches with the hero, while the sun and
//! Pegasus scale together to keep the silhouette clear of the palms and roofs.
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_BEZIER_SEGMENT, D2D1_COLOR_F, D2D1_FIGURE_BEGIN_FILLED,
    D2D1_FIGURE_END_CLOSED, D2D1_FILL_MODE_WINDING,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, ID2D1Factory, ID2D1GeometrySink, ID2D1PathGeometry,
};
use windows_numerics::{Matrix3x2, Vector2};

use super::widgets::{DrawCtx, mix, pt, rect};
use crate::theme::{
    BG_OBSIDIAN, BORDER_SUBTLE, CARD_BG, CARD_ELEVATED, GOLD, GOLD_BRIGHT, GOLD_DIM,
};

const SHORE: f32 = 247.0;

fn alpha(color: D2D1_COLOR_F, a: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F { a, ..color }
}

pub(super) fn paint(ctx: &mut DrawCtx<'_>, area: D2D_RECT_F, seconds: f32) {
    let sx = (area.right - area.left) / 1024.0;
    let sy = (area.bottom - area.top) / 350.0;
    if sx <= 0.0 || sy <= 0.0 {
        return;
    }

    // SAFETY: Clip in caller coordinates, then restore both pieces of target state below.
    let mut saved = Matrix3x2::identity();
    unsafe {
        ctx.rt.GetTransform(&mut saved);
        ctx.rt
            .PushAxisAlignedClip(&area, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
    }
    let origin = Matrix3x2::translation(area.left, area.top) * saved;
    let scene = Matrix3x2::scale(sx, sy) * origin;
    let sun = Matrix3x2::translation(701.0 * sx, 162.0 * sy) * origin;
    let r = (126.0 * sy).min(141.0 * sx);

    // SAFETY: All transforms are local values on the same active render target.
    unsafe { ctx.rt.SetTransform(&scene) };
    ctx.fill_linear_gradient_rounded(
        rect(0.0, 0.0, 1024.0, SHORE),
        0.0,
        CARD_BG,
        BORDER_SUBTLE,
        true,
    );
    ctx.fill_linear_gradient_rounded(
        rect(0.0, 144.0, 1024.0, SHORE),
        0.0,
        alpha(GOLD, 0.0),
        alpha(GOLD, 0.36),
        true,
    );

    unsafe { ctx.rt.SetTransform(&sun) };
    ctx.stroke_circle(0.0, 0.0, r * 1.22, alpha(GOLD, 0.40), 0.9);
    ctx.stroke_circle(0.0, 0.0, r * 1.10, alpha(GOLD_BRIGHT, 0.45), 0.9);
    ctx.fill_circle(0.0, 0.0, r, GOLD_BRIGHT);
    layer(ctx, BG_OBSIDIAN, |p| pegasus(p, r, seconds));

    unsafe { ctx.rt.SetTransform(&scene) };
    skyline(ctx);
    water(ctx, seconds);
    layer(ctx, BG_OBSIDIAN, |p| {
        p.curve(
            [640, 350],
            [
                [798, 310, 920, 285, 1024, 283],
                [1024, 283, 1024, 350, 1024, 350],
            ],
            pt,
        );
        palm(p, 938.0, 72.0, 1.0, 1.0, seconds);
        palm(p, 879.0, 195.0, 0.56, -1.0, seconds);
    });

    // Keep the title and Play controls quiet, with a soft transition into the light.
    ctx.fill_rect(rect(0.0, 0.0, 240.0, 350.0), BG_OBSIDIAN);
    ctx.fill_linear_gradient_rounded(
        rect(240.0, 0.0, 685.0, 350.0),
        0.0,
        BG_OBSIDIAN,
        alpha(BG_OBSIDIAN, 0.0),
        false,
    );
    unsafe {
        ctx.rt.SetTransform(&saved);
        ctx.rt.PopAxisAlignedClip();
    }
}

// Batch same-colour details into one winding fill, including disjoint windows and ripples.
struct Shapes<'a>(&'a ID2D1GeometrySink);

fn geometry(factory: &ID2D1Factory, draw: impl FnOnce(&Shapes<'_>)) -> Option<ID2D1PathGeometry> {
    // SAFETY: Only return successfully closed paths from the active factory.
    unsafe {
        let geo = factory.CreatePathGeometry().ok()?;
        let sink = geo.Open().ok()?;
        sink.SetFillMode(D2D1_FILL_MODE_WINDING);
        draw(&Shapes(&sink));
        sink.Close().ok()?;
        Some(geo)
    }
}

fn fill(ctx: &DrawCtx<'_>, color: D2D1_COLOR_F, geo: &ID2D1PathGeometry) {
    ctx.set_color(color);
    // SAFETY: Closed geometry and solid brush belong to this target's factory.
    unsafe { ctx.rt.FillGeometry(geo, ctx.brush, None) };
}

fn layer(ctx: &DrawCtx<'_>, color: D2D1_COLOR_F, draw: impl FnOnce(&Shapes<'_>)) {
    if let Some(geo) = geometry(ctx.factory, draw) {
        fill(ctx, color, &geo);
    }
}

impl Shapes<'_> {
    fn polygon(&self, points: &[Vector2]) {
        // SAFETY: Each shape supplies a nonempty contour on an open sink.
        unsafe {
            self.0.BeginFigure(points[0], D2D1_FIGURE_BEGIN_FILLED);
            self.0.AddLines(&points[1..]);
            self.0.EndFigure(D2D1_FIGURE_END_CLOSED);
        }
    }

    fn band(&self, x: f32, y: f32, w: f32, h: f32) {
        self.polygon(&[pt(x, y), pt(x + w, y), pt(x + w, y + h), pt(x, y + h)]);
    }

    fn curve<const N: usize>(
        &self,
        start: [i16; 2],
        curves: [[i16; 6]; N],
        map: impl Fn(f32, f32) -> Vector2,
    ) {
        let point = |x: i16, y: i16| map(f32::from(x), f32::from(y));
        let segments = curves.map(|[a, b, c, d, x, y]| D2D1_BEZIER_SEGMENT {
            point1: point(a, b),
            point2: point(c, d),
            point3: point(x, y),
        });
        // SAFETY: The sink is open and the segment array outlives AddBeziers.
        unsafe {
            self.0
                .BeginFigure(point(start[0], start[1]), D2D1_FIGURE_BEGIN_FILLED);
            self.0.AddBeziers(&segments);
            self.0.EndFigure(D2D1_FIGURE_END_CLOSED);
        }
    }
}

// Left edge, roof and width. Step the roofs down under the flight path.
const TOWERS: &[(i32, i32, i32)] = &[
    (289, 165, 30),
    (319, 108, 23),
    (342, 183, 19),
    (361, 135, 33),
    (394, 208, 45),
    (439, 135, 23),
    (462, 95, 41),
    (503, 178, 17),
    (520, 128, 40),
    (560, 213, 10),
    (570, 159, 26),
    (596, 201, 38),
    (634, 182, 18),
    (652, 216, 36),
    (688, 209, 54),
    (742, 190, 28),
    (770, 181, 23),
    (793, 221, 18),
    (811, 126, 40),
    (851, 178, 31),
    (882, 148, 35),
    (917, 102, 51),
    (968, 198, 56),
];

// Keep the geometry with the frame owner. Thread-local destructors can run
// during process teardown, too late to release Direct2D objects safely.
pub(super) struct Skyline {
    factory: ID2D1Factory,
    layers: Vec<(D2D1_COLOR_F, ID2D1PathGeometry)>,
}

impl Skyline {
    fn add(&mut self, color: D2D1_COLOR_F, draw: impl FnOnce(&Shapes<'_>)) {
        if let Some(path) = geometry(&self.factory, draw) {
            self.layers.push((color, path));
        }
    }
}

fn skyline(ctx: &mut DrawCtx<'_>) {
    if ctx
        .motion
        .skyline
        .as_ref()
        .is_none_or(|city| &city.factory != ctx.factory)
    {
        ctx.motion.skyline = Some(build_skyline(ctx.factory));
    }
    if let Some(city) = &ctx.motion.skyline {
        for (color, path) in &city.layers {
            fill(ctx, *color, path);
        }
    }
}

fn build_skyline(factory: &ID2D1Factory) -> Skyline {
    let mut city = Skyline {
        factory: factory.clone(),
        layers: Vec::with_capacity(6),
    };
    city.add(alpha(GOLD_BRIGHT, 0.20), |p| {
        for (x, y, w) in [
            (405, 110, 178),
            (475, 116, 129),
            (326, 166, 236),
            (573, 180, 182),
            (683, 174, 150),
            (807, 119, 139),
        ] {
            p.band(x as f32, y as f32, w as f32, 1.0);
        }
    });
    city.add(alpha(mix(CARD_BG, GOLD_DIM, 0.24), 0.65), |p| {
        for (x, y, w) in [
            (382, 157, 50),
            (422, 110, 31),
            (486, 154, 68),
            (527, 111, 15),
            (568, 184, 45),
            (643, 190, 49),
            (670, 180, 19),
            (689, 206, 56),
            (725, 185, 32),
            (752, 177, 29),
            (789, 188, 64),
            (845, 99, 20),
            (863, 151, 52),
            (961, 133, 39),
        ] {
            p.band(x as f32, y as f32, w as f32, SHORE - y as f32);
        }
    });
    city.add(CARD_BG, |p| {
        for &(x, y, w) in TOWERS {
            p.band(x as f32, y as f32, w as f32, SHORE - y as f32);
        }
        p.band(471.0, 66.0, 23.0, 32.0);
        p.band(477.0, 60.0, 11.0, 9.0);
        p.band(482.0, 41.0, 1.0, 20.0);
        p.band(821.0, 108.0, 22.0, 19.0);
        p.band(836.0, 91.0, 1.0, 20.0);
    });
    for bright in [false, true] {
        let light = if bright {
            alpha(GOLD_BRIGHT, 0.40)
        } else {
            alpha(GOLD, 0.14)
        };
        city.add(light, |p| {
            for &(x, y, w) in TOWERS {
                let edge = if x < 701 { x + w - 1 } else { x };
                if bright {
                    p.band(edge as f32, y as f32, 1.0, (230 - y) as f32 * 0.55);
                    p.band(x as f32, y as f32, w as f32, 0.9);
                }
                for row in (y + 5..228).step_by(10) {
                    for col in (x + 3..x + w - 5).step_by(10) {
                        let pane = (col * 7 + row * 3 + row / 10) % 13;
                        if pane > 1 && (pane == 2) == bright {
                            p.band(col as f32, row as f32, 6.0, 1.65);
                        }
                    }
                }
            }
            if !bright {
                for row in (68..96).step_by(9) {
                    p.band(473.0, row as f32, 8.0, 1.5);
                    p.band(484.0, row as f32, 8.0, 1.5);
                }
            }
        });
    }
    city.add(BG_OBSIDIAN, |p| {
        p.polygon(&[
            pt(240.0, 237.0),
            pt(380.0, 215.0),
            pt(646.0, 237.0),
            pt(947.0, 219.0),
            pt(1024.0, 206.0),
            pt(1024.0, SHORE),
            pt(240.0, SHORE),
        ]);
    });
    city
}

fn water(ctx: &DrawCtx<'_>, seconds: f32) {
    ctx.fill_linear_gradient_rounded(
        rect(0.0, SHORE, 1024.0, 350.0),
        0.0,
        CARD_ELEVATED,
        BG_OBSIDIAN,
        true,
    );
    layer(ctx, alpha(GOLD, 0.22), |p| {
        p.band(265.0, SHORE, 759.0, 1.0);
        p.band(318.0, 269.0, 209.0, 0.9);
        p.band(465.0, 284.0, 178.0, 0.8);
        p.band(781.0, 275.0, 239.0, 1.0);
        p.band(436.0, 309.0, 182.0, 0.7);
    });
    // The swell travels towards the foreground. Each band catches the light in turn.
    let wave = seconds * std::f32::consts::TAU / 15.0;
    for (start, opacity) in [(0, 0.56), (4, 0.37), (8, 0.21)] {
        let shine = (wave - start as f32 * 0.45).sin();
        layer(ctx, alpha(GOLD, opacity * (1.0 + 0.32 * shine)), |p| {
            for row in start..start + 4 {
                let y = 249.0 + row as f32 * 7.1;
                let mut x = 578 + (row * 17 % 37) - row * 4;
                while x < 815 - row * 6 {
                    let w = 5 + (x * 13 + row * 11) % 42;
                    let seed = x as f32 * 0.17 + row as f32 * 2.41;
                    let (swell, drift) = (wave - row as f32 * 0.45 + x as f32 * 0.034).sin_cos();
                    let glint = (wave * 1.5 + seed).sin();
                    let width = w as f32 * (0.93 + 0.38 * glint);
                    let left = x as f32 + 11.0 * drift + (w as f32 - width) * 0.5;
                    let top = y + swell * (1.5 + row as f32 * 0.12);
                    p.band(left, top, width, 1.45 + 0.75 * glint);
                    x += w + 8 + x % 17;
                }
            }
        });
    }
}

fn palm(p: &Shapes<'_>, x: f32, y: f32, s: f32, lean: f32, seconds: f32) {
    let gust = seconds * std::f32::consts::TAU / 15.0 + x * 0.04;
    let sway = s * 4.0 * gust.sin();
    p.curve(
        [-4, 0],
        [
            [-2, -3, 3, -3, 4, 0],
            [26, 44, 58, 165, 61, 240],
            [56, 240, 48, 240, 43, 240],
            [39, 154, 17, 63, -4, 0],
        ],
        |u, v| {
            let trunk = (u + (lean - 1.0) * v * 0.19) * s;
            pt(x + trunk + sway * (1.0 - v / 240.0).powi(2), y + v * s)
        },
    );

    // Sweep each frond along an arch, notching only its trailing edge.
    let crown = x + sway;
    for (span, drop, rise) in [
        (-119, -25, 32),
        (-131, 88, 47),
        (-89, 122, 50),
        (-15, 108, 38),
        (44, 105, 36),
        (109, 79, 44),
        (136, 0, 36),
        (111, -64, 27),
    ] {
        let dx = span as f32 * lean;
        let dy = drop as f32;
        let ripple = seconds * std::f32::consts::TAU / 10.0 + dx * 0.09;
        let bend = |lag: f32| 0.059 * (gust - lag).sin() + 0.041 * (ripple - 1.5 * lag).sin();
        let stem = bend(0.0);
        let tip = bend(0.48);
        let at = |t: f32, width: f32| {
            let arch = 4.0 * t * (1.0 - t);
            let u = dx * t - dx.signum() * dy * width * arch / 120.0;
            let v = dy * t + (width - rise as f32) * arch;
            // The tip follows the crown by just over a second.
            let flex = t * t * (stem + t * (tip - stem));
            pt(crown + s * (u + dy * flex), y + s * (v - dx * flex))
        };
        let mut leaf = [pt(crown, y); 21];
        for (i, point) in leaf[..=10].iter_mut().enumerate() {
            *point = at(i as f32 * 0.1, 0.0);
        }
        for i in 0..5 {
            let t = 0.91 - i as f32 * 0.16;
            leaf[11 + i * 2] = at(t - 0.12, 13.0);
            leaf[12 + i * 2] = at(t - 0.04, 26.0);
        }
        if dx < 0.0 {
            leaf.reverse();
        }
        p.polygon(&leaf);
    }
}

// Traced in the 256 × 256 coordinate system of assets/pegasus-logo.png.
// At time zero the three contours share the crest pose. Rotate the wings and
// tail as rigid groups so the feather gaps and proportions stay intact.
fn pegasus(p: &Shapes<'_>, r: f32, seconds: f32) {
    let phase = seconds * std::f32::consts::TAU / 10.0;
    let (rise, stroke) = phase.sin_cos();
    let lift = 5.0 * rise;
    let wing = 9.5_f32.to_radians() * (1.0 - stroke) * 0.5;
    let tail = 0.065 * (1.0 - stroke) + 0.035 * (2.0 * phase).sin();
    let scale = r * 0.00613;
    let project = |x: f32, y: f32| pt((x - 134.0) * scale, (y - 171.0) * scale - lift);
    let pivot = |cx: f32, cy: f32, angle: f32| {
        let (s, c) = angle.sin_cos();
        move |x: f32, y: f32| {
            let (dx, dy) = (x - cx, y - cy);
            project(cx + c * dx - s * dy, cy + s * dx + c * dy)
        }
    };

    p.curve(
        [56, 71],
        [
            [58, 68, 68, 61, 69, 57],
            [70, 54, 77, 53, 77, 49],
            [76, 47, 76, 44, 77, 43],
            [79, 45, 80, 47, 83, 48],
            [82, 46, 83, 43, 83, 41],
            [85, 43, 87, 45, 87, 47],
            [87, 43, 89, 41, 93, 41],
            [91, 43, 89, 43, 88, 45],
            [93, 42, 95, 43, 99, 43],
            [98, 45, 94, 45, 93, 47],
            [100, 45, 107, 52, 113, 48],
            [110, 53, 104, 52, 98, 51],
            [103, 53, 111, 52, 117, 57],
            [113, 55, 110, 55, 106, 55],
            [112, 56, 116, 61, 118, 64],
            [114, 62, 112, 59, 106, 58],
            [112, 60, 112, 68, 120, 70],
            [113, 70, 110, 69, 107, 67],
            [109, 71, 117, 70, 119, 79],
            [117, 76, 114, 75, 109, 73],
            [113, 75, 113, 80, 121, 83],
            [117, 84, 115, 82, 111, 82],
            [117, 83, 119, 85, 119, 88],
            [117, 86, 115, 86, 111, 85],
            [118, 88, 117, 92, 122, 96],
            [130, 101, 140, 101, 151, 99],
            [161, 98, 171, 96, 180, 105],
            [186, 111, 188, 118, 188, 129],
            [188, 137, 188, 140, 198, 143],
            [202, 144, 205, 141, 206, 145],
            [209, 153, 214, 161, 221, 164],
            [223, 166, 218, 166, 222, 169],
            [229, 169, 231, 173, 229, 179],
            [225, 178, 222, 175, 218, 172],
            [211, 167, 210, 159, 204, 155],
            [198, 148, 193, 152, 182, 149],
            [160, 144, 163, 131, 149, 133],
            [160, 135, 155, 142, 185, 151],
            [192, 152, 192, 160, 201, 165],
            [203, 167, 198, 168, 204, 170],
            [211, 170, 210, 176, 209, 180],
            [204, 180, 201, 174, 198, 172],
            [193, 168, 190, 159, 185, 156],
            [178, 151, 156, 149, 147, 137],
            [136, 144, 115, 142, 101, 140],
            [96, 147, 76, 138, 68, 141],
            [64, 143, 59, 147, 56, 153],
            [55, 155, 54, 152, 52, 155],
            [50, 157, 53, 157, 53, 160],
            [53, 163, 48, 165, 43, 166],
            [44, 161, 44, 159, 46, 156],
            [48, 154, 48, 152, 49, 150],
            [52, 146, 58, 143, 62, 136],
            [65, 131, 81, 134, 91, 129],
            [67, 135, 64, 116, 53, 122],
            [46, 125, 41, 129, 36, 134],
            [37, 140, 30, 141, 26, 141],
            [27, 134, 31, 132, 34, 127],
            [36, 123, 49, 118, 54, 115],
            [60, 112, 66, 118, 74, 119],
            [75, 119, 75, 125, 78, 128],
            [75, 118, 72, 112, 79, 99],
            [78, 88, 85, 84, 84, 73],
            [76, 76, 75, 73, 68, 79],
            [66, 83, 62, 81, 61, 79],
            [58, 80, 55, 78, 56, 71],
        ],
        project,
    );
    p.curve(
        [115, 94],
        [
            [122, 86, 121, 74, 118, 69],
            [124, 49, 163, 55, 188, 32],
            [183, 45, 163, 51, 149, 58],
            [165, 52, 180, 46, 186, 40],
            [183, 49, 164, 55, 159, 58],
            [168, 56, 173, 53, 179, 50],
            [177, 55, 174, 57, 169, 58],
            [149, 58, 129, 57, 125, 77],
            [130, 58, 149, 61, 169, 59],
            [185, 59, 202, 58, 213, 51],
            [209, 60, 188, 65, 165, 65],
            [183, 67, 198, 63, 209, 59],
            [201, 68, 180, 70, 159, 71],
            [176, 74, 192, 68, 204, 66],
            [195, 76, 173, 77, 151, 78],
            [163, 81, 178, 77, 186, 76],
            [180, 83, 155, 84, 144, 84],
            [151, 85, 157, 85, 162, 85],
            [162, 89, 155, 89, 145, 89],
            [148, 90, 154, 90, 158, 90],
            [156, 94, 149, 93, 146, 93],
            [148, 94, 152, 95, 154, 97],
            [151, 98, 149, 98, 146, 97],
            [148, 99, 150, 99, 151, 101],
            [139, 114, 115, 120, 108, 109],
        ],
        pivot(111.0, 107.0, wing),
    );
    p.curve(
        [178, 105],
        [
            [191, 108, 194, 92, 211, 98],
            [218, 100, 217, 106, 227, 102],
            [231, 102, 233, 103, 236, 106],
            [230, 103, 224, 105, 219, 105],
            [224, 108, 230, 102, 235, 108],
            [237, 110, 238, 110, 241, 111],
            [235, 113, 234, 107, 227, 108],
            [235, 110, 235, 113, 242, 113],
            [240, 117, 234, 113, 231, 113],
            [235, 114, 236, 116, 241, 115],
            [234, 118, 232, 114, 227, 114],
            [229, 116, 230, 117, 232, 118],
            [227, 118, 227, 115, 223, 115],
            [214, 117, 213, 107, 202, 106],
            [208, 109, 212, 112, 215, 118],
            [211, 114, 208, 109, 204, 109],
            [208, 111, 210, 115, 214, 118],
            [206, 115, 208, 109, 201, 109],
            [194, 110, 192, 113, 183, 109],
            [181, 109, 179, 109, 178, 108],
        ],
        pivot(180.0, 106.0, tail),
    );
}
