//! PlayStation DualSense/DualShock vector prompt synthesis.
//!
//! Rewrites recognized Xbox icon sprites in-place inside the title's Scaleform
//! button-icon movie without adding new shape character IDs:
//! - Face buttons (`A/B/X/Y`) -> hollow Cross, Circle, Square, Triangle symbols
//!   preserving each stock disc and letter color.
//! - Bumpers (`LB/RB`) and Triggers (`LT/RT`) -> rounded capsule tags (`L1/R1`,
//!   `L2/R2`) with contrast-verified fills and crisp inner borders.
//! - Stick clicks (`LS/RS`) -> plain circular discs labeled `L3/R3`.
//! - `View` -> tapered bowed touchpad silhouette with contrasting inner rim.
//! - `Menu` -> three-bar + vertical capsule Options silhouette.
//! - D-pad -> four directional arrows with highlighted active directions.
//! - Directional stick icons stay unmodified.

use std::collections::HashMap;
use std::f64::consts;

use pegasus_core::pad::PadControl;
use pegasus_formats::gfx::{self, Contour, Edge, Movie, Point, ShapeBody};

use super::{
    CELL_SIZE_TWIPS, EmCoord, GlyphOutline, ParsedIconSheet, PromptError, lookup_controls,
    parse_icon_sheet,
};

/// Floating-point twip coordinate (Y down) prior to integer rounding.
type Vec2 = [f64; 2];

const CELL_CENTER: Vec2 = [CELL_SIZE_TWIPS as f64 * 0.5, CELL_SIZE_TWIPS as f64 * 0.5];

/// Stock letter height as a fraction of its circular button disc (Series 1.0.2.1).
const STOCK_LETTER_DISC_RATIO: f64 = 0.46;

/// PlayStation face glyph dimensions `(outer_span_ratio, stroke_ratio)` relative to disc diameter.
const SPEC_CROSS: (f64, f64) = (0.63, 0.12);
const SPEC_CIRCLE: (f64, f64) = (0.715, 0.105);
const SPEC_SQUARE: (f64, f64) = (0.62, 0.10);
const SPEC_TRIANGLE: (f64, f64) = (0.755, 0.12);
const TRIANGLE_ASPECT: f64 = 0.90;
/// Upward optical shift (fraction of triangle height) to center visual mass inside the disc.
const TRIANGLE_OPTICAL_LIFT: f64 = 0.11;

/// Stick click (`L3`/`R3`) lettering area relative to disc diameter `(width, height)`.
const STICK_TEXT_BOX: (f64, f64) = (0.71, 0.46);

/// Touchpad trapezoid geometry relative to frame minimum span.
const TP_TOP_SPAN: f64 = 1.20;
const TP_BOTTOM_SPAN: f64 = 1.00;
const TP_HEIGHT_SPAN: f64 = 0.50;
const TP_BOTTOM_SAG: f64 = 0.06;
const TP_RIM_RATIO: f64 = 0.06;

/// Options icon geometry relative to frame minimum span.
const OPT_PILL_W: f64 = 0.32;
const OPT_PILL_H: f64 = 0.544;
const OPT_BAR_W: f64 = 0.48;
const OPT_BAR_THICK: f64 = 0.096;
const OPT_BAR_GAP: f64 = 0.08;
const OPT_SECTION_GAP: f64 = 0.112;

/// Shoulder/trigger capsule tag proportions.
const TAG_TEXT_HEIGHT_RATIO: f64 = 0.56;
const TAG_TEXT_WIDTH_RATIO: f64 = 0.76;
const TAG_ASPECT: f64 = 1.20;
const TAG_RADIUS_RATIO: f64 = 0.20;
const TAG_BORDER_RATIO: f64 = 0.09;
const BUMPER_SCALE_BOOST: f64 = 1.50;

/// D-pad directional arrow geometry and fill colors.
const DPAD_ARM_REACH: f64 = 0.45;
const DPAD_ARM_WIDTH: f64 = 0.28;
const DPAD_TIP_GAP: f64 = 0.05;
const DPAD_ACTIVE_RGBA: [u8; 4] = [0xff, 0xff, 0xff, 0xff];
const DPAD_INACTIVE_RGBA: [u8; 4] = [0x8a, 0x8a, 0x8a, 0xff];

/// Minimum BT.709 luma separation required between tag fill and lettering.
const MIN_LUMA_CONTRAST: f64 = 96.0;

/// Cardinal D-pad ordering (clockwise from top).
const DPAD_CARDINALS: [PadControl; 4] = {
    use PadControl as P;
    [P::Up, P::Right, P::Down, P::Left]
};

/// Axis-aligned floating-point rectangle in twips.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RectF {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

impl RectF {
    fn from_center_extent(center: Vec2, width: f64, height: f64) -> Self {
        let hw = width * 0.5;
        let hh = height * 0.5;
        Self {
            left: center[0] - hw,
            top: center[1] - hh,
            right: center[0] + hw,
            bottom: center[1] + hh,
        }
    }

    fn width(self) -> f64 {
        self.right - self.left
    }

    fn height(self) -> f64 {
        self.bottom - self.top
    }

    fn min_side(self) -> f64 {
        self.width().min(self.height())
    }

    fn center(self) -> Vec2 {
        [
            (self.left + self.right) * 0.5,
            (self.top + self.bottom) * 0.5,
        ]
    }
}

/// Face button glyph variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaceGlyph {
    CrossMark,
    CircleRing,
    SquareBox,
    TriangleFrame,
}

/// Transformation plan for a single PlayStation icon sprite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IconPlan {
    Face(FaceGlyph),
    ShoulderTag(&'static str),
    TriggerTag(&'static str),
    StickClick(&'static str),
    Touchpad,
    Options,
    DirectionalPad(&'static [PadControl]),
}

fn classify_controls(ctrls: &'static [PadControl]) -> Option<IconPlan> {
    use PadControl as P;
    match ctrls {
        [P::A] => Some(IconPlan::Face(FaceGlyph::CrossMark)),
        [P::B] => Some(IconPlan::Face(FaceGlyph::CircleRing)),
        [P::X] => Some(IconPlan::Face(FaceGlyph::SquareBox)),
        [P::Y] => Some(IconPlan::Face(FaceGlyph::TriangleFrame)),
        [P::LeftShoulder] => Some(IconPlan::ShoulderTag("L1")),
        [P::RightShoulder] => Some(IconPlan::ShoulderTag("R1")),
        [P::LeftTrigger] => Some(IconPlan::TriggerTag("L2")),
        [P::RightTrigger] => Some(IconPlan::TriggerTag("R2")),
        [P::LeftStick] => Some(IconPlan::StickClick("L3")),
        [P::RightStick] => Some(IconPlan::StickClick("R3")),
        [P::View] => Some(IconPlan::Touchpad),
        [P::Menu] => Some(IconPlan::Options),
        slice
            if !slice.is_empty()
                && slice
                    .iter()
                    .all(|c| matches!(c, P::Up | P::Down | P::Left | P::Right)) =>
        {
            Some(IconPlan::DirectionalPad(slice))
        }
        _ => None,
    }
}

/// Twice the signed shoelace area of a polygon in Y-down coordinates (> 0 means clockwise).
fn signed_double_area(verts: &[Vec2]) -> f64 {
    let n = verts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let p = verts[i];
        let q = verts[(i + 1) % n];
        sum += p[0] * q[1] - q[0] * p[1];
    }
    sum
}

/// Builds a closed polygonal contour wound clockwise (`solid = true`) or counter-clockwise.
fn make_polygon(verts: &[Vec2], solid: bool) -> Contour<Vec2> {
    let mut ordered = verts.to_vec();
    let is_cw = signed_double_area(&ordered) > 0.0;
    if is_cw != solid {
        ordered.reverse();
    }
    let origin = ordered[0];
    let mut segs = Vec::with_capacity(ordered.len());
    for &v in &ordered[1..] {
        segs.push(Edge::Line(v));
    }
    segs.push(Edge::Line(origin));
    Contour {
        start: origin,
        edges: segs,
    }
}

/// Approximates a circle using 8 quadratic Bezier arcs, clockwise when `solid` is true.
fn make_circle(center: Vec2, radius: f64, solid: bool) -> Contour<Vec2> {
    const SEGMENTS: usize = 8;
    let dir = if solid { 1.0 } else { -1.0 };
    let arc_step = (consts::TAU / SEGMENTS as f64) * dir;
    let ctrl_radius = radius / (arc_step * 0.5).cos();

    let polar =
        |angle: f64, r: f64| -> Vec2 { [center[0] + r * angle.cos(), center[1] + r * angle.sin()] };

    let origin = polar(0.0, radius);
    let mut segs = Vec::with_capacity(SEGMENTS);
    for seg in 1..=SEGMENTS {
        let mid_angle = (seg as f64 - 0.5) * arc_step;
        let end_pt = if seg == SEGMENTS {
            origin
        } else {
            polar(seg as f64 * arc_step, radius)
        };
        segs.push(Edge::Curve {
            control: polar(mid_angle, ctrl_radius),
            to: end_pt,
        });
    }
    Contour {
        start: origin,
        edges: segs,
    }
}

/// Builds a clockwise rounded rectangle centered at `center` with half-extents `(hw, hh)`.
fn make_rounded_rect(center: Vec2, hw: f64, hh: f64, radius: f64) -> Contour<Vec2> {
    let x0 = center[0] - hw;
    let x1 = center[0] + hw;
    let y0 = center[1] - hh;
    let y1 = center[1] + hh;
    let r = radius.max(0.0);
    let origin = [x0 + r, y0];
    Contour {
        start: origin,
        edges: vec![
            Edge::Line([x1 - r, y0]),
            Edge::Curve {
                control: [x1, y0],
                to: [x1, y0 + r],
            },
            Edge::Line([x1, y1 - r]),
            Edge::Curve {
                control: [x1, y1],
                to: [x1 - r, y1],
            },
            Edge::Line([x0 + r, y1]),
            Edge::Curve {
                control: [x0, y1],
                to: [x0, y1 - r],
            },
            Edge::Line([x0, y0 + r]),
            Edge::Curve {
                control: [x0, y0],
                to: origin,
            },
        ],
    }
}

/// Reverses a contour's traversal direction so a clockwise fill becomes a hole contour.
fn invert_winding(src: &Contour<Vec2>) -> Contour<Vec2> {
    let mut anchors = Vec::with_capacity(src.edges.len() + 1);
    anchors.push(src.start);
    for &seg in &src.edges {
        let end = match seg {
            Edge::Line(p) | Edge::Curve { to: p, .. } => p,
        };
        anchors.push(end);
    }

    let mut rev_edges = Vec::with_capacity(src.edges.len());
    for (idx, &seg) in src.edges.iter().enumerate().rev() {
        let prev_anchor = anchors[idx];
        let flipped = match seg {
            Edge::Line(_) => Edge::Line(prev_anchor),
            Edge::Curve { control: c, .. } => Edge::Curve {
                control: c,
                to: prev_anchor,
            },
        };
        rev_edges.push(flipped);
    }
    Contour {
        start: *anchors.last().unwrap_or(&src.start),
        edges: rev_edges,
    }
}

/// Builds a two-contour annular band from an outer contour and a strictly inset inner contour.
fn make_border_band(outer: Contour<Vec2>, inner: &Contour<Vec2>) -> Vec<Contour<Vec2>> {
    vec![outer, invert_winding(inner)]
}

/// Computes the 3 outer vertices of an optically centered equilateral-style PlayStation triangle.
fn build_triangle_vertices(center: Vec2, width: f64) -> [Vec2; 3] {
    let height = width * TRIANGLE_ASPECT;
    let cx = center[0];
    let cy = center[1] - height * TRIANGLE_OPTICAL_LIFT;
    let hw = width * 0.5;
    let hh = height * 0.5;
    [[cx, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]]
}

/// Insets a triangle evenly along every edge by perpendicular distance `margin` via incenter scaling.
fn inset_triangle(tri: [Vec2; 3], margin: f64) -> [Vec2; 3] {
    let dist = |p: Vec2, q: Vec2| (p[0] - q[0]).hypot(p[1] - q[1]);
    let [a, b, c] = tri;
    let opp = [dist(b, c), dist(c, a), dist(a, b)];
    let perim = opp[0] + opp[1] + opp[2];
    let incenter = [
        (opp[0] * a[0] + opp[1] * b[0] + opp[2] * c[0]) / perim,
        (opp[0] * a[1] + opp[1] * b[1] + opp[2] * c[1]) / perim,
    ];
    let inradius = signed_double_area(&tri).abs() / perim;
    let factor = (inradius - margin) / inradius;
    tri.map(|v| {
        [
            incenter[0] + (v[0] - incenter[0]) * factor,
            incenter[1] + (v[1] - incenter[1]) * factor,
        ]
    })
}

/// Generates vector contours for one PlayStation face glyph centered at `center`.
fn build_face_glyph(kind: FaceGlyph, center: Vec2, disc_diam: f64) -> Vec<Contour<Vec2>> {
    let (size_ratio, stroke_ratio) = match kind {
        FaceGlyph::CrossMark => SPEC_CROSS,
        FaceGlyph::CircleRing => SPEC_CIRCLE,
        FaceGlyph::SquareBox => SPEC_SQUARE,
        FaceGlyph::TriangleFrame => SPEC_TRIANGLE,
    };
    let span = size_ratio * disc_diam;
    let stroke = stroke_ratio * disc_diam;

    match kind {
        FaceGlyph::CrossMark => {
            let h = stroke * 0.5;
            let arm = span * consts::FRAC_1_SQRT_2 - h;
            let unrotated = [
                [h, arm],
                [h, h],
                [arm, h],
                [arm, -h],
                [h, -h],
                [h, -arm],
                [-h, -arm],
                [-h, -h],
                [-arm, -h],
                [-arm, h],
                [-h, h],
                [-h, arm],
            ];
            let rotated = unrotated.map(|[u, v]| {
                [
                    center[0] + (u - v) * consts::FRAC_1_SQRT_2,
                    center[1] + (u + v) * consts::FRAC_1_SQRT_2,
                ]
            });
            vec![make_polygon(&rotated, true)]
        }
        FaceGlyph::CircleRing => {
            let outer_r = span * 0.5;
            vec![
                make_circle(center, outer_r, true),
                make_circle(center, outer_r - stroke, false),
            ]
        }
        FaceGlyph::SquareBox => {
            let sq_verts = |half: f64| -> [Vec2; 4] {
                [
                    [center[0] - half, center[1] - half],
                    [center[0] + half, center[1] - half],
                    [center[0] + half, center[1] + half],
                    [center[0] - half, center[1] + half],
                ]
            };
            let half = span * 0.5;
            vec![
                make_polygon(&sq_verts(half), true),
                make_polygon(&sq_verts(half - stroke), false),
            ]
        }
        FaceGlyph::TriangleFrame => {
            let outer = build_triangle_vertices(center, span);
            let inner = inset_triangle(outer, stroke);
            vec![make_polygon(&outer, true), make_polygon(&inner, false)]
        }
    }
}

/// Builds the tapered touchpad contour expanded/shrunk uniformly by `offset`.
fn build_touchpad_contour(center: Vec2, frame_span: f64, offset: f64) -> Contour<Vec2> {
    let cx = center[0];
    let cy = center[1];
    let top_y = cy - frame_span * TP_HEIGHT_SPAN * 0.5 - offset;
    let bot_y = cy + frame_span * TP_HEIGHT_SPAN * 0.5 + offset;
    let half_top = frame_span * TP_TOP_SPAN * 0.5 + offset;
    let half_bot = frame_span * TP_BOTTOM_SPAN * 0.5 + offset;
    // Quadratic midpoint deflection is half the control-point offset.
    let bow_ctrl_y = bot_y + 2.0 * frame_span * TP_BOTTOM_SAG;
    let origin = [cx - half_top, top_y];

    Contour {
        start: origin,
        edges: vec![
            Edge::Line([cx + half_top, top_y]),
            Edge::Line([cx + half_bot, bot_y]),
            Edge::Curve {
                control: [cx, bow_ctrl_y],
                to: [cx - half_bot, bot_y],
            },
            Edge::Line(origin),
        ],
    }
}

/// Builds the 4-contour PlayStation Options silhouette (three bars above a vertical pill).
fn build_options_contours(center: Vec2, frame_span: f64) -> Vec<Contour<Vec2>> {
    let cx = center[0];
    let cy = center[1];
    let pill_w = OPT_PILL_W * frame_span;
    let pill_h = OPT_PILL_H * frame_span;
    let bar_w = OPT_BAR_W * frame_span;
    let bar_h = OPT_BAR_THICK * frame_span;
    let bar_gap = OPT_BAR_GAP * frame_span;
    let section_gap = OPT_SECTION_GAP * frame_span;

    let bars_block_h = 3.0 * bar_h + 2.0 * bar_gap;
    let total_h = bars_block_h + section_gap + pill_h;
    let top_y = cy - total_h * 0.5;
    let half_bar = bar_w * 0.5;

    let mut out = Vec::with_capacity(4);
    for idx in 0..3 {
        let y0 = top_y + (idx as f64) * (bar_h + bar_gap);
        let y1 = y0 + bar_h;
        out.push(make_polygon(
            &[
                [cx - half_bar, y0],
                [cx + half_bar, y0],
                [cx + half_bar, y1],
                [cx - half_bar, y1],
            ],
            true,
        ));
    }
    let pill_cy = top_y + bars_block_h + section_gap + pill_h * 0.5;
    out.push(make_rounded_rect(
        [cx, pill_cy],
        pill_w * 0.5,
        pill_h * 0.5,
        pill_w * 0.5,
    ));
    out
}

fn rotate_cardinal(dir: PadControl, local: Vec2) -> Vec2 {
    let (x, y) = (local[0], local[1]);
    match dir {
        PadControl::Right => [-y, x],
        PadControl::Down => [-x, -y],
        PadControl::Left => [y, -x],
        _ => [x, y],
    }
}

/// Builds one PlayStation directional D-pad arrow pointing inward toward `center`.
fn build_dpad_arrow(center: Vec2, cell_span: f64, dir: PadControl) -> Contour<Vec2> {
    let reach = DPAD_ARM_REACH * cell_span;
    let half_w = DPAD_ARM_WIDTH * cell_span * 0.5;
    let tip_gap = DPAD_TIP_GAP * cell_span;
    let shoulder_y = -(tip_gap + half_w);

    let up_template = [
        [-half_w, -reach],
        [half_w, -reach],
        [half_w, shoulder_y],
        [0.0, -tip_gap],
        [-half_w, shoulder_y],
    ];
    let rotated = up_template.map(|local| {
        let [rx, ry] = rotate_cardinal(dir, local);
        [center[0] + rx, center[1] + ry]
    });
    make_polygon(&rotated, true)
}

/// Fits a single-line string into `target`, returning per-character twip contours.
fn typeset_per_char(
    text: &str,
    glyph_cache: &HashMap<char, GlyphOutline>,
    target: RectF,
) -> Option<Vec<Vec<Contour<Vec2>>>> {
    let mut pen_x = 0.0;
    let mut per_char_em: Vec<Vec<Contour<EmCoord>>> = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let g = glyph_cache.get(&ch)?;
        let x_off = pen_x;
        let laid_out: Vec<Contour<EmCoord>> = g
            .contours
            .iter()
            .map(|c| c.map(|[gx, gy]| [gx + x_off, -gy]))
            .collect();
        per_char_em.push(laid_out);
        pen_x += g.advance_em;
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for group in &per_char_em {
        for c in group {
            for [px, py] in c.points() {
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }
    }

    if !(max_x > min_x && max_y > min_y) {
        return None;
    }

    let src_rect = RectF {
        left: min_x,
        top: min_y,
        right: max_x,
        bottom: max_y,
    };
    let scale = (target.width() / src_rect.width()).min(target.height() / src_rect.height());
    let dst_mid = target.center();
    let src_mid = src_rect.center();

    let mut result = Vec::with_capacity(per_char_em.len());
    for char_contours in per_char_em {
        let placed = char_contours
            .into_iter()
            .map(|c| {
                c.map(|[x, y]| {
                    [
                        dst_mid[0] + (x - src_mid[0]) * scale,
                        dst_mid[1] + (y - src_mid[1]) * scale,
                    ]
                })
            })
            .collect();
        result.push(placed);
    }
    Some(result)
}

fn snap_point(v: Vec2) -> Point {
    Point {
        x: v[0].round() as i32,
        y: v[1].round() as i32,
    }
}

fn quantize_contours(src: &[Contour<Vec2>]) -> Vec<Contour> {
    src.iter().map(|c| c.map(snap_point)).collect()
}

/// Geometry bundle for a shoulder or trigger rounded tag.
struct CapsuleTagGeometry {
    outer: Contour<Vec2>,
    inner: Contour<Vec2>,
    text_box: RectF,
}

fn build_capsule_tag(frame: RectF, stock_letter_h: f64, scale_mult: f64) -> CapsuleTagGeometry {
    let base_h = (stock_letter_h / TAG_TEXT_HEIGHT_RATIO).min(frame.height());
    let base_w = (base_h * TAG_ASPECT).min(frame.width());
    let w = base_w * scale_mult;
    let h = base_h * scale_mult;
    let mid = frame.center();
    let corner_r = h * TAG_RADIUS_RATIO;
    let border_w = h * TAG_BORDER_RATIO;

    let outer = make_rounded_rect(mid, w * 0.5, h * 0.5, corner_r);
    let inner = make_rounded_rect(
        mid,
        w * 0.5 - border_w,
        h * 0.5 - border_w,
        (corner_r - border_w).max(0.0),
    );
    let text_box =
        RectF::from_center_extent(mid, w * TAG_TEXT_WIDTH_RATIO, h * TAG_TEXT_HEIGHT_RATIO);
    CapsuleTagGeometry {
        outer,
        inner,
        text_box,
    }
}

/// Rec.709 perceptual luma in `0.0..=255.0`.
fn luma_709(rgba: [u8; 4]) -> f64 {
    0.2126 * f64::from(rgba[0]) + 0.7152 * f64::from(rgba[1]) + 0.0722 * f64::from(rgba[2])
}

/// Selects a high-contrast tag fill behind `ink_rgba` from `candidates`, falling
/// back to pure white or pure black if no candidate achieves [`MIN_LUMA_CONTRAST`].
fn choose_contrasting_fill(ink_rgba: [u8; 4], candidates: &[[u8; 4]]) -> [u8; 4] {
    let ink_luma = luma_709(ink_rgba);
    let best = candidates
        .iter()
        .copied()
        .max_by(|&a, &b| {
            (luma_709(a) - ink_luma)
                .abs()
                .total_cmp(&(luma_709(b) - ink_luma).abs())
        })
        .unwrap_or(ink_rgba);
    if (luma_709(best) - ink_luma).abs() >= MIN_LUMA_CONTRAST {
        best
    } else if ink_luma < 128.0 {
        [0xff, 0xff, 0xff, 0xff]
    } else {
        [0x00, 0x00, 0x00, 0xff]
    }
}

/// Reads a shape's non-degenerate bounding box and solid fill color from `movie`.
fn inspect_solid_shape(movie: &Movie<'_>, shape_id: u16) -> Option<(RectF, [u8; 4])> {
    let info = movie.shape_look(shape_id)?;
    let rect = RectF {
        left: f64::from(info.low.x),
        top: f64::from(info.low.y),
        right: f64::from(info.high.x),
        bottom: f64::from(info.high.y),
    };
    if rect.width() > 0.0 && rect.height() > 0.0 {
        Some((rect, info.rgba?))
    } else {
        None
    }
}

type BuiltShapeBatch = Vec<ShapeBody>;

/// Emits replacement `DefineShape3` bodies for one icon sprite according to `plan`.
fn synthesize_icon_plan(
    movie: &Movie<'_>,
    plan: IconPlan,
    layers: &[u16],
    glyph_cache: &HashMap<char, GlyphOutline>,
    stick_disc_diam: Option<f64>,
) -> Option<BuiltShapeBatch> {
    if layers.len() < 2 {
        return None;
    }
    let back_id = layers[0];
    let front_id = *layers.last()?;
    let middle_ids = &layers[1..layers.len() - 1];

    let (frame_rect, frame_rgba) = inspect_solid_shape(movie, back_id)?;
    let (front_rect, front_rgba) = inspect_solid_shape(movie, front_id)?;
    let frame_span = frame_rect.min_side();

    let encode = |id: u16, rgba: [u8; 4], contours: &[Contour<Vec2>]| {
        gfx::shape(id, rgba, &quantize_contours(contours))
    };
    let clear_slice = |ids: &[u16], rgba: [u8; 4]| -> Option<BuiltShapeBatch> {
        ids.iter().map(|&id| gfx::shape(id, rgba, &[])).collect()
    };

    match plan {
        IconPlan::Face(face) => {
            let disc_diam = front_rect.height() / STOCK_LETTER_DISC_RATIO;
            let glyph_contours = build_face_glyph(face, frame_rect.center(), disc_diam);
            Some(vec![encode(front_id, front_rgba, &glyph_contours)?])
        }

        IconPlan::StickClick(caption) => {
            let disc_diam = stick_disc_diam.unwrap_or(frame_span);
            let disc_contour = make_circle(CELL_CENTER, disc_diam * 0.5, true);
            let text_rect = RectF::from_center_extent(
                CELL_CENTER,
                STICK_TEXT_BOX.0 * disc_diam,
                STICK_TEXT_BOX.1 * disc_diam,
            );
            let text_contours: Vec<Contour<Vec2>> =
                typeset_per_char(caption, glyph_cache, text_rect)?
                    .into_iter()
                    .flatten()
                    .collect();

            let mut out = vec![
                encode(back_id, frame_rgba, &[disc_contour])?,
                encode(front_id, front_rgba, &text_contours)?,
            ];
            out.extend(clear_slice(middle_ids, front_rgba)?);
            Some(out)
        }

        IconPlan::Touchpad => {
            let mid = frame_rect.center();
            let silhouette = build_touchpad_contour(mid, frame_span, 0.0);
            let inset = build_touchpad_contour(mid, frame_span, -frame_span * TP_RIM_RATIO);
            let rim = make_border_band(silhouette.clone(), &inset);

            let mut out = vec![encode(back_id, frame_rgba, &[silhouette])?];
            out.extend(clear_slice(middle_ids, front_rgba)?);
            out.push(encode(front_id, front_rgba, &rim)?);
            Some(out)
        }

        IconPlan::Options => {
            let contours = build_options_contours(frame_rect.center(), frame_span);
            let mut out = vec![encode(back_id, frame_rgba, &contours)?];
            out.extend(clear_slice(middle_ids, front_rgba)?);
            out.push(gfx::shape(front_id, front_rgba, &[])?);
            Some(out)
        }

        IconPlan::DirectionalPad(active_dirs) => {
            let span = f64::from(CELL_SIZE_TWIPS);
            let mut active_arrows = Vec::new();
            let mut idle_arrows = Vec::new();
            for dir in DPAD_CARDINALS {
                let arm = build_dpad_arrow(CELL_CENTER, span, dir);
                if active_dirs.contains(&dir) {
                    active_arrows.push(arm);
                } else {
                    idle_arrows.push(arm);
                }
            }
            let mut out = vec![encode(back_id, DPAD_INACTIVE_RGBA, &idle_arrows)?];
            out.extend(clear_slice(middle_ids, front_rgba)?);
            out.push(encode(front_id, DPAD_ACTIVE_RGBA, &active_arrows)?);
            Some(out)
        }

        IconPlan::ShoulderTag(caption) => {
            let tag = build_capsule_tag(frame_rect, front_rect.height(), BUMPER_SCALE_BOOST);
            let rim = make_border_band(tag.outer.clone(), &tag.inner);
            let text_contours: Vec<Contour<Vec2>> =
                typeset_per_char(caption, glyph_cache, tag.text_box)?
                    .into_iter()
                    .flatten()
                    .collect();

            let mut out = vec![
                encode(back_id, frame_rgba, &[tag.outer])?,
                encode(front_id, front_rgba, &text_contours)?,
            ];
            if let Some((&rim_layer, extras)) = middle_ids.split_first() {
                out.push(encode(rim_layer, front_rgba, &rim)?);
                out.extend(clear_slice(extras, front_rgba)?);
            }
            Some(out)
        }

        IconPlan::TriggerTag(caption) => {
            if layers.len() < 3 {
                return None;
            }
            let second_front_id = layers[layers.len() - 2];
            let (second_rect, second_rgba) = inspect_solid_shape(movie, second_front_id)?;
            let mut char_layers = [
                (second_front_id, second_rect, second_rgba),
                (front_id, front_rect, front_rgba),
            ];
            char_layers.sort_by(|a, b| a.1.center()[0].total_cmp(&b.1.center()[0]));
            let [
                (left_id, left_rect, left_rgba),
                (right_id, right_rect, right_rgba),
            ] = char_layers;

            let combined_letter_h =
                left_rect.bottom.max(right_rect.bottom) - left_rect.top.min(right_rect.top);
            let tag = build_capsule_tag(frame_rect, combined_letter_h, 1.0);
            let per_char = typeset_per_char(caption, glyph_cache, tag.text_box)?;
            let [left_glyph, right_glyph]: [Vec<Contour<Vec2>>; 2] = per_char.try_into().ok()?;

            let spare_layers = &layers[1..layers.len() - 2];
            let mut out = if let Some((&body_id, remaining)) = spare_layers.split_first() {
                let body_rgba =
                    inspect_solid_shape(movie, body_id).map_or(frame_rgba, |(_, rgba)| rgba);
                let fill_rgba = choose_contrasting_fill(left_rgba, &[body_rgba, frame_rgba]);
                let edge_rgba = if fill_rgba == frame_rgba {
                    body_rgba
                } else {
                    frame_rgba
                };
                let mut list = vec![
                    encode(back_id, edge_rgba, &[tag.outer])?,
                    encode(body_id, fill_rgba, &[tag.inner])?,
                ];
                list.extend(clear_slice(remaining, front_rgba)?);
                list
            } else {
                let fill_rgba = choose_contrasting_fill(left_rgba, &[frame_rgba]);
                vec![encode(back_id, fill_rgba, &[tag.outer])?]
            };

            out.push(encode(left_id, left_rgba, &left_glyph)?);
            out.push(encode(right_id, right_rgba, &right_glyph)?);
            Some(out)
        }
    }
}

/// Computes all PlayStation replacement `DefineShape3` bodies for a button-icon movie
/// without re-serializing the outer GFx container.
#[cfg(any(windows, test))]
pub(crate) fn playstation_shapes(
    raw_movie: &[u8],
    lookup_glyph: &dyn Fn(char) -> Option<GlyphOutline>,
) -> Result<Vec<ShapeBody>, PromptError> {
    let ParsedIconSheet { movie, entries } = parse_icon_sheet(raw_movie)?;

    let mut glyph_cache: HashMap<char, GlyphOutline> = HashMap::new();
    for ch in "LR123".chars() {
        if let Some(g) = lookup_glyph(ch) {
            glyph_cache.insert(ch, g);
        }
    }

    // Derive stick-click disc size from the 4-way LeftStick icon's own background disc.
    let stick_disc_diam = entries.iter().find_map(|entry| {
        let ctrls = lookup_controls(entry.icon_id)?;
        if ctrls.len() == 4 && ctrls.contains(&PadControl::LeftStickUp) {
            let back_id = *entry.layers.first()?;
            let (rect, _) = inspect_solid_shape(&movie, back_id)?;
            Some(rect.min_side())
        } else {
            None
        }
    });

    let mut replacements: Vec<ShapeBody> = Vec::new();
    for entry in &entries {
        let Some(ctrls) = lookup_controls(entry.icon_id) else {
            continue;
        };
        let Some(plan) = classify_controls(ctrls) else {
            continue;
        };
        let back_rgba = entry
            .layers
            .first()
            .and_then(|&id| inspect_solid_shape(&movie, id))
            .map(|(_, c)| c);
        let front_rgba = entry
            .layers
            .last()
            .and_then(|&id| inspect_solid_shape(&movie, id))
            .map(|(_, c)| c);
        tracing::debug!(
            icon = entry.icon_id,
            ?plan,
            layers = entry.layers.len(),
            back = ?back_rgba,
            front = ?front_rgba,
            "prompts: synthesizing PlayStation icon"
        );
        if let Some(bodies) =
            synthesize_icon_plan(&movie, plan, &entry.layers, &glyph_cache, stick_disc_diam)
        {
            replacements.extend(bodies);
        }
    }

    if replacements.is_empty() {
        return Err(PromptError::NoShapesGenerated);
    }
    Ok(replacements)
}

/// Rewrites `movie` with PlayStation button icons and returns the patched `GFX` bytes.
#[cfg(any(windows, test))]
pub(crate) fn playstation(
    raw_movie: &[u8],
    lookup_glyph: &dyn Fn(char) -> Option<GlyphOutline>,
) -> Result<Vec<u8>, PromptError> {
    let updates = playstation_shapes(raw_movie, lookup_glyph)?;
    let sheet = parse_icon_sheet(raw_movie)?;
    sheet
        .movie
        .replace_shapes(&updates)
        .ok_or(PromptError::UnsupportedLayout)
}

#[cfg(test)]
pub(super) mod tests {
    use pegasus_core::pad::PadControl as P;
    use pegasus_formats::gfx::{self, Contour, Edge, Movie, Point, ShapeLook};

    use super::super::test_support::{build_icon_sheet, catalog_three_layer_specs};
    use super::super::{GlyphOutline, ICON_CATALOG, PromptError, lookup_controls};
    use super::{
        DPAD_CARDINALS, FaceGlyph, Vec2, build_dpad_arrow, build_face_glyph,
        build_options_contours, build_touchpad_contour, build_triangle_vertices,
        choose_contrasting_fill, classify_controls, inset_triangle, make_border_band, make_polygon,
        make_rounded_rect, playstation, quantize_contours, signed_double_area,
    };

    const WHITE: [u8; 4] = [0xff, 0xff, 0xff, 0xff];
    const DARK_INK: [u8; 4] = [10, 20, 30, 0xff];

    fn rect_shape(id: u16, rgba: [u8; 4], bounds: [i32; 4]) -> gfx::ShapeBody {
        let [x0, y0, x1, y1] = bounds;
        let pt = |x, y| Point { x, y };
        let path = Contour {
            start: pt(x0, y0),
            edges: vec![
                Edge::Line(pt(x1, y0)),
                Edge::Line(pt(x1, y1)),
                Edge::Line(pt(x0, y1)),
                Edge::Line(pt(x0, y0)),
            ],
        };
        gfx::shape(id, rgba, &[path]).unwrap()
    }

    fn icon_id_for(target: P) -> u16 {
        let (id, _) = catalog_three_layer_specs()
            .into_iter()
            .find(|&(num, _)| lookup_controls(num) == Some(&[target][..]))
            .unwrap();
        u16::try_from(id).unwrap()
    }

    fn front_shape_id(target: P) -> u16 {
        icon_id_for(target) * 100 + 2
    }

    fn is_trigger_icon(icon_id: u32) -> bool {
        matches!(
            lookup_controls(icon_id),
            Some([P::LeftTrigger | P::RightTrigger])
        )
    }

    /// Synthesizes a realistic button-icon sheet matching the title's 1280-twip cell layout.
    pub(in crate::prompts) fn build_title_like_sheet() -> Vec<u8> {
        let specs = catalog_three_layer_specs();
        let base_movie = build_icon_sheet(&specs);
        let parsed = Movie::parse(&base_movie).unwrap();
        let mut updates = Vec::new();
        for (icon_id, layers) in specs {
            let trig = is_trigger_icon(icon_id);
            let mid_rect = if trig {
                [300, 320, 600, 960]
            } else {
                [200, 200, 1080, 1080]
            };
            let front_rect = if trig {
                [680, 320, 980, 960]
            } else {
                [440, 320, 840, 960]
            };
            updates.push(rect_shape(layers[0], WHITE, [0, 0, 1280, 1280]));
            updates.push(rect_shape(layers[1], DARK_INK, mid_rect));
            updates.push(rect_shape(layers[2], DARK_INK, front_rect));
        }
        parsed.replace_shapes(&updates).unwrap()
    }

    fn square_glyph(_: char) -> Option<GlyphOutline> {
        let origin = [0.0, 0.0];
        let contour = Contour {
            start: origin,
            edges: vec![
                Edge::Line([0.0, 0.5]),
                Edge::Line([0.5, 0.5]),
                Edge::Line([0.5, 0.0]),
                Edge::Line(origin),
            ],
        };
        Some(GlyphOutline {
            contours: vec![contour],
            advance_em: 0.6,
        })
    }

    fn shape_look_of(raw_movie: &[u8], shape_id: u16) -> Option<ShapeLook> {
        let mv = Movie::parse(raw_movie)?;
        mv.shape_look(shape_id)
    }

    fn all_shape_looks(raw_movie: &[u8]) -> Vec<(u16, Option<ShapeLook>)> {
        let mv = Movie::parse(raw_movie).unwrap();
        let mut sorted_ids: Vec<u16> = mv.shape_counts().keys().copied().collect();
        sorted_ids.sort_unstable();
        let mut pairs = Vec::with_capacity(sorted_ids.len());
        for sid in sorted_ids {
            pairs.push((sid, mv.shape_look(sid)));
        }
        pairs
    }

    fn y_span(contours: &[Contour<Vec2>]) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for c in contours {
            for [_, y] in c.points() {
                lo = lo.min(y);
                hi = hi.max(y);
            }
        }
        (lo, hi)
    }

    fn contour_vertices(c: &Contour<Vec2>) -> Vec<Vec2> {
        let mut pts = Vec::with_capacity(c.edges.len() + 1);
        pts.push(c.start);
        for seg in &c.edges {
            pts.push(seg.points()[1]);
        }
        pts
    }

    fn make_four_layer_trigger_sheet(
        frame_col: [u8; 4],
        body_col: [u8; 4],
        text_col: [u8; 4],
    ) -> (Vec<u8>, u16) {
        let mut specs = catalog_three_layer_specs();
        let lt = specs
            .iter_mut()
            .find(|(id, _)| lookup_controls(*id) == Some(&[P::LeftTrigger][..]))
            .unwrap();
        let base_id = lt.1[0];
        lt.1 = vec![base_id, base_id + 1, base_id + 2, base_id + 3];

        let raw = build_icon_sheet(&specs);
        let mut updates = Vec::new();
        for (_, layers) in &specs {
            let is_four = layers.len() == 4;
            let last_idx = layers.len() - 1;
            for (idx, &sid) in layers.iter().enumerate() {
                let shape = match idx {
                    0 if is_four => rect_shape(sid, frame_col, [0, 0, 1280, 1280]),
                    0 => rect_shape(sid, WHITE, [0, 0, 1280, 1280]),
                    _ if idx == last_idx && is_four => {
                        rect_shape(sid, text_col, [680, 320, 980, 960])
                    }
                    _ if idx == last_idx => rect_shape(sid, DARK_INK, [680, 320, 980, 960]),
                    _ if idx + 1 == last_idx && is_four => {
                        rect_shape(sid, text_col, [300, 320, 600, 960])
                    }
                    _ if is_four => rect_shape(sid, body_col, [100, 100, 1180, 1180]),
                    _ => rect_shape(sid, DARK_INK, [1100, 200, 1180, 1080]),
                };
                updates.push(shape);
            }
        }
        let movie = Movie::parse(&raw)
            .unwrap()
            .replace_shapes(&updates)
            .unwrap();
        (movie, base_id)
    }

    #[test]
    fn playstation_rewrites_targeted_icons_and_keeps_directional_sticks_untouched() {
        let stock = build_title_like_sheet();
        let ps = playstation(&stock, &square_glyph).unwrap();

        for (icon_id, layers) in catalog_three_layer_specs() {
            let changed = layers
                .iter()
                .filter(|&&sid| shape_look_of(&stock, sid) != shape_look_of(&ps, sid))
                .count();
            if lookup_controls(icon_id)
                .and_then(classify_controls)
                .is_some()
            {
                assert!(changed > 0, "expected icon {icon_id} to be rewritten");
            } else {
                assert_eq!(changed, 0, "expected stick icon {icon_id} untouched");
            }
        }
        assert_eq!(
            shape_look_of(&ps, front_shape_id(P::A)).unwrap().rgba,
            Some(DARK_INK)
        );
    }

    #[test]
    fn face_glyphs_match_expected_disc_bounds_stroke_widths_and_windings() {
        let ps = playstation(&build_title_like_sheet(), &square_glyph).unwrap();
        let pt = |x, y| Point { x, y };
        for (btn, expected) in [
            (P::A, (pt(202, 202), pt(1078, 1078))),
            (P::X, (pt(209, 209), pt(1071, 1071))),
            (P::Y, (pt(115, 63), pt(1165, 1009))),
        ] {
            let look = shape_look_of(&ps, front_shape_id(btn)).unwrap();
            assert_eq!((look.low, look.high), expected, "{btn:?}");
        }

        let diameter = 1000.0;
        let sq = build_face_glyph(FaceGlyph::SquareBox, [500.0; 2], diameter);
        assert!((y_span(&sq[1..]).0 - 290.0).abs() < 1e-9);

        let circ = build_face_glyph(FaceGlyph::CircleRing, [500.0; 2], diameter);
        assert!((circ[0].start[0] - circ[1].start[0] - 105.0).abs() < 1e-9);
        assert!((circ[0].start[0] - 857.5).abs() < 1e-9);

        let cross = &build_face_glyph(FaceGlyph::CrossMark, [500.0; 2], diameter)[0];
        let mut prev = cross.start;
        let mut min_edge = f64::INFINITY;
        for seg in &cross.edges {
            let end = seg.points()[1];
            min_edge = min_edge.min((end[0] - prev[0]).hypot(end[1] - prev[1]));
            prev = end;
        }
        assert!((min_edge - 120.0).abs() < 1e-9);

        for kind in [
            FaceGlyph::CrossMark,
            FaceGlyph::CircleRing,
            FaceGlyph::SquareBox,
            FaceGlyph::TriangleFrame,
        ] {
            let paths = build_face_glyph(kind, [640.0, 640.0], 640.0);
            assert!(signed_double_area(&contour_vertices(&paths[0])) > 0.0);
            for inner_path in paths.iter().skip(1) {
                assert!(signed_double_area(&contour_vertices(inner_path)) < 0.0);
                let outer_span = y_span(&paths[..1]);
                let inner_span = y_span(std::slice::from_ref(inner_path));
                assert!((inner_span.1 - inner_span.0) / (outer_span.1 - outer_span.0) > 0.35);
            }
            assert!(gfx::shape(1, WHITE, &quantize_contours(&paths)).is_some());
        }
        assert_eq!(
            build_face_glyph(FaceGlyph::CrossMark, [0.0; 2], 6.0).len(),
            1
        );
    }

    #[test]
    fn triangle_inset_maintains_uniform_perpendicular_stroke_distance() {
        let outer = build_triangle_vertices([0.0, 0.0], 600.0);
        let inner = inset_triangle(outer, 100.0);
        let point_line_dist = |p: Vec2, a: Vec2, b: Vec2| {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            (dx * (a[1] - p[1]) - (a[0] - p[0]) * dy).abs() / dx.hypot(dy)
        };
        for i in 0..3 {
            let (a, b) = (outer[i], outer[(i + 1) % 3]);
            for v in [inner[i], inner[(i + 1) % 3]] {
                assert!((point_line_dist(v, a, b) - 100.0).abs() < 1e-6);
            }
        }
        let poly = make_polygon(&outer, true);
        assert_eq!(poly.edges.last().unwrap().points()[1], poly.start);
    }

    #[test]
    fn touchpad_options_dpad_and_stick_click_geometries_match_specs() {
        let tp = build_touchpad_contour([500.0; 2], 1000.0, 0.0);
        assert_eq!(tp.start, [-100.0, 250.0]);
        let ends: Vec<(f64, f64)> = tp
            .edges
            .iter()
            .map(|e| {
                let p = e.points()[1];
                (p[0], p[1])
            })
            .collect();
        assert_eq!(
            ends,
            [
                (1100.0, 250.0),
                (1000.0, 750.0),
                (0.0, 750.0),
                (-100.0, 250.0)
            ]
        );
        assert_eq!(tp.edges[2].points()[0], [500.0, 870.0]);
        assert!(signed_double_area(&contour_vertices(&tp)) > 0.0);

        let outer = make_rounded_rect([500.0; 2], 200.0, 100.0, 20.0);
        let inner = make_rounded_rect([500.0; 2], 180.0, 80.0, 2.0);
        let ring_paths = make_border_band(outer.clone(), &inner);
        assert_eq!(ring_paths.len(), 2);
        assert_eq!(ring_paths[0], outer);
        let mut rev_inner = contour_vertices(&inner);
        rev_inner.reverse();
        assert_eq!(contour_vertices(&ring_paths[1]), rev_inner);
        assert!(signed_double_area(&contour_vertices(&ring_paths[0])) > 0.0);
        assert!(signed_double_area(&contour_vertices(&ring_paths[1])) < 0.0);

        let ps = playstation(&build_title_like_sheet(), &square_glyph).unwrap();
        let zero_pt = Point { x: 0, y: 0 };

        // Touchpad silhouette + inner rim.
        let view_front = front_shape_id(P::View);
        let tp_back = shape_look_of(&ps, view_front - 2).unwrap();
        let tp_rim = shape_look_of(&ps, view_front).unwrap();
        assert_eq!((tp_back.rgba, tp_rim.rgba), (Some(WHITE), Some(DARK_INK)));
        assert_eq!((tp_rim.low, tp_rim.high), (tp_back.low, tp_back.high));

        // Options icon bounds + cleared upper layers.
        let menu_front = front_shape_id(P::Menu);
        let opt = shape_look_of(&ps, menu_front - 2).unwrap();
        assert_eq!(opt.rgba, Some(WHITE));
        assert_eq!((opt.low.x, opt.high.x), (333, 947));
        assert_eq!((opt.low.y, opt.high.y), (-67, 1347));
        for cleared in [menu_front - 1, menu_front] {
            let lk = shape_look_of(&ps, cleared).unwrap();
            assert_eq!((lk.low, lk.high), (zero_pt, zero_pt));
        }
        assert_eq!(build_options_contours([0.0; 2], 1000.0).len(), 4);

        // D-pad active white arrow + dim idle arrows.
        let up_front = front_shape_id(P::Up);
        let idle = shape_look_of(&ps, up_front - 2).unwrap();
        let active = shape_look_of(&ps, up_front).unwrap();
        assert_eq!(active.rgba, Some(WHITE));
        assert_eq!(idle.rgba, Some([0x8a, 0x8a, 0x8a, 0xff]));
        assert!(active.high.y < 640);
        assert!(idle.high.y > 640 && idle.low.x < 640 && idle.high.x > 640);
        for dir in DPAD_CARDINALS {
            let arrow_c = build_dpad_arrow([0.0; 2], 1000.0, dir);
            assert_eq!(arrow_c.edges.len(), 5);
            let min_radius = arrow_c
                .points()
                .map(|v| v[0].hypot(v[1]))
                .fold(f64::INFINITY, f64::min);
            assert!((min_radius - 50.0).abs() < 1e-9);
        }

        // Stick click adopts full stick disc diameter and clears intermediate tabs.
        let l3_front = front_shape_id(P::LeftStick);
        let narrowed = {
            let base = build_title_like_sheet();
            Movie::parse(&base)
                .unwrap()
                .replace_shapes(&[rect_shape(l3_front - 2, WHITE, [100, 0, 1180, 1280])])
                .unwrap()
        };
        let ps_l3 = playstation(&narrowed, &square_glyph).unwrap();
        let disc_lk = shape_look_of(&ps_l3, l3_front - 2).unwrap();
        let txt_lk = shape_look_of(&ps_l3, l3_front).unwrap();
        let tabs_lk = shape_look_of(&ps_l3, l3_front - 1).unwrap();
        assert_eq!(
            (disc_lk.low, disc_lk.high),
            (zero_pt, Point { x: 1280, y: 1280 })
        );
        assert_eq!(disc_lk.rgba, Some(WHITE));
        assert_eq!((txt_lk.low.x, txt_lk.high.x), (186, 1094));
        assert!((txt_lk.low.y + txt_lk.high.y - 1280).abs() <= 1);
        assert_eq!((tabs_lk.low, tabs_lk.high), (zero_pt, zero_pt));
    }

    #[test]
    fn bumpers_and_triggers_enforce_contrast_bounds_and_two_character_split() {
        const BLACK: [u8; 4] = [0, 0, 0, 0xff];

        assert_eq!(choose_contrasting_fill(BLACK, &[BLACK]), WHITE);
        assert_eq!(choose_contrasting_fill(WHITE, &[WHITE]), BLACK);
        assert_eq!(choose_contrasting_fill(BLACK, &[BLACK, WHITE]), WHITE);
        assert_eq!(choose_contrasting_fill(DARK_INK, &[WHITE]), WHITE);
        let light_grey = [0xc8, 0xc8, 0xc8, 0xff];
        assert_eq!(choose_contrasting_fill(BLACK, &[light_grey]), light_grey);
        assert_eq!(choose_contrasting_fill(WHITE, &[light_grey]), BLACK);

        let ps = playstation(&build_title_like_sheet(), &square_glyph).unwrap();
        let lb_front = front_shape_id(P::LeftShoulder);
        let lb_tag = shape_look_of(&ps, lb_front - 2).unwrap();
        let lb_rim = shape_look_of(&ps, lb_front - 1).unwrap();
        let lb_txt = shape_look_of(&ps, lb_front).unwrap();
        assert_eq!((lb_tag.low.x, lb_tag.high.x), (-320, 1600));
        assert_eq!((lb_tag.low.y, lb_tag.high.y), (-217, 1497));
        assert_eq!((lb_tag.rgba, lb_txt.rgba), (Some(WHITE), Some(DARK_INK)));
        assert_eq!(lb_rim.rgba, Some(DARK_INK));
        assert_eq!((lb_rim.low, lb_rim.high), (lb_tag.low, lb_tag.high));
        assert!(lb_txt.low.x > lb_tag.low.x && lb_txt.high.x < lb_tag.high.x);

        let lt_front = front_shape_id(P::LeftTrigger);
        let lt_tag = shape_look_of(&ps, lt_front - 2).unwrap();
        let lt_left = shape_look_of(&ps, lt_front - 1).unwrap();
        let lt_right = shape_look_of(&ps, lt_front).unwrap();
        assert_eq!(lt_tag.rgba, Some(WHITE));
        assert!(lt_tag.low.x <= lt_left.low.x && lt_left.high.x < lt_right.low.x);
        assert!(lt_right.high.x <= lt_tag.high.x);
        assert!((lt_left.low.y + lt_left.high.y - 1280).abs() <= 1);
        assert!((lt_right.low.y + lt_right.high.y - 1280).abs() <= 1);

        let (four_a, base_a) = make_four_layer_trigger_sheet(WHITE, DARK_INK, DARK_INK);
        let ps_a = playstation(&four_a, &square_glyph).unwrap();
        let (edge_a, fill_a, l_a, r_a) = (
            shape_look_of(&ps_a, base_a).unwrap(),
            shape_look_of(&ps_a, base_a + 1).unwrap(),
            shape_look_of(&ps_a, base_a + 2).unwrap(),
            shape_look_of(&ps_a, base_a + 3).unwrap(),
        );
        assert_eq!((edge_a.rgba, fill_a.rgba), (Some(DARK_INK), Some(WHITE)));
        assert!(fill_a.low.x > edge_a.low.x && fill_a.high.x < edge_a.high.x);
        assert!(l_a.high.x < r_a.low.x);

        let (four_b, base_b) = make_four_layer_trigger_sheet(BLACK, WHITE, BLACK);
        let ps_b = playstation(&four_b, &square_glyph).unwrap();
        let edge_b = shape_look_of(&ps_b, base_b).unwrap();
        let fill_b = shape_look_of(&ps_b, base_b + 1).unwrap();
        let letter_b = shape_look_of(&ps_b, base_b + 2).unwrap();
        assert_eq!(edge_b.rgba, Some(BLACK));
        assert_eq!(fill_b.rgba, Some(WHITE));
        assert_eq!(letter_b.rgba, Some(BLACK));
        assert!(fill_b.low.x > edge_b.low.x && fill_b.high.x < edge_b.high.x);
        assert!(letter_b.low.x > fill_b.low.x && letter_b.high.y < fill_b.high.y);
    }

    #[test]
    fn gradient_fills_missing_glyphs_classification_and_cell_bounds_behave_safely() {
        let mut with_grad = build_title_like_sheet();
        let a_id = front_shape_id(P::A);
        let tag_hdr = ((32u16 << 6) | 0x3f).to_le_bytes();
        let pos = with_grad
            .windows(8)
            .position(|w| w[..2] == tag_hdr && w[6..] == a_id.to_le_bytes())
            .unwrap();
        let rect_off = pos + 8;
        let bits = usize::from(with_grad[rect_off] >> 3);
        let fill_type_off = rect_off + (5 + 4 * bits).div_ceil(8) + 1;
        with_grad[fill_type_off] = 0x10;
        assert!(shape_look_of(&with_grad, a_id).unwrap().rgba.is_none());
        let ps_grad = playstation(&with_grad, &square_glyph).unwrap();
        assert_eq!(
            shape_look_of(&ps_grad, a_id),
            shape_look_of(&with_grad, a_id)
        );

        let stock = build_title_like_sheet();
        let no_font = playstation(&stock, &|_| None).unwrap();
        let lb_id = front_shape_id(P::LeftShoulder);
        assert_eq!(shape_look_of(&no_font, lb_id), shape_look_of(&stock, lb_id));
        assert_ne!(shape_look_of(&no_font, a_id), shape_look_of(&stock, a_id));

        assert_eq!(
            playstation(b"GFX", &square_glyph),
            Err(PromptError::NotPromptSheet)
        );
        assert_eq!(
            playstation(
                &build_icon_sheet(&catalog_three_layer_specs()),
                &square_glyph
            ),
            Err(PromptError::NoShapesGenerated)
        );
        let mut too_few = catalog_three_layer_specs();
        too_few.retain(|&(id, _)| id >= 21);
        too_few.truncate(19);
        assert_eq!(
            playstation(&build_icon_sheet(&too_few), &square_glyph),
            Err(PromptError::NotPromptSheet)
        );

        let rewritten_ids: Vec<u32> = ICON_CATALOG
            .iter()
            .filter(|(_, ctrls)| classify_controls(ctrls).is_some())
            .map(|&(id, _)| id)
            .collect();
        let mut expected_ids: Vec<u32> = (4..=11).collect();
        expected_ids.extend([16, 25]);
        expected_ids.extend(30..=39);
        assert_eq!(rewritten_ids, expected_ids);

        let ps = playstation(&stock, &square_glyph).unwrap();
        let exempt = [
            front_shape_id(P::View) - 2,
            front_shape_id(P::View),
            front_shape_id(P::Menu) - 2,
            front_shape_id(P::LeftShoulder) - 2,
            front_shape_id(P::LeftShoulder) - 1,
            front_shape_id(P::LeftShoulder),
            front_shape_id(P::RightShoulder) - 2,
            front_shape_id(P::RightShoulder) - 1,
            front_shape_id(P::RightShoulder),
        ];
        for ((_, before), (sid, opt_after)) in all_shape_looks(&stock)
            .into_iter()
            .zip(all_shape_looks(&ps))
        {
            let cur = opt_after.unwrap();
            if Some(cur) != before && !exempt.contains(&sid) {
                assert!(cur.low.x >= 0 && cur.low.y >= 0, "id {sid}");
                assert!(cur.high.x <= 1280 && cur.high.y <= 1280, "id {sid}");
            }
        }
    }
}
