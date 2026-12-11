//! The geometry shader that completes the console's rectangle lists (list
//! topology 17, pipeline topology type 19). A rectangle comes as three
//! vertices, three corners of a screen-aligned rectangle; the hardware
//! draws the whole rectangle and continues every vertex shader output
//! linearly into the fourth corner. The host has no such topology: the
//! draw goes out as a triangle list with this shader behind the translated
//! vertex shader, so vertex counts, vertex numbers, indices and indirect
//! arguments stay the title's, and each rectangle arrives here as one
//! triangle.
//!
//! Which vertex is the corner between the other two varies:
//! the title's full-screen rectangles come as top left, bottom left, bottom
//! right (the second), its tiled lighting as top left, bottom left, top
//! right (the first). The corner is the vertex that shares x with one of
//! the others and y with the other; the fourth vertex lies opposite it,
//! `a + b - corner` for the position and every float output. That holds
//! for three vertices with one positive w (then it is the same in clip
//! space and on the screen, whatever the interpolation mode); three that
//! differ in w, or are not such corners, stay the triangle they make.
//!
//! Flat values are the first vertex's: the four-vertex triangle strip writes
//! the first vertex's integer outputs to all four emitted vertices so both
//! triangles' provoking vertices carry it, while rotating the strip start to
//! the detected corner so both triangles preserve the input winding without
//! needing `cutStream`.
//!
//! shortcut: that the console takes a rectangle's flat values from its
//! first vertex follows from the hardware's provoking-vertex setting for
//! triangles; it is not measured on a rectangle.

use super::bitcode::{Attr, Bin, Term, V, pred};
use super::container::SigElement;
use super::shader::{Geometry, Shader};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// Vertices emitted per rectangle: a single 4-vertex triangle strip (2 triangles).
const VERTICES: u32 = 4;

/// The scalars a geometry shader may emit per invocation (vertices times
/// output components).
const MAX_SCALARS: u32 = 1024;

/// The geometry shader (a DXIL container) for rectangle lists drawn with
/// the translated vertex shader `vs` and, if the pipeline has one, the
/// translated pixel shader `ps` (both as [`super::HostShader::dxil`]). Its
/// inputs and outputs are the vertex shader's outputs, register for
/// register, so it links with both. A pixel shader that declares a
/// primitive id gets the rectangle's number, which the host leaves to the
/// geometry stage when there is one.
pub fn rect_list_gs(vs: &[u8], ps: Option<&[u8]>) -> Result<Vec<u8>, ShaderError> {
    let sig = |dxil: &[u8], fourcc| -> Result<Vec<SigElement>, ShaderError> {
        let c = Container::parse(dxil)?;
        match c.part(fourcc) {
            Some(part) => super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let outputs = sig(vs, FourCC::OSG1)?;
    let wanted = match ps {
        Some(ps) => sig(ps, FourCC::ISG1)?,
        None => Vec::new(),
    };
    build(outputs, &wanted)
}

/// [`rect_list_gs`] from the vertex shader's outputs and the pixel
/// shader's inputs.
fn build(mut outputs: Vec<SigElement>, ps_inputs: &[SigElement]) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if outputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("a rectangle list output without a register"));
    }
    let Some(position) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.comp == 9 && e.cols == 4)
    else {
        return Err(unsupported(
            "a rectangle list without a four-component position",
        ));
    };
    for e in &mut outputs {
        // Interpolation as `emit_program` declares a vertex shader's
        // outputs; a geometry shader's inputs carry the same modes.
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    let mut s = Shader::new(false);
    s.geometry = Some(Geometry {
        max_vertices: VERTICES,
    });
    s.inputs = outputs.clone();
    // The primitive id the pixel shader declares, as one more output.
    let wanted = ps_inputs
        .iter()
        .find(|e| e.kind == 10 && e.row.is_some())
        .filter(|_| !outputs.iter().any(|o| o.kind == 10));
    let primitive = match wanted {
        Some(e) => {
            // Alone in its columns, and in a row of constant elements.
            let clash = outputs.iter().any(|o| {
                let overlap = o.col < e.col + e.cols && e.col < o.col + o.cols;
                o.row == e.row && (o.interp != 1 || overlap)
            });
            if clash {
                return Err(unsupported(
                    "a rectangle list whose primitive id shares a register with a vertex output",
                ));
            }
            outputs.push(SigElement {
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            });
            Some(outputs.len() - 1)
        }
        None => None,
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * VERTICES > MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }
    s.outputs = outputs;
    let b = s.entry;

    // Every input of the three vertices: [element][column][vertex].
    let mut corners: Vec<Vec<[V; 3]>> = Vec::new();
    for id in 0..s.inputs.len() {
        let mut columns = Vec::new();
        for col in 0..s.inputs[id].cols {
            columns.push([0, 1, 2].map(|vertex| load(&mut s, id, col, vertex)));
        }
        corners.push(columns);
    }

    // One positive w, and no two vertices in one place.
    let (x, y, w) = (
        corners[position][0],
        corners[position][1],
        corners[position][3],
    );
    let zero = s.m.f32(0);
    let mut plain = s.m.cmp(b, pred::OGT, w[0], zero);
    for &other in &w[1..] {
        let one_w = same(&mut s, other, w[0]);
        plain = both(&mut s, plain, one_w);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let (same_x, same_y) = (same(&mut s, x[i], x[j]), same(&mut s, y[i], y[j]));
        let together = both(&mut s, same_x, same_y);
        let apart = not(&mut s, together);
        plain = both(&mut s, plain, apart);
    }
    // corner[i]: vertex i is the corner between the other two (the first
    // that shares x with one of them and y with the other).
    let mut corner: Vec<V> = Vec::new();
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let (xa, yc) = (same(&mut s, x[i], x[a]), same(&mut s, y[i], y[c]));
        let (xc, ya) = (same(&mut s, x[i], x[c]), same(&mut s, y[i], y[a]));
        let (one, other) = (both(&mut s, xa, yc), both(&mut s, xc, ya));
        let shares = either(&mut s, one, other);
        let mut here = both(&mut s, shares, plain);
        for &found in &corner {
            let earlier = not(&mut s, found);
            here = both(&mut s, here, earlier);
        }
        corner.push(here);
    }

    // What the four strip vertices carry: [element][column][vertex].
    let mut emitted: Vec<Vec<[V; 4]>> = Vec::new();
    for (id, columns) in corners.iter().enumerate() {
        let float = s.inputs[id].comp == 9;
        let mut out = Vec::new();
        for &[p0, p1, p2] in columns {
            if !float {
                // Flat integer outputs always come from vertex 0 for both triangles.
                out.push([p0, p0, p0, p0]);
                continue;
            }
            // The fourth vertex: `a + b - corner`. Three vertices without a
            // detected corner emit `[p0, p1, p2, p2]` so triangle 0 stays the
            // input triangle and triangle 1 is degenerate.
            let mut fourth = p2;
            for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                .into_iter()
                .enumerate()
            {
                let sum = s.m.bin(b, Bin::Add, a, c);
                let opposite = s.m.bin(b, Bin::Sub, sum, at);
                fourth = s.m.select(b, corner[k], opposite, fourth);
            }
            // Rotate the strip start to the corner vertex so both strip triangles
            // preserve the exact winding of `(v0, v1, v2)`:
            // - corner[0] or none: `[v0, v1, v2, v3/v2]`
            // - corner[1]:         `[v1, v2, v0, v3]`
            // - corner[2]:         `[v2, v0, v1, v3]`
            let q0 = s.m.select(b, corner[2], p2, p0);
            let q0 = s.m.select(b, corner[1], p1, q0);
            let q1 = s.m.select(b, corner[2], p0, p1);
            let q1 = s.m.select(b, corner[1], p2, q1);
            let q2 = s.m.select(b, corner[2], p1, p2);
            let q2 = s.m.select(b, corner[1], p0, q2);
            out.push([q0, q1, q2, fourth]);
        }
        emitted.push(out);
    }

    // The rectangle's number: the triangle's, three vertices a rectangle.
    let mut number = None;
    if let Some(id) = primitive {
        let n = s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]);
        number = Some((id, n));
    }
    let stream = s.m.i8(0);
    for vertex in 0..VERTICES as usize {
        for (id, columns) in emitted.iter().enumerate() {
            let name = if s.outputs[id].comp == 9 {
                "storeOutput.f32"
            } else {
                "storeOutput.i32"
            };
            for (col, values) in columns.iter().enumerate() {
                let args = [
                    s.m.i32(id as u32),
                    s.m.i32(0),
                    s.m.i8(col as u8),
                    values[vertex],
                ];
                s.op(b, name, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        if let Some((id, n)) = number {
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(0), n];
            s.op(b, "storeOutput.i32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.op(b, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
    }
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

/// Column `col` of input `id` at vertex `vertex` of the triangle.
fn load(s: &mut Shader, id: usize, col: u8, vertex: u32) -> V {
    let (name, ty) = if s.inputs[id].comp == 9 {
        ("loadInput.f32", s.t.f32)
    } else {
        ("loadInput.i32", s.t.i32)
    };
    let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), s.m.i32(vertex)];
    let entry = s.entry;
    s.op(entry, name, Attr::ReadNone, ty, 4, &args)
}

/// Two floats are equal.
fn same(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.cmp(entry, pred::OEQ, a, b)
}

fn both(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.bin(entry, Bin::And, a, b)
}

fn either(s: &mut Shader, a: V, b: V) -> V {
    let entry = s.entry;
    s.m.bin(entry, Bin::Or, a, b)
}

fn not(s: &mut Shader, a: V) -> V {
    let (entry, on) = (s.entry, s.m.bool(true));
    s.m.bin(entry, Bin::Xor, a, on)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::validator::Validator;

    fn sig_elem(
        name: &str,
        index: u32,
        kind: u8,
        comp: u8,
        interp: u8,
        row: u32,
        col: u8,
        cols: u8,
    ) -> SigElement {
        SigElement {
            name: name.to_owned(),
            index,
            kind,
            comp,
            interp,
            row: Some(row),
            col,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        }
    }

    fn minimal_stage(pixel: bool, inputs: Vec<SigElement>, outputs: Vec<SigElement>) -> Vec<u8> {
        let mut s = Shader::new(pixel);
        s.inputs = inputs;
        s.outputs = outputs;
        s.m.terminate(s.entry, Term::Ret);
        s.finish()
    }

    #[test]
    fn rect_list_gs_validates_with_dxil_for_float_int_and_primitive_id() {
        let pos = sig_elem("SV_Position", 0, 3, 9, 4, 0, 0, 4);
        let uv = sig_elem("TEXCOORD", 0, 0, 9, 2, 1, 0, 2);
        let flat_id = sig_elem("TEXCOORD", 1, 0, 5, 1, 2, 0, 1);
        let prim_id = sig_elem("SV_PrimitiveID", 0, 10, 5, 1, 3, 0, 1);

        let vs_float_only = minimal_stage(false, Vec::new(), vec![pos.clone(), uv.clone()]);
        let vs_with_int = minimal_stage(
            false,
            Vec::new(),
            vec![pos.clone(), uv.clone(), flat_id.clone()],
        );
        let ps_plain = minimal_stage(
            true,
            vec![pos.clone(), uv.clone(), flat_id.clone()],
            Vec::new(),
        );
        let ps_prim = minimal_stage(
            true,
            vec![pos.clone(), uv.clone(), flat_id.clone(), prim_id],
            Vec::new(),
        );

        let cases: [(&str, &[u8], Option<&[u8]>, usize); 3] = [
            ("float_only", &vs_float_only, None, 2),
            ("float_and_flat_uint", &vs_with_int, Some(&ps_plain), 3),
            ("with_sv_primitive_id", &vs_with_int, Some(&ps_prim), 4),
        ];

        let mut validator = Validator::default_path().and_then(|p| Validator::load(Some(&p)).ok());

        for (label, vs, ps, expected_outputs) in cases {
            let mut gs = rect_list_gs(vs, ps)
                .unwrap_or_else(|e| panic!("rect_list_gs({label}) failed: {e}"));
            let container = Container::parse(&gs)
                .unwrap_or_else(|e| panic!("rect_list_gs({label}) container parse failed: {e}"));
            let osg = container
                .part(FourCC::OSG1)
                .unwrap_or_else(|| panic!("rect_list_gs({label}) missing OSG1"));
            let out_elems = super::super::signature(osg.data)
                .unwrap_or_else(|e| panic!("rect_list_gs({label}) OSG1 decode failed: {e}"));
            assert_eq!(
                out_elems.len(),
                expected_outputs,
                "unexpected output count for {label}"
            );

            if let Some(v) = validator.as_mut() {
                v.validate(&mut gs)
                    .unwrap_or_else(|e| panic!("dxil.dll rejected rect_list_gs({label}): {e}"));
            }
        }
    }
}
