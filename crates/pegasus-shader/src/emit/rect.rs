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
    let outputs = super::part_signature(&Container::parse(vs)?, FourCC::OSG1)?;
    let inputs = match ps {
        Some(bytes) => super::part_signature(&Container::parse(bytes)?, FourCC::ISG1)?,
        None => Vec::new(),
    };
    build(outputs, &inputs)
}

fn unsupported(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

/// Only synthesize a primitive ID when the vertex stage doesn't supply one.
/// Sharing a register requires disjoint columns and flat interpolation.
fn primitive_id(
    outputs: &[SigElement],
    inputs: &[SigElement],
) -> Result<Option<SigElement>, ShaderError> {
    if outputs.iter().any(|e| e.kind == 10) {
        return Ok(None);
    }
    let Some(id) = inputs.iter().find(|e| e.kind == 10 && e.row.is_some()) else {
        return Ok(None);
    };
    for e in outputs.iter().filter(|e| e.row == id.row) {
        let separate = e.col >= id.col + id.cols || id.col >= e.col + e.cols;
        if e.interp != 1 || !separate {
            return Err(unsupported(
                "a rectangle list whose primitive id shares a register with a vertex output",
            ));
        }
    }
    let mut extra = id.clone();
    extra.interp = 1;
    extra.usage = extra.component_mask();
    Ok(Some(extra))
}

/// Keep the incoming triangle and its completed strip in the same flat buffer.
/// The fourth lane initially repeats the last vertex for the triangle fallback.
struct Column {
    id: u32,
    col: u8,
    float: bool,
    values: [V; VERTICES as usize],
}

fn build(mut outputs: Vec<SigElement>, ps_inputs: &[SigElement]) -> Result<Vec<u8>, ShaderError> {
    let mut position = None;
    for (id, output) in outputs.iter().enumerate() {
        if output.row.is_none() {
            return Err(unsupported("a rectangle list output without a register"));
        }
        if (output.kind, output.comp, output.cols) == (3, 9, 4) {
            position.get_or_insert(id);
        }
    }
    let position = position
        .ok_or_else(|| unsupported("a rectangle list without a four-component position"))?;
    outputs.iter_mut().for_each(|output| {
        output.interp = super::varying_mode(output);
        output.usage = output.component_mask();
    });
    let extra = primitive_id(&outputs, ps_inputs)?;
    let scalars: u32 = outputs
        .iter()
        .chain(&extra)
        .map(|e| u32::from(e.cols))
        .sum();
    if scalars * VERTICES > MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }

    let mut s = Shader::new(false);
    s.geometry = Some(Geometry {
        max_vertices: VERTICES,
    });
    let mut columns = Vec::with_capacity(scalars as usize);
    let mut pos = 0;
    // Load the entire triangle in signature order before emitting any math.
    for (id, element) in outputs.iter().enumerate() {
        if id == position {
            pos = columns.len();
        }
        let float = element.comp == 9;
        let (op, ty) = if float {
            ("loadInput.f32", s.t.f32)
        } else {
            ("loadInput.i32", s.t.i32)
        };
        for col in 0..element.cols {
            let id = id as u32;
            let [a, b, c] = [0, 1, 2].map(|vertex| {
                let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), s.m.i32(vertex)];
                s.op(s.entry, op, Attr::ReadNone, ty, 4, &args)
            });
            columns.push(Column {
                id,
                col,
                float,
                values: [a, b, c, c],
            });
        }
    }
    s.inputs.clone_from(&outputs);
    s.outputs = outputs;

    let corner = detect_corner(&mut s, &columns[pos..pos + 4]);
    for column in &mut columns {
        column.values = if column.float {
            complete(&mut s, corner, column.values)
        } else {
            // Both triangles inherit the original provoking vertex.
            [column.values[0]; 4]
        };
    }

    if let Some(id) = extra {
        let number = s.op(
            s.entry,
            "primitiveID.i32",
            Attr::ReadNone,
            s.t.i32,
            108,
            &[],
        );
        columns.push(Column {
            id: s.outputs.len() as u32,
            col: 0,
            float: false,
            values: [number; 4],
        });
        s.outputs.push(id);
    }
    let stream = s.m.i8(0);
    for vertex in 0..VERTICES {
        emit_vertex(&mut s, stream, &columns, vertex as usize);
    }
    s.m.terminate(s.entry, Term::Ret);
    Ok(s.finish())
}

/// Commit the complete set of output columns before advancing the strip.
fn emit_vertex(s: &mut Shader, stream: V, columns: &[Column], vertex: usize) {
    for column in columns {
        let op = if column.float {
            "storeOutput.f32"
        } else {
            "storeOutput.i32"
        };
        let args = [
            s.m.i32(column.id),
            s.m.i32(0),
            s.m.i8(column.col),
            column.values[vertex],
        ];
        s.op(s.entry, op, Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.op(
        s.entry,
        "emitStream",
        Attr::NoUnwind,
        s.t.void,
        97,
        &[stream],
    );
}

/// A valid rectangle has equal positive W and three distinct XY pairs.
/// Prefer the earliest vertex that shares an axis with each neighbour.
fn detect_corner(s: &mut Shader, position: &[Column]) -> [V; 3] {
    let [x, y, w] = [0, 1, 3].map(|i| position[i].values);
    let b = s.entry;
    let zero = s.m.f32(0);
    let mut valid = s.m.cmp(b, pred::OGT, w[0], zero);
    for other in [w[1], w[2]] {
        let equal = s.m.cmp(b, pred::OEQ, other, w[0]);
        valid = s.m.bin(b, Bin::And, valid, equal);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let dx = s.m.cmp(b, pred::OEQ, x[i], x[j]);
        let dy = s.m.cmp(b, pred::OEQ, y[i], y[j]);
        let coincident = s.m.bin(b, Bin::And, dx, dy);
        let distinct = not(s, coincident);
        valid = s.m.bin(b, Bin::And, valid, distinct);
    }

    let mut chosen = [valid; 3];
    for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        let xj = s.m.cmp(b, pred::OEQ, x[i], x[j]);
        let yk = s.m.cmp(b, pred::OEQ, y[i], y[k]);
        let xk = s.m.cmp(b, pred::OEQ, x[i], x[k]);
        let yj = s.m.cmp(b, pred::OEQ, y[i], y[j]);
        let vertical = s.m.bin(b, Bin::And, xj, yk);
        let horizontal = s.m.bin(b, Bin::And, xk, yj);
        let aligned = s.m.bin(b, Bin::Or, vertical, horizontal);
        let mut take = s.m.bin(b, Bin::And, aligned, valid);
        for &prior in &chosen[..i] {
            let available = not(s, prior);
            take = s.m.bin(b, Bin::And, take, available);
        }
        chosen[i] = take;
    }
    chosen
}

fn not(s: &mut Shader, value: V) -> V {
    let one = s.m.bool(true);
    s.m.bin(s.entry, Bin::Xor, value, one)
}

fn complete(s: &mut Shader, corner: [V; 3], [p0, p1, p2, fallback]: [V; 4]) -> [V; 4] {
    let b = s.entry;
    // Extrapolate the opposite vertex. Without a corner the second
    // triangle degenerates and the first retains the input winding.
    let mut fourth = fallback;
    for (selected, (a, c, at)) in corner
        .into_iter()
        .zip([(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)])
    {
        let sum = s.m.bin(b, Bin::Add, a, c);
        let opposite = s.m.bin(b, Bin::Sub, sum, at);
        fourth = s.m.select(b, selected, opposite, fourth);
    }
    // Rotate the strip start to the detected corner without reversing it.
    let [q0, q1, q2] = [(p0, p1, p2), (p1, p2, p0), (p2, p0, p1)].map(|(here, next, prev)| {
        let start = s.m.select(b, corner[2], prev, here);
        s.m.select(b, corner[1], next, start)
    });
    [q0, q1, q2, fourth]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::validator::Validator;

    #[allow(clippy::too_many_arguments)]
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
    fn allocation_errors_precede_missing_position() {
        let mut e = sig_elem("COLOR", 0, 0, 5, 1, 1, 0, 2);
        assert_eq!(
            build(vec![e.clone()], &[]),
            Err(unsupported(
                "a rectangle list without a four-component position"
            ))
        );
        e.row = None;
        assert_eq!(
            build(vec![e], &[]),
            Err(unsupported("a rectangle list output without a register"))
        );
    }

    #[test]
    fn primitive_id_needs_free_columns_in_a_flat_row() {
        let pos = sig_elem("SV_Position", 0, 3, 9, 4, 0, 0, 4);
        let flat = sig_elem("COLOR", 0, 0, 5, 1, 1, 0, 2);
        let id = sig_elem("SV_PrimitiveID", 0, 10, 5, 1, 1, 2, 1);
        let requested = std::slice::from_ref(&id);
        let mut outputs = vec![pos, flat];
        assert_eq!(primitive_id(&outputs, requested), Ok(Some(id.clone())));
        let clash = unsupported(
            "a rectangle list whose primitive id shares a register with a vertex output",
        );
        outputs[1].interp = 2;
        assert_eq!(primitive_id(&outputs, requested), Err(clash));
        outputs[1].interp = 1;
        outputs[1].cols = 3;
        assert!(primitive_id(&outputs, requested).is_err());
        outputs.push(id.clone());
        assert_eq!(primitive_id(&outputs, requested), Ok(None));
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
