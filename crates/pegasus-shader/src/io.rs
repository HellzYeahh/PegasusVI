//! I/O raising (decision 0003): what a program's input registers, its
//! interpolation and its exports mean.
//!
//! Pixel shaders get the VGPRs `SPI_PS_INPUT_ADDR` enables, in a fixed
//! order (barycentrics, then position, front face...). `v_interp_p1` and
//! `v_interp_p2` (and their f16 forms) evaluate an attribute from a pair of
//! barycentrics; `v_interp_mov` reads one vertex's value. After the 32-bit
//! export patch ([`NativeProgram::patched_code`]) exports carry plain
//! 32-bit values: `mrt<n>` is render target n, `mrtz` depth, stencil and
//! sample mask, `null` nothing. A lane whose EXEC bit is clear at the
//! export that ends the program (`done`) is discarded: that export's guard
//! after structurisation.
//!
//! Vertex shaders that run as the hardware VS get the vertex id in v0, the
//! primitive id in v2 and the instance id in v3; the fetch shader loads
//! channel k of each attribute into its VGPR + k. `exp pos0` is the
//! position, `exp param<n>` the output with parameter n.
//!
//! Attributes and outputs are named by their row: a register of the
//! container's signature part.
//!
//! Compute programs get the thread id in the group in v0-v2 and the group
//! id in the SGPRs after the user data, as `COMPUTE_PGM_RSRC2` enables them.
//!
//! Mesh programs run as one NGG stage. The program computes its thread
//! index from the wave index (s3 bits 24-27) and the lane (`v_mbcnt`), and
//! its group id from v5 of the first lane (`v_readfirstlane`: the group
//! times the group size). Lane n exports vertex n (`exp pos`, `exp param`)
//! and primitive n (`exp prim`: 10-bit vertex indices at bits 0, 10, 20,
//! bit 31 culls); `param` entries with bit 7 are per-primitive outputs. One
//! lane sends the output counts (`s_sendmsg` GS_ALLOC_REQ, m0 = vertices |
//! primitives << 12).

use std::collections::HashMap;

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value, operand_reads};
use crate::native::{HwStage, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use crate::resource::Site;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    VertexId,
    PrimitiveId,
    InstanceId,
    /// A vertex attribute the fetch shader loads.
    Attribute {
        row: u8,
        channel: u8,
    },
    /// `index` 0 is i, 1 is j (2 the pull model's w).
    Barycentric {
        kind: Barycentric,
        index: u8,
    },
    /// Pixel position channel (0-3: x, y, z, w).
    Position(u8),
    FrontFace,
    /// Sample id and other bits.
    Ancillary,
    SampleCoverage,
    FixedPosition,
    LineStipple,
    /// Compute: thread-group id component (an SGPR).
    GroupId(u8),
    /// Compute: thread id within the group, component (a VGPR).
    ThreadIdInGroup(u8),
    /// Compute: the thread-group info SGPR (wave index and count).
    GroupInfo,
    /// Mesh: v5, the group id times the group size (read as uniform).
    MeshGroup,
    /// Mesh: s3, the wave's index in the group in bits 24-27.
    MergedWaveInfo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Barycentric {
    PerspectiveSample,
    PerspectiveCenter,
    PerspectiveCentroid,
    PerspectivePullModel,
    LinearSample,
    LinearCenter,
    LinearCentroid,
}

/// The pixel input VGPRs in hardware order: one entry per
/// `SPI_PS_INPUT_ADDR` bit.
const PS_VGPRS: [(u8, Option<Barycentric>); 16] = [
    (2, Some(Barycentric::PerspectiveSample)),
    (2, Some(Barycentric::PerspectiveCenter)),
    (2, Some(Barycentric::PerspectiveCentroid)),
    (3, Some(Barycentric::PerspectivePullModel)),
    (2, Some(Barycentric::LinearSample)),
    (2, Some(Barycentric::LinearCenter)),
    (2, Some(Barycentric::LinearCentroid)),
    (1, None), // line stipple
    (1, None), // position x
    (1, None), // y
    (1, None), // z
    (1, None), // w
    (1, None), // front face
    (1, None), // ancillary
    (1, None), // sample coverage
    (1, None), // fixed-point position
];

fn ps_system(bit: usize) -> Input {
    match bit {
        7 => Input::LineStipple,
        8..=11 => Input::Position(bit as u8 - 8),
        12 => Input::FrontFace,
        13 => Input::Ancillary,
        14 => Input::SampleCoverage,
        _ => Input::FixedPosition,
    }
}

/// An attribute channel of the input signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attribute {
    pub usage: Usage,
    pub row: u8,
    pub channel: u8,
    /// The upper f16 half of the channel (packed fp16 inputs).
    pub high: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Interp {
    /// This site's result (`v_interp_p2*`) is the attribute interpolated
    /// with `barycentric`; `first` are the `v_interp_p1*` halves it
    /// completes (one per path where the compiler shares a first half).
    Interpolated {
        attribute: Attribute,
        barycentric: Barycentric,
        first: Vec<Site>,
    },
    /// One vertex's value (`v_interp_mov_f32`), as encoded: 0 for P10,
    /// 1 for P20, 2 for P0 (the provoking vertex).
    Vertex { attribute: Attribute, vertex: u8 },
    /// A half of an interpolation whose i or j is computed rather than
    /// loaded: each half evaluates as the hardware does, from the
    /// attribute's vertex values (`v_interp_p1*`: P0 + i P10, with P10 =
    /// P1 - P0; `v_interp_p2*`: its old dst + j P20, with P20 = P2 - P0).
    Weighted { attribute: Attribute },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Color(u8),
    /// Depth, stencil, sample mask (channels as `DB_SHADER_CONTROL` enables).
    Depth,
    Null,
    Position(u8),
    Param {
        usage: Usage,
        row: u8,
    },
    /// `param0` of a vertex shader without outputs: the hardware wants one
    /// parameter export regardless.
    Unread,
    /// The primitive export of a merged or mesh stage.
    Primitive,
    /// A mesh program's per-primitive output (a row of `PSG1`).
    PrimitiveParam {
        usage: Usage,
        row: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Export {
    pub site: Site,
    pub target: Target,
    /// Per channel, as the instruction enables them.
    pub values: [Option<Value>; 4],
    /// Two f16 values per dword.
    pub compressed: bool,
    /// The program's last export (for pixels: kills the lanes not in EXEC).
    pub done: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Io {
    /// Input values the hardware loads, with their meaning; other VGPRs
    /// read before written hold undefined values.
    pub inputs: Vec<(Value, Input)>,
    pub interps: Vec<(Site, Interp)>,
    pub exports: Vec<Export>,
    /// Compute: how many SGPRs the hardware initializes
    /// ([`ComputeIo::initialized_sgprs`](crate::native::ComputeIo::initialized_sgprs)).
    pub initialized_sgprs: Option<u8>,
}

/// Raises the I/O of `p`, built from `native`'s patched code. Fails for
/// stages whose stage data is not read and on constructs not covered yet.
pub fn raise(p: &Program, native: &NativeProgram) -> Result<Io, ShaderError> {
    let _span = pegasus_tracy::zone!("pegasus::shader::io_raise");
    let mut io = Io::default();
    let (attributes, params) = bind_inputs(p, native, &mut io)?;
    let mut interpolation = Interpolation {
        program: p,
        attributes,
        origins: None,
    };
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            let unsupported = |what| ShaderError::Unsupported {
                offset: inst.machine.offset,
                what,
            };
            match &inst.fields {
                Fields::Exp {
                    target,
                    src,
                    compr,
                    done,
                    ..
                } => {
                    let target = export_target(*target, params).map_err(unsupported)?;
                    let values = src.map(|op| vector_read(inst, op.as_ref()));
                    io.exports.push(Export {
                        site,
                        target,
                        values,
                        compressed: *compr,
                        done: *done,
                    });
                }
                Fields::Vintrp { .. } => interpolation
                    .record(inst, site, &mut io)
                    .map_err(unsupported)?,
                Fields::Valu(_) if inst.name().starts_with("v_interp_") => {
                    interpolation
                        .record(inst, site, &mut io)
                        .map_err(unsupported)?;
                }
                _ => {}
            }
        }
    }
    Ok(io)
}

/// Index hardware bindings by register, then visit only live inputs in SSA
/// order. The first binding wins when fetch channels overlap system values.
fn bind_inputs<'a>(
    p: &Program,
    native: &'a NativeProgram,
    io: &mut Io,
) -> Result<(&'a [PsInput], &'a [VsOutput]), ShaderError> {
    let mut vectors = [None; 256];
    let mut scalars = [None; crate::ir::PARKED as usize];
    let mut attributes = &[][..];
    let mut params = &[][..];
    match (native.stage, &native.io) {
        (
            HwStage::Ps,
            StageIo::Ps {
                inputs, input_addr, ..
            },
        ) => {
            attributes = inputs;
            let mut next = 0;
            for (bit, (width, kind)) in PS_VGPRS.into_iter().enumerate() {
                if input_addr & (1 << bit) != 0 {
                    for index in 0..width {
                        vectors[next] = Some(match kind {
                            Some(kind) => Input::Barycentric { kind, index },
                            None => ps_system(bit),
                        });
                        next += 1;
                    }
                }
            }
        }
        (HwStage::Vs, StageIo::Vs { inputs, outputs }) => {
            params = outputs;
            vectors[0] = Some(Input::VertexId);
            vectors[2] = Some(Input::PrimitiveId);
            vectors[3] = Some(Input::InstanceId);
            for input in inputs {
                let mut mask = input.mask & 15;
                while mask != 0 {
                    let channel = mask.trailing_zeros() as u8;
                    mask &= mask - 1;
                    // Fetch channels are consecutive VGPRs. Only enabled
                    // channels must fit, including a final channel at v255.
                    let reg = input
                        .vgpr
                        .checked_add(channel)
                        .ok_or(ShaderError::Malformed("vertex input exceeds v255"))?;
                    vectors[reg as usize].get_or_insert(Input::Attribute {
                        row: input.row,
                        channel,
                    });
                }
            }
        }
        (HwStage::Cs, StageIo::Cs(cs)) => {
            io.initialized_sgprs = Some(cs.initialized_sgprs());
            for axis in 0..cs.thread_id_vgprs() {
                vectors[axis as usize] = Some(Input::ThreadIdInGroup(axis));
            }
            let (ids, info) = cs.system_sgprs();
            for (axis, id) in ids.into_iter().enumerate() {
                if let Some(reg) = id {
                    scalars[reg as usize] = Some(Input::GroupId(axis as u8));
                }
            }
            if let Some(reg) = info {
                scalars[reg as usize] = Some(Input::GroupInfo);
            }
        }
        (HwStage::Ms, StageIo::Ms(ms)) => {
            check_mesh_group(p)?;
            params = &ms.outputs;
            vectors[5] = Some(Input::MeshGroup);
            scalars[3] = Some(Input::MergedWaveInfo);
        }
        _ => {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "I/O of this stage",
            });
        }
    }

    for &(reg, value) in &p.inputs {
        let input = match reg {
            Reg::V(v) => vectors[v as usize],
            Reg::S(s) => scalars.get(s as usize).copied().flatten(),
            Reg::Scc => None,
        };
        if let Some(input) = input {
            io.inputs.push((value, input));
        }
    }
    Ok((attributes, params))
}

/// An EXEC test with distinct destinations carries no active lanes down
/// the zero edge. If both arms meet immediately the other arm still counts.
fn carries_lanes(from: &crate::ir::Block, to: usize) -> bool {
    let Exit::Branch { taken, not_taken } = from.exit else {
        return true;
    };
    if taken == not_taken {
        return true;
    }
    match from.insts.last().map(Inst::name) {
        Some("s_cbranch_execz") => to != taken,
        Some("s_cbranch_execnz") => to != not_taken,
        _ => true,
    }
}

fn check_mesh_group(p: &Program) -> Result<(), ShaderError> {
    const GROUP: Reg = Reg::V(5);
    let mut group: Vec<_> = p
        .inputs
        .iter()
        .filter_map(|&(reg, value)| (reg == GROUP).then_some(value))
        .collect();
    if group.is_empty() {
        return Ok(());
    }

    // Propagate every reachable phi per pass, including back edges on
    // subsequent passes. Only the first lane can supply the group value.
    loop {
        let before = group.len();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                if !group.contains(&phi.value)
                    && phi.args.iter().zip(&block.preds).any(|(arg, &pred)| {
                        group.contains(arg) && carries_lanes(&p.blocks[pred], b)
                    })
                {
                    group.push(phi.value);
                }
            }
        }
        if group.len() == before {
            break;
        }
    }
    for inst in p.blocks.iter().flat_map(|block| &block.insts) {
        let Some(value) = inst.read(GROUP) else {
            continue;
        };
        if !group.contains(&value) || inst.name() == "v_readfirstlane_b32" {
            continue;
        }
        // A masked write implicitly keeps the old value in inactive lanes.
        // Count a simultaneous read only if the operands actually use v5.
        if inst.write(GROUP).is_none() || operand_reads(p, inst).contains(&GROUP) {
            return Err(ShaderError::Unsupported {
                offset: inst.machine.offset,
                what: "the mesh group input read per lane",
            });
        }
    }
    Ok(())
}

fn export_target(number: u8, params: &[VsOutput]) -> Result<Target, &'static str> {
    Ok(match number {
        0..=7 => Target::Color(number),
        8 => Target::Depth,
        9 => Target::Null,
        12..=16 => Target::Position(number - 12),
        20 => Target::Primitive,
        32 if params.is_empty() => Target::Unread,
        32..=63 => {
            let output = params
                .iter()
                .find(|p| p.param & 0x7f == number - 32)
                .ok_or("a parameter export the stage data does not list")?;
            let VsOutput {
                usage, row, param, ..
            } = *output;
            if param & 0x80 == 0 {
                Target::Param { usage, row }
            } else {
                Target::PrimitiveParam { usage, row }
            }
        }
        _ => return Err("an export target"),
    })
}

fn vector_read(inst: &Inst, op: Option<&Operand>) -> Option<Value> {
    match op {
        Some(Operand::Vector { reg, .. }) => inst.read(Reg::V(*reg)),
        _ => None,
    }
}

const MISSING_FIRST: &str = "an interpolation without its first half";

struct Interpolation<'a> {
    program: &'a Program,
    attributes: &'a [PsInput],
    origins: Option<Origins<'a>>,
}

impl Interpolation<'_> {
    fn attribute(&self, operand: &Operand) -> Result<Attribute, &'static str> {
        let Operand::Attr { index, chan, high } = *operand else {
            return Err("an interpolation operand");
        };
        let input = self
            .attributes
            .iter()
            .find(|a| a.attr == index)
            .ok_or("an interpolated attribute the stage data does not list")?;
        Ok(Attribute {
            usage: input.usage,
            row: input.row,
            channel: chan,
            high,
        })
    }

    fn record(&mut self, inst: &Inst, site: Site, io: &mut Io) -> Result<(), &'static str> {
        // VINTRP accumulates in the old destination. The half-precision
        // encoding supplies the accumulator explicitly as source 2.
        let (attr, attribute, acc, j) = match &inst.fields {
            Fields::Vintrp { dst, src, attr } => {
                let attribute = self.attribute(attr)?;
                match (inst.name(), src) {
                    ("v_interp_mov_f32", &Operand::Const(vertex)) => {
                        io.interps
                            .push((site, Interp::Vertex { attribute, vertex }));
                        return Ok(());
                    }
                    ("v_interp_p1_f32", _) => return Ok(()),
                    ("v_interp_p2_f32", Operand::Vector { reg, .. }) => {
                        let Operand::Vector { reg: dest, .. } = *dst else {
                            return Err("an interpolation operand");
                        };
                        (
                            attr,
                            attribute,
                            inst.read(Reg::V(dest)),
                            inst.read(Reg::V(*reg)),
                        )
                    }
                    _ => return Err("an interpolation form"),
                }
            }
            Fields::Valu(_) if inst.name() == "v_interp_p1ll_f16" => return Ok(()),
            Fields::Valu(v) if inst.name() == "v_interp_p2_f16" => {
                let attr = v.src.first().ok_or("an interpolation operand")?;
                (
                    attr,
                    self.attribute(attr)?,
                    vector_read(inst, v.src.get(2)),
                    vector_read(inst, v.src.get(1)),
                )
            }
            _ => return Err("an interpolation form"),
        };

        // Resolve the entire chain first. An undefined path is an error even
        // when a different path already requires weighted interpolation.
        let acc = acc.ok_or(MISSING_FIRST)?;
        let origins = self
            .origins
            .get_or_insert_with(|| Origins::index(self.program));
        let mut first = Vec::new();
        origins.trace(acc, &mut Vec::new(), &mut first)?;
        let mut kind = barycentric(&io.inputs, j, 1);
        for &(b, i) in &first {
            let producer = &self.program.blocks[b].insts[i];
            let (other, weight) = match (&producer.fields, producer.name()) {
                (Fields::Vintrp { attr, src, .. }, "v_interp_p1_f32") => (attr, src),
                (Fields::Valu(v), "v_interp_p1ll_f16") => {
                    let [attr, src, ..] = v.src.as_slice() else {
                        return Err(MISSING_FIRST);
                    };
                    (attr, src)
                }
                _ => return Err(MISSING_FIRST),
            };
            let Operand::Vector { reg, .. } = *weight else {
                return Err(MISSING_FIRST);
            };
            if other != attr {
                return Err("interpolation halves of different attributes");
            }
            if kind.is_some() && barycentric(&io.inputs, producer.read(Reg::V(reg)), 0) != kind {
                kind = None;
            }
        }

        let result = if let Some(barycentric) = kind {
            Interp::Interpolated {
                attribute,
                barycentric,
                first,
            }
        } else {
            // Computed weights need both instructions. Record a shared first
            // half just once, before its earliest consumer.
            for start in first {
                if !io.interps.iter().any(|&(s, _)| s == start) {
                    io.interps.push((start, Interp::Weighted { attribute }));
                }
            }
            Interp::Weighted { attribute }
        };
        io.interps.push((site, result));
        Ok(())
    }
}

fn barycentric(inputs: &[(Value, Input)], value: Option<Value>, axis: u8) -> Option<Barycentric> {
    let value = value?;
    match inputs.iter().find(|(v, _)| *v == value)?.1 {
        Input::Barycentric { kind, index } if index == axis => Some(kind),
        _ => None,
    }
}

/// Built on demand only for shaders with a second interpolation half.
/// Borrow phi argument lists so following a join needs no block lookup.
#[derive(Default)]
struct Origins<'a> {
    writes: HashMap<Value, Site>,
    joins: HashMap<Value, &'a [Value]>,
}

impl<'a> Origins<'a> {
    fn index(p: &'a Program) -> Self {
        let mut index = Self::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                index.joins.insert(phi.value, &phi.args);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, value) in &inst.writes {
                    index.writes.insert(value, (b, i));
                }
            }
        }
        index
    }

    fn trace(
        &self,
        value: Value,
        seen: &mut Vec<Value>,
        first: &mut Vec<Site>,
    ) -> Result<(), &'static str> {
        if let Some(&site) = self.writes.get(&value) {
            if !first.contains(&site) {
                first.push(site);
            }
        } else if !seen.contains(&value) {
            let &args = self.joins.get(&value).ok_or(MISSING_FIRST)?;
            seen.push(value);
            for &arg in args {
                self.trace(arg, seen, first)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_fetch_checks_only_enabled_channels_through_v255() {
        let p = Program {
            wave64: false,
            vgprs: 256,
            blocks: vec![],
            inputs: [0, 1, 254, 255]
                .map(|r| (Reg::V(r), Value(r.into())))
                .into(),
            ray_sites: None,
        };
        let fetch = |vgpr, mask| NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            code: vec![],
            io: StageIo::Vs {
                inputs: vec![crate::native::VsInput {
                    usage: Usage::Generic,
                    row: 7,
                    mask,
                    vgpr,
                }],
                outputs: vec![],
            },
        };
        let vertex_id = (Value(0), Input::VertexId);
        let attribute = |reg, channel| (Value(reg), Input::Attribute { row: 7, channel });
        for channel in 0..4 {
            let last = fetch(255 - channel, 1 << channel);
            assert_eq!(
                raise(&p, &last).unwrap().inputs,
                [vertex_id, attribute(255, channel)]
            );
        }
        assert_eq!(
            raise(&p, &fetch(254, 0b0011)).unwrap().inputs,
            [vertex_id, attribute(254, 0), attribute(255, 1)]
        );
        // v256 would collide with VertexId. v257 would silently populate v1.
        for (base, mask) in [(253, 0b1111), (255, 0b0100)] {
            assert_eq!(
                raise(&p, &fetch(base, mask)),
                Err(ShaderError::Malformed("vertex input exceeds v255"))
            );
        }
    }

    #[test]
    fn interpolation_tracks_shared_first_half_and_computed_weights() {
        // Both v_interp_p2_f16 instructions read v4 as their accumulator.
        let code = [
            0xd7420004u32,
            256 << 9,
            0xd75a0005,
            (257 << 9) | (260 << 18),
            0xd75a0006,
            (257 << 9) | (260 << 18),
            0xbf810000,
        ]
        .map(u32::to_le_bytes);
        let p = crate::ir::build(code.as_flattened(), false, 7).unwrap();
        let input = PsInput {
            usage: Usage::Generic,
            row: 3,
            mask: 1,
            attr: 0,
            flat: false,
            fp16: true,
            pack2: false,
            row2: 0,
        };
        let mut native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 7,
            layout: vec![],
            used: vec![],
            code: vec![],
            io: StageIo::Ps {
                inputs: vec![input],
                input_addr: 2,
                db_shader_control: 0,
                patches: vec![],
            },
        };
        let direct = raise(&p, &native).unwrap().interps;
        assert_eq!(direct.len(), 2);
        for (_, interp) in direct {
            assert!(matches!(interp, Interp::Interpolated {
                barycentric: Barycentric::PerspectiveCenter, first, ..
            } if first == [(0, 0)]));
        }

        let StageIo::Ps { input_addr, .. } = &mut native.io else {
            unreachable!()
        };
        *input_addr = 0;
        let weighted = raise(&p, &native).unwrap().interps;
        assert_eq!(weighted.len(), 3);
        for (i, (site, interp)) in weighted.into_iter().enumerate() {
            assert_eq!(site, (0, i));
            assert!(matches!(interp, Interp::Weighted { .. }));
        }
    }
}
