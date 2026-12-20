//! Object-space triangle positions and the committed instance transform.

#[cfg(test)]
use lowering::TrianglePositions;
pub(crate) use lowering::emit_triangle_positions;

// The traversal emitter calls this only at recognized position sites.
mod lowering {
    use crate::emit::bitcode::{Attr, Bin, Cast, Term, V, pred};
    use crate::emit::shader::Shader;
    use crate::emit::sites::{RTAS_VIEWS, SLOT_RTAS};

    const SLOT_POOL: u8 = 254;
    const COMMITTED_STATUS: u32 = 184;
    const COMMITTED_TRIANGLE_HIT: u32 = 1;
    const COMMITTED_OBJECT_TO_WORLD: u32 = 188;
    const COMMITTED_INSTANCE_INDEX: u32 = 207;
    const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    const COMMITTED_PRIMITIVE_INDEX: u32 = 210;

    /// Results available at `join`. The two predicates are i1 and every
    /// payload component is an i32, ready for a VGPR write without conversion.
    pub(crate) struct TrianglePositions {
        pub join: usize,
        #[cfg_attr(not(test), allow(dead_code))]
        pub hit: V,
        /// A committed triangle with a resident copy of its positions.
        pub valid: V,
        /// Index order, after the geometry transform. Zero without a copy.
        pub vertices: [[V; 3]; 3],
        /// Row-major instance transform, including translation. Zero on miss.
        pub object_to_world: [[V; 4]; 3],
        /// The pool is already decoded. Disable exponent and OBB adjustments.
        #[cfg_attr(not(test), allow(dead_code))]
        pub blas_header: V,
    }

    /// Read host-owned positions only. Shader::op clamps general raw offsets
    /// below 2 GiB. The pool can be 4095 MiB, so keep the full unsigned byte
    /// offset here. Only committed indices and matching host copy data may
    /// supply addresses, never guest VGPRs. Use i32 even for float payloads
    /// to preserve every bit, including the all-ones missing-copy sentinel.
    fn load(s: &mut Shader, block: usize, buffer: V, byte: V, mask: u8) -> V {
        let i = s.t.i32;
        let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i; 5]);
        let mask = s.m.i8(mask);
        let ty =
            s.m.func_ty(ret, vec![i, s.t.handle, i, i, s.m.type_of(mask), i]);
        s.m.ptr(ty);
        let op =
            s.m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
        let args = vec![s.m.i32(139), buffer, byte, s.m.undef(i), mask, s.m.i32(4)];
        s.m.call(block, op, args)
    }

    fn word(s: &mut Shader, block: usize, buffer: V, byte: V) -> V {
        let loaded = load(s, block, buffer, byte, 1);
        s.m.extract(block, loaded, 0)
    }

    /// At copy + 4*(G+2) the host stores three contiguous float3s per
    /// triangle. Header word G+1 is the total count, not vertex data.
    fn read_vertices(
        s: &mut Shader,
        block: usize,
        pool: V,
        copy: V,
        geometry: V,
        primitive: V,
    ) -> [[V; 3]; 3] {
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let stride = s.m.i32(36);
        let count = word(s, block, pool, copy);
        let index = s.m.bin(block, Bin::Mul, geometry, four);
        let table = s.m.bin(block, Bin::Add, copy, four);
        let entry = s.m.bin(block, Bin::Add, table, index);
        let first = word(s, block, pool, entry);

        let bytes = s.m.bin(block, Bin::Mul, count, four);
        let header = s.m.bin(block, Bin::Add, bytes, eight);
        let start = s.m.bin(block, Bin::Add, copy, header);
        let triangle = s.m.bin(block, Bin::Add, first, primitive);
        let offset = s.m.bin(block, Bin::Mul, triangle, stride);
        let base = s.m.bin(block, Bin::Add, start, offset);
        [0, 12, 24].map(|delta| {
            let at = if delta == 0 {
                base
            } else {
                let step = s.m.i32(delta);
                s.m.bin(block, Bin::Add, base, step)
            };
            let xyz = load(s, block, pool, at, 0b0111);
            [0, 1, 2].map(|component| s.m.extract(block, xyz, component))
        })
    }

    /// Finish a traced query in an open, active-lane block. Pass the same
    /// zero-based view as TraceRayInline (t248+k and USER_RTAS+k), then
    /// continue emission in the returned join block. No traversal is started.
    pub(crate) fn emit_triangle_positions(
        s: &mut Shader,
        query: usize,
        rq: V,
        view: u32,
    ) -> Result<TrianglePositions, &'static str> {
        if view >= u32::from(RTAS_VIEWS) {
            return Err("position view exceeds available RTAS slots");
        }
        let slot = SLOT_RTAS + view as u8;
        if !s.root_srvs.iter().any(|&(reg, _)| reg == slot) {
            return Err("position view requires the matching TLAS root SRV");
        }
        let instances = s.root_uav_handle(slot);
        let pool = s.root_uav_handle(SLOT_POOL);
        let i = s.t.i32;
        let scalar = |s: &mut Shader, block, op| {
            s.op(
                block,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                i,
                op,
                &[rq],
            )
        };
        let status = scalar(s, query, COMMITTED_STATUS);
        let triangle = s.m.i32(COMMITTED_TRIANGLE_HIT);
        let hit = s.m.cmp(query, pred::EQ, status, triangle);
        let committed = s.m.new_block();
        let present = s.m.new_block();
        let join = s.m.new_block();
        // RDNA4 requires control dependence on a triangle hit for every
        // committed triangle getter. A select after an eager call is unsafe.
        s.m.terminate(query, Term::CondBr(hit, committed, join));

        // The TLAS array is indexed by instance ordinal, never InstanceID.
        // GeometryIndex is the raw DXR index, before console field packing.
        let instance = scalar(s, committed, COMMITTED_INSTANCE_INDEX);
        let geometry = scalar(s, committed, COMMITTED_GEOMETRY_INDEX);
        let primitive = scalar(s, committed, COMMITTED_PRIMITIVE_INDEX);
        let four = s.m.i32(4);
        let byte = s.m.bin(committed, Bin::Mul, instance, four);
        let copy = word(s, committed, instances, byte);
        let none = s.m.i32(u32::MAX);
        let missing = s.m.cmp(committed, pred::EQ, copy, none);
        let rows = [0, 1, 2].map(|r| {
            let row = s.m.i32(r);
            [0, 1, 2, 3].map(|c| {
                let col = s.m.i8(c);
                let value = s.op(
                    committed,
                    "rayQuery_StateMatrix.f32",
                    Attr::ReadOnly,
                    s.t.f32,
                    COMMITTED_OBJECT_TO_WORLD,
                    &[rq, row, col],
                );
                s.m.cast(committed, Cast::Bitcast, value, i)
            })
        });
        s.m.terminate(committed, Term::CondBr(missing, join, present));
        let xyz = read_vertices(s, present, pool, copy, geometry, primitive);
        s.m.terminate(present, Term::Br(join));

        let zero = s.m.i32(0);
        let no = s.m.bool(false);
        let yes = s.m.bool(true);
        let mut merge = |miss, absent, found| {
            let phi = s.m.phi(join, s.m.type_of(found));
            s.m.set_phi(
                phi,
                vec![(miss, query), (absent, committed), (found, present)],
            );
            phi
        };
        Ok(TrianglePositions {
            join,
            hit,
            valid: merge(no, no, yes),
            vertices: xyz.map(|v| v.map(|x| merge(zero, zero, x))),
            object_to_world: rows.map(|r| r.map(|x| merge(zero, x, x))),
            blas_header: zero,
        })
    }
}

#[cfg(test)]
mod lowering_tests {
    use super::{TrianglePositions, emit_triangle_positions};
    use crate::dxbc::{Container, FourCC};
    use crate::emit::bitcode::{Attr, Bin, Cast, Module, Term, V, opt};
    use crate::emit::shader::Shader;
    use crate::emit::sites::{RTAS_VIEWS, SLOT_RTAS};
    use crate::emit::validator::Validator;

    #[test]
    fn rejects_bad_or_unbound_views_before_emitting() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let dummy = s.m.i32(0);
        s.rtas_handle(SLOT_RTAS);
        for view in [1, u32::from(RTAS_VIEWS), 256, u32::MAX] {
            assert!(emit_triangle_positions(&mut s, entry, dummy, view).is_err());
        }
        assert!(s.root_uavs.is_empty());
        assert_eq!(s.m.block_count(), 1);
        assert!(s.m.block_term(entry).is_none());
    }

    // Check both edges of each branch, including the paths which must not
    // touch the instance array or pool. Recheck after all optimization passes.
    fn assert_guards(m: &Module, query: usize, join: usize) {
        let Term::CondBr(test, hit, miss) = m.block_term(query).unwrap() else {
            panic!("missing status guard")
        };
        assert_eq!(miss, join);
        let status = m.cmp_eq_const_lhs(test, 1).expect("triangle comparison");
        assert_eq!(m.block_dx_ops(query), [(status, 184)]);
        let Term::CondBr(test, missing, present) = m.block_term(hit).unwrap() else {
            panic!("missing copy guard")
        };
        assert!(m.cmp_eq_const_lhs(test, -1).is_some());
        assert_eq!(missing, join);
        assert!(matches!(m.block_term(present), Some(Term::Br(dst)) if dst == join));

        let mut fields = Vec::new();
        let mut matrix = 0;
        let mut loads = [0, 0];
        for block in 0..m.block_count() {
            for (_, opcode) in m.block_dx_ops(block) {
                match opcode {
                    207..=210 => {
                        assert_eq!(block, hit);
                        fields.push(opcode);
                    }
                    188 => {
                        assert_eq!(block, hit);
                        matrix += 1;
                    }
                    139 if block == hit => loads[0] += 1,
                    139 if block == present => loads[1] += 1,
                    139 => panic!("unguarded buffer read"),
                    _ => {}
                }
            }
        }
        fields.sort_unstable();
        assert_eq!(fields, [207, 209, 210]); // InstanceIndex, never InstanceID (208)
        assert_eq!(matrix, 12);
        assert_eq!(loads, [1, 5]); // instance, then G + first[g] + three float3s
    }

    // Keep each component separately observable. One record per dispatch X
    // contains hit, valid, header, nine vertex words and twelve matrix words.
    fn write_record(s: &mut Shader, lane: V, p: TrianglePositions) {
        let b = p.join;
        let i = s.t.i32;
        let hit = s.m.cast(b, Cast::ZExt, p.hit, i);
        let valid = s.m.cast(b, Cast::ZExt, p.valid, i);
        assert_eq!(s.m.int_value(p.blas_header), Some(0));
        let words: Vec<_> = [hit, valid, p.blas_header]
            .into_iter()
            .chain(p.vertices.into_iter().flatten())
            .chain(p.object_to_world.into_iter().flatten())
            .collect();
        assert_eq!(words.len(), 24);
        let output = s.root_uav_handle(0);
        let stride = s.m.i32(96);
        let base = s.m.bin(b, Bin::Mul, lane, stride);
        let undef = s.m.undef(i);
        let mask = s.m.i8(15);
        let align = s.m.i32(4);
        for (n, chunk) in words.chunks_exact(4).enumerate() {
            let offset = s.m.i32(16 * n as u32);
            let at = s.m.bin(b, Bin::Add, base, offset);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[
                    output, at, undef, chunk[0], chunk[1], chunk[2], chunk[3], mask, align,
                ],
            );
        }
        s.m.terminate(b, Term::Ret);
    }

    fn probe(wave: u32, view: u8) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.wave_size = Some(wave);
        let entry = s.entry;
        let slot = SLOT_RTAS + view;
        let tlas = s.rtas_handle(slot);
        let zero = s.m.i32(0);
        let lane = s.op(entry, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let flags = s.m.i32(0x201); // force opaque, skip procedural
        let rq = s.op(
            entry,
            "allocateRayQuery",
            Attr::NoUnwind,
            s.t.i32,
            178,
            &[flags],
        );
        let mask = s.m.i32(0xff);
        let z = s.m.f32(0);
        let forward = s.m.f32(1f32.to_bits());
        let far = s.m.f32(100f32.to_bits());
        s.op(
            entry,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            s.t.void,
            179,
            &[rq, tlas, zero, mask, z, z, z, z, z, z, forward, far],
        );
        let step = s.m.new_block();
        let query = s.m.new_block();
        s.m.terminate(entry, Term::Br(step));
        let more = s.op(
            step,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            s.t.i1,
            180,
            &[rq],
        );
        s.m.terminate(step, Term::CondBr(more, step, query));

        let p = emit_triangle_positions(&mut s, query, rq, u32::from(view)).unwrap();
        let join = p.join;
        assert_eq!(
            s.root_uavs.iter().map(|r| r.0).collect::<Vec<_>>(),
            [slot, 254]
        );
        write_record(&mut s, lane, p);
        assert_guards(&s.m, query, join);
        s.m.optimise(opt::ALL);
        assert_guards(&s.m, query, join);
        let (bytes, srvs) = s.finish_with_root_srvs();
        assert_eq!(srvs, [slot]);
        bytes
    }

    fn check_container(bytes: &[u8], wave: u32, view: u8) {
        let dxbc = Container::parse(bytes).unwrap();
        assert_eq!(dxbc.digest, crate::emit::container_digest(bytes));
        let psv = dxbc.part(FourCC::PSV0).unwrap().data;
        let dword = |at: usize| u32::from_le_bytes(psv[at..at + 4].try_into().unwrap());
        assert_eq!((dword(20), dword(24)), (wave, wave));
        assert_eq!((dword(40), dword(44), dword(48)), (64, 1, 1));
        // PSV runtime-info size, count and stride precede the binding records.
        let table = 4 + dword(0) as usize;
        assert_eq!((dword(table), dword(table + 4)), (4, 24));
        let mut bindings: Vec<_> = (0..4)
            .map(|n| {
                let base = table + 8 + n * 24;
                assert_eq!(dword(base + 4), 1); // space1
                assert_eq!(dword(base + 8), dword(base + 12));
                (dword(base), dword(base + 8), dword(base + 16))
            })
            .collect();
        bindings.sort_unstable();
        let slot = 248 + u32::from(view);
        assert_eq!(
            bindings,
            [(4, slot, 16), (7, 0, 11), (7, slot, 11), (7, 254, 11)]
        );
    }

    #[test]
    fn positions_control_flow_and_bindings_for_both_wave_sizes_and_every_view() {
        for wave in [32, 64] {
            for view in 0..RTAS_VIEWS {
                check_container(&probe(wave, view), wave, view);
            }
        }
    }

    #[test]
    #[ignore = "requires the Windows SDK dxil.dll and IDxcValidator"]
    fn validates_positions_dxil_for_both_wave_sizes_and_every_view() {
        let dll = Validator::default_path().expect("positions test requires dxil.dll");
        assert!(dll.is_absolute() && dll.is_file(), "missing dxil.dll");
        let mut validator = Validator::load(Some(&dll)).expect("IDxcValidator unavailable");
        let out = crate::env_var_os("PEGASUS_POSITIONS_PROBE_DIR").map(std::path::PathBuf::from);
        for wave in [32, 64] {
            for view in 0..RTAS_VIEWS {
                let mut bytes = probe(wave, view);
                validator.validate(&mut bytes).unwrap_or_else(|e| {
                    panic!("IDxcValidator rejected Wave{wave} view {view}: {e}")
                });
                check_container(&bytes, wave, view);
                eprintln!(
                    "IDxcValidator PASS Wave{wave} view {view}, {} bytes",
                    bytes.len()
                );
                if let Some(root) = &out {
                    let dir = root.join(format!("w{wave}"));
                    std::fs::create_dir_all(&dir).unwrap();
                    let name = if view == 0 {
                        "probe.dxil".to_owned()
                    } else {
                        format!("probe{view}.dxil")
                    };
                    std::fs::write(dir.join(name), &bytes).unwrap();
                }
            }
        }
    }
}

// Match the decoded fetch before any walk or wave rewrite. A recognized
// address is evidence for planning, never permission to bypass the site audit.
pub(crate) use recognition::{PositionGadget, recognize};

mod recognition {
    use crate::gfx10::{Cache, Fields, NULL, Operand, Valu};
    use crate::ir::{self, Block, EXEC, Exit, Inst, Program, Reg, Value};
    use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
    use std::ops::Range;

    /// A single guarded object-space triangle fetch in the original SSA CFG.
    /// Replace only the indicated prefix, under its original EXEC. Preserve the
    /// comparison after writing flags=0, or write the *whole* scalar mask as 0.
    /// The two saveexecs, normal math and instance matrix are outside the span.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct PositionGadget {
        pub(crate) block: usize,
        /// Half-open indices into blocks[block].insts, including compare.
        pub(crate) span: Range<usize>,
        /// Corresponding half-open byte offsets, including dropped scheduling gaps.
        pub(crate) start: usize,
        pub(crate) end: usize,
        /// First XYZ VGPR and load byte offset in v0, v1, v2 order.
        pub(crate) vertices: [u8; 3],
        pub(crate) loads: [usize; 3],
        /// BLAS header VGPR, block-local compare index and its scalar destination.
        pub(crate) flags: u8,
        pub(crate) compare: usize,
        pub(crate) mask: u8,
        /// Raw triangle / instance node VGPR and low VGPR of the instance VA.
        pub(crate) node: u8,
        pub(crate) instance: u8,
        pub(crate) address: u8,
        /// Zero-based walk indices in first-BVH offset order and those offsets.
        /// A pair denotes a per-lane merge. Both the committed fields and the
        /// view must follow that merge. Reject if the site plan cannot prove it.
        pub(crate) sites: Vec<usize>,
        pub(crate) anchors: Vec<usize>,
        /// All written dwords and the subset used outside, including phi inputs
        /// and old-destination reads that preserve disabled VGPR lanes.
        pub(crate) clobbers: Vec<Reg>,
        pub(crate) live_out: Vec<Reg>,
        /// Separate instance +0/+16/+32 loads as (byte offset, first VGPR).
        /// Four dwords are written per row, with possible register overlap.
        pub(crate) matrix: [(usize, u8); 3],
    }

    // 52 data/address operations and the potentially interleaved header
    // comparison. The following saveexec and conditional branch must survive.
    const PREFIX: usize = 53;
    const MAP: u32 = 0x4331_2210;
    const THIRD: u32 = 0x422;
    const MISSING: u32 = 0x10218;
    const LOW24: u32 = 0xff_ffff;

    fn only<T>(mut it: impl Iterator<Item = T>) -> Option<T> {
        let item = it.next()?;
        it.next().is_none().then_some(item)
    }

    // Match SSA dwords, never SP3 strings or fixed register numbers. In
    // particular a carry is a value, not just the name of a reused SGPR.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Arg {
        C(u32),
        D(Value),
    }
    use Arg::{C, D};

    fn vector(i: &Inst, src: usize) -> Option<u8> {
        let Fields::Valu(v) = &i.fields else {
            return None;
        };
        let &Operand::Vector { reg, dwords: 1 } = v.src.get(src)? else {
            return None;
        };
        Some(reg)
    }

    fn dst(i: &Inst) -> Option<u8> {
        let &(Reg::V(reg), _) = i.writes.first()? else {
            return None;
        };
        Some(reg)
    }

    fn out(i: &Inst) -> Option<Arg> {
        Some(D(i.writes.first()?.1))
    }

    fn args(i: &Inst) -> Option<Vec<Arg>> {
        let src = match &i.fields {
            Fields::Valu(v) => {
                let expected = Valu {
                    dst: v.dst,
                    carry: v.carry,
                    src: v.src.clone(),
                    neg: if i.name() == "v_mad_f32" { 4 } else { 0 },
                    ..Default::default()
                };
                if *v != expected {
                    return None;
                }
                &v.src
            }
            Fields::Sop { src, imm: None, .. } => src,
            Fields::Flat {
                addr: Some(Operand::Vector { reg, dwords: 2 }),
                saddr:
                    Some(Operand::Scalar {
                        code: NULL,
                        dwords: 2,
                    }),
                data: None,
                offset: 0,
                lds: false,
                cache,
                ..
            } if *cache == Cache::default() => {
                return Some(vec![
                    D(i.read(Reg::V(*reg))?),
                    D(i.read(Reg::V(reg.checked_add(1)?))?),
                ]);
            }
            _ => return None,
        };
        let mut a = Vec::with_capacity(3);
        for &operand in src {
            match operand {
                Operand::Vector { reg, dwords } => {
                    for d in 0..dwords {
                        a.push(D(i.read(Reg::V(reg.checked_add(d)?))?));
                    }
                }
                Operand::Scalar { code, dwords: 1 } => a.push(D(i.read(Reg::S(code))?)),
                Operand::Literal(x) => a.push(C(x)),
                Operand::Const(k @ 128..=192) => a.push(C(u32::from(k - 128))),
                Operand::Const(193) => a.push(C(u32::MAX)),
                Operand::Const(242) => a.push(C(1.0f32.to_bits())),
                _ => return None,
            }
        }
        if i.name() == "v_mac_f32" {
            a.push(D(i.read(Reg::V(dst(i)?))?));
        }
        Some(a)
    }

    fn is(i: &Inst, op: &str, src: &[Arg]) -> bool {
        i.name() == op && args(i).as_deref() == Some(src)
    }

    // Consume every instruction of the span exactly once. This accepts
    // scheduling changes but rejects duplicates, unrelated work and side effects.
    struct Graph<'a>(Vec<&'a Inst>);

    impl<'a> Graph<'a> {
        fn new(insts: &'a [Inst]) -> Self {
            Self(insts.iter().collect())
        }

        fn take(&mut self, test: impl Fn(&Inst) -> bool) -> Option<&'a Inst> {
            let index = only(
                self.0
                    .iter()
                    .enumerate()
                    .filter_map(|(k, i)| test(i).then_some(k)),
            )?;
            Some(self.0.swap_remove(index))
        }

        fn inst(&mut self, op: &str, src: &[Arg]) -> Option<&'a Inst> {
            self.take(|i| is(i, op, src))
        }

        fn op(&mut self, op: &str, src: &[Arg]) -> Option<Arg> {
            out(self.inst(op, src)?)
        }

        fn wide(&mut self, shift: u32, low: Arg) -> Option<[Arg; 2]> {
            let i = self.take(|i| {
                i.name() == "v_lshlrev_b64"
                    && matches!(args(i).as_deref(), Some([n,l,D(_)]) if *n==C(shift) && *l==low)
            })?;
            let high = args(i)?[2];
            self.take(|z| is(z, "v_mov_b32", &[C(0)]) && out(z) == Some(high))?;
            Some([out(i)?, D(i.writes.get(1)?.1)])
        }

        fn add(&mut self, [l, h]: [Arg; 2], [r, s]: [Arg; 2]) -> Option<[Arg; 2]> {
            let lo = self.inst("v_add_co_u32", &[l, r])?;
            let hi = self.op("v_add_co_ci_u32", &[h, s, D(lo.writes.get(1)?.1)])?;
            Some([out(lo)?, hi])
        }

        fn header(&mut self, [l, h]: [Arg; 2]) -> Option<&'a Inst> {
            let at = self.op("v_or_b32", &[C(60), l])?;
            self.inst("global_load_dword", &[at, h])
        }

        // nibble k of MAP, nibble 4+k of MAP and nibble k of THIRD
        // give the three physical vertex slots for triangle k in the leaf.
        // Permutation bits 1:0 and 3:2 select logical v1 and v2 respectively.
        // The remaining corner is v0. Verify this independently at the cross.
        fn selectors(&mut self, k: Arg, packed: Arg) -> Option<[Arg; 3]> {
            let shift = self.op("v_lshlrev_b32", &[C(3), k])?;
            let shift = self.op("v_and_b32", &[C(24), shift])?;
            let byte = self.op("v_lshrrev_b32", &[shift, packed])?;
            let n = self.op("v_lshlrev_b32", &[C(2), k])?;
            let hi = self.op("v_add_nc_u32", &[C(16), n])?;
            let hi = self.op("v_and_b32", &[C(28), hi])?;
            let map = self.op("s_mov_b32", &[C(MAP)])?;
            let a = self.op("v_bfe_u32", &[C(MAP), n, C(3)])?;
            let b = self.op("v_lshrrev_b32", &[hi, map])?;
            let b = self.op("v_lshlrev_b32", &[C(4), b])?;
            let b = self.op("v_and_b32", &[C(0x70), b])?;
            let c = self.op("v_lshrrev_b32", &[n, C(THIRD)])?;
            let c = self.op("v_lshlrev_b32", &[C(8), c])?;
            let c = self.op("v_and_b32", &[C(0x700), c])?;
            let slots = self.op("v_or3_b32", &[c, a, b])?;
            let pair = self.op("v_lshlrev_b32", &[C(1), byte])?;
            let pair = self.op("v_and_b32", &[C(30), pair])?;
            let p0 = self.op("v_lshrrev_b32", &[pair, C(MISSING)])?;
            let p0 = self.op("v_lshlrev_b32", &[C(2), p0])?;
            let p1 = self.op("v_lshlrev_b32", &[C(2), byte])?;
            let mut offsets = [p0, p1, byte];
            for item in &mut offsets {
                let bit = self.op("v_and_b32", &[C(12), *item])?;
                let slot = self.op("v_bfe_u32", &[slots, bit, C(3)])?;
                *item = self.op("v_mul_u32_u24", &[C(12), slot])?;
            }
            Some(offsets)
        }

        fn normalize(&mut self, [x, y, z]: [Arg; 3], last: bool) -> Option<[Arg; 3]> {
            let yy = self.op("v_mul_f32", &[y, y])?;
            let xy = self.op("v_mac_f32", &[x, x, yy])?;
            let len = self.op("v_mac_f32", &[z, z, xy])?;
            let inv = self.op("v_rsq_f32", &[len])?;
            let mut result = [x, y, z];
            for v in &mut result {
                *v = self.op("v_mul_f32", &if last { [inv, *v] } else { [*v, inv] })?;
            }
            Some(result)
        }
    }

    // A walk is the strongly connected component of one bvh64 or the
    // TLAS/BLAS pair of bvh32. Do not group by textual proximity.
    struct Walks<'a> {
        owner: Vec<Option<usize>>,
        anchors: Vec<usize>,
        phis: HashMap<Value, (usize, &'a ir::Phi)>,
        moves: HashMap<Value, &'a Inst>,
    }

    fn reachable(p: &Program, start: usize, back: bool) -> Vec<bool> {
        let mut seen = vec![false; p.blocks.len()];
        let mut todo = vec![start];
        while let Some(b) = todo.pop() {
            if std::mem::replace(&mut seen[b], true) {
                continue;
            }
            if back {
                todo.extend(&p.blocks[b].preds);
            } else {
                todo.extend(p.blocks[b].exit.successors());
            }
        }
        seen
    }

    impl<'a> Walks<'a> {
        fn new(p: &'a Program) -> Option<Self> {
            let mut phis = HashMap::new();
            let mut moves = HashMap::new();
            let mut rays = Vec::new();
            for (b, block) in p.blocks.iter().enumerate() {
                for phi in &block.phis {
                    phis.insert(phi.value, (b, phi));
                }
                for i in &block.insts {
                    match i.name() {
                        "v_mov_b32" => {
                            moves.insert(i.writes.first()?.1, i);
                        }
                        "image_bvh_intersect_ray" => rays.push((b, false, i.machine.offset)),
                        "image_bvh64_intersect_ray" => rays.push((b, true, i.machine.offset)),
                        _ => {}
                    }
                }
            }
            let mut owner = vec![None; p.blocks.len()];
            let mut anchors = Vec::new();
            for &(b, wide, offset) in &rays {
                if owner[b].is_some() {
                    continue;
                }
                let index = anchors.len();
                let forward = reachable(p, b, false);
                let backward = reachable(p, b, true);
                for k in 0..owner.len() {
                    if forward[k] && backward[k] {
                        owner[k] = Some(index);
                    }
                }
                let members: Vec<_> = rays.iter().filter(|r| owner[r.0] == Some(index)).collect();
                if members.len() != if wide { 1 } else { 2 }
                    || members.iter().any(|r| r.1 != wide)
                    || !p.blocks[b].preds.iter().any(|&k| owner[k] == Some(index))
                {
                    return None;
                }
                anchors.push(offset);
            }
            Some(Self {
                owner,
                anchors,
                phis,
                moves,
            })
        }

        fn zero(&self, v: Value) -> Option<()> {
            let i = self.moves.get(&v)?;
            if is(i, "v_mov_b32", &[C(0)]) {
                return Some(());
            }
            let src = i.read(Reg::V(vector(i, 0)?))?;
            (args(i)? == [D(src)] && is(self.moves.get(&src)?, "v_mov_b32", &[C(0)])).then_some(())
        }

        // Traverse matching phi edges in lockstep. Outside a walk the only
        // allowed extra producer is a paired miss initialization to zero.
        fn origins(
            &self,
            p: &Program,
            node: (u8, Value),
            instance: (u8, Value),
        ) -> Option<Vec<usize>> {
            let mut sites = BTreeSet::new();
            let mut pending = vec![(node.1, instance.1)];
            let mut seen = HashSet::new();
            while let Some((n, i)) = pending.pop() {
                if !seen.insert((n, i)) {
                    continue;
                }
                match (self.phis.get(&n), self.phis.get(&i)) {
                    (Some(&(a, x)), Some(&(b, y)))
                        if a == b
                            && x.reg == Reg::V(node.0)
                            && y.reg == Reg::V(instance.0)
                            && x.args.len() == y.args.len() =>
                    {
                        if let Some(k) = self.owner[b] {
                            sites.insert(k);
                        } else {
                            pending.extend(x.args.iter().copied().zip(y.args.iter().copied()));
                        }
                    }
                    (None, None) => {
                        self.zero(n)?;
                        self.zero(i)?;
                    }
                    _ => return None,
                }
            }
            if !(1..=2).contains(&sites.len()) {
                return None;
            }
            for &k in &sites {
                // Same commit block and EXEC. The packed pair is the
                // instance pointer followed by the triangle pointer.
                let commit = |r| {
                    only(
                        p.blocks
                            .iter()
                            .enumerate()
                            .filter(|(b, _)| self.owner[*b] == Some(k))
                            .flat_map(|(b, block)| {
                                block
                                    .insts
                                    .iter()
                                    .filter_map(move |i| i.write(Reg::V(r)).map(|_| (b, i)))
                            }),
                    )
                };
                let (a, x) = commit(node.0)?;
                let (b, y) = commit(instance.0)?;
                if a != b
                    || x.name() != "v_mov_b32"
                    || y.name() != "v_mov_b32"
                    || x.read(Reg::S(EXEC))? != y.read(Reg::S(EXEC))?
                    || vector(x, 0)? != vector(y, 0)?.checked_add(1)?
                {
                    return None;
                }
                let branch = p.blocks.get(a.checked_sub(1)?)?;
                let selected = |mov: &Inst, old: u8| -> Option<Value> {
                    let r = Reg::V(vector(mov, 0)?);
                    let source = mov.read(r)?;
                    let phi = only(p.blocks[a].phis.iter().filter(|z| z.value == source))?;
                    let select = only(branch.insts.iter().filter(|z| z.write(r).is_some()))?;
                    if select.name() != "v_cndmask_b32"
                        || vector(select, 0)? != old
                        || !phi.args.contains(&select.write(r)?)
                    {
                        return None;
                    }
                    select.read(Reg::S(ir::VCC))
                };
                if selected(x, node.0)? != selected(y, instance.0)? {
                    return None;
                }
            }
            Some(sites.into_iter().collect())
        }
    }

    fn branch(p: &Program, b: usize, skip: usize) -> Option<()> {
        let block = &p.blocks[b];
        let end = block.insts.last()?;
        let Fields::Sopp { imm } = end.fields else {
            return None;
        };
        let target = end.machine.offset.checked_add(4 + 4 * usize::from(imm))?;
        (block.exit
            == Exit::Branch {
                taken: skip,
                not_taken: b + 1,
            }
            && end.name() == "s_cbranch_execz"
            && p.blocks.get(skip)?.offset == target
            && p.blocks.get(b + 1)?.preds == [b])
        .then_some(())
    }

    // Tie both nonzero predicates to the instance VA builder and the
    // triangle-kind guard. The scalar / vector TLAS base is the walk
    // planner's responsibility, as is verification of the committed roles.
    fn inputs(
        p: &Program,
        b: usize,
        g: &mut PositionGadget,
    ) -> Option<(Value, Value, Arg, [Arg; 2])> {
        let bs = &p.blocks;
        let [kind, clear, save, test, _] = bs[b - 1].insts.as_slice() else {
            return None;
        };
        let node = vector(kind, 1)?;
        let n = kind.read(Reg::V(node))?;
        let k = out(kind)?;
        if !is(kind, "v_and_b32", &[C(7), D(n)])
            || !is(clear, "v_mov_b32", &[C(0)])
            || dst(clear)? != g.flags
            || !is(save, "s_mov_b32", &[D(save.read(Reg::S(EXEC))?)])
            || !is(test, "v_cmpx_gt_u32", &[C(4), k])
        {
            return None;
        }
        let mut graph = Graph::new(&bs[b - 6].insts);
        let shift = graph.take(|i| i.name() == "v_lshrrev_b32")?;
        let instance = vector(shift, 1)?;
        let raw = shift.read(Reg::V(instance))?;
        if instance == node || !is(shift, "v_lshrrev_b32", &[C(3), D(raw)]) {
            return None;
        }
        let [lo, hi] = graph.wide(6, out(shift)?)?;
        let add = graph.take(|i| i.name() == "v_add_co_u32")?;
        let adc = graph.take(|i| i.name() == "v_add_co_ci_u32")?;
        let carry = D(add.writes.get(1)?.1);
        let address = dst(add)?;
        let [l, D(base)] = *args(add)?.as_slice() else {
            return None;
        };
        let [a, h, c] = *args(adc)?.as_slice() else {
            return None;
        };
        if dst(adc)? != address.checked_add(1)? || l != lo || c != carry {
            return None;
        }
        let producer = |v| {
            only(
                bs.iter()
                    .flat_map(|blk| &blk.insts)
                    .filter(|i| i.writes.iter().any(|&(_, x)| x == v)),
            )
        };
        let low = producer(base)?;
        // The descriptor is either masked in scalar registers or selected
        // per lane in 256-byte units. Never mix halves of two descriptors.
        match (low.name(), a, h) {
            ("s_and_b32", D(top), v) if v == hi => {
                let source = |i: &Inst, mask| {
                    let Fields::Sop { src, .. } = &i.fields else {
                        return None;
                    };
                    match src.as_slice() {
                        [Operand::Scalar { code, dwords: 1 }, Operand::Literal(m)]
                            if *m == mask =>
                        {
                            Some(*code)
                        }
                        _ => None,
                    }
                };
                let high = producer(top)?;
                if high.name() != "s_and_b32"
                    || source(high, 0xff)? != source(low, 0xffff_ff00)?.checked_add(1)?
                {
                    return None;
                }
            }
            ("v_lshlrev_b64", v, D(top)) if v == hi => {
                if !matches!(args(low)?.as_slice(), [C(8), D(_), D(_)])
                    || out(low)? != D(base)
                    || !is(
                        producer(top)?,
                        "v_and_b32",
                        &[C(0xff), D(low.writes.get(1)?.1)],
                    )
                {
                    return None;
                }
            }
            _ => return None,
        }
        let nc = graph.op("v_cmp_ne_u32", &[C(0), D(n)])?;
        let ic = graph.op("v_cmp_ne_u32", &[C(0), D(raw)])?;
        let hit = graph.op("s_and_b32", &[ic, nc])?;
        graph.inst("s_and_saveexec_b32", &[hit])?;
        let [_, initial, _, _] = bs[b - 2].insts.as_slice() else {
            return None;
        };
        if !is(initial, "v_mov_b32", &[C(0)]) || dst(initial)? != g.flags {
            return None;
        }
        let mut guard = Graph::new(&bs[b - 2].insts);
        let outer = guard.inst("s_and_saveexec_b32", &[hit])?;
        let restored = bs[b + 6].insts.first()?;
        if !is(restored, "s_mov_b32", &[out(outer)?]) || restored.write(Reg::S(EXEC)).is_none() {
            return None;
        }
        g.node = node;
        g.instance = instance;
        g.address = address;
        Some((n, raw, k, [out(add)?, out(adc)?]))
    }

    // Verify the fetch as a closed dataflow graph, including both halves of
    // every VA, all constants and all three non-overlapping final writes.
    fn fetch(
        block: &Block,
        g: &mut PositionGadget,
        n: Value,
        kind: Arg,
        address: [Arg; 2],
    ) -> Option<()> {
        let span = &block.insts[g.span.clone()];
        let mut q = Graph::new(span);
        let exec = span.first()?.read(Reg::S(EXEC))?;
        if span.iter().any(|i| {
            i.writes
                .iter()
                .any(|&(r, _)| !matches!(r, Reg::V(_) | Reg::S(0..=106)))
                || (i.name() != "s_mov_b32" && i.read(Reg::S(EXEC)) != Some(exec))
        }) {
            return None;
        }
        let high = q.op("v_mov_b32", &[address[1]])?;
        let base = out(q.header([address[0], high])?)?;
        let blas = q.wide(8, base)?;
        let offset = q.op("v_lshrrev_b32", &[C(3), D(n)])?;
        let offset = q.wide(6, offset)?;
        let leaf = q.add(blas, offset)?;
        let header = q.header(blas)?;
        let packed = out(q.header(leaf)?)?;
        let cmp = q.inst("v_cmp_lt_u32", &[C(LOW24), out(header)?])?;
        let [(Reg::S(mask), _)] = cmp.writes.as_slice() else {
            return None;
        };
        if *mask > ir::VCC || dst(header)? != g.flags {
            return None;
        }
        g.mask = *mask;
        g.compare = block.insts.iter().position(|i| std::ptr::eq(i, cmp))?;
        for (j, delta) in q.selectors(kind, packed)?.into_iter().enumerate() {
            let at = q.add([delta, C(0)], leaf)?;
            let load = q.inst("global_load_dwordx3", &at)?;
            g.vertices[j] = dst(load)?;
            g.loads[j] = load.machine.offset;
        }
        if !q.0.is_empty() {
            return None;
        }
        let mut results = BTreeMap::new();
        let mut writes = BTreeMap::new();
        for i in &block.insts[g.span.clone()] {
            for &(r, v) in &i.writes {
                writes.insert(r, v);
                if (std::ptr::eq(i, header)
                    || std::ptr::eq(i, cmp)
                    || g.loads.contains(&i.machine.offset))
                    && results.insert(r, v).is_some()
                {
                    return None;
                }
            }
        }
        if results.len() != 11 || results.iter().any(|(r, v)| writes.get(r) != Some(v)) {
            return None;
        }
        g.clobbers = writes.into_keys().collect();
        Some(())
    }

    // Match both sides of the quantization diamond and recover the nine
    // values *after* its join. The same comparison gates the OBB path.
    fn quantized(p: &Program, g: &PositionGadget) -> Option<[[Arg; 3]; 3]> {
        let b = g.block;
        let bs = &p.blocks;
        let compare = &bs[b].insts[g.compare];
        let flags = D(compare.read(Reg::V(g.flags))?);
        let save = &bs[b].insts[g.span.end];
        let join = &bs[b + 2];
        let restore = join.insts.first()?;
        let q = &bs[b + 1].insts;
        if !is(save, "s_and_saveexec_b32", &[out(compare)?])
            || !is(restore, "s_mov_b32", &[out(save)?])
            || restore.write(Reg::S(EXEC)).is_none()
            || q.len() != 23
            || !is(&q[0], "v_mov_b32", &[C(1.0f32.to_bits())])
            || !is(&q[1], "s_mov_b32", &[D(save.write(Reg::S(EXEC))?)])
            || !is(&q[2], "v_mov_b32", &[out(&q[0])?])
            || !is(&q[3], "v_mov_b32", &[out(&q[0])?])
            || !is(&q[4], "v_cmpx_gt_i32", &[C(0), flags])
            || !is(&q[13], "s_mov_b32", &[out(&q[1])?])
            || q[13].write(Reg::S(EXEC)).is_none()
        {
            return None;
        }
        let mut graph = Graph::new(&q[5..13]);
        let bits = graph.op("v_and_b32", &[C(LOW24), flags])?;
        let exp = graph.op("v_sub_nc_u32", &[C(0xfefefe), bits])?;
        let mut coords = [[C(0); 3]; 3];
        let mut multiplications = Graph::new(&q[14..]);
        for (c, shift) in [23, 15, 7].into_iter().enumerate() {
            let s = graph.op("v_lshlrev_b32", &[C(shift), exp])?;
            let scale = graph.inst("v_and_b32", &[C(0x7f80_0000), s])?;
            if ![dst(&q[0])?, dst(&q[2])?, dst(&q[3])?].contains(&dst(scale)?) {
                return None;
            }
            for (j, row) in coords.iter_mut().enumerate() {
                let load = bs[b]
                    .insts
                    .iter()
                    .find(|x| x.machine.offset == g.loads[j])?;
                let reg = Reg::V(g.vertices[j].checked_add(c as u8)?);
                let original = load.write(reg)?;
                let mul = multiplications.inst("v_mul_f32", &[D(original), out(scale)?])?;
                let phi = only(join.phis.iter().filter(|x| x.reg == reg))?;
                if join.preds != [b, b + 1] || phi.args != [original, mul.write(reg)?] {
                    return None;
                }
                row[c] = D(phi.value);
            }
        }
        Some(coords)
    }

    // Prove the sign as well as the origin. Merely identifying six SUBs
    // cannot distinguish the cross product from its negation.
    fn winding(p: &Program, g: &PositionGadget, xyz: [[Arg; 3]; 3]) -> Option<()> {
        let b = g.block;
        let join = &p.blocks[b + 2].insts;
        let [_, math @ .., save, _] = join.as_slice() else {
            return None;
        };
        let mut graph = Graph::new(math);
        let mut edge = |j: usize| {
            let mut e = xyz[j];
            for (c, v) in e.iter_mut().enumerate() {
                *v = graph.op("v_sub_f32", &[*v, xyz[0][c]])?;
            }
            graph.normalize(e, false)
        };
        let u = edge(1)?;
        let v = edge(2)?;
        let mut normal = [C(0); 3];
        for (c, n) in normal.iter_mut().enumerate() {
            let a = (c + 1) % 3;
            let z = (c + 2) % 3;
            let sub = graph.op("v_mul_f32", &[u[z], v[a]])?;
            *n = graph.op("v_mad_f32", &[u[a], v[z], sub])?;
        }
        graph.normalize(normal, true)?;
        let compare = &p.blocks[b].insts[g.compare];
        let flags = D(compare.read(Reg::V(g.flags))?);
        let [extract, backup, check, _] = p.blocks[b + 3].insts.as_slice() else {
            return None;
        };
        let [restore, ok] = p.blocks[b + 5].insts.as_slice() else {
            return None;
        };
        let obb = &p.blocks[b + 4].insts;
        if !obb.iter().all(|i| {
            matches!(
                i.name(),
                "s_getpc_b64"
                    | "s_add_u32"
                    | "s_addc_u32"
                    | "v_add_co_u32"
                    | "v_add_co_ci_u32"
                    | "v_mul_u32_u24"
                    | "v_lshlrev_b32"
                    | "global_load_dwordx4"
                    | "global_load_dword"
                    | "v_mul_f32"
                    | "v_mac_f32"
                    | "v_mov_b32"
            )
        }) {
            return None;
        }
        if !graph.0.is_empty()
            || !is(save, "s_and_saveexec_b32", &[out(compare)?])
            || !is(extract, "v_bfe_u32", &[flags, C(24), C(6)])
            || !is(backup, "s_mov_b32", &[D(save.write(Reg::S(EXEC))?)])
            || !is(check, "v_cmpx_ne_u32", &[C(0), out(extract)?])
            || !is(obb.first()?, "v_mul_u32_u24", &[C(9), out(extract)?])
            || obb.iter().filter(|i| i.name() == "s_getpc_b64").count() != 2
            || !is(restore, "s_mov_b32", &[out(save)?])
            || restore.write(Reg::S(EXEC)).is_none()
            || !is(ok, "v_mov_b32", &[C(u32::MAX)])
            || dst(ok)? != g.flags
        {
            return None;
        }
        Some(())
    }

    fn matrix(p: &Program, g: &PositionGadget, [lo, hi]: [Arg; 2]) -> Option<[(usize, u8); 3]> {
        let gate = &p.blocks[g.block + 6].insts;
        let [.., test, _] = gate.as_slice() else {
            return None;
        };
        if !is(
            test,
            "v_cmpx_eq_u32",
            &[C(u32::MAX), D(test.read(Reg::V(g.flags))?)],
        ) {
            return None;
        }
        let ready = &p.blocks[g.block + 5].insts[1];
        let flag = test.read(Reg::V(g.flags))?;
        let phi = only(
            p.blocks[g.block + 6]
                .phis
                .iter()
                .filter(|x| x.value == flag),
        )?;
        if phi.args
            != [
                p.blocks[g.block - 2].insts[1].write(Reg::V(g.flags))?,
                p.blocks[g.block - 1].insts[1].write(Reg::V(g.flags))?,
                ready.write(Reg::V(g.flags))?,
            ]
        {
            return None;
        }
        let mut q = Graph::new(&p.blocks[g.block + 7].insts);
        let mut rows = [(0, 0); 3];
        for (r, row) in rows.iter_mut().enumerate() {
            let l = if r == 0 {
                lo
            } else {
                q.op("v_or_b32", &[C(16 * r as u32), lo])?
            };
            let load = q.take(|x| {
                x.name() == "global_load_dwordx4"
                    && matches!(args(x).as_deref(),Some([a,D(_)]) if *a==l)
            })?;
            let h = args(load)?[1];
            if r == 0 {
                if h != hi {
                    return None;
                }
            } else {
                q.take(|x| is(x, "v_mov_b32", &[hi]) && out(x) == Some(h))?;
            }
            *row = (load.machine.offset, dst(load)?);
        }
        (rows.windows(2).all(|w| w[0].0 < w[1].0)
            && !q.0.iter().any(|i| i.name().starts_with("global_")))
        .then_some(rows)
    }

    // Count actual SSA uses, not register names. Every temporary crossing
    // the boundary must be a VGPR whose only users (through any phis) are
    // old-destination reads. No scalar carry or lookup word may escape.
    fn live(p: &Program, g: &PositionGadget) -> Option<Vec<Reg>> {
        let block = &p.blocks[g.block];
        let mut written = HashMap::new();
        for i in &block.insts[g.span.clone()] {
            for &(reg, v) in &i.writes {
                written.insert(v, reg);
            }
        }
        let cmp = &block.insts[g.compare];
        let mask = cmp.write(Reg::S(g.mask))?;
        let header = cmp.read(Reg::V(g.flags))?;
        let mut live = BTreeSet::new();
        let mut temps = HashSet::new();
        let mut account = |v: Value| {
            if let Some(&r) = written.get(&v) {
                live.insert(r);
                if r != Reg::S(g.mask)
                    && r != Reg::V(g.flags)
                    && !g
                        .vertices
                        .iter()
                        .any(|&base| matches!(r,Reg::V(k) if k>=base && k-base<3))
                {
                    temps.insert(v);
                }
            }
        };
        for (b, blk) in p.blocks.iter().enumerate() {
            for phi in &blk.phis {
                for &v in &phi.args {
                    if v == mask
                        || (v == header && (b != g.block + 5 || phi.reg != Reg::V(g.flags)))
                    {
                        return None;
                    }
                    account(v);
                }
            }
            for (j, i) in blk.insts.iter().enumerate() {
                if b != g.block || !g.span.contains(&j) {
                    for &(_, v) in &i.reads {
                        if v == mask
                            && !((b == g.block && j == g.span.end)
                                || (b == g.block + 2 && j + 2 == blk.insts.len()))
                        {
                            return None;
                        }
                        if v == header
                            && !((b == g.block + 1 && matches!(j, 4 | 5))
                                || (b == g.block + 3 && j == 0))
                        {
                            return None;
                        }
                        account(v);
                    }
                }
            }
        }
        if live.len() != 11 + temps.len() {
            return None;
        }
        if live
            .iter()
            .any(|&r| !matches!(r, Reg::V(_)) && r != Reg::S(g.mask))
        {
            return None;
        }
        loop {
            let count = temps.len();
            for phi in p.blocks.iter().flat_map(|blk| &blk.phis) {
                if phi.args.iter().any(|x| temps.contains(x)) {
                    temps.insert(phi.value);
                }
            }
            if temps.len() == count {
                break;
            }
        }
        for (b, blk) in p.blocks.iter().enumerate() {
            for (j, i) in blk.insts.iter().enumerate() {
                if b == g.block && g.span.contains(&j) {
                    continue;
                }
                for &(r, v) in &i.reads {
                    if temps.contains(&v)
                        && (i.write(r).is_none() || ir::operand_reads(p, i).contains(&r))
                    {
                        return None;
                    }
                }
            }
        }
        Some(live.into_iter().collect())
    }

    // Independently enroll a damaged fetch even if all of its table
    // literals have been cleared. A false lead must veto the whole plan.
    fn candidate(block: &Block) -> bool {
        let mut loads = 0;
        let mut strides = 0;
        let mut extracts = 0;
        for i in &block.insts {
            if i.machine.words.contains(&MAP) {
                return true;
            }
            match i.name() {
                "global_load_dwordx3" => loads += 1,
                "v_mul_u32_u24" => strides += 1,
                "v_bfe_u32" => extracts += 1,
                _ => {}
            }
        }
        loads >= 2 && strides >= 2 && extracts >= 3
    }

    // Require unmodified decoded effects. A stale Fields or reads/writes
    // cache must not make a modified instruction appear safe.
    fn consistent(p: &Program, blocks: &[Block]) -> bool {
        // Re-decode the straight-line words as one run. This also catches
        // truncated encodings before asking the field decoder for word 2.
        let end = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.name() == "s_endpgm");
        let Some(end) = end else { return false };
        let linear = blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name() != "s_cbranch_execz")
            .chain(std::iter::once(end));
        let bytes = linear
            .clone()
            .flat_map(|i| i.machine.words.iter().flat_map(|w| w.to_le_bytes()))
            .collect::<Vec<_>>();
        let Ok(decoded) = crate::gfx10::decode(&bytes) else {
            return false;
        };
        let key = |i: &crate::gfx10::Instruction| (i.encoding, i.opcode, i.words.len());
        if !linear.map(|i| key(&i.machine)).eq(decoded.iter().map(key)) {
            return false;
        }
        blocks.iter().flat_map(|b| &b.insts).all(|i| {
            let original = ir::inst_of(i.machine.clone(), false, p.vgprs);
            let Ok(Some(d)) = original else { return false };
            d.fields == i.fields
                && d.reads.iter().map(|x| x.0).eq(i.reads.iter().map(|x| x.0))
                && d.writes
                    .iter()
                    .map(|x| x.0)
                    .eq(i.writes.iter().map(|x| x.0))
                && i.writes
                    .iter()
                    .all(|&(r, _)| !matches!(r, Reg::V(v) if u16::from(v) >= p.vgprs))
        })
    }

    fn identify(p: &Program, walks: &Walks<'_>, b: usize) -> Result<PositionGadget, &'static str> {
        let bs = &p.blocks;
        if b < 6 || b + 8 >= bs.len() || bs[b].insts.len() != PREFIX + 2 {
            return Err("fetch bounds");
        }
        for (j, skip) in [
            (b - 6, b - 4),
            (b - 4, b - 2),
            (b - 2, b + 6),
            (b - 1, b + 6),
            (b, b + 2),
            (b + 2, b + 5),
            (b + 3, b + 5),
            (b + 6, b + 8),
        ] {
            branch(p, j, skip).ok_or("unexpected fetch control flow")?;
        }
        for j in [b - 5, b - 3, b + 1, b + 4, b + 5, b + 7] {
            if bs[j].exit != Exit::Jump(j + 1) {
                return Err("unexpected reconvergence");
            }
        }
        if !consistent(p, &bs[b - 6..=b + 7]) {
            return Err("inconsistent fetch instruction");
        }
        for (j, preds) in [
            (b - 4, &[b - 6, b - 5][..]),
            (b - 2, &[b - 4, b - 3]),
            (b + 5, &[b + 2, b + 3, b + 4]),
            (b + 6, &[b - 2, b - 1, b + 5]),
        ] {
            if bs[j].preds != preds {
                return Err("unexpected entry into fetch");
            }
        }
        let insts = &bs[b].insts;
        let mut g = PositionGadget {
            block: b,
            span: 0..PREFIX,
            start: insts[0].machine.offset,
            end: insts[PREFIX].machine.offset,
            vertices: [0; 3],
            loads: [0; 3],
            flags: dst(bs[b - 1].insts.get(1).ok_or("missing guard")?).ok_or("missing flags")?,
            compare: 0,
            mask: 0,
            node: 0,
            instance: 0,
            address: 0,
            sites: vec![],
            anchors: vec![],
            clobbers: vec![],
            live_out: vec![],
            matrix: [(0, 0); 3],
        };
        let (n, raw, kind, address) = inputs(p, b, &mut g).ok_or("instance or triangle guard")?;
        g.sites = walks
            .origins(p, (g.node, n), (g.instance, raw))
            .ok_or("ambiguous walk origins")?;
        g.anchors = g.sites.iter().map(|&k| walks.anchors[k]).collect();
        fetch(&bs[b], &mut g, n, kind, address).ok_or("triangle fetch graph")?;
        let xyz = quantized(p, &g).ok_or("quantization or vertex join")?;
        winding(p, &g, xyz).ok_or("normal winding or OBB guard")?;
        g.matrix = matrix(p, &g, address).ok_or("instance matrix")?;
        g.live_out = live(p, &g).ok_or("unexpected live scratch or mask")?;
        Ok(g)
    }

    /// Scan an original decoded program. Absence is Ok(empty). A partial,
    /// ambiguous or unsupported match vetoes the entire set. No edits are made.
    pub(crate) fn recognize(p: &Program) -> Result<Vec<PositionGadget>, &'static str> {
        let candidates: Vec<_> = p
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(b, blk)| candidate(blk).then_some(b))
            .collect();
        if candidates.is_empty() {
            return Ok(vec![]);
        }
        if p.wave64 || p.vgprs > 256 {
            return Err("unsupported wave or register file");
        }
        let mut prev = None;
        for block in &p.blocks {
            if block.exit.successors().any(|b| b >= p.blocks.len())
                || block.preds.iter().any(|&b| b >= p.blocks.len())
            {
                return Err("invalid CFG edge");
            }
            for i in &block.insts {
                if prev.is_some_and(|last| last > i.machine.offset)
                    || i.machine.words.is_empty()
                    || i.machine.words.len() > 8
                    || i.machine.offset % 4 != 0
                {
                    return Err("duplicate or unordered instruction");
                }
                prev = Some(
                    i.machine
                        .offset
                        .checked_add(4 * i.machine.words.len())
                        .ok_or("offset overflow")?,
                );
            }
        }
        if &ir::rebuilt(p, |_| Ok(())).map_err(|_| "invalid SSA")? != p {
            return Err("inconsistent SSA");
        }
        let walks = Walks::new(p).ok_or("unrecognized walk topology")?;
        let mut used = HashSet::new();
        let mut gadgets = Vec::new();
        for b in candidates {
            let g = identify(p, &walks, b)?;
            if g.sites.iter().any(|&s| !used.insert(s)) {
                return Err("duplicate walk association");
            }
            gadgets.push(g);
        }
        // Supported layouts leave only the final non-position walk.
        // Missing an entire candidate must not silently publish a subset.
        if used.len() + 1 != walks.anchors.len() || !(0..used.len()).all(|i| used.contains(&i)) {
            return Err("incomplete walk coverage");
        }
        Ok(gadgets)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn vertex_table_and_all_valid_permutations() {
            for k in 0..4 {
                let table = [
                    (MAP >> (4 * k)) & 7,
                    (MAP >> (16 + 4 * k)) & 7,
                    (THIRD >> (4 * k)) & 7,
                ];
                assert_eq!(table, crate::bvh::TRIANGLE_VERTICES[k]);
                let mut seen = BTreeSet::new();
                for p1 in 0..3 {
                    for p2 in 0..3 {
                        if p1 == p2 {
                            continue;
                        }
                        let byte = p1 | p2 << 2;
                        let p0 = (MISSING >> (2 * byte)) & 3;
                        assert_eq!(p0, 3 - p1 - p2);
                        let winding = [table[p0 as usize], table[p1 as usize], table[p2 as usize]];
                        assert!(seen.insert(winding));
                    }
                }
                assert_eq!(seen.len(), 6);
            }
        }

        #[test]
        fn duplicate_is_not_unique() {
            assert_eq!(only([4].into_iter()), Some(4));
            assert_eq!(only([4, 4].into_iter()), None);
        }
    }
}
