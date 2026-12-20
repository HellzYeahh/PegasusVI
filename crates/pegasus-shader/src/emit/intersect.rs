//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! Node encodings and return layouts are documented in [`crate::bvh`]. All
//! floating-point arithmetic is emitted in strict IEEE order without DXIL
//! fast-math flags so host drivers preserve deterministic hit classification.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use crate::bvh;
use crate::resource::{BvhNodes, Site, Source};

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// Resides in title virtual memory: raw view handle and byte offset for the
    /// initial 64-byte slice resolved via [`Lower::memory`], alongside the 64-bit
    /// base address needed when fetching the upper half of a 128-byte box node.
    Memory { handle: V, byte: V, low: V, high: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

// A contiguous VGPR range and a non-sequential address list have the same logical
// order. Validate the whole list before asking the emitter for any values.
fn ray_registers(addr: &[Operand], wide: bool) -> Result<(u8, Option<u8>, [u8; 10]), Why> {
    const INVALID: Why = "a ray-tracing node test's operands";
    let mut regs = addr.iter().flat_map(|operand| {
        let (start, count) = match *operand {
            Operand::Vector { reg, dwords } => (reg, dwords),
            _ => (0, 0),
        };
        (0..count).map(move |n| start + n)
    });
    let low = regs.next().ok_or(INVALID)?;
    let high = if wide {
        Some(regs.next().ok_or(INVALID)?)
    } else {
        None
    };
    let mut ray = [0; 10];
    for reg in &mut ray {
        *reg = regs.next().ok_or(INVALID)?;
    }
    if regs.next().is_some() {
        return Err(INVALID);
    }
    Ok((low, high, ray))
}

fn node_layout(tracked: &[(Site, BvhNodes)], site: Site) -> Result<(BvhNodes, bool), Why> {
    let nodes = tracked
        .iter()
        .find_map(|&(key, nodes)| (key == site).then_some(nodes))
        .ok_or("an untracked ray-tracing structure")?;
    let sort = match nodes {
        BvhNodes::Resource => true,
        BvhNodes::Memory { word1, word3 } => {
            if word3 & bvh::RETURN_BARYCENTRICS == 0 {
                return Err("a ray-tracing structure that returns triangle ids");
            }
            word1 & bvh::BOX_SORT != 0
        }
    };
    Ok((nodes, sort))
}

fn node_descriptor<'a>(
    descriptors: &super::DescSourceMap<'a>,
    site: Site,
) -> Result<&'a Source, Why> {
    descriptors
        .get(&(site, false))
        .copied()
        .ok_or("an untracked ray-tracing structure (missing resource descriptor)")
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let (addr, data, rsrc) = match &inst.fields {
            Fields::Image {
                addr,
                data,
                rsrc,
                dmask: 0xf,
                a16: false,
                d16: false,
                tfe: false,
                lwe: false,
                ..
            } => (addr, data, rsrc),
            Fields::Image { .. } => {
                return Err("a ray-tracing node test with 16-bit operands or a partial result");
            }
            _ => unreachable!(),
        };
        // Dispatch already identified MIMG BVH. Only opcode 0xe7 has a high pointer word.
        let wide = inst.machine.opcode == 0xe7;
        let (lo, hi, regs) = ray_registers(addr, wide)?;
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let (nodes, sort) = node_layout(&self.x.res.bvh, site)?;
        let guard = self.guard(b, i)?;
        let mut read = |r| self.i32_of(inst.read(Reg::V(r)).ok_or("an unread operand")?);
        let pointer = read(lo)?;
        let pointer_high = hi.map(&mut read).transpose()?;
        let mut words = [pointer; 10];
        for (word, reg) in words.iter_mut().zip(regs) {
            *word = read(reg)?;
        }
        let [extent, ox, oy, oz, dx, dy, dz, ix, iy, iz] = words.map(|w| self.as_float(w));
        let ray = Ray {
            extent,
            origin: [ox, oy, oz],
            direction: [dx, dy, dz],
            inverse: [ix, iy, iz],
        };
        let at = match (nodes, *rsrc) {
            (BvhNodes::Resource, _) => {
                let c = self.cur;
                let src = node_descriptor(self.descriptors, site)?;
                let handle = self.handle(site, src, false, (11, 0))?;
                let address_mask = self.s.m.i32(!7);
                let scale = self.s.m.i32(3);
                let units = self.s.m.bin(c, Bin::And, pointer, address_mask);
                let byte = self.s.m.bin(c, Bin::Shl, units, scale);
                // Compensate for any descriptor base offset applied when creating
                // the host raw buffer view (`SLOT_SHIFTS` in `shader.rs`).
                let shifted_byte = if let Some(bias) = self.raw_view_bias(src)? {
                    self.shifted(byte, bias)
                } else {
                    byte
                };
                NodeAt::Buffer {
                    handle,
                    byte: shifted_byte,
                }
            }
            (BvhNodes::Memory { .. }, Operand::Scalar { code, .. }) => {
                let mut descriptor =
                    |reg| self.i32_of(inst.read(Reg::S(reg)).ok_or("an unread operand")?);
                let base = [descriptor(code)?, descriptor(code + 1)?];
                let (low, high) = self.bvh_address(base, pointer, pointer_high);
                // The aligned lower 64 bytes are always in one page, independent of kind.
                let (mem_handle, mem_byte) = self.memory(low, high, guard);
                NodeAt::Memory {
                    handle: mem_handle,
                    byte: mem_byte,
                    low,
                    high,
                }
            }
            (BvhNodes::Memory { .. }, _) => {
                return Err("a ray-tracing structure descriptor not in SGPRs");
            }
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let result = self.bvh_intersection(at, pointer, &ray, sort);
        let lanes = self.end_guarded(gate, &result.map(|value| (value, zero)));
        for (n, value) in lanes.into_iter().enumerate() {
            self.write(inst, Reg::V(dst + n as u8), value, guard);
        }
        Ok(())
    }

    fn bvh_intersection(&mut self, at: NodeAt, pointer: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let [four, box_mask, kind_mask] = [4, 6, 7].map(|k| self.s.m.i32(k));
        let kind = self.s.m.bin(head, Bin::And, pointer, kind_mask);
        let pair = self.s.m.bin(head, Bin::And, pointer, box_mask);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, four);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, four);
        let [boxes, leaf, triangles, join] = std::array::from_fn(|_| self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(is_box, boxes, leaf));
        self.s
            .m
            .terminate(leaf, Term::CondBr(is_triangle, triangles, join));

        self.cur = boxes;
        let children = self.bvh_boxes(at, kind, ray, sort);
        let box_exit = self.cur;
        self.s.m.terminate(box_exit, Term::Br(join));

        self.cur = triangles;
        let hit = self.bvh_triangle(at, kind, ray);
        let triangle_exit = self.cur;
        self.s.m.terminate(triangle_exit, Term::Br(join));

        // Instance and procedural nodes (6 and 7) fall through without node reads.
        self.cur = join;
        let miss = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        std::array::from_fn(|n| {
            let value = self.s.m.phi(join, self.s.t.i32);
            self.s.m.set_phi(
                value,
                vec![
                    (children[n], box_exit),
                    (hit[n], triangle_exit),
                    (miss[n], leaf),
                ],
            );
            value
        })
    }

    /// Read N dwords starting at `base + offset`. Only the final load may be partial.
    /// Reads crossing byte 64 perform a separate [`Lower::memory`] lookup that may
    /// advance `self.cur` to a successor basic block.
    fn bvh_node_words<const N: usize>(
        &mut self,
        at: NodeAt,
        base: Option<V>,
        offset: u32,
    ) -> [V; N] {
        let undef = self.s.m.undef(self.s.t.i32);
        let align = self.s.m.i32(4);
        let mut words = [undef; N];
        let mut upper = None;
        for (group, dst) in words.chunks_mut(4).enumerate() {
            let node_byte = offset + 16 * group as u32;
            let (handle, byte) = match at {
                NodeAt::Memory { low, high, .. } if node_byte >= 64 => {
                    *upper.get_or_insert_with(|| {
                        // Resolve the next page at most once. Rebase so both paths use node_byte.
                        let (low, high) = self.address_plus(low, high, 64);
                        let (hi_handle, hi_byte) = self.memory(low, high, None);
                        let sub64 = self.s.m.i32(64);
                        let cur_blk = self.cur;
                        (hi_handle, self.s.m.bin(cur_blk, Bin::Sub, hi_byte, sub64))
                    })
                }
                NodeAt::Memory { handle, byte, .. } | NodeAt::Buffer { handle, byte } => {
                    (handle, byte)
                }
            };
            let c = self.cur;
            let start = base.map_or(byte, |dynamic| self.s.m.bin(c, Bin::Add, byte, dynamic));
            let delta = self.s.m.i32(node_byte);
            let address = self.s.m.bin(c, Bin::Add, start, delta);
            let mask = self.s.m.i8((1 << dst.len()) - 1);
            let args = [handle, address, undef, mask, align];
            let load = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &args,
            );
            for (lane, word) in dst.iter_mut().enumerate() {
                let f = self.s.m.extract(c, load, lane as u32);
                *word = self.as_int(f);
            }
        }
        words
    }

    /// Computes the 64-bit node address from the descriptor's 256-byte-aligned
    /// base (dword 0 plus the low byte of dword 1) and `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, [lo, hi]: [V; 2], pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let zero = self.s.m.i32(0);
        let mask = self.s.m.i32(0xff);
        let hi = self.s.m.bin(c, Bin::And, hi, mask);
        let units = self.join64(lo, hi);
        let shift = self.s.m.int_const(ty, 8);
        let base = self.s.m.bin(c, Bin::Shl, units, shift);

        let tagged = self.join64(pointer, pointer_high.unwrap_or(zero));
        let [tag_bits, node_bits] = [3, 6].map(|n| self.s.m.int_const(ty, n));
        let index = self.s.m.bin(c, Bin::LShr, tagged, tag_bits);
        let offset = self.s.m.bin(c, Bin::Shl, index, node_bits);
        let address = self.s.m.bin(c, Bin::Add, base, offset);
        self.s.flags |= flags::INT64;
        self.split64(address)
    }

    /// One branch reads six floats per child, the other unpacks three pairs.
    fn bvh_bounds(&mut self, at: NodeAt, kind: V) -> [[V; 6]; 4] {
        let full_kind = self.s.m.i32(5);
        let wide = self.s.m.cmp(self.cur, pred::EQ, kind, full_kind);
        let [wide_block, half_block, join] = std::array::from_fn(|_| self.s.m.new_block());
        self.s
            .m
            .terminate(self.cur, Term::CondBr(wide, wide_block, half_block));

        self.cur = wide_block;
        let k16 = self.s.m.i32(16);
        let floats = self
            .bvh_node_words::<24>(at, None, 16)
            .map(|word| self.as_float(word));
        // A second-half memory lookup may split `wide_block` into a later block.
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));
        // 16-bit floats: 24 packed halves across 12 dwords starting at byte 16.
        self.cur = half_block;
        let packed_words = self.bvh_node_words::<12>(at, None, 16);
        let half_end = self.cur;
        let f32t = self.s.t.f32;
        let halves = packed_words.map(|word| {
            let lo_f = self.s.op(
                half_end,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[word],
            );
            let hi_bits = self.s.m.bin(half_end, Bin::LShr, word, k16);
            let hi_f = self.s.op(
                half_end,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[hi_bits],
            );
            [lo_f, hi_f]
        });
        self.s.m.terminate(half_end, Term::Br(join));
        self.cur = join;
        let halves = halves.as_flattened();
        std::array::from_fn(|child| {
            std::array::from_fn(|axis| {
                let n = child * 6 + axis;
                let phi = self.s.m.phi(join, f32t);
                self.s
                    .m
                    .set_phi(phi, vec![(floats[n], wide_end), (halves[n], half_end)]);
                phi
            })
        })
    }

    /// Evaluates a 4-child BVH box node, returning child pointers for hit boxes
    /// (sorted nearest-first when `sort` is set) and [`bvh::NONE`] for misses or
    /// boxes disabled by a NaN minimum X. Updates `self.cur` to the merge block.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let children = self.bvh_node_words::<4>(at, None, 0);
        let bounds = self.bvh_bounds(at, kind);
        // Clamp inverse ray direction to finite bounds so zero-direction components
        // do not generate 0 * inf = NaN when the origin sits on a box face.
        // Applying max-then-min also folds any input NaN to the finite lower bound.
        let [upper, lower] = [f32::MAX, f32::MIN].map(|limit| self.s.m.f32(limit.to_bits()));
        let mut inverse = ray.inverse;
        for axis in &mut inverse {
            let bounded = self.binary(35, *axis, lower);
            *axis = self.binary(36, bounded, upper);
        }
        let c = self.cur;
        let none = self.s.m.i32(bvh::NONE);
        let infinity = self.s.m.f32(f32::INFINITY.to_bits());
        let zero = self.s.m.f32(0);
        let mut hits: [(V, V); 4] = std::array::from_fn(|n| {
            let (hit, enter) = self.bvh_slab(bounds[n], ray, inverse, zero);
            let child = self.s.m.select(c, hit, children[n], none);
            let distance = self.s.m.select(c, hit, enter, infinity);
            (distance, child)
        });
        if sort {
            // Keep the network and strict comparison: changing either can reorder ties.
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let (da, ia) = hits[a];
                let (db, ib) = hits[b];
                let swap = self.s.m.cmp(c, pred::OLT, db, da);
                let left = self.s.m.select(c, swap, db, da);
                let right = self.s.m.select(c, swap, da, db);
                hits[a] = (left, self.s.m.select(c, swap, ib, ia));
                hits[b] = (right, self.s.m.select(c, swap, ia, ib));
            }
        }
        hits.map(|(_, child)| child)
    }

    // Keep the unclipped entry distance for sorting and for the strict extent test.
    fn bvh_slab(&mut self, bounds: [V; 6], ray: &Ray, inverse: [V; 3], zero: V) -> (V, V) {
        let c = self.cur;
        let spans = [0, 1, 2].map(|axis| {
            let [a, b] = [bounds[axis], bounds[axis + 3]].map(|plane| {
                let offset = self.s.m.bin(c, Bin::Sub, plane, ray.origin[axis]);
                self.s.m.bin(c, Bin::Mul, offset, inverse[axis])
            });
            (self.binary(36, a, b), self.binary(35, a, b))
        });
        let [(x0, x1), (y0, y1), (z0, z1)] = spans;
        let near = self.binary(35, x0, y0);
        let enter = self.binary(35, near, z0);
        let far = self.binary(36, x1, y1);
        let leave = self.binary(36, far, z1);
        let start = self.binary(35, enter, zero);
        let overlaps = self.s.m.cmp(c, pred::OGE, leave, start);
        let in_range = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
        // A NaN minimum X disables a child even when FMin/FMax select the other plane.
        let disabled = self.is_nan_f32(bounds[0]);
        let yes = self.s.m.bool(true);
        let enabled = self.s.m.bin(c, Bin::Xor, disabled, yes);
        let touches = self.s.m.bin(c, Bin::And, overlaps, in_range);
        (self.s.m.bin(c, Bin::And, touches, enabled), enter)
    }

    fn bvh_vertices(&mut self, at: NodeAt, kind: V, origin: [V; 3]) -> [[V; 3]; 3] {
        let c = self.cur;
        let [ids] = self.bvh_node_words(at, None, 60);
        let [two, three, stride, mask] = [2, 3, 12, 15].map(|n| self.s.m.i32(n));
        // The selected byte names the two weighted corners. The remaining corner
        // comes first, with the same two-bit wrap for unusual ids.
        let shift = self.s.m.bin(c, Bin::Shl, kind, three);
        let id = self.s.m.bin(c, Bin::LShr, ids, shift);
        let i = self.s.m.bin(c, Bin::And, id, three);
        let j = self.s.m.bin(c, Bin::LShr, id, two);
        let j = self.s.m.bin(c, Bin::And, j, three);
        let rest = self.s.m.bin(c, Bin::Sub, three, i);
        let rest = self.s.m.bin(c, Bin::Sub, rest, j);
        let first = self.s.m.bin(c, Bin::And, rest, three);

        // Select a packed vertex map before extracting the three four-bit indices.
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let maps = [0, 1, 2, 3].map(|n| self.s.m.i32(bvh::vertex_map(n)));
        let matches = [zero, one, two].map(|tag| self.s.m.cmp(c, pred::EQ, kind, tag));
        let map = (0..3).rev().fold(maps[3], |fallback, n| {
            self.s.m.select(c, matches[n], maps[n], fallback)
        });
        [first, i, j].map(|corner| {
            let bit = self.s.m.bin(c, Bin::Shl, corner, two);
            let indices = self.s.m.bin(c, Bin::LShr, map, bit);
            let vertex = self.s.m.bin(c, Bin::And, indices, mask);
            let offset = self.s.m.bin(c, Bin::Mul, vertex, stride);
            let xyz = self.bvh_node_words::<3>(at, Some(offset), 0);
            std::array::from_fn(|axis| {
                let coord = self.as_float(xyz[axis]);
                self.s.m.bin(c, Bin::Sub, coord, origin[axis])
            })
        })
    }

    /// Put the dominant direction on Z and shear the triangle into ray space.
    fn bvh_project(&mut self, ray: &Ray, vertices: [[V; 3]; 3], zero: V) -> [[V; 3]; 3] {
        let c = self.cur;
        let [x, y, z] = ray.direction.map(|d| self.unary(6, d));
        // Ordered comparisons give X, then Y, priority on ties. Negating the
        // first predicate is significant for unordered inputs.
        let xy = self.s.m.cmp(c, pred::OGE, x, y);
        let xz = self.s.m.cmp(c, pred::OGE, x, z);
        let yz = self.s.m.cmp(c, pred::OGE, y, z);
        let use_x = self.s.m.bin(c, Bin::And, xy, xz);
        let yes = self.s.m.bool(true);
        let other = self.s.m.bin(c, Bin::Xor, xy, yes);
        let use_y = self.s.m.bin(c, Bin::And, other, yz);
        let dominant = |l: &mut Self, [x, y, z]: [V; 3]| {
            let rest = l.s.m.select(c, use_y, y, z);
            l.s.m.select(c, use_x, x, rest)
        };
        let dz = dominant(self, ray.direction);
        let reverse = self.s.m.cmp(c, pred::OLT, dz, zero);
        let orient = |l: &mut Self, [x, y, z]: [V; 3]| {
            let u = dominant(l, [y, z, x]);
            let v = dominant(l, [z, x, y]);
            [
                l.s.m.select(c, reverse, v, u),
                l.s.m.select(c, reverse, u, v),
                dominant(l, [x, y, z]),
            ]
        };
        let [dx, dy, _] = orient(self, ray.direction);
        let scale = dominant(self, ray.inverse);
        let sx = self.s.m.bin(c, Bin::Mul, dx, scale);
        let sy = self.s.m.bin(c, Bin::Mul, dy, scale);
        vertices.map(|point| {
            let [x, y, z] = orient(self, point);
            let [u, v] = [(x, sx), (y, sy)].map(|(coord, slope)| {
                let shift = self.s.m.bin(c, Bin::Mul, slope, z);
                self.s.m.bin(c, Bin::Sub, coord, shift)
            });
            [u, v, self.s.m.bin(c, Bin::Mul, scale, z)]
        })
    }

    /// Emits a watertight Woop-Benthin-Wald ray-triangle intersection test in the
    /// current block, producing `(t_num, det, u_num, v_num)` on hit or [`bvh::MISS`]
    /// on miss, NaN input, or degenerate edge-on incidence.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let block = self.cur;
        let vertices = self.bvh_vertices(at, kind, ray.origin);
        let zero = self.s.m.f32(0);
        let [a, b, c] = self.bvh_project(ray, vertices, zero);
        let edges = [(c, b), (a, c), (b, a)].map(|(p, q)| {
            let xy = self.s.m.bin(block, Bin::Mul, p[0], q[1]);
            let yx = self.s.m.bin(block, Bin::Mul, p[1], q[0]);
            self.s.m.bin(block, Bin::Sub, xy, yx)
        });
        // Both windings include shared edges. Only mixed strict signs are outside.
        let [negative, positive] = [pred::OLT, pred::OGT].map(|test| {
            let [x, y, z] = edges.map(|edge| self.s.m.cmp(block, test, edge, zero));
            let xy = self.s.m.bin(block, Bin::Or, x, y);
            self.s.m.bin(block, Bin::Or, xy, z)
        });
        let mixed = self.s.m.bin(block, Bin::And, negative, positive);
        let yes = self.s.m.bool(true);
        let inside = self.s.m.bin(block, Bin::Xor, mixed, yes);

        // Rounding is part of the ABI: u + (v + w), but (u*az + v*bz) + w*cz.
        let [u, v, w] = edges;
        let vw = self.s.m.bin(block, Bin::Add, v, w);
        let det = self.s.m.bin(block, Bin::Add, u, vw);
        let first = self.s.m.bin(block, Bin::Mul, u, a[2]);
        let t = [(v, b[2]), (w, c[2])]
            .into_iter()
            .fold(first, |sum, (weight, z)| {
                let term = self.s.m.bin(block, Bin::Mul, weight, z);
                self.s.m.bin(block, Bin::Add, sum, term)
            });

        // Zero distance is valid for either winding. A zero determinant or an
        // unordered comparison must miss. Triangles do not test ray.extent.
        let [front, back] = [(pred::OGT, pred::OGE), (pred::OLT, pred::OLE)].map(|(sign, side)| {
            let winding = self.s.m.cmp(block, sign, det, zero);
            let forward = self.s.m.cmp(block, side, t, zero);
            self.s.m.bin(block, Bin::And, winding, forward)
        });
        let ahead = self.s.m.bin(block, Bin::Or, front, back);
        let hit = self.s.m.bin(block, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|value| self.s.m.f32(value.to_bits()));
        let result = [t, det, v, w];
        std::array::from_fn(|lane| {
            let selected = self.s.m.select(block, hit, result[lane], miss[lane]);
            self.as_int(selected)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_tracking_precedes_resource_descriptor_lookup() {
        let site = (3, 7);
        let tracked = [(site, BvhNodes::Resource)];
        assert_eq!(
            node_layout(&tracked, (3, 8)),
            Err("an untracked ray-tracing structure")
        );
        assert_eq!(node_layout(&tracked, site), Ok((BvhNodes::Resource, true)));
        let source = Source::Constant(vec![]);
        let mut descriptors = super::super::DescSourceMap::default();
        descriptors.insert((site, true), &source);
        assert_eq!(
            node_descriptor(&descriptors, site),
            Err("an untracked ray-tracing structure (missing resource descriptor)")
        );
        descriptors.insert((site, false), &source);
        assert_eq!(node_descriptor(&descriptors, site), Ok(&source));
        for (word1, sort) in [(0, false), (bvh::BOX_SORT, true)] {
            let memory = BvhNodes::Memory {
                word1,
                word3: bvh::RETURN_BARYCENTRICS,
            };
            assert_eq!(node_layout(&[(site, memory)], site), Ok((memory, sort)));
        }
    }

    #[test]
    fn address_width_and_nonsequential_ray_registers() {
        let vgprs = |reg, dwords| Operand::Vector { reg, dwords };
        let short = [vgprs(245, 11)];
        let split = [vgprs(255, 1), vgprs(12, 4), vgprs(4, 7)];
        assert_eq!(
            ray_registers(&short, false),
            Ok((
                245,
                None,
                [246, 247, 248, 249, 250, 251, 252, 253, 254, 255]
            ))
        );
        assert_eq!(
            ray_registers(&split, true),
            Ok((255, Some(12), [13, 14, 15, 4, 5, 6, 7, 8, 9, 10]))
        );
        let invalid = Err("a ray-tracing node test's operands");
        assert_eq!(ray_registers(&short, true), invalid);
        assert_eq!(ray_registers(&split, false), invalid);
    }
}
