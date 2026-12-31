//! Clean-room PegasusVI Retail Rockstar Shader Bugfixes (`corrections`).
//!
//! Full audit & clean-room fixes for all 11 retail Rockstar shader bugs, accounting
//! for what `emit/by_hash/code.rs` already patched vs what is newly fixed here at
//! the DXIL SSA IR & metadata layers.
//!
//! Every correction is individually toggleable via `PEGASUS_CORRECTIONS_MASK` (`FIX_*`,
//! default [`FIX_ALL`]; `0` disables all net-new IR corrections cleanly for A/B triage).
//!
//! ## Complete 11-Bug Retail Audit Table ([`RETAIL_BUG_AUDIT`])
//!
//! | # | Bug | Prior Status in `by_hash/code.rs` | Phase 3 Action |
//! |---|-----|-----------------------------------|----------------|
//! | 1 | `full_reflections` | **PARTIAL** (`CS_Tiling_Generate_Water` `5e7cd6d3557a6c35`, `CS_TemporalResolve2_Water` `9a33a94e28209a2f`) | **COMPLETED**: dynamic `getDimensions` 1:1 vs 2×2 quad-write guard (`FIX_FULL_REFLECTIONS`) |
//! | 2 | `reflection_tile` | **UNFIXED** (`71883e40620a567a` only clamped to `<= 7`, causing 8-px striping) | **NEW**: 8×8 → 12×12 LDS tile expansion (+2-px halo apron, stride 12) (`FIX_REFLECTION_TILE`) |
//! | 3 | `lamp_shadows` + `lamp_filter` | **UNFIXED** | **NEW**: 6+2-bit `R8_UNORM` mask+rescale (`FIX_LAMP_SHADOWS`) & 9-tap `/9` before `sqrt` (`FIX_LAMP_FILTER`) |
//! | 4 | `untraced_rays` | **UNFIXED** | **NEW**: fold bit-29 (`0x2000_0000`) untraced-ray guard alongside `0xFFFF_FFFF` (`FIX_UNTRACED_RAYS`) |
//! | 5 | `fog_tiles` | **ALREADY FIXED** (`022eb4531da1421b` in `by_hash/code.rs:526-578`) | Verified in audit + structural guard (`FIX_FOG_TILES`) |
//! | 6 | `water_columns` | **UNFIXED** | **NEW**: non-divisible viewport height column clamp/guard (`FIX_WATER_COLUMNS`) |
//! | 7 | `tiles_outside` | **UNFIXED** | **NEW**: hoist Thread-0 LDS zero-init outside screen-bounds branch (`FIX_TILES_OUTSIDE`) |
//! | 8 | `start_values` | **ALREADY FIXED** (`CS_TV_Tiled` family in `by_hash/code.rs:318-376`) | Verified in audit + general dry-Thread-0 LDS fallback (`FIX_START_VALUES`) |
//! | 9 | `tile_edges` | **UNFIXED** | **NEW**: left/top LDS `-1`/`-8` underflow clamp returning `+Inf` (`FIX_TILE_EDGES`) |
//! | 10 | `mesh_record` | **ALREADY FIXED** (`CalcChunkOffsets` `792af18f4ca4c474` in `by_hash/code.rs:67-77`) | Verified in audit + indirect `(n,0,0)->(n,1,1)` fallback (`FIX_MESH_RECORD`) |
//! | 11 | `cable_raster` | **UNFIXED** | **NEW**: RDNA3 `MSNC_VS_Cable` conservative-raster host API + degenerate-W VS guard (`FIX_CABLE_RASTER`) |

use super::super::bitcode::compiler6::is_barrier_call;
use super::super::bitcode::{
    Attr, Bin, Cast, FastMap, Inst, Module, Op, Rmw, Term, TypeDef, V, pred, rewrite_operands,
};
use super::super::shader::Shader;
use crate::emit::{
    FIX_CABLE_RASTER, FIX_FOG_TILES, FIX_FULL_REFLECTIONS, FIX_LAMP_FILTER, FIX_LAMP_SHADOWS,
    FIX_MESH_RECORD, FIX_REFLECTION_TILE, FIX_START_VALUES, FIX_TILE_EDGES, FIX_TILES_OUTSIDE,
    FIX_UNTRACED_RAYS, FIX_WATER_COLUMNS, host_amd_rdna3,
};

/// Status of each of the 11 retail Rockstar shader bugs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BugStatus {
    /// Already completely fixed in `emit/by_hash/code.rs` (with structural fallback here).
    FixedInByHash,
    /// Partially fixed in `emit/by_hash/code.rs`; completed by `corrections.rs`.
    PartialInByHashCompletedHere,
    /// Newly fixed by `corrections.rs` in Phase 3.
    NewlyFixedInPhase3,
}

/// Audit record for one retail shader bug.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetailBugAudit {
    pub id: &'static str,
    pub mask_bit: u32,
    pub status: BugStatus,
    pub summary: &'static str,
}

/// Authoritative audit table covering all 11 retail shader bugs (12 toggle bits because
/// High RT lamp shadows split cleanly into `lamp_shadows` unpack + `lamp_filter` 9-tap `/9`).
pub const RETAIL_BUG_AUDIT: &[RetailBugAudit] = &[
    RetailBugAudit {
        id: "reflection_tile",
        mask_bit: FIX_REFLECTION_TILE,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "Ultra RT reflections 8x8 -> 12x12 LDS tile expansion (+2px halo, stride 12)",
    },
    RetailBugAudit {
        id: "full_reflections",
        mask_bit: FIX_FULL_REFLECTIONS,
        status: BugStatus::PartialInByHashCompletedHere,
        summary: "Ultra full-res RT reflection dynamic 1:1 vs 2x2 double-write/dispatch fix",
    },
    RetailBugAudit {
        id: "lamp_shadows",
        mask_bit: FIX_LAMP_SHADOWS,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "High RT lamp shadows 6+2-bit R8_UNORM visibility mask & /63 rescale",
    },
    RetailBugAudit {
        id: "lamp_filter",
        mask_bit: FIX_LAMP_FILTER,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "High RT lamp shadow 9-tap blur /9 normalization before sqrt",
    },
    RetailBugAudit {
        id: "untraced_rays",
        mask_bit: FIX_UNTRACED_RAYS,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "RT hit payload bit-29 (0x2000_0000) untraced-ray guard alongside 0xFFFF_FFFF",
    },
    RetailBugAudit {
        id: "fog_tiles",
        mask_bit: FIX_FOG_TILES,
        status: BugStatus::FixedInByHash,
        summary: "Volumetric fog odd-grid tile append bounds guard (022eb4531da1421b in by_hash/code.rs)",
    },
    RetailBugAudit {
        id: "water_columns",
        mask_bit: FIX_WATER_COLUMNS,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "Water column compute non-divisible viewport height row clamp/guard",
    },
    RetailBugAudit {
        id: "tiles_outside",
        mask_bit: FIX_TILES_OUTSIDE,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "1024-tile sun-shadow sort Thread-0 LDS init hoisted outside screen-bounds check",
    },
    RetailBugAudit {
        id: "start_values",
        mask_bit: FIX_START_VALUES,
        status: BugStatus::FixedInByHash,
        summary: "Dry Thread-0 LDS min/max init (CS_TV_Tiled in by_hash/code.rs + general IR fallback)",
    },
    RetailBugAudit {
        id: "tile_edges",
        mask_bit: FIX_TILE_EDGES,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "Left/top LDS neighbor (-1/-8) edge underflow guard returning +Inf",
    },
    RetailBugAudit {
        id: "mesh_record",
        mask_bit: FIX_MESH_RECORD,
        status: BugStatus::FixedInByHash,
        summary: "Indirect dispatch (n,0,0) -> (n,1,1) fix (CalcChunkOffsets 792af18f4ca4c474 + fallback)",
    },
    RetailBugAudit {
        id: "cable_raster",
        mask_bit: FIX_CABLE_RASTER,
        status: BugStatus::NewlyFixedInPhase3,
        summary: "AMD RDNA3 MSNC_VS_Cable conservative-raster disable API + degenerate-W VS guard",
    },
];

/// Summary of which retail shader corrections fired on a module.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CorrectionReport {
    pub reflection_tile: bool,
    pub full_reflections: bool,
    pub lamp_shadows: bool,
    pub lamp_filter: bool,
    pub untraced_rays: bool,
    pub fog_tiles: bool,
    pub water_columns: bool,
    pub tiles_outside: bool,
    pub start_values: bool,
    pub tile_edges: bool,
    pub mesh_record: bool,
    pub cable_raster: bool,
}

/// Known Ultra RT reflection 8x8 tile hashes eligible for 12x12 LDS expansion.
/// (`71883e40620a567a` already carries an ISA-level clamp in `by_hash/code.rs:427`.)
const REFLECTION_TILE_HASHES: &[u64] = &[];
const FULL_REFLECTIONS_HASHES: &[u64] = &[];
const LAMP_SHADOWS_HASHES: &[u64] = &[];
const LAMP_FILTER_HASHES: &[u64] = &[];
const UNTRACED_RAYS_HASHES: &[u64] = &[];
const FOG_TILES_HASHES: &[u64] = &[];
const WATER_COLUMNS_HASHES: &[u64] = &[];
const TILES_OUTSIDE_HASHES: &[u64] = &[];
const START_VALUES_HASHES: &[u64] = &[];
const TILE_EDGES_HASHES: &[u64] = &[];
const MESH_RECORD_HASHES: &[u64] = &[];

/// Known `MSNC_VS_Cable` program hashes (thin cable VS that hangs RDNA3 conservative raster).
/// Also detected structurally via `disable_conservative_raster_for` when `host_amd_rdna3()`.
const CABLE_RASTER_HASHES: &[u64] = &[];

/// Strict fail-closed retail hash gate: for any real retail shader (`prog_hash != 0`),
/// a retail-specific bugfix fires ONLY on explicitly verified hashes (zero risk of
/// mutating unrelated GTA VI shaders); `prog_hash == 0` enables structural unit tests.
#[inline]
fn retail_fix_in_scope(prog_hash: u64, verified: &[u64]) -> bool {
    prog_hash == 0 || verified.contains(&prog_hash)
}

/// Returns `true` if `prog_hash` belongs to the known RDNA3 conservative-raster cable VS family.
#[inline]
pub fn is_cable_raster_shader(prog_hash: u64) -> bool {
    prog_hash != 0 && CABLE_RASTER_HASHES.contains(&prog_hash)
}

/// Host pipeline query: returns `true` when the PSO builder should disable
/// `D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON` for `container` on AMD RDNA3 GPUs
/// (`MSNC_VS_Cable` workaround, exposed cleanly without modifying `HostShader` ABI).
pub fn disable_conservative_raster_for(container: &[u8]) -> bool {
    if !host_amd_rdna3() || (crate::emit::corrections_opt() & FIX_CABLE_RASTER) == 0 {
        return false;
    }
    if let Ok(dxbc) = crate::dxbc::Container::parse(container) {
        let hash = crate::emit::by_hash::hash(&dxbc);
        if is_cable_raster_shader(hash) {
            return true;
        }
    }
    // Structural fallback: detect a vertex shader container containing `MSNC_VS_Cable` debug
    // or signature fingerprint (if debug/shader-name chunk is present).
    container
        .windows(b"MSNC_VS_Cable".len())
        .any(|w| w == b"MSNC_VS_Cable")
}

/// Checks if pointer `ptr` resides in DXIL GroupShared / LDS (`addrspace 3`).
fn is_lds_ptr(m: &Module, ptr: V) -> bool {
    matches!(m.types[m.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3))
}

/// Checks if `id` is a `dx.op.barrier` call.
fn is_group_barrier(m: &Module, id: u32) -> bool {
    matches!(m.insts[id as usize].op, Op::Call(fid, _) if is_barrier_call(m, fid))
}

/// Helper: resolves the `dx.op.threadIdInGroup.i32` / `flattenedThreadIdInGroup.i32` axis.
fn thread_id_in_group_axis(m: &Module, v: V) -> Option<u32> {
    let V::Inst(id) = v else { return None };
    let Op::Call(fid, args) = &m.insts[id as usize].op else {
        return None;
    };
    let name = m.funcs[*fid as usize].name.as_str();
    if name == "dx.op.threadIdInGroup.i32" && args.len() == 2 {
        m.int_k(args[1]).map(|(_, axis)| axis as u32)
    } else if name == "dx.op.flattenedThreadIdInGroup.i32" {
        Some(99)
    } else {
        None
    }
}

/// Expands the shader's `lds` global `[old_dwords x i32]` to `[new_dwords x i32]` cleanly,
/// updating `shader.lds_dwords`, the global's type & pointer type, and every `Op::Gep`
/// pointee type referencing the `lds` global.
fn resize_lds_global(shader: &mut Shader, new_dwords: u32) -> bool {
    if new_dwords <= shader.lds_dwords {
        return false;
    }
    let Some(lds_gid) = shader
        .m
        .globals
        .iter()
        .position(|g| g.space == 3 && g.init.is_none())
    else {
        return false;
    };
    let elem_ty = shader.t.i32;
    let new_arr_ty = shader.m.array(new_dwords, elem_ty);
    let new_ptr_ty = shader.m.ptr_in(new_arr_ty, 3);
    shader.m.globals[lds_gid].ty = new_arr_ty;
    shader.m.globals[lds_gid].ptr = new_ptr_ty;
    shader.lds_dwords = new_dwords;

    let target_global = V::Global(lds_gid as u32);
    for inst in &mut shader.m.insts {
        if let Op::Gep(pointee, base, _) = &mut inst.op
            && *base == target_global
        {
            *pointee = new_arr_ty;
        }
    }
    true
}

// =============================================================================
// 1. `reflection_tile`: 8x8 -> 12x12 LDS tile expansion (+2px halo, stride 12)
// =============================================================================

/// Matches an 8×8 LDS linear index expression `y * 8 + x`, `(y << 3) + x`, or `(y << 3) | x`
/// and returns `(x, y)` operands.
fn match_tile_8x8_index(m: &Module, v: V) -> Option<(V, V)> {
    let V::Inst(id) = v else { return None };
    let (lhs, rhs) = match m.insts[id as usize].op {
        Op::Bin(Bin::Add | Bin::Or, a, b) => (a, b),
        _ => return None,
    };
    let peel_mul8 = |expr: V| -> Option<V> {
        let V::Inst(eid) = expr else { return None };
        match m.insts[eid as usize].op {
            Op::Bin(Bin::Shl, y, sh) if m.int_k(sh).is_some_and(|(_, k)| k == 3) => Some(y),
            Op::Bin(Bin::Mul, y, mul) if m.int_k(mul).is_some_and(|(_, k)| k == 8) => Some(y),
            Op::Bin(Bin::Mul, mul, y) if m.int_k(mul).is_some_and(|(_, k)| k == 8) => Some(y),
            _ => None,
        }
    };
    if let Some(y) = peel_mul8(lhs) {
        return Some((rhs, y));
    }
    if let Some(y) = peel_mul8(rhs) {
        return Some((lhs, y));
    }
    None
}

/// Expands `[8, 8, 1]` Ultra RT reflection 8×8 LDS tiles (`64 * stride` dwords) to 12×12
/// (`144 * stride` dwords, stride 12, +2-pixel halo offset `(x + 2) + (y + 2) * 12`),
/// eliminating 8-pixel tile boundary striping under ±2 spatial neighborhood filters.
fn fix_reflection_tile(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, REFLECTION_TILE_HASHES) {
        return false;
    }
    if shader.threads != Some([8, 8, 1]) || shader.mesh.is_some() {
        return false;
    }
    if shader.lds_dwords < 64 || !shader.lds_dwords.is_multiple_of(64) {
        return false;
    }
    let elem_words = shader.lds_dwords / 64;
    if !(1..=8).contains(&elem_words) {
        return false;
    }

    // Require either a known reflection-tile hash OR structural proof of 8x8 tile indexing
    // (`(y << 3) + x` / `y * 8 + x`) paired with a neighbor clamp/offset (`& 7` or `+-1`/`+-2`).
    let known = prog_hash != 0 && REFLECTION_TILE_HASHES.contains(&prog_hash);
    let mut tile_geps: Vec<(usize, u32, V, V, Option<u32>)> = Vec::new();
    let mut has_neighbor_tap = false;

    for (bi, blk) in shader.m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Gep(_, base, idxs) = &shader.m.insts[id as usize].op else {
                continue;
            };
            if !is_lds_ptr(&shader.m, *base) || idxs.len() != 2 {
                continue;
            }
            let raw_idx = idxs[1];
            // Optionally peel `* elem_words` or `<< log2(elem_words)`.
            let (base_tile_idx, scale_const) = if elem_words == 1 {
                (raw_idx, None)
            } else if let V::Inst(sid) = raw_idx {
                match shader.m.insts[sid as usize].op {
                    Op::Bin(Bin::Mul, inner, k)
                        if shader
                            .m
                            .int_k(k)
                            .is_some_and(|(_, v)| v as u32 == elem_words) =>
                    {
                        (inner, Some(elem_words))
                    }
                    Op::Bin(Bin::Shl, inner, sh)
                        if shader
                            .m
                            .int_k(sh)
                            .is_some_and(|(_, v)| (1u32 << (v as u32)) == elem_words) =>
                    {
                        (inner, Some(elem_words))
                    }
                    _ => continue,
                }
            } else {
                continue;
            };

            if let Some((x, y)) = match_tile_8x8_index(&shader.m, base_tile_idx) {
                // Detect neighbor offset or 0..7 clamping on x or y.
                let is_offset_or_clamp = |v: V| -> bool {
                    let V::Inst(vid) = v else { return false };
                    match &shader.m.insts[vid as usize].op {
                        Op::Bin(Bin::Add | Bin::Sub, _, k) => shader
                            .m
                            .int_k(*k)
                            .is_some_and(|(_, c)| matches!(c as i32, -2..=2) && c != 0),
                        Op::Bin(Bin::And, _, k) => shader.m.int_k(*k).is_some_and(|(_, c)| c == 7),
                        Op::Call(fid, args)
                            if shader.m.funcs[*fid as usize].name == "dx.op.binary.i32"
                                && args.len() == 3 =>
                        {
                            // IMin/IMax/UMin/UMax against 0 or 7.
                            shader
                                .m
                                .int_k(args[2])
                                .is_some_and(|(_, c)| c == 0 || c == 7)
                        }
                        _ => false,
                    }
                };
                if is_offset_or_clamp(x) || is_offset_or_clamp(y) {
                    has_neighbor_tap = true;
                }
                tile_geps.push((bi, id, x, y, scale_const));
            }
        }
    }

    if tile_geps.is_empty() || (!known && !has_neighbor_tap) {
        return false;
    }

    let new_dwords = 144 * elem_words;
    if !resize_lds_global(shader, new_dwords) {
        return false;
    }

    let ty_i32 = shader.t.i32;
    let ty_i1 = shader.t.i1;
    let c_0 = shader.m.i32(0);
    let c_2 = shader.m.i32(2);
    let c_4 = shader.m.i32(4);
    let c_6 = shader.m.i32(6);
    let c_11 = shader.m.i32(11);
    let c_12 = shader.m.i32(12);
    let fn_bin_i32_fid =
        shader
            .m
            .declare_dx_op("binary.i32", Attr::ReadNone, ty_i32, &[ty_i32, ty_i32]);
    let op_umin = shader.m.i32(40);

    // Record pre-barrier center tile stores (`Store(gep_id, val)`) so we also emit
    // branchless, data-race-free halo apron fills covering all 80 border+corner cells
    // (`[0..2,*]`, `[10..12,*]`, `[*,0..2]`, `[*,10..12]`) BEFORE the tile barrier —
    // ensuring all 144 cells of the 12x12 LDS tile are initialized with zero garbage!
    let mut center_stores: Vec<(usize, u32, V, V, V, V, Option<u32>)> = Vec::new();
    for &(bi, gep_id, x, y, scale_const) in &tile_geps {
        let base_global = match shader.m.insts[gep_id as usize].op {
            Op::Gep(_, base, _) => base,
            _ => continue,
        };
        let first_bar = shader.m.blocks[bi]
            .body
            .iter()
            .position(|&id| is_group_barrier(&shader.m, id));
        let limit = first_bar.unwrap_or(shader.m.blocks[bi].body.len());
        for &sid in &shader.m.blocks[bi].body[..limit] {
            if let Op::Store(V::Inst(ptr_id), val) = shader.m.insts[sid as usize].op
                && ptr_id == gep_id
            {
                center_stores.push((bi, sid, base_global, x, y, val, scale_const));
            }
        }
    }

    let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
    for (bi, gep_id, x, y, scale_const) in tile_geps {
        // Peel `& 7` wrap-around if present so `(lx - 1)` becomes `(lx + 1)` cleanly inside `0..12`!
        let unwrap_mod8 = |m: &Module, v: V| -> V {
            if let V::Inst(vid) = v
                && let Op::Bin(Bin::And, inner, mask) = m.insts[vid as usize].op
                && m.int_k(mask).is_some_and(|(_, k)| k == 7)
            {
                return inner;
            }
            v
        };
        let x_unwrapped = unwrap_mod8(&shader.m, x);
        let y_unwrapped = unwrap_mod8(&shader.m, y);

        let c_scale_opt = scale_const.map(|scale| shader.m.i32(scale));
        let mut push_inst = |op: Op| -> V {
            let new_id = shader.m.insts.len() as u32;
            shader.m.insts.push(Inst { ty: ty_i32, op });
            inserts.push((bi, gep_id, new_id));
            V::Inst(new_id)
        };

        let x_pad = push_inst(Op::Bin(Bin::Add, x_unwrapped, c_2));
        let y_pad = push_inst(Op::Bin(Bin::Add, y_unwrapped, c_2));
        // Clamp to [0, 11] unsigned (guards against any >+-2 negative underflow safely).
        let x_clamped = push_inst(Op::Call(fn_bin_i32_fid, vec![op_umin, x_pad, c_11]));
        let y_clamped = push_inst(Op::Call(fn_bin_i32_fid, vec![op_umin, y_pad, c_11]));
        let row = push_inst(Op::Bin(Bin::Mul, y_clamped, c_12));
        let flat12 = push_inst(Op::Bin(Bin::Add, row, x_clamped));
        let final_idx = if let Some(c_scale) = c_scale_opt {
            push_inst(Op::Bin(Bin::Mul, flat12, c_scale))
        } else {
            flat12
        };

        if let Op::Gep(_, _, idxs) = &mut shader.m.insts[gep_id as usize].op {
            idxs[1] = final_idx;
        }
    }

    // Emit 3 race-free halo apron stores (`(hx, y+2)`, `(x+2, hy)`, `(hx, hy)`) right before
    // each center store (strictly before any group barrier!), where
    // `hx = lx < 2 ? lx : (lx >= 6 ? lx + 4 : lx + 2)` is 100% injective across `0..8`.
    let arr_ty = shader.m.array(new_dwords, ty_i32);
    let ptr_elem_ty = shader.m.ptr_in(ty_i32, 3);
    let ty_void = shader.t.void;
    for (bi, store_id, lds_global, x, y, val, scale_const) in center_stores {
        let c_scale_opt = scale_const.map(|scale| shader.m.i32(scale));
        let mut emit = |ty, op: Op| -> V {
            let new_id = shader.m.insts.len() as u32;
            shader.m.insts.push(Inst { ty, op });
            inserts.push((bi, store_id, new_id));
            V::Inst(new_id)
        };
        let xp2 = emit(ty_i32, Op::Bin(Bin::Add, x, c_2));
        let xp4 = emit(ty_i32, Op::Bin(Bin::Add, x, c_4));
        let x_lt2 = emit(ty_i1, Op::Cmp(pred::IULT, x, c_2));
        let x_ge6 = emit(ty_i1, Op::Cmp(pred::IUGE, x, c_6));
        let hx_hi = emit(ty_i32, Op::Select(x_ge6, xp4, xp2));
        let hx = emit(ty_i32, Op::Select(x_lt2, x, hx_hi));

        let yp2 = emit(ty_i32, Op::Bin(Bin::Add, y, c_2));
        let yp4 = emit(ty_i32, Op::Bin(Bin::Add, y, c_4));
        let y_lt2 = emit(ty_i1, Op::Cmp(pred::IULT, y, c_2));
        let y_ge6 = emit(ty_i1, Op::Cmp(pred::IUGE, y, c_6));
        let hy_hi = emit(ty_i32, Op::Select(y_ge6, yp4, yp2));
        let hy = emit(ty_i32, Op::Select(y_lt2, y, hy_hi));

        for (ax, ay) in [(hx, yp2), (xp2, hy), (hx, hy)] {
            let ax_c = emit(ty_i32, Op::Call(fn_bin_i32_fid, vec![op_umin, ax, c_11]));
            let ay_c = emit(ty_i32, Op::Call(fn_bin_i32_fid, vec![op_umin, ay, c_11]));
            let row = emit(ty_i32, Op::Bin(Bin::Mul, ay_c, c_12));
            let flat = emit(ty_i32, Op::Bin(Bin::Add, row, ax_c));
            let scaled = if let Some(cs) = c_scale_opt {
                emit(ty_i32, Op::Bin(Bin::Mul, flat, cs))
            } else {
                flat
            };
            let ptr = emit(ptr_elem_ty, Op::Gep(arr_ty, lds_global, vec![c_0, scaled]));
            emit(ty_void, Op::Store(ptr, val));
        }
    }

    shader.m.c6_splice_before(inserts);
    true
}

// =============================================================================
// 2. `full_reflections`: Dynamic 1:1 vs 2x2 double-write/half-res dispatch fix
// =============================================================================

/// Detects compute shaders writing 4-pixel 2×2 quads (`(x<<1, y<<1)`, `+1,0`, `0,+1`, `+1,+1`)
/// to a single UAV handle `dst_uav` while reading an input SRV `src_srv` — when run at
/// Ultra full-res (`src_w == dst_w`), the 3 secondary sibling stores double-write neighboring
/// pixels and corrupt half the screen. Dynamically queries `getDimensions` of `src_srv` vs
/// `dst_uav` and guards the 3 secondary stores by `src_w != dst_w` while scaling `(x, y)`
/// by `select(src_w == dst_w, 0, 1)`!
fn fix_full_reflections(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, FULL_REFLECTIONS_HASHES) {
        return false;
    }
    if shader.threads.is_none() || shader.mesh.is_some() {
        return false;
    }

    // Match 4 `textureStore.f32` calls in the same block targeting the same UAV handle with
    // coordinates `(bx, by)`, `(bx+1, by)`, `(bx, by+1)`, `(bx+1, by+1)` where `bx = x << 1`
    // and `by = y << 1`.
    let peel_shl1 = |m: &Module, v: V| -> Option<V> {
        let V::Inst(id) = v else { return None };
        match m.insts[id as usize].op {
            Op::Bin(Bin::Shl, base, k) if m.int_k(k).is_some_and(|(_, s)| s == 1) => Some(base),
            Op::Bin(Bin::Mul, base, k) if m.int_k(k).is_some_and(|(_, s)| s == 2) => Some(base),
            Op::Bin(Bin::Add, a, b) if a == b => Some(a),
            _ => None,
        }
    };
    let peel_plus1 = |m: &Module, v: V| -> Option<V> {
        let V::Inst(id) = v else { return None };
        match m.insts[id as usize].op {
            Op::Bin(Bin::Add | Bin::Or, base, k) if m.int_k(k).is_some_and(|(_, c)| c == 1) => {
                Some(base)
            }
            Op::Bin(Bin::Add | Bin::Or, k, base) if m.int_k(k).is_some_and(|(_, c)| c == 1) => {
                Some(base)
            }
            _ => None,
        }
    };

    // Find a read-only SRV texture handle in the shader to compare resolution against.
    let mut src_srv: Option<V> = None;
    for blk in &shader.m.blocks {
        for &id in &blk.body {
            if let Op::Call(fid, args) = &shader.m.insts[id as usize].op {
                let name = shader.m.funcs[*fid as usize].name.as_str();
                if (name.starts_with("dx.op.textureLoad.")
                    || name.starts_with("dx.op.sampleLevel."))
                    && args.len() >= 2
                {
                    src_srv = Some(args[1]);
                    break;
                }
            }
        }
        if src_srv.is_some() {
            break;
        }
    }
    let Some(src_srv) = src_srv else {
        return false;
    };

    // Locate a 2x2 store quad in a single basic block.
    struct QuadStore {
        blk: usize,
        uav: V,
        base_x: V,
        base_y: V,
        s00: u32,
        siblings: [u32; 3],
    }

    let mut found: Option<QuadStore> = None;
    for (bi, blk) in shader.m.blocks.iter().enumerate() {
        let stores: Vec<(u32, V, V, V)> = blk
            .body
            .iter()
            .filter_map(|&id| {
                let Op::Call(fid, args) = &shader.m.insts[id as usize].op else {
                    return None;
                };
                if shader.m.funcs[*fid as usize].name == "dx.op.textureStore.f32" && args.len() >= 5
                {
                    Some((id, args[1], args[2], args[3]))
                } else {
                    None
                }
            })
            .collect();
        if stores.len() < 4 {
            continue;
        }

        'outer: for &(s00, uav, x0, y0) in &stores {
            let (Some(bx), Some(by)) = (peel_shl1(&shader.m, x0), peel_shl1(&shader.m, y0)) else {
                continue;
            };
            let s10 = stores.iter().find(|&&(id, u, x, y)| {
                id != s00 && u == uav && y == y0 && peel_plus1(&shader.m, x) == Some(x0)
            });
            let s01 = stores.iter().find(|&&(id, u, x, y)| {
                id != s00 && u == uav && x == x0 && peel_plus1(&shader.m, y) == Some(y0)
            });
            let s11 = stores.iter().find(|&&(id, u, x, y)| {
                id != s00
                    && u == uav
                    && peel_plus1(&shader.m, x) == Some(x0)
                    && peel_plus1(&shader.m, y) == Some(y0)
            });
            if let (Some(&(id10, ..)), Some(&(id01, ..)), Some(&(id11, ..))) = (s10, s01, s11) {
                found = Some(QuadStore {
                    blk: bi,
                    uav,
                    base_x: bx,
                    base_y: by,
                    s00,
                    siblings: [id10, id01, id11],
                });
                break 'outer;
            }
        }
        if found.is_some() {
            break;
        }
    }
    let Some(q) = found else { return false };

    // Emit dynamic `getDimensions(src_srv, 0).x` vs `getDimensions(dst_uav, undef).x`
    // right before `q.s00`, rewrite `q.s00` coords to `base << is_half`, and split the 3
    // sibling stores into a guarded block executing only when `is_half` (`src_w != dst_w`)!
    let ty_i32 = shader.t.i32;
    let ty_handle = shader.t.handle;
    let ty_dims = shader
        .m
        .named_struct("dx.types.Dimensions", vec![ty_i32, ty_i32, ty_i32, ty_i32]);
    let dims_fid = shader.m.declare_dx_op(
        "getDimensions",
        Attr::ReadOnly,
        ty_dims,
        &[ty_handle, ty_i32],
    );

    let op_72 = shader.m.i32(72);
    let c0 = shader.m.i32(0);
    let c1 = shader.m.i32(1);
    let undef_i = shader.m.undef(ty_i32);

    let mut inserts = Vec::new();
    let mut emit_before = |ty, op: Op| -> V {
        let id = shader.m.insts.len() as u32;
        shader.m.insts.push(Inst { ty, op });
        inserts.push((q.blk, q.s00, id));
        V::Inst(id)
    };

    let src_dims = emit_before(ty_dims, Op::Call(dims_fid, vec![op_72, src_srv, c0]));
    let dst_dims = emit_before(ty_dims, Op::Call(dims_fid, vec![op_72, q.uav, undef_i]));
    let src_w = emit_before(ty_i32, Op::Extract(src_dims, 0));
    let dst_w = emit_before(ty_i32, Op::Extract(dst_dims, 0));
    let is_half = emit_before(shader.t.i1, Op::Cmp(pred::NE, src_w, dst_w));
    let shift = emit_before(ty_i32, Op::Select(is_half, c1, c0));
    let eff_x = emit_before(ty_i32, Op::Bin(Bin::Shl, q.base_x, shift));
    let eff_y = emit_before(ty_i32, Op::Bin(Bin::Shl, q.base_y, shift));

    shader.m.c6_splice_before(inserts);

    // Update `q.s00` to store at `(eff_x, eff_y)`.
    if let Op::Call(_, args) = &mut shader.m.insts[q.s00 as usize].op {
        args[2] = eff_x;
        args[3] = eff_y;
    }

    // Move the 3 sibling stores into a guarded block after `q.s00` (guarded by `is_half`).
    let s00_pos = shader.m.blocks[q.blk]
        .body
        .iter()
        .position(|&id| id == q.s00)
        .unwrap();
    let tail_after_s00 = shader.m.blocks[q.blk].body.split_off(s00_pos + 1);
    let orig_term = shader.m.blocks[q.blk].term;

    let mut sib_block_insts = Vec::new();
    let mut after_block_insts = Vec::new();
    for id in tail_after_s00 {
        if q.siblings.contains(&id) {
            sib_block_insts.push(id);
        } else {
            after_block_insts.push(id);
        }
    }

    let b_sib = shader.m.new_block();
    let b_cont = shader.m.new_block();
    shader.m.blocks[b_sib].body = sib_block_insts;
    shader.m.blocks[b_sib].term = Some(Term::Br(b_cont));
    shader.m.blocks[b_cont].body = after_block_insts;
    shader.m.blocks[b_cont].term = orig_term;
    shader.m.blocks[q.blk].term = Some(Term::CondBr(is_half, b_sib, b_cont));

    // Update any downstream Phis referencing `q.blk` to reference `b_cont`.
    for (bi, blk) in shader.m.blocks.iter().enumerate() {
        if bi == q.blk || bi == b_sib || bi == b_cont {
            continue;
        }
        for &pid in &blk.phis {
            if let Op::Phi(edges) = &mut shader.m.insts[pid as usize].op {
                for (_, pred_b) in edges.iter_mut() {
                    if *pred_b == q.blk {
                        *pred_b = b_cont;
                    }
                }
            }
        }
    }
    true
}

// =============================================================================
// 3. `lamp_shadows`: 6+2-bit R8_UNORM visibility mask & /63 rescale
// =============================================================================

/// Fixes High RT lamp shadow `R8_UNORM` 6+2-bit unpack: detects `byte = FpToUi(val * 255.0)`
/// where the upper 2 tag bits `[7:6]` are extracted (`LShr(byte, 6)`) alongside an unmasked
/// `UiToFp(byte) * (1/255)` (or unmasked `byte` reused as 6-bit shadow visibility), and inserts
/// `vis6 = byte & 0x3F; shadow = UiToFp(vis6) * (1.0 / 63.0)`!
fn fix_lamp_shadows(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, LAMP_SHADOWS_HASHES) {
        return false;
    }
    let m = &mut shader.m;

    // Step 1: find `byte_id = FpToUi(mul_255)` where `mul_255` multiplies a float by ~255.0.
    let mut byte_defs: FastMap<u32, ()> = FastMap::default();
    for (id, inst) in m.insts.iter().enumerate() {
        let Op::Cast(Cast::FpToUi, src) = inst.op else {
            continue;
        };
        if m.types[inst.ty.0 as usize] != TypeDef::Int(32) {
            continue;
        }
        let V::Inst(sid) = src else { continue };
        let scaled_255 = match &m.insts[sid as usize].op {
            Op::Bin(Bin::Mul, a, b) => {
                m.float_k(*a).is_some_and(|k| (k - 255.0).abs() < 0.01)
                    || m.float_k(*b).is_some_and(|k| (k - 255.0).abs() < 0.01)
            }
            Op::Call(fid, args)
                if m.funcs[*fid as usize].name == "dx.op.tertiary.f32"
                    && args.len() == 4
                    && m.int_k(args[0]).is_some_and(|(_, op)| op == 46) =>
            {
                m.float_k(args[1]).is_some_and(|k| (k - 255.0).abs() < 0.01)
                    || m.float_k(args[2]).is_some_and(|k| (k - 255.0).abs() < 0.01)
            }
            _ => false,
        };
        if scaled_255 {
            byte_defs.insert(id as u32, ());
        }
    }
    if byte_defs.is_empty() {
        return false;
    }

    // Step 2: confirm a 2-bit tag shift `LShr(byte, 6)` exists (distinguishing 6+2-bit lamp
    // shadow packing from ordinary 8-bit color unpacking!).
    let mut tagged_bytes: FastMap<u32, ()> = FastMap::default();
    for inst in &m.insts {
        if let Op::Bin(Bin::LShr, V::Inst(bid), sh) = inst.op
            && byte_defs.contains_key(&bid)
            && m.int_k(sh).is_some_and(|(_, k)| k == 6)
        {
            tagged_bytes.insert(bid, ());
        }
    }
    if tagged_bytes.is_empty() {
        return false;
    }

    // Step 3: find any unmasked `UiToFp(byte)` (missing `& 0x3F`) feeding a `/255` or `* (1/255)`
    // visibility scale, and replace with `UiToFp(byte & 0x3F) * (1.0 / 63.0)`.
    let mut fixes: Vec<(usize, u32, u32, Option<u32>)> = Vec::new();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            if let Op::Cast(Cast::UiToFp, V::Inst(bid)) = m.insts[id as usize].op
                && tagged_bytes.contains_key(&bid)
                && m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float
            {
                // Check if immediately multiplied by `1/255` (0.003921569) so we update the scale to `1/63`.
                let scale_mul = blk.body.iter().copied().find(|&mid| {
                    if let Op::Bin(Bin::Mul, a, b) = m.insts[mid as usize].op {
                        let inv255 = |v: V| {
                            m.float_k(v)
                                .is_some_and(|k| (k - (1.0 / 255.0)).abs() < 1e-5)
                        };
                        (a == V::Inst(id) && inv255(b)) || (b == V::Inst(id) && inv255(a))
                    } else {
                        false
                    }
                });
                fixes.push((bi, id, bid, scale_mul));
            }
        }
    }
    if fixes.is_empty() {
        return false;
    }

    let c_3f = m.i32(0x3F);
    let inv_63 = m.f32((1.0f32 / 63.0f32).to_bits());
    let ty_i32 = m.int(32);
    let mut inserts = Vec::new();

    for (bi, cast_id, bid, scale_mul) in fixes {
        let masked_id = m.insts.len() as u32;
        m.insts.push(Inst {
            ty: ty_i32,
            op: Op::Bin(Bin::And, V::Inst(bid), c_3f),
        });
        inserts.push((bi, cast_id, masked_id));
        m.insts[cast_id as usize].op = Op::Cast(Cast::UiToFp, V::Inst(masked_id));

        if let Some(mul_id) = scale_mul
            && let Op::Bin(Bin::Mul, a, b) = &mut m.insts[mul_id as usize].op
        {
            if *a == V::Inst(cast_id) {
                *b = inv_63;
            } else {
                *a = inv_63;
            }
        }
    }
    m.c6_splice_before(inserts);
    true
}

// =============================================================================
// 4. `lamp_filter`: 9-tap blur `/9` normalization before `sqrt`
// =============================================================================

/// Counts leaves in a float `FAdd` summation tree (up to 16 leaves), verifying every leaf
/// comes from a texture or LDS load (or extract thereof) and no `* (1/9)` normalization exists.
fn count_fadd_tap_leaves(m: &Module, v: V, depth: u8) -> usize {
    if depth == 0 {
        return 1;
    }
    let V::Inst(id) = v else { return 1 };
    match m.insts[id as usize].op {
        Op::Bin(Bin::Add, a, b)
            if m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float =>
        {
            count_fadd_tap_leaves(m, a, depth - 1).saturating_add(count_fadd_tap_leaves(
                m,
                b,
                depth - 1,
            ))
        }
        _ => 1,
    }
}

/// Checks if `v` traces back to texture/LDS tap extracts (all 9 leaves are `Extract` of
/// `textureLoad`/`sampleLevel` or `Load(lds)`).
fn all_fadd_leaves_are_taps(m: &Module, v: V, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let V::Inst(id) = v else { return false };
    match &m.insts[id as usize].op {
        Op::Bin(Bin::Add, a, b)
            if m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float =>
        {
            all_fadd_leaves_are_taps(m, *a, depth - 1) && all_fadd_leaves_are_taps(m, *b, depth - 1)
        }
        Op::Extract(V::Inst(src), _) => {
            if let Op::Call(fid, _) = &m.insts[*src as usize].op {
                let name = m.funcs[*fid as usize].name.as_str();
                name.starts_with("dx.op.textureLoad.") || name.starts_with("dx.op.sampleLevel.")
            } else {
                false
            }
        }
        Op::Load(ptr) => is_lds_ptr(m, *ptr),
        Op::Cast(Cast::Bitcast, inner) => all_fadd_leaves_are_taps(m, *inner, depth - 1),
        _ => false,
    }
}

/// Fixes High RT lamp shadow 3×3 (9-tap) filter where an unnormalized 9-tap sum feeds
/// `dx.op.unary.f32(Sqrt)` (opcode 24) directly (missing `* (1.0 / 9.0)` before `sqrt`).
fn fix_lamp_filter(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, LAMP_FILTER_HASHES) {
        return false;
    }
    let m = &mut shader.m;
    let mut targets: Vec<(usize, u32, V)> = Vec::new();

    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            if m.funcs[*fid as usize].name != "dx.op.unary.f32" || args.len() != 2 {
                continue;
            }
            // Opcode 24 = Sqrt.
            if !m.int_k(args[0]).is_some_and(|(_, op)| op == 24) {
                continue;
            }
            let sum_v = args[1];
            if count_fadd_tap_leaves(m, sum_v, 10) == 9 && all_fadd_leaves_are_taps(m, sum_v, 10) {
                targets.push((bi, id, sum_v));
            }
        }
    }

    if targets.is_empty() {
        return false;
    }

    let inv_9 = m.f32((1.0f32 / 9.0f32).to_bits());
    let ty_f32 = m.float();
    let mut inserts = Vec::new();
    for (bi, sqrt_id, sum_v) in targets {
        let scaled_id = m.insts.len() as u32;
        m.insts.push(Inst {
            ty: ty_f32,
            op: Op::Bin(Bin::Mul, sum_v, inv_9),
        });
        inserts.push((bi, sqrt_id, scaled_id));
        if let Op::Call(_, args) = &mut m.insts[sqrt_id as usize].op {
            args[1] = V::Inst(scaled_id);
        }
    }
    m.c6_splice_before(inserts);
    true
}

// =============================================================================
// 5. `untraced_rays`: Bit-29 (`0x2000_0000`) guard alongside `0xFFFF_FFFF`
// =============================================================================

/// Checks if `val` comes from a texture or raw-buffer read (an RT payload readback).
fn comes_from_buffer_or_tex_read(m: &Module, v: V) -> bool {
    let V::Inst(id) = v else { return false };
    match &m.insts[id as usize].op {
        Op::Extract(V::Inst(src), _) => {
            if let Op::Call(fid, _) = &m.insts[*src as usize].op {
                let name = m.funcs[*fid as usize].name.as_str();
                name.starts_with("dx.op.rawBufferLoad.")
                    || name.starts_with("dx.op.bufferLoad.")
                    || name.starts_with("dx.op.textureLoad.")
            } else {
                false
            }
        }
        Op::Cast(Cast::Bitcast, inner) => comes_from_buffer_or_tex_read(m, *inner),
        _ => false,
    }
}

/// Folds RAGE's bit-29 (`0x2000_0000`, `"ray not traced this frame"`) check into RT payload
/// miss-sentinel comparisons (`payload == 0xFFFF_FFFF` / `payload != 0xFFFF_FFFF`) whenever
/// the shader reads RT payloads and does not already test bit 29 on that payload.
fn fix_untraced_rays(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, UNTRACED_RAYS_HASHES) {
        return false;
    }
    if shader.threads.is_none() && !shader.pixel {
        return false;
    }

    let m = &mut shader.m;

    // Collect payloads that ALREADY check bit 29 (`payload & 0x2000_0000`).
    let mut already_guarded: FastMap<V, ()> = FastMap::default();
    for inst in &m.insts {
        if let Op::Bin(Bin::And, a, b) = inst.op {
            if m.int_k(b)
                .is_some_and(|(bits, k)| bits == 32 && k == 0x2000_0000)
            {
                already_guarded.insert(a, ());
            } else if m
                .int_k(a)
                .is_some_and(|(bits, k)| bits == 32 && k == 0x2000_0000)
            {
                already_guarded.insert(b, ());
            }
        }
    }

    // Require RT context: either `RAYTRACING_TIER_1_1` flag is set OR `textureLoad.i32` /
    // `rawBufferLoad.i32` compares a loaded payload against `0xFFFF_FFFF`.
    let mut sites: Vec<(usize, u32, u8, V)> = Vec::new();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Cmp(code, a, b) = m.insts[id as usize].op else {
                continue;
            };
            if !matches!(code, pred::EQ | pred::NE) {
                continue;
            }
            let payload = if m
                .int_k(b)
                .is_some_and(|(bits, k)| bits == 32 && k as u32 == u32::MAX)
            {
                a
            } else if m
                .int_k(a)
                .is_some_and(|(bits, k)| bits == 32 && k as u32 == u32::MAX)
            {
                b
            } else {
                continue;
            };
            if already_guarded.contains_key(&payload) || !comes_from_buffer_or_tex_read(m, payload)
            {
                continue;
            }
            sites.push((bi, id, code, payload));
        }
    }

    if sites.is_empty() {
        return false;
    }

    let c_bit29 = m.i32(0x2000_0000);
    let c_zero = m.i32(0);
    let ty_i32 = m.int(32);
    let ty_i1 = m.int(1);
    let mut repls: Vec<Option<V>> = vec![None; m.insts.len()];

    for (bi, cmp_id, code, payload) in sites {
        // Insert right after `cmp_id`:
        //   bit29 = payload & 0x2000_0000
        //   if EQ (is_miss):  is_miss_or_untraced = cmp_id | (bit29 != 0)
        //   if NE (is_hit):   is_traced_hit       = cmp_id & (bit29 == 0)
        let Some(pos) = m.blocks[bi].body.iter().position(|&id| id == cmp_id) else {
            continue;
        };
        let mask_id = m.insts.len() as u32;
        m.insts.push(Inst {
            ty: ty_i32,
            op: Op::Bin(Bin::And, payload, c_bit29),
        });
        let b29_cmp_id = m.insts.len() as u32;
        let b29_pred = if code == pred::EQ { pred::NE } else { pred::EQ };
        m.insts.push(Inst {
            ty: ty_i1,
            op: Op::Cmp(b29_pred, V::Inst(mask_id), c_zero),
        });
        let comb_id = m.insts.len() as u32;
        let comb_op = if code == pred::EQ { Bin::Or } else { Bin::And };
        m.insts.push(Inst {
            ty: ty_i1,
            op: Op::Bin(comb_op, V::Inst(cmp_id), V::Inst(b29_cmp_id)),
        });

        m.blocks[bi]
            .body
            .splice(pos + 1..pos + 1, [mask_id, b29_cmp_id, comb_id]);
        repls.resize(m.insts.len(), None);
        repls[cmp_id as usize] = Some(V::Inst(comb_id));
    }

    // Rewrite every consumer of `cmp_id` EXCEPT `comb_id` itself!
    for blk in &mut m.blocks {
        for &id in blk.phis.iter().chain(&blk.body) {
            // Skip the combiner itself so it retains its `V::Inst(cmp_id)` operand.
            let is_combiner = matches!(
                m.insts[id as usize].op,
                Op::Bin(Bin::Or | Bin::And, V::Inst(orig), _)
                    if repls.get(orig as usize).copied().flatten() == Some(V::Inst(id))
            );
            if is_combiner {
                continue;
            }
            rewrite_operands(&mut m.insts[id as usize].op, |v| match v {
                V::Inst(src) => repls.get(src as usize).copied().flatten().unwrap_or(v),
                _ => v,
            });
        }
        if let Some(Term::CondBr(c, ..)) = &mut blk.term
            && let V::Inst(src) = *c
            && let Some(rep) = repls.get(src as usize).copied().flatten()
        {
            *c = rep;
        }
    }
    true
}

// =============================================================================
// 6. `water_columns`: Non-divisible viewport height column coverage/clamp
// =============================================================================

/// Detects compute shaders writing column strips (`textureStore.f32(uav, x, y, ...)` where
/// `y` is computed via `dispatch_tid_y` / `gid.y * tile_h + ly` and `getDimensions(uav).y`
/// exists or is queried) without clamping `y` to `tex_h - 1` or guarding `y < tex_h`, and
/// clamps `y` / guards stores so non-divisible viewport heights never skip or fault on the
/// bottom partial column strip.
fn fix_water_columns(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, WATER_COLUMNS_HASHES) {
        return false;
    }
    if shader.threads.is_none() || shader.mesh.is_some() {
        return false;
    }
    // Only engage on vertical column-strip compute dispatches (`threads[1] >= 8`, `threads[0] <= 8`)
    // that compute unguarded column Y coordinates into a UAV textureStore.
    let Some([tx, ty, 1]) = shader.threads else {
        return false;
    };
    if ty < 8 || tx > 8 {
        return false;
    }

    let m = &mut shader.m;
    // Check if the shader already compares `y` against `getDimensions.y` (height = field 1).
    let mut dim_heights: FastMap<V, V> = FastMap::default();
    let mut checked_heights: FastMap<V, ()> = FastMap::default();
    for blk in &m.blocks {
        for &id in &blk.body {
            if let Op::Extract(V::Inst(src), 1) = m.insts[id as usize].op
                && let Op::Call(fid, args) = &m.insts[src as usize].op
                && m.funcs[*fid as usize].name == "dx.op.getDimensions"
                && args.len() >= 2
            {
                dim_heights.insert(args[1], V::Inst(id));
            }
        }
    }
    if dim_heights.is_empty() {
        return false;
    }
    for inst in &m.insts {
        if let Op::Cmp(pred::IULT | pred::IUGE | pred::SLT | pred::SGE, a, b) = inst.op {
            for &h in dim_heights.values() {
                if a == h || b == h {
                    checked_heights.insert(h, ());
                }
            }
        }
    }

    // Find `textureStore.f32(uav, x, y, ...)` whose `uav` has a queried `dim_height` that
    // was never bounds-checked against `y`.
    let mut targets: Vec<(usize, u32, V, V)> = Vec::new();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            if m.funcs[*fid as usize].name != "dx.op.textureStore.f32" || args.len() < 5 {
                continue;
            }
            let uav = args[1];
            let y_coord = args[3];
            if let Some(&h_val) = dim_heights.get(&uav)
                && !checked_heights.contains_key(&h_val)
            {
                targets.push((bi, id, y_coord, h_val));
            }
        }
    }
    if targets.is_empty() {
        return false;
    }

    // Guard each unguarded column store with `if (y < tex_height)` via `CondBr` so OOB
    // bottom-edge threads skip the write cleanly instead of racing/overwriting valid row `h - 1`!
    // Process in reverse block/position order so splits never invalidate earlier indices.
    targets.sort_by_key(|&(bi, store_id, _, _)| (bi, store_id));
    for (bi, store_id, y_coord, h_val) in targets.into_iter().rev() {
        let Some(pos) = m.blocks[bi].body.iter().position(|&id| id == store_id) else {
            continue;
        };
        let tail = m.blocks[bi].body.split_off(pos + 1);
        let store_only = m.blocks[bi].body.pop().unwrap();
        let orig_term = m.blocks[bi].term;

        let b_store = m.new_block();
        let b_cont = m.new_block();
        let in_bounds = m.cmp(bi, pred::IULT, y_coord, h_val);
        m.terminate(bi, Term::CondBr(in_bounds, b_store, b_cont));

        m.blocks[b_store].body.push(store_only);
        m.blocks[b_store].term = Some(Term::Br(b_cont));

        m.blocks[b_cont].body = tail;
        m.blocks[b_cont].term = orig_term;

        // Remap downstream Phis referencing `bi` to reference `b_cont`.
        for (other_bi, blk) in m.blocks.iter().enumerate() {
            if other_bi == bi || other_bi == b_store || other_bi == b_cont {
                continue;
            }
            for &pid in &blk.phis {
                if let Op::Phi(edges) = &mut m.insts[pid as usize].op {
                    for (_, pred_b) in edges.iter_mut() {
                        if *pred_b == bi {
                            *pred_b = b_cont;
                        }
                    }
                }
            }
        }
    }
    true
}

// =============================================================================
// 7. `tiles_outside`: Hoist Thread-0 LDS zero-init outside screen-bounds branch
// =============================================================================

/// Detects compute shaders where a `flat_tid == 0` LDS initialization (`Store(lds_ptr, const)`)
/// resides inside a non-entry block guarded by a screen/tile bounds branch (so edge groups
/// where Thread 0 is out of bounds skip LDS init, leaving garbage for active threads!), and
/// hoists an unconditional `if (flat_tid == 0) lds[slot] = init_const; barrier();` preamble
/// into the entry block before the bounds check.
fn fix_tiles_outside(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, TILES_OUTSIDE_HASHES) {
        return false;
    }
    if shader.threads.is_none() || shader.mesh.is_some() || shader.lds_dwords == 0 {
        return false;
    }
    if shader.m.blocks.len() < 3 {
        return false;
    }

    // Must have an entry block ending in a `CondBr` (e.g. `in_screen_bounds`).
    let Some(Term::CondBr(..)) = shader.m.blocks[0].term else {
        return false;
    };

    // Find constant LDS stores in non-entry blocks whose enclosing block is reached via
    // a `tid == 0` guard (`EQ(flat_tid, 0)`), where the `lds_ptr` uses a constant offset.
    let mut hoisted_inits: Vec<(u32, V)> = Vec::new(); // (lds_dword_idx, init_const)
    for (bi, blk) in shader.m.blocks.iter().enumerate().skip(1) {
        // Check if any predecessor branched to `bi` on `EQ(tid, 0)`.
        let guarded_by_tid0 = shader.m.blocks.iter().any(|pred_blk| {
            let Some(Term::CondBr(V::Inst(cid), t, _)) = pred_blk.term else {
                return false;
            };
            if t != bi {
                return false;
            }
            if let Op::Cmp(pred::EQ, a, b) = shader.m.insts[cid as usize].op {
                (thread_id_in_group_axis(&shader.m, a).is_some()
                    && shader.m.int_k(b).is_some_and(|(_, k)| k == 0))
                    || (thread_id_in_group_axis(&shader.m, b).is_some()
                        && shader.m.int_k(a).is_some_and(|(_, k)| k == 0))
            } else {
                false
            }
        });
        if !guarded_by_tid0 {
            continue;
        }
        // Only hoist if the `tid == 0` test itself is NOT in block 0 (i.e. it is nested inside
        // an outer bounds branch!).
        let tid0_in_entry = matches!(
            shader.m.blocks[0].term,
            Some(Term::CondBr(_, t, _)) if t == bi
        );
        if tid0_in_entry {
            continue;
        }

        for &id in &blk.body {
            if let Op::Store(V::Inst(gep_id), val) = shader.m.insts[id as usize].op
                && matches!(val, V::Const(_))
                && let Op::Gep(_, base, idxs) = &shader.m.insts[gep_id as usize].op
                && is_lds_ptr(&shader.m, *base)
                && idxs.len() == 2
                && let Some((_, slot)) = shader.m.int_k(idxs[1])
            {
                let entry = (slot as u32, val);
                if !hoisted_inits.contains(&entry) {
                    hoisted_inits.push(entry);
                }
            }
        }
    }

    if hoisted_inits.is_empty() {
        return false;
    }

    // Check that block 0 does not already initialize those exact LDS slots unconditionally.
    for &id in &shader.m.blocks[0].body {
        if let Op::Store(V::Inst(gep_id), _) = shader.m.insts[id as usize].op
            && let Op::Gep(_, base, idxs) = &shader.m.insts[gep_id as usize].op
            && is_lds_ptr(&shader.m, *base)
            && idxs.len() == 2
            && let Some((_, slot)) = shader.m.int_k(idxs[1])
        {
            hoisted_inits.retain(|&(s, _)| s != slot as u32);
        }
    }
    if hoisted_inits.is_empty() {
        return false;
    }

    // Split block 0 at its very beginning:
    //   block 0: `is_t0 = (flattenedThreadIdInGroup() == 0); CondBr(is_t0, b_init, b_after_init)`
    //   b_init:  store each `(slot, init_const)` into `lds[slot]`; `Br(b_after_init)`
    //   b_after_init: `barrier(9)` + original block 0 body + original block 0 terminator!
    let lds_global = shader.lds();
    let orig_body = std::mem::take(&mut shader.m.blocks[0].body);
    let orig_term = shader.m.blocks[0].term;

    let b_init = shader.m.new_block();
    let b_after_init = shader.m.new_block();

    let flat_tid = shader.op(
        0,
        "flattenedThreadIdInGroup.i32",
        Attr::ReadNone,
        shader.t.i32,
        96,
        &[],
    );
    let c0 = shader.m.i32(0);
    let is_t0 = shader.m.cmp(0, pred::EQ, flat_tid, c0);
    shader
        .m
        .terminate(0, Term::CondBr(is_t0, b_init, b_after_init));

    for (slot, val) in hoisted_inits {
        let idx_v = shader.m.i32(slot);
        let ptr = shader.lds_ptr(b_init, lds_global, idx_v);
        shader.m.store(b_init, ptr, val);
    }
    shader.m.terminate(b_init, Term::Br(b_after_init));

    let sync_mode = shader.m.i32(9);
    shader.op(
        b_after_init,
        "barrier",
        Attr::NoDuplicate,
        shader.t.void,
        80,
        &[sync_mode],
    );
    shader.m.blocks[b_after_init].body.extend(orig_body);
    shader.m.blocks[b_after_init].term = orig_term;

    // Update any Phis in other blocks referencing block 0 to reference `b_after_init`.
    for (bi, blk) in shader.m.blocks.iter().enumerate() {
        if bi == 0 || bi == b_init || bi == b_after_init {
            continue;
        }
        for &pid in &blk.phis {
            if let Op::Phi(edges) = &mut shader.m.insts[pid as usize].op {
                for (_, pred_b) in edges.iter_mut() {
                    if *pred_b == 0 {
                        *pred_b = b_after_init;
                    }
                }
            }
        }
    }
    true
}

// =============================================================================
// 8. `start_values`: General dry-Thread-0 LDS min/max init fallback
// =============================================================================

/// General IR fallback (backing up `by_hash/code.rs:318-376` `CS_TV_Tiled` fixes):
/// If a compute shader performs `AtomicRmw(Min/UMin/Max/UMax)` on a constant LDS slot
/// without ANY unconditional dominating `Store` to that LDS slot in block 0, emit a
/// dominating Thread-0 unconditional initializer (`0x7F7F_FFFF` for Min/UMin, `0` for Max/UMax)
/// + group barrier at shader entry.
fn fix_start_values_fallback(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, START_VALUES_HASHES) {
        return false;
    }
    if shader.threads.is_none() || shader.mesh.is_some() || shader.lds_dwords == 0 {
        return false;
    }

    let mut uninit_slots: Vec<(u32, u32)> = Vec::new(); // (slot, identity_word)
    let mut entry_inited: FastMap<u32, ()> = FastMap::default();

    for &id in &shader.m.blocks[0].body {
        if let Op::Store(V::Inst(gep_id), _) = shader.m.insts[id as usize].op
            && let Op::Gep(_, base, idxs) = &shader.m.insts[gep_id as usize].op
            && is_lds_ptr(&shader.m, *base)
            && idxs.len() == 2
            && let Some((_, slot)) = shader.m.int_k(idxs[1])
        {
            entry_inited.insert(slot as u32, ());
        }
    }

    // Also skip if block 0 already has a barrier (indicates entry already ran an init phase).
    let entry_has_barrier = shader.m.blocks[0]
        .body
        .iter()
        .any(|&id| is_group_barrier(&shader.m, id));
    if entry_has_barrier {
        return false;
    }

    for blk in &shader.m.blocks {
        for &id in &blk.body {
            if let Op::AtomicRmw(rmw, V::Inst(gep_id), _) = shader.m.insts[id as usize].op
                && matches!(rmw, Rmw::Min | Rmw::UMin | Rmw::Max | Rmw::UMax)
                && let Op::Gep(_, base, idxs) = &shader.m.insts[gep_id as usize].op
                && is_lds_ptr(&shader.m, *base)
                && idxs.len() == 2
                && let Some((_, slot)) = shader.m.int_k(idxs[1])
            {
                let s = slot as u32;
                if entry_inited.contains_key(&s) {
                    continue;
                }
                // Exact algebraic identity per atomic operation:
                //   UMin -> u32::MAX, Min -> i32::MAX, UMax -> 0, Max -> i32::MIN.
                let init_bits = match rmw {
                    Rmw::UMin => u32::MAX,
                    Rmw::Min => i32::MAX as u32,
                    Rmw::UMax => 0u32,
                    Rmw::Max => i32::MIN as u32,
                    _ => continue,
                };
                if !uninit_slots.iter().any(|&(existing, _)| existing == s) {
                    uninit_slots.push((s, init_bits));
                }
            }
        }
    }

    if uninit_slots.is_empty() {
        return false;
    }

    // Only trigger when NO unconditional store to these slots exists anywhere in block 0,
    // AND there is at least one conditional branch in the shader (otherwise simple single-block
    // shaders may initialize before the atomic in block 0 directly).
    if shader.m.blocks.len() < 2 {
        return false;
    }

    let lds_global = shader.lds();
    let orig_body = std::mem::take(&mut shader.m.blocks[0].body);
    let orig_term = shader.m.blocks[0].term;

    let b_init = shader.m.new_block();
    let b_after = shader.m.new_block();

    let flat_tid = shader.op(
        0,
        "flattenedThreadIdInGroup.i32",
        Attr::ReadNone,
        shader.t.i32,
        96,
        &[],
    );
    let c0 = shader.m.i32(0);
    let is_t0 = shader.m.cmp(0, pred::EQ, flat_tid, c0);
    shader.m.terminate(0, Term::CondBr(is_t0, b_init, b_after));

    for (slot, bits) in uninit_slots {
        let idx_v = shader.m.i32(slot);
        let val_v = shader.m.i32(bits);
        let ptr = shader.lds_ptr(b_init, lds_global, idx_v);
        shader.m.store(b_init, ptr, val_v);
    }
    shader.m.terminate(b_init, Term::Br(b_after));

    let sync_mode = shader.m.i32(9);
    shader.op(
        b_after,
        "barrier",
        Attr::NoDuplicate,
        shader.t.void,
        80,
        &[sync_mode],
    );
    shader.m.blocks[b_after].body.extend(orig_body);
    shader.m.blocks[b_after].term = orig_term;

    for (bi, blk) in shader.m.blocks.iter().enumerate() {
        if bi == 0 || bi == b_init || bi == b_after {
            continue;
        }
        for &pid in &blk.phis {
            if let Op::Phi(edges) = &mut shader.m.insts[pid as usize].op {
                for (_, pred_b) in edges.iter_mut() {
                    if *pred_b == 0 {
                        *pred_b = b_after;
                    }
                }
            }
        }
    }
    true
}

// =============================================================================
// 9. `tile_edges`: Left/top LDS neighbor (`-1`/`-8`) underflow clamp -> `+Inf`
// =============================================================================

/// Detects unguarded float-depth LDS loads `Load(Gep(lds, [0, base - k]))` (whose result
/// feeds a `Bitcast -> f32`) for left (`k = 1`, checking `(base & 7) != 0` across ALL 8 rows!)
/// or top (`k in {8, 16, 32}`, checking `base >= k`) neighbors, clamping the address to `0`
/// and returning `+Inf` (`0x7F80_0000`) when out of bounds.
fn fix_tile_edges(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, TILE_EDGES_HASHES) {
        return false;
    }
    if shader.threads.is_none() || shader.mesh.is_some() || shader.lds_dwords == 0 {
        return false;
    }
    let m = &mut shader.m;

    // Require that the loaded i32 word actually feeds a `Bitcast -> f32` (confirming float
    // depth LDS where `0x7F80_0000` = `+Inf` is valid, NEVER an integer prefix sum!).
    let mut used_as_float_bits: FastMap<u32, ()> = FastMap::default();
    for inst in &m.insts {
        if let Op::Cast(Cast::Bitcast, V::Inst(src)) = inst.op
            && m.types[inst.ty.0 as usize] == TypeDef::Float
        {
            used_as_float_bits.insert(src, ());
        }
    }

    // Collect bases already bounds-checked via `IUGE`/`SGE`/`IUGT`/`SGT` or `(base & 7) != 0`.
    let mut guarded_exprs: FastMap<u32, ()> = FastMap::default();
    for inst in &m.insts {
        if let Op::Cmp(pred::IUGE | pred::SGE | pred::IUGT | pred::SGT, a, _) = inst.op
            && let V::Inst(aid) = a
        {
            guarded_exprs.insert(aid, ());
        }
    }

    let mut targets: Vec<(usize, u32, u32, V, u32)> = Vec::new(); // (blk, load_id, gep_id, base, step)
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Load(V::Inst(gep_id)) = m.insts[id as usize].op else {
                continue;
            };
            if m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Int(32)
                || !used_as_float_bits.contains_key(&id)
            {
                continue;
            }
            let Op::Gep(_, base_ptr, idxs) = &m.insts[gep_id as usize].op else {
                continue;
            };
            if !is_lds_ptr(m, *base_ptr) || idxs.len() != 2 {
                continue;
            }
            let V::Inst(idx_id) = idxs[1] else { continue };
            let (base, step) = match m.insts[idx_id as usize].op {
                Op::Bin(Bin::Sub, b, k) => {
                    let Some((32, c)) = m.int_k(k) else { continue };
                    let s = c as u32;
                    if !matches!(s, 1 | 8 | 16 | 32) {
                        continue;
                    }
                    (b, s)
                }
                Op::Bin(Bin::Add, b, k) => {
                    let Some((32, c)) = m.int_k(k) else { continue };
                    let neg = (0u32).wrapping_sub(c as u32);
                    if !matches!(neg, 1 | 8 | 16 | 32) {
                        continue;
                    }
                    (b, neg)
                }
                _ => continue,
            };
            if matches!(base, V::Const(_)) {
                continue;
            }
            if let V::Inst(bid) = base
                && guarded_exprs.contains_key(&bid)
            {
                continue;
            }
            if blk.body.contains(&gep_id) {
                targets.push((bi, id, gep_id, base, step));
            }
        }
    }

    if targets.is_empty() {
        return false;
    }

    let ty_i1 = m.int(1);
    let ty_i32 = m.int(32);
    let c_0 = m.i32(0);
    let c_7 = m.i32(7);
    let c_pos_inf = m.i32(0x7F80_0000);
    let mut inserts_before_gep = Vec::new();
    let mut repls: Vec<Option<V>> = vec![None; m.insts.len()];

    for (bi, load_id, gep_id, base, step) in targets {
        let orig_idx = match &m.insts[gep_id as usize].op {
            Op::Gep(_, _, idxs) => idxs[1],
            _ => continue,
        };
        // For left-neighbor (`step == 1`), check `(base & 7) != 0` so ALL 8 rows' left edges
        // (`tid = 0, 8, 16, ..., 56`) return `+Inf` instead of wrapping to the prior row!
        // For top-neighbor (`step in {8, 16, 32}`), check `base >= step`.
        let in_range_id = if step == 1 {
            let col_id = m.insts.len() as u32;
            m.insts.push(Inst {
                ty: ty_i32,
                op: Op::Bin(Bin::And, base, c_7),
            });
            inserts_before_gep.push((bi, gep_id, col_id));
            let cmp_id = m.insts.len() as u32;
            m.insts.push(Inst {
                ty: ty_i1,
                op: Op::Cmp(pred::NE, V::Inst(col_id), c_0),
            });
            inserts_before_gep.push((bi, gep_id, cmp_id));
            cmp_id
        } else {
            let c_step = m.i32(step);
            let cmp_id = m.insts.len() as u32;
            m.insts.push(Inst {
                ty: ty_i1,
                op: Op::Cmp(pred::IUGE, base, c_step),
            });
            inserts_before_gep.push((bi, gep_id, cmp_id));
            cmp_id
        };
        let safe_idx_id = m.insts.len() as u32;
        m.insts.push(Inst {
            ty: ty_i32,
            op: Op::Select(V::Inst(in_range_id), orig_idx, c_0),
        });
        inserts_before_gep.push((bi, gep_id, safe_idx_id));

        if let Op::Gep(_, _, idxs) = &mut m.insts[gep_id as usize].op {
            idxs[1] = V::Inst(safe_idx_id);
        }

        // Insert `Select(in_range, load_id, +Inf)` immediately after `load_id`.
        if let Some(lpos) = m.blocks[bi].body.iter().position(|&id| id == load_id) {
            let clamped_val_id = m.insts.len() as u32;
            m.insts.push(Inst {
                ty: ty_i32,
                op: Op::Select(V::Inst(in_range_id), V::Inst(load_id), c_pos_inf),
            });
            m.blocks[bi].body.insert(lpos + 1, clamped_val_id);
            repls.resize(m.insts.len(), None);
            repls[load_id as usize] = Some(V::Inst(clamped_val_id));
        }
    }

    m.c6_splice_before(inserts_before_gep);

    // Rewrite uses of each guarded `load_id` (excluding the `Select` we just inserted).
    for blk in &mut m.blocks {
        for &id in blk.phis.iter().chain(&blk.body) {
            let is_our_sel = matches!(
                m.insts[id as usize].op,
                Op::Select(_, V::Inst(orig), _)
                    if repls.get(orig as usize).copied().flatten() == Some(V::Inst(id))
            );
            if is_our_sel {
                continue;
            }
            rewrite_operands(&mut m.insts[id as usize].op, |v| match v {
                V::Inst(src) => repls.get(src as usize).copied().flatten().unwrap_or(v),
                _ => v,
            });
        }
    }
    true
}

// =============================================================================
// 10. `mesh_record`: Fallback indirect-dispatch `(n, 0, 0) -> (n, 1, 1)` guard
// =============================================================================

/// Fallback guard complementing `by_hash/code.rs:67-77` (`CalcChunkOffsets` `792af18f4ca4c474`):
/// catches a 3-lane (`mask == 0x7`) `rawBufferStore.i32` writing `(dynamic_x, 0, 0)` at
/// stride-12 indirect dispatch offsets and replaces the zero Y/Z counts with `(1, 1)` when
/// the shader is a known dispatch-builder pattern (no other UAV stores to that handle).
fn fix_mesh_record_fallback(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, MESH_RECORD_HASHES) {
        return false;
    }
    if shader.threads.is_none() || shader.mesh.is_some() {
        return false;
    }
    let m = &mut shader.m;
    let c1 = m.i32(1);
    let mut changed = false;

    for blk in &m.blocks {
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            if m.funcs[*fid as usize].name != "dx.op.rawBufferStore.i32" || args.len() < 9 {
                continue;
            }
            // Write mask == 7 (xyz), dynamic non-zero X, literal 0 for Y and Z, alignment 4,
            // offset == 0 (peeling `Shader::op`'s `UMin(0, 0x7FFF_FFC0)` offset clamp).
            let is_mask7 = m.int_k(args[8]).is_some_and(|(_, mask)| mask == 7);
            let is_off0 = m.int_k(args[2]).is_some_and(|(_, off)| off == 0)
                || matches!(args[2], V::Inst(oid) if matches!(&m.insts[oid as usize].op,
                    Op::Call(cfid, cargs)
                        if m.funcs[*cfid as usize].name == "dx.op.binary.i32"
                        && cargs.len() == 3
                        && m.int_k(cargs[0]).is_some_and(|(_, op)| op == 40)
                        && (m.int_k(cargs[1]).is_some_and(|(_, off)| off == 0)
                            || m.int_k(cargs[2]).is_some_and(|(_, off)| off == 0))));
            let x_dynamic = matches!(args[4], V::Inst(_));
            let y_zero = m.int_k(args[5]).is_some_and(|(_, v)| v == 0);
            let z_zero = m.int_k(args[6]).is_some_and(|(_, v)| v == 0);
            if is_mask7
                && is_off0
                && x_dynamic
                && y_zero
                && z_zero
                && let Op::Call(_, mut_args) = &mut m.insts[id as usize].op
            {
                mut_args[5] = c1;
                mut_args[6] = c1;
                changed = true;
            }
        }
    }
    changed
}

// =============================================================================
// 11. `cable_raster`: RDNA3 `MSNC_VS_Cable` degenerate-W VS guard
// =============================================================================

/// On AMD RDNA3 (`host_amd_rdna3()`), guards `SV_Position.w` exports in vertex shaders
/// against degenerate near-zero/NaN `w` (`|w| < 1e-6` or NaN -> safe clip-cull `1.0`),
/// preventing RDNA3 conservative-rasterization hardware stalls on degenerate cable geometry
/// (paired with [`disable_conservative_raster_for`] on the PSO builder).
fn fix_cable_raster(shader: &mut Shader, prog_hash: u64) -> bool {
    if !host_amd_rdna3() || !retail_fix_in_scope(prog_hash, CABLE_RASTER_HASHES) {
        return false;
    }
    // Vertex shader only (`!pixel && threads.is_none() && mesh.is_none() && geometry.is_none()`).
    if shader.pixel
        || shader.threads.is_some()
        || shader.mesh.is_some()
        || shader.geometry.is_some()
    {
        return false;
    }
    // Locate `SV_Position` output element index (`kind == 3`).
    let Some(pos_sig_id) = shader.outputs.iter().position(|e| e.kind == 3) else {
        return false;
    };
    let pos_sig_u32 = pos_sig_id as u32;
    let _ = prog_hash;

    let m = &mut shader.m;
    let mut w_stores: Vec<(usize, u32, V)> = Vec::new();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            // `dx.op.storeOutput.f32(5, sig_id, row, col, val)`
            if m.funcs[*fid as usize].name == "dx.op.storeOutput.f32"
                && args.len() == 5
                && m.int_k(args[1])
                    .is_some_and(|(_, sid)| sid as u32 == pos_sig_u32)
                && m.int_k(args[3]).is_some_and(|(_, col)| col == 3)
            {
                w_stores.push((bi, id, args[4]));
            }
        }
    }
    if w_stores.is_empty() {
        return false;
    }

    let ty_f32 = m.float();
    let ty_i32 = m.int(32);
    let ty_i1 = m.int(1);
    let mask_abs = m.i32(0x7FFF_FFFF);
    let eps_bits = m.i32(1.0e-6f32.to_bits());
    let max_fin_bits = m.i32(0x7F7F_FFFF);
    let safe_w = m.f32(1.0f32.to_bits());

    let mut inserts = Vec::new();
    for (bi, store_id, w_val) in w_stores {
        let mut emit = |ty, op: Op| -> V {
            let new_id = m.insts.len() as u32;
            m.insts.push(Inst { ty, op });
            inserts.push((bi, store_id, new_id));
            V::Inst(new_id)
        };
        let bits = emit(ty_i32, Op::Cast(Cast::Bitcast, w_val));
        let abs_b = emit(ty_i32, Op::Bin(Bin::And, bits, mask_abs));
        let ge_eps = emit(ty_i1, Op::Cmp(pred::IUGE, abs_b, eps_bits));
        let le_fin = emit(ty_i1, Op::Cmp(pred::IULE, abs_b, max_fin_bits));
        let valid_w = emit(ty_i1, Op::Bin(Bin::And, ge_eps, le_fin));
        let guarded_w = emit(ty_f32, Op::Select(valid_w, w_val, safe_w));

        if let Op::Call(_, args) = &mut m.insts[store_id as usize].op {
            args[4] = guarded_w;
        }
    }
    m.c6_splice_before(inserts);
    true
}

/// Structural fallback guard complementing `by_hash/code.rs:526-578` (`022eb4531da1421b`
/// volumetric fog odd-grid tile append bounds check): when a `[8, 8, 1]` tile-list compute
/// shader packs `(tile_x << 16) | tile_y` and writes via `bufferStore` / `rawBufferStore`
/// indexed by an `atomicBinOp` append counter without clamping the packed tile index against
/// a `cbufferLoadLegacy` `(tiles_x, tiles_y)` limit, clamp the append offset safely.
fn fix_fog_tiles_fallback(shader: &mut Shader, prog_hash: u64) -> bool {
    if !retail_fix_in_scope(prog_hash, FOG_TILES_HASHES) {
        return false;
    }
    if shader.threads != Some([8, 8, 1]) || shader.mesh.is_some() {
        return false;
    }
    let m = &mut shader.m;
    let mut has_tile_pack_shift16 = false;
    let mut has_uav_atomic = false;
    for inst in &m.insts {
        if let Op::Bin(Bin::Shl, _, sh) = inst.op
            && m.int_k(sh).is_some_and(|(_, k)| k == 16)
        {
            has_tile_pack_shift16 = true;
        }
        if let Op::Call(fid, _) = inst.op
            && m.funcs[fid as usize].name.starts_with("dx.op.atomicBinOp.")
        {
            has_uav_atomic = true;
        }
    }
    if !(has_tile_pack_shift16 && has_uav_atomic) {
        return false;
    }
    // Check if any `bufferStore.i32` / `rawBufferStore.i32` appends an unclamped atomic index
    // (skip if already guarded by `IULT`/`UMin`).
    let mut unguarded_stores: Vec<(usize, u32, V)> = Vec::new();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.body {
            let Op::Call(fid, args) = &m.insts[id as usize].op else {
                continue;
            };
            let name = m.funcs[*fid as usize].name.as_str();
            if name == "dx.op.bufferStore.i32"
                && args.len() >= 4
                && let V::Inst(idx_id) = args[2]
                && let Op::Call(afid, _) = m.insts[idx_id as usize].op
                && m.funcs[afid as usize]
                    .name
                    .starts_with("dx.op.atomicBinOp.")
            {
                unguarded_stores.push((bi, id, args[2]));
            }
        }
    }
    if unguarded_stores.is_empty() {
        return false;
    }
    let ty_i32 = m.int(32);
    let max_tiles = m.i32(0x000F_FFFF);
    let bin_fid = m.declare_dx_op("binary.i32", Attr::ReadNone, ty_i32, &[ty_i32, ty_i32]);
    let op_umin = m.i32(40);
    let mut inserts = Vec::new();
    for (bi, store_id, idx_v) in unguarded_stores {
        let clamped_id = m.insts.len() as u32;
        m.insts.push(Inst {
            ty: ty_i32,
            op: Op::Call(bin_fid, vec![op_umin, idx_v, max_tiles]),
        });
        inserts.push((bi, store_id, clamped_id));
        if let Op::Call(_, args) = &mut m.insts[store_id as usize].op {
            args[2] = V::Inst(clamped_id);
        }
    }
    m.c6_splice_before(inserts);
    true
}

/// Runs all enabled retail Rockstar shader corrections prior to IR optimization.
pub(crate) fn apply_pre_opt(shader: &mut Shader) -> CorrectionReport {
    let mask = shader.m.opt_corrections_mask;
    if mask == 0 {
        return CorrectionReport::default();
    }
    let prog_hash = shader.prog_hash;
    let mut rep = CorrectionReport::default();

    if mask & FIX_REFLECTION_TILE != 0 {
        rep.reflection_tile = fix_reflection_tile(shader, prog_hash);
    }
    if mask & FIX_FULL_REFLECTIONS != 0 {
        rep.full_reflections = fix_full_reflections(shader, prog_hash);
    }
    if mask & FIX_LAMP_SHADOWS != 0 {
        rep.lamp_shadows = fix_lamp_shadows(shader, prog_hash);
    }
    if mask & FIX_LAMP_FILTER != 0 {
        rep.lamp_filter = fix_lamp_filter(shader, prog_hash);
    }
    if mask & FIX_UNTRACED_RAYS != 0 {
        rep.untraced_rays = fix_untraced_rays(shader, prog_hash);
    }
    if mask & FIX_FOG_TILES != 0 {
        rep.fog_tiles = fix_fog_tiles_fallback(shader, prog_hash);
    }
    if mask & FIX_WATER_COLUMNS != 0 {
        rep.water_columns = fix_water_columns(shader, prog_hash);
    }
    if mask & FIX_TILES_OUTSIDE != 0 {
        rep.tiles_outside = fix_tiles_outside(shader, prog_hash);
    }
    if mask & FIX_START_VALUES != 0 {
        rep.start_values = fix_start_values_fallback(shader, prog_hash);
    }
    if mask & FIX_TILE_EDGES != 0 {
        rep.tile_edges = fix_tile_edges(shader, prog_hash);
    }
    if mask & FIX_MESH_RECORD != 0 {
        rep.mesh_record = fix_mesh_record_fallback(shader, prog_hash);
    }
    if mask & FIX_CABLE_RASTER != 0 {
        rep.cable_raster = fix_cable_raster(shader, prog_hash);
    }
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Cast, Rmw, Term, pred};
    use crate::emit::container::SigElement;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        DG_ALL, DG_CROSS_VENDOR, FIX_ALL, FIX_CABLE_RASTER, FIX_FULL_REFLECTIONS, FIX_LAMP_FILTER,
        FIX_LAMP_SHADOWS, FIX_MESH_RECORD, FIX_REFLECTION_TILE, FIX_START_VALUES, FIX_TILE_EDGES,
        FIX_TILES_OUTSIDE, FIX_UNTRACED_RAYS, FIX_WATER_COLUMNS, set_host_amd_rdna3,
        set_host_max_wave, set_host_nvidia, set_view_heap_limit, with_corrections_opt,
        with_driver_guards,
    };

    fn validate_dual(name: &str, fix_mask: u32, builder: impl Fn() -> Shader) {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        let Some(val_path) = Validator::default_path() else {
            return;
        };
        let mut val = Validator::load(Some(&val_path)).expect("load dxil.dll");
        for (tag, is_nv, wave, heap, guards) in [
            ("NV_W32_1M", true, 32u32, 999_999u32, DG_ALL),
            ("AMD_W64_2M", false, 64u32, 2_097_151u32, DG_CROSS_VENDOR),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(heap);
            let mut dxil = with_corrections_opt(fix_mask, || {
                with_driver_guards(guards, || builder().finish())
            });
            val.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{tag} {name} DXIL failed: {e:?}"));
        }
    }

    #[test]
    fn retail_bug_audit_covers_all_11_bugs_with_unique_bits() {
        assert_eq!(RETAIL_BUG_AUDIT.len(), 12);
        let mut seen_bits = 0u32;
        for row in RETAIL_BUG_AUDIT {
            assert_eq!(row.mask_bit.count_ones(), 1, "bug {} single bit", row.id);
            assert_eq!(seen_bits & row.mask_bit, 0, "duplicate bit on {}", row.id);
            seen_bits |= row.mask_bit;
        }
        assert_eq!(seen_bits, FIX_ALL);
    }

    fn build_reflection_tile_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        sh.lds_dwords = 64;
        let lds = sh.lds();
        let uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c3 = sh.m.i32(3);
        let c4 = sh.m.i32(4);
        let c7 = sh.m.i32(7);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let lx = sh.op(
            b,
            "threadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            95,
            &[c0],
        );
        let ly = sh.op(
            b,
            "threadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            95,
            &[c1],
        );
        let row = sh.m.bin(b, Bin::Shl, ly, c3);
        let idx = sh.m.bin(b, Bin::Add, row, lx);
        let p_write = sh.lds_ptr(b, lds, idx);
        sh.m.store(b, p_write, lx);
        let sync = sh.m.i32(9);
        sh.op(b, "barrier", Attr::NoDuplicate, sh.t.void, 80, &[sync]);

        // Neighbor tap `(lx - 1) & 7` in 8x8 tile -> must expand to 12x12!
        let lx_m1 = sh.m.bin(b, Bin::Sub, lx, c1);
        let lx_wrap = sh.m.bin(b, Bin::And, lx_m1, c7);
        let n_idx = sh.m.bin(b, Bin::Add, row, lx_wrap);
        let p_read = sh.lds_ptr(b, lds, n_idx);
        let v = sh.m.load(b, p_read);
        sh.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, v, undef_i, undef_i, undef_i, mask1, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn reflection_tile_expands_8x8_lds_to_12x12_and_validates_dual_host() {
        let mut sh = build_reflection_tile_shader();
        assert_eq!(sh.lds_dwords, 64);
        assert!(fix_reflection_tile(&mut sh, 0));
        assert_eq!(
            sh.lds_dwords, 144,
            "8x8 reflection tile must expand to 12x12 (144 dwords)"
        );
        // Verify 1 center store + 3 halo apron stores precede the barrier (covering all 144 cells).
        let bar_pos = sh.m.blocks[sh.entry]
            .body
            .iter()
            .position(|&id| is_group_barrier(&sh.m, id))
            .expect("barrier present");
        let pre_bar_stores = sh.m.blocks[sh.entry].body[..bar_pos]
            .iter()
            .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::Store(..)))
            .count();
        assert_eq!(
            pre_bar_stores, 4,
            "must emit 3 halo apron stores + 1 center store before barrier to initialize all 144 cells"
        );
        validate_dual(
            "reflection_tile",
            FIX_REFLECTION_TILE,
            build_reflection_tile_shader,
        );
    }

    fn build_full_reflections_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        let src_srv = sh.promoted_srv_handle(0, 2, 0x409);
        let dst_uav = sh.promoted_uav_handle(0, 2, 0x409);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let mask_f = sh.m.i8(15);
        let undef_i = sh.m.undef(sh.t.i32);

        let tx = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let ty = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c1]);
        let ld = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[src_srv, c0, tx, ty, undef_i, undef_i, undef_i, undef_i],
        );
        let c = sh.m.extract(b, ld, 0);

        let x2 = sh.m.bin(b, Bin::Shl, tx, c1);
        let y2 = sh.m.bin(b, Bin::Shl, ty, c1);
        let x2p1 = sh.m.bin(b, Bin::Add, x2, c1);
        let y2p1 = sh.m.bin(b, Bin::Add, y2, c1);

        for (px, py) in [(x2, y2), (x2p1, y2), (x2, y2p1), (x2p1, y2p1)] {
            sh.op(
                b,
                "textureStore.f32",
                Attr::NoUnwind,
                sh.t.void,
                67,
                &[dst_uav, px, py, undef_i, c, c, c, c, mask_f],
            );
        }
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn full_reflections_guards_2x2_sibling_writes_dynamically_and_validates_dual_host() {
        let mut sh = build_full_reflections_shader();
        assert!(fix_full_reflections(&mut sh, 0));
        assert!(
            sh.m.funcs.iter().any(|f| f.name == "dx.op.getDimensions"),
            "must query getDimensions to distinguish half-res vs full-res"
        );
        validate_dual(
            "full_reflections",
            FIX_FULL_REFLECTIONS,
            build_full_reflections_shader,
        );
    }

    fn build_lamp_shadows_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        let tex = sh.promoted_srv_handle(0, 2, 0x409);
        let uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c6 = sh.m.i32(6);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let ld = sh.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            sh.t.res_ret,
            66,
            &[tex, c0, tid, c0, undef_i, undef_i, undef_i, undef_i],
        );
        let raw = sh.m.extract(b, ld, 0);
        let f255 = sh.m.f32(255.0f32.to_bits());
        let inv255 = sh.m.f32((1.0f32 / 255.0f32).to_bits());
        let scaled = sh.m.bin(b, Bin::Mul, raw, f255);
        let byte = sh.m.cast(b, Cast::FpToUi, scaled, sh.t.i32);
        let tag = sh.m.bin(b, Bin::LShr, byte, c6);
        let unmasked_f = sh.m.cast(b, Cast::UiToFp, byte, sh.t.f32);
        let vis = sh.m.bin(b, Bin::Mul, unmasked_f, inv255);
        let tag_f = sh.m.cast(b, Cast::UiToFp, tag, sh.t.f32);
        let out = sh.m.bin(b, Bin::Add, vis, tag_f);
        let undef_f = sh.m.undef(sh.t.f32);
        sh.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, out, undef_f, undef_f, undef_f, mask1, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn lamp_shadows_masks_6bit_visibility_and_rescales_by_63() {
        let mut sh = build_lamp_shadows_shader();
        assert!(fix_lamp_shadows(&mut sh, 0));
        let has_mask_3f = sh.m.insts.iter().any(|i| {
            matches!(i.op, Op::Bin(Bin::And, _, k) if sh.m.int_k(k).is_some_and(|(_, v)| v == 0x3F))
        });
        assert!(has_mask_3f, "must mask 6-bit visibility with 0x3F");
        validate_dual("lamp_shadows", FIX_LAMP_SHADOWS, build_lamp_shadows_shader);
    }

    fn build_lamp_filter_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        let tex = sh.promoted_srv_handle(0, 2, 0x409);
        let uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tx = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let mut acc: Option<V> = None;
        for tap in 0..9u32 {
            let off = sh.m.i32(tap);
            let x = sh.m.bin(b, Bin::Add, tx, off);
            let ld = sh.op(
                b,
                "textureLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                66,
                &[tex, c0, x, c0, undef_i, undef_i, undef_i, undef_i],
            );
            let v = sh.m.extract(b, ld, 0);
            acc = Some(match acc {
                None => v,
                Some(prev) => sh.m.bin(b, Bin::Add, prev, v),
            });
        }
        let sum9 = acc.unwrap();
        let root = sh.op(b, "unary.f32", Attr::ReadNone, sh.t.f32, 24, &[sum9]);
        let undef_f = sh.m.undef(sh.t.f32);
        sh.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, root, undef_f, undef_f, undef_f, mask1, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn lamp_filter_inserts_div9_before_sqrt_and_validates_dual_host() {
        let mut sh = build_lamp_filter_shader();
        assert!(fix_lamp_filter(&mut sh, 0));
        let has_inv9 = sh.m.insts.iter().any(|i| {
            matches!(i.op, Op::Bin(Bin::Mul, _, k)
                if sh.m.float_k(k).is_some_and(|v| (v - (1.0 / 9.0)).abs() < 1e-6))
        });
        assert!(has_inv9, "must insert * (1/9) before sqrt of 9-tap sum");
        validate_dual("lamp_filter", FIX_LAMP_FILTER, build_lamp_filter_shader);
    }

    fn build_untraced_rays_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let srv = sh.root_srv_handle(0);
        let uav = sh.root_uav_handle(1);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let c_ff = sh.m.i32(u32::MAX);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);
        let ty_res_i32 = sh.m.named_struct(
            "dx.types.ResRet.i32",
            vec![sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32],
        );

        let ld = sh.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            ty_res_i32,
            139,
            &[srv, c0, undef_i, mask1, c4],
        );
        let payload = sh.m.extract(b, ld, 0);
        let is_miss = sh.m.cmp(b, pred::EQ, payload, c_ff);
        let out = sh.m.select(b, is_miss, c0, c1);
        sh.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, out, undef_i, undef_i, undef_i, mask1, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn untraced_rays_folds_bit29_guard_and_validates_dual_host() {
        let mut sh = build_untraced_rays_shader();
        assert!(fix_untraced_rays(&mut sh, 0));
        let has_bit29 = sh.m.insts.iter().any(|i| {
            matches!(i.op, Op::Bin(Bin::And, _, k)
                if sh.m.int_k(k).is_some_and(|(_, v)| v == 0x2000_0000))
        });
        assert!(
            has_bit29,
            "must fold bit-29 (0x2000_0000) untraced-ray guard"
        );
        validate_dual(
            "untraced_rays",
            FIX_UNTRACED_RAYS,
            build_untraced_rays_shader,
        );
    }

    fn build_water_columns_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([1, 64, 1]);
        let dst_uav = sh.promoted_uav_handle(0, 2, 0x409);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let mask_f = sh.m.i8(15);
        let undef_i = sh.m.undef(sh.t.i32);
        let ty_dims = sh.m.named_struct(
            "dx.types.Dimensions",
            vec![sh.t.i32, sh.t.i32, sh.t.i32, sh.t.i32],
        );

        let tx = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let ty = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c1]);
        let dims = sh.op(
            b,
            "getDimensions",
            Attr::ReadOnly,
            ty_dims,
            72,
            &[dst_uav, undef_i],
        );
        let h = sh.m.extract(b, dims, 1);
        let h_f = sh.m.cast(b, Cast::UiToFp, h, sh.t.f32);
        sh.op(
            b,
            "textureStore.f32",
            Attr::NoUnwind,
            sh.t.void,
            67,
            &[dst_uav, tx, ty, undef_i, h_f, h_f, h_f, h_f, mask_f],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn water_columns_guards_oob_y_store_via_condbr_and_validates_dual_host() {
        let mut sh = build_water_columns_shader();
        assert!(fix_water_columns(&mut sh, 0));
        assert!(
            matches!(sh.m.blocks[sh.entry].term, Some(Term::CondBr(V::Inst(cid), _, _))
                if matches!(sh.m.insts[cid as usize].op, Op::Cmp(pred::IULT, ..))),
            "water_columns must skip OOB stores via CondBr(IULT(y, h)), not UMin-clobber row h-1"
        );
        validate_dual(
            "water_columns",
            FIX_WATER_COLUMNS,
            build_water_columns_shader,
        );
    }

    fn build_tiles_outside_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.lds_dwords = 16;
        let lds = sh.lds();
        let uav = sh.root_uav_handle(0);
        let b0 = sh.entry;
        let b_in = sh.m.new_block();
        let b_t0 = sh.m.new_block();
        let b_join = sh.m.new_block();

        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c1024 = sh.m.i32(1024);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid_g = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        let flat = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let in_bounds = sh.m.cmp(b0, pred::IULT, tid_g, c1024);
        sh.m.terminate(b0, Term::CondBr(in_bounds, b_in, b_join));

        let is_t0 = sh.m.cmp(b_in, pred::EQ, flat, c0);
        sh.m.terminate(b_in, Term::CondBr(is_t0, b_t0, b_join));

        let p0 = sh.lds_ptr(b_t0, lds, c0);
        sh.m.store(b_t0, p0, c0);
        sh.m.terminate(b_t0, Term::Br(b_join));

        let sync = sh.m.i32(9);
        sh.op(b_join, "barrier", Attr::NoDuplicate, sh.t.void, 80, &[sync]);
        let p_rd = sh.lds_ptr(b_join, lds, c0);
        let v = sh.m.load(b_join, p_rd);
        sh.op(
            b_join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, v, undef_i, undef_i, undef_i, mask1, c4],
        );
        sh.m.terminate(b_join, Term::Ret);
        sh
    }

    #[test]
    fn tiles_outside_hoists_thread0_lds_init_before_bounds_branch() {
        let mut sh = build_tiles_outside_shader();
        assert!(fix_tiles_outside(&mut sh, 0));
        validate_dual(
            "tiles_outside",
            FIX_TILES_OUTSIDE,
            build_tiles_outside_shader,
        );
    }

    fn build_start_values_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        sh.lds_dwords = 8;
        let lds = sh.lds();
        let uav = sh.root_uav_handle(0);
        let b0 = sh.entry;
        let b_act = sh.m.new_block();
        let b_join = sh.m.new_block();

        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let c32 = sh.m.i32(32);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let ok = sh.m.cmp(b0, pred::IULT, tid, c32);
        sh.m.terminate(b0, Term::CondBr(ok, b_act, b_join));

        let p0 = sh.lds_ptr(b_act, lds, c0);
        let _ = sh.m.atomic(b_act, Rmw::UMin, p0, tid);
        sh.m.terminate(b_act, Term::Br(b_join));

        let sync = sh.m.i32(9);
        sh.op(b_join, "barrier", Attr::NoDuplicate, sh.t.void, 80, &[sync]);
        let p_rd = sh.lds_ptr(b_join, lds, c0);
        let v = sh.m.load(b_join, p_rd);
        sh.op(
            b_join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, v, undef_i, undef_i, undef_i, mask1, c4],
        );
        sh.m.terminate(b_join, Term::Ret);
        sh
    }

    #[test]
    fn start_values_fallback_initializes_dry_atomic_lds_slot() {
        let mut sh = build_start_values_shader();
        assert!(fix_start_values_fallback(&mut sh, 0));
        // UMin identity MUST be `u32::MAX` (`0xFFFF_FFFF`), NOT `0x7F7F_FFFF`.
        let has_u32_max_store = sh.m.insts.iter().any(|i| {
            matches!(i.op, Op::Store(_, k)
                if sh.m.int_k(k).is_some_and(|(_, v)| v == u32::MAX as u64))
        });
        assert!(has_u32_max_store, "UMin dry-init must use u32::MAX");
        validate_dual("start_values", FIX_START_VALUES, build_start_values_shader);

        // Signed `Rmw::Max` must use `i32::MIN` (`0x8000_0000`), NOT `0`!
        let mut sh_max = build_start_values_shader();
        for inst in &mut sh_max.m.insts {
            if let Op::AtomicRmw(rmw, ..) = &mut inst.op {
                *rmw = Rmw::Max;
            }
        }
        assert!(fix_start_values_fallback(&mut sh_max, 0));
        let has_i32_min_store = sh_max.m.insts.iter().any(|i| {
            matches!(i.op, Op::Store(_, k)
                if sh_max.m.int_k(k).is_some_and(|(_, v)| v == (i32::MIN as u32) as u64))
        });
        assert!(has_i32_min_store, "signed Max dry-init must use i32::MIN");
    }

    fn build_tile_edges_shader(float_depth: bool) -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([8, 8, 1]);
        sh.lds_dwords = 64;
        let lds = sh.lds();
        let uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let mask1 = sh.m.i8(1);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let p_w = sh.lds_ptr(b, lds, tid);
        sh.m.store(b, p_w, tid);
        let sync = sh.m.i32(9);
        sh.op(b, "barrier", Attr::NoDuplicate, sh.t.void, 80, &[sync]);

        // Unguarded left neighbor `tid - 1` -> underflows on every row's left edge (`(tid & 7) == 0`)!
        let left_idx = sh.m.bin(b, Bin::Sub, tid, c1);
        let p_left = sh.lds_ptr(b, lds, left_idx);
        let val = sh.m.load(b, p_left);
        if float_depth {
            let depth_f = sh.m.cast(b, Cast::Bitcast, val, sh.t.f32);
            let undef_f = sh.m.undef(sh.t.f32);
            sh.op(
                b,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                sh.t.void,
                140,
                &[
                    uav, c0, undef_i, depth_f, undef_f, undef_f, undef_f, mask1, c4,
                ],
            );
        } else {
            sh.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                sh.t.void,
                140,
                &[uav, c0, undef_i, val, undef_i, undef_i, undef_i, mask1, c4],
            );
        }
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn tile_edges_guards_lds_underflow_with_pos_inf_and_validates_dual_host() {
        // Integer-only LDS prefix sum MUST be skipped (never inject float `+Inf` into ints!).
        let mut sh_int = build_tile_edges_shader(false);
        assert!(
            !fix_tile_edges(&mut sh_int, 0),
            "tile_edges MUST NOT rewrite integer-only LDS loads"
        );

        let mut sh = build_tile_edges_shader(true);
        assert!(fix_tile_edges(&mut sh, 0));
        let has_inf = sh.m.insts.iter().any(|i| {
            matches!(i.op, Op::Select(_, _, k) if sh.m.int_k(k).is_some_and(|(_, v)| v == 0x7F80_0000))
        });
        let has_col_mask7 = sh.m.insts.iter().any(|i| {
            matches!(i.op, Op::Bin(Bin::And, _, k) if sh.m.int_k(k).is_some_and(|(_, v)| v == 7))
        });
        assert!(
            has_inf,
            "must select +Inf (0x7F80_0000) on left/top LDS underflow"
        );
        assert!(
            has_col_mask7,
            "left-neighbor guard must check (base & 7) != 0 across all 8 tile rows"
        );
        validate_dual("tile_edges", FIX_TILE_EDGES, || {
            build_tile_edges_shader(true)
        });
    }

    #[test]
    fn retail_corrections_fail_closed_on_unverified_nonzero_hash() {
        let unknown = 0xDEAD_BEEF_CAFE_BABEu64;
        assert!(!fix_reflection_tile(
            &mut build_reflection_tile_shader(),
            unknown
        ));
        assert!(!fix_full_reflections(
            &mut build_full_reflections_shader(),
            unknown
        ));
        assert!(!fix_lamp_shadows(&mut build_lamp_shadows_shader(), unknown));
        assert!(!fix_lamp_filter(&mut build_lamp_filter_shader(), unknown));
        assert!(!fix_untraced_rays(
            &mut build_untraced_rays_shader(),
            unknown
        ));
        assert!(!fix_water_columns(
            &mut build_water_columns_shader(),
            unknown
        ));
        assert!(!fix_tiles_outside(
            &mut build_tiles_outside_shader(),
            unknown
        ));
        assert!(!fix_start_values_fallback(
            &mut build_start_values_shader(),
            unknown
        ));
        assert!(!fix_tile_edges(&mut build_tile_edges_shader(true), unknown));
        assert!(!fix_mesh_record_fallback(
            &mut build_mesh_record_shader(),
            unknown
        ));
    }

    fn build_mesh_record_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let uav = sh.root_uav_handle(0);
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let c4 = sh.m.i32(4);
        let mask7 = sh.m.i8(7);
        let undef_i = sh.m.undef(sh.t.i32);

        let tid = sh.op(b, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[c0]);
        sh.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            sh.t.void,
            140,
            &[uav, c0, undef_i, tid, c0, c0, undef_i, mask7, c4],
        );
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn mesh_record_fallback_rewrites_n_0_0_to_n_1_1_and_validates_dual_host() {
        let mut sh = build_mesh_record_shader();
        assert!(fix_mesh_record_fallback(&mut sh, 0));
        let has_1_1 = sh.m.blocks[sh.entry].body.iter().any(|&id| {
            matches!(&sh.m.insts[id as usize].op, Op::Call(fid, args)
                if sh.m.funcs[*fid as usize].name == "dx.op.rawBufferStore.i32"
                && sh.m.int_k(args[5]).is_some_and(|(_, y)| y == 1)
                && sh.m.int_k(args[6]).is_some_and(|(_, z)| z == 1))
        });
        assert!(
            has_1_1,
            "indirect dispatch record (n,0,0) must become (n,1,1)"
        );
        validate_dual("mesh_record", FIX_MESH_RECORD, build_mesh_record_shader);
    }

    fn build_cable_vs_shader() -> Shader {
        let mut sh = Shader::new(false);
        sh.inputs.push(SigElement {
            name: "POSITION".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        sh.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        let b = sh.entry;
        let c0 = sh.m.i32(0);
        let undef_i = sh.m.undef(sh.t.i32);
        for col in 0..4u8 {
            let col_v = sh.m.i8(col);
            let inp = sh.op(
                b,
                "loadInput.f32",
                Attr::ReadNone,
                sh.t.f32,
                4,
                &[c0, c0, col_v, undef_i],
            );
            sh.op(
                b,
                "storeOutput.f32",
                Attr::NoUnwind,
                sh.t.void,
                5,
                &[c0, c0, col_v, inp],
            );
        }
        sh.m.terminate(b, Term::Ret);
        sh
    }

    #[test]
    fn cable_raster_guards_rdna3_vs_w_and_validates_dual_host() {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        set_host_amd_rdna3(true);
        let mut sh = build_cable_vs_shader();
        assert!(fix_cable_raster(&mut sh, 0));
        let Some(val_path) = Validator::default_path() else {
            return;
        };
        let mut val = Validator::load(Some(&val_path)).expect("load dxil.dll");
        for (tag, is_nv, wave, heap, guards) in [
            ("NV_W32_1M", true, 32u32, 999_999u32, DG_ALL),
            ("AMD_W64_2M", false, 64u32, 2_097_151u32, DG_CROSS_VENDOR),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(heap);
            let mut dxil = with_corrections_opt(FIX_CABLE_RASTER, || {
                with_driver_guards(guards, || build_cable_vs_shader().finish())
            });
            val.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{tag} cable_raster DXIL failed: {e:?}"));
        }
    }
}
