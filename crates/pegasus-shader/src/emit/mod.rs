//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`) when required by cross-lane intrinsics.
//!
//! Host binding contract for a translated [`HostShader`]:
//!
//! * **User data** at `b0, space 0` (root constants or CBV per stage): each
//!   [`UserData`] slot holds either a root constant, a view-table list offset
//!   in `t<`[`SLOT_TABLES`]`>` scaled by 8, or a sampler-table byte offset
//!   (descriptor index times 16). Dynamic heap bases are implicit 0.
//! * **SM 6.6 dynamic descriptors** (`ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, requiring both `*_HEAP_DIRECTLY_INDEXED` root
//!   signature flags):
//!   - Table views (`RootType::Table`) indirection-load their host view-heap
//!     slot from dword `byte_offset / 32` of raw SRV `t<`[`SLOT_TABLES`]`>`
//!     in [`ROOT_CBV_SPACE`] (recorded in [`HostShader::root_srvs`]).
//!   - Table constant views either reference a 16-byte-scaled offset inside the
//!     direct title-memory view at [`heap_view_slot`] ([`CONSTANTS_IN_HEAP`])
//!     or a dedicated raw view starting at byte 0.
//!   - Table samplers and computed heap indices (`ResourceHeap`/`SamplerHeap`)
//!     index directly into host heaps using title order, with computed view
//!     indices clamped to [`view_title_limit`].
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (decoded into D3D12 static sampler
//!   descriptors; comparison samplers set filter bit `0x80` and require a
//!   comparison sampler on the host).
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch**. Mesh and vertex shaders fetch vertex attributes via
//!   explicit typed-format loads (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   draw path propagates all three dimensions via `DispatchMesh(x, y, z)`
//!   (and `DispatchMeshX` with indirect arguments via `ExecuteIndirect`).
//!   Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

#[path = "alike.rs"]
mod alike;
pub(crate) mod b2_chain;
mod bitcode;
pub(crate) mod bvh_auto;
#[path = "by_hash.rs"]
pub(crate) mod by_hash;
pub use by_hash::{code_key, full_rt_stretches, rules_for, set_full_rt};
mod container;
#[cfg(test)]
mod corpus_xray;
#[path = "counted.rs"]
mod counted;
#[cfg(any(all(test, windows), feature = "host"))]
pub mod host;
mod lower;
#[path = "made.rs"]
mod made;
mod own_bits;
mod pegasus_lower;
pub(crate) mod positions_gadget;
pub mod promote;
mod rect;
mod sampler;
mod shader;
#[path = "sites.rs"]
pub mod sites;
mod threading;
pub mod tunings;
pub mod validator;
mod wave;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

struct DomTree {
    rpo: Vec<usize>,
    rank: Vec<usize>,
    idom: Vec<usize>,
}

impl DomTree {
    fn build(blocks: &[ir::Block]) -> Self {
        let rpo = ir::reverse_postorder(blocks);
        let mut rank = vec![usize::MAX; blocks.len()];
        for (index, &block) in rpo.iter().enumerate() {
            rank[block] = index;
        }
        let idom = ir::idoms(blocks, &rpo, &rank);
        Self { rpo, rank, idom }
    }

    fn dominates(&self, ancestor: usize, mut block: usize) -> bool {
        while block != ancestor {
            let Some(&parent) = self.idom.get(block) else {
                return false;
            };
            if parent == block || parent == usize::MAX {
                return false;
            }
            block = parent;
        }
        true
    }
}

#[test]
fn dominators_across_diamond_backedge_and_disconnected_block() {
    use ir::Exit::{Branch, End, Jump};
    let block = |preds, exit| ir::Block {
        offset: 0,
        preds,
        phis: vec![],
        insts: vec![],
        exit,
    };
    let tree = DomTree::build(&[
        block(
            vec![],
            Branch {
                taken: 1,
                not_taken: 2,
            },
        ),
        block(vec![0], Jump(3)),
        block(vec![0], Jump(3)),
        block(vec![1, 2, 4], Jump(4)),
        block(vec![3], Jump(3)),
        block(vec![], End),
    ]);
    assert_eq!(tree.rpo, [0, 2, 1, 3, 4]);
    assert_eq!(tree.rank, [0, 2, 1, 3, 4, usize::MAX]);
    assert_eq!(tree.idom, [0, 0, 0, 0, 3, usize::MAX]);
    assert!(tree.dominates(3, 4));
    assert!(!tree.dominates(1, 3));
    assert!(!tree.dominates(0, 5));
}

#[cfg(test)]
pub(crate) use lower::EmitHostTestGuard;
pub use lower::{
    amd_rdna2_safe, host_amd_rdna2, host_amd_rdna3, host_float_bits, host_is_nvidia,
    host_min_filter, host_min_wave, host_native_16bit, host_needs_wave32_pin, host_radv,
    host_uses_wave32, nv_mesh_ps_cbv_fix, nv_mesh_ps_cbv_mode_tag, radv_anim_cache,
    set_host_amd_rdna2, set_host_amd_rdna3, set_host_max_wave, set_host_min_filter,
    set_host_min_wave, set_host_native_16bit, set_host_nvidia, set_host_radv,
};
pub use promote::{
    MAX_PROMOTED_CBV_BYTES, MAX_PROMOTED_CBVS, MAX_PROMOTED_GFX_RAW_CBVS, MAX_PROMOTED_ROOT_VIEWS,
    MAX_PROMOTED_VIEWS, PROMOTED_SPACE, PromotePolicy, PromoteScope, PromotedBinding, PromotedKind,
    c6_tables_enabled, parse_c6_tables, parse_promote_policy, parse_promote_policy_with_c6,
    promote_enabled_for_hash, promote_enabled_for_stage, root_signature_dwords,
    with_baseline_bindings,
};
pub use rect::rect_list_gs;
pub use sampler::StaticSampler;
pub use shader::{
    BYTES_IN_HEAP, CONSTANTS_IN_HEAP, CONSTANTS_REACH, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS,
};
pub use shader::{
    LOOP_REPORT_ENTRIES, heap_view_slot, loop_report_read, loop_report_slot, set_view_heap_limit,
    set_view_title_limit, view_heap_limit, view_title_limit,
};
pub use shader::{
    MEMORY_FAULTS, MEMORY_PAGES, SHIFT_STRUCTURE, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLES,
};
pub use shader::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
pub use shader::{USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_ZERO};
pub use shader::{USER_VIEW_ADDRESS, USER_VIEW_BIAS};
pub use tunings::corrections::{
    BugStatus, RETAIL_BUG_AUDIT, RetailBugAudit, disable_conservative_raster_for,
    is_cable_raster_shader,
};

/// The default loop limit without an override: `0` (uncapped).
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`] (`0` = uncapped by default).
///
/// In both release and diagnostics builds, `PEGASUS_SHADER_LOOP_LIMIT`
/// (decimal or `0x` hex; `0` or unset = uncapped, positive integer = explicit
/// per-loop iteration cap for TDR triage) overrides it. Changing this value
/// alters emitted DXIL, so `pegasus-gpu`'s shader cache keys on it.
pub fn loop_limit() -> u32 {
    #[cfg(test)]
    if let Some(forced) = LOOP_LIMIT_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static LIMIT: OnceLock<u32> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        parse_loop_limit(crate::env_var("PEGASUS_SHADER_LOOP_LIMIT").ok().as_deref())
    })
}

#[cfg(test)]
pub(crate) fn with_loop_limit<R>(limit: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            LOOP_LIMIT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = LOOP_LIMIT_OVERRIDE.with(|slot| slot.replace(Some(limit)));
    let _reset = Reset(prev);
    f()
}

/// Enables GPU loop-guard trip reporting (`diagnostics` feature + non-zero
/// `PEGASUS_LOOP_REPORT`): back edges terminated by [`loop_limit`] record
/// `(shader_hash, loop_offset)` into [`loop_report_slot`] for host diagnostics.
/// Included in the shader cache key via [`crate::SWITCHES`].
#[inline]
pub fn loop_report() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let diag_build = cfg!(feature = "diagnostics");
        diag_build && crate::env_var_os("PEGASUS_LOOP_REPORT").is_some_and(|val| val != "0")
    })
}

/// Bitmask of bitcode cleanup passes enabled via `PEGASUS_SHADER_OPT`
/// (`bitcode::opt`): unset enables all passes, `0` disables optimization, and
/// decimal/`0x` hex selects passes (`1` DCE, `2` const/identity folding,
/// `4` CSE, `8` branch-condition propagation, `16` intra-block load reuse,
/// `32` simplified Wave32 first-lane exchange, `64` cross-block read-only load
/// hoisting). Included in `pegasus-gpu`'s shader cache key.
pub fn shader_opt() -> u32 {
    static PASSES: OnceLock<u32> = OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(crate::env_var("PEGASUS_SHADER_OPT").ok().as_deref()))
}

/// Enables the Compiler 3.0 VGPR occupancy diet passes (pressure-budgeted handle
/// hoisting, sink-to-use rematerialization, early single-lane raw load shrinking,
/// `t253` shift sinking/wrap elision, and UNORM/SNORM + inductive loop-Phi intervals).
/// Enabled by default; set `PEGASUS_OPT_VGPR_DIET=0` to disable for A/B comparison.
#[inline]
pub fn vgpr_diet() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::env_var("PEGASUS_OPT_VGPR_DIET")
            .ok()
            .is_none_or(|val| val.trim() != "0")
    })
}

#[cfg(test)]
thread_local! {
    static LOOP_LIMIT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static MS_DYNAMIC_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static P24_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static C4_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static C41_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static C5_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static C6_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static C61_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static DRIVER_GUARDS_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static DG_NUMBERS_FULL_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static TUNING_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
    static CORRECTIONS_OPT_OVERRIDE: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Compiler 6.1 net-new general optimization bitmask (`PEGASUS_C61_MASK`, default [`C61_ALL`]):
/// - [`C61_ANSWERS`] (`0x01`): Constant small-domain switch/if-else chains -> branchless bitmask shifts.
/// - [`C61_SHARED_RAYS`] (`0x02`): Reuse one `RayQuery` local across non-overlapping trace lifetimes.
/// - [`C61_LATE_LINES`] (`0x04`): Occupancy-aware pure-math sinking across loops/branches without LICM regressions.
/// - [`C61_AGAIN`] (`0x08`): Consecutive identical-condition `if (cond) { A } ... if (cond) { B }` fusion.
/// - [`C61_FOLDS`] (`0x10`): Octahedral normal unfold branchless sign-bit XOR idiom.
/// - [`C61_EDGES`] (`0x20`): Fold `normalize(0)` guard epsilon into innermost `dot(v, v)` FMA.
/// - [`C61_LEAST_TEXEL`] (`0x40`): 4-texel min-only depth gather -> single minimum-reduction `sampleLevel(0)`.
pub const C61_ANSWERS: u32 = 1 << 0;
pub const C61_SHARED_RAYS: u32 = 1 << 1;
pub const C61_LATE_LINES: u32 = 1 << 2;
pub const C61_AGAIN: u32 = 1 << 3;
pub const C61_FOLDS: u32 = 1 << 4;
pub const C61_EDGES: u32 = 1 << 5;
pub const C61_LEAST_TEXEL: u32 = 1 << 6;
pub const C61_ALL: u32 = C61_ANSWERS
    | C61_SHARED_RAYS
    | C61_LATE_LINES
    | C61_AGAIN
    | C61_FOLDS
    | C61_EDGES
    | C61_LEAST_TEXEL;

/// Active Compiler 6.1 optimization bitmask from `PEGASUS_C61_MASK`
/// (unset defaults to [`C61_ALL`]; `0` disables all Compiler 6.1 passes cleanly;
/// decimal or `0x` hex selects individual passes). Included in `SWITCHES`.
#[inline]
pub fn c61_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = C61_OPT_OVERRIDE.with(Cell::get) {
        return forced & C61_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_c61_opt(crate::env_var("PEGASUS_C61_MASK").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_c61_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            C61_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = C61_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & C61_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Post-optimization NVIDIA / cross-vendor driver correctness guards (`PEGASUS_DRIVER_GUARDS`):
/// - [`DG_NUMBERS`] (`0x01`): NaN-safe float compares on non-provably-finite operands + NaN UAV/RT store sanitization.
/// - [`DG_ADDS`] (`0x02`): Negated GroupShared `InterlockedAdd` (`0 - x`, `~x + 1`) -> short CAS loop on NVIDIA.
/// - [`DG_HELPERS`] (`0x04`): Pixel-shader `WaveReadLaneFirst` waterfall helper-lane escape (`isHelperLane`).
/// - [`DG_MEETS`] (`0x08`): Uniformize `GroupMemoryBarrierWithGroupSync` out of divergent/early-return paths.
/// - [`DG_POINTS`] (`0x10`): `+1/512` texel UV offset on exact integer-step point-sampler reads on NVIDIA.
/// - [`DG_RECIPROCALS`] (`0x20`): 1-ULP FMA reciprocal refinement before `ceil`/`floor`/integer casts.
pub const DG_NUMBERS: u32 = 1 << 0;
pub const DG_ADDS: u32 = 1 << 1;
pub const DG_HELPERS: u32 = 1 << 2;
pub const DG_MEETS: u32 = 1 << 3;
pub const DG_POINTS: u32 = 1 << 4;
pub const DG_RECIPROCALS: u32 = 1 << 5;
pub const DG_CROSS_VENDOR: u32 = DG_MEETS | DG_RECIPROCALS;
pub const DG_ALL: u32 = DG_NUMBERS | DG_ADDS | DG_HELPERS | DG_MEETS | DG_POINTS | DG_RECIPROCALS;

/// Active post-optimization driver correctness guards (`PEGASUS_DRIVER_GUARDS`):
/// defaults to [`DG_ALL`] on NVIDIA and [`DG_CROSS_VENDOR`] on AMD/Intel when unset.
#[inline]
pub fn driver_guards() -> u32 {
    #[cfg(test)]
    if let Some(forced) = DRIVER_GUARDS_OVERRIDE.with(Cell::get) {
        return forced & DG_ALL;
    }
    static ENV_OVERRIDE: OnceLock<Option<u32>> = OnceLock::new();
    let env = *ENV_OVERRIDE.get_or_init(|| {
        parse_u32_setting(crate::env_var("PEGASUS_DRIVER_GUARDS").ok().as_deref())
            .map(|m| m & DG_ALL)
    });
    env.unwrap_or_else(|| {
        if host_is_nvidia() {
            DG_ALL
        } else {
            DG_CROSS_VENDOR
        }
    })
}

#[cfg(test)]
pub(crate) fn with_driver_guards<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            DRIVER_GUARDS_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = DRIVER_GUARDS_OVERRIDE.with(|slot| slot.replace(Some(mask & DG_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Opt-in full aggressive float-compare & store wrapping for [`DG_NUMBERS`]
/// (`PEGASUS_DG_NUMBERS_FULL=1`, default `false`). When `false`, [`DG_NUMBERS`]
/// stays surgical: guards explicit `UNO`/`ORD` NaN probes on non-finite sources
/// and sanitizes non-finite compute `textureStore.f32` UAV payloads without
/// inflating ordinary finite lighting/geometry comparisons. Included in `SWITCHES`.
#[inline]
pub fn dg_numbers_full() -> bool {
    #[cfg(test)]
    if let Some(forced) = DG_NUMBERS_FULL_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static FULL: OnceLock<bool> = OnceLock::new();
    *FULL.get_or_init(|| {
        crate::env_var("PEGASUS_DG_NUMBERS_FULL")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
    })
}

#[cfg(test)]
pub(crate) fn with_dg_numbers_full<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            DG_NUMBERS_FULL_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = DG_NUMBERS_FULL_OVERRIDE.with(|slot| slot.replace(Some(enabled)));
    let _reset = Reset(prev);
    f()
}

/// Per-shader bit-exact algorithmic tunings bitmask (`PEGASUS_TUNING_MASK`, default [`TUNING_ALL`]):
/// - [`TUNING_SUN_MARCH`] (`0x001`): Prefetch first K cloud sun-march density + noise reads before loop.
/// - [`TUNING_STEP_READS`] (`0x002`): Burst-prefetch late volumetric-fog texture reads under 144-VGPR cliff.
/// - [`TUNING_RAY_JOBS`] (`0x004`): Wave32/Wave64-portable wave-cooperative RT tile-job binning.
/// - [`TUNING_HAIR_SEARCH`] (`0x008`): Wave-parallel coarse + binary search replacing 1,024-step linear scan.
/// - [`TUNING_HAIR_SHAPES`] (`0x010`): Conservative AABB/bounding-sphere pre-cull for hair collision shapes.
/// - [`TUNING_EARLY_READS`] (`0x020`): Hoist independent G-buffer/history fetches upward past pure ALU.
/// - [`TUNING_ONE_FILL`] (`0x040`): Fuse duplicate/disjoint LDS tile fills & drop redundant group barrier.
/// - [`TUNING_ONE_LEVEL`] (`0x080`): Explicit `sampleLevel(..., 0.0)` on provably 1-mip views.
/// - [`TUNING_ONE_TEXEL`] (`0x100`): Reuse full-res read-only SRV depth loads across UAV writes in GI resolve.
pub const TUNING_SUN_MARCH: u32 = 1 << 0;
pub const TUNING_STEP_READS: u32 = 1 << 1;
pub const TUNING_RAY_JOBS: u32 = 1 << 2;
pub const TUNING_HAIR_SEARCH: u32 = 1 << 3;
pub const TUNING_HAIR_SHAPES: u32 = 1 << 4;
pub const TUNING_EARLY_READS: u32 = 1 << 5;
pub const TUNING_ONE_FILL: u32 = 1 << 6;
pub const TUNING_ONE_LEVEL: u32 = 1 << 7;
pub const TUNING_ONE_TEXEL: u32 = 1 << 8;
pub const TUNING_ALL: u32 = TUNING_SUN_MARCH
    | TUNING_STEP_READS
    | TUNING_RAY_JOBS
    | TUNING_HAIR_SEARCH
    | TUNING_HAIR_SHAPES
    | TUNING_EARLY_READS
    | TUNING_ONE_FILL
    | TUNING_ONE_LEVEL
    | TUNING_ONE_TEXEL;

/// Active per-shader algorithmic tuning bitmask from `PEGASUS_TUNING_MASK`
/// (unset defaults to [`TUNING_ALL`]; `0` disables all tunings cleanly). Included in `SWITCHES`.
#[inline]
pub fn tuning_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = TUNING_OPT_OVERRIDE.with(Cell::get) {
        return forced & TUNING_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_tuning_opt(crate::env_var("PEGASUS_TUNING_MASK").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_tuning_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TUNING_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = TUNING_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & TUNING_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Retail Rockstar shader bugfix bitmask (`PEGASUS_CORRECTIONS_MASK`, default [`FIX_ALL`]).
pub const FIX_REFLECTION_TILE: u32 = 1 << 0;
pub const FIX_FULL_REFLECTIONS: u32 = 1 << 1;
pub const FIX_LAMP_SHADOWS: u32 = 1 << 2;
pub const FIX_LAMP_FILTER: u32 = 1 << 3;
pub const FIX_UNTRACED_RAYS: u32 = 1 << 4;
pub const FIX_FOG_TILES: u32 = 1 << 5;
pub const FIX_WATER_COLUMNS: u32 = 1 << 6;
pub const FIX_TILES_OUTSIDE: u32 = 1 << 7;
pub const FIX_START_VALUES: u32 = 1 << 8;
pub const FIX_TILE_EDGES: u32 = 1 << 9;
pub const FIX_MESH_RECORD: u32 = 1 << 10;
pub const FIX_CABLE_RASTER: u32 = 1 << 11;
pub const FIX_ALL: u32 = FIX_REFLECTION_TILE
    | FIX_FULL_REFLECTIONS
    | FIX_LAMP_SHADOWS
    | FIX_LAMP_FILTER
    | FIX_UNTRACED_RAYS
    | FIX_FOG_TILES
    | FIX_WATER_COLUMNS
    | FIX_TILES_OUTSIDE
    | FIX_START_VALUES
    | FIX_TILE_EDGES
    | FIX_MESH_RECORD
    | FIX_CABLE_RASTER;

/// Active retail Rockstar shader bugfix bitmask from `PEGASUS_CORRECTIONS_MASK`
/// (unset defaults to [`FIX_ALL`]; `0` disables net-new IR corrections). Included in `SWITCHES`.
#[inline]
pub fn corrections_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = CORRECTIONS_OPT_OVERRIDE.with(Cell::get) {
        return forced & FIX_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| {
        parse_corrections_opt(crate::env_var("PEGASUS_CORRECTIONS_MASK").ok().as_deref())
    })
}

#[cfg(test)]
pub(crate) fn with_corrections_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CORRECTIONS_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = CORRECTIONS_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & FIX_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Compiler 6.0 structured SSA optimization bitmask (`PEGASUS_C6_OPT`, default [`C6_ALL`]):
/// - [`C6_LOAD4_COALESCE`] (`0x01`): Vendor-neutral intra-block raw-buffer (`+0/+4/+8/+12`)
///   `Load2`/`Load4` coalescing (incl. cross-type `.f32`/`.i32` & alignment-proven offsets)
///   and same-row `cbufferLoadLegacy` unification.
/// - [`C6_ARM_HOIST_SINK`] (`0x02`): Pressure-bounded structured `if/else` diamond arm
///   hoisting for duplicated CBV/SRV loads and post-merge sinking of single-diff tail pure ops.
/// - [`C6_REDUNDANT_RELOAD`] (`0x04`): Dominator and intra-block elimination of redundant
///   read-only CBV and raw-SRV loads (incl. lane-slice subsumption) across write/barrier-free paths.
/// - [`C6_DEAD_DESC_MASK`] (`0x08`): Monotone known-zero-bit stripping of dead/subsumed
///   descriptor-index bit-masks and redundant heap-limit `UMin` clamps.
pub const C6_LOAD4_COALESCE: u32 = 1 << 0;
pub const C6_ARM_HOIST_SINK: u32 = 1 << 1;
pub const C6_REDUNDANT_RELOAD: u32 = 1 << 2;
pub const C6_DEAD_DESC_MASK: u32 = 1 << 3;
pub const C6_ALL: u32 =
    C6_LOAD4_COALESCE | C6_ARM_HOIST_SINK | C6_REDUNDANT_RELOAD | C6_DEAD_DESC_MASK;

/// Active Compiler 6.0 optimization bitmask from `PEGASUS_C6_OPT`
/// (unset defaults to [`C6_ALL`]; `0` disables all Compiler 6.0 passes cleanly;
/// decimal or `0x` hex selects individual passes). Included in `SWITCHES`.
#[inline]
pub fn c6_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = C6_OPT_OVERRIDE.with(Cell::get) {
        return forced & C6_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_c6_opt(crate::env_var("PEGASUS_C6_OPT").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_c6_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            C6_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = C6_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & C6_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Compiler 5.0 optimization bitmask (`PEGASUS_C5_OPT`, default [`C5_ALL`]):
/// - [`C5_CLASS_CONE_V2`] (`0x01`): Storage-transparent `bitcast f32->i32` refinement and
///   transitive pole/Inf protection inside `C41_CLASS_CONE`.
/// - [`C5_BOOL_SELECT_SIMP`] (`0x02`): Vendor-neutral `select.i1` algebraic reduction and
///   common-arm factoring.
/// - [`C5_POST_C41_CLEANUP`] (`0x04`): Post-`C41_CLASS_CONE` `FMad`/`FSub`/bitcast/GVN
///   cleanup rounds once stripped `legacy_mul` guards expose new opportunities.
/// - [`C5_SCALAR_CBV_LICM`] (`0x08`): Pressure-bounded uniform scalar/pair (`<= 2` lanes)
///   `cbufferLoadLegacy` LICM in large compute loops.
pub const C5_CLASS_CONE_V2: u32 = 1 << 0;
pub const C5_BOOL_SELECT_SIMP: u32 = 1 << 1;
pub const C5_POST_C41_CLEANUP: u32 = 1 << 2;
pub const C5_SCALAR_CBV_LICM: u32 = 1 << 3;
pub const C5_ALL: u32 =
    C5_CLASS_CONE_V2 | C5_BOOL_SELECT_SIMP | C5_POST_C41_CLEANUP | C5_SCALAR_CBV_LICM;

/// Active Compiler 5.0 optimization bitmask from `PEGASUS_C5_OPT`
/// (unset defaults to [`C5_ALL`]; `0` disables all Compiler 5.0 passes for exact
/// Compiler 4.1 A/B ablation; decimal or `0x` hex selects individual passes).
/// Included in `SWITCHES`.
#[inline]
pub fn c5_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = C5_OPT_OVERRIDE.with(Cell::get) {
        return forced & C5_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_c5_opt(crate::env_var("PEGASUS_C5_OPT").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_c5_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            C5_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = C5_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & C5_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Compiler 4.1 optimization bitmask (`PEGASUS_C41_OPT`, default [`C41_ALL`]):
/// - [`C41_FOLD_MESH_W32`] (`0x01`): Fold eligible multi-wave (`32 * N` threads, LDS/barrier-free)
///   mesh shaders into a single 32-thread Wave32 loop on Wave32 hosts (skipped on Wave64 AMD).
/// - [`C41_CLASS_CONE`] (`0x02`): Backward reachability from float-class/NaN/bitcast observers to
///   safely strip unobserved `0 * x = 0` `legacy_mul` guards.
/// - [`C41_DEMAND_SELECT`] (`0x04`): Demand-driven guarded-select elimination with strict safety
///   exclusions for divisions, texture samples, atomics, UAV stores, and wave/quad intrinsics.
/// - [`C41_WAVE_SKIP`] (`0x08`): Structured `WaveActiveAnyTrue(guard)` skip-branch recovery around
///   expensive side-effect-free private cones feeding `Select` ops.
/// - [`C41_MESH_TRIM`] (`0x10`): Joined mesh/pixel stage output signature trimming and row
///   compaction via [`translate_paired_mesh`] / [`translate_mesh_for_pixel`].
pub const C41_FOLD_MESH_W32: u32 = 1 << 0;
pub const C41_CLASS_CONE: u32 = 1 << 1;
pub const C41_DEMAND_SELECT: u32 = 1 << 2;
pub const C41_WAVE_SKIP: u32 = 1 << 3;
pub const C41_MESH_TRIM: u32 = 1 << 4;
pub const C41_ALL: u32 =
    C41_FOLD_MESH_W32 | C41_CLASS_CONE | C41_DEMAND_SELECT | C41_WAVE_SKIP | C41_MESH_TRIM;

/// Active Compiler 4.1 optimization bitmask from `PEGASUS_C41_OPT`
/// (unset defaults to [`C41_ALL`]; `0` disables all Compiler 4.1 passes;
/// decimal or `0x` hex selects individual passes). Included in `SWITCHES`.
#[inline]
pub fn c41_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = C41_OPT_OVERRIDE.with(Cell::get) {
        return forced & C41_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_c41_opt(crate::env_var("PEGASUS_C41_OPT").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_c41_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            C41_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = C41_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & C41_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Compiler 4.0 optimization bitmask (`PEGASUS_C4_OPT`, default [`C4_ALL`]):
/// - [`C4_GVN_LICM`] (`0x01`): Pass C4-1 — dominator GVN, cross-type CBV/raw load unification,
///   sibling/loop redundant CBV & read-only resource load elimination & loop-invariant hoisting.
/// - [`C4_LIVE_COMPRESS`] (`0x02`): Pass C4-2 — long-latency barrier live-range compression,
///   multi-lane aggregate sinking & cheap-op rematerialization, bitcast/mask/select/phi cleanup.
/// - [`C4_CFG_ICACHE`] (`0x04`): Pass C4-3 — CFG simplification (same-target CondBr, trampoline
///   bypass, single-predecessor block merging), algebraic/FMad/boolean I-cache compression.
/// - [`C4_F16_WAVE_ATOMIC`] (`0x08`): Pass C4-4 — native SM 6.2 `half` (`f16`) chain narrowing
///   and wave-size-agnostic uniform atomic reduction (`WaveActiveCountBits`/`WaveActiveSum`).
pub const C4_GVN_LICM: u32 = 1 << 0;
pub const C4_LIVE_COMPRESS: u32 = 1 << 1;
pub const C4_CFG_ICACHE: u32 = 1 << 2;
pub const C4_F16_WAVE_ATOMIC: u32 = 1 << 3;
pub const C4_ALL: u32 = C4_GVN_LICM | C4_LIVE_COMPRESS | C4_CFG_ICACHE | C4_F16_WAVE_ATOMIC;

/// Active Compiler 4.0 optimization bitmask from `PEGASUS_C4_OPT`
/// (unset defaults to [`C4_ALL`]; `0` disables all Compiler 4.0 passes;
/// decimal or `0x` hex selects individual passes). Included in `SWITCHES`.
#[inline]
pub fn c4_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = C4_OPT_OVERRIDE.with(Cell::get) {
        return forced & C4_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_c4_opt(crate::env_var("PEGASUS_C4_OPT").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_c4_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            C4_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = C4_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & C4_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Pass 24B Compiler 3.x optimization bitmask (`PEGASUS_P24_OPT`, default [`P24_ALL`]):
/// - [`P24_T252_BOUNDS`] (`0x01`): `t252` (`SLOT_TABLES`) host-invariant bounds (`CONSTANTS_REACH` & `view_heap_limit`).
/// - [`P24_RAW_COALESCE`] (`0x02`): same-block adjacent `rawBufferLoad` vector coalescing (wide-load hosts).
/// - [`P24_BOOL_SELECT`] (`0x04`): boolean `select.i1` canonicalization (`and`/`or`) & branch/guard propagation.
/// - [`P24_BITCAST_DIET`] (`0x08`): typed load retyping, net-positive partial `Phi`/`Select` bitcast webs, & wave/quad `FpRange`.
/// - [`P24_CBUF_HOIST`] (`0x10`): pressure-budgeted `cbufferLoadLegacy` loop LICM & short-span sibling dedup.
/// - [`P24_VGPR_DIET_V2`] (`0x20`): VGPR Diet v2 (sibling-sink anchor fix, bottom-up LCA sinking, intra-block sinking, uniform wave-read elision).
/// - [`P24_CS_CBVS_8`] (`0x40`): raise compute Tier-1 `space2` CBV promotion cap from `4` to `8`.
pub const P24_T252_BOUNDS: u32 = 1 << 0;
pub const P24_RAW_COALESCE: u32 = 1 << 1;
pub const P24_BOOL_SELECT: u32 = 1 << 2;
pub const P24_BITCAST_DIET: u32 = 1 << 3;
pub const P24_CBUF_HOIST: u32 = 1 << 4;
pub const P24_VGPR_DIET_V2: u32 = 1 << 5;
pub const P24_CS_CBVS_8: u32 = 1 << 6;
pub const P24_ALL: u32 = P24_T252_BOUNDS
    | P24_RAW_COALESCE
    | P24_BOOL_SELECT
    | P24_BITCAST_DIET
    | P24_CBUF_HOIST
    | P24_VGPR_DIET_V2
    | P24_CS_CBVS_8;

/// Active Pass 24B Compiler 3.x optimization bitmask from `PEGASUS_P24_OPT`
/// (unset defaults to [`P24_ALL`]; `0` disables all Pass 24B sub-passes;
/// decimal or `0x` hex selects individual sub-passes). Included in `SWITCHES`.
#[inline]
pub fn p24_opt() -> u32 {
    #[cfg(test)]
    if let Some(forced) = P24_OPT_OVERRIDE.with(Cell::get) {
        return forced & P24_ALL;
    }
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| parse_p24_opt(crate::env_var("PEGASUS_P24_OPT").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_p24_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            P24_OPT_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = P24_OPT_OVERRIDE.with(|slot| slot.replace(Some(mask & P24_ALL)));
    let _reset = Reset(prev);
    f()
}

/// Enables dynamic `setMeshOutputCounts` & double-emit elimination for mesh shaders
/// whose `MSG_GS_ALLOC_REQ` provides provably threadgroup-uniform counts dominating
/// all exports. Enabled by default; set `PEGASUS_MS_DYNAMIC_COUNTS=0` to disable.
#[inline]
pub fn ms_dynamic_counts() -> bool {
    #[cfg(test)]
    if let Some(forced) = MS_DYNAMIC_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::env_var("PEGASUS_MS_DYNAMIC_COUNTS")
            .ok()
            .is_none_or(|val| val.trim() != "0")
    })
}

#[cfg(test)]
pub(crate) fn with_ms_dynamic_counts<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            MS_DYNAMIC_OVERRIDE.with(|slot| slot.set(self.0));
        }
    }
    let prev = MS_DYNAMIC_OVERRIDE.with(|slot| slot.replace(Some(enabled)));
    let _reset = Reset(prev);
    f()
}

fn parse_u32_setting(raw: Option<&str>) -> Option<u32> {
    let trimmed = raw?.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse().ok()
    }
}

fn parse_shader_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(bitcode::opt::ALL, |mask| mask & bitcode::opt::ALL)
}

fn parse_p24_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(P24_ALL, |mask| mask & P24_ALL)
}

fn parse_c4_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(C4_ALL, |mask| mask & C4_ALL)
}

fn parse_c41_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(C41_ALL, |mask| mask & C41_ALL)
}

fn parse_c5_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(C5_ALL, |mask| mask & C5_ALL)
}

fn parse_c6_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(C6_ALL, |mask| mask & C6_ALL)
}

fn parse_c61_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(C61_ALL, |mask| mask & C61_ALL)
}

fn parse_tuning_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(TUNING_ALL, |mask| mask & TUNING_ALL)
}

fn parse_corrections_opt(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).map_or(FIX_ALL, |mask| mask & FIX_ALL)
}

#[test]
fn phase3_c61_driver_guards_tuning_and_correction_switches_parse_cleanly() {
    assert_eq!(parse_c61_opt(None), C61_ALL);
    assert_eq!(parse_c61_opt(Some("0")), 0);
    assert_eq!(
        parse_c61_opt(Some("0x55")),
        C61_ANSWERS | C61_LATE_LINES | C61_FOLDS | C61_LEAST_TEXEL
    );
    assert_eq!(parse_c61_opt(Some("0xFFFF")), C61_ALL);
    assert_eq!(with_c61_opt(0, c61_opt), 0);
    assert_eq!(
        with_c61_opt(C61_SHARED_RAYS | C61_AGAIN, c61_opt),
        C61_SHARED_RAYS | C61_AGAIN
    );

    assert_eq!(with_driver_guards(0, driver_guards), 0);
    assert_eq!(with_driver_guards(DG_ALL, driver_guards), DG_ALL);
    assert_eq!(
        with_driver_guards(DG_CROSS_VENDOR, driver_guards),
        DG_MEETS | DG_RECIPROCALS
    );
    assert!(!with_dg_numbers_full(false, dg_numbers_full));
    assert!(with_dg_numbers_full(true, dg_numbers_full));

    assert_eq!(parse_tuning_opt(None), TUNING_ALL);
    assert_eq!(parse_tuning_opt(Some("0")), 0);
    assert_eq!(
        parse_tuning_opt(Some("0x105")),
        TUNING_SUN_MARCH | TUNING_RAY_JOBS | TUNING_ONE_TEXEL
    );
    assert_eq!(
        with_tuning_opt(TUNING_HAIR_SEARCH, tuning_opt),
        TUNING_HAIR_SEARCH
    );

    assert_eq!(parse_corrections_opt(None), FIX_ALL);
    assert_eq!(parse_corrections_opt(Some("0")), 0);
    assert_eq!(
        parse_corrections_opt(Some("0x815")),
        FIX_REFLECTION_TILE | FIX_LAMP_SHADOWS | FIX_UNTRACED_RAYS | FIX_CABLE_RASTER
    );
    assert_eq!(
        with_corrections_opt(FIX_TILE_EDGES, corrections_opt),
        FIX_TILE_EDGES
    );
}

#[test]
fn c6_opt_kill_switch_parses_defaults_hex_and_override() {
    assert_eq!(parse_c6_opt(None), C6_ALL);
    assert_eq!(parse_c6_opt(Some("bad")), C6_ALL);
    assert_eq!(parse_c6_opt(Some("0")), 0);
    assert_eq!(
        parse_c6_opt(Some("0x5")),
        C6_LOAD4_COALESCE | C6_REDUNDANT_RELOAD
    );
    assert_eq!(
        parse_c6_opt(Some("0xA")),
        C6_ARM_HOIST_SINK | C6_DEAD_DESC_MASK
    );
    assert_eq!(parse_c6_opt(Some("0xFF")), C6_ALL);
    assert_eq!(with_c6_opt(0, c6_opt), 0);
    assert_eq!(
        with_c6_opt(C6_LOAD4_COALESCE | C6_DEAD_DESC_MASK, c6_opt),
        C6_LOAD4_COALESCE | C6_DEAD_DESC_MASK
    );
}

#[test]
fn c5_opt_kill_switch_parses_defaults_hex_and_override() {
    assert_eq!(parse_c5_opt(None), C5_ALL);
    assert_eq!(parse_c5_opt(Some("bad")), C5_ALL);
    assert_eq!(parse_c5_opt(Some("0")), 0);
    assert_eq!(
        parse_c5_opt(Some("0x5")),
        C5_CLASS_CONE_V2 | C5_POST_C41_CLEANUP
    );
    assert_eq!(parse_c5_opt(Some("0xFF")), C5_ALL);
    assert_eq!(with_c5_opt(0, c5_opt), 0);
    assert_eq!(
        with_c5_opt(C5_BOOL_SELECT_SIMP | C5_SCALAR_CBV_LICM, c5_opt),
        C5_BOOL_SELECT_SIMP | C5_SCALAR_CBV_LICM
    );
}

#[test]
fn c41_opt_kill_switch_parses_defaults_hex_and_override() {
    assert_eq!(parse_c41_opt(None), C41_ALL);
    assert_eq!(parse_c41_opt(Some("bad")), C41_ALL);
    assert_eq!(parse_c41_opt(Some("0")), 0);
    assert_eq!(
        parse_c41_opt(Some("0x15")),
        C41_FOLD_MESH_W32 | C41_DEMAND_SELECT | C41_MESH_TRIM
    );
    assert_eq!(parse_c41_opt(Some("0xFF")), C41_ALL);
    assert_eq!(with_c41_opt(0, c41_opt), 0);
    assert_eq!(
        with_c41_opt(C41_CLASS_CONE | C41_WAVE_SKIP, c41_opt),
        C41_CLASS_CONE | C41_WAVE_SKIP
    );
}

#[test]
fn c4_opt_kill_switch_parses_defaults_hex_and_override() {
    assert_eq!(parse_c4_opt(None), C4_ALL);
    assert_eq!(parse_c4_opt(Some("bad")), C4_ALL);
    assert_eq!(parse_c4_opt(Some("0")), 0);
    assert_eq!(parse_c4_opt(Some("0x5")), C4_GVN_LICM | C4_CFG_ICACHE);
    assert_eq!(parse_c4_opt(Some("0xFF")), C4_ALL);
    assert_eq!(with_c4_opt(0, c4_opt), 0);
    assert_eq!(
        with_c4_opt(C4_LIVE_COMPRESS | C4_F16_WAVE_ATOMIC, c4_opt),
        0x0A
    );
}

#[test]
fn p24_opt_kill_switch_parses_defaults_hex_and_override() {
    assert_eq!(parse_p24_opt(None), P24_ALL);
    assert_eq!(parse_p24_opt(Some("bad")), P24_ALL);
    assert_eq!(parse_p24_opt(Some("0")), 0);
    assert_eq!(parse_p24_opt(Some("0x15")), 0x15);
    assert_eq!(parse_p24_opt(Some("0XFF")), P24_ALL);
    assert_eq!(parse_p24_opt(Some("64")), P24_CS_CBVS_8);
    assert_eq!(with_p24_opt(0, p24_opt), 0);
    assert_eq!(
        with_p24_opt(P24_T252_BOUNDS | P24_BITCAST_DIET, p24_opt),
        0x09
    );
}

fn parse_loop_limit(raw: Option<&str>) -> u32 {
    parse_u32_setting(raw).unwrap_or(lower::LOOP_LIMIT)
}

#[test]
fn loop_limit_defaults_uncapped_and_honors_override_in_all_builds() {
    assert_eq!(DEFAULT_LOOP_LIMIT, 0);
    for raw in [
        None,
        Some("bad"),
        Some("0"),
        Some("0x0"),
        Some("0x100000000"),
    ] {
        assert_eq!(parse_loop_limit(raw), 0, "{raw:?}");
    }
    assert_eq!(parse_loop_limit(Some("0x20")), 32);
    assert_eq!(parse_loop_limit(Some("64")), 64);
    assert_eq!(parse_loop_limit(Some("15")), 15);
    assert_eq!(with_loop_limit(0, loop_limit), 0);
    assert_eq!(with_loop_limit(64, loop_limit), 64);
    let expected = parse_loop_limit(crate::env_var("PEGASUS_SHADER_LOOP_LIMIT").ok().as_deref());
    assert_eq!(loop_limit(), expected);
    assert_eq!(loop_limit(), expected);
}

/// Computes the 16-byte DXBC header digest over bytes `20..` of `container`,
/// matching D3D12 container validation for replacement shaders.
#[inline]
pub fn container_digest(raw_dxbc: &[u8]) -> [u8; 16] {
    let payload = raw_dxbc.get(20..).unwrap_or(&[]);
    container::hash(payload)
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Fixed descriptor-table entries `(root_slot, table_dword)` accessed
    /// strictly as raw 16-bit half payloads; the host aliases float/signed
    /// 16-bit views at these entries to their unsigned format equivalent.
    pub half_views: Vec<(u8, u32)>, // sorted (root_slot, table_dword)
    /// Count of typed buffer operations lowered via unsigned 16-bit handles.
    pub half_accesses: u32, // diagnostics metric
    /// Wave64-as-2xWave32 LDS synchronization stats `[inserted, elided]`.
    pub lds_meetings: [u32; 2], // [emitted, elided]
    /// Fixed table constant-view reads `(root_slot, dword, static_end_bytes,
    /// dynamic_read_count)` for host bounds diagnostics.
    pub constant_reads: Vec<(u8, u32, u32, u32)>, // (slot, dword, max_static_end, dyn_cnt)
    /// Table entries `(root_slot, entry_idx)` whose [`SLOT_TABLES`] word must
    /// remain a concrete view-heap slot rather than an inline [`BYTES_IN_HEAP`]
    /// offset ([`EVERY_ENTRY`] marks the entire table).
    pub slot_views: Vec<(u8, u32)>, // (root_slot, entry_or_EVERY_ENTRY)
    /// Compiler 3.0 direct `space2` promoted CBVs and texture SRVs/UAVs reflected
    /// from DXIL/PSV0, sorted by `(kind, register)`.
    pub promoted: Vec<PromotedBinding>,
    /// True iff any UAV handle (`props.0 & 0x1000 != 0`) originated outside
    /// statically enumerated `RootType::Table` / `RootType::Descriptor` (e.g.
    /// `RootType::ResourceHeap` dynamic heap index).
    pub writes_resource_heap: bool,
    /// True iff any inline DXR ray-query site resolved a dynamic TLAS directly
    /// from `ResourceDescriptorHeap` (`RootType::ResourceHeap`), requiring host
    /// heap-RTAS residency and `SLOT_SHIFTS` `SHIFT_STRUCTURE` guards.
    pub uses_heap_rtas: bool,
    /// Exact emitted `[lds_dwords x i32]` global size in bytes (`0` when no LDS global emitted).
    #[cfg(test)]
    pub lds_allocated_bytes: u32,
}

/// Wildcard entry index inside [`HostShader::slot_views`] denoting all entries
/// of the referenced descriptor table.
pub const EVERY_ENTRY: u32 = 0xFFFF_FFFF;

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        self.user_data
            .iter()
            .fold(0, |width, word| width.max(word.index + 1))
            .next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _tracy = pegasus_tracy::zone!("shader: translate");
    let dxbc = Container::parse(container)?;
    let native = extract_stage_program(&dxbc)?;
    let ir_prog = crate::spill::build(&native)?;

    // Attempt inline DXR ray-query substitution first; fall back to software walk.
    if let Some(rq_prog) = sites::substituted(&dxbc, &native, &ir_prog) {
        match translate_ir(&dxbc, &native, &rq_prog) {
            Ok(host_shader) => return Ok(host_shader),
            Err(err) => {
                let msg = format!("translated with its walks: {err}");
                sites::note(by_hash::hash(&dxbc), &msg);
            }
        }
    }
    translate_ir(&dxbc, &native, &ir_prog)
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container with `space2` promotion forced OFF (pure `space0`/`space1`
/// baseline interface for fallback, twins, and HLSL replacements).
pub fn translate_baseline(container: &[u8]) -> Result<HostShader, ShaderError> {
    with_baseline_bindings(|| translate(container))
}

/// Translates a pixel shader with an entry quad-sample-mask discard prologue
/// reading [`USER_QUAD_MASK`]. Non-pixel stages translate normally.
pub fn translate_quad_masked(bytes: &[u8]) -> Result<HostShader, ShaderError> {
    with_baseline_bindings(|| lower::with_quad_mask(|| translate(bytes)))
}

/// One pixel-shader input signature semantic parsed from a console `ISG1` part.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PixelInputSemantic {
    /// Uppercase semantic name (e.g. `"TEXCOORD"`, `"COLOR"`, `"SV_POSITION"`).
    pub name_upper: String,
    /// Semantic index (e.g. `0`, `1`, ...).
    pub index: u32,
    /// DXIL system-value kind (`0` for user varyings, non-zero for `SV_*`).
    pub kind: u8,
}

/// Set of input semantics consumed by a pixel shader (`ISG1`), used by Compiler 4.1
/// joined mesh/pixel stage output signature trimming ([`translate_paired_mesh`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PixelInputMask {
    pub semantics: Vec<PixelInputSemantic>,
}

impl PixelInputMask {
    /// Returns `true` if mesh/primitive output `elem` is either a fixed-function
    /// rasterizer system value (`elem.kind != 0`) or consumed by this pixel shader.
    pub(crate) fn keeps_sig(&self, elem: &container::SigElement) -> bool {
        if elem.kind != 0 {
            return true;
        }
        self.semantics.iter().any(|s| {
            s.kind == 0 && s.index == elem.index && s.name_upper.eq_ignore_ascii_case(&elem.name)
        })
    }
}

/// Extracts the input semantic mask from a console pixel-shader DXBC container (`ISG1`).
pub fn pixel_input_mask(ps_container: &[u8]) -> Result<PixelInputMask, ShaderError> {
    let dxbc = Container::parse(ps_container)?;
    let inputs = part_signature(&dxbc, FourCC::ISG1)?;
    let semantics = inputs
        .into_iter()
        .map(|e| PixelInputSemantic {
            name_upper: e.name.to_ascii_uppercase(),
            index: e.index,
            kind: e.kind,
        })
        .collect();
    Ok(PixelInputMask { semantics })
}

/// Translates a console mesh shader while trimming vertex/primitive output attributes
/// not consumed by `ps_inputs` (Pass C41-5, gated by [`C41_MESH_TRIM`]).
pub fn translate_paired_mesh(
    ms_container: &[u8],
    ps_inputs: &PixelInputMask,
) -> Result<HostShader, ShaderError> {
    lower::with_mesh_trim(ps_inputs.clone(), || translate(ms_container))
}

/// Translates a console mesh shader paired with raw console pixel-shader container
/// `ps_container`, trimming unused mesh output attributes automatically.
pub fn translate_mesh_for_pixel(
    ms_container: &[u8],
    ps_container: &[u8],
) -> Result<HostShader, ShaderError> {
    let mask = pixel_input_mask(ps_container)?;
    translate_paired_mesh(ms_container, &mask)
}

/// Translates a pixel shader paired with a mesh shader, enabling the NVIDIA
/// [`USER_ZERO`] root/promoted CBV row-offset guard when targeting NVIDIA
/// (unless explicitly disabled via `PEGASUS_NV_MESH_PS_CBV_FIX=0`).
pub fn translate_mesh_pixel(ps_container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_mesh_ps_paired(|| translate(ps_container))
}

/// Translates a mesh-paired pixel shader with `space2` promotion forced OFF
/// (pure `space0`/`space1` baseline interface).
pub fn translate_mesh_pixel_baseline(ps_container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_mesh_ps_paired(|| translate_baseline(ps_container))
}

/// Translates a mesh-paired pixel shader with an entry quad-sample-mask discard
/// prologue reading [`USER_QUAD_MASK`].
pub fn translate_mesh_pixel_quad_masked(ps_container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_mesh_ps_paired(|| translate_quad_masked(ps_container))
}

/// Synthesizes a minimal depth/stencil-only pixel shader that reads `SV_Position`
/// matching the upstream stage's `OSG1` layout and discards masked-out quad pixels.
pub fn quad_mask_ps(upstream_dxbc: &[u8]) -> Result<HostShader, ShaderError> {
    let parsed = Container::parse(upstream_dxbc)?;
    let mut pos_elem = part_signature(&parsed, FourCC::OSG1)?
        .into_iter()
        .find(|elem| elem.kind == 3)
        .ok_or(ShaderError::Malformed(
            "upstream stage exports no SV_Position",
        ))?;
    pos_elem.interp = 4;
    pos_elem.usage = 0;

    let mut sh = shader::Shader::new(true);
    sh.inputs = vec![pos_elem];
    sh.user_data = 1;
    let entry_blk = sh.entry;
    let ud_handle = sh.user_data_handle();
    let row0 = sh.m.i32(0);
    let cbuf_row = sh.op(
        entry_blk,
        "cbufferLoadLegacy.i32",
        bitcode::Attr::ReadOnly,
        sh.t.cbuf_ret,
        59,
        &[ud_handle, row0],
    );
    let mask_word = sh.m.extract(entry_blk, cbuf_row, 0);
    sh.kill_by_quad_mask(entry_blk, 0, mask_word);
    sh.m.terminate(entry_blk, bitcode::Term::Ret);

    let ud_binding = UserData {
        index: 0,
        slot: 0,
        root: RootType::Other(USER_QUAD_MASK),
        dword: 0,
    };
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: sh.finish(),
        user_data: vec![ud_binding],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::with_capacity(0),
        half_accesses: 0u32,
        constant_reads: Vec::with_capacity(0),
        slot_views: Vec::with_capacity(0),
        lds_meetings: [0, 0],
        promoted: Vec::new(),
        writes_resource_heap: false,
        uses_heap_rtas: false,
        #[cfg(test)]
        lds_allocated_bytes: 0,
    })
}

/// Extracts the primary VS/PS/CS/MS native GFX10 program from a parsed container.
pub(super) fn extract_stage_program(dxbc: &Container) -> Result<NativeProgram, ShaderError> {
    // Keep container order when several supported stages are present.
    for program in crate::native_programs_from_container(dxbc)? {
        match program.stage {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => continue,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs => return Ok(program),
        }
    }
    Err(ShaderError::Unsupported {
        offset: 0,
        what: "a container without a vertex, pixel, compute or mesh program",
    })
}

/// Reports whether translating `bytes` produces diagnostics-specific DXIL
/// (currently true only for shaders with counted candidate ray-query sites).
pub fn differs_by_diagnostics(bytes: &[u8]) -> bool {
    if !sites::counted() {
        return false;
    }
    Container::parse(bytes).is_ok_and(|dxbc| sites::has_bodies(by_hash::hash(&dxbc)))
}

thread_local! {
    /// Error captured when a pixel shader fell back from live-quad kill handling.
    static LIVE_QUAD_FALLBACK_ERR: Cell<Option<ShaderError>> = const { Cell::new(None) };
}

/// Translates built IR, falling back to eager-kill mode if whole-quad kill
/// structuring fails for a pixel shader.
pub(crate) fn translate_ir(
    dxbc: &Container,
    native: &NativeProgram,
    prog: &ir::Program,
) -> Result<HostShader, ShaderError> {
    LIVE_QUAD_FALLBACK_ERR.with(|slot| slot.set(None));
    if !matches!(native.stage, HwStage::Ps) {
        return structure::without_live_quads(|| lower_structured(dxbc, native, prog));
    }
    match lower_structured(dxbc, native, prog) {
        Err(first_err) if !structure::live_quad_sources(prog).is_empty() => {
            LIVE_QUAD_FALLBACK_ERR.with(|slot| slot.set(Some(first_err)));
            structure::without_live_quads(|| lower_structured(dxbc, native, prog))
        }
        outcome => outcome,
    }
}

/// Consumes and returns the error recorded if the previous translation on this
/// thread fell back from live-quad kill lowering.
#[inline]
pub fn live_quads_fell_back() -> Option<ShaderError> {
    LIVE_QUAD_FALLBACK_ERR.with(Cell::take)
}

/// Returns `[quad_exit_kills, helper_preserved_kills]` recorded by the last
/// emission on this thread.
#[inline]
pub fn live_quads_lowered() -> [u32; 2] {
    crate::emit::lower::take_live_quads()
}

/// Counts pixel-shader kill mask operations whose result feeds `s_wqm` and
/// whose SCC drives an `s_cbranch_scc*` branch.
pub fn live_quad_kills(bytes: &[u8]) -> usize {
    let program = || {
        let dxbc = Container::parse(bytes).ok()?;
        let native = extract_stage_program(&dxbc).ok()?;
        if native.stage != HwStage::Ps {
            return None;
        }
        crate::spill::build(&native).ok()
    };
    let Some(prog) = program() else { return 0 };
    let wqm_sources = structure::live_quad_sources(&prog);
    let mut branched_sccs = HashSet::new();
    for blk in &prog.blocks {
        for inst in &blk.insts {
            if inst.name().starts_with("s_cbranch_scc")
                && let Some(scc) = inst.read(ir::Reg::Scc)
            {
                branched_sccs.insert(scc);
            }
        }
    }
    let mut kill_cnt = 0usize;
    for blk in &prog.blocks {
        for inst in &blk.insts {
            let feeds_branch = inst
                .write(ir::Reg::Scc)
                .is_some_and(|scc| branched_sccs.contains(&scc));
            let writes_wqm_src = inst
                .writes
                .iter()
                .any(|&(reg, val)| matches!(reg, ir::Reg::S(_)) && wqm_sources.contains(&val));
            if feeds_branch && writes_wqm_src {
                kill_cnt += 1;
            }
        }
    }
    kill_cnt
}

/// Reports cross-lane read counts `[pixel_quad_reads, compute_deriv_samples,
/// wave64_bpermute]` for `bytes`, or `[0; 3]` on parse/build failure.
pub fn lane_reads(bytes: &[u8]) -> [usize; 3] {
    let Ok(dxbc) = Container::parse(bytes) else {
        return [0; 3];
    };
    let Ok(native) = extract_stage_program(&dxbc) else {
        return [0; 3];
    };
    let Ok(prog) = crate::spill::build(&native) else {
        return [0; 3];
    };
    lower::lane_reads(&prog, native.stage, native.wave64)
}

fn lower_structured(
    dxbc: &Container,
    native: &NativeProgram,
    prog: &ir::Program,
) -> Result<HostShader, ShaderError> {
    // Structure first so resource tracking can query lane-divergent control flow.
    let st_res = structure::structure(prog);
    let tracked = resource::track(prog, &native.layout, native.stage, st_res.as_ref().ok())?;
    let raised_io = io::raise(prog, native)?;
    let st = st_res?;
    emit(dxbc, native, prog, &st, &raised_io, &tracked)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let _tracy = pegasus_tracy::zone!("shader: emit");
    let driver = EmitDriver {
        c,
        native,
        p,
        st,
        io,
        res,
    };
    ir::with_gone(by_hash::stripped_gone(c), || match driver.run_all_forms() {
        Err(ShaderError::Unsupported { what: reason, .. }) if reason == lower::ONLY_DATA => {
            lower::with_measured_descriptors(|| driver.run_all_forms())
        }
        result => result,
    })
}

/// Pre-analyzed transformed IR variant used during Wave64-on-Wave32 recovery.
struct PreparedVariant {
    ir: ir::Program,
    st: structure::Structured,
    io: io::Io,
    res: resource::Resources,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WidenResourceMode {
    WidenedCfg,
    PerLaneCfg,
}

#[cfg(test)]
thread_local! {
    /// Count of branches widened by the most recent [`EmitDriver::widen_from`] run.
    pub(super) static WIDENED: Cell<usize> = const { Cell::new(0) };
}

type EmitOutcome = Result<(HostShader, Option<u32>), ShaderError>;

fn fits_wave32(outcome: &EmitOutcome) -> bool {
    matches!(outcome, Ok((_, wave)) if *wave != Some(64))
}

/// Coordinates per-hash lowering rules, Wave64-to-Wave32 recovery forms,
/// branch widening, split-join retries, and constant-edge threading.
struct EmitDriver<'a> {
    c: &'a Container<'a>,
    native: &'a NativeProgram,
    p: &'a ir::Program,
    st: &'a structure::Structured,
    io: &'a io::Io,
    res: &'a resource::Resources,
}

impl EmitDriver<'_> {
    fn prepare_variant(&self, candidate: Option<ir::Program>) -> Option<PreparedVariant> {
        let ir = candidate?;
        let st = structure::structure(&ir).ok()?;
        let io = io::raise(&ir, self.native).ok()?;
        let res = resource::track(&ir, &self.native.layout, self.native.stage, Some(&st)).ok()?;
        Some(PreparedVariant { ir, st, io, res })
    }

    fn emit_variant(&self, var: &PreparedVariant) -> EmitOutcome {
        emit_program(self.c, self.native, &var.ir, &var.st, &var.io, &var.res)
    }

    fn emit_baseline(&self) -> EmitOutcome {
        emit_program(self.c, self.native, self.p, self.st, self.io, self.res)
    }

    fn run_all_forms(&self) -> Result<HostShader, ShaderError> {
        let _ = lower::take_needs();
        let _ = lower::take_live_quads();

        let _guard_rules = by_hash::enter(by_hash::rules(self.c));
        let _guard_hash = by_hash::enter_hash(by_hash::hash(self.c));
        let _guard_lowering = by_hash::enter_lowering(by_hash::lowering(self.c));

        let hash_rule = by_hash::rule(self.c);
        let wave64_on_32_cs =
            self.native.stage == HwStage::Cs && self.native.wave64 && host_uses_wave32();

        // Early local-waves path for shaders explicitly assigned `Rule::LocalWaves`.
        if hash_rule == Some(by_hash::Rule::LocalWaves)
            && wave64_on_32_cs
            && lower::wave_local(self.p, self.st).is_ok()
        {
            let attempt = lower::with_local_waves(|| self.emit_baseline());
            if let Ok((shader, wave)) = attempt
                && wave != Some(64)
            {
                return Ok(shader);
            }
        }

        let baseline = self.emit_baseline();
        let needs_wave32_recovery = match &baseline {
            Ok((_, Some(64))) => true,
            Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
            _ => false,
        };
        let disallow_approx = matches!(
            &baseline,
            Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE
        );

        if needs_wave32_recovery
            && wave64_on_32_cs
            && let Some(recovered) = self.recover_wave32_compute(hash_rule, disallow_approx)
        {
            return Ok(recovered);
        }

        // Recover native-width compute shaders (e.g. AMD Wave64, or native Wave32 shaders
        // needing intra-wave LDS convergence) blocked on whole-wave convergence.
        let single_wave_group = matches!(
            self.native.io,
            StageIo::Cs(cs) if cs.threads.iter().product::<u32>() <= 32
        );
        if self.native.stage == HwStage::Cs
            && (!wave64_on_32_cs || single_wave_group)
            && matches!(
                &baseline,
                Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what)
            )
            && let Some(recovered) = self.recover_native_wave_compute()
        {
            return Ok(recovered);
        }

        // If irreducible intra-wave LDS divergence could not be widened, fall back to
        // converged-only LDS barriers and still feed the outcome into `LANE_MASK` recovery.
        let baseline = match baseline {
            Err(ShaderError::Unsupported { what, .. })
                if self.native.stage == HwStage::Cs && what == lower::INTRA_WAVE_LDS_DIVERGENT =>
            {
                lower::with_divergent_intra_wave_lds(|| self.emit_baseline())
            }
            other => other,
        };

        // Recover compute shaders blocked on divergent lane-mask/descriptor joins.
        let resolved = match baseline {
            Err(ShaderError::Unsupported { what, .. })
                if self.native.stage == HwStage::Cs && what == lower::LANE_MASK =>
            {
                let needs = lower::take_needs();
                let seed_branches = if needs.is_empty() {
                    Vec::new()
                } else {
                    lower::branches_around_of(self.p, self.st, self.res, &needs).unwrap_or_default()
                };
                match self.widen_from(
                    self.p,
                    WidenResourceMode::WidenedCfg,
                    seed_branches,
                    Some((self.st, self.io, self.res)),
                ) {
                    Ok(ok_res) => Ok(ok_res),
                    Err(_) => match lower::with_split_joins(|| self.emit_baseline()) {
                        Err(ShaderError::Unsupported { what, .. })
                            if what == lower::INTRA_WAVE_LDS_DIVERGENT =>
                        {
                            if let Some(recovered) =
                                lower::with_split_joins(|| self.recover_native_wave_compute())
                            {
                                return Ok(recovered);
                            }
                            lower::with_split_joins(|| {
                                lower::with_divergent_intra_wave_lds(|| self.emit_baseline())
                            })
                        }
                        other => other,
                    },
                }
            }
            other => other,
        };

        let host_result = resolved.map(|(shader, _)| shader);
        if !matches!(host_result, Err(ShaderError::Unsupported { .. })) {
            return host_result;
        }

        // Last resort: constant-edge threading to disentangle mutually exclusive paths.
        let edges = threading::constant_edges(self.p, self.st);
        if edges.is_empty() {
            return host_result;
        }
        let threaded_ir = ir::thread_edges(self.p, &edges)?;
        let threaded_st = structure::structure(&threaded_ir)?;
        let threaded_io = io::raise(&threaded_ir, self.native)?;
        let threaded_res = resource::track(
            &threaded_ir,
            &self.native.layout,
            self.native.stage,
            Some(&threaded_st),
        )?;
        let threaded_out = match emit_program(
            self.c,
            self.native,
            &threaded_ir,
            &threaded_st,
            &threaded_io,
            &threaded_res,
        ) {
            Err(ShaderError::Unsupported { what: reason, .. }) if reason == lower::LANE_MASK => {
                lower::with_split_joins(|| {
                    emit_program(
                        self.c,
                        self.native,
                        &threaded_ir,
                        &threaded_st,
                        &threaded_io,
                        &threaded_res,
                    )
                })
            }
            outcome => outcome,
        };
        threaded_out.map(|(shader, _)| shader)
    }

    fn recover_wave32_compute(
        &self,
        hash_rule: Option<by_hash::Rule>,
        disallow_approx: bool,
    ) -> Option<HostShader> {
        let initial_tuple = Some((self.st, self.io, self.res));

        if hash_rule == Some(by_hash::Rule::LanePairs) {
            let paired = self.emit_lane_pairs();
            if fits_wave32(&paired) {
                return paired.ok().map(|(s, _)| s);
            }
        }

        if hash_rule == Some(by_hash::Rule::WaveWide) {
            let widened = self.widen(self.p, WidenResourceMode::WidenedCfg, initial_tuple);
            if fits_wave32(&widened) {
                return widened.ok().map(|(s, _)| s);
            }
        }

        if hash_rule == Some(by_hash::Rule::WaveWideMade) {
            let widened = lower::with_made(|| {
                self.widen(self.p, WidenResourceMode::WidenedCfg, initial_tuple)
            });
            if fits_wave32(&widened) {
                return widened.ok().map(|(s, _)| s);
            }
        }

        // Try stripped early-out and shallow skip-eliminated forms.
        let shallow_variants = [
            self.prepare_variant(ir::without_early_outs(self.p)),
            self.prepare_variant(ir::without_skips(self.p, false)),
        ];
        for variant in shallow_variants.iter().flatten() {
            let attempt = self.emit_variant(variant);
            if fits_wave32(&attempt) {
                return attempt.ok().map(|(s, _)| s);
            }
        }

        let mut deep_variant: Option<Option<PreparedVariant>> = None;
        let matches_idiom =
            |prog: &ir::Program, st: &structure::Structured| lower::wave_local(prog, st).is_ok();

        // Exact forms first (idiom-exact local waves, deep skip removal, console
        // branches), then approximate local-wave fallbacks.
        for require_exact_idiom in [true, false] {
            if !require_exact_idiom {
                let deep = deep_variant
                    .get_or_insert_with(|| self.prepare_variant(ir::without_skips(self.p, true)));
                if let Some(var) = deep.as_ref() {
                    let attempt = self.emit_variant(var);
                    if fits_wave32(&attempt) {
                        return attempt.ok().map(|(s, _)| s);
                    }
                }
                if hash_rule == Some(by_hash::Rule::ConsoleBranches) {
                    let attempt = lower::with_console_branches(|| {
                        self.widen(self.p, WidenResourceMode::PerLaneCfg, None)
                    });
                    if fits_wave32(&attempt) {
                        return attempt.ok().map(|(s, _)| s);
                    }
                }
            }

            if disallow_approx {
                continue;
            }

            if matches_idiom(self.p, self.st) == require_exact_idiom {
                let attempt = lower::with_local_waves(|| self.emit_baseline());
                if fits_wave32(&attempt) {
                    return attempt.ok().map(|(s, _)| s);
                }
            }
            for variant in shallow_variants.iter().flatten() {
                if matches_idiom(&variant.ir, &variant.st) == require_exact_idiom {
                    let attempt = lower::with_local_waves(|| self.emit_variant(variant));
                    if fits_wave32(&attempt) {
                        return attempt.ok().map(|(s, _)| s);
                    }
                }
            }
        }

        if !disallow_approx {
            for variant in shallow_variants.iter().flatten() {
                let attempt = lower::with_local_waves_any(|| self.emit_variant(variant));
                if fits_wave32(&attempt) {
                    return attempt.ok().map(|(s, _)| s);
                }
            }
            let attempt = lower::with_local_waves_any(|| self.emit_baseline());
            if fits_wave32(&attempt) {
                return attempt.ok().map(|(s, _)| s);
            }
        }

        // Final resort: iteratively widen divergent branches around barrier sites.
        let deep = deep_variant
            .get_or_insert_with(|| self.prepare_variant(ir::without_skips(self.p, true)));
        let candidate_irs = [
            deep.as_ref().map(|v| &v.ir),
            shallow_variants[1].as_ref().map(|v| &v.ir),
            shallow_variants[0].as_ref().map(|v| &v.ir),
            Some(self.p),
        ];
        if let Some(chosen_ir) = candidate_irs.into_iter().flatten().next() {
            let reuse_initial =
                std::ptr::eq(chosen_ir, self.p).then_some((self.st, self.io, self.res));
            let attempt = self.widen(chosen_ir, WidenResourceMode::WidenedCfg, reuse_initial);
            if fits_wave32(&attempt) {
                return attempt.ok().map(|(s, _)| s);
            }
        }
        if hash_rule != Some(by_hash::Rule::LanePairs) {
            let paired = self.emit_lane_pairs();
            if fits_wave32(&paired) {
                return paired.ok().map(|(s, _)| s);
            }
        }
        None
    }

    /// Recovers a native-width compute shader (e.g. Wave64 on AMD RDNA 2/3/4) blocked on
    /// whole-wave convergence by widening only the divergent branches enclosing required sites
    /// (falling back to exact early-out / skip predication when a branch cannot be widened).
    fn recover_native_wave_compute(&self) -> Option<HostShader> {
        let needs = lower::take_needs();
        if !needs.is_empty() {
            let seed_branches =
                lower::branches_around_of(self.p, self.st, self.res, &needs).unwrap_or_default();
            if !seed_branches.is_empty()
                && let Ok((shader, _)) = self.widen_from(
                    self.p,
                    WidenResourceMode::WidenedCfg,
                    seed_branches,
                    Some((self.st, self.io, self.res)),
                )
            {
                return Some(shader);
            }
        }
        for candidate in [
            ir::without_early_outs(self.p),
            ir::without_skips(self.p, false),
            ir::without_skips(self.p, true),
        ] {
            let Some(var) = self.prepare_variant(candidate) else {
                continue;
            };
            if let Ok((shader, _)) = self.widen(
                &var.ir,
                WidenResourceMode::WidenedCfg,
                Some((&var.st, &var.io, &var.res)),
            ) {
                return Some(shader);
            }
        }
        None
    }

    fn widen(
        &self,
        prog: &ir::Program,
        res_mode: WidenResourceMode,
        initial: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
    ) -> EmitOutcome {
        self.widen_from(prog, res_mode, Vec::new(), initial)
    }

    /// Iteratively promotes lane-mask branches guarding cross-half exchange
    /// sites into wave-wide branches (`structure::structure_wide`). Restricted
    /// to single-wave (64-thread) groups when running Wave64 on Wave32 hosts.
    fn widen_from(
        &self,
        prog: &ir::Program,
        res_mode: WidenResourceMode,
        seed_branches: Vec<usize>,
        initial: Option<(&structure::Structured, &io::Io, &resource::Resources)>,
    ) -> EmitOutcome {
        const MULTI_WAVE_ERR: ShaderError = ShaderError::Unsupported {
            offset: 0,
            what: "wave-wide branches in a thread group of several console waves",
        };
        let split_wave64 = self.native.wave64 && host_uses_wave32();
        match self.native.io {
            StageIo::Cs(_) if !split_wave64 => {}
            StageIo::Cs(cs) if cs.threads.iter().product::<u32>() <= 64 => {}
            _ => return Err(MULTI_WAVE_ERR),
        }

        let mut wide_set: HashSet<usize> = seed_branches.into_iter().collect();
        let fixed_per_lane_res = if res_mode == WidenResourceMode::PerLaneCfg {
            let base_st = structure::structure(prog)?;
            Some(resource::track(
                prog,
                &self.native.layout,
                self.native.stage,
                Some(&base_st),
            )?)
        } else {
            None
        };

        let mut reusable_round0 =
            initial.filter(|_| res_mode == WidenResourceMode::WidenedCfg && wide_set.is_empty());

        loop {
            let (owned_st, owned_io, owned_res);
            let (cur_st, cur_io, cur_res) = if let Some(cached) = reusable_round0.take() {
                cached
            } else {
                owned_st = structure::structure_wide(prog, &wide_set)?;
                owned_io = io::raise(prog, self.native)?;
                let res_ref = if let Some(fixed_res) = fixed_per_lane_res.as_ref() {
                    fixed_res
                } else {
                    owned_res = resource::track(
                        prog,
                        &self.native.layout,
                        self.native.stage,
                        Some(&owned_st),
                    )?;
                    &owned_res
                };
                (&owned_st, &owned_io, res_ref)
            };

            lower::take_needs();
            let outcome = emit_program(self.c, self.native, prog, cur_st, cur_io, cur_res);
            let pending_needs = lower::take_needs();

            let blocked_on_convergence = match &outcome {
                Err(ShaderError::Unsupported { what, .. }) => {
                    lower::needs_every_lane(what)
                        || (*what == lower::LANE_MASK && !pending_needs.is_empty())
                }
                Ok((_, Some(64))) => !pending_needs.is_empty(),
                _ => false,
            };

            if !blocked_on_convergence {
                if lower::made_lowering_active() && outcome.is_ok() {
                    let leaked = lower::scalar_escapes(prog, cur_st);
                    if leaked.is_none_or(|list| !list.is_empty()) {
                        return Err(ShaderError::Unsupported {
                            offset: 0,
                            what: "scalar defined under partial lanes escapes to full wave",
                        });
                    }
                }
                #[cfg(test)]
                WIDENED.set(wide_set.len());
                return outcome;
            }

            let extra_branches: Vec<usize> =
                lower::branches_around_of(prog, cur_st, cur_res, &pending_needs)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|blk| !wide_set.contains(blk))
                    .collect();
            if extra_branches.is_empty() {
                #[cfg(test)]
                WIDENED.set(wide_set.len());
                return outcome;
            }
            wide_set.extend(extra_branches);
        }
    }

    /// Lowers a Wave64 LDS-free compute program by widening every lane-mask
    /// branch and pairing console lanes `(n, n + 32)` per host Wave32 thread.
    fn emit_lane_pairs(&self) -> EmitOutcome {
        let base_st = structure::structure(self.p)?;
        let all_lane_branches: HashSet<usize> = (0..self.p.blocks.len())
            .filter(|&blk| base_st.wave_any.get(blk).copied().flatten().is_some())
            .collect();
        let widened_st = structure::structure_wide(self.p, &all_lane_branches)?;
        let raised_io = io::raise(self.p, self.native)?;
        let tracked_res = resource::track(
            self.p,
            &self.native.layout,
            self.native.stage,
            Some(&widened_st),
        )?;
        lower::take_needs();
        let paired_res = lower::with_lane_pairs(|| {
            emit_program(
                self.c,
                self.native,
                self.p,
                &widened_st,
                &raised_io,
                &tracked_res,
            )
        });
        lower::take_needs();
        paired_res
    }
}

/// Bitmask extracting a mesh corner vertex index from packed primitive exports:
/// 9-bit (`0x1FF`) strips the hardware edge flag when `PEGASUS_MESH_EDGE_FLAGS=1`;
/// otherwise retains all 10 bits (`0x3FF`).
#[inline]
fn mesh_corner_bits() -> u32 {
    static STRIP_EDGE_BIT: OnceLock<bool> = OnceLock::new();
    let strip = *STRIP_EDGE_BIT
        .get_or_init(|| crate::env_var_os("PEGASUS_MESH_EDGE_FLAGS").is_some_and(|v| v == "1"));
    if strip { 0x01FF } else { 0x03FF }
}

/// A missing signature is empty. Propagate parse failures for a present part.
fn part_signature(c: &Container, part: FourCC) -> Result<Vec<container::SigElement>, ShaderError> {
    c.part(part)
        .map_or_else(|| Ok(Vec::new()), |chunk| signature(chunk.data))
}

/// Modes shared by vertex outputs and rectangle geometry inputs.
fn varying_mode(e: &container::SigElement) -> u8 {
    match (e.kind, e.comp) {
        (3, _) => 4,
        (0 | 6 | 7, 9) => 2,
        (0, _) => 1,
        _ => 0,
    }
}

fn interpolate(
    elements: &mut [container::SigElement],
    psv: Option<&[u8]>,
    pixel: bool,
    conservative_depth: bool,
) {
    let modes = psv.and_then(|bytes| read_psv_interp_modes(bytes, pixel));
    for e in elements {
        let declared = modes
            .as_ref()
            .and_then(|table| table.get(&PsvSigKey::from_sig_element(e)))
            .copied()
            .filter(|&mode| mode != 0);
        let mode = declared.unwrap_or_else(|| match e.kind {
            13 => 1, // Front face must be constant, including on AMD.
            28 => 2, // Barycentrics can be refined by a read in lower.
            _ => varying_mode(e),
        });
        // Conservative depth requires centroid or sample position.
        e.interp = if conservative_depth && e.kind == 3 && mode != 7 {
            5
        } else {
            mode
        };
    }
}

/// PSV runtime info v2 records the original X size. Without it the lane
/// count already includes padding, so use that value directly.
fn mesh_stride(io: &StageIo, psv: Option<&[u8]>) -> u32 {
    use crate::dxbc::u32_at;
    let StageIo::Ms(mesh) = io else { return 0 };
    let x = psv.and_then(|bytes| {
        if u32_at(bytes, 0).ok()? < 48 {
            return None;
        }
        u32_at(bytes, 40).ok()
    });
    match x {
        Some(threads) => threads.max(mesh.max_vertices).max(mesh.max_primitives),
        None => mesh.threads,
    }
}

/// Lowering assigns one comparison bit per slot, low bit first. Identical
/// words can occupy distinct slots for regular and comparison sampling.
fn static_samplers(words: &[[u32; 4]], mut comparisons: u64) -> Vec<StaticSampler> {
    let mut descriptors = Vec::with_capacity(words.len());
    for &raw in words {
        let mut sampler = StaticSampler::from_words(raw);
        if comparisons & 1 != 0 {
            sampler.filter |= 0x80;
        }
        descriptors.push(sampler);
        comparisons >>= 1;
    }
    descriptors
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> EmitOutcome {
    let mut inputs = part_signature(c, FourCC::ISG1)?;
    let mut outputs = part_signature(c, FourCC::OSG1)?;
    let psv = c.part(FourCC::PSV0).map(|part| part.data);
    if native.stage == HwStage::Ps {
        let conservative = outputs.iter().any(|e| matches!(e.kind, 18 | 19));
        interpolate(&mut inputs, psv, true, conservative);
    } else {
        interpolate(&mut outputs, psv, false, false);
    }

    // Primitive ID and culling are implicit in the console primitive export.
    let mut prims = part_signature(c, FourCC::PSG1)?;
    prims.retain_mut(|e| {
        e.interp = 1;
        !matches!(e.kind, 10 | 30)
    });
    let rts_samplers = c
        .part(FourCC::RTS0)
        .map(|part| sampler::parse_rts0_static_samplers(part.data))
        .unwrap_or_default();
    let lower_inputs = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride: mesh_stride(&native.io, psv),
        rts_samplers,
    };
    let lowered = lower::with_idle_lds_reads(by_hash::idle_lds_reads(c), || {
        lower::with_unwritten_lds(by_hash::unwritten_lds(c), || lower::lower(&lower_inputs))
    })?;
    let wave_size = lowered.wave_size;
    // The resources are borrowed across lowering retries. Snapshot the binding
    // tables only on success, retaining descriptor order and duplicate views.
    let root_indexed_views = Vec::from(res.root_indexed_views.as_slice());
    let mut static_samplers = static_samplers(&lowered.samplers, lowered.cmp_samplers);
    for (slot, mut desc) in lowered.direct_samplers {
        if slot < static_samplers.len() {
            if lowered.cmp_samplers & (1u64 << slot) != 0 {
                desc.filter |= 0x80;
            }
            static_samplers[slot] = desc;
        }
    }
    let shader = HostShader {
        stage: native.stage,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        static_samplers,
        samplers: lowered.samplers,
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views,
        half_views: lowered.half_views,
        half_accesses: lowered.half_accesses,
        lds_meetings: lowered.lds_meetings,
        constant_reads: lowered.constant_reads,
        slot_views: lowered.slot_views,
        promoted: lowered.promoted,
        writes_resource_heap: lowered.writes_resource_heap,
        uses_heap_rtas: lowered.uses_heap_rtas,
        #[cfg(test)]
        lds_allocated_bytes: lowered.lds_allocated_bytes,
    };
    Ok((shader, wave_size))
}

/// Key identifying a signature element inside a DXBC `PSV0` element table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PsvSigKey {
    Allocated { row: u32, col: u8 },
    Unallocated { semantic_kind: u8 },
}

impl PsvSigKey {
    fn from_sig_element(elem: &container::SigElement) -> Self {
        match elem.row {
            Some(row) => Self::Allocated { row, col: elem.col },
            None => Self::Unallocated {
                semantic_kind: elem.kind,
            },
        }
    }
}

/// Bounds-checked binary cursor for parsing DXBC `PSV0` metadata sections.
struct PsvCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PsvCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u32(&mut self) -> Option<u32> {
        let val = crate::dxbc::u32_at(self.buf, self.pos).ok()?;
        self.pos = self.pos.checked_add(4)?;
        Some(val)
    }

    fn skip(&mut self, len: usize) -> Option<()> {
        let next = self.pos.checked_add(len)?;
        if next > self.buf.len() {
            return None;
        }
        self.pos = next;
        Some(())
    }

    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }
}

/// Extracts per-element interpolation modes from a console container's `PSV0`
/// signature-element section (`want_inputs`: input vs output signature slice).
fn read_psv_interp_modes(bytes: &[u8], want_inputs: bool) -> Option<HashMap<PsvSigKey, u8>> {
    let mut cur = PsvCursor::new(bytes);
    let runtime_info_size = cur.read_u32()? as usize;
    if runtime_info_size < 36 || 4usize.checked_add(runtime_info_size)? > bytes.len() {
        return None;
    }
    let input_count = usize::from(*bytes.get(32)?);
    let output_count = usize::from(*bytes.get(33)?);
    cur.skip(runtime_info_size)?;

    let binding_count = cur.read_u32()? as usize;
    if binding_count > 0 {
        let binding_stride = cur.read_u32()? as usize;
        cur.skip(binding_count.checked_mul(binding_stride)?)?;
    }
    let string_table_bytes = cur.read_u32()? as usize;
    cur.skip(string_table_bytes)?;
    let semantic_index_count = cur.read_u32()? as usize;
    cur.skip(semantic_index_count.checked_mul(4)?)?;

    if cur.at_end() {
        return Some(HashMap::new());
    }

    let elem_stride = cur.read_u32()? as usize;
    if elem_stride < 14 {
        return None;
    }
    let (first_elem, elem_count) = if want_inputs {
        (0usize, input_count)
    } else {
        (input_count, output_count)
    };
    let last_elem = first_elem.checked_add(elem_count)?;
    let table_start = cur.pos;
    if table_start.checked_add(last_elem.checked_mul(elem_stride)?)? > bytes.len() {
        return None;
    }

    let mut modes = HashMap::with_capacity(elem_count);
    for idx in first_elem..last_elem {
        let rec_off = table_start + idx * elem_stride;
        let rec = &bytes[rec_off..rec_off + elem_stride];
        let is_allocated = ((rec[10] >> 6) & 1) != 0;
        let key = if is_allocated {
            PsvSigKey::Allocated {
                row: u32::from(rec[9]),
                col: (rec[10] >> 4) & 3,
            }
        } else {
            PsvSigKey::Unallocated {
                semantic_kind: rec[11],
            }
        };
        modes.insert(key, rec[13]);
    }
    Some(modes)
}

/// Signature rows are fixed width, but names are offsets into the entire
/// part. Decode one row at a time so the first bad field wins even when
/// a later row is missing.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut rows = part.get(base..).unwrap_or_default();
    let mut elements = Vec::with_capacity(count.min(rows.len() / 32));
    for _ in 0..count {
        let name_at = u32_at(rows, 4)? as usize;
        let Some((_, names)) = part.split_at_checked(name_at) else {
            return Err(ShaderError::Malformed("signature name out of bounds"));
        };
        let name = names.split(|&byte| byte == 0).next().unwrap_or_default();
        let (row, rest) = rows
            .split_at_checked(32)
            .ok_or(ShaderError::Malformed("truncated"))?;
        elements.push(decode_element(row, name)?);
        rows = rest;
    }
    Ok(elements)
}

fn decode_element(row: &[u8], name: &[u8]) -> Result<container::SigElement, ShaderError> {
    use crate::dxbc::u32_at;
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if u32_at(row, 28)? != 0 {
        return Err(unsupported("a minimum-precision signature element"));
    }
    if u32_at(row, 0)? != 0 {
        return Err(unsupported("a signature element of another stream"));
    }
    let kind = match u32_at(row, 12)? {
        0 => 0,
        1 => 3,
        2 => 6,
        3 => 7,
        4 => 4,
        5 => 5,
        6 => 1,
        7 => 10,
        8 => 2,
        9 => 13,
        10 => 12,
        64 => 16,
        65 => 17,
        66 => 14,
        67 => 19,
        68 => 18,
        69 => 20,
        70 => 15,
        23 => 28, // barycentrics
        25 => 30, // cull primitive
        _ => return Err(unsupported("a system value in the signature")),
    };

    // Packed halves use a 32-bit component at the stage boundary. Front
    // face always travels as uint, even for an unspecified source type.
    let raw = u32_at(row, 16)?;
    let comp = if kind == 13 {
        5
    } else {
        match raw {
            1 | 4 => 5,
            2 | 5 => 4,
            3 | 6 => 9,
            0 => return Err(unsupported("a signature element of unknown type")),
            _ => return Err(unsupported("a 64-bit signature element")),
        }
    };
    let register = u32_at(row, 20)?;
    let mask = row[24];
    Ok(container::SigElement {
        name: String::from_utf8_lossy(name).into_owned(),
        index: u32_at(row, 8)?,
        kind,
        comp,
        interp: 0,
        row: (register != u32::MAX).then_some(register),
        col: mask.trailing_zeros().min(3) as u8,
        cols: mask.count_ones().max(1) as u8,
        usage: 0,
        half: (4..=6).contains(&raw),
    })
}

#[cfg(test)]
mod signature_tests {
    use super::*;

    #[test]
    fn malformed_or_missing_program_has_no_live_quad_kills() {
        assert_eq!(live_quad_kills(b"DXBC"), 0);
        assert_eq!(live_quad_kills(&container::build(&[])), 0);
    }

    #[test]
    fn first_row_errors_precede_missing_rows() {
        let mut part = [0u8; 40];
        part[..4].copy_from_slice(&2u32.to_le_bytes());
        part[4..8].copy_from_slice(&8u32.to_le_bytes());
        part[8] = 1; // stream
        part[12] = 41; // name beyond the part
        part[36] = 1; // minimum precision
        assert_eq!(
            signature(&part),
            Err(ShaderError::Malformed("signature name out of bounds"))
        );
        part[12] = 40; // empty name
        assert_eq!(
            signature(&part),
            Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            })
        );
        part[36] = 0;
        assert_eq!(
            signature(&part),
            Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            })
        );
        part[8] = 0;
        part[24] = 3;
        assert_eq!(signature(&part), Err(ShaderError::Malformed("truncated")));
    }
}

#[test]
fn comparison_filter_follows_sampler_slots_even_for_identical_words() {
    let words = [1 << 29, 0, 0, 0];
    let mut expected = [StaticSampler::from_words(words); 64];
    expected[0].filter |= 0x80;
    expected[63].filter |= 0x80;
    assert_eq!(static_samplers(&[words; 64], 1 | (1 << 63)), expected);
}

#[cfg(all(test, windows))]
#[test]
fn accc_fspx_fidelityfx_shaders_translate_and_validate_on_1m_and_2m_hosts() {
    let Ok(dll_path) = std::env::var("PEGASUS_TEST_FFX_DLL") else {
        return;
    };
    let blob = std::fs::read(&dll_path).expect("read amd_fidelityfx_upscaler_xbox.dll");
    let val_path = validator::Validator::default_path().expect("dxil.dll must resolve");
    let mut val = validator::Validator::load(Some(&val_path)).expect("load dxil.dll");

    let mut containers: Vec<(usize, &[u8])> = Vec::new();
    let mut pos = 0usize;
    while pos + 32 <= blob.len() {
        let Some(rel) = blob[pos..].windows(4).position(|w| w == b"DXBC") else {
            break;
        };
        let off = pos + rel;
        if let Ok(parsed) = Container::parse(&blob[off..])
            && parsed.part(FourCC::ACCC).is_some()
        {
            containers.push((off, parsed.raw));
            pos = off + parsed.size;
            continue;
        }
        pos = off + 4;
    }
    assert!(
        containers.len() >= 29,
        "expected >= 29 ACCC containers in FidelityFX DLL, found {}",
        containers.len()
    );

    for (tag, is_nv, wave, null_slot, heap_size) in [
        ("1M_NVIDIA_W32", true, 32u32, 999_999u32, 1_000_000u32),
        ("2M_AMD_W64", false, 64u32, 2_097_151u32, 2_097_152u32),
    ] {
        set_host_nvidia(is_nv);
        set_host_max_wave(wave);
        set_host_native_16bit(true);
        set_view_heap_limit(null_slot);
        set_view_title_limit(heap_size - (131_072 + 262_144 + 2));
        let mut failures = Vec::new();
        for (idx, &(off, raw)) in containers.iter().enumerate() {
            match translate(raw) {
                Ok(mut host) => {
                    assert_eq!(host.stage, HwStage::Cs);
                    if let Err(e) = val.validate(&mut host.dxil) {
                        failures.push(format!(
                            "{tag} container #{idx} @ {off:#x} dxil.dll failed: {e:?}"
                        ));
                    }
                }
                Err(e) => {
                    failures.push(format!(
                        "{tag} container #{idx} @ {off:#x} translate failed: {e:?}"
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{tag}: {}/{} failed:\n{}",
            failures.len(),
            containers.len(),
            failures.join("\n")
        );
    }
}
