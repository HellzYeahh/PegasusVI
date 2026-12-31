//! Phase 4A `indirect-mesh`: zero-overhead direct mesh skips, verified
//! CPU-known per-instance mesh batch promotion, and accelerator-safe
//! `pCountBuffer` arena indirect mesh executes.
//!
//! # ABI & Accelerator Invariants
//! 1. **Scarlett `DispatchMeshX` ABI:**
//!    `DispatchMeshX(pCommandList, ThreadGroupCountX, Flags, IndirectArgsPointer, PayloadPointer)`.
//!    Argument 4 (`PayloadPointer`) is the GPU amplification-shader payload buffer VA,
//!    **never** a RAGE CPU batch header! We NEVER probe `PayloadPointer + 0xA4` inside
//!    `DispatchMeshX`.
//!    - When `indirect_args == 0 && x == 0`, skip the empty direct mesh draw cleanly.
//!    - When a verified RAGE CPU per-instance batch header (`+0xA4 & 4`) explicitly
//!      supplies `[x, y, z]` (`read_cpu_mesh_xyz`), promote strictly when `y == 1 && z == 1`
//!      (emitting `Direct([x, 1, 1])` or `SkipEmpty` when `x == 0`; never mispromoting
//!      `y != 1 || z != 1`!).
//! 2. **Preserves Existing GPU Mesh Accelerators:**
//!    `MegaDrawCollector`, `PendingIndirect` coalescing, and promoted
//!    `single_mesh_candidate` in `draw/indirect_exec.rs` all require `count_va == None`.
//!    When any of those accelerators are active (`accelerators_active() == true`), we
//!    keep `count_va = None` so coalescing/mega-draw runs at full speed untouched.
//!    On the non-accelerated fallback path (`accelerators_active() == false`), we pass
//!    `count_va = Some(args_va)` so D3D12 skips empty (`x == 0`) arena draws via
//!    `pCountBuffer` (`min(1, x)`).
//! 3. **Diagnostic Opt-Out:** `PEGASUS_INDIRECT_MESH=0` (or `off`/`false`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH` (`10`).
pub(crate) const DISPATCH_MESH_KIND: u32 = 10;
/// `sizeof(D3D12_DISPATCH_MESH_ARGUMENTS)` (`12` bytes: `{x, y, z}`).
pub(crate) const DISPATCH_MESH_STRIDE: u32 = 12;
/// Byte offset of per-instance batch flags inside a verified RAGE mesh batch header.
pub(crate) const BATCH_FLAGS_OFFSET: usize = 0xA4;
/// Bit 2 (`0x4`): CPU-finalized per-instance mesh batch count (`x` is final on CPU).
pub(crate) const BATCH_FLAG_PER_INSTANCE: u32 = 0x4;
/// D3D12 `D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION` (`65535`).
pub(crate) const MAX_MESH_GROUPS_X: u32 = 65_535;

static DIRECT_PROMOTED: AtomicU64 = AtomicU64::new(0);
static ZERO_SKIPPED: AtomicU64 = AtomicU64::new(0);
static ARENA_SELF_COUNTED: AtomicU64 = AtomicU64::new(0);

/// Diagnostic opt-out parser for `PEGASUS_INDIRECT_MESH` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether `indirect-mesh` optimizations are active (`PEGASUS_INDIRECT_MESH=0` disables).
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_INDIRECT_MESH").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "list/indirect_mesh: direct zero-skip & fallback self-count mesh policy"
        );
        on
    })
}

/// True when any of PegasusVI's existing single-record mesh indirect accelerators
/// (`MegaDrawCollector`, `PendingIndirect` coalescing, or `single_mesh_candidate` fast path)
/// are active and require `count_at == None`.
#[inline]
pub(crate) fn accelerators_active() -> bool {
    crate::omnissiah_mega_indirect::opt_fg_mega_indirect_gpu()
        || crate::perf_flags::opt_indirect_coalesce()
        || crate::perf_flags::opt_fast_indirect()
}

/// Safely reads the flags word at `batch_ptr + 0xA4` from a verified RAGE CPU
/// mesh batch header (never from `DispatchMeshX`'s GPU `PayloadPointer`!) and
/// returns `true` iff bit `0x4` (`BATCH_FLAG_PER_INSTANCE`) is set.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn is_per_instance_batch_ptr(batch_ptr: u64) -> bool {
    if batch_ptr == 0 || !batch_ptr.is_multiple_of(4) {
        return false;
    }
    let Some(flags_va) = batch_ptr.checked_add(BATCH_FLAGS_OFFSET as u64) else {
        return false;
    };
    let mut raw = [0u8; 4];
    if !crate::safecopy::copy_known(flags_va as *const u8, raw.as_mut_ptr(), 4) {
        return false;
    }
    (u32::from_le_bytes(raw) & BATCH_FLAG_PER_INSTANCE) != 0
}

/// Safely reads all three `D3D12_DISPATCH_MESH_ARGUMENTS` DWORDs `[x, y, z]`
/// at `indirect_args` for a verified CPU-finalized per-instance mesh batch.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn read_cpu_mesh_xyz(indirect_args: u64) -> Option<[u32; 3]> {
    if indirect_args == 0 || !indirect_args.is_multiple_of(4) {
        return None;
    }
    let mut raw = [0u8; 12];
    if !crate::safecopy::copy_known(indirect_args as *const u8, raw.as_mut_ptr(), 12) {
        return None;
    }
    Some([
        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    ])
}

/// Routing decision for `DispatchMeshX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchMeshXDecision {
    /// Skip empty `x == 0` mesh dispatch completely.
    SkipEmpty,
    /// Emit direct `DispatchMesh(x, 1, 1)`.
    Direct([u32; 3]),
    /// Route through `ExecuteIndirect` with optional self-count `pCountBuffer`.
    Indirect {
        kind: u32,
        stride: u32,
        max_count: u32,
        args_va: u64,
        count_va: Option<u64>,
    },
}

/// Pure routing decision for `DispatchMeshX(x, flags, indirect_args, payload)`.
///
/// - `indirect_args == 0`: direct `DispatchMesh(x, 1, 1)`, skipping `x == 0` when enabled.
/// - `indirect_args != 0` with verified CPU-finalized `per_instance_batch` and
///   `cpu_xyz = Some([x, 1, 1])`: promotes directly to `DispatchMesh(x, 1, 1)` (or
///   `SkipEmpty` when `x == 0`). Never promotes when `y != 1 || z != 1`!
/// - Otherwise stays `Indirect`: preserves `count_va = None` whenever `accelerators_active`
///   is true (keeping `MegaDrawCollector`, `PendingIndirect`, and `single_mesh_candidate`
///   intact), and attaches `count_va = Some(indirect_args)` on the non-accelerated fallback.
#[inline]
pub(crate) const fn decide_dispatch_mesh_x(
    enabled: bool,
    x: u32,
    indirect_args: u64,
    per_instance_batch: bool,
    cpu_xyz: Option<[u32; 3]>,
    accelerators_active: bool,
) -> DispatchMeshXDecision {
    if indirect_args == 0 {
        if enabled && x == 0 {
            return DispatchMeshXDecision::SkipEmpty;
        }
        return DispatchMeshXDecision::Direct([x, 1, 1]);
    }
    if enabled
        && per_instance_batch
        && let Some([gx, gy, gz]) = cpu_xyz
        && gy == 1
        && gz == 1
    {
        if gx == 0 {
            return DispatchMeshXDecision::SkipEmpty;
        }
        if gx <= MAX_MESH_GROUPS_X {
            return DispatchMeshXDecision::Direct([gx, 1, 1]);
        }
    }
    let count_va = if enabled && !accelerators_active && indirect_args.is_multiple_of(4) {
        Some(indirect_args)
    } else {
        None
    };
    DispatchMeshXDecision::Indirect {
        kind: DISPATCH_MESH_KIND,
        stride: DISPATCH_MESH_STRIDE,
        max_count: 1,
        args_va: indirect_args,
        count_va,
    }
}

/// Routing decision for `ExecuteIndirect` when executing an arena mesh command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaIndirectMeshDecision {
    /// Emit direct `DispatchMesh(x, 1, 1)` (verified CPU-known per-instance batch).
    Direct([u32; 3]),
    /// Skip empty CPU-known `x == 0` mesh batch.
    SkipEmpty,
    /// Execute indirect with the resolved optional `count_at` address.
    ExecuteIndirect { count_at: Option<u64> },
}

/// Pure routing decision for `ExecuteIndirect` on mesh arguments (`argument == 10`).
///
/// - Preserves any explicit `count_at` passed by the title.
/// - For `max_count == 1 && count_at.is_none()` on a valid 4-byte aligned
///   `D3D12_DISPATCH_MESH_ARGUMENTS` (`stride >= 12`):
///   - If verified `per_instance_batch` with `cpu_xyz = Some([x, 1, 1])`, promotes
///     directly to `DispatchMesh(x, 1, 1)` (or `SkipEmpty` when `x == 0`).
///   - If `accelerators_active == true`, preserves `count_at = None` so
///     `MegaDrawCollector`, `PendingIndirect`, and `single_mesh_candidate` stay active.
///   - If `accelerators_active == false`, attaches `count_at = Some(args_at)` so the
///     GPU skips empty (`x == 0`) arena draws via `pCountBuffer` (`min(1, x)`).
#[inline]
pub(crate) const fn decide_arena_execute_indirect(
    enabled: bool,
    command: (u32, u32, u32),
    args_at: u64,
    explicit_count_at: Option<u64>,
    per_instance_batch: bool,
    cpu_xyz: Option<[u32; 3]>,
    accelerators_active: bool,
) -> ArenaIndirectMeshDecision {
    let (argument, stride, max_count) = command;
    if !enabled
        || argument != DISPATCH_MESH_KIND
        || stride < DISPATCH_MESH_STRIDE
        || max_count != 1
        || explicit_count_at.is_some()
        || args_at == 0
        || !args_at.is_multiple_of(4)
    {
        return ArenaIndirectMeshDecision::ExecuteIndirect {
            count_at: explicit_count_at,
        };
    }
    if per_instance_batch
        && let Some([gx, gy, gz]) = cpu_xyz
        && gy == 1
        && gz == 1
    {
        if gx == 0 {
            return ArenaIndirectMeshDecision::SkipEmpty;
        }
        if gx <= MAX_MESH_GROUPS_X {
            return ArenaIndirectMeshDecision::Direct([gx, 1, 1]);
        }
    }
    let count_at = if accelerators_active {
        None
    } else {
        Some(args_at)
    };
    ArenaIndirectMeshDecision::ExecuteIndirect { count_at }
}

#[inline]
pub(crate) fn note_direct_promoted() {
    DIRECT_PROMOTED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_zero_skipped() {
    ZERO_SKIPPED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_arena_self_counted() {
    ARENA_SELF_COUNTED.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of `(direct_promoted, zero_skipped, arena_self_counted)`.
#[cfg(test)]
pub(crate) fn stats_snapshot() -> (u64, u64, u64) {
    (
        DIRECT_PROMOTED.load(Ordering::Relaxed),
        ZERO_SKIPPED.load(Ordering::Relaxed),
        ARENA_SELF_COUNTED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(16))]
    struct MockBatchHeader {
        raw: [u8; 0xC0],
    }

    #[test]
    fn indirect_mesh_detects_per_instance_flag_and_reads_full_xyz_safely() {
        let mut hdr = MockBatchHeader { raw: [0u8; 0xC0] };
        let ptr = (&raw const hdr) as u64;
        assert!(!is_per_instance_batch_ptr(ptr));

        hdr.raw[BATCH_FLAGS_OFFSET..BATCH_FLAGS_OFFSET + 4]
            .copy_from_slice(&BATCH_FLAG_PER_INSTANCE.to_le_bytes());
        assert!(is_per_instance_batch_ptr(ptr));
        assert!(!is_per_instance_batch_ptr(0));
        assert!(!is_per_instance_batch_ptr(ptr + 1)); // unaligned

        let args: [u32; 3] = [42, 1, 1];
        assert_eq!(
            read_cpu_mesh_xyz((&raw const args) as u64),
            Some([42, 1, 1])
        );
        assert_eq!(read_cpu_mesh_xyz(0), None);
    }

    #[test]
    fn indirect_mesh_dispatch_x_promotes_only_verified_1d_batches_and_preserves_accelerators() {
        let args = 0x0000_000D_1000_0040u64;

        // Direct path (`indirect_args == 0`): skips x == 0 when enabled, emits direct otherwise.
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, 0, false, None, true),
            DispatchMeshXDecision::SkipEmpty
        );
        assert_eq!(
            decide_dispatch_mesh_x(false, 0, 0, false, None, true),
            DispatchMeshXDecision::Direct([0, 1, 1])
        );
        assert_eq!(
            decide_dispatch_mesh_x(true, 128, 0, false, None, true),
            DispatchMeshXDecision::Direct([128, 1, 1])
        );

        // Verified per-instance batch with `y == 1 && z == 1`: promotes to Direct or SkipEmpty.
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, args, true, Some([0, 1, 1]), true),
            DispatchMeshXDecision::SkipEmpty
        );
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, args, true, Some([64, 1, 1]), true),
            DispatchMeshXDecision::Direct([64, 1, 1])
        );

        // `y != 1` or `z != 1` MUST NOT mispromote to `Direct([x, 1, 1])`!
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, args, true, Some([64, 2, 1]), true),
            DispatchMeshXDecision::Indirect {
                kind: DISPATCH_MESH_KIND,
                stride: DISPATCH_MESH_STRIDE,
                max_count: 1,
                args_va: args,
                count_va: None,
            }
        );
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, args, true, Some([64, 1, 3]), false),
            DispatchMeshXDecision::Indirect {
                kind: DISPATCH_MESH_KIND,
                stride: DISPATCH_MESH_STRIDE,
                max_count: 1,
                args_va: args,
                count_va: Some(args),
            }
        );

        // Accelerators active (`MegaDrawCollector` / `PendingIndirect` / `single_mesh_candidate`)
        // MUST keep `count_va = None`!
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, args, false, None, true),
            DispatchMeshXDecision::Indirect {
                kind: DISPATCH_MESH_KIND,
                stride: DISPATCH_MESH_STRIDE,
                max_count: 1,
                args_va: args,
                count_va: None,
            }
        );

        // Non-accelerated fallback attaches `args` as `pCountBuffer`.
        assert_eq!(
            decide_dispatch_mesh_x(true, 0, args, false, None, false),
            DispatchMeshXDecision::Indirect {
                kind: DISPATCH_MESH_KIND,
                stride: DISPATCH_MESH_STRIDE,
                max_count: 1,
                args_va: args,
                count_va: Some(args),
            }
        );

        // Opt-out (`PEGASUS_INDIRECT_MESH=0`) leaves `count_va = None` even on fallback.
        assert_eq!(
            decide_dispatch_mesh_x(false, 0, args, true, Some([64, 1, 1]), false),
            DispatchMeshXDecision::Indirect {
                kind: DISPATCH_MESH_KIND,
                stride: DISPATCH_MESH_STRIDE,
                max_count: 1,
                args_va: args,
                count_va: None,
            }
        );
    }

    #[test]
    fn indirect_mesh_arena_execute_indirect_preserves_accelerators_and_self_counts_fallback() {
        let args = 0x0000_000D_2000_1000u64;

        // Accelerators active -> preserves `count_at = None` for MegaDraw / PendingIndirect / single_mesh!
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                None,
                false,
                None,
                true
            ),
            ArenaIndirectMeshDecision::ExecuteIndirect { count_at: None }
        );

        // Non-accelerated fallback -> attaches `args` as `pCountBuffer`.
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                None,
                false,
                None,
                false
            ),
            ArenaIndirectMeshDecision::ExecuteIndirect {
                count_at: Some(args),
            }
        );

        // Verified 1D per-instance batch promotes cleanly even when accelerators are on.
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                None,
                true,
                Some([0, 1, 1]),
                true
            ),
            ArenaIndirectMeshDecision::SkipEmpty
        );
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                None,
                true,
                Some([17, 1, 1]),
                true
            ),
            ArenaIndirectMeshDecision::Direct([17, 1, 1])
        );
        // Non-1D `y != 1` never promotes!
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                None,
                true,
                Some([17, 4, 1]),
                false
            ),
            ArenaIndirectMeshDecision::ExecuteIndirect {
                count_at: Some(args),
            }
        );

        // Multi-draw (`max_count > 1`) or already-counted or non-mesh draw stays untouched.
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 8),
                args,
                None,
                false,
                None,
                false
            ),
            ArenaIndirectMeshDecision::ExecuteIndirect { count_at: None }
        );
        assert_eq!(
            decide_arena_execute_indirect(
                true,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                Some(0x9000),
                false,
                None,
                false
            ),
            ArenaIndirectMeshDecision::ExecuteIndirect {
                count_at: Some(0x9000),
            }
        );
        assert_eq!(
            decide_arena_execute_indirect(true, (1, 20, 1), args, None, false, None, false),
            ArenaIndirectMeshDecision::ExecuteIndirect { count_at: None }
        );
        // Opt-out leaves uncounted single mesh record as `count_at: None`.
        assert_eq!(
            decide_arena_execute_indirect(
                false,
                (DISPATCH_MESH_KIND, 12, 1),
                args,
                None,
                false,
                None,
                false
            ),
            ArenaIndirectMeshDecision::ExecuteIndirect { count_at: None }
        );
        let _ = stats_snapshot();
    }

    #[test]
    fn indirect_mesh_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));
    }
}
