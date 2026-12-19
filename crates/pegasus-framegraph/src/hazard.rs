//! D3D12 Enhanced Barrier validation, hazard classification, and same-resource
//! buffer-barrier absorption for `D3D12_BUFFER_BARRIER`.
//!
//! Bit values are the exact Direct3D 12 `D3D12_BARRIER_SYNC` and
//! `D3D12_BARRIER_ACCESS` constants (verified at compile time against the
//! `windows` crate inside `pegasus-gpu::barriers::tables`). Every helper here
//! is pure, allocation-free, and vendor-neutral.

/// `D3D12_BARRIER_SYNC` bit constants.
pub mod sync {
    pub const NONE: u32 = 0x0;
    pub const ALL: u32 = 0x1;
    pub const DRAW: u32 = 0x2;
    pub const INDEX_INPUT: u32 = 0x4;
    pub const VERTEX_SHADING: u32 = 0x8;
    pub const PIXEL_SHADING: u32 = 0x10;
    pub const DEPTH_STENCIL: u32 = 0x20;
    pub const RENDER_TARGET: u32 = 0x40;
    pub const COMPUTE_SHADING: u32 = 0x80;
    pub const RAYTRACING: u32 = 0x100;
    pub const COPY: u32 = 0x200;
    pub const RESOLVE: u32 = 0x400;
    pub const EXECUTE_INDIRECT: u32 = 0x800;
    pub const ALL_SHADING: u32 = 0x1000;
    pub const NON_PIXEL_SHADING: u32 = 0x2000;
    pub const RTAS_POSTBUILD: u32 = 0x4000;
    pub const CLEAR_UAV: u32 = 0x8000;
    pub const VIDEO_DECODE: u32 = 0x10_0000;
    pub const VIDEO_PROCESS: u32 = 0x20_0000;
    pub const VIDEO_ENCODE: u32 = 0x40_0000;
    pub const RTAS_BUILD: u32 = 0x80_0000;
    pub const RTAS_COPY: u32 = 0x100_0000;
    pub const SPLIT: u32 = 0x8000_0000;
}

/// `D3D12_BARRIER_ACCESS` bit constants (`COMMON = 0` means any access).
pub mod access {
    pub const COMMON: u32 = 0x0;
    pub const VERTEX_BUFFER: u32 = 0x1;
    pub const CONSTANT_BUFFER: u32 = 0x2;
    pub const INDEX_BUFFER: u32 = 0x4;
    pub const RENDER_TARGET: u32 = 0x8;
    pub const UNORDERED_ACCESS: u32 = 0x10;
    pub const DEPTH_WRITE: u32 = 0x20;
    pub const DEPTH_READ: u32 = 0x40;
    pub const SHADER_RESOURCE: u32 = 0x80;
    pub const STREAM_OUTPUT: u32 = 0x100;
    pub const INDIRECT_ARGUMENT: u32 = 0x200;
    pub const COPY_DEST: u32 = 0x400;
    pub const COPY_SOURCE: u32 = 0x800;
    pub const RESOLVE_DEST: u32 = 0x1000;
    pub const RESOLVE_SOURCE: u32 = 0x2000;
    pub const RTAS_READ: u32 = 0x4000;
    pub const RTAS_WRITE: u32 = 0x8000;
    pub const SHADING_RATE: u32 = 0x1_0000;
    pub const VIDEO_DECODE_READ: u32 = 0x2_0000;
    pub const VIDEO_DECODE_WRITE: u32 = 0x4_0000;
    pub const VIDEO_PROCESS_READ: u32 = 0x8_0000;
    pub const VIDEO_PROCESS_WRITE: u32 = 0x10_0000;
    pub const VIDEO_ENCODE_READ: u32 = 0x20_0000;
    pub const VIDEO_ENCODE_WRITE: u32 = 0x40_0000;
    pub const NO_ACCESS: u32 = 0x8000_0000;
}

/// Every non-zero `D3D12_BARRIER_ACCESS` bit legal on a `D3D12_BUFFER_BARRIER`
/// per the D3D12 Enhanced Barriers specification (`COMMON` and `NO_ACCESS` are
/// handled separately).
pub const BUFFER_LEGAL_ACCESS: u32 = access::VERTEX_BUFFER
    | access::CONSTANT_BUFFER
    | access::INDEX_BUFFER
    | access::UNORDERED_ACCESS
    | access::SHADER_RESOURCE
    | access::STREAM_OUTPUT
    | access::INDIRECT_ARGUMENT
    | access::COPY_DEST
    | access::COPY_SOURCE
    | access::RTAS_READ
    | access::RTAS_WRITE;

/// `BUFFER_LEGAL_ACCESS` bits valid on plain host buffers created without
/// `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`.
pub const PLAIN_BUFFER_LEGAL_ACCESS: u32 =
    BUFFER_LEGAL_ACCESS & !(access::RTAS_READ | access::RTAS_WRITE);

/// Access bits that are strictly texture/video-only and illegal on
/// `D3D12_BUFFER_BARRIER` (Debug Layer `#1331`).
pub const TEXTURE_ONLY_ACCESS: u32 = access::RENDER_TARGET
    | access::DEPTH_WRITE
    | access::DEPTH_READ
    | access::RESOLVE_DEST
    | access::RESOLVE_SOURCE
    | access::SHADING_RATE
    | access::VIDEO_DECODE_READ
    | access::VIDEO_DECODE_WRITE
    | access::VIDEO_PROCESS_READ
    | access::VIDEO_PROCESS_WRITE
    | access::VIDEO_ENCODE_READ
    | access::VIDEO_ENCODE_WRITE;

/// Sync bits valid on a non-split `D3D12_BUFFER_BARRIER` (direct queue).
pub const BUFFER_LEGAL_SYNC: u32 = sync::ALL
    | sync::DRAW
    | sync::INDEX_INPUT
    | sync::VERTEX_SHADING
    | sync::PIXEL_SHADING
    | sync::COMPUTE_SHADING
    | sync::RAYTRACING
    | sync::COPY
    | sync::EXECUTE_INDIRECT
    | sync::ALL_SHADING
    | sync::NON_PIXEL_SHADING
    | sync::RTAS_POSTBUILD
    | sync::CLEAR_UAV
    | sync::RTAS_BUILD
    | sync::RTAS_COPY;

/// Sync bits that apply only to texture/video stages and have no legal buffer
/// accesses.
pub const TEXTURE_ONLY_SYNC: u32 = sync::DEPTH_STENCIL
    | sync::RENDER_TARGET
    | sync::RESOLVE
    | sync::VIDEO_DECODE
    | sync::VIDEO_PROCESS
    | sync::VIDEO_ENCODE;

/// Sync bits legal on a hardware `COMPUTE` command list for non-split buffer
/// barriers.
pub const COMPUTE_BUFFER_LEGAL_SYNC: u32 = sync::ALL
    | sync::COMPUTE_SHADING
    | sync::RAYTRACING
    | sync::COPY
    | sync::EXECUTE_INDIRECT
    | sync::RTAS_POSTBUILD
    | sync::CLEAR_UAV
    | sync::RTAS_BUILD
    | sync::RTAS_COPY;

/// Graphics-only sync bits rewritten to `COMPUTE_SHADING` on compute lists.
const GRAPHICS_STAGES: u32 = sync::DRAW
    | sync::VERTEX_SHADING
    | sync::PIXEL_SHADING
    | sync::DEPTH_STENCIL
    | sync::RENDER_TARGET;

/// Buffer access bits legal on a hardware `COMPUTE` command list.
pub const COMPUTE_BUFFER_LEGAL_ACCESS: u32 = access::CONSTANT_BUFFER
    | access::UNORDERED_ACCESS
    | access::SHADER_RESOURCE
    | access::INDIRECT_ARGUMENT
    | access::COPY_DEST
    | access::COPY_SOURCE
    | access::RTAS_READ
    | access::RTAS_WRITE;

/// Buffer accesses that write memory (used by hazard classification).
pub const BUFFER_WRITE_ACCESS: u32 =
    access::UNORDERED_ACCESS | access::STREAM_OUTPUT | access::COPY_DEST | access::RTAS_WRITE;

/// Buffer accesses that read memory (used by hazard classification).
pub const BUFFER_READ_ACCESS: u32 = access::VERTEX_BUFFER
    | access::CONSTANT_BUFFER
    | access::INDEX_BUFFER
    | access::UNORDERED_ACCESS
    | access::SHADER_RESOURCE
    | access::INDIRECT_ARGUMENT
    | access::COPY_SOURCE
    | access::RTAS_READ;

/// Resource-agnostic sync/access payload of a `D3D12_BUFFER_BARRIER`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferBarrierDesc {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

impl BufferBarrierDesc {
    #[inline]
    pub const fn new(
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    ) -> Self {
        Self {
            sync_before,
            sync_after,
            access_before,
            access_after,
        }
    }

    /// Returns `true` if this barrier orders subsequent `ExecuteIndirect`
    /// argument fetches (`SYNC_ALL | SYNC_EXECUTE_INDIRECT` and
    /// `COMMON | INDIRECT_ARGUMENT`).
    #[inline]
    pub const fn feeds_indirect(self) -> bool {
        let stage = self.sync_after & (sync::ALL | sync::EXECUTE_INDIRECT) != 0;
        let reads = self.access_after == access::COMMON
            || self.access_after & access::INDIRECT_ARGUMENT != 0;
        stage && reads
    }

    /// Classifies the memory hazard represented by `access_before -> access_after`.
    #[inline]
    pub const fn hazard(self) -> HazardKind {
        classify_hazard(self.access_before, self.access_after)
    }
}

/// Memory ordering hazard category between a prior access and a subsequent access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HazardKind {
    /// One or both sides carry `NO_ACCESS` (or no recognized read/write access).
    None,
    /// Pure read-after-read transition (neither side writes).
    ReadAfterRead,
    /// Producer writes, consumer reads.
    ReadAfterWrite,
    /// Prior stage reads, subsequent stage overwrites.
    WriteAfterRead,
    /// Both sides may write (e.g. UAV-to-UAV or `COMMON`-to-`COMMON`).
    WriteAfterWrite,
}

/// Returns `true` when `access_bits` can write buffer memory (`COMMON` included
/// conservatively; `NO_ACCESS` excluded).
#[inline]
pub const fn is_write_access(access_bits: u32) -> bool {
    if access_bits == access::NO_ACCESS {
        return false;
    }
    access_bits == access::COMMON || (access_bits & BUFFER_WRITE_ACCESS) != 0
}

/// Returns `true` when `access_bits` can read buffer memory (`COMMON` included
/// conservatively; `NO_ACCESS` excluded).
#[inline]
pub const fn is_read_access(access_bits: u32) -> bool {
    if access_bits == access::NO_ACCESS {
        return false;
    }
    access_bits == access::COMMON || (access_bits & BUFFER_READ_ACCESS) != 0
}

/// Classifies the memory hazard between `access_before` and `access_after`.
#[inline]
pub const fn classify_hazard(access_before: u32, access_after: u32) -> HazardKind {
    if access_before == access::NO_ACCESS || access_after == access::NO_ACCESS {
        return HazardKind::None;
    }
    let bw = is_write_access(access_before);
    let br = is_read_access(access_before);
    let aw = is_write_access(access_after);
    let ar = is_read_access(access_after);
    if bw && aw {
        HazardKind::WriteAfterWrite
    } else if bw && ar {
        HazardKind::ReadAfterWrite
    } else if br && aw {
        HazardKind::WriteAfterRead
    } else if br && ar {
        HazardKind::ReadAfterRead
    } else {
        HazardKind::None
    }
}

/// Returns `true` if `access_before -> access_after` is strictly a read-after-read
/// pair with concrete non-`COMMON`, non-`NO_ACCESS` read masks.
#[inline]
pub const fn is_pure_rar(access_before: u32, access_after: u32) -> bool {
    matches!(
        classify_hazard(access_before, access_after),
        HazardKind::ReadAfterRead
    )
}

/// Returns the mask of buffer-legal `D3D12_BARRIER_ACCESS` bits compatible with
/// the given `D3D12_BARRIER_SYNC` mask per the D3D12 Enhanced Barriers spec.
///
/// `SYNC_NONE` supports no concrete access bits (only `NO_ACCESS`).
/// `SYNC_ALL` supports every bit in [`BUFFER_LEGAL_ACCESS`].
#[inline]
pub const fn sync_supported_buffer_access(sync_bits: u32) -> u32 {
    if sync_bits == sync::NONE {
        return 0;
    }
    if sync_bits & sync::ALL != 0 {
        return BUFFER_LEGAL_ACCESS;
    }
    let mut supported = 0u32;
    if sync_bits & sync::DRAW != 0 {
        supported |= access::VERTEX_BUFFER
            | access::CONSTANT_BUFFER
            | access::INDEX_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::STREAM_OUTPUT
            | access::RTAS_READ;
    }
    if sync_bits & sync::INDEX_INPUT != 0 {
        supported |= access::INDEX_BUFFER;
    }
    if sync_bits & sync::VERTEX_SHADING != 0 {
        supported |= access::VERTEX_BUFFER
            | access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::STREAM_OUTPUT
            | access::RTAS_READ;
    }
    if sync_bits & sync::PIXEL_SHADING != 0 {
        supported |= access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::RTAS_READ;
    }
    if sync_bits & sync::COMPUTE_SHADING != 0 {
        supported |= access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::RTAS_READ;
    }
    if sync_bits & sync::RAYTRACING != 0 {
        supported |= access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::RTAS_READ;
    }
    if sync_bits & sync::COPY != 0 {
        supported |= access::COPY_SOURCE | access::COPY_DEST;
    }
    if sync_bits & sync::EXECUTE_INDIRECT != 0 {
        supported |= access::INDIRECT_ARGUMENT;
    }
    if sync_bits & sync::ALL_SHADING != 0 {
        supported |= access::VERTEX_BUFFER
            | access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::RTAS_READ;
    }
    if sync_bits & sync::NON_PIXEL_SHADING != 0 {
        supported |= access::VERTEX_BUFFER
            | access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::RTAS_READ;
    }
    if sync_bits & sync::CLEAR_UAV != 0 {
        supported |= access::UNORDERED_ACCESS;
    }
    if sync_bits & sync::RTAS_BUILD != 0 {
        supported |= access::CONSTANT_BUFFER
            | access::UNORDERED_ACCESS
            | access::SHADER_RESOURCE
            | access::RTAS_READ
            | access::RTAS_WRITE;
    }
    if sync_bits & sync::RTAS_COPY != 0 {
        supported |=
            access::COPY_SOURCE | access::COPY_DEST | access::RTAS_READ | access::RTAS_WRITE;
    }
    if sync_bits & sync::RTAS_POSTBUILD != 0 {
        supported |= access::UNORDERED_ACCESS | access::RTAS_READ;
    }
    supported
}

/// Validates a single `(sync_bits, access_bits)` side of a non-split
/// `D3D12_BUFFER_BARRIER` against D3D12 Debug Layer rules `#1331`, `#1332`,
/// and `#1422`.
#[inline]
pub const fn is_valid_buffer_side(sync_bits: u32, access_bits: u32) -> bool {
    if sync_bits == sync::NONE {
        return access_bits == access::NO_ACCESS;
    }
    if access_bits == access::NO_ACCESS {
        return false;
    }
    // `NO_ACCESS` cannot be combined with any other bit.
    if access_bits & access::NO_ACCESS != 0 {
        return false;
    }
    // `SYNC_ALL` must stand alone (`#1332`).
    if sync_bits & sync::ALL != 0 && sync_bits != sync::ALL {
        return false;
    }
    // Reject split, texture-only, or unknown sync bits.
    if sync_bits & !BUFFER_LEGAL_SYNC != 0 {
        return false;
    }
    // `COMMON` (0) is legal with any non-NONE buffer-legal sync.
    if access_bits == access::COMMON {
        return true;
    }
    // Reject texture-only or unknown access bits.
    if access_bits & !BUFFER_LEGAL_ACCESS != 0 {
        return false;
    }
    // Every access bit must be supported by the sync mask.
    let supported = sync_supported_buffer_access(sync_bits);
    (access_bits & !supported) == 0
}

/// Validates a complete `D3D12_BUFFER_BARRIER` descriptor (both sides, plus
/// optional compute-queue and non-RTAS restrictions).
#[inline]
pub const fn is_valid_buffer_barrier(
    desc: BufferBarrierDesc,
    compute: bool,
    allow_rtas: bool,
) -> bool {
    if !is_valid_buffer_side(desc.sync_before, desc.access_before)
        || !is_valid_buffer_side(desc.sync_after, desc.access_after)
    {
        return false;
    }
    if !allow_rtas {
        let rtas = access::RTAS_READ | access::RTAS_WRITE;
        if (desc.access_before | desc.access_after) & rtas != 0 {
            return false;
        }
    }
    if compute {
        if (desc.sync_before | desc.sync_after) & !COMPUTE_BUFFER_LEGAL_SYNC != 0 {
            return false;
        }
        if desc.access_before != access::COMMON
            && desc.access_before != access::NO_ACCESS
            && (desc.access_before & !COMPUTE_BUFFER_LEGAL_ACCESS) != 0
        {
            return false;
        }
        if desc.access_after != access::COMMON
            && desc.access_after != access::NO_ACCESS
            && (desc.access_after & !COMPUTE_BUFFER_LEGAL_ACCESS) != 0
        {
            return false;
        }
    }
    true
}

#[inline]
const fn compute_sync_for_buffer(stages: u32, accesses: u32) -> u32 {
    if stages == sync::NONE {
        return sync::NONE;
    }
    if stages & sync::ALL != 0 {
        return sync::ALL;
    }
    let shading = if stages & sync::ALL_SHADING != 0 {
        sync::COMPUTE_SHADING | sync::RAYTRACING
    } else if stages & sync::NON_PIXEL_SHADING != 0 {
        sync::COMPUTE_SHADING
    } else {
        0
    };
    let legal = (stages & COMPUTE_BUFFER_LEGAL_SYNC) | shading;
    if legal != 0 {
        legal
    } else if stages & GRAPHICS_STAGES != 0 {
        sync::COMPUTE_SHADING
    } else if accesses == access::NO_ACCESS && (stages & (sync::INDEX_INPUT | sync::RESOLVE)) != 0 {
        sync::NONE
    } else {
        sync::ALL
    }
}

#[inline]
const fn compute_access_for_buffer(stages: u32, accesses: u32) -> u32 {
    if stages == sync::NONE || accesses == access::NO_ACCESS {
        access::NO_ACCESS
    } else {
        accesses & COMPUTE_BUFFER_LEGAL_ACCESS
    }
}

/// Sanitizes one side `(stages, accesses)` of a scoped `D3D12_BUFFER_BARRIER`.
///
/// Returns `None` (fail-closed -> caller falls back to `GlobalBarrier`) if:
/// - `SYNC_NONE`, `SYNC_SPLIT`, `ACCESS_NO_ACCESS`, or unknown bits appear;
/// - `RTAS_READ`/`RTAS_WRITE` appear when `!allow_rtas`;
/// - all access bits are texture-only (no buffer access left);
/// - all sync bits are texture-only;
/// - any required sync widening would be illegal on the target queue.
#[inline]
const fn sanitize_side(
    mut stages: u32,
    mut accesses: u32,
    compute: bool,
    allow_rtas: bool,
) -> Option<(u32, u32)> {
    // Reject NONE, SPLIT, and NO_ACCESS (including mixed NO_ACCESS) on scoped
    // buffer barriers so we never risk `#1417` or `#1422`.
    if stages == sync::NONE || (stages & sync::SPLIT) != 0 {
        return None;
    }
    if accesses & access::NO_ACCESS != 0 {
        return None;
    }
    // Reject unknown sync/access bits.
    let known_sync = BUFFER_LEGAL_SYNC | TEXTURE_ONLY_SYNC;
    if stages & !known_sync != 0 {
        return None;
    }
    let known_access = BUFFER_LEGAL_ACCESS | TEXTURE_ONLY_ACCESS;
    if accesses & !known_access != 0 {
        return None;
    }
    // Reject RTAS accesses on plain host buffers (missing RTAS resource flag).
    if !allow_rtas && (accesses & (access::RTAS_READ | access::RTAS_WRITE)) != 0 {
        return None;
    }
    // Strip texture-only access bits if mixed with legal buffer bits; fail closed
    // if the access mask was non-COMMON and had zero buffer-legal bits.
    if accesses != access::COMMON {
        let buffer_bits = accesses & BUFFER_LEGAL_ACCESS;
        if buffer_bits == 0 {
            return None;
        }
        accesses = buffer_bits;
    }
    // Normalize `SYNC_ALL` (must stand alone) and strip texture-only sync bits.
    if stages & sync::ALL != 0 {
        stages = sync::ALL;
    } else {
        let buffer_sync = stages & BUFFER_LEGAL_SYNC;
        if buffer_sync == 0 {
            return None;
        }
        stages = buffer_sync;
    }
    if compute {
        stages = compute_sync_for_buffer(stages, accesses);
        accesses = compute_access_for_buffer(stages, accesses);
        if stages == sync::NONE || accesses == access::NO_ACCESS {
            return None;
        }
    }
    // Minimally widen `stages` if a legal buffer access bit isn't covered by
    // the current sync mask (e.g., `ALL_SHADING` paired with `INDEX_BUFFER`).
    if accesses != access::COMMON && stages != sync::ALL {
        let missing = accesses & !sync_supported_buffer_access(stages);
        if missing != 0 {
            let mut widen = 0u32;
            if missing & access::INDEX_BUFFER != 0 {
                if compute {
                    return None;
                }
                widen |= sync::INDEX_INPUT;
            }
            if missing & access::VERTEX_BUFFER != 0 {
                if compute {
                    return None;
                }
                widen |= sync::VERTEX_SHADING;
            }
            if missing & access::STREAM_OUTPUT != 0 {
                if compute {
                    return None;
                }
                widen |= sync::DRAW;
            }
            if missing & access::INDIRECT_ARGUMENT != 0 {
                widen |= sync::EXECUTE_INDIRECT;
            }
            if missing & (access::COPY_SOURCE | access::COPY_DEST) != 0 {
                widen |= sync::COPY;
            }
            if missing
                & (access::CONSTANT_BUFFER | access::SHADER_RESOURCE | access::UNORDERED_ACCESS)
                != 0
            {
                widen |= if compute {
                    sync::COMPUTE_SHADING
                } else {
                    sync::ALL_SHADING
                };
            }
            if missing & (access::RTAS_READ | access::RTAS_WRITE) != 0 {
                widen |= sync::RTAS_BUILD;
            }
            stages |= widen;
            if stages & sync::ALL != 0 {
                stages = sync::ALL;
            }
        }
    }
    if !is_valid_buffer_side(stages, accesses) {
        return None;
    }
    Some((stages, accesses))
}

/// Validates and sanitizes a candidate `D3D12_BUFFER_BARRIER` descriptor for
/// either a direct (`compute = false`) or hardware compute (`compute = true`)
/// command list.
///
/// Returns `Some(sanitized)` guaranteed to pass [`is_valid_buffer_barrier`], or
/// `None` to signal fail-closed fallback to a `D3D12_GLOBAL_BARRIER`.
#[inline]
pub const fn sanitize_buffer_barrier(
    desc: BufferBarrierDesc,
    compute: bool,
    allow_rtas: bool,
) -> Option<BufferBarrierDesc> {
    let Some((sync_before, access_before)) =
        sanitize_side(desc.sync_before, desc.access_before, compute, allow_rtas)
    else {
        return None;
    };
    let Some((sync_after, access_after)) =
        sanitize_side(desc.sync_after, desc.access_after, compute, allow_rtas)
    else {
        return None;
    };
    let out = BufferBarrierDesc {
        sync_before,
        sync_after,
        access_before,
        access_after,
    };
    if is_valid_buffer_barrier(out, compute, allow_rtas) {
        Some(out)
    } else {
        None
    }
}

#[inline]
const fn join_sync(a: u32, b: u32) -> u32 {
    if a == sync::ALL || b == sync::ALL || ((a | b) & sync::ALL != 0) {
        sync::ALL
    } else {
        a | b
    }
}

#[inline]
const fn join_access(a: u32, b: u32) -> Option<u32> {
    if a == access::NO_ACCESS || b == access::NO_ACCESS {
        return None;
    }
    if a == access::COMMON || b == access::COMMON {
        Some(access::COMMON)
    } else {
        Some(a | b)
    }
}

/// Absorbs `next` into `dst` (for the SAME `ID3D12Resource`) when `next` is an
/// exact duplicate or has matching `(sync_before, sync_after)` and the joined
/// accesses stay strictly valid for a `D3D12_BUFFER_BARRIER`.
#[inline]
pub fn absorb_buffer_barrier(
    dst: &mut BufferBarrierDesc,
    next: BufferBarrierDesc,
    compute: bool,
    allow_rtas: bool,
) -> bool {
    if *dst == next {
        return true;
    }
    if (dst.sync_before, dst.sync_after) != (next.sync_before, next.sync_after) {
        return false;
    }
    let (Some(access_before), Some(access_after)) = (
        join_access(dst.access_before, next.access_before),
        join_access(dst.access_after, next.access_after),
    ) else {
        return false;
    };
    let candidate = BufferBarrierDesc {
        sync_before: dst.sync_before,
        sync_after: dst.sync_after,
        access_before,
        access_after,
    };
    if is_valid_buffer_barrier(candidate, compute, allow_rtas) {
        *dst = candidate;
        true
    } else {
        false
    }
}

/// Merges `next` into `dst` for the SAME `ID3D12Resource` inside one `Barrier()`
/// call (or across barrier-only lists with no intervening GPU work), enforcing
/// D3D12 Debug Layer rule `#1334` (at most one `D3D12_BUFFER_BARRIER` per
/// `pResource` per `Barrier()` call).
///
/// First attempts lossless absorption via [`absorb_buffer_barrier`]; otherwise
/// unions sync and access masks and re-validates via [`sanitize_buffer_barrier`].
#[inline]
pub fn merge_same_resource_barrier(
    dst: &mut BufferBarrierDesc,
    next: BufferBarrierDesc,
    compute: bool,
    allow_rtas: bool,
) -> bool {
    if absorb_buffer_barrier(dst, next, compute, allow_rtas) {
        return true;
    }
    let (Some(access_before), Some(access_after)) = (
        join_access(dst.access_before, next.access_before),
        join_access(dst.access_after, next.access_after),
    ) else {
        return false;
    };
    let joined = BufferBarrierDesc {
        sync_before: join_sync(dst.sync_before, next.sync_before),
        sync_after: join_sync(dst.sync_after, next.sync_after),
        access_before,
        access_after,
    };
    if let Some(valid) = sanitize_buffer_barrier(joined, compute, allow_rtas) {
        *dst = valid;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_and_texture_access_masks_are_disjoint() {
        assert_eq!(BUFFER_LEGAL_ACCESS & TEXTURE_ONLY_ACCESS, 0);
        assert_eq!(BUFFER_LEGAL_SYNC & TEXTURE_ONLY_SYNC, 0);
        assert_eq!(
            PLAIN_BUFFER_LEGAL_ACCESS & (access::RTAS_READ | access::RTAS_WRITE),
            0
        );
    }

    #[test]
    fn enforces_sync_none_and_no_access_exclusivity() {
        assert!(is_valid_buffer_side(sync::NONE, access::NO_ACCESS));
        assert!(!is_valid_buffer_side(sync::NONE, access::COMMON));
        assert!(!is_valid_buffer_side(sync::NONE, access::SHADER_RESOURCE));
        assert!(!is_valid_buffer_side(sync::ALL, access::NO_ACCESS));
        assert!(!is_valid_buffer_side(
            sync::COMPUTE_SHADING,
            access::NO_ACCESS
        ));
        assert!(!is_valid_buffer_side(
            sync::COMPUTE_SHADING,
            access::NO_ACCESS | access::SHADER_RESOURCE
        ));
        // `SYNC_ALL` must stand alone.
        assert!(is_valid_buffer_side(sync::ALL, access::COMMON));
        assert!(!is_valid_buffer_side(
            sync::ALL | sync::COMPUTE_SHADING,
            access::COMMON
        ));
    }

    #[test]
    fn rejects_texture_only_bits_on_buffer_barriers() {
        for tex_access in [
            access::RENDER_TARGET,
            access::DEPTH_WRITE,
            access::DEPTH_READ,
            access::RESOLVE_DEST,
            access::RESOLVE_SOURCE,
            access::SHADING_RATE,
            access::VIDEO_DECODE_READ,
            access::VIDEO_ENCODE_WRITE,
        ] {
            assert!(!is_valid_buffer_side(sync::ALL, tex_access));
            let desc = BufferBarrierDesc::new(
                sync::ALL,
                sync::COMPUTE_SHADING,
                tex_access,
                access::SHADER_RESOURCE,
            );
            assert!(sanitize_buffer_barrier(desc, false, false).is_none());
        }
        // Mixed texture + buffer access strips the texture bit cleanly.
        let mixed = BufferBarrierDesc::new(
            sync::COMPUTE_SHADING,
            sync::COMPUTE_SHADING,
            access::UNORDERED_ACCESS | access::DEPTH_READ,
            access::SHADER_RESOURCE | access::RENDER_TARGET,
        );
        let clean = sanitize_buffer_barrier(mixed, false, false).expect("mixed should strip");
        assert_eq!(clean.access_before, access::UNORDERED_ACCESS);
        assert_eq!(clean.access_after, access::SHADER_RESOURCE);
    }

    #[test]
    fn validates_sync_to_access_compatibility_and_minimal_widening() {
        assert!(is_valid_buffer_side(
            sync::COMPUTE_SHADING,
            access::CONSTANT_BUFFER | access::SHADER_RESOURCE | access::UNORDERED_ACCESS
        ));
        assert!(!is_valid_buffer_side(
            sync::COMPUTE_SHADING,
            access::COPY_DEST
        ));
        assert!(is_valid_buffer_side(
            sync::EXECUTE_INDIRECT,
            access::INDIRECT_ARGUMENT
        ));
        assert!(!is_valid_buffer_side(
            sync::EXECUTE_INDIRECT,
            access::SHADER_RESOURCE
        ));
        assert!(is_valid_buffer_side(
            sync::COPY,
            access::COPY_SOURCE | access::COPY_DEST
        ));
        assert!(is_valid_buffer_side(
            sync::ALL_SHADING,
            access::VERTEX_BUFFER
                | access::CONSTANT_BUFFER
                | access::SHADER_RESOURCE
                | access::UNORDERED_ACCESS
        ));
        // `INDEX_BUFFER` requires `INDEX_INPUT`, `DRAW`, or `ALL` — not `ALL_SHADING` alone.
        assert!(!is_valid_buffer_side(
            sync::ALL_SHADING,
            access::INDEX_BUFFER
        ));
        // Sanitizer widens `ALL_SHADING` + `INDEX_BUFFER` minimally with `INDEX_INPUT`.
        let widened = sanitize_buffer_barrier(
            BufferBarrierDesc::new(
                sync::COPY,
                sync::ALL_SHADING,
                access::COPY_DEST,
                access::VERTEX_BUFFER | access::INDEX_BUFFER,
            ),
            false,
            false,
        )
        .expect("direct barrier widens index input");
        assert_eq!(widened.sync_after, sync::ALL_SHADING | sync::INDEX_INPUT);
        assert!(is_valid_buffer_barrier(widened, false, false));
    }

    #[test]
    fn rejects_rtas_on_plain_buffers_and_sanitizes_compute_queue() {
        let rtas_desc = BufferBarrierDesc::new(
            sync::RTAS_BUILD,
            sync::RAYTRACING,
            access::RTAS_WRITE,
            access::RTAS_READ,
        );
        assert!(sanitize_buffer_barrier(rtas_desc, false, false).is_none());
        assert!(sanitize_buffer_barrier(rtas_desc, false, true).is_some());

        // Hardware compute list strips graphics stages/accesses cleanly.
        let gfx_desc = BufferBarrierDesc::new(
            sync::ALL_SHADING,
            sync::PIXEL_SHADING | sync::EXECUTE_INDIRECT,
            access::UNORDERED_ACCESS,
            access::SHADER_RESOURCE | access::INDIRECT_ARGUMENT | access::INDEX_BUFFER,
        );
        let cmp = sanitize_buffer_barrier(gfx_desc, true, false).expect("compute sanitized");
        assert_eq!(cmp.sync_before, sync::COMPUTE_SHADING | sync::RAYTRACING);
        assert_eq!(
            cmp.sync_after,
            sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT
        );
        assert_eq!(
            cmp.access_after,
            access::SHADER_RESOURCE | access::INDIRECT_ARGUMENT
        );
        assert!(is_valid_buffer_barrier(cmp, true, false));
        assert!(cmp.feeds_indirect());
    }

    #[test]
    fn classifies_raw_war_waw_rar_hazards() {
        assert_eq!(
            classify_hazard(access::UNORDERED_ACCESS, access::SHADER_RESOURCE),
            HazardKind::ReadAfterWrite
        );
        assert_eq!(
            classify_hazard(access::COPY_DEST, access::VERTEX_BUFFER),
            HazardKind::ReadAfterWrite
        );
        assert_eq!(
            classify_hazard(access::SHADER_RESOURCE, access::COPY_DEST),
            HazardKind::WriteAfterRead
        );
        assert_eq!(
            classify_hazard(access::UNORDERED_ACCESS, access::UNORDERED_ACCESS),
            HazardKind::WriteAfterWrite
        );
        assert_eq!(
            classify_hazard(access::COMMON, access::COMMON),
            HazardKind::WriteAfterWrite
        );
        assert_eq!(
            classify_hazard(access::SHADER_RESOURCE, access::COPY_SOURCE),
            HazardKind::ReadAfterRead
        );
        assert!(is_pure_rar(access::SHADER_RESOURCE, access::VERTEX_BUFFER));
        assert!(!is_pure_rar(access::COMMON, access::SHADER_RESOURCE));
        assert_eq!(
            classify_hazard(access::NO_ACCESS, access::SHADER_RESOURCE),
            HazardKind::None
        );
    }

    #[test]
    fn absorbs_and_merges_same_resource_barriers() {
        let mut a = BufferBarrierDesc::new(
            sync::COMPUTE_SHADING,
            sync::COMPUTE_SHADING,
            access::UNORDERED_ACCESS,
            access::SHADER_RESOURCE,
        );
        let b = BufferBarrierDesc::new(
            sync::COMPUTE_SHADING,
            sync::COMPUTE_SHADING,
            access::UNORDERED_ACCESS,
            access::CONSTANT_BUFFER,
        );
        assert!(absorb_buffer_barrier(&mut a, b, false, false));
        assert_eq!(
            a.access_after,
            access::SHADER_RESOURCE | access::CONSTANT_BUFFER
        );

        // Different syncs are not absorbed by `absorb_buffer_barrier`,
        // but `merge_same_resource_barrier` unions them cleanly for `#1334`.
        let c = BufferBarrierDesc::new(
            sync::COPY,
            sync::EXECUTE_INDIRECT,
            access::COPY_DEST,
            access::INDIRECT_ARGUMENT,
        );
        assert!(!absorb_buffer_barrier(&mut a, c, false, false));
        assert!(merge_same_resource_barrier(&mut a, c, false, false));
        assert_eq!(a.sync_before, sync::COMPUTE_SHADING | sync::COPY);
        assert_eq!(a.sync_after, sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT);
        assert_eq!(
            a.access_before,
            access::UNORDERED_ACCESS | access::COPY_DEST
        );
        assert_eq!(
            a.access_after,
            access::SHADER_RESOURCE | access::CONSTANT_BUFFER | access::INDIRECT_ARGUMENT
        );
        assert!(is_valid_buffer_barrier(a, false, false));
    }
}
