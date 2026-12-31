//! Pure RAGE allocation purpose classification, heap-backing selection, and
//! VRAM-tiered D3D12MA block sizing for PegasusVI Stage `43A`.
//!
//! Every RAGE buffer and texture allocation is classified **once** at creation
//! from verified retail `mem_flags`, `bind_flags`, and lifecycle flags so hot
//! frame paths never re-infer ownership heuristically.

/// Dedicated/simulated VRAM threshold (`10 GiB`) separating low-VRAM (`32 MiB`)
/// and standard/high-VRAM (`64 MiB`) D3D12MA pool block sizes.
pub const VRAM_BLOCK_THRESHOLD_BYTES: u64 = 10 << 30;

/// D3D12MA pool block size (`32 MiB`) for `< 10 GiB` GPUs and `AnvilSim 8 GB`.
pub const D3D12MA_BLOCK_BYTES_LOW_VRAM: u64 = 32 << 20;

/// D3D12MA pool block size (`64 MiB`) for `>= 10 GiB` GPUs.
pub const D3D12MA_BLOCK_BYTES_HIGH_VRAM: u64 = 64 << 20;

/// RAGE `mem_flags` low 2 bits (`cpu_kind`): `0`/`1` = write-combined GPU heap,
/// `2`/`3` = coherent CPU-cached heap (matches `crate::wcheap::cpu_kind`).
pub const RAGE_CPU_KIND_MASK: u16 = 0x0003;

/// RAGE `mem_flags` bit 4 (`(mem_flags >> 3) & 2`): marks GPU-to-CPU readback memory.
pub const RAGE_MEM_FLAG_READBACK: u16 = 0x0010;

/// RAGE `mem_flags` format mask (`mem_flags & 0x1F80 == 0x0980`): texture surface.
pub const RAGE_MEM_FORMAT_MASK: u16 = 0x1F80;
pub const RAGE_MEM_FORMAT_TEXTURE: u16 = 0x0980;

/// RAGE `bind_flags` unordered-access bit (`0x80`).
pub const RAGE_BIND_FLAG_UAV: u16 = 0x0080;

/// RAGE `bind_flags` copy-destination bit (`0x100`) stripped on `ObjectRings`
/// members when no UAV bind is present (matches `wcheap/birth.rs:73-79`).
pub const RAGE_BIND_COPY_DEST_BIT: u16 = 0x0100;

/// RAGE `bind_flags` copy-destination masks verified in `gbuf_create_resource`.
pub const RAGE_BIND_COPY_DEST_A: u16 = 0x0104;
pub const RAGE_BIND_COPY_DEST_B: u16 = 0x0108;

/// Immutable allocation purpose assigned once at RAGE resource creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ResourcePurpose {
    /// GPU-written / UAV / render-target / depth-stencil / copy-dest / placed GPU
    /// textures & static GPU buffers (`DEFAULT` heap intent; eligible for `watch.rs`
    /// polling and CPU shadow-diff bypass once native-backed / GPU-owned).
    GpuOnly = 0,
    /// CPU-write / GPU-read buffers (`GPU_UPLOAD` ReBAR heap when available, or
    /// automatic staging-backed `UPLOAD` fallback on non-ReBAR GPUs).
    Upload = 1,
    /// GPU-write / CPU-readback rings and copy-back destinations (`READBACK` heap
    /// intent with fence-verified completion).
    Readback = 2,
    /// CPU-only allocations requiring zero D3D12 backing.
    CpuOnly = 3,
}

impl ResourcePurpose {
    /// Total number of [`ResourcePurpose`] variants (for fixed telemetry arrays).
    pub const COUNT: usize = 4;

    /// Stable zero-based array index (`0..4`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Stable human-readable label for telemetry and strict diagnostics.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GpuOnly => "gpu_only",
            Self::Upload => "upload",
            Self::Readback => "readback",
            Self::CpuOnly => "cpu_only",
        }
    }

    /// Whether allocations of this purpose are eligible to bypass `watch.rs`
    /// write-watch polling once authoritative GPU ownership is established.
    #[inline]
    #[must_use]
    pub const fn is_watch_exempt_candidate(self) -> bool {
        matches!(self, Self::GpuOnly | Self::Readback)
    }
}

/// Physical D3D12 heap backing intent or concrete residency class for a tracked entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HeapBacking {
    /// Device-local `D3D12_HEAP_TYPE_DEFAULT` VRAM.
    Default = 0,
    /// Device-local CPU-visible `D3D12_HEAP_TYPE_GPU_UPLOAD` (Resizable BAR).
    GpuUploadRebar = 1,
    /// System-memory `D3D12_HEAP_TYPE_UPLOAD` staging fallback for non-ReBAR adapters.
    UploadStagingFallback = 2,
    /// System-memory `D3D12_HEAP_TYPE_READBACK` destination.
    Readback = 3,
    /// System-memory `D3D12_HEAP_TYPE_CUSTOM` (`WRITE_BACK` + `L0`) cached constant heap.
    CachedWriteBackL0 = 4,
    /// Title-backed system RAM with no dedicated host D3D12 resource.
    TitleBacked = 5,
}

impl HeapBacking {
    /// Stable human-readable label for telemetry and diagnostics.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::GpuUploadRebar => "gpu_upload_rebar",
            Self::UploadStagingFallback => "upload_staging_fallback",
            Self::Readback => "readback",
            Self::CachedWriteBackL0 => "cached_write_back_l0",
            Self::TitleBacked => "title_backed",
        }
    }
}

/// Extracts RAGE's 2-bit `cpu_kind` (`mem_flags & 0b11`):
/// `< 2` allocates from the write-combined GPU heap; `>= 2` uses the coherent CPU heap.
#[inline]
#[must_use]
pub const fn rage_cpu_kind(mem_flags: u16) -> u16 {
    mem_flags & RAGE_CPU_KIND_MASK
}

/// Applies `wcheap/birth.rs:73-79` `ObjectRings` bind normalization: strips
/// `COPY_DEST_BIT` (`0x100`) for object-ring members that do not carry `UAV` (`0x80`).
#[inline]
#[must_use]
pub const fn normalized_ring_bind(bind_flags: u16, is_object_ring: bool) -> u16 {
    if is_object_ring && (bind_flags & RAGE_BIND_FLAG_UAV) == 0 {
        bind_flags & !RAGE_BIND_COPY_DEST_BIT
    } else {
        bind_flags
    }
}

/// Returns `true` when `bind_flags` allows GPU shader UAV or copy-destination writes.
#[inline]
#[must_use]
pub const fn has_gpu_write_bind(bind_flags: u16) -> bool {
    (bind_flags & RAGE_BIND_FLAG_UAV) != 0
        || bind_flags == RAGE_BIND_COPY_DEST_A
        || bind_flags == RAGE_BIND_COPY_DEST_B
}

/// Returns `true` when `mem_flags` carries RAGE's texture format marker (`0x0980`).
#[inline]
#[must_use]
pub const fn is_texture_mem_flags(mem_flags: u16) -> bool {
    (mem_flags & RAGE_MEM_FORMAT_MASK) == RAGE_MEM_FORMAT_TEXTURE
}

/// Classifies a RAGE buffer allocation **once** at creation (`gbuf_create_resource`)
/// from verified retail `mem_flags`, `bind_flags`, and thread-local ring context,
/// matching `wcheap/birth.rs:73-86` (`cpu_kind(mem_flags) < 2` and `ObjectRings`
/// `COPY_DEST_BIT` stripping).
///
/// Classification precedence:
/// 1. Explicit `is_readback` or `mem_flags` readback bit (`0x10`) -> [`ResourcePurpose::Readback`].
/// 2. Texture-formatted `mem_flags` (`0x0980`) -> [`ResourcePurpose::GpuOnly`].
/// 3. Zero `bind_flags` -> [`ResourcePurpose::CpuOnly`].
/// 4. GPU-write bind on normalized `effective_bind` (`0x80` UAV, `0x104` / `0x108` copy-dest)
///    with write-combined heap `cpu_kind(mem_flags) < 2`:
///    - Standalone (`!is_ring`) or verified GPU-owned taken ring (`is_taken_ring`) -> [`ResourcePurpose::GpuOnly`].
///    - Plain CPU-written ring (`is_ring && !is_taken_ring`) -> [`ResourcePurpose::Upload`].
/// 5. Remaining GPU-bound buffers (VB/IB/CBV/SRV/indirect, `ObjectRings` with stripped
///    `COPY_DEST_BIT`, or coherent CPU heap `cpu_kind >= 2`) -> [`ResourcePurpose::Upload`].
#[inline]
#[must_use]
pub const fn classify_buffer_purpose_for_ring(
    mem_flags: u16,
    bind_flags: u16,
    is_ring: bool,
    is_taken_ring: bool,
    is_object_ring: bool,
    is_readback: bool,
) -> ResourcePurpose {
    if is_readback || (mem_flags & RAGE_MEM_FLAG_READBACK) != 0 {
        return ResourcePurpose::Readback;
    }
    if is_texture_mem_flags(mem_flags) {
        return ResourcePurpose::GpuOnly;
    }
    if bind_flags == 0 {
        return ResourcePurpose::CpuOnly;
    }
    let effective_bind = normalized_ring_bind(bind_flags, is_object_ring);
    if has_gpu_write_bind(effective_bind) && rage_cpu_kind(mem_flags) < 2 {
        if !is_ring || is_taken_ring {
            return ResourcePurpose::GpuOnly;
        }
        return ResourcePurpose::Upload;
    }
    ResourcePurpose::Upload
}

/// Classifies a RAGE buffer allocation **once** at creation (`gbuf_create_resource`)
/// without an active `ObjectRings` scope (delegating to [`classify_buffer_purpose_for_ring`]).
#[inline]
#[must_use]
pub const fn classify_buffer_purpose(
    mem_flags: u16,
    bind_flags: u16,
    is_ring: bool,
    is_taken_ring: bool,
    is_readback: bool,
) -> ResourcePurpose {
    classify_buffer_purpose_for_ring(
        mem_flags,
        bind_flags,
        is_ring,
        is_taken_ring,
        false,
        is_readback,
    )
}

/// Classifies a RAGE texture allocation **once** at creation
/// (`grcTexture::CreateResource`, `grcPlacedResource::Init`, or texture readback).
///
/// Readback targets take precedence (`Readback`); all other GPU textures
/// (render targets, depth-stencils, UAV textures, and placed/streamed sampled
/// textures) map to [`ResourcePurpose::GpuOnly`] (`DEFAULT` heap intent).
#[inline]
#[must_use]
pub const fn classify_texture_purpose(
    is_render_target: bool,
    is_depth_stencil: bool,
    is_uav: bool,
    is_readback: bool,
) -> ResourcePurpose {
    if is_readback {
        return ResourcePurpose::Readback;
    }
    let _ = (is_render_target, is_depth_stencil, is_uav);
    ResourcePurpose::GpuOnly
}

/// Selects the target [`HeapBacking`] for `purpose` given adapter ReBAR capability
/// (automatically honoring `AnvilSim` `PEGASUS_SIM_NO_REBAR` / `PEGASUS_BAR_UPLOAD=0`
/// via [`effective_rebar_available`]).
#[inline]
#[must_use]
pub const fn select_heap_backing(purpose: ResourcePurpose, rebar_available: bool) -> HeapBacking {
    match purpose {
        ResourcePurpose::GpuOnly => HeapBacking::Default,
        ResourcePurpose::Upload => {
            if rebar_available {
                HeapBacking::GpuUploadRebar
            } else {
                HeapBacking::UploadStagingFallback
            }
        }
        ResourcePurpose::Readback => HeapBacking::Readback,
        ResourcePurpose::CpuOnly => HeapBacking::TitleBacked,
    }
}

/// Evaluates effective ReBAR availability, respecting `AnvilSim` non-ReBAR clamping.
#[inline]
#[must_use]
pub fn effective_rebar_available(hw_rebar_supported: bool) -> bool {
    hw_rebar_supported && !pegasus_core::sim::no_rebar()
}

/// Pure VRAM-tiered D3D12MA pool block-size selector:
/// - `< 10 GiB` effective VRAM (including `8 GiB` cards and `AnvilSim 8 GB`) -> `32 MiB`.
/// - `>= 10 GiB` effective VRAM (`10 / 12 / 16 / 24 / 32 GiB`) -> `64 MiB`.
#[inline]
#[must_use]
pub const fn d3d12ma_block_size_bytes(effective_vram_bytes: u64) -> u64 {
    if effective_vram_bytes < VRAM_BLOCK_THRESHOLD_BYTES {
        D3D12MA_BLOCK_BYTES_LOW_VRAM
    } else {
        D3D12MA_BLOCK_BYTES_HIGH_VRAM
    }
}

/// Applies `AnvilSim` VRAM clamping (`pegasus_core::sim::clamp_vram_dedicated`)
/// before resolving the D3D12MA pool block size (`32 MiB` vs `64 MiB`).
#[inline]
#[must_use]
pub fn effective_d3d12ma_block_size_bytes(real_dedicated_vram_bytes: u64) -> u64 {
    let clamped = pegasus_core::sim::clamp_vram_dedicated(real_dedicated_vram_bytes);
    d3d12ma_block_size_bytes(clamped)
}

/// Resolves the active D3D12MA block size for the live host adapter (honoring
/// `--card-budget` and `AnvilSim`).
#[inline]
#[must_use]
pub fn current_d3d12ma_block_size_bytes() -> u64 {
    effective_d3d12ma_block_size_bytes(crate::cardmem::effective_vram_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn buffer_purpose_classification_covers_all_rage_variants() {
        // Standalone UAV (0x80) and copy-dest (0x104 / 0x108) -> GpuOnly.
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0080, false, false, false),
            ResourcePurpose::GpuOnly
        );
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0104, false, false, false),
            ResourcePurpose::GpuOnly
        );
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0108, false, false, false),
            ResourcePurpose::GpuOnly
        );

        // Taken GPU rings (shallow water, RT instance rings, rw_uav3) -> GpuOnly.
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0080, true, true, false),
            ResourcePurpose::GpuOnly
        );
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0108, true, true, false),
            ResourcePurpose::GpuOnly
        );

        // Plain ring with copy-dest (e.g. rec64 CPU-written ring) or UAV -> Upload (never watch-exempt!).
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0108, true, false, false),
            ResourcePurpose::Upload
        );
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0080, true, false, false),
            ResourcePurpose::Upload
        );

        // Readback flag (mem_flags bit 0x10) or explicit is_readback -> Readback even with UAV/ring.
        assert_eq!(
            classify_buffer_purpose(0x0014, 0x0080, true, false, false),
            ResourcePurpose::Readback
        );
        assert_eq!(
            classify_buffer_purpose(0x0014, 0x0080, true, true, false),
            ResourcePurpose::Readback
        );
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0008, false, false, true),
            ResourcePurpose::Readback
        );
        assert_eq!(
            classify_buffer_purpose(0x0000, 0x0000, false, false, true),
            ResourcePurpose::Readback
        );

        // Standard CPU-write / GPU-read buffers (VB=0x1, IB=0x2, CBV=0x4, SRV=0x8, indirect=0x20).
        for bind in [0x0001u16, 0x0002, 0x0004, 0x0008, 0x000F, 0x0020] {
            assert_eq!(
                classify_buffer_purpose(0x0004, bind, false, false, false),
                ResourcePurpose::Upload,
                "bind={bind:#x}"
            );
            assert_eq!(
                classify_buffer_purpose(0x0006, bind, true, false, false),
                ResourcePurpose::Upload,
                "ring bind={bind:#x}"
            );
        }

        // Texture-formatted mem_flags (0x0980) -> GpuOnly unless readback.
        assert_eq!(
            classify_buffer_purpose(0x0984, 0x0008, false, false, false),
            ResourcePurpose::GpuOnly
        );
        assert_eq!(
            classify_buffer_purpose(0x0994, 0x0008, false, false, false),
            ResourcePurpose::Readback
        );

        // Zero bind flags & non-readback & non-texture -> CpuOnly (even inside taken ring).
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0000, false, false, false),
            ResourcePurpose::CpuOnly
        );
        assert_eq!(
            classify_buffer_purpose(0x0002, 0x0000, true, false, false),
            ResourcePurpose::CpuOnly
        );
        assert_eq!(
            classify_buffer_purpose(0x0004, 0x0000, true, true, false),
            ResourcePurpose::CpuOnly
        );

        // Coherent CPU heap (`cpu_kind(mem_flags) >= 2`, e.g. 0x0006 / 0x0007) MUST NOT
        // be classified as `GpuOnly` even with UAV/copy-dest binds (matches `wcheap/birth.rs:84`).
        for coherent_flags in [0x0002u16, 0x0003, 0x0006, 0x0007] {
            assert_eq!(
                classify_buffer_purpose(coherent_flags, 0x0080, false, false, false),
                ResourcePurpose::Upload,
                "coherent UAV flags={coherent_flags:#x}"
            );
            assert_eq!(
                classify_buffer_purpose(coherent_flags, 0x0108, false, false, false),
                ResourcePurpose::Upload,
                "coherent copy-dest flags={coherent_flags:#x}"
            );
            assert_eq!(
                classify_buffer_purpose(coherent_flags, 0x0080, true, true, false),
                ResourcePurpose::Upload,
                "coherent taken-ring flags={coherent_flags:#x}"
            );
        }
        // Coherent readback (`0x0016` = alloc|readback|cpu_kind=2) still classifies as Readback.
        assert_eq!(
            classify_buffer_purpose(0x0016, 0x0080, false, false, false),
            ResourcePurpose::Readback
        );

        // `ObjectRings` (`rec64`, bind 0x108 / 0x104 without UAV): strips `COPY_DEST_BIT` (`0x100`),
        // classifying as `Upload` even if nested inside a taken-ring scope (`wcheap/birth.rs:73-79`).
        assert_eq!(
            classify_buffer_purpose_for_ring(0x0004, 0x0108, true, false, true, false),
            ResourcePurpose::Upload
        );
        assert_eq!(
            classify_buffer_purpose_for_ring(0x0004, 0x0108, true, true, true, false),
            ResourcePurpose::Upload
        );
        assert_eq!(
            classify_buffer_purpose_for_ring(0x0004, 0x0104, true, true, true, false),
            ResourcePurpose::Upload
        );
        // `ObjectRings` with explicit UAV bit (`0x0180`) keeps UAV -> `GpuOnly` when taken/standalone.
        assert_eq!(
            classify_buffer_purpose_for_ring(0x0004, 0x0180, true, true, true, false),
            ResourcePurpose::GpuOnly
        );
    }

    #[test]
    fn texture_purpose_classification_covers_all_combinations() {
        for rt in [false, true] {
            for ds in [false, true] {
                for uav in [false, true] {
                    assert_eq!(
                        classify_texture_purpose(rt, ds, uav, false),
                        ResourcePurpose::GpuOnly
                    );
                    assert_eq!(
                        classify_texture_purpose(rt, ds, uav, true),
                        ResourcePurpose::Readback
                    );
                }
            }
        }
    }

    #[test]
    fn heap_backing_selection_respects_rebar_capability() {
        assert_eq!(
            select_heap_backing(ResourcePurpose::GpuOnly, true),
            HeapBacking::Default
        );
        assert_eq!(
            select_heap_backing(ResourcePurpose::GpuOnly, false),
            HeapBacking::Default
        );
        assert_eq!(
            select_heap_backing(ResourcePurpose::Upload, true),
            HeapBacking::GpuUploadRebar
        );
        assert_eq!(
            select_heap_backing(ResourcePurpose::Upload, false),
            HeapBacking::UploadStagingFallback
        );
        assert_eq!(
            select_heap_backing(ResourcePurpose::Readback, true),
            HeapBacking::Readback
        );
        assert_eq!(
            select_heap_backing(ResourcePurpose::CpuOnly, true),
            HeapBacking::TitleBacked
        );
    }

    #[test]
    fn vram_block_sizing_tiers_8gb_16gb_32gb_and_threshold() {
        // Unprobed (0), 6 GB, 8 GB, 9.99 GB -> 32 MiB (AnvilSim 8 GB safe).
        assert_eq!(d3d12ma_block_size_bytes(0), 32 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(6 * GIB), 32 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(8 * GIB), 32 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(10 * GIB - 1), 32 * MIB);

        // 10 GB, 12 GB, 16 GB, 24 GB, 32 GB -> 64 MiB.
        assert_eq!(d3d12ma_block_size_bytes(10 * GIB), 64 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(12 * GIB), 64 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(16 * GIB), 64 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(24 * GIB), 64 * MIB);
        assert_eq!(d3d12ma_block_size_bytes(32 * GIB), 64 * MIB);
    }
}
