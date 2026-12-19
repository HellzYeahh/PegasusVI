//! Lightweight per-frame scene resource handle snapshot (Section 4.5 Cold Wire).
//!
//! Stores opaque title object handles and GPU virtual addresses only (zero COM
//! ownership, zero locks, trivially `Copy`), ready for future frame-graph passes
//! and registered [`crate::hooks::FgPassHook`] consumers.

/// Per-frame handles to key scene targets and buffers observed during recording.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FgSceneHandles {
    /// Active top-level raytracing acceleration structure GPU virtual address.
    pub tlas_gpu_va: u64,
    /// Opaque GBuffer diffuse albedo title texture handle (`0` = unset).
    pub gbuffer_albedo: usize,
    /// Opaque GBuffer normals + roughness title texture handle (`0` = unset).
    pub gbuffer_normals_roughness: usize,
    /// Primary scene depth title texture handle (`0` = unset).
    pub depth: usize,
    /// Motion vectors title texture handle (`0` = unset).
    pub motion_vectors: usize,
    /// Clustered/local light buffer `(title_object, gpu_va, stride_or_count)`.
    pub light_buffer: Option<(usize, u64, u32)>,
    /// Active water reflection render target handles (`0` = unused slot).
    pub water_targets: [usize; 4],
    /// Pre-upscale HDR scene colour title texture handle (`0` = unset).
    pub pre_upscale_hdr: usize,
    /// Optional reflection dispatch surface kind from compute `ud[6]` (`0`=Opaque, `1`=Alpha, `2`=Water).
    pub reflection_kind: Option<u32>,
}

impl FgSceneHandles {
    /// Clears all per-frame handles back to their unset defaults.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns `true` when the core GBuffer + depth handles are populated.
    #[inline]
    pub const fn has_gbuffer(&self) -> bool {
        self.gbuffer_albedo != 0 && self.gbuffer_normals_roughness != 0 && self.depth != 0
    }

    /// Returns `true` when a valid TLAS GPU virtual address has been observed.
    #[inline]
    pub const fn has_tlas(&self) -> bool {
        self.tlas_gpu_va != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_handles_default_empty_and_reset_cleanly() {
        let mut h = FgSceneHandles::default();
        assert!(!h.has_gbuffer());
        assert!(!h.has_tlas());
        assert!(h.light_buffer.is_none());
        assert_eq!(h.water_targets, [0; 4]);

        h.tlas_gpu_va = 0x1000_0000;
        h.gbuffer_albedo = 0x10;
        h.gbuffer_normals_roughness = 0x20;
        h.depth = 0x30;
        h.motion_vectors = 0x40;
        h.light_buffer = Some((0x50, 0x2000_0000, 128));
        h.water_targets = [0x60, 0x70, 0, 0];
        h.pre_upscale_hdr = 0x80;
        h.reflection_kind = Some(2);
        assert!(h.has_gbuffer());
        assert!(h.has_tlas());

        h.reset();
        assert_eq!(h, FgSceneHandles::default());
        assert_eq!(h.reflection_kind, None);
    }
}
