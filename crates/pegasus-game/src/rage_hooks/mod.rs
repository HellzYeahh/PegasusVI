//! Per-build RAGE engine hook catalog for `game_scarlett_master.exe`.
//!
//! Organizes verified function detour signatures, in-place byte rewrites,
//! call-site targets, and static global offsets by engine subsystem:
//! - [`memory`]: buffer pieces, streaming pager, WC heap, capacities, range allocator
//! - [`render`]: render phases, descriptor tables, viewports, upscaler, copy-back, heap events
//! - [`gameplay`]: settings manager, rain height range, audio mix unlock, speech diagnostics

mod gameplay;
mod memory;
mod render;
mod retail;

pub use crate::mip_catalog::DirectCallSite as CallSite;
pub use gameplay::{
    AudioMixUnlockSpec as AudioMixUnlock, RainHeightSpec as RainHeightRange,
    SettingsMgrSpec as SettingsManager, SharpenMirrorSpec as SharpenMirror,
    SpeechDiagSpec as Speech, TimecycleHookSpec as Timecycle,
};
pub use memory::{
    BufferPiecesCalls as PiecesCalls, BufferPiecesGlobals as PiecesGlobals,
    BufferPiecesSpec as Pieces, MemoryCapacitiesSpec as Capacities,
    PagerReadbackCalls as ReadbackCalls, RangeAllocatorSpec as RangeAllocator,
    StreamPagerSpec as StreamPager, StreamedChunksSpec as StreamedChunks,
    TtdbBudgetSpec as TtdbBudget, WatchedRingSpec as WatchedRings, WcHeapSpec as WcHeapWrites,
};
pub use render::{
    CopyBackSpec as CopyBack, CopyBackTitleCalls as CopyBackCalls,
    CopyBackTitleGlobals as CopyBackGlobals, DescriptorTablesSpec as DescriptorTables,
    FrameHeapSpec as FrameHeapGlobals, GlobalTablesSpec as GlobalTables,
    HeapEventsSpec as HeapEvents, MaterialInstSpec as MaterialInstances,
    MipCountersSpec as MipCounts, RecordPoolSpec as RecordPool, RenderPhasesSpec as RenderPhases,
    TransientPoolSpec as TransientPages, UpscalerModeSpec as UpscalerMode,
    VideoPlanesSpec as VideoPlanes, ViewItemsSpec as ViewItems, ViewportTableSpec as Viewports,
    WaterSetBSpec as WaterSetB,
};

pub(crate) type ImgRva = usize;
pub(crate) type StructOff = usize;
pub(crate) type ByteSlice = &'static [u8];
pub(crate) type IndexSlice = &'static [usize];

/// Verified entry signature for a title function detoured or replaced at runtime.
#[derive(Debug, Clone, Copy)]
pub struct DetourTarget {
    /// Image RVA of the function entry point.
    pub rva: ImgRva,
    /// Leading whole instructions (`>= 5` bytes) verified prior to patching.
    pub entry: ByteSlice,
    /// Byte offsets within `entry` holding 32-bit RIP-relative displacements to relocate.
    pub rip_fixups: IndexSlice,
}

/// Public compatibility alias for [`DetourTarget`].
pub type Function = DetourTarget;

/// Verified equal-length machine-code rewrite in title code.
#[derive(Debug, Clone, Copy)]
pub struct ByteRewrite {
    pub rva: ImgRva,
    pub old: ByteSlice,
    pub new: ByteSlice,
}

/// Public compatibility alias for [`ByteRewrite`].
pub type Load = ByteRewrite;

pub(crate) const fn fn_detour(rva: ImgRva, entry: ByteSlice) -> DetourTarget {
    DetourTarget {
        rva,
        entry,
        rip_fixups: &[],
    }
}

pub(crate) const fn fn_detour_rip(
    rva: ImgRva,
    entry: ByteSlice,
    rip_relative: IndexSlice,
) -> DetourTarget {
    DetourTarget {
        rva,
        entry,
        rip_fixups: rip_relative,
    }
}

pub(crate) const fn byte_rewrite(rva: ImgRva, old: ByteSlice, new: ByteSlice) -> ByteRewrite {
    ByteRewrite { rva, old, new }
}

/// Complete per-build RAGE hook catalog consumed by `apps/pegasus` and `pegasus-hle`.
#[derive(Debug, Clone, Copy)]
pub struct BuildHookCatalog {
    pub blake3: &'static str,
    pub pieces: Option<memory::BufferPiecesSpec>,
    pub streamed: Option<memory::StreamedChunksSpec>,
    pub stream_pager: Option<memory::StreamPagerSpec>,
    pub render_phases: Option<render::RenderPhasesSpec>,
    pub render_phases_create: Option<DetourTarget>,
    pub ingame_tick: Option<DetourTarget>,
    pub post_frame_token: Option<DetourTarget>,
    pub global_tables: Option<render::GlobalTablesSpec>,
    pub descriptor_tables: Option<render::DescriptorTablesSpec>,
    pub wcheap: Option<memory::WcHeapSpec>,
    pub upscaler_mode: Option<render::UpscalerModeSpec>,
    pub capacities: Option<memory::MemoryCapacitiesSpec>,
    pub range_allocator: Option<memory::RangeAllocatorSpec>,
    pub ttdb_budget: Option<memory::TtdbBudgetSpec>,
    pub subrender: Option<&'static crate::worker_scaling::WorkerScaleConfig>,
    pub viewports: Option<render::ViewportTableSpec>,
    pub bvh_alloc: Option<DetourTarget>,
    pub bvh_free: Option<DetourTarget>,
    pub bvh_arena: Option<ImgRva>,
    pub bvh_alloc_fail: Option<ImgRva>,
    pub view_pool_free: Option<DetourTarget>,
    pub stream_band: Option<DetourTarget>,
    pub settings: Option<gameplay::SettingsMgrSpec>,
    pub copy_back: Option<render::CopyBackSpec>,
    pub mip_counts: Option<render::MipCountersSpec>,
    pub video_planes: Option<render::VideoPlanesSpec>,
    pub heap_events: Option<render::HeapEventsSpec>,
    pub rain_height_range: Option<gameplay::RainHeightSpec>,
    pub speech: Option<gameplay::SpeechDiagSpec>,
    pub audio_mix_unlock: Option<gameplay::AudioMixUnlockSpec>,
    pub sphere_cull: Option<DetourTarget>,
    pub timecycle: Option<gameplay::TimecycleHookSpec>,
    pub constant_alignments: IndexSlice,
}

/// Public compatibility alias for [`BuildHookCatalog`].
pub type Hooks = BuildHookCatalog;

const BUILD_CATALOG: &[BuildHookCatalog] = &[retail::RETAIL_SCARLETT_HOOKS];

/// Looks up the RAGE hook catalog for a title executable matching `exe_hash` (BLAKE3 hex).
pub fn lookup_hooks(exe_hash: &str) -> Option<&'static BuildHookCatalog> {
    BUILD_CATALOG
        .iter()
        .find(|entry| entry.blake3.eq_ignore_ascii_case(exe_hash))
}

/// Public compatibility alias for [`lookup_hooks`].
pub use lookup_hooks as hooks;

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_detour_target(target: DetourTarget) {
        assert!(
            (5..=19).contains(&target.entry.len()),
            "detour at {:#x} has invalid prologue length {}",
            target.rva,
            target.entry.len()
        );
        for &off in target.rip_fixups {
            assert!(
                off + 4 <= target.entry.len(),
                "rip_relative offset {off} out of bounds at {:#x}",
                target.rva
            );
        }
    }

    #[test]
    fn audio_mix_early_return_patch_targets_unlocking_epilogue() {
        for entry in BUILD_CATALOG {
            let Some(mix) = entry.audio_mix_unlock else {
                continue;
            };
            assert_eq!(&mix.bytes[..2], &[0x0F, 0x84]);
            let after_je = mix.rva as i64 + 6;
            let orig_disp = i32::from_le_bytes(mix.bytes[2..6].try_into().unwrap()) as i64;
            assert!(after_je + orig_disp > mix.tail as i64);

            let rewritten = mix.patched().expect("tail within rel32 reach");
            assert_eq!(&rewritten[..2], &[0x0F, 0x84]);
            let new_disp = i32::from_le_bytes(rewritten[2..6].try_into().unwrap()) as i64;
            assert_eq!(after_je + new_disp, mix.tail as i64);
        }

        let retail_mix = lookup_hooks(crate::RETAIL_SCARLETT_BLAKE3)
            .and_then(|cat| cat.audio_mix_unlock)
            .expect("retail build audio_mix_unlock");
        assert_eq!(
            retail_mix.patched(),
            Some([0x0F, 0x84, 0x32, 0x05, 0x00, 0x00])
        );
    }

    #[test]
    fn retail_hook_signatures_and_byte_rewrites_are_well_formed() {
        let cat = lookup_hooks(crate::RETAIL_SCARLETT_BLAKE3).expect("retail build present");
        let pieces = cat.pieces.expect("pieces");
        for f in [
            pieces.create,
            pieces.lock,
            pieces.graphics_root_view,
            pieces.compute_root_view,
            pieces.bvh_geometry,
            pieces.uav_alias,
        ] {
            verify_detour_target(f);
        }
        for rw in pieces.loads {
            assert_eq!(rw.old.len(), rw.new.len());
            assert!(!rw.old.is_empty());
        }
        let ra = cat.range_allocator.expect("range_allocator");
        verify_detour_target(ra.slot_ensure);
        assert_eq!(
            ra.is_free_node_head.old.len(),
            ra.is_free_node_head.new.len()
        );
        let ttdb = cat.ttdb_budget.expect("ttdb_budget");
        verify_detour_target(ttdb.set_mode);
        assert_eq!(ttdb.limits, cat.mip_counts.expect("mip_counts").limits);
        verify_detour_target(cat.sphere_cull.expect("sphere_cull"));
        verify_detour_target(cat.post_frame_token.expect("post_frame_token"));
        verify_detour_target(cat.view_pool_free.expect("view_pool_free"));

        let mirror = cat
            .settings
            .expect("settings")
            .sharpen_mirror
            .expect("sharpen_mirror");
        assert_eq!(mirror.verify_bytes.len(), 16);
        // Leading instruction: `vmovss xmm0, dword ptr [rax + 0x2c8]`
        assert_eq!(
            u32::from_le_bytes(mirror.verify_bytes[4..8].try_into().unwrap()),
            0x02C8
        );
        // Trailing instruction: `vmovss dword ptr [rip + rel32], xmm0` -> `global_rva`
        let disp = i32::from_le_bytes(mirror.verify_bytes[12..16].try_into().unwrap()) as i64;
        assert_eq!(
            mirror.verify_rva as i64 + 16 + disp,
            mirror.global_rva as i64
        );

        let tc = cat.timecycle.expect("timecycle");
        verify_detour_target(tc.apply_modifiers);
        assert_eq!(tc.copy_verify_bytes.len(), 24);
        let dst_disp = i32::from_le_bytes(tc.copy_verify_bytes[7..11].try_into().unwrap()) as i64;
        let src_disp = i32::from_le_bytes(tc.copy_verify_bytes[14..18].try_into().unwrap()) as i64;
        let copy_len =
            u32::from_le_bytes(tc.copy_verify_bytes[20..24].try_into().unwrap()) as usize;
        assert_eq!(
            tc.copy_verify_rva as i64 + 11 + dst_disp,
            tc.render_frame_rva as i64
        );
        assert_eq!(
            tc.copy_verify_rva as i64 + 18 + src_disp,
            tc.update_frame_rva as i64
        );
        assert_eq!(copy_len, tc.frame_bytes);
        assert_eq!(tc.update_frame_rva + tc.frame_bytes, tc.render_frame_rva);
        assert_eq!(tc.var_count, crate::timecycle::TIMECYCLE_VAR_COUNT);
        assert_eq!(tc.frame_bytes, crate::timecycle::TIMECYCLE_FRAME_BYTES);

        assert_eq!(tc.refl_rough_load_verify_bytes.len(), 8);
        let load_disp =
            i32::from_le_bytes(tc.refl_rough_load_verify_bytes[4..8].try_into().unwrap()) as i64;
        assert_eq!(
            tc.refl_rough_load_verify_rva as i64 + 8 + load_disp,
            tc.refl_rough_cap_rva as i64
        );

        assert_eq!(tc.refl_rough_store_verify_bytes.len(), 8);
        let store_disp =
            i32::from_le_bytes(tc.refl_rough_store_verify_bytes[4..8].try_into().unwrap()) as i64;
        assert_eq!(
            tc.refl_rough_store_verify_rva as i64 + 8 + store_disp,
            tc.refl_rough_cap_rva as i64
        );
    }
}
