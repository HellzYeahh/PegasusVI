//! Per-build RAGE engine hook catalog for `game_scarlett_master.exe`.
//!
//! Organizes verified function detour signatures, in-place byte rewrites,
//! call-site targets, and static global offsets by engine subsystem:
//! - [`memory`]: buffer pieces, streaming pager, WC heap, capacities, range allocator
//! - [`render`]: render phases, descriptor tables, viewports, upscaler, copy-back, heap events
//! - [`gameplay`]: settings manager, rain height range, audio mix unlock, speech diagnostics

mod crash_shields;
mod gameplay;
mod memory;
mod phoenix_clwb;
pub mod phoenix_rage;
mod render;
mod retail;

pub use crate::mip_catalog::DirectCallSite as CallSite;
pub use crash_shields::{
    CrashShieldsSpec as CrashShields, DrawRecordPoolShieldSpec as DrawRecordPoolShield,
    FrameYieldGuardSpec as FrameYieldGuard, ScriptVmGuardSpec as ScriptVmGuard,
    VisibleObjectListGuardSpec as VisibleObjectListGuard,
};
pub use phoenix_clwb::PhoenixClwbSpec as PhoenixClwb;
pub use phoenix_rage::{GrcCmdBufLayout, GrcContextLayout, PhoenixRageSpec};
pub use gameplay::{
    AudioMixUnlockSpec as AudioMixUnlock, CpuTurboSpec as CpuTurbo, CsmQualitySpec as CsmQuality,
    GiProbeLatchSpec as GiProbeLatch, GiUltraFixSpec as GiUltraFix,
    HairTileShadowsSpec as HairTileShadows, LodScalePersistSpec as LodScalePersist,
    MipStreamingSpec as MipStreaming, PostFxSpec as PostFx, RainHeightSpec as RainHeightRange,
    RtDistantFullSpec as RtDistantFull, SamplerRebuildSpec as SamplerRebuild,
    SettingsMgrSpec as SettingsManager, SharpenMirrorSpec as SharpenMirror,
    SpeechDiagSpec as Speech, TimecycleHookSpec as Timecycle, TreeLodClampSpec as TreeLodClamp,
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
    pub hair_tile_shadows: Option<gameplay::HairTileShadowsSpec>,
    pub tree_lod_clamp: Option<gameplay::TreeLodClampSpec>,
    pub lod_scale_persist: Option<gameplay::LodScalePersistSpec>,
    pub sampler_rebuild: Option<gameplay::SamplerRebuildSpec>,
    pub rt_distant_full: Option<gameplay::RtDistantFullSpec>,
    pub gi_probe_latch: Option<gameplay::GiProbeLatchSpec>,
    pub csm_quality: Option<gameplay::CsmQualitySpec>,
    pub gi_ultra_fix: Option<gameplay::GiUltraFixSpec>,
    pub phoenix_clwb: Option<phoenix_clwb::PhoenixClwbSpec>,
    pub phoenix_rage: Option<phoenix_rage::PhoenixRageSpec>,
    pub crash_shields: Option<crash_shields::CrashShieldsSpec>,
    pub cpu_turbo: Option<gameplay::CpuTurboSpec>,
    pub mip_streaming: Option<gameplay::MipStreamingSpec>,
    pub postfx: Option<gameplay::PostFxSpec>,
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

        let hair = cat.hair_tile_shadows.expect("hair_tile_shadows");
        assert_eq!(hair.rva, 0x003B_10A5);
        assert_eq!(hair.orig_bytes.len(), 40);
        let patched = hair.patched();
        assert_eq!(&patched[0..3], &[0x8B, 0x45, 0xF0]);
        assert_eq!(&patched[3..8], &[0xB9, 0x00, 0x00, 0x00, 0x10]);
        assert_eq!(&patched[8..10], &[0xEB, 0x1E]);
        assert_eq!(10 + i32::from(patched[9] as i8), 40);
        assert!(patched[10..].iter().all(|&b| b == 0x90));

        let tree = cat.tree_lod_clamp.expect("tree_lod_clamp");
        verify_detour_target(tree.frame_update);
        verify_detour_target(tree.switch_dist_fn);

        let lod_persist = cat.lod_scale_persist.expect("lod_scale_persist");
        verify_detour_target(lod_persist.reset_session);
        assert_eq!(lod_persist.store_verify_bytes.len(), 8);
        let lod_store_disp =
            i32::from_le_bytes(lod_persist.store_verify_bytes[4..8].try_into().unwrap()) as i64;
        assert_eq!(
            lod_persist.store_verify_rva as i64 + 8 + lod_store_disp,
            lod_persist.lod_scale_rva as i64
        );
        assert_eq!(tree.scale_mul_verify_bytes.len(), 8);
        let mul_disp =
            i32::from_le_bytes(tree.scale_mul_verify_bytes[4..8].try_into().unwrap()) as i64;
        assert_eq!(
            tree.scale_mul_verify_rva as i64 + 8 + mul_disp,
            tree.tree_lod_scale_rva as i64
        );
        assert_eq!(tree.mult_store_verify_bytes.len(), 8);
        let store_disp =
            i32::from_le_bytes(tree.mult_store_verify_bytes[4..8].try_into().unwrap()) as i64;
        assert_eq!(
            tree.mult_store_verify_rva as i64 + 8 + store_disp,
            tree.scaled_dist_mult_rva as i64
        );
        assert_eq!(tree.far_dist_verify_bytes.len(), 24);
        assert_eq!(
            tree.far_dist_verify_bytes[8] as usize,
            tree.arch_imposter_slot_at
        );
        assert_eq!(
            tree.far_dist_verify_bytes[14] as usize,
            tree.arch_has_imposter_at
        );
        assert_eq!(
            tree.far_dist_verify_bytes[22] as usize,
            tree.arch_imposter_far_at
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

        let csm = cat.csm_quality.expect("csm_quality");
        verify_detour_target(csm.get_res_fn);
        verify_detour_target(csm.pssm_split_fn);
        assert_eq!(csm.texel_scale_call_bytes.len(), 5);
        assert_eq!(csm.texel_scale_call_bytes[0], 0xE8);
        let csm_call_disp =
            i32::from_le_bytes(csm.texel_scale_call_bytes[1..5].try_into().unwrap()) as i64;
        assert_eq!(
            csm.texel_scale_call_rva as i64 + 5 + csm_call_disp,
            csm.get_res_fn.rva as i64
        );
        assert_eq!(csm.pssm_call_verify_bytes.len(), 5);
        assert_eq!(csm.pssm_call_verify_bytes[0], 0xE8);
        let pssm_call_disp =
            i32::from_le_bytes(csm.pssm_call_verify_bytes[1..5].try_into().unwrap()) as i64;
        assert_eq!(
            csm.pssm_call_verify_rva as i64 + 5 + pssm_call_disp,
            csm.pssm_split_fn.rva as i64
        );
        assert_eq!(csm.res_lut_expected_bytes.len(), 16);
        let lut: [u32; 4] = std::array::from_fn(|i| {
            u32::from_le_bytes(
                csm.res_lut_expected_bytes[i * 4..(i + 1) * 4]
                    .try_into()
                    .unwrap(),
            )
        });
        assert_eq!(lut, [1536, 1280, 2048, 4096]);

        let giu = cat.gi_ultra_fix.expect("gi_ultra_fix");
        verify_detour_target(giu.gi_create);
        verify_detour_target(giu.sr_create);
        verify_detour_target(giu.sr_destroy);
        verify_detour_target(giu.sr_upscale_update);
        assert_eq!(giu.q3_config_rva - giu.q2_config_rva, 0x100);
        // Verify GI probe clamp load/store RIP displacements point to `gi_probe_clamp_rva`.
        assert_eq!(giu.gi_probe_clamp_load_verify_bytes.len(), 7);
        let clamp_ld = i32::from_le_bytes(
            giu.gi_probe_clamp_load_verify_bytes[3..7]
                .try_into()
                .unwrap(),
        ) as i64;
        assert_eq!(
            giu.gi_probe_clamp_load_verify_rva as i64 + 7 + clamp_ld,
            giu.gi_probe_clamp_rva as i64
        );
        assert_eq!(giu.gi_probe_clamp_store_verify_bytes.len(), 6);
        let clamp_st = i32::from_le_bytes(
            giu.gi_probe_clamp_store_verify_bytes[2..6]
                .try_into()
                .unwrap(),
        ) as i64;
        assert_eq!(
            giu.gi_probe_clamp_store_verify_rva as i64 + 6 + clamp_st,
            giu.gi_probe_clamp_rva as i64
        );
        // Verify SR tile-list 2 alias branch (`0x01EE_CE61`) loads E680, E640, E660.
        assert_eq!(giu.sr_tile_list2_alias_verify_bytes.len(), 27);
        let tl1_disp = i32::from_le_bytes(
            giu.sr_tile_list2_alias_verify_bytes[3..7]
                .try_into()
                .unwrap(),
        ) as i64;
        let tl2_buf_disp = i32::from_le_bytes(
            giu.sr_tile_list2_alias_verify_bytes[10..14]
                .try_into()
                .unwrap(),
        ) as i64;
        let tl2_view_disp = i32::from_le_bytes(
            giu.sr_tile_list2_alias_verify_bytes[17..21]
                .try_into()
                .unwrap(),
        ) as i64;
        assert_eq!(
            giu.sr_tile_list2_alias_verify_rva as i64 + 7 + tl1_disp,
            giu.sr_tile_list1_buf_rva as i64
        );
        assert_eq!(
            giu.sr_tile_list2_alias_verify_rva as i64 + 14 + tl2_buf_disp,
            giu.sr_tile_list2_buf_rva as i64
        );
        assert_eq!(
            giu.sr_tile_list2_alias_verify_rva as i64 + 21 + tl2_view_disp,
            giu.sr_tile_list2_view_rva as i64
        );
        assert_eq!(giu.sr_upscale_get_verify_bytes.len(), 7);
        let up_disp =
            i32::from_le_bytes(giu.sr_upscale_get_verify_bytes[2..6].try_into().unwrap()) as i64;
        assert_eq!(
            giu.sr_upscale_get_verify_rva as i64 + 6 + up_disp,
            giu.sr_upscale_rva as i64
        );
        assert_eq!(giu.sr_create_flags_verify_bytes.len(), 14);
        let sa_disp =
            i32::from_le_bytes(giu.sr_create_flags_verify_bytes[2..6].try_into().unwrap()) as i64;
        assert_eq!(
            giu.sr_create_flags_verify_rva as i64 + 6 + sa_disp,
            giu.sr_spatial_alpha_rva as i64
        );
        let te_disp =
            i32::from_le_bytes(giu.sr_create_flags_verify_bytes[8..12].try_into().unwrap()) as i64;
        assert_eq!(
            giu.sr_create_flags_verify_rva as i64 + 12 + te_disp,
            giu.sr_temporal_enable_rva as i64
        );
        assert!(giu.sr_destroy_slot_arrays.len() >= 4);

        let phoenix = cat.phoenix_clwb.expect("phoenix_clwb");
        verify_detour_target(phoenix.clwb_range);
        verify_detour_target(phoenix.clwb_descriptor);
        verify_detour_target(phoenix.drawpacket_build);
        verify_detour_target(phoenix.tex_create_resource);
        verify_detour_target(phoenix.tex_create_placed);

        let pr = cat.phoenix_rage.expect("phoenix_rage");
        for f in [
            pr.flush_graphics_state,
            pr.flush_graphics_root_args,
            pr.flush_compute_direct,
            pr.flush_compute_async,
            pr.dispatch_direct,
            pr.dispatch_indirect_direct,
            pr.flush_enhanced_barriers,
            pr.emit_enhanced_barriers_direct,
            pr.emit_enhanced_barriers_async,
        ] {
            verify_detour_target(f);
        }
        assert_eq!(pr.flush_enhanced_barriers_full_bytes.len(), 14);
        assert_eq!(
            pr.flush_barriers_jne_target(),
            Some(pr.emit_enhanced_barriers_direct.rva),
            "0x04E3_4020 jne must target EmitEnhancedBarriers (0x0003_20E0)"
        );
        assert_eq!(
            pr.expected_dirty_masks(),
            (0x0000_03FF_FFFD_FFFF, 0x0000_0372_0002_F0FF)
        );
        assert_eq!(
            pr.ctx.direct_cmdbuf + pr.cmdbuf.cmdlist_off,
            pr.ctx.direct_cmdlist
        );
        assert_eq!(
            pr.ctx.async_cmdbuf + pr.cmdbuf.cmdlist_off,
            pr.ctx.async_cmdlist
        );

        // Pass 31: Crash-prevention shields.
        let cs = cat.crash_shields.expect("crash_shields");
        verify_detour_target(cs.visible_objects.push_record);
        assert_eq!(
            cs.visible_objects.records_base_rva
                + cs.visible_objects.records_cap * cs.visible_objects.record_stride,
            cs.visible_objects.records_cursor_rva
        );
        let vis_xadd_disp = i32::from_le_bytes(
            cs.visible_objects.xadd_verify_bytes[5..9]
                .try_into()
                .unwrap(),
        ) as i64;
        assert_eq!(
            cs.visible_objects.xadd_verify_rva as i64 + 9 + vis_xadd_disp,
            cs.visible_objects.records_cursor_rva as i64
        );
        verify_detour_target(cs.draw_record_pool.cfg_init);
        verify_detour_target(cs.draw_record_pool.alloc_record);
        assert_eq!(cs.draw_record_pool.record_stride, 48);
        assert_eq!(
            cs.draw_record_pool.crash_store_verify_bytes,
            &[0xC5, 0xFC, 0x11, 0x47, 0x10]
        );
        verify_detour_target(cs.frame_yield.frame_ctx_alloc);
        verify_detour_target(cs.frame_yield.frame_pool_alloc);
        let ctx_je_disp = i32::from_le_bytes(
            cs.frame_yield.frame_ctx_cmp_verify_bytes[7..11]
                .try_into()
                .unwrap(),
        ) as i64;
        assert_eq!(
            cs.frame_yield.frame_ctx_cmp_verify_rva as i64 + 11 + ctx_je_disp,
            cs.frame_yield.frame_ctx_int3_rva as i64
        );
        verify_detour_target(cs.script_vm.null_obj_lookup);
        assert_eq!(cs.script_vm.null_obj_site_bytes.len(), 6);
        assert_eq!(cs.script_vm.handle_deref_site_bytes.len(), 10);

        // Pass 31: CPU Turbo (zero-spin fence wait, job worker adaptive pop, XblInitialize stub).
        let turbo = cat.cpu_turbo.expect("cpu_turbo");
        verify_detour_target(turbo.fence_wait);
        verify_detour_target(turbo.xbl_initialize);
        assert_eq!(turbo.job_worker_pop_call.bytes[0], 0xE8);
        assert_eq!(turbo.xbl_init_caller_verify_bytes[0], 0xE8);
        let xbl_call_disp = i32::from_le_bytes(
            turbo.xbl_init_caller_verify_bytes[1..5].try_into().unwrap(),
        ) as i64;
        assert_eq!(
            turbo.xbl_init_caller_verify_rva as i64 + 5 + xbl_call_disp,
            turbo.xbl_initialize.rva as i64
        );

        // Pass 31: Upscaler mip-streaming scale & 28 m/s fast-driving pop-in bypass.
        let mip = cat.mip_streaming.expect("mip_streaming");
        verify_detour_target(mip.mip_update);
        verify_detour_target(mip.speed_init);
        let mip_st_disp = i32::from_le_bytes(
            mip.mip_scale_store_verify_bytes[4..8].try_into().unwrap(),
        ) as i64;
        assert_eq!(
            mip.mip_scale_store_verify_rva as i64 + 8 + mip_st_disp,
            mip.mip_scale_rva as i64
        );
        assert_eq!(mip.mip_scale_sq_rva, mip.mip_scale_rva + 4);
        let spd_28 = f32::from_le_bytes(mip.speed_const_verify_bytes[0..4].try_into().unwrap());
        let spd_100 = f32::from_le_bytes(mip.speed_const_verify_bytes[4..8].try_into().unwrap());
        assert_eq!(spd_28, 28.0);
        assert_eq!(spd_100, 100.0);

        // Pass 31: Zero-shader opt-in CPU PostFX toggles.
        let pfx = cat.postfx.expect("postfx");
        verify_detour_target(pfx.vignette);
        verify_detour_target(pfx.dark_edges);
        verify_detour_target(pfx.heat_haze);
        verify_detour_target(pfx.cutscene_black_bars);
        assert_eq!(pfx.lens_flare_call.bytes[0], 0xE8);
        let lf_disp =
            i32::from_le_bytes(pfx.lens_flare_call.bytes[1..5].try_into().unwrap()) as i64;
        assert_eq!(
            pfx.lens_flare_call.rva as i64 + 5 + lf_disp,
            pfx.lens_flare_fn_verify_rva as i64
        );

        // Visual/RT hooks: live sampler rebuild, full-rate distant RT shadows, GI probe latch.
        let smp = cat.sampler_rebuild.expect("sampler_rebuild");
        assert_eq!(smp.rebuild_verify_bytes.len(), 16);
        let smp_tbl_disp =
            i32::from_le_bytes(smp.rebuild_verify_bytes[10..14].try_into().unwrap()) as i64;
        assert_eq!(
            smp.rebuild_all_rva as i64 + 14 + smp_tbl_disp,
            smp.table_base_rva as i64
        );
        assert_eq!(smp.table_slots, 0x80);
        assert_eq!(smp.slot_stride, 0x24);

        let rtd = cat.rt_distant_full.expect("rt_distant_full");
        verify_detour_target(rtd.targets_create);
        assert_eq!(rtd.rt_dir_load_verify_bytes.len(), 7);
        assert_eq!(
            u32::from_le_bytes(rtd.rt_dir_load_verify_bytes[3..7].try_into().unwrap()) as usize,
            rtd.rt_dir_field_off
        );
        let half_store_disp =
            i32::from_le_bytes(rtd.half_rate_store_verify_bytes[5..9].try_into().unwrap()) as i64;
        assert_eq!(
            rtd.half_rate_store_verify_rva as i64 + 9 + half_store_disp,
            rtd.half_rate_flag_rva as i64
        );
        let stride_disp =
            i32::from_le_bytes(rtd.stride_verify_bytes[2..6].try_into().unwrap()) as i64;
        assert_eq!(
            rtd.stride_verify_rva as i64 + 7 + stride_disp,
            rtd.half_rate_flag_rva as i64
        );
        let dispatch_disp =
            i32::from_le_bytes(rtd.dispatch_verify_bytes[3..7].try_into().unwrap()) as i64;
        assert_eq!(
            rtd.dispatch_verify_rva as i64 + 7 + dispatch_disp,
            rtd.half_rate_flag_rva as i64
        );
        let resolve_disp =
            i32::from_le_bytes(rtd.resolve_verify_bytes[3..7].try_into().unwrap()) as i64;
        assert_eq!(
            rtd.resolve_verify_rva as i64 + 7 + resolve_disp,
            rtd.half_rate_flag_rva as i64
        );

        let gpl = cat.gi_probe_latch.expect("gi_probe_latch");
        assert_eq!(gpl.probe_clamp_rva, giu.gi_probe_clamp_rva);
        assert_eq!(gpl.probe_base_spacing_rva + 4, gpl.probe_clamp_rva);
        let base_st_disp =
            i32::from_le_bytes(gpl.base_store_verify_bytes[2..6].try_into().unwrap()) as i64;
        assert_eq!(
            gpl.base_store_verify_rva as i64 + 6 + base_st_disp,
            gpl.probe_base_spacing_rva as i64
        );
        let hires_clamp_disp =
            i32::from_le_bytes(gpl.is_hires_verify_bytes[2..6].try_into().unwrap()) as i64;
        assert_eq!(
            gpl.is_hires_verify_rva as i64 + 6 + hires_clamp_disp,
            gpl.probe_clamp_rva as i64
        );
        let hires_base_disp =
            i32::from_le_bytes(gpl.is_hires_verify_bytes[8..12].try_into().unwrap()) as i64;
        assert_eq!(
            gpl.is_hires_verify_rva as i64 + 12 + hires_base_disp,
            gpl.probe_base_spacing_rva as i64
        );
        let cb_rd_disp =
            i32::from_le_bytes(gpl.cb_read_verify_bytes[2..6].try_into().unwrap()) as i64;
        assert_eq!(
            gpl.cb_read_verify_rva as i64 + 6 + cb_rd_disp,
            gpl.probe_base_spacing_rva as i64
        );
    }
}
