//! Host DXR 1.1 / 1.2 acceleration structure translation layer.
//!
//! Hooks exported by [`crate::bvh`] intercept console `XboxBvhBuilder.dll`
//! prebuild, build, rehydrate, copy, and structure-memory allocation calls and
//! route them onto host D3D12 ray-tracing pipelines:
//! - [`prebuild`] queries exact host scratch/result footprints so title arenas
//!   and budgets match host GPU requirements.
//! - [`built`], [`rehydrated`], and [`copied`] decode packed console indices
//!   and quantized vertices via compute passes, remap TLAS instances to host
//!   BLAS addresses, and record native DXR builds and compacted-size queries.
//! - [`block`], [`freed`], and [`released`] manage VRAM arenas, slab-hosted
//!   prebuilt structures, Opacity Micromaps (`omm`), and BLAS superbatching
//!   (`superbatch`).
//! - [`pool`] maintains triangle position and instance copies for replacement
//!   shaders, while [`slots`] maps title descriptor-heap slots to host TLAS
//!   views.

pub(crate) mod blas_compact;
mod build;
mod compute;
mod device;
pub(crate) mod empty_scene;
mod flags;
#[cfg(feature = "diagnostics")]
mod hits;
mod inputs;
mod memory;
pub(crate) mod omm;
pub(crate) mod omm_abi;
pub mod packed_bvh_facts;
mod pool;
#[cfg(test)]
mod proof;
mod records;
#[cfg(feature = "diagnostics")]
mod report;
mod slots;
pub mod solarius;
pub mod solarius_abi;
pub(crate) mod static_index_cache;
mod superbatch;
mod tallies;
pub(crate) mod vault;

// --- Public & Crate-Visible API Surface ---
pub use self::device::{is_user_disabled, set_user_disabled, user_status_text};
pub use self::omm::{pair_bvh_geometry, record_hit_record_tls, register_hit_record_table};
#[allow(unused_imports)]
pub use self::packed_bvh_facts::{
    BvhHeaderFacts, PgbfFactRecord, bind_dehydrated_address, deserialize_facts,
    deserialize_pgbf_facts, load_facts_bytes, load_facts_file, lookup_header_words,
    lookup_pgbf_header_words, pgbf_entry_key, register_facts, serialize_facts,
};

pub(crate) use self::build::{built, copied, prebuild, rehydrated};
#[cfg_attr(not(feature = "diagnostics"), allow(unused_imports))]
pub(crate) use self::device::POSITION_COUNTS_AT;
pub(crate) use self::device::{
    SLOT_INSTANCES, SLOT_POOL, counters, instances_view, is_positions_slot, pool, status_info,
};
pub(crate) use self::memory::{block, freed, overlaps_rt_block, window_opened};
pub(crate) use self::omm::{
    OmmPolicy as OmmPolicySnapshot, OmmTelemetry as OmmTelemetrySnapshot,
    active_policy as omm_policy_snapshot,
    poll_summaries_on_present as poll_omm_summaries_on_present, telemetry as omm_telemetry,
    telemetry as omm_telemetry_snapshot, trim_to_pressure as trim_omm,
};
pub(crate) use self::records::{
    attach_live_top_keeps, is_gpu_built_tlas, note_gpu_built_tlas, record_unbuilt_tlas_inits,
    released, size_copied, structure,
};
#[cfg(feature = "diagnostics")]
pub(crate) use self::report::report;
pub(crate) use self::slots::{heap_structures, show};
pub(crate) use self::static_index_cache::trim_to_pressure as trim_static_indices;
pub(crate) use self::superbatch::{
    SuperBatchFlushReason, SuperBatchSnapshot, discard_pending_blas, flush_pending_blas,
    report_superbatch_line, superbatch_telemetry_snapshot,
    try_absorb_async_rt_scratch_barrier_groups, try_absorb_async_rt_scratch_barrier_legacy,
    try_absorb_scratch_barrier_groups, try_absorb_scratch_barrier_legacy,
};
pub(crate) use self::tallies::{walks_bound, walks_unbuilt};
pub(crate) use self::vault::{telemetry as vault_telemetry, trim_to_pressure as trim_vault};

/// Runtime toggle for Pass 23B `phase_78` (`DL_BUILD_BVH`) RT/BVH CPU acceleration
/// (`PEGASUS_PHASE78_OPT=1` default ON; `0`/`off`/`false` restores legacy paths for A/B).
#[inline]
pub(crate) fn phase78_opt_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_phase78_opt_env(pegasus_core::env::var_os("PEGASUS_PHASE78_OPT").as_deref())
    })
}

fn parse_phase78_opt_env(raw: Option<&std::ffi::OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            let t = s.trim();
            !(t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false"))
        }
    }
}

#[cfg(test)]
mod flag_and_shader_tests {
    use super::compute::{TRIANGLES, compile};
    use super::flags::{
        HOST_BOTTOMS_TRACE, HOST_NO_MINIMIZE, HOST_TOPS_FAST, HOST_TOPS_TRACE, MINIMIZE_MEMORY,
        PREFER_FAST_BUILD, PREFER_FAST_TRACE, build_words, flags_as,
    };

    #[test]
    fn phase78_opt_env_defaults_on_and_honors_kill_switch() {
        use std::ffi::OsStr;
        assert!(super::parse_phase78_opt_env(None));
        assert!(super::parse_phase78_opt_env(Some(OsStr::new("1"))));
        assert!(super::parse_phase78_opt_env(Some(OsStr::new("true"))));
        assert!(!super::parse_phase78_opt_env(Some(OsStr::new("0"))));
        assert!(!super::parse_phase78_opt_env(Some(OsStr::new("off"))));
        assert!(!super::parse_phase78_opt_env(Some(OsStr::new("FALSE"))));
    }

    #[test]
    fn disable_rt_env_defaults_none_and_honors_both_env_names() {
        use super::device::parse_disable_rt_env;
        assert_eq!(parse_disable_rt_env(None, None), None);
        assert_eq!(parse_disable_rt_env(Some("1"), None), Some(true));
        assert_eq!(parse_disable_rt_env(Some("on"), None), Some(true));
        assert_eq!(parse_disable_rt_env(Some("0"), None), Some(false));
        assert_eq!(parse_disable_rt_env(None, Some("off")), Some(true));
        assert_eq!(parse_disable_rt_env(None, Some("0")), Some(true));
        assert_eq!(parse_disable_rt_env(None, Some("on")), Some(false));
        assert_eq!(parse_disable_rt_env(None, Some("1")), Some(false));
        // Explicit PEGASUS_DISABLE_RT takes precedence over PEGASUS_RAY_TRACING.
        assert_eq!(parse_disable_rt_env(Some("1"), Some("on")), Some(true));
        assert_eq!(parse_disable_rt_env(Some("0"), Some("off")), Some(false));
    }

    #[test]
    fn build_flag_overrides_preserve_defaults_and_update_bit() {
        assert_eq!(
            (PREFER_FAST_TRACE, PREFER_FAST_BUILD, MINIMIZE_MEMORY),
            (4, 8, 16)
        );
        for raw_flags in 0..0x40 {
            assert_eq!(flags_as(0, false, raw_flags), raw_flags);
            assert_eq!(flags_as(0, true, raw_flags), raw_flags);
        }
        assert_eq!(build_words(""), 0);
        assert_eq!(build_words("title"), 0);
        assert_eq!(
            build_words(" Tops-Trace , no-minimize"),
            HOST_TOPS_TRACE | HOST_NO_MINIMIZE
        );
        assert_eq!(build_words("bottoms-trace"), HOST_BOTTOMS_TRACE);
        assert_eq!(flags_as(HOST_BOTTOMS_TRACE, false, 0x09), 0x05);
        assert_eq!(flags_as(HOST_BOTTOMS_TRACE, false, 0x29), 0x25);
        assert_eq!(flags_as(HOST_BOTTOMS_TRACE, true, 0x09), 0x09);
        assert_eq!(flags_as(HOST_TOPS_TRACE, true, 0x08), 0x04);
        assert_eq!(flags_as(HOST_TOPS_TRACE, false, 0x08), 0x08);
        assert_eq!(flags_as(HOST_NO_MINIMIZE, false, 0x14), 0x04);
        assert_eq!(
            flags_as(HOST_TOPS_TRACE | HOST_BOTTOMS_TRACE, true, 0x04),
            0x04
        );
        assert_eq!(build_words("tops-fast"), HOST_TOPS_FAST);
        assert_eq!(flags_as(HOST_TOPS_FAST, true, 0x00), 0x08);
        assert_eq!(flags_as(HOST_TOPS_FAST, true, 0x04), 0x04);
        assert_eq!(flags_as(HOST_TOPS_FAST, false, 0x00), 0x00);
    }

    #[test]
    fn triangles_compute_pass_hoists_transform_loads_and_compiles() {
        let branch_start = TRIANGLES
            .find("} else if (id.x < triangles) {")
            .expect("missing transformed triangle branch");
        let branch = &TRIANGLES[branch_start..];
        let loop_pos = branch
            .find("for (uint t = id.x;")
            .expect("missing triangle loop");
        let (prologue, body) = branch.split_at(loop_pos);
        assert_eq!(prologue.matches("tf.Load4(").count(), 3);
        assert_eq!(body.matches("tf.Load4(").count(), 0);

        let bytecode = compile(TRIANGLES)
            .unwrap_or_else(|err| panic!("triangles shader compilation failed: {err}"));
        // SAFETY: Valid compiled DXBC blob returned by `compile`.
        assert!(unsafe { bytecode.GetBufferSize() } > 0);
    }
}

#[cfg(test)]
mod unit_tests {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::{PCSTR, s};

    use super::compute::*;
    use super::device::*;
    #[cfg(feature = "diagnostics")]
    use super::hits::*;
    use super::inputs::*;
    use super::pool::*;
    use super::tallies::*;

    fn make_triangle_geom(
        v_count: u32,
        v_addr: u64,
        idx_fmt: DXGI_FORMAT,
        idx_count: u32,
    ) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        let tris = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
            VertexCount: v_count,
            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: v_addr,
                StrideInBytes: 12,
            },
            IndexFormat: idx_fmt,
            IndexCount: idx_count,
            ..Default::default()
        };
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE(0),
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(0),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: tris },
        }
    }

    fn encode_build_header(kind: u32, flags: u32, count: u32, layout: u32, descs: u64) -> [u8; 24] {
        let mut raw = [0u8; 24];
        raw[0..4].copy_from_slice(&kind.to_le_bytes());
        raw[4..8].copy_from_slice(&flags.to_le_bytes());
        raw[8..12].copy_from_slice(&count.to_le_bytes());
        raw[12..16].copy_from_slice(&layout.to_le_bytes());
        raw[16..24].copy_from_slice(&descs.to_le_bytes());
        raw
    }

    fn encode_geometry_desc(
        kind: u32,
        flags: u32,
        formats: (u32, u32),
        counts: (u32, u32),
        stride_word: u64,
    ) -> Box<[u8]> {
        let mut raw: Box<[u8]> = Box::new([0u8; 56]);
        raw[0..4].copy_from_slice(&kind.to_le_bytes());
        raw[4..8].copy_from_slice(&flags.to_le_bytes());
        raw[8..16].copy_from_slice(&0x7000_0000u64.to_le_bytes());
        raw[16..20].copy_from_slice(&formats.0.to_le_bytes());
        raw[20..24].copy_from_slice(&formats.1.to_le_bytes());
        raw[24..28].copy_from_slice(&counts.0.to_le_bytes());
        raw[28..32].copy_from_slice(&counts.1.to_le_bytes());
        raw[32..40].copy_from_slice(&0x5000_0000u64.to_le_bytes());
        raw[40..48].copy_from_slice(&0x6000_0000u64.to_le_bytes());
        raw[48..56].copy_from_slice(&stride_word.to_le_bytes());
        raw
    }

    fn compile_cs_5_1(hlsl: &str) -> Result<ID3DBlob, String> {
        let mut bytecode: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let source_name = PCSTR(std::ptr::null());
        let entry_pt = s!("main");
        let profile = s!("cs_5_1");
        let defines = None;
        let includes = None;
        // SAFETY: Valid UTF-8 HLSL source slice and static NUL-terminated entry/profile names.
        let status = unsafe {
            D3DCompile(
                hlsl.as_ptr().cast(),
                hlsl.len(),
                source_name,
                defines,
                includes,
                entry_pt,
                profile,
                0,
                0,
                &mut bytecode,
                Some(&mut errors),
            )
        };
        if status.is_err() {
            return Err(format!("{status:?}"));
        }
        bytecode.ok_or_else(|| String::from("D3DCompile succeeded with null blob"))
    }

    #[test]
    fn exported_slot_and_offset_constants_remain_stable() {
        assert_eq!(POSITION_COUNTS_AT, 8500);
        assert_eq!(SLOT_POOL, 254);
        assert_eq!(SLOT_INSTANCES, pegasus_shader::emit::sites::SLOT_RTAS);
        assert_eq!(NONE, u32::MAX);
        assert_eq!(COUNTS_DWORDS, 8516);
        assert_eq!(instances_view(SLOT_INSTANCES), Some(0));
        assert_eq!(instances_view(SLOT_INSTANCES + 3), Some(3));
        assert_eq!(instances_view(SLOT_INSTANCES + 4), None);
        assert_eq!(instances_view(SLOT_INSTANCES - 1), None);
        assert!(is_positions_slot(SLOT_POOL));
        assert!(is_positions_slot(SLOT_INSTANCES + 2));
        assert!(!is_positions_slot(SLOT_INSTANCES + 4));
        assert!(!is_positions_slot(0));
    }

    #[test]
    fn free_list_allocates_first_fit_and_coalesces_neighbors() {
        let mut fl = FreeList::new(1000);
        assert_eq!(fl.take(100), Some(0));
        assert_eq!(fl.take(200), Some(100));
        assert_eq!(fl.take(300), Some(300));
        assert_eq!(fl.take(500), None);
        fl.give(100, 200);
        assert_eq!(fl.take(150), Some(100));
        assert_eq!(fl.take(60), Some(600));
        assert_eq!(fl.take(50), Some(250));
        for (start, len) in [(0, 100), (100, 150), (250, 50), (300, 300), (600, 60)] {
            fl.give(start, len);
        }
        assert_eq!(fl.0.len(), 1);
        assert_eq!(fl.take(1000), Some(0));
        assert_eq!(fl.take(1), None);
    }

    #[test]
    fn pool_tracks_copy_and_array_accounting_separately() {
        let mut p = Pool::new(4096, None);
        let c = p.take(160, 3, false).expect("copy allocation");
        let a = p.take(64, 0, true).expect("array allocation");
        assert_eq!((c.at, c.len, a.at, a.len), (0, 160, 160, 64));
        assert_eq!((p.used, p.most), (224, 224));
        assert_eq!((p.copies, p.copy_bytes, p.triangles), (1, 160, 3));
        assert_eq!((p.arrays, p.array_bytes), (1, 64));
        p.give(&c);
        assert_eq!((p.used, p.most), (64, 224));
        assert_eq!((p.copies, p.copy_bytes, p.triangles), (0, 0, 0));
        assert!(p.take(8192, 0, false).is_none());
        p.give(&a);
        assert_eq!((p.used, p.arrays, p.array_bytes), (0, 0, 0));
        std::mem::forget(c);
        std::mem::forget(a);
    }

    #[test]
    fn triangle_counts_and_copy_footprints() {
        assert_eq!(
            triangles_of(&make_triangle_geom(9, 0x1000, DXGI_FORMAT_UNKNOWN, 0)),
            3
        );
        assert_eq!(
            triangles_of(&make_triangle_geom(9, 0x1000, DXGI_FORMAT_R16_UINT, 12)),
            4
        );
        assert_eq!(
            triangles_of(&make_triangle_geom(0, 0x1000, DXGI_FORMAT_R16_UINT, 12)),
            0
        );
        assert_eq!(
            triangles_of(&make_triangle_geom(9, 0, DXGI_FORMAT_UNKNOWN, 0)),
            0
        );
        let pair = [
            make_triangle_geom(9, 0x1000, DXGI_FORMAT_UNKNOWN, 0),
            make_triangle_geom(4, 0x2000, DXGI_FORMAT_R32_UINT, 13),
        ];
        assert_eq!(copy_len(&pair), (4 * 4 + 36 * 7, 7));
        assert_eq!(copy_len(&[]), (8, 0));
    }

    #[test]
    fn vertex_format_sizes_and_index_rounding() {
        for fmt in [6, 16, 24] {
            assert_eq!(component(fmt), Some(4));
        }
        for fmt in [10, 34, 13, 37, 11, 35] {
            assert_eq!(component(fmt), Some(2));
        }
        for fmt in [28, 31, 49, 51] {
            assert_eq!(component(fmt), Some(1));
        }
        for fmt in [0, 2, 41, 53, 57] {
            assert_eq!(component(fmt), None);
        }
        let strides: Vec<u64> = [6, 16, 10, 13, 11, 34, 37, 35, 24, 28, 31, 49, 51]
            .into_iter()
            .map(vertex_bytes)
            .collect();
        assert_eq!(strides, [12, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 2, 2]);
        assert_eq!(decoded_indices(0), 0);
        assert_eq!(decoded_indices(1), 256);
        assert_eq!(decoded_indices(42), 256);
        assert_eq!(decoded_indices(43), 512);
    }

    #[test]
    fn rejection_enum_order_is_stable() {
        assert_eq!(Rejection::ALL.len(), 8);
        for (idx, item) in Rejection::ALL.iter().enumerate() {
            assert_eq!(item.index(), idx);
        }
        assert_eq!(Rejection::NoQuantisedHeader.index(), 7);
        assert_eq!(Rejection::NoHostCopy.index(), 3);
    }

    #[test]
    fn build_input_header_validation() {
        let top_hdr = parse_header(&encode_build_header(0, 0xC1, 7, 0, 0x1234_5678))
            .expect("valid top-level header");
        assert!(top_hdr.top);
        assert_eq!((top_hdr.count, top_hdr.descs), (7, 0x1234_5678));
        if std::env::var_os("PEGASUS_RT_BUILD").is_none() {
            assert_eq!(top_hdr.flags, 0x01);
        }

        let bot_hdr = parse_header(&encode_build_header(1, 0x22, 3, 0, 0x40))
            .expect("valid bottom-level header");
        assert!(!bot_hdr.top);
        assert_eq!(bot_hdr.count, 3);

        let ptr_err = parse_header(&encode_build_header(1, 0, 3, 1, 0x40));
        assert_eq!(ptr_err.err(), Some(Rejection::PointerArray));
        assert!(parse_header(&encode_build_header(1, 0, 0, 1, 0)).is_ok());
        assert_eq!(header(0x100).err(), Some(Rejection::NotReadable));
    }

    #[test]
    fn geometry_description_translation_and_rejection() {
        const FALLBACK_VA: u64 = 0xABC0;
        let packed = encode_geometry_desc(0, 0xFF, (53, 16), (10, 5), 0x8008);
        let parsed = describe(packed.as_ptr() as u64, FALLBACK_VA)
            .expect("packed indices and quantized vertices");
        // SAFETY: Triangle geometry union branch is active.
        let tris = unsafe { parsed.desc.Anonymous.Triangles };
        assert_eq!(parsed.desc.Flags.0, 3);
        assert_eq!(
            (tris.IndexFormat, tris.IndexCount),
            (DXGI_FORMAT_R16_UINT, 9)
        );
        assert_eq!(
            (
                tris.VertexFormat,
                tris.VertexBuffer.StrideInBytes,
                tris.VertexCount
            ),
            (DXGI_FORMAT_R32G32B32_FLOAT, 12, 5)
        );
        assert_eq!(
            (
                tris.Transform3x4,
                tris.IndexBuffer,
                tris.VertexBuffer.StartAddress
            ),
            (FALLBACK_VA, FALLBACK_VA, FALLBACK_VA)
        );
        assert_eq!(
            (
                parsed.index_format,
                parsed.vertex_format,
                parsed.indices,
                parsed.vertices
            ),
            (53, 16, 10, 5)
        );
        assert_eq!(
            (
                parsed.transform,
                parsed.ib,
                parsed.vb,
                parsed.stride,
                parsed.swap
            ),
            (0x7000_0000, 0x5000_0000, 0x6000_0000, 8, true)
        );

        let unindexed = encode_geometry_desc(0, 1, (0, 10), (0, 0), 8);
        let parsed_plain =
            describe(unindexed.as_ptr() as u64, FALLBACK_VA).expect("plain unindexed geometry");
        // SAFETY: Triangle geometry union branch is active.
        let plain_tris = unsafe { parsed_plain.desc.Anonymous.Triangles };
        assert_eq!(
            (
                plain_tris.IndexFormat,
                plain_tris.IndexBuffer,
                plain_tris.VertexBuffer.StartAddress
            ),
            (DXGI_FORMAT_UNKNOWN, 0, 0)
        );
        assert_eq!(
            (
                plain_tris.VertexFormat,
                plain_tris.VertexBuffer.StrideInBytes
            ),
            (DXGI_FORMAT(10), 8)
        );
        assert!(!parsed_plain.swap);

        let err_of = |buf: Box<[u8]>| describe(buf.as_ptr() as u64, FALLBACK_VA).err();
        assert_eq!(
            err_of(encode_geometry_desc(1, 0, (0, 6), (0, 3), 12)),
            Some(Rejection::NotTriangles)
        );
        assert_eq!(
            err_of(encode_geometry_desc(0, 0, (0, 99), (0, 3), 12)),
            Some(Rejection::BadVertexFormat)
        );
        assert_eq!(
            err_of(encode_geometry_desc(0, 0, (0, 6), (0, 3), 14)),
            Some(Rejection::Misaligned)
        );
        assert_eq!(
            err_of(encode_geometry_desc(0, 0, (41, 6), (3, 3), 12)),
            Some(Rejection::BadIndexFormat)
        );
        assert_eq!(
            describe(0x200, FALLBACK_VA).err(),
            Some(Rejection::NotReadable)
        );

        for fmt in [57, 42] {
            let buf = encode_geometry_desc(0, 0, (fmt, 6), (6, 3), 12);
            // SAFETY: Triangle geometry union branch is active.
            let t = unsafe {
                describe(buf.as_ptr() as u64, FALLBACK_VA)
                    .expect("standard index format")
                    .desc
                    .Anonymous
                    .Triangles
            };
            assert_eq!((t.IndexFormat, t.IndexCount), (DXGI_FORMAT(fmt as i32), 6));
        }
    }

    #[test]
    fn postbuild_compacted_size_query_extraction() {
        let mut table = vec![0u8; 16 * 18];
        let mut write_slot = |idx: usize, dst: u64, kind: u32| {
            table[16 * idx..16 * idx + 8].copy_from_slice(&dst.to_le_bytes());
            table[16 * idx + 8..16 * idx + 12].copy_from_slice(&kind.to_le_bytes());
        };
        write_slot(0, 0x1111_0000, 0);
        write_slot(1, 0, 0);
        write_slot(2, 0x2222_0000, 1);
        write_slot(3, 0x3333_0000, 0);
        write_slot(17, 0x4444_0000, 0);

        let ptr_va = table.as_ptr() as u64;
        assert_eq!(post_asks_from(4, ptr_va), vec![0x1111_0000, 0x3333_0000]);
        assert_eq!(post_asks_from(18, ptr_va), vec![0x1111_0000, 0x3333_0000]);
        assert!(post_asks_from(0, ptr_va).is_empty());
        assert!(post_asks_from(4, 0x100).is_empty());
    }

    #[test]
    fn all_rt_helper_compute_shaders_compile() {
        for (label, hlsl) in [
            ("decode", DECODE),
            ("positions", POSITIONS),
            ("instances", INSTANCES),
            ("triangles", TRIANGLES),
            ("copy", COPY),
        ] {
            let res = compile_cs_5_1(hlsl);
            assert!(res.is_ok(), "{label} helper shader failed: {:?}", res.err());
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn diagnostics_ray_and_vertex_math() {
        let f = f32::to_bits;
        let hdr = [f(1.0), f(2.0), f(3.0), 2, f(0.5), f(0.25), f(2.0), 0];
        assert_eq!(
            quantised(&hdr, (4 << 8) | 0x08, (5 << 16) | 0x0001),
            [3.0, 2.0 + 0x108 as f64 * 0.25, 13.0]
        );
        let mut hdr0 = hdr;
        hdr0[3] = 0;
        assert_eq!(quantised(&hdr0, 0, 0), [3.0, 2.0, 1.0]);
        hdr0[3] = 1;
        assert_eq!(quantised(&hdr0, 0, 0), [2.0, 3.0, 1.0]);

        assert_eq!(half(0x3C00), 1.0);
        assert_eq!(half(0xC000), -2.0);
        assert_eq!(half(0x0001), 2f64.powi(-24));
        assert!(half(0x7C00).is_infinite());
        assert!(half(0x7C01).is_nan());

        let mut vec3 = [0u8; 12];
        vec3[0..4].copy_from_slice(&1.5f32.to_le_bytes());
        vec3[4..8].copy_from_slice(&(-2.0f32).to_le_bytes());
        vec3[8..12].copy_from_slice(&4.0f32.to_le_bytes());
        assert_eq!(position(6, &vec3), Some([1.5, -2.0, 4.0]));
        assert_eq!(
            position(49, &[255, 0, 9, 9, 0, 0, 0, 0, 0, 0, 0, 0]),
            Some([1.0, 0.0, 0.0])
        );
        assert_eq!(
            position(51, &[0x81, 0x7F, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            Some([-1.0, 1.0, 0.0])
        );
        let mut r10g10b10a2 = [0u8; 12];
        r10g10b10a2[0..4].copy_from_slice(&(0x3FFu32 | (0x3FF << 20)).to_le_bytes());
        assert_eq!(position(24, &r10g10b10a2), Some([1.0, 0.0, 1.0]));
        assert_eq!(position(16, &vec3), None);

        let mat_t = [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0];
        assert_eq!(apply(&mat_t, [1.0, 1.0, 1.0]), [6.0, 7.0, 8.0]);
        assert_eq!(det3(&mat_t), 1.0);
        let mat_m = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        assert_eq!(det3(&mat_m), -1.0);

        let tri_v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (t, u, v, cw) = intersect([0.25, 0.25, -2.0], [0.0, 0.0, 1.0], tri_v).expect("hit");
        assert_eq!((t, u, v), (2.0, 0.25, 0.25));
        assert!(!cw);
        let (_, _, _, cw_back) =
            intersect([0.25, 0.25, 2.0], [0.0, 0.0, -1.0], tri_v).expect("backface hit");
        assert!(cw_back);
        assert!(intersect([2.0, 2.0, -2.0], [0.0, 0.0, 1.0], tri_v).is_none());
        assert!(intersect([0.0, 0.0, -2.0], [1.0, 0.0, 0.0], tri_v).is_none());
    }
}
