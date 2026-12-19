//! Host ray tracing: the title's acceleration structures are made as host D3D12 structures.
//!
//! The title reaches the console's `XboxBvhBuilder.dll` through four imports and two memory
//! functions, all taken over by [`crate::bvh`], which hands them to this module:
//!
//! - prebuild ([`prebuild`]) answers with the host device's sizes for the same inputs,
//!   described exactly as a build would take them, so every size the title keeps (its arena,
//!   budgets and caps) is the host's. Inputs the layer would not build are answered with zeros,
//!   which the title reads as "no structure".
//! - build ([`built`]), rehydrate ([`rehydrated`]) and copy ([`copied`]) are recorded on the
//!   host list of the title's list (`build`). The console's packed index format and quantised
//!   vertex format are decoded by passes of ours first, top-level instances are rewritten to
//!   name host bottom levels, and compacted sizes are answered from the host's own post-build
//!   information.
//! - the title's structure memory ([`block`], [`freed`]) is host buffers named by their card
//!   address, so the title's own allocator carves card addresses (`memory`); prebuilt
//!   structures live in shared slabs and end with their streamed memory ([`released`]).
//!
//! The layer keeps a record of every structure it built (`records`), a copy of each bottom
//! level's triangle positions and each top level's instance array in one pool (`pool`) for
//! replacement shaders, and view-heap slots that show top levels (`slots`). Translated programs
//! that query a structure view are bound the host top level at the view's address
//! ([`structure`]), or an empty top level when nothing was built there.
//!
//! Without host ray tracing (no hooks, or a device below tier 1.1) nothing is made here: the
//! prebuild is the console library's and the title's memory functions run as they were.

mod build;
mod compute;
mod device;
mod flags;
#[cfg(feature = "diagnostics")]
mod hits;
mod inputs;
mod memory;
pub(crate) mod omm;
pub(crate) mod omm_abi;
mod pool;
#[cfg(test)]
mod proof;
mod records;
#[cfg(feature = "diagnostics")]
mod report;
mod slots;
mod superbatch;
mod tallies;
pub(crate) mod vault;

// The diagnostics report reads `POSITION_COUNTS_AT`; the replacement shaders' sources state it.
pub(crate) use self::build::{built, copied, prebuild, rehydrated};
#[cfg_attr(not(feature = "diagnostics"), allow(unused_imports))]
pub(crate) use self::device::POSITION_COUNTS_AT;
pub(crate) use self::device::{
    SLOT_INSTANCES, SLOT_POOL, counters, instances_view, is_positions_slot, pool, status_info,
};
pub(crate) use self::memory::{block, freed, overlaps_rt_block, window_opened};
pub(crate) use self::omm::{
    OmmPolicy as OmmPolicySnapshot, OmmTelemetry as OmmTelemetrySnapshot,
    active_policy as omm_policy_snapshot, telemetry as omm_telemetry,
    telemetry as omm_telemetry_snapshot, trim_to_pressure as trim_omm,
};
pub use self::omm::{pair_bvh_geometry, record_hit_record_tls, register_hit_record_table};
pub(crate) use self::records::{released, size_copied, structure};
#[cfg(feature = "diagnostics")]
pub(crate) use self::report::report;
pub(crate) use self::slots::{heap_structures, show};
pub(crate) use self::superbatch::{
    SuperBatchFlushReason, SuperBatchSnapshot, discard_pending_blas, flush_pending_blas,
    report_superbatch_line, superbatch_telemetry_snapshot,
    try_absorb_async_rt_scratch_barrier_groups, try_absorb_async_rt_scratch_barrier_legacy,
    try_absorb_scratch_barrier_groups, try_absorb_scratch_barrier_legacy,
};
pub(crate) use self::tallies::{walks_bound, walks_unbuilt};
pub(crate) use self::vault::{telemetry as vault_telemetry, trim_to_pressure as trim_vault};

#[cfg(test)]
mod flag_and_source_tests {
    /// The host's build flags are the title's unless `PEGASUS_RT_BUILD` names a change, and a
    /// change is the same for a structure's build and its updates (bit 5).
    #[test]
    fn the_hosts_build_flags_are_the_titles_unless_a_run_asks() {
        use super::flags::{
            HOST_BOTTOMS_TRACE, HOST_NO_MINIMIZE, HOST_TOPS_FAST, HOST_TOPS_TRACE, MINIMIZE_MEMORY,
            PREFER_FAST_BUILD, PREFER_FAST_TRACE, build_words, flags_as,
        };
        assert_eq!(
            (PREFER_FAST_TRACE, PREFER_FAST_BUILD, MINIMIZE_MEMORY),
            (4, 8, 16)
        );
        for flags in 0..0x40 {
            for top in [false, true] {
                assert_eq!(flags_as(0, top, flags), flags);
            }
        }
        assert_eq!(build_words(""), 0);
        assert_eq!(build_words("title"), 0);
        assert_eq!(
            build_words(" Tops-Trace , no-minimize"),
            HOST_TOPS_TRACE | HOST_NO_MINIMIZE
        );
        assert_eq!(build_words("bottoms-trace"), HOST_BOTTOMS_TRACE);
        // A fast build becomes a fast trace for the level asked, never both, and an update
        // (0x20) of it gets its source's flags.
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

    /// The transformed path reads the transform's three rows once per thread, before its
    /// triangle loop and never inside it, and the pass compiles.
    #[test]
    fn transform_rows_are_read_before_the_triangle_loop() {
        use super::compute::{TRIANGLES, compile};

        let guarded = TRIANGLES
            .find("} else if (id.x < triangles) {")
            .map(|at| &TRIANGLES[at..])
            .expect("a transformed branch guarded by the triangle count");
        let loop_at = guarded
            .find("for (uint t = id.x;")
            .expect("a triangle loop in that branch");
        let (rows_read, per_triangle) = guarded.split_at(loop_at);
        let row_reads = |text: &str| text.matches("tf.Load4(").count();
        assert_eq!(row_reads(rows_read), 3);
        assert_eq!(row_reads(per_triangle), 0);

        let code = compile(TRIANGLES)
            .unwrap_or_else(|messages| panic!("the triangles pass does not compile: {messages}"));
        // SAFETY: a live blob from the compiler.
        assert!(unsafe { code.GetBufferSize() } > 0);
    }
}

/// Behaviour pinned before the ray tracing module was rewritten: everything here runs without a
/// GPU or the title, and its expected values were taken from the code as it was.
#[cfg(test)]
mod pinned_tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::compute::*;
    use super::device::*;
    #[cfg(feature = "diagnostics")]
    use super::hits::*;
    use super::inputs::*;
    use super::pool::*;
    use super::tallies::*;

    /// A triangle geometry with the counts and formats the tests need; addresses are markers.
    fn tri(
        vertices: u32,
        vertex_at: u64,
        index_format: DXGI_FORMAT,
        indices: u32,
    ) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        let mut shape = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC::default();
        shape.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        (
            shape.VertexCount,
            shape.VertexBuffer.StartAddress,
            shape.VertexBuffer.StrideInBytes,
        ) = (vertices, vertex_at, 12);
        (shape.IndexFormat, shape.IndexCount) = (index_format, indices);
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE(0),
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(0),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: shape },
        }
    }

    #[test]
    fn slots_and_offsets_other_files_import_keep_their_values() {
        assert_eq!(POSITION_COUNTS_AT, 8500);
        assert_eq!(SLOT_POOL, 254);
        assert_eq!(SLOT_INSTANCES, pegasus_shader::emit::sites::SLOT_RTAS);
        assert_eq!(NONE, u32::MAX);
        assert_eq!(COUNTS_DWORDS, 8500 + 16);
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
    fn free_runs_are_taken_first_fit_and_joined_when_given_back() {
        let mut runs = FreeList::new(1000);
        assert_eq!(runs.take(100), Some(0));
        assert_eq!(runs.take(200), Some(100));
        assert_eq!(runs.take(300), Some(300));
        assert_eq!(runs.take(500), None);
        // A hole at 100..300 is found first for what fits it.
        runs.give(100, 200);
        assert_eq!(runs.take(150), Some(100));
        assert_eq!(runs.take(60), Some(600));
        assert_eq!(runs.take(50), Some(250));
        // Giving everything back joins both sides into one run again.
        for (at, len) in [(0, 100), (100, 150), (250, 50), (300, 300), (600, 60)] {
            runs.give(at, len);
        }
        assert_eq!(runs.0.len(), 1);
        assert_eq!(runs.take(1000), Some(0));
        assert_eq!(runs.take(1), None);
    }

    #[test]
    fn the_pool_counts_copies_and_arrays_apart() {
        let mut pool = Pool::new(4096, None);
        let copy = pool.take(160, 3, false).expect("room for a copy");
        let array = pool.take(64, 0, true).expect("room for an array");
        assert_eq!((copy.at, copy.len, array.at, array.len), (0, 160, 160, 64));
        assert_eq!((pool.used, pool.most), (224, 224));
        assert_eq!((pool.copies, pool.copy_bytes, pool.triangles), (1, 160, 3));
        assert_eq!((pool.arrays, pool.array_bytes), (1, 64));
        pool.give(&copy);
        assert_eq!((pool.used, pool.most), (64, 224));
        assert_eq!((pool.copies, pool.copy_bytes, pool.triangles), (0, 0, 0));
        assert!(pool.take(8192, 0, false).is_none());
        pool.give(&array);
        assert_eq!((pool.used, pool.arrays, pool.array_bytes), (0, 0, 0));
        // (the ranges were taken from a pool of the test's: dropping them gives nothing back
        // to the process's pool)
        std::mem::forget(copy);
        std::mem::forget(array);
    }

    #[test]
    fn triangles_and_copy_bytes_of_geometries() {
        assert_eq!(triangles_of(&tri(9, 0x1000, DXGI_FORMAT_UNKNOWN, 0)), 3);
        assert_eq!(triangles_of(&tri(9, 0x1000, DXGI_FORMAT_R16_UINT, 12)), 4);
        assert_eq!(triangles_of(&tri(0, 0x1000, DXGI_FORMAT_R16_UINT, 12)), 0);
        assert_eq!(triangles_of(&tri(9, 0, DXGI_FORMAT_UNKNOWN, 0)), 0);
        let both = [
            tri(9, 0x1000, DXGI_FORMAT_UNKNOWN, 0),
            tri(4, 0x2000, DXGI_FORMAT_R32_UINT, 13),
        ];
        assert_eq!(copy_len(&both), (4 * 4 + 36 * 7, 7));
        assert_eq!(copy_len(&[]), (8, 0));
    }

    #[test]
    fn vertex_formats_the_host_builds() {
        for f in [6, 16, 24] {
            assert_eq!(component(f), Some(4));
        }
        for f in [10, 34, 13, 37, 11, 35] {
            assert_eq!(component(f), Some(2));
        }
        for f in [28, 31, 49, 51] {
            assert_eq!(component(f), Some(1));
        }
        for f in [0, 2, 41, 53, 57] {
            assert_eq!(component(f), None);
        }
        let bytes: Vec<u64> = [6, 16, 10, 13, 11, 34, 37, 35, 24, 28, 31, 49, 51]
            .iter()
            .map(|&f| vertex_bytes(f))
            .collect();
        assert_eq!(bytes, [12, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 2, 2]);
        assert_eq!(decoded_indices(0), 0);
        assert_eq!(decoded_indices(1), 256);
        assert_eq!(decoded_indices(42), 256);
        assert_eq!(decoded_indices(43), 512);
    }

    #[test]
    fn refusals_keep_their_order() {
        assert_eq!(Rejection::ALL.len(), 8);
        for (i, r) in Rejection::ALL.iter().enumerate() {
            assert_eq!(r.index(), i);
        }
        assert_eq!(Rejection::NoQuantisedHeader.index(), 7);
        assert_eq!(Rejection::NoHostCopy.index(), 3);
    }

    fn header_bytes(kind: u32, flags: u32, count: u32, layout: u32, descs: u64) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&kind.to_le_bytes());
        b[4..8].copy_from_slice(&flags.to_le_bytes());
        b[8..12].copy_from_slice(&count.to_le_bytes());
        b[12..16].copy_from_slice(&layout.to_le_bytes());
        b[16..24].copy_from_slice(&descs.to_le_bytes());
        b
    }

    #[test]
    fn build_inputs_headers() {
        let h =
            parse_header(&header_bytes(0, 0xC1, 7, 0, 0x1234_5678)).expect("an array of instances");
        assert!(h.top);
        assert_eq!((h.count, h.descs), (7, 0x1234_5678));
        if std::env::var_os("PEGASUS_RT_BUILD").is_none() {
            // The title's bits above D3D12's six are dropped.
            assert_eq!(h.flags, 0x01);
        }
        let h = parse_header(&header_bytes(1, 0x22, 3, 0, 0x40)).expect("an array of geometries");
        assert!(!h.top);
        assert_eq!(h.count, 3);
        assert!(matches!(
            parse_header(&header_bytes(1, 0, 3, 1, 0x40)),
            Err(Rejection::PointerArray)
        ));
        // With nothing to read the layout does not matter.
        assert!(parse_header(&header_bytes(1, 0, 0, 1, 0)).is_ok());
        // Title memory below 64 KiB is never read.
        assert!(matches!(header(0x100), Err(Rejection::NotReadable)));
    }

    fn geometry_bytes(
        kind: u32,
        flags: u32,
        formats: (u32, u32),
        counts: (u32, u32),
        stride_word: u64,
    ) -> Box<[u8]> {
        let mut b: Box<[u8]> = Box::new([0u8; 56]);
        b[0..4].copy_from_slice(&kind.to_le_bytes());
        b[4..8].copy_from_slice(&flags.to_le_bytes());
        b[8..16].copy_from_slice(&0x7000_0000u64.to_le_bytes());
        b[16..20].copy_from_slice(&formats.0.to_le_bytes());
        b[20..24].copy_from_slice(&formats.1.to_le_bytes());
        b[24..28].copy_from_slice(&counts.0.to_le_bytes());
        b[28..32].copy_from_slice(&counts.1.to_le_bytes());
        b[32..40].copy_from_slice(&0x5000_0000u64.to_le_bytes());
        b[40..48].copy_from_slice(&0x6000_0000u64.to_le_bytes());
        b[48..56].copy_from_slice(&stride_word.to_le_bytes());
        b
    }

    #[test]
    fn geometry_descriptions_in_host_form() {
        const STAND_IN: u64 = 0xABC0;
        let packed = geometry_bytes(0, 0xFF, (53, 16), (10, 5), 0x8008);
        let d = describe(packed.as_ptr() as u64, STAND_IN)
            .expect("packed indices, quantised positions");
        // SAFETY: triangle descriptions.
        let t = unsafe { d.desc.Anonymous.Triangles };
        assert_eq!(d.desc.Flags.0, 3);
        assert_eq!((t.IndexFormat, t.IndexCount), (DXGI_FORMAT_R16_UINT, 9));
        assert_eq!(
            (t.VertexFormat, t.VertexBuffer.StrideInBytes, t.VertexCount),
            (DXGI_FORMAT_R32G32B32_FLOAT, 12, 5)
        );
        assert_eq!(
            (t.Transform3x4, t.IndexBuffer, t.VertexBuffer.StartAddress),
            (STAND_IN, STAND_IN, STAND_IN)
        );
        assert_eq!(
            (d.index_format, d.vertex_format, d.indices, d.vertices),
            (53, 16, 10, 5)
        );
        assert_eq!(
            (d.transform, d.ib, d.vb, d.stride, d.swap),
            (0x7000_0000, 0x5000_0000, 0x6000_0000, 8, true)
        );

        let plain = geometry_bytes(0, 1, (0, 10), (0, 0), 8);
        let d = describe(plain.as_ptr() as u64, STAND_IN).expect("no index buffer, no vertices");
        // SAFETY: triangle descriptions.
        let t = unsafe { d.desc.Anonymous.Triangles };
        assert_eq!(
            (t.IndexFormat, t.IndexBuffer, t.VertexBuffer.StartAddress),
            (DXGI_FORMAT_UNKNOWN, 0, 0)
        );
        assert_eq!(
            (t.VertexFormat, t.VertexBuffer.StrideInBytes),
            (DXGI_FORMAT(10), 8)
        );
        assert!(!d.swap);

        let r = |b: Box<[u8]>| describe(b.as_ptr() as u64, STAND_IN).err();
        assert_eq!(
            r(geometry_bytes(1, 0, (0, 6), (0, 3), 12)),
            Some(Rejection::NotTriangles)
        );
        assert_eq!(
            r(geometry_bytes(0, 0, (0, 99), (0, 3), 12)),
            Some(Rejection::BadVertexFormat)
        );
        assert_eq!(
            r(geometry_bytes(0, 0, (0, 6), (0, 3), 14)),
            Some(Rejection::Misaligned)
        );
        assert_eq!(
            r(geometry_bytes(0, 0, (41, 6), (3, 3), 12)),
            Some(Rejection::BadIndexFormat)
        );
        assert_eq!(
            describe(0x200, STAND_IN).err(),
            Some(Rejection::NotReadable)
        );
        for f in [57, 42] {
            let b = geometry_bytes(0, 0, (f, 6), (6, 3), 12);
            // SAFETY: triangle descriptions.
            let t = unsafe {
                describe(b.as_ptr() as u64, STAND_IN)
                    .expect("plain indices")
                    .desc
                    .Anonymous
                    .Triangles
            };
            assert_eq!((t.IndexFormat, t.IndexCount), (DXGI_FORMAT(f as i32), 6));
        }
    }

    #[test]
    fn compacted_size_asks_of_a_description() {
        let mut entries = vec![0u8; 16 * 18];
        let mut put = |i: usize, dest: u64, kind: u32| {
            entries[16 * i..16 * i + 8].copy_from_slice(&dest.to_le_bytes());
            entries[16 * i + 8..16 * i + 12].copy_from_slice(&kind.to_le_bytes());
        };
        put(0, 0x1111_0000, 0);
        put(1, 0, 0);
        put(2, 0x2222_0000, 1);
        put(3, 0x3333_0000, 0);
        put(17, 0x4444_0000, 0);
        let at = entries.as_ptr() as u64;
        assert_eq!(post_asks_from(4, at), vec![0x1111_0000, 0x3333_0000]);
        // At most 16 entries are looked at.
        assert_eq!(post_asks_from(18, at), vec![0x1111_0000, 0x3333_0000]);
        assert!(post_asks_from(0, at).is_empty());
        assert!(post_asks_from(4, 0x100).is_empty());
    }

    #[test]
    fn every_pass_of_ours_compiles() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::core::{PCSTR, s};
        for (name, source) in [
            ("decode", DECODE),
            ("positions", POSITIONS),
            ("instances", INSTANCES),
            ("triangles", TRIANGLES),
            ("copy", COPY),
        ] {
            let (mut code, mut messages): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
            // SAFETY: the source and the names live through the call.
            let outcome = unsafe {
                let (entry, target) = (s!("main"), s!("cs_5_1"));
                D3DCompile(
                    source.as_ptr().cast(),
                    source.len(),
                    PCSTR(std::ptr::null()),
                    None,
                    None,
                    entry,
                    target,
                    0,
                    0,
                    &mut code,
                    Some(&mut messages),
                )
            };
            assert!(outcome.is_ok(), "{name} does not compile");
            assert!(code.is_some());
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn report_arithmetic() {
        // A quantised vertex: offset (1, 2, 3), mode 2 (as stored), scale (0.5, 0.25, 2).
        let bits = f32::to_bits;
        let header = [
            bits(1.0),
            bits(2.0),
            bits(3.0),
            2,
            bits(0.5),
            bits(0.25),
            bits(2.0),
            0,
        ];
        assert_eq!(
            quantised(&header, 4 << 8 | 0x08, 5 << 16 | 0x0001),
            [3.0, 2.0 + 0x108 as f64 * 0.25, 13.0]
        );
        let mut h0 = header;
        h0[3] = 0;
        assert_eq!(quantised(&h0, 0, 0), [3.0, 2.0, 1.0]);
        h0[3] = 1;
        assert_eq!(quantised(&h0, 0, 0), [2.0, 3.0, 1.0]);
        assert_eq!(half(0x3C00), 1.0);
        assert_eq!(half(0xC000), -2.0);
        assert_eq!(half(0x0001), 2f64.powi(-24));
        assert!(half(0x7C00).is_infinite());
        assert!(half(0x7C01).is_nan());
        let mut floats = [0u8; 12];
        floats[..4].copy_from_slice(&1.5f32.to_le_bytes());
        floats[4..8].copy_from_slice(&(-2.0f32).to_le_bytes());
        floats[8..].copy_from_slice(&4.0f32.to_le_bytes());
        assert_eq!(position(6, &floats), Some([1.5, -2.0, 4.0]));
        assert_eq!(
            position(49, &[255, 0, 9, 9, 0, 0, 0, 0, 0, 0, 0, 0]),
            Some([1.0, 0.0, 0.0])
        );
        assert_eq!(
            position(51, &[0x81, 0x7F, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            Some([-1.0, 1.0, 0.0])
        );
        assert_eq!(
            position(
                24,
                &(0x3FFu32 | 0x3FF << 20)
                    .to_le_bytes()
                    .iter()
                    .chain(&[0u8; 8])
                    .copied()
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            ),
            Some([1.0, 0.0, 1.0])
        );
        assert_eq!(position(16, &floats), None);
        let shift = [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0];
        assert_eq!(apply(&shift, [1.0, 1.0, 1.0]), [6.0, 7.0, 8.0]);
        assert_eq!(det3(&shift), 1.0);
        let mirror = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        assert_eq!(det3(&mirror), -1.0);
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (t, b1, b2, clockwise) =
            intersect([0.25, 0.25, -2.0], [0.0, 0.0, 1.0], v).expect("a hit");
        assert_eq!((t, b1, b2), (2.0, 0.25, 0.25));
        assert!(!clockwise);
        let (_, _, _, clockwise) =
            intersect([0.25, 0.25, 2.0], [0.0, 0.0, -1.0], v).expect("a hit from behind");
        assert!(clockwise);
        assert!(intersect([2.0, 2.0, -2.0], [0.0, 0.0, 1.0], v).is_none());
        assert!(intersect([0.0, 0.0, -2.0], [1.0, 0.0, 0.0], v).is_none());
    }
}
