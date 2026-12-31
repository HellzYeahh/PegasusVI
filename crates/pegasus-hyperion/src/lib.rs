//! `pegasus-hyperion`: Clean-room optional native PC texture pack (`.pgtx`)
//! binary archive format, verified O(1) reader, resumable manifest, and
//! parallel Xbox-to-PC texture baker.
//!
//! Zero-bake instant play is preserved by default: when no `packs/` directory
//! or `.pgtx` files exist, [`PackStore::open_optional`] returns an empty store
//! with zero disk I/O or runtime overhead.

pub mod baker;
pub mod ds_codec;
pub mod error;
pub mod format;
pub mod lz4_hc4;
pub mod manifest;
pub mod pieces;
pub mod reader;
pub mod rpf9;
pub mod source;
pub mod ttpf;

pub use baker::{
    BakeConfig, BakeControl, BakePhase, BakeProgressEvent, BakeReport, VerifyReport,
    bake_archive_from_inputs, bake_archive_from_inputs_with_level, bake_directory,
    bake_ttpf_archive_streaming, verify_directory, verify_directory_filtered,
};
pub use ds_codec::{DsCodecInstance, DsCodecModule, DsCodecSupport, probe_ds_codec_support};
pub use error::{HyperionError, Result};
pub use format::{
    CompressionLevel, D3D12_ROW_PITCH_ALIGN, FLAG_DIRECTSTORAGE_ALIGNED_64B,
    FLAG_HAS_GDEFLATE_ENTRIES, FLAG_HAS_ZLIB_ENTRIES, FLAG_HAS_ZSTD_ENTRIES,
    FLAG_PC_ROW_PITCH_256B, PGTX_ALIGN, PGTX_ENTRY_SIZE, PGTX_HEADER_SIZE, PGTX_MAGIC,
    PGTX_VERSION, PcMipLayout, PgtxCodec, PgtxEntry, PgtxHeader, PgtxKey, PgtxLayoutKind,
    archive_id_from_name, compute_pc_mip_layout, decompress_zlib_exact, decompress_zlib_into,
};
pub use lz4_hc4::{
    Lz4Hc4Encoder, Lz4Hc4Level, compress_bound as lz4_compress_bound, compress_hc4,
    compress_hc4_level, decompress_block as lz4_decompress_block,
    decompress_block_into as lz4_decompress_block_into,
};
pub use manifest::{
    ArchiveBakeStatus, ArchiveManifestEntry, HyperionManifest, MANIFEST_FILENAME, hash_file_blake3,
    hex_decode_32, hex_encode_32,
};
pub use pieces::{
    BvhFactsPackReport, CpuChunkBakeInput, CpuChunkPackReport, DEFAULT_GEOMETRY_CORPUS_ENTRY_COUNT,
    DEFAULT_GEOMETRY_CORPUS_RAW_BYTES, DEFAULT_OFFLINE_SHARD_RAW_BYTES, FLAG_DS_ALIGNED_64B,
    FLAG_HAS_GDEFLATE, FLAG_HAS_RAW, FLAG_HAS_ZSTD, PGBF_ENTRY_SIZE, PGBF_HEADER_SIZE, PGBF_MAGIC,
    PGBF_VERSION, PGLZ_ENTRY_SIZE, PGLZ_HEADER_SIZE, PGLZ_MAGIC, PGLZ_VERSION, PGPC_ALIGN,
    PGPC_ENTRY_SIZE, PGPC_HEADER_SIZE, PGPC_MAGIC, PGPC_MAX_SERVABLE_BYTES,
    PGPC_MIN_SERVABLE_BYTES, PGPC_VERSION, PgbfEntry, PgbfHeader, PgbfPack, PglzCodec, PglzEntry,
    PglzHeader, PglzKey, PglzPack, PgpcCodec, PgpcEntry, PgpcHeader, PgpcKey, PgpcPack,
    PieceBakeEstimate, PieceBakeInput, PieceBakeReport, PieceCaptureStagingSummary, PiecePackStore,
    PieceVerifyReport, PiecesDirectoryVerifyReport, Rpf9OfflineBakeConfig, Rpf9OfflineBakeReport,
    bake_bvh_facts_pack, bake_cpu_chunk_pack, bake_piece_pack, bake_piece_pack_with_instance,
    bake_rpf9_offline, compute_piece_content_hash, load_piece_inputs_from_dir,
    scan_staged_capture_dir, verify_bvh_facts_pack, verify_cpu_chunk_pack, verify_piece_pack,
    verify_piece_pack_with_instance, verify_pieces_directory,
};
pub use reader::{PackStore, PgtxPack};
pub use rpf9::{
    BvhHeaderFacts, DecodedRpf9Resource, RETAIL_EXE_BLAKE3_HEX, RETAIL_EXE_FILENAME,
    RPF9_HEADER_SIZE, RPF9_MAGIC, RetailPeKeyStore, Rpf9Archive, Rpf9CorpusSummary, Rpf9Entry,
    Rpf9EntryKind, Rpf9Header, SyntheticRpf9BinaryFile, SyntheticRpf9Resource,
    decode_resource_payload, discover_rpf9_archives, extract_bvh_header_words,
    write_synthetic_mixed_rpf9, write_synthetic_rpf9,
};
pub use source::{
    BakeScope, BakeTextureInput, DiscoveredArchive, SYNTHETIC_BUNDLE_MAGIC, SourceContainerKind,
    SourceEncoding, discover_game_archives, discover_game_archives_filtered, discover_piece_packs,
    read_synthetic_bundle, write_synthetic_bundle,
};
pub use ttpf::{
    DetiledEtpfMip, EtpfStorageLayout, EtpfTexture, Rds5Chunk, Rds5ChunkReader, TtpfArchive,
};

#[cfg(test)]
mod hyperion_tests {
    use std::fs::{self, OpenOptions};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_formats::texture::{Desc, Dimension, Layout, Swizzle};

    use super::*;

    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const DXGI_FORMAT_BC1_UNORM: u32 = 71;
    const DXGI_FORMAT_BC7_UNORM: u32 = 98;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "pegasus-hyperion-{tag}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 3)) as u8))
            .collect()
    }

    fn tile_surface_for_test(
        dxgi_format: u32,
        width: u32,
        height: u32,
        swizzle: Swizzle,
        linear_tight: &[u8],
    ) -> Vec<u8> {
        let pc = compute_pc_mip_layout(dxgi_format, width, height, 1, false).unwrap();
        let layout = Layout::new(&Desc {
            swizzle,
            dimension: Dimension::Tex2d,
            element_bytes: pc.element_bytes,
            block: pc.block_edge,
            samples: 1,
            mips: 1,
            width,
            height,
            depth: 1,
        })
        .unwrap();
        let mut tiled = vec![0u8; layout.size as usize];
        layout
            .tile(
                &mut tiled,
                0,
                0,
                linear_tight,
                pc.unpadded_row_bytes as usize,
                pc.slice_pitch as usize,
            )
            .unwrap();
        tiled
    }

    #[test]
    fn roundtrip_bc1_bc7_rgba8_tiled_and_linear_uncompressed_and_zlib() {
        let dir = TempDir::new("roundtrip");
        let archive_id = archive_id_from_name("textures_world_01.ptxs");
        let src_digest = *blake3::hash(b"synthetic-source-archive-v1").as_bytes();

        // 1. BC1 64x64 Xbox SW_64KB_S tiled texture (mip 0)
        let bc1_tight_len = (64 / 4) * (64 / 4) * 8;
        let bc1_linear = pattern_bytes(bc1_tight_len, 0x11);
        let bc1_tiled = tile_surface_for_test(
            DXGI_FORMAT_BC1_UNORM,
            64,
            64,
            Swizzle::SW_64KB_S,
            &bc1_linear,
        );

        // 2. BC7 32x32 Xbox SW_4KB_S tiled texture (mip 1)
        let bc7_tight_len = (32 / 4) * (32 / 4) * 16;
        let bc7_linear = pattern_bytes(bc7_tight_len, 0x55);
        let bc7_tiled = tile_surface_for_test(
            DXGI_FORMAT_BC7_UNORM,
            32,
            32,
            Swizzle::SW_4KB_S,
            &bc7_linear,
        );

        // 3. R8G8B8A8 48x32 raw linear texture (mip 0)
        let rgba_tight_len = 48 * 32 * 4;
        let rgba_linear = pattern_bytes(rgba_tight_len, 0x99);

        // 4. Pre-encoded GPU GDeflate payload tag test
        let gdeflate_blob = pattern_bytes(384, 0xC3);

        let inputs = vec![
            BakeTextureInput {
                entry_hash: 0xDEAD_BEEF_0000_0001,
                mip_level: 0,
                array_slice: 0,
                dxgi_format: DXGI_FORMAT_BC1_UNORM,
                width: 64,
                height: 64,
                depth: 1,
                src_row_pitch: 0,
                encoding: SourceEncoding::XboxTiled {
                    swizzle: Swizzle::SW_64KB_S,
                },
                raw_bytes: bc1_tiled,
            },
            BakeTextureInput {
                entry_hash: 0xDEAD_BEEF_0000_0002,
                mip_level: 1,
                array_slice: 0,
                dxgi_format: DXGI_FORMAT_BC7_UNORM,
                width: 32,
                height: 32,
                depth: 1,
                src_row_pitch: 0,
                encoding: SourceEncoding::XboxTiled {
                    swizzle: Swizzle::SW_4KB_S,
                },
                raw_bytes: bc7_tiled,
            },
            BakeTextureInput {
                entry_hash: 0xDEAD_BEEF_0000_0003,
                mip_level: 0,
                array_slice: 0,
                dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: 48,
                height: 32,
                depth: 1,
                src_row_pitch: 48 * 4,
                encoding: SourceEncoding::LinearRaw,
                raw_bytes: rgba_linear.clone(),
            },
            BakeTextureInput {
                entry_hash: 0xDEAD_BEEF_0000_0004,
                mip_level: 0,
                array_slice: 0,
                dxgi_format: DXGI_FORMAT_BC7_UNORM,
                width: 16,
                height: 16,
                depth: 1,
                src_row_pitch: 0,
                encoding: SourceEncoding::PreEncodedGDeflate,
                raw_bytes: gdeflate_blob.clone(),
            },
        ];

        for codec in [PgtxCodec::Uncompressed, PgtxCodec::Zlib] {
            let out_path = dir.0.join(format!("pack_{}.pgtx", codec.as_str()));
            let ctrl = BakeControl::new();
            let (file_bytes, count) = bake_archive_from_inputs(
                archive_id, src_digest, &inputs, &out_path, codec, true, 4, &ctrl,
            )
            .expect("bake archive");
            assert_eq!(count, 4);
            assert!(file_bytes.is_multiple_of(PGTX_ALIGN));

            let pack = PgtxPack::open(&out_path).expect("open & verify .pgtx");
            assert_eq!(pack.entry_count(), 4);
            assert!(pack.matches_source_digest(&src_digest));
            assert_eq!(
                pack.header().flags & FLAG_DIRECTSTORAGE_ALIGNED_64B,
                FLAG_DIRECTSTORAGE_ALIGNED_64B
            );
            assert_eq!(
                pack.header().flags & FLAG_PC_ROW_PITCH_256B,
                FLAG_PC_ROW_PITCH_256B
            );
            assert_eq!(
                pack.header().flags & FLAG_HAS_GDEFLATE_ENTRIES,
                FLAG_HAS_GDEFLATE_ENTRIES
            );

            // Verify every entry offset is 64-byte aligned and O(1) lookup hits every key.
            for entry in pack.entries() {
                assert!(entry.payload_offset.is_multiple_of(PGTX_ALIGN));
                let looked = pack.lookup(entry.key()).expect("O(1) lookup hit");
                assert_eq!(looked, entry);
            }
            assert!(
                pack.lookup(PgtxKey::new(archive_id, 0x9999, 0)).is_none(),
                "missing key must return None"
            );

            // Verify BC1 detiled content row-by-row (row pitch aligned to 256 B).
            let e_bc1 = pack
                .lookup(PgtxKey::new(archive_id, 0xDEAD_BEEF_0000_0001, 0))
                .unwrap();
            assert_eq!(e_bc1.dxgi_format, DXGI_FORMAT_BC1_UNORM);
            assert_eq!(e_bc1.row_pitch, 256);
            assert_eq!(e_bc1.row_count, 16);
            let decoded_bc1 = pack.read_entry_decoded(e_bc1).unwrap();
            for row in 0..16usize {
                assert_eq!(
                    &decoded_bc1[row * 256..row * 256 + 128],
                    &bc1_linear[row * 128..(row + 1) * 128]
                );
            }

            // Verify BC7 detiled content row-by-row.
            let e_bc7 = pack
                .lookup(PgtxKey::new(archive_id, 0xDEAD_BEEF_0000_0002, 1))
                .unwrap();
            assert_eq!(e_bc7.dxgi_format, DXGI_FORMAT_BC7_UNORM);
            assert_eq!(e_bc7.row_pitch, 256);
            assert_eq!(e_bc7.row_count, 8);
            let decoded_bc7 = pack.read_entry_decoded(e_bc7).unwrap();
            for row in 0..8usize {
                assert_eq!(
                    &decoded_bc7[row * 256..row * 256 + 128],
                    &bc7_linear[row * 128..(row + 1) * 128]
                );
            }

            // Verify R8G8B8A8 repacked linear rows (48*4 = 192 B active, 256 B pitch).
            let e_rgba = pack
                .lookup(PgtxKey::new(archive_id, 0xDEAD_BEEF_0000_0003, 0))
                .unwrap();
            assert_eq!(e_rgba.row_pitch, 256);
            assert_eq!(e_rgba.row_count, 32);
            let decoded_rgba = pack.read_entry_decoded(e_rgba).unwrap();
            for row in 0..32usize {
                assert_eq!(
                    &decoded_rgba[row * 256..row * 256 + 192],
                    &rgba_linear[row * 192..(row + 1) * 192]
                );
            }

            // Verify GDeflate tag preserves raw stream and rejects CPU decode cleanly.
            let e_gd = pack
                .lookup(PgtxKey::new(archive_id, 0xDEAD_BEEF_0000_0004, 0))
                .unwrap();
            assert_eq!(e_gd.codec_kind().unwrap(), PgtxCodec::GDeflate);
            assert_eq!(pack.read_entry_raw(e_gd).unwrap(), gdeflate_blob);
            assert!(matches!(
                pack.read_entry_decoded(e_gd),
                Err(HyperionError::GpuOnlyGDeflatePayload)
            ));
        }
    }

    #[test]
    fn corrupt_header_and_tampered_index_are_strictly_rejected() {
        let dir = TempDir::new("corrupt");
        let out_path = dir.0.join("valid.pgtx");
        let archive_id = archive_id_from_name("corrupt_test.ptxs");
        let input = BakeTextureInput {
            entry_hash: 0x1234_5678,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            width: 16,
            height: 16,
            depth: 1,
            src_row_pitch: 64,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: pattern_bytes(16 * 16 * 4, 0x42),
        };
        let ctrl = BakeControl::new();
        bake_archive_from_inputs(
            archive_id,
            [0xAB; 32],
            &[input],
            &out_path,
            PgtxCodec::Uncompressed,
            true,
            2,
            &ctrl,
        )
        .unwrap();

        // 1. Corrupt header magic.
        let bad_magic = dir.0.join("bad_magic.pgtx");
        fs::copy(&out_path, &bad_magic).unwrap();
        {
            let mut f = OpenOptions::new().write(true).open(&bad_magic).unwrap();
            f.write_all(b"NOPE0001").unwrap();
        }
        assert!(matches!(
            PgtxPack::open(&bad_magic),
            Err(HyperionError::InvalidMagic { .. })
        ));

        // 2. Flip 1 bit in entry table (checksum must catch it!).
        let bad_entry = dir.0.join("bad_entry.pgtx");
        fs::copy(&out_path, &bad_entry).unwrap();
        {
            let mut raw = fs::read(&bad_entry).unwrap();
            raw[PGTX_HEADER_SIZE + 10] ^= 0x01;
            fs::write(&bad_entry, raw).unwrap();
        }
        assert!(matches!(
            PgtxPack::open(&bad_entry),
            Err(HyperionError::HeaderChecksumMismatch { .. })
        ));

        // 3. Flip 1 bit in header flags (checksum must catch it!).
        let bad_flags = dir.0.join("bad_flags.pgtx");
        fs::copy(&out_path, &bad_flags).unwrap();
        {
            let mut f = OpenOptions::new().write(true).open(&bad_flags).unwrap();
            f.seek(SeekFrom::Start(12)).unwrap();
            f.write_all(&0xFFFF_FFFFu32.to_le_bytes()).unwrap();
        }
        assert!(matches!(
            PgtxPack::open(&bad_flags),
            Err(HyperionError::HeaderChecksumMismatch { .. })
        ));

        // 4. Truncated file must return SizeMismatch.
        let truncated = dir.0.join("truncated.pgtx");
        let raw = fs::read(&out_path).unwrap();
        fs::write(&truncated, &raw[..raw.len() - 64]).unwrap();
        assert!(matches!(
            PgtxPack::open(&truncated),
            Err(HyperionError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn partial_resume_skips_completed_packs_and_rebuilds_only_missing_or_corrupt() {
        let dir = TempDir::new("resume");
        let game_dir = dir.0.join("game");
        let packs_dir = dir.0.join("packs");
        fs::create_dir_all(&game_dir).unwrap();

        let mk_input = |hash: u64, seed: u8| BakeTextureInput {
            entry_hash: hash,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: DXGI_FORMAT_BC1_UNORM,
            width: 32,
            height: 32,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: pattern_bytes((32 / 4) * (32 / 4) * 8, seed),
        };

        write_synthetic_bundle(&game_dir.join("zone_a.ptxs"), &[mk_input(0xAA01, 1)]).unwrap();
        write_synthetic_bundle(&game_dir.join("zone_b.ptxs"), &[mk_input(0xBB02, 2)]).unwrap();
        write_synthetic_bundle(&game_dir.join("zone_c.ptxs"), &[mk_input(0xCC03, 3)]).unwrap();

        let cfg = BakeConfig {
            game_dir: game_dir.clone(),
            out_dir: packs_dir.clone(),
            codec: PgtxCodec::Uncompressed,
            level: CompressionLevel::Default,
            scope: BakeScope::All,
            archive_filter: None,
            jobs: 2,
            resume: true,
            align_row_pitch_256: true,
        };
        let ctrl = BakeControl::new();

        // First full bake: 3 baked, 0 skipped.
        let r1 = bake_directory(&cfg, &ctrl, |_| {}).unwrap();
        assert_eq!(r1.archives_total, 3);
        assert_eq!(r1.archives_baked, 3);
        assert_eq!(r1.archives_skipped, 0);
        assert!(verify_directory(&game_dir, &packs_dir).unwrap().all_ready());

        // Second resumed bake with nothing changed: 0 baked, 3 skipped!
        let r2 = bake_directory(&cfg, &ctrl, |_| {}).unwrap();
        assert_eq!(r2.archives_baked, 0);
        assert_eq!(r2.archives_skipped, 3);

        // Simulate interrupted/partial state: remove zone_b's pack and corrupt zone_c's header.
        let manifest = HyperionManifest::load_optional(&packs_dir)
            .unwrap()
            .unwrap();
        let b_pack = packs_dir.join(&manifest.find_archive("zone_b.ptxs").unwrap().pack_file);
        let c_pack = packs_dir.join(&manifest.find_archive("zone_c.ptxs").unwrap().pack_file);
        fs::remove_file(&b_pack).unwrap();
        {
            let mut raw = fs::read(&c_pack).unwrap();
            raw[96] ^= 0xFF; // corrupt header_blake3
            fs::write(&c_pack, raw).unwrap();
        }

        let check_partial = verify_directory(&game_dir, &packs_dir).unwrap();
        assert!(!check_partial.all_ready());
        assert_eq!(check_partial.valid_up_to_date, 1);
        assert_eq!(check_partial.missing_or_stale, 1);
        assert_eq!(check_partial.corrupt_packs, 1);

        // Resume must skip zone_a (verified valid) and re-bake ONLY zone_b + zone_c!
        let r3 = bake_directory(&cfg, &ctrl, |_| {}).unwrap();
        assert_eq!(r3.archives_skipped, 1);
        assert_eq!(r3.archives_baked, 2);
        assert!(verify_directory(&game_dir, &packs_dir).unwrap().all_ready());

        // PackStore mounts all 3 packs and finds keys across them; missing dir is zero-overhead no-op.
        let store = PackStore::open_optional(&packs_dir);
        assert_eq!(store.pack_count(), 3);
        assert_eq!(store.total_entries(), 3);
        assert!(store.corrupt_files().is_empty());
        let id_b = archive_id_from_name("zone_b.ptxs");
        assert!(store.lookup(PgtxKey::new(id_b, 0xBB02, 0)).is_some());
        assert!(store.lookup_by_hash(0xBB02, 0, 0).is_some());
        assert!(store.lookup_by_hash(0xCC03, 0, 0).is_some());
        assert!(store.lookup_by_hash(0xDEAD, 0, 0).is_none());

        // Filtered store skips shadowed archive_id (mod VFS precedence).
        let mut skip = std::collections::HashSet::new();
        skip.insert(id_b);
        let filtered = PackStore::open_optional_filtered(&packs_dir, &skip);
        assert_eq!(filtered.pack_count(), 2);
        assert!(filtered.lookup_by_hash(0xBB02, 0, 0).is_none());
        assert!(filtered.lookup_by_hash(0xAA01, 0, 0).is_some());

        let absent = PackStore::open_optional(&dir.0.join("does_not_exist"));
        assert!(absent.is_empty());
        assert_eq!(absent.pack_count(), 0);
        assert!(absent.lookup(PgtxKey::new(id_b, 0xBB02, 0)).is_none());
        assert!(absent.lookup_by_hash(0xBB02, 0, 0).is_none());
    }

    #[test]
    fn zstd_codec_metadata_and_bake_scope_filters() {
        assert_eq!(PgtxCodec::from_u8(3).unwrap(), PgtxCodec::Zstd);
        assert_eq!(PgtxCodec::Zstd.as_str(), "zstd");
        assert_eq!(PgtxCodec::parse_name("ZSTD"), Some(PgtxCodec::Zstd));
        assert_eq!(
            CompressionLevel::parse_name("fastest"),
            Some(CompressionLevel::Fastest)
        );
        assert_eq!(
            CompressionLevel::parse_name("best"),
            Some(CompressionLevel::BestRatio)
        );
        assert_eq!(CompressionLevel::Default as i32, 0);
        assert_eq!(FLAG_HAS_ZSTD_ENTRIES, 1 << 4);

        assert!(BakeScope::All.matches_archive("data/ttdb/terrain/ttdb_terrain_0_7.ttpf"));
        assert!(!BakeScope::CityCore.matches_archive("data/ttdb/terrain/ttdb_terrain_0_7.ttpf"));
        assert!(
            !BakeScope::CityCore
                .matches_archive("pack/story000/data/ttdb/terrain/ttdb_terrain_image_based.ttpf")
        );
        assert!(BakeScope::CityCore.matches_archive("data/ttdb/maps/ttdb_maps_0_7.ttpf"));
        assert!(BakeScope::HotDriving.matches_archive("data/ttdb/vehicles/ttdb_vehicles.ttpf"));
        assert!(BakeScope::HotDriving.matches_archive("data/ttdb/lighting/lighting.ttpf"));
        assert!(!BakeScope::HotDriving.matches_archive("data/ttdb/props/ttdb_props_0_3.ttpf"));
        assert!(!BakeScope::HotDriving.matches_archive("data/ttdb/terrain/ttdb_terrain_0_7.ttpf"));
    }

    #[test]
    fn bcpack_pipeline_error_propagation_and_bake_cancel_work_cleanly() {
        let dir = TempDir::new("bcpack-cancel");
        let archive_id = archive_id_from_name("bcpack_test.ptxs");
        let ctrl = BakeControl::new();

        // 1. Corrupt BCPack stream surfaces a structured HyperionError::BcPackDecode.
        let bad_bcpack = BakeTextureInput {
            entry_hash: 0x5555,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: DXGI_FORMAT_BC1_UNORM,
            width: 16,
            height: 16,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::XboxBcPack {
                bc_format: 1,
                swizzle: Swizzle::SW_4KB_S,
            },
            raw_bytes: vec![0u8; 4], // truncated/invalid rANS stream
        };
        let err = bake_archive_from_inputs(
            archive_id,
            [0x77; 32],
            &[bad_bcpack],
            &dir.0.join("bad_bc1.pgtx"),
            PgtxCodec::Uncompressed,
            true,
            1,
            &ctrl,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            HyperionError::BcPackDecode { bc_format: 1, .. }
        ));

        // 2. Zlib-wrapped BCPack inflates first and then routes to BCPack decoder.
        let inner_garbage = vec![0xFFu8; 16];
        let wrapped = format::compress_zlib(&inner_garbage).unwrap();
        let bad_zlib_bcpack = BakeTextureInput {
            entry_hash: 0x6666,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: DXGI_FORMAT_BC7_UNORM,
            width: 16,
            height: 16,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::ZlibXboxBcPack {
                bc_format: 7,
                swizzle: Swizzle::SW_4KB_S,
                intermediate_size: inner_garbage.len() as u32,
            },
            raw_bytes: wrapped,
        };
        let err_z = bake_archive_from_inputs(
            archive_id,
            [0x88; 32],
            &[bad_zlib_bcpack],
            &dir.0.join("bad_zbc7.pgtx"),
            PgtxCodec::Uncompressed,
            true,
            1,
            &ctrl,
        )
        .unwrap_err();
        assert!(matches!(
            err_z,
            HyperionError::BcPackDecode { bc_format: 7, .. }
        ));

        // 3. Cooperative cancellation stops before writing any pack file.
        let cancel_ctrl = BakeControl::new();
        cancel_ctrl.cancel();
        let valid = BakeTextureInput {
            entry_hash: 0x7777,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            width: 8,
            height: 8,
            depth: 1,
            src_row_pitch: 32,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: vec![0xAA; 8 * 8 * 4],
        };
        let cancelled_path = dir.0.join("cancelled.pgtx");
        let err_c = bake_archive_from_inputs(
            archive_id,
            [0x99; 32],
            &[valid],
            &cancelled_path,
            PgtxCodec::Uncompressed,
            true,
            2,
            &cancel_ctrl,
        )
        .unwrap_err();
        assert!(matches!(err_c, HyperionError::Cancelled));
        assert!(!cancelled_path.exists());
    }

    #[test]
    fn single_shot_zlib_decompress_slice_roundtrip_and_error_rejection() {
        // 1. Empty payload roundtrip.
        let z_empty = format::compress_zlib(b"").expect("compress empty");
        assert!(decompress_zlib_exact(&z_empty, 0).unwrap().is_empty());
        assert!(decompress_zlib_exact(&z_empty, 1).is_err());
        assert!(decompress_zlib_exact(b"", 0).is_err());

        // 2. Small + 256 KiB binary roundtrip via single-shot `decompress_zlib_exact` & `decompress_zlib_into`.
        for len in [1usize, 17, 4096, 262_144] {
            let plain = pattern_bytes(len, (len & 0xFF) as u8);
            let comp = format::compress_zlib(&plain).expect("compress");
            assert_eq!(decompress_zlib_exact(&comp, len).unwrap(), plain);
            let mut into = vec![0u8; len];
            decompress_zlib_into(&comp, &mut into).unwrap();
            assert_eq!(into, plain);
            // Short expected length (overrun) and long expected length (mismatch) both fail cleanly.
            if len > 1 {
                assert!(decompress_zlib_exact(&comp, len - 1).is_err());
            }
            assert!(decompress_zlib_exact(&comp, len + 1).is_err());
            // Truncated stream fails cleanly.
            assert!(decompress_zlib_exact(&comp[..comp.len() - 1], len).is_err());
            // Corrupted Adler32 checksum byte fails cleanly.
            let mut bad = comp.clone();
            let last = bad.len() - 1;
            bad[last] ^= 0xFF;
            assert!(decompress_zlib_exact(&bad, len).is_err());
        }
    }
}
