//! Clean-room parallel, resumable `.pgtx` texture pack baker powered by
//! `pegasus-formats` (AVX2/BMI2 BCPack decoder + GFX10.3 texture untiler) and `zlib-rs`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use pegasus_formats::bcpack::{self, Tables};
use pegasus_formats::texture::{Desc, Dimension, Layout, Swizzle};

use crate::error::{HyperionError, Result};
use crate::format::{
    FLAG_DIRECTSTORAGE_ALIGNED_64B, FLAG_HAS_GDEFLATE_ENTRIES, FLAG_HAS_ZLIB_ENTRIES,
    FLAG_PC_ROW_PITCH_256B, PGTX_ALIGN, PGTX_ENTRY_SIZE, PGTX_HEADER_SIZE, PGTX_MAGIC,
    PGTX_VERSION, PgtxCodec, PgtxEntry, PgtxHeader, PgtxKey, align_up_64, build_hash_table,
    compress_zlib, compute_pc_mip_layout, decompress_zlib_exact, repack_linear_rows,
};
use crate::manifest::{
    ArchiveBakeStatus, ArchiveManifestEntry, HyperionManifest, hash_file_blake3, hex_decode_32,
    hex_encode_32, replace_file_atomic,
};
use crate::reader::PgtxPack;
use crate::source::{
    BakeTextureInput, DiscoveredArchive, SourceEncoding, discover_game_archives,
    extract_archive_inputs,
};

/// Cooperative pause/resume/cancel controller shared between the baker and CLI/Launcher.
#[derive(Debug, Default)]
pub struct BakeControl {
    paused: AtomicBool,
    cancelled: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl BakeControl {
    /// Creates a running, uncancelled control handle.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Requests workers to pause cleanly at the next texture boundary.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::Release);
    }

    /// Resumes paused workers.
    pub fn resume(&self) {
        let _g = self.lock.lock().expect("BakeControl lock poisoned");
        self.paused.store(false, Ordering::Release);
        self.cv.notify_all();
    }

    /// Requests immediate cooperative cancellation and wakes any paused workers.
    pub fn cancel(&self) {
        let _g = self.lock.lock().expect("BakeControl lock poisoned");
        self.cancelled.store(true, Ordering::Release);
        self.paused.store(false, Ordering::Release);
        self.cv.notify_all();
    }

    /// Returns `true` if cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Returns `true` if currently paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Blocks while paused; returns `Err(HyperionError::Cancelled)` if cancelled.
    pub fn check_point(&self) -> Result<()> {
        if self.is_cancelled() {
            return Err(HyperionError::Cancelled);
        }
        if !self.is_paused() {
            return Ok(());
        }
        let mut guard = self.lock.lock().expect("BakeControl lock poisoned");
        while self.paused.load(Ordering::Acquire) && !self.cancelled.load(Ordering::Acquire) {
            guard = self.cv.wait(guard).expect("BakeControl condvar poisoned");
        }
        if self.cancelled.load(Ordering::Acquire) {
            Err(HyperionError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Phase reported in [`BakeProgressEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakePhase {
    Discover,
    Verify,
    Bake,
    Publish,
    Done,
}

impl BakePhase {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discover => "discover",
            Self::Verify => "verify",
            Self::Bake => "bake",
            Self::Publish => "publish",
            Self::Done => "done",
        }
    }
}

/// Progress snapshot emitted while baking or verifying packs.
#[derive(Debug, Clone)]
pub struct BakeProgressEvent {
    pub phase: BakePhase,
    pub archives_done: usize,
    pub archives_total: usize,
    pub textures_done: usize,
    pub textures_total: usize,
    pub bytes_written: u64,
    pub skipped_up_to_date: usize,
    pub current_archive: String,
    pub paused: bool,
}

/// Configuration for baking a directory of source archives into `.pgtx` packs.
#[derive(Debug, Clone)]
pub struct BakeConfig {
    pub game_dir: PathBuf,
    pub out_dir: PathBuf,
    pub codec: PgtxCodec,
    pub jobs: usize,
    pub resume: bool,
    pub align_row_pitch_256: bool,
}

impl BakeConfig {
    /// Returns a sensible default worker count based on available CPU parallelism.
    #[must_use]
    pub fn default_jobs() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 32))
            .unwrap_or(4)
    }
}

/// Summary returned by [`bake_directory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BakeReport {
    pub archives_total: usize,
    pub archives_baked: usize,
    pub archives_skipped: usize,
    pub textures_baked: usize,
    pub bytes_written: u64,
    pub manifest_path: PathBuf,
}

/// Summary returned by [`verify_directory`] (`--check` mode).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    pub archives_total: usize,
    pub valid_up_to_date: usize,
    pub missing_or_stale: usize,
    pub corrupt_packs: usize,
    pub total_entries: u64,
    pub total_pack_bytes: u64,
}

impl VerifyReport {
    /// Returns `true` when every discovered archive has a valid, up-to-date `.pgtx` pack.
    #[must_use]
    pub fn all_ready(&self) -> bool {
        self.archives_total > 0
            && self.valid_up_to_date == self.archives_total
            && self.missing_or_stale == 0
            && self.corrupt_packs == 0
    }
}

/// Intermediate result of converting one [`BakeTextureInput`] into PC layout + target codec.
struct BakedMip {
    key: PgtxKey,
    dxgi_format: u32,
    width: u32,
    height: u32,
    depth: u16,
    row_pitch: u32,
    slice_pitch: u32,
    row_count: u32,
    uncompressed_size: u32,
    codec: PgtxCodec,
    layout_kind: u8,
    payload: Vec<u8>,
}

/// Converts a single Xbox/raw texture mip input into ready-to-DMA PC layout bytes.
fn process_single_mip(
    archive_id: u64,
    input: &BakeTextureInput,
    target_codec: PgtxCodec,
    align_row_pitch_256: bool,
    bcpack_tables: &Tables,
) -> Result<BakedMip> {
    let pc = compute_pc_mip_layout(
        input.dxgi_format,
        input.width,
        input.height,
        input.depth,
        align_row_pitch_256,
    )?;

    let (codec_used, payload) = match input.encoding {
        SourceEncoding::PreEncodedGDeflate => (PgtxCodec::GDeflate, input.raw_bytes.clone()),
        _ => {
            let linear_pc = decode_and_detile_to_pc(input, &pc, bcpack_tables)?;
            debug_assert_eq!(linear_pc.len(), pc.total_bytes as usize);
            match target_codec {
                PgtxCodec::Uncompressed => (PgtxCodec::Uncompressed, linear_pc),
                PgtxCodec::Zlib => (PgtxCodec::Zlib, compress_zlib(&linear_pc)?),
                PgtxCodec::GDeflate => {
                    // Clean-room offline baker does not bundle proprietary GDeflate compressor;
                    // only pre-encoded GDeflate streams carry the GDeflate tag, while CPU-baked
                    // streams degrade cleanly to Zlib or Uncompressed unless pre-encoded.
                    return Err(HyperionError::InvalidTextureInput {
                        reason: "target codec 'gdeflate' requires PreEncodedGDeflate source input"
                            .into(),
                    });
                }
            }
        }
    };

    Ok(BakedMip {
        key: PgtxKey::with_slice(
            archive_id,
            input.entry_hash,
            input.mip_level,
            input.array_slice,
        ),
        dxgi_format: pc.dxgi_format,
        width: pc.width,
        height: pc.height,
        depth: pc.depth,
        row_pitch: pc.row_pitch,
        slice_pitch: pc.slice_pitch,
        row_count: pc.row_count,
        uncompressed_size: pc.total_bytes,
        codec: codec_used,
        layout_kind: pc.layout_kind as u8,
        payload,
    })
}

fn decode_and_detile_to_pc(
    input: &BakeTextureInput,
    pc: &crate::format::PcMipLayout,
    bcpack_tables: &Tables,
) -> Result<Vec<u8>> {
    match input.encoding {
        SourceEncoding::LinearRaw => {
            let src_pitch = if input.src_row_pitch == 0 {
                pc.unpadded_row_bytes as usize
            } else {
                input.src_row_pitch as usize
            };
            repack_linear_rows(
                &input.raw_bytes,
                src_pitch,
                pc.row_pitch as usize,
                pc.unpadded_row_bytes as usize,
                pc.row_count as usize,
                usize::from(pc.depth),
            )
        }
        SourceEncoding::XboxTiled { swizzle } => {
            detile_surface_to_pc(&input.raw_bytes, swizzle, pc)
        }
        SourceEncoding::XboxBcPack { bc_format, swizzle } => {
            let expected_decoded = expected_surface_bytes(swizzle, pc)?;
            let mut decoded = vec![0u8; expected_decoded];
            bcpack::decode(bc_format, &input.raw_bytes, &mut decoded, bcpack_tables).map_err(
                |err| HyperionError::BcPackDecode {
                    bc_format,
                    message: err.to_string(),
                },
            )?;
            detile_surface_to_pc(&decoded, swizzle, pc)
        }
        SourceEncoding::ZlibXboxBcPack {
            bc_format,
            swizzle,
            intermediate_size,
        } => {
            let inflated = decompress_zlib_exact(&input.raw_bytes, intermediate_size as usize)?;
            let expected_decoded = expected_surface_bytes(swizzle, pc)?;
            let mut decoded = vec![0u8; expected_decoded];
            bcpack::decode(bc_format, &inflated, &mut decoded, bcpack_tables).map_err(|err| {
                HyperionError::BcPackDecode {
                    bc_format,
                    message: err.to_string(),
                }
            })?;
            detile_surface_to_pc(&decoded, swizzle, pc)
        }
        SourceEncoding::PreEncodedGDeflate => Err(HyperionError::GpuOnlyGDeflatePayload),
    }
}

fn build_single_mip_xbox_layout(
    swizzle: Swizzle,
    pc: &crate::format::PcMipLayout,
) -> Result<Layout> {
    let dimension = if pc.depth > 1 {
        Dimension::Tex3d
    } else {
        Dimension::Tex2d
    };
    let desc = Desc {
        swizzle,
        dimension,
        element_bytes: pc.element_bytes,
        block: pc.block_edge,
        samples: 1,
        mips: 1,
        width: pc.width,
        height: pc.height,
        depth: u32::from(pc.depth),
    };
    Layout::new(&desc).map_err(|err| HyperionError::Detile {
        message: format!("layout creation failed ({err:?})"),
    })
}

fn expected_surface_bytes(swizzle: Swizzle, pc: &crate::format::PcMipLayout) -> Result<usize> {
    if swizzle == Swizzle::LINEAR {
        Ok((pc.unpadded_row_bytes as usize) * (pc.row_count as usize) * usize::from(pc.depth))
    } else {
        let layout = build_single_mip_xbox_layout(swizzle, pc)?;
        Ok(layout.size as usize)
    }
}

fn detile_surface_to_pc(
    src: &[u8],
    swizzle: Swizzle,
    pc: &crate::format::PcMipLayout,
) -> Result<Vec<u8>> {
    if swizzle == Swizzle::LINEAR {
        return repack_linear_rows(
            src,
            pc.unpadded_row_bytes as usize,
            pc.row_pitch as usize,
            pc.unpadded_row_bytes as usize,
            pc.row_count as usize,
            usize::from(pc.depth),
        );
    }
    let layout = build_single_mip_xbox_layout(swizzle, pc)?;
    let mut dst = vec![0u8; pc.total_bytes as usize];
    layout
        .detile(
            src,
            0,
            0,
            &mut dst,
            pc.row_pitch as usize,
            pc.slice_pitch as usize,
        )
        .map_err(|err| HyperionError::Detile {
            message: format!("detile failed ({err:?})"),
        })?;
    Ok(dst)
}

/// Bakes `inputs` in parallel into a single 64-byte-aligned `.pgtx` archive at `output_path`
/// using crash-safe atomic temp-file publish.
///
/// Returns `(pack_size_bytes, entry_count)` on success.
#[allow(clippy::too_many_arguments)]
pub fn bake_archive_from_inputs(
    archive_id: u64,
    source_blake3: [u8; 32],
    inputs: &[BakeTextureInput],
    output_path: &Path,
    target_codec: PgtxCodec,
    align_row_pitch_256: bool,
    jobs: usize,
    control: &BakeControl,
) -> Result<(u64, u32)> {
    control.check_point()?;
    let tables = Arc::new(
        Tables::builtin().map_err(|err| HyperionError::BcPackDecode {
            bc_format: 0,
            message: format!("failed to load builtin BCPack tables: {err}"),
        })?,
    );

    let worker_count = jobs.max(1).min(inputs.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<BakedMip>>> =
        Mutex::new((0..inputs.len()).map(|_| None).collect());
    let first_err: Mutex<Option<HyperionError>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            let next_idx = &next_idx;
            let results = &results;
            let first_err = &first_err;
            let tables = Arc::clone(&tables);
            scope.spawn(move || {
                loop {
                    if first_err.lock().expect("err lock").is_some() {
                        break;
                    }
                    if let Err(err) = control.check_point() {
                        let mut slot = first_err.lock().expect("err lock");
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= inputs.len() {
                        break;
                    }
                    match process_single_mip(
                        archive_id,
                        &inputs[idx],
                        target_codec,
                        align_row_pitch_256,
                        &tables,
                    ) {
                        Ok(baked) => {
                            results.lock().expect("results lock")[idx] = Some(baked);
                        }
                        Err(err) => {
                            let mut slot = first_err.lock().expect("err lock");
                            if slot.is_none() {
                                *slot = Some(err);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().expect("err lock") {
        return Err(err);
    }
    control.check_point()?;

    let mut baked: Vec<BakedMip> = results
        .into_inner()
        .expect("results lock")
        .into_iter()
        .map(|slot| slot.expect("every input produced a BakedMip"))
        .collect();

    // Canonical deterministic ordering by PgtxKey guarantees reproducible archives.
    baked.sort_by_key(|m| m.key);

    let entry_count = baked.len() as u32;
    let entries_offset = PGTX_HEADER_SIZE as u64;
    let entries_byte_len = u64::from(entry_count) * PGTX_ENTRY_SIZE as u64;
    let hash_table_offset = align_up_64(entries_offset + entries_byte_len);

    // Build placeholder entries first so we know exact bucket_count & payload_offset.
    let mut entries: Vec<PgtxEntry> = Vec::with_capacity(baked.len());
    let mut flags = FLAG_DIRECTSTORAGE_ALIGNED_64B;
    if align_row_pitch_256 {
        flags |= FLAG_PC_ROW_PITCH_256B;
    }

    for item in &baked {
        match item.codec {
            PgtxCodec::Zlib => flags |= FLAG_HAS_ZLIB_ENTRIES,
            PgtxCodec::GDeflate => flags |= FLAG_HAS_GDEFLATE_ENTRIES,
            PgtxCodec::Uncompressed => {}
        }
        entries.push(PgtxEntry {
            archive_id: item.key.archive_id,
            entry_hash: item.key.entry_hash,
            payload_offset: 0,
            compressed_size: item.payload.len() as u32,
            uncompressed_size: item.uncompressed_size,
            dxgi_format: item.dxgi_format,
            width: item.width,
            height: item.height,
            row_pitch: item.row_pitch,
            slice_pitch: item.slice_pitch,
            row_count: item.row_count,
            mip_level: item.key.mip_level,
            array_slice: item.key.array_slice,
            depth: item.depth,
            codec: item.codec as u8,
            layout_kind: item.layout_kind,
        });
    }

    let buckets = build_hash_table(&entries)?;
    let bucket_count = buckets.len() as u32;
    let buckets_byte_len = u64::from(bucket_count) * size_of::<u32>() as u64;
    let payload_offset = align_up_64(hash_table_offset + buckets_byte_len);

    let mut cursor = payload_offset;
    for (entry, item) in entries.iter_mut().zip(baked.iter()) {
        cursor = align_up_64(cursor);
        entry.payload_offset = cursor;
        cursor += item.payload.len() as u64;
    }
    let total_file_size = align_up_64(cursor);

    let mut entries_bytes = Vec::with_capacity(entries_byte_len as usize);
    for entry in &entries {
        entries_bytes.extend_from_slice(&entry.to_bytes());
    }
    let mut buckets_bytes = Vec::with_capacity(buckets_byte_len as usize);
    for &slot in &buckets {
        buckets_bytes.extend_from_slice(&slot.to_le_bytes());
    }

    let mut header = PgtxHeader {
        magic: PGTX_MAGIC,
        version: PGTX_VERSION,
        flags,
        archive_id,
        entry_count,
        bucket_count,
        entries_offset,
        hash_table_offset,
        payload_offset,
        total_file_size,
        source_blake3,
        header_blake3: [0u8; 32],
    };
    header.header_blake3 = header.compute_index_digest(&entries_bytes, &buckets_bytes);

    // Write atomically to sibling temp file, sync_all(), and rename over output_path.
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let leaf = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pack.pgtx");
    let tmp_path = parent.join(format!(".{leaf}.tmp.{}", std::process::id()));

    let write_result = (|| -> std::io::Result<()> {
        let mut out = File::create(&tmp_path)?;
        let mut written = 0u64;

        out.write_all(&header.to_bytes())?;
        written += PGTX_HEADER_SIZE as u64;

        write_zero_pad(&mut out, &mut written, entries_offset)?;
        out.write_all(&entries_bytes)?;
        written += entries_bytes.len() as u64;

        write_zero_pad(&mut out, &mut written, hash_table_offset)?;
        out.write_all(&buckets_bytes)?;
        written += buckets_bytes.len() as u64;

        write_zero_pad(&mut out, &mut written, payload_offset)?;
        for (entry, item) in entries.iter().zip(baked.iter()) {
            write_zero_pad(&mut out, &mut written, entry.payload_offset)?;
            out.write_all(&item.payload)?;
            written += item.payload.len() as u64;
        }
        write_zero_pad(&mut out, &mut written, total_file_size)?;
        debug_assert_eq!(written, total_file_size);
        out.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(HyperionError::Io {
            path: tmp_path,
            source,
        });
    }

    replace_file_atomic(&tmp_path, output_path)?;
    Ok((total_file_size, entry_count))
}

fn write_zero_pad(out: &mut File, written: &mut u64, target: u64) -> std::io::Result<()> {
    debug_assert!(target >= *written);
    let mut rem = (target - *written) as usize;
    let zeros = [0u8; PGTX_ALIGN as usize];
    while rem > 0 {
        let chunk = rem.min(zeros.len());
        out.write_all(&zeros[..chunk])?;
        *written += chunk as u64;
        rem -= chunk;
    }
    Ok(())
}

/// Checks whether an existing `.pgtx` pack for `archive` is complete, verified against
/// `source_digest`, and has an intact header/index BLAKE3 checksum.
fn existing_pack_is_valid(
    out_dir: &Path,
    manifest: &HyperionManifest,
    archive: &DiscoveredArchive,
    source_digest: &[u8; 32],
) -> Option<(u64, u32)> {
    let entry = manifest.find_archive(&archive.archive_name)?;
    if entry.status != ArchiveBakeStatus::Complete {
        return None;
    }
    let recorded_digest = hex_decode_32(&entry.source_blake3_hex)?;
    if &recorded_digest != source_digest {
        return None;
    }
    let pack_path = out_dir.join(&entry.pack_file);
    let pack = PgtxPack::open(&pack_path).ok()?;
    if !pack.matches_source_digest(source_digest) {
        return None;
    }
    if pack.header().archive_id != archive.archive_id {
        return None;
    }
    Some((pack.header().total_file_size, pack.header().entry_count))
}

/// Verifies all archives in `game_dir` against existing packs in `out_dir` without writing anything.
pub fn verify_directory(game_dir: &Path, out_dir: &Path) -> Result<VerifyReport> {
    let archives = discover_game_archives(game_dir)?;
    let manifest = HyperionManifest::load_optional(out_dir)?;

    let mut report = VerifyReport {
        archives_total: archives.len(),
        valid_up_to_date: 0,
        missing_or_stale: 0,
        corrupt_packs: 0,
        total_entries: 0,
        total_pack_bytes: 0,
    };

    for archive in &archives {
        let src_digest = hash_file_blake3(&archive.path)?;
        let pack_file = manifest
            .as_ref()
            .and_then(|m| m.find_archive(&archive.archive_name))
            .map(|e| e.pack_file.clone())
            .unwrap_or_else(|| archive.pack_filename());
        let pack_path = out_dir.join(&pack_file);

        if !pack_path.is_file() {
            report.missing_or_stale += 1;
            continue;
        }
        match PgtxPack::open(&pack_path) {
            Ok(pack) => {
                if pack.matches_source_digest(&src_digest)
                    && pack.header().archive_id == archive.archive_id
                {
                    report.valid_up_to_date += 1;
                    report.total_entries += u64::from(pack.header().entry_count);
                    report.total_pack_bytes += pack.header().total_file_size;
                } else {
                    report.missing_or_stale += 1;
                }
            }
            Err(_) => {
                report.corrupt_packs += 1;
            }
        }
    }

    Ok(report)
}

/// Runs a full or resumed parallel bake across every discovered source archive in `config.game_dir`.
pub fn bake_directory(
    config: &BakeConfig,
    control: &BakeControl,
    mut on_progress: impl FnMut(&BakeProgressEvent),
) -> Result<BakeReport> {
    control.check_point()?;
    on_progress(&BakeProgressEvent {
        phase: BakePhase::Discover,
        archives_done: 0,
        archives_total: 0,
        textures_done: 0,
        textures_total: 0,
        bytes_written: 0,
        skipped_up_to_date: 0,
        current_archive: String::new(),
        paused: control.is_paused(),
    });

    let archives = discover_game_archives(&config.game_dir)?;
    fs::create_dir_all(&config.out_dir).map_err(|source| HyperionError::Io {
        path: config.out_dir.clone(),
        source,
    })?;

    let mut manifest = if config.resume {
        HyperionManifest::load_optional(&config.out_dir)?
            .unwrap_or_else(|| HyperionManifest::new(&config.game_dir, &config.out_dir))
    } else {
        HyperionManifest::new(&config.game_dir, &config.out_dir)
    };
    manifest.game_dir = config.game_dir.to_string_lossy().into_owned();
    manifest.packs_dir = config.out_dir.to_string_lossy().into_owned();

    let mut archives_baked = 0usize;
    let mut archives_skipped = 0usize;
    let mut textures_baked = 0usize;
    let mut bytes_written = 0u64;

    for (idx, archive) in archives.iter().enumerate() {
        control.check_point()?;
        let source_digest = hash_file_blake3(&archive.path)?;
        let source_hex = hex_encode_32(&source_digest);

        if config.resume
            && let Some((pack_size, entry_count)) =
                existing_pack_is_valid(&config.out_dir, &manifest, archive, &source_digest)
        {
            archives_skipped += 1;
            on_progress(&BakeProgressEvent {
                phase: BakePhase::Verify,
                archives_done: idx + 1,
                archives_total: archives.len(),
                textures_done: textures_baked,
                textures_total: textures_baked,
                bytes_written,
                skipped_up_to_date: archives_skipped,
                current_archive: archive.archive_name.clone(),
                paused: control.is_paused(),
            });
            // Keep manifest entry normalized with verified sizes.
            manifest.upsert_archive(ArchiveManifestEntry {
                archive_name: archive.archive_name.clone(),
                archive_id: archive.archive_id,
                source_size_bytes: archive.size_bytes,
                source_blake3_hex: source_hex,
                pack_file: archive.pack_filename(),
                pack_size_bytes: pack_size,
                entry_count,
                codec: config.codec,
                status: ArchiveBakeStatus::Complete,
            });
            continue;
        }

        let pack_file = archive.pack_filename();
        let pack_path = config.out_dir.join(&pack_file);

        // Mark in-progress in the atomic manifest so an abrupt interruption resumes cleanly.
        manifest.upsert_archive(ArchiveManifestEntry {
            archive_name: archive.archive_name.clone(),
            archive_id: archive.archive_id,
            source_size_bytes: archive.size_bytes,
            source_blake3_hex: source_hex.clone(),
            pack_file: pack_file.clone(),
            pack_size_bytes: 0,
            entry_count: 0,
            codec: config.codec,
            status: ArchiveBakeStatus::InProgress,
        });
        manifest.save_atomic(&config.out_dir)?;

        on_progress(&BakeProgressEvent {
            phase: BakePhase::Bake,
            archives_done: idx,
            archives_total: archives.len(),
            textures_done: textures_baked,
            textures_total: textures_baked,
            bytes_written,
            skipped_up_to_date: archives_skipped,
            current_archive: archive.archive_name.clone(),
            paused: control.is_paused(),
        });

        let inputs = extract_archive_inputs(archive)?;
        let bake_res = bake_archive_from_inputs(
            archive.archive_id,
            source_digest,
            &inputs,
            &pack_path,
            config.codec,
            config.align_row_pitch_256,
            config.jobs,
            control,
        );

        match bake_res {
            Ok((pack_size, entry_count)) => {
                archives_baked += 1;
                textures_baked += entry_count as usize;
                bytes_written += pack_size;
                manifest.upsert_archive(ArchiveManifestEntry {
                    archive_name: archive.archive_name.clone(),
                    archive_id: archive.archive_id,
                    source_size_bytes: archive.size_bytes,
                    source_blake3_hex: source_hex,
                    pack_file,
                    pack_size_bytes: pack_size,
                    entry_count,
                    codec: config.codec,
                    status: ArchiveBakeStatus::Complete,
                });
                manifest.save_atomic(&config.out_dir)?;

                on_progress(&BakeProgressEvent {
                    phase: BakePhase::Publish,
                    archives_done: idx + 1,
                    archives_total: archives.len(),
                    textures_done: textures_baked,
                    textures_total: textures_baked,
                    bytes_written,
                    skipped_up_to_date: archives_skipped,
                    current_archive: archive.archive_name.clone(),
                    paused: control.is_paused(),
                });
            }
            Err(err) => {
                let status = if matches!(err, HyperionError::Cancelled) {
                    ArchiveBakeStatus::Pending
                } else {
                    ArchiveBakeStatus::Failed
                };
                manifest.upsert_archive(ArchiveManifestEntry {
                    archive_name: archive.archive_name.clone(),
                    archive_id: archive.archive_id,
                    source_size_bytes: archive.size_bytes,
                    source_blake3_hex: source_hex,
                    pack_file,
                    pack_size_bytes: 0,
                    entry_count: 0,
                    codec: config.codec,
                    status,
                });
                let _ = manifest.save_atomic(&config.out_dir);
                return Err(err);
            }
        }
    }

    let manifest_path = manifest.save_atomic(&config.out_dir)?;
    on_progress(&BakeProgressEvent {
        phase: BakePhase::Done,
        archives_done: archives.len(),
        archives_total: archives.len(),
        textures_done: textures_baked,
        textures_total: textures_baked,
        bytes_written,
        skipped_up_to_date: archives_skipped,
        current_archive: String::new(),
        paused: false,
    });

    Ok(BakeReport {
        archives_total: archives.len(),
        archives_baked,
        archives_skipped,
        textures_baked,
        bytes_written,
        manifest_path,
    })
}
