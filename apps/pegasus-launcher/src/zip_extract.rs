//! Clean-room pure-Rust ZIP extractor powered by `zlib-rs` (Stored + Deflate, CRC-32 verified,
//! strict Zip-Slip path traversal rejection, and safe self-update `.old` rename support).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};

const SIG_LOCAL_HEADER: u32 = 0x0403_4B50;
const SIG_CENTRAL_DIR: u32 = 0x0201_4B50;
const SIG_EOCD: u32 = 0x0605_4B50;
const METHOD_STORE: u16 = 0;
const METHOD_DEFLATE: u16 = 8;

#[derive(Debug, Clone)]
pub struct ZipEntryInfo {
    pub name: String,
    pub method: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
    pub is_dir: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ExtractReport {
    pub files_extracted: usize,
    pub bytes_extracted: u64,
    pub self_updated: bool,
    pub newly_created_files: Vec<PathBuf>,
}

/// Validates a ZIP member relative path against Zip-Slip traversal, absolute paths, drive letters,
/// NUL bytes, and Windows reserved device names.
pub fn validate_zip_rel_path(raw: &str) -> Result<PathBuf> {
    if raw.is_empty() || raw.contains('\0') {
        bail!("ZIP entry has empty or NUL-containing path");
    }
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') || normalized.starts_with("//") {
        bail!("ZIP entry uses absolute path: {raw}");
    }
    if normalized.len() >= 2 && normalized.as_bytes()[1] == b':' {
        bail!("ZIP entry contains drive prefix: {raw}");
    }

    let mut clean = PathBuf::new();
    for segment in normalized.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            bail!("ZIP entry attempts path traversal (Zip-Slip): {raw}");
        }
        if segment.contains(':') || segment.contains('*') || segment.contains('?') {
            bail!("ZIP entry contains illegal Windows path characters: {raw}");
        }
        if is_windows_reserved_name(segment) {
            bail!("ZIP entry uses Windows reserved device name: {raw}");
        }
        clean.push(segment);
    }

    // Double-check parsed components via std::path::Path.
    for comp in clean.components() {
        if !matches!(comp, Component::Normal(_)) {
            bail!("ZIP entry contains disallowed path component: {raw}");
        }
    }
    Ok(clean)
}

fn is_windows_reserved_name(segment: &str) -> bool {
    let stem = segment
        .split('.')
        .next()
        .unwrap_or(segment)
        .trim_end_matches([' ', '.'])
        .to_ascii_uppercase();
    matches!(
        stem.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16> {
    let bytes: [u8; 2] = buf
        .get(off..off + 2)
        .context("unexpected EOF reading u16")?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .context("unexpected EOF reading u32")?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .context("unexpected EOF reading u64")?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(bytes))
}

/// Parses the Central Directory entries of a ZIP archive.
pub fn list_zip_entries<R: Read + Seek>(reader: &mut R) -> Result<Vec<ZipEntryInfo>> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    if file_len < 22 {
        bail!("file too small to be a valid ZIP archive ({file_len} bytes)");
    }

    // Locate EOCD within the last 65,557 bytes (22-byte header + max 65,535-byte comment).
    let tail_len = file_len.min(65_557) as usize;
    let tail_start = file_len - tail_len as u64;
    reader.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0u8; tail_len];
    reader.read_exact(&mut tail)?;

    let eocd_rel = (0..=tail_len - 22)
        .rev()
        .find(|&i| read_u32_le(&tail, i).ok() == Some(SIG_EOCD))
        .context("ZIP End of Central Directory signature not found")?;

    let total_entries = usize::from(read_u16_le(&tail, eocd_rel + 10)?);
    let cd_size = u64::from(read_u32_le(&tail, eocd_rel + 12)?);
    let cd_offset = u64::from(read_u32_le(&tail, eocd_rel + 16)?);
    if cd_offset.saturating_add(cd_size) > file_len {
        bail!("ZIP Central Directory extends past end of archive");
    }

    reader.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0u8; cd_size as usize];
    reader.read_exact(&mut cd)?;

    let mut entries = Vec::with_capacity(total_entries);
    let mut pos = 0usize;
    while pos < cd.len() {
        if pos + 46 > cd.len() {
            bail!("truncated ZIP Central Directory header");
        }
        if read_u32_le(&cd, pos)? != SIG_CENTRAL_DIR {
            bail!("invalid ZIP Central Directory signature at offset {pos}");
        }
        let method = read_u16_le(&cd, pos + 10)?;
        let crc32 = read_u32_le(&cd, pos + 16)?;
        let mut comp_size = u64::from(read_u32_le(&cd, pos + 20)?);
        let mut uncomp_size = u64::from(read_u32_le(&cd, pos + 24)?);
        let name_len = usize::from(read_u16_le(&cd, pos + 28)?);
        let extra_len = usize::from(read_u16_le(&cd, pos + 30)?);
        let comment_len = usize::from(read_u16_le(&cd, pos + 32)?);
        let mut local_off = u64::from(read_u32_le(&cd, pos + 42)?);

        let name_start = pos + 46;
        let extra_start = name_start + name_len;
        let next_pos = extra_start + extra_len + comment_len;
        if next_pos > cd.len() {
            bail!("truncated ZIP Central Directory variable fields");
        }

        let name = std::str::from_utf8(&cd[name_start..extra_start])
            .context("non-UTF-8 ZIP entry name")?
            .to_owned();

        // Parse optional ZIP64 Extended Information extra field (header ID 0x0001).
        let extra = &cd[extra_start..extra_start + extra_len];
        let mut ep = 0usize;
        while ep + 4 <= extra.len() {
            let hdr_id = read_u16_le(extra, ep)?;
            let sz = usize::from(read_u16_le(extra, ep + 2)?);
            ep += 4;
            if ep + sz > extra.len() {
                break;
            }
            if hdr_id == 0x0001 {
                let mut cur = ep;
                if uncomp_size == 0xFFFF_FFFF && cur + 8 <= ep + sz {
                    uncomp_size = read_u64_le(extra, cur)?;
                    cur += 8;
                }
                if comp_size == 0xFFFF_FFFF && cur + 8 <= ep + sz {
                    comp_size = read_u64_le(extra, cur)?;
                    cur += 8;
                }
                if local_off == 0xFFFF_FFFF && cur + 8 <= ep + sz {
                    local_off = read_u64_le(extra, cur)?;
                }
            }
            ep += sz;
        }

        let is_dir = name.ends_with('/') || name.ends_with('\\');
        entries.push(ZipEntryInfo {
            name,
            method,
            crc32,
            compressed_size: comp_size,
            uncompressed_size: uncomp_size,
            local_header_offset: local_off,
            is_dir,
        });
        pos = next_pos;
    }

    Ok(entries)
}

fn inflate_raw_deflate(compressed: &[u8], expected_len: usize) -> Result<(Vec<u8>, usize)> {
    if expected_len == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut state = zlib_rs::Inflate::new(false, 15);
    let mut out = Vec::new();
    let (mut in_pos, mut out_pos) = (0usize, 0usize);

    loop {
        if out_pos == expected_len {
            let mut extra = [0u8; 1];
            let status = state
                .decompress(
                    &compressed[in_pos..],
                    &mut extra,
                    zlib_rs::InflateFlush::NoFlush,
                )
                .map_err(|e| anyhow::anyhow!("deflate finish error: {e:?}"))?;
            if status == zlib_rs::Status::StreamEnd && state.total_out() as usize == expected_len {
                return Ok((out, state.total_in() as usize));
            }
            bail!("deflate stream exceeded expected uncompressed size ({expected_len} bytes)");
        }
        if out_pos == out.len() {
            let next_len = if out.is_empty() {
                expected_len.min(compressed.len().saturating_mul(4).max(4096))
            } else {
                out.len().saturating_mul(2).min(expected_len)
            };
            out.resize(next_len, 0);
        }
        let status = state
            .decompress(
                &compressed[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .map_err(|e| anyhow::anyhow!("deflate decode error: {e:?}"))?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                if next_out != expected_len {
                    bail!("deflate size mismatch: got {next_out}, expected {expected_len}");
                }
                return Ok((out, state.total_in() as usize));
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => {
                bail!("truncated or corrupt deflate stream");
            }
        }
    }
}

/// Test helper exercising [`read_dlss_pack_reader`] over an in-memory ZIP slice.
#[cfg(test)]
pub(crate) fn read_dlss_pack(
    zip: &[u8],
    files: &[&'static str],
    mut stage: impl FnMut(&'static str, &[u8]) -> Result<()>,
) -> Result<()> {
    read_upscaler_pack(zip, b"bin/dlss/", files, false, |name, data| {
        stage(name, data)
    })
}

/// Test helper exercising [`read_upscaler_pack_reader`] over an in-memory ZIP slice.
#[cfg(test)]
pub(crate) fn read_upscaler_pack(
    zip: &[u8],
    expected_prefix: &[u8],
    files: &[&'static str],
    allow_flat_root: bool,
    mut stage: impl FnMut(&'static str, &[u8]) -> Result<()>,
) -> Result<()> {
    let cancel = AtomicBool::new(false);
    let mut cursor = std::io::Cursor::new(zip);
    read_upscaler_pack_reader(
        &mut cursor,
        zip.len() as u64,
        expected_prefix,
        files,
        allow_flat_root,
        &cancel,
        |name, write_payload| {
            let mut buf = Vec::new();
            write_payload(&mut buf)?;
            stage(name, &buf)
        },
    )
}

// Structural check only. Provenance comes from the pinned release and SHA256SUMS.
fn validate_x64_dll_header(head: &[u8], total_len: usize) -> Result<()> {
    let pe = read_u32_le(head, 0x3c)? as usize;
    let header = head.get(pe..).context("Invalid PE offset")?;
    let opt_size = usize::from(read_u16_le(header, 20)?);
    let sections = usize::from(read_u16_le(header, 6)?);
    let total_headers = pe
        .checked_add(24)
        .and_then(|v| v.checked_add(opt_size))
        .and_then(|v| v.checked_add(40 * sections))
        .context("PE header overflow")?;
    ensure!(
        head.starts_with(b"MZ")
            && pe >= 64
            && header.starts_with(b"PE\0\0")
            && read_u16_le(header, 4)? == 0x8664
            && sections > 0
            && read_u16_le(header, 22)? & 0x2002 == 0x2002
            && read_u16_le(header, 24)? == 0x20b
            && opt_size >= 112
            && total_headers <= total_len,
        "Expected an x64 DLL"
    );
    Ok(())
}

fn stream_store_exact<R: Read>(
    reader: &mut R,
    expected_len: usize,
    cancel: &AtomicBool,
    mut on_chunk: impl FnMut(&[u8]) -> Result<()>,
) -> Result<u32> {
    let mut buf = [0u8; 64 * 1024];
    let mut remaining = expected_len;
    let mut crc = 0u32;
    while remaining > 0 {
        if cancel.load(Ordering::Relaxed) {
            bail!("Upscaler pack installation cancelled.");
        }
        let to_read = remaining.min(buf.len());
        reader.read_exact(&mut buf[..to_read])?;
        crc = zlib_rs::crc32::crc32(crc, &buf[..to_read]);
        on_chunk(&buf[..to_read])?;
        remaining -= to_read;
    }
    Ok(crc)
}

fn stream_deflate_exact<R: Read>(
    reader: &mut R,
    compressed_len: usize,
    expected_len: usize,
    cancel: &AtomicBool,
    mut on_chunk: impl FnMut(&[u8]) -> Result<()>,
) -> Result<u32> {
    let mut state = zlib_rs::Inflate::new(false, 15);
    let mut in_buf = [0u8; 64 * 1024];
    let mut out_buf = [0u8; 64 * 1024];
    let mut remaining_in = compressed_len;
    let mut in_pos = 0usize;
    let mut in_len = 0usize;
    let mut crc = 0u32;
    let mut total_written = 0usize;

    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("Upscaler pack installation cancelled.");
        }
        if in_pos == in_len && remaining_in > 0 {
            let to_read = remaining_in.min(in_buf.len());
            reader.read_exact(&mut in_buf[..to_read])?;
            remaining_in -= to_read;
            in_pos = 0;
            in_len = to_read;
        }
        let before_in = state.total_in();
        let before_out = state.total_out();
        let status = state
            .decompress(
                &in_buf[in_pos..in_len],
                &mut out_buf,
                zlib_rs::InflateFlush::NoFlush,
            )
            .map_err(|e| anyhow::anyhow!("deflate decode error: {e:?}"))?;
        let consumed = (state.total_in() - before_in) as usize;
        let produced = (state.total_out() - before_out) as usize;
        in_pos += consumed;
        if produced > 0 {
            total_written = total_written
                .checked_add(produced)
                .context("deflate size overflow")?;
            ensure!(
                total_written <= expected_len,
                "deflate stream exceeded expected uncompressed size ({expected_len} bytes)"
            );
            crc = zlib_rs::crc32::crc32(crc, &out_buf[..produced]);
            on_chunk(&out_buf[..produced])?;
        }
        match status {
            zlib_rs::Status::StreamEnd => {
                ensure!(
                    total_written == expected_len
                        && state.total_in() as usize == compressed_len
                        && remaining_in == 0
                        && in_pos == in_len,
                    "Trailing data or size mismatch in upscaler pack stream"
                );
                return Ok(crc);
            }
            zlib_rs::Status::Ok if consumed > 0 || produced > 0 => {}
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => {
                bail!("truncated or corrupt deflate stream");
            }
        }
    }
}

/// Streaming file-backed pack reader enforcing lockstep central/local directory
/// invariants without buffering the entire archive or decompressed DLL payloads in RAM.
///
/// When `allow_flat_root` is true (AMD FSR / Intel XeSS packs), every member in the archive
/// must consistently use EITHER the exact `expected_prefix` (e.g. `bin/fsr/` or `bin/xess/`)
/// OR a flat root filename with no directory separators, and `README.txt` is optional.
/// Mixed layouts, unknown files, path traversal, symlinks, and non-x64 PE DLLs are rejected.
pub(crate) fn read_upscaler_pack_reader<R, F>(
    reader: &mut R,
    total_len: u64,
    expected_prefix: &[u8],
    files: &[&'static str],
    allow_flat_root: bool,
    cancel: &AtomicBool,
    mut stage_member: F,
) -> Result<()>
where
    R: Read + Seek,
    F: FnMut(&'static str, &mut dyn FnMut(&mut dyn Write) -> Result<()>) -> Result<()>,
{
    const PE_HEADER_CAPTURE: usize = 64 * 1024;
    let total_usize =
        usize::try_from(total_len).context("Upscaler archive exceeds 32-bit ZIP limit")?;
    ensure!(
        total_len <= u64::from(u32::MAX),
        "ZIP64 upscaler packs are unsupported"
    );
    let end = total_usize.checked_sub(22).context("Missing ZIP trailer")?;
    reader.seek(SeekFrom::Start(end as u64))?;
    let mut eocd = [0u8; 22];
    reader.read_exact(&mut eocd)?;

    let count = usize::from(read_u16_le(&eocd, 8)?);
    let valid_count = if allow_flat_root {
        count == files.len() || count == files.len() + 1
    } else {
        count == files.len() + 1
    };
    let cd_size = read_u32_le(&eocd, 12)? as usize;
    let cd_offset = read_u32_le(&eocd, 16)? as usize;
    ensure!(
        read_u32_le(&eocd, 0)? == SIG_EOCD
            && read_u32_le(&eocd, 4)? == 0
            && valid_count
            && usize::from(read_u16_le(&eocd, 10)?) == count
            && cd_offset.checked_add(cd_size) == Some(end)
            && read_u16_le(&eocd, 20)? == 0,
        "Invalid upscaler pack directory"
    );

    ensure!(
        cd_size <= 64 * 1024,
        "Upscaler central directory unexpectedly large"
    );
    reader.seek(SeekFrom::Start(cd_offset as u64))?;
    let mut cd_buf = vec![0u8; cd_size];
    reader.read_exact(&mut cd_buf)?;

    let mut cd = cd_buf.as_slice();
    let mut expected_local_off = 0usize;
    let mut remaining = files.to_vec();
    if count == files.len() + 1 {
        remaining.push("README.txt");
    }
    let mut uses_prefix: Option<bool> = None;

    for _ in 0..count {
        if cancel.load(Ordering::Relaxed) {
            bail!("Upscaler pack installation cancelled.");
        }
        ensure!(cd.len() >= 46, "Truncated upscaler central directory");
        let method = read_u16_le(cd, 10)?;
        let flags = read_u16_le(cd, 8)?;
        let expected_crc = read_u32_le(cd, 16)?;
        let attrs = read_u32_le(cd, 38)?;
        let name_len = usize::from(read_u16_le(cd, 28)?);
        let compressed = read_u32_le(cd, 20)? as usize;
        let decoded = read_u32_le(cd, 24)? as usize;
        let local_off = read_u32_le(cd, 42)? as usize;

        ensure!(
            read_u32_le(cd, 0)? == SIG_CENTRAL_DIR
                && matches!(method, METHOD_STORE | METHOD_DEFLATE)
                && flags & !0x0806 == 0
                && (method == METHOD_DEFLATE || flags & 6 == 0)
                && attrs & 0x0410 == 0
                && matches!(attrs >> 28, 0 | 8)
                && read_u32_le(cd, 30)? == 0
                && read_u16_le(cd, 34)? == 0
                && local_off == expected_local_off,
            "Unsupported upscaler ZIP record"
        );
        let cd_name = cd.get(46..46 + name_len).context("Invalid pack filename")?;

        let local_end = expected_local_off
            .checked_add(30)
            .and_then(|v| v.checked_add(name_len))
            .and_then(|v| v.checked_add(compressed))
            .context("Upscaler local entry overflow")?;
        ensure!(local_end <= cd_offset, "Truncated upscaler pack");

        reader.seek(SeekFrom::Start(expected_local_off as u64))?;
        let mut lfh = [0u8; 30];
        reader.read_exact(&mut lfh)?;
        ensure!(
            read_u32_le(&lfh, 0)? == SIG_LOCAL_HEADER && lfh.get(4..30) == cd.get(6..32),
            "Unsupported upscaler ZIP record"
        );
        let mut local_name = vec![0u8; name_len];
        reader.read_exact(&mut local_name)?;
        ensure!(local_name.as_slice() == cd_name, "Inconsistent ZIP names");

        let (entry_prefixed, filename) =
            if let Some(stripped) = cd_name.strip_prefix(expected_prefix) {
                (true, stripped)
            } else if allow_flat_root && !cd_name.contains(&b'/') && !cd_name.contains(&b'\\') {
                (false, cd_name)
            } else {
                bail!("Unexpected pack path");
            };
        match uses_prefix {
            None => uses_prefix = Some(entry_prefixed),
            Some(prev) => ensure!(prev == entry_prefixed, "Inconsistent pack member paths"),
        }

        let index = remaining
            .iter()
            .position(|n| n.as_bytes() == filename)
            .context("Unexpected or duplicate upscaler pack member")?;
        let dest = remaining.swap_remove(index);
        let readme = dest == "README.txt";
        let limit = if readme { 64 * 1024 } else { 256 * 1024 * 1024 };
        ensure!(
            (1..=limit).contains(&decoded),
            "Invalid upscaler member size"
        );
        if method == METHOD_STORE {
            ensure!(compressed == decoded, "Corrupt upscaler pack member");
        }

        if readme {
            let actual_crc = if method == METHOD_DEFLATE {
                stream_deflate_exact(reader, compressed, decoded, cancel, |_| Ok(()))?
            } else {
                stream_store_exact(reader, decoded, cancel, |_| Ok(()))?
            };
            ensure!(actual_crc == expected_crc, "Corrupt upscaler pack member");
        } else {
            let mut stream_err: Option<anyhow::Error> = None;
            stage_member(dest, &mut |sink: &mut dyn Write| {
                let mut head = Vec::with_capacity(decoded.min(PE_HEADER_CAPTURE));
                let mut on_chunk = |chunk: &[u8]| -> Result<()> {
                    if head.len() < PE_HEADER_CAPTURE {
                        let take = (PE_HEADER_CAPTURE - head.len()).min(chunk.len());
                        head.extend_from_slice(&chunk[..take]);
                    }
                    sink.write_all(chunk)?;
                    Ok(())
                };
                let crc_res = if method == METHOD_DEFLATE {
                    stream_deflate_exact(reader, compressed, decoded, cancel, &mut on_chunk)
                } else {
                    stream_store_exact(reader, decoded, cancel, &mut on_chunk)
                };
                match crc_res {
                    Ok(actual_crc) => {
                        ensure!(actual_crc == expected_crc, "Corrupt upscaler pack member");
                        validate_x64_dll_header(&head, decoded)?;
                        Ok(())
                    }
                    Err(e) => {
                        stream_err = Some(e);
                        Err(anyhow::anyhow!("Corrupt upscaler pack member"))
                    }
                }
            })
            .map_err(|e| stream_err.unwrap_or(e))?;
        }

        expected_local_off = local_end;
        cd = &cd[46 + name_len..];
    }
    ensure!(
        cd.is_empty() && expected_local_off == cd_offset && remaining.is_empty(),
        "Unexpected ZIP contents"
    );
    Ok(())
}

/// Writes `bytes` to `dest`, safely handling a locked running executable (e.g., self-updating
/// `pegasus-launcher.exe`) by renaming the live image to `<name>.old` before placing the new file.
fn write_file_with_self_update(dest: &Path, bytes: &[u8]) -> Result<bool> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating parent dir {}", parent.display()))?;
    }

    match File::create(dest) {
        Ok(mut f) => {
            f.write_all(bytes)
                .with_context(|| format!("writing {}", dest.display()))?;
            Ok(false)
        }
        Err(_) if dest.is_file() => {
            // Locked executable fallback (Windows allows renaming a running `.exe`).
            let old_name = format!(
                "{}.old",
                dest.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("binary")
            );
            let old_path = dest.with_file_name(old_name);
            let _ = fs::remove_file(&old_path);
            fs::rename(dest, &old_path).with_context(|| {
                format!(
                    "renaming locked file {} -> {}",
                    dest.display(),
                    old_path.display()
                )
            })?;
            let mut f = File::create(dest)
                .with_context(|| format!("creating replacement {}", dest.display()))?;
            f.write_all(bytes)
                .with_context(|| format!("writing replacement {}", dest.display()))?;
            Ok(true)
        }
        Err(err) => Err(err).with_context(|| format!("creating {}", dest.display())),
    }
}

/// Extracts a ZIP archive into `dest_root` safely:
/// - Optionally strips a single shared top-level folder prefix if `strip_common_root` is true.
/// - Rejects all Zip-Slip traversal paths before writing a single byte.
/// - Verifies CRC-32 for every extracted file.
pub fn extract_zip_safe<F>(
    zip_path: &Path,
    dest_root: &Path,
    strip_common_root: bool,
    cancel: &AtomicBool,
    mut on_progress: F,
) -> Result<ExtractReport>
where
    F: FnMut(usize, usize, &str),
{
    let mut file =
        File::open(zip_path).with_context(|| format!("opening ZIP {}", zip_path.display()))?;
    let entries = list_zip_entries(&mut file)?;

    // Pre-validate every path before touching disk.
    let mut validated: Vec<(&ZipEntryInfo, PathBuf)> = Vec::with_capacity(entries.len());
    for entry in &entries {
        let rel = validate_zip_rel_path(&entry.name)?;
        validated.push((entry, rel));
    }

    // Optional single-folder prefix strip (e.g., release ZIPs packaged as `PegasusVI-v2.5.0/...`).
    let common_prefix: Option<std::ffi::OsString> = if strip_common_root {
        let mut first_comp: Option<std::ffi::OsString> = None;
        let mut all_nested = true;
        for (_, rel) in &validated {
            let mut comps = rel.components();
            let Some(Component::Normal(head)) = comps.next() else {
                continue;
            };
            if comps.next().is_none() && !rel.as_os_str().is_empty() {
                // Top-level file directly at archive root -> do not strip.
                if validated
                    .iter()
                    .any(|(e, r)| !e.is_dir && r.components().count() == 1)
                {
                    all_nested = false;
                    break;
                }
            }
            match &first_comp {
                None => first_comp = Some(head.to_os_string()),
                Some(prev) if prev != head => {
                    all_nested = false;
                    break;
                }
                _ => {}
            }
        }
        if all_nested { first_comp } else { None }
    } else {
        None
    };

    fs::create_dir_all(dest_root)
        .with_context(|| format!("creating destination {}", dest_root.display()))?;

    let total_files = validated.iter().filter(|(e, _)| !e.is_dir).count();
    let mut report = ExtractReport::default();

    for (entry, rel) in validated {
        if cancel.load(Ordering::Relaxed) {
            bail!("ZIP extraction cancelled");
        }
        let target_rel = if let Some(prefix) = &common_prefix {
            rel.strip_prefix(prefix).unwrap_or(&rel).to_path_buf()
        } else {
            rel
        };
        if target_rel.as_os_str().is_empty() {
            continue;
        }
        let dest = dest_root.join(&target_rel);
        if entry.is_dir {
            fs::create_dir_all(&dest)?;
            continue;
        }

        // Read Local File Header to locate exact payload start.
        file.seek(SeekFrom::Start(entry.local_header_offset))?;
        let mut lfh = [0u8; 30];
        file.read_exact(&mut lfh)?;
        if read_u32_le(&lfh, 0)? != SIG_LOCAL_HEADER {
            bail!("invalid Local File Header for {}", entry.name);
        }
        let lfh_name_len = u64::from(read_u16_le(&lfh, 26)?);
        let lfh_extra_len = u64::from(read_u16_le(&lfh, 28)?);
        let data_off = entry.local_header_offset + 30 + lfh_name_len + lfh_extra_len;
        file.seek(SeekFrom::Start(data_off))?;

        let mut raw = vec![0u8; entry.compressed_size as usize];
        file.read_exact(&mut raw)?;

        let decoded = match entry.method {
            METHOD_STORE => raw,
            METHOD_DEFLATE => {
                inflate_raw_deflate(&raw, entry.uncompressed_size as usize)
                    .with_context(|| format!("inflating {}", entry.name))?
                    .0
            }
            other => bail!(
                "unsupported ZIP compression method {other} for {}",
                entry.name
            ),
        };

        let actual_crc = zlib_rs::crc32::crc32(0, &decoded);
        if actual_crc != entry.crc32 {
            bail!(
                "CRC-32 mismatch for {} (expected {:08x}, got {:08x})",
                entry.name,
                entry.crc32,
                actual_crc
            );
        }

        let existed_before = dest.exists();
        let replaced_locked = write_file_with_self_update(&dest, &decoded)?;
        if !existed_before {
            report.newly_created_files.push(target_rel);
        }
        report.self_updated |= replaced_locked;
        report.files_extracted += 1;
        report.bytes_extracted += decoded.len() as u64;
        on_progress(report.files_extracted, total_files, &entry.name);
    }

    Ok(report)
}

const MAX_SELECTED_MEMBER_BYTES: u64 = 64 * 1024 * 1024;

/// Reads and CRC-32 verifies ONLY the explicitly requested archive members from a ZIP/NuPkg
/// without writing anything to disk.
///
/// Security invariants:
/// - Validates EVERY entry path in the archive via [`validate_zip_rel_path`] before decoding,
///   rejecting any archive containing Zip-Slip traversal, drive prefixes, absolute paths, NULs,
///   or Windows reserved device names.
/// - Rejects duplicate matches for any requested member, unsupported compression methods,
///   members exceeding 64 MiB, or missing requested members.
pub fn extract_selected_zip_members<R: Read + Seek>(
    reader: &mut R,
    wanted_entries: &[&str],
    cancel: &AtomicBool,
) -> Result<Vec<(String, Vec<u8>)>> {
    let entries = list_zip_entries(reader)?;

    // Pre-validate every member path across the entire archive before reading any payload.
    let mut normalized_entries: Vec<(&ZipEntryInfo, String)> = Vec::with_capacity(entries.len());
    for entry in &entries {
        let rel = validate_zip_rel_path(&entry.name)?;
        let norm = rel.to_string_lossy().replace('\\', "/");
        normalized_entries.push((entry, norm));
    }

    let mut results = Vec::with_capacity(wanted_entries.len());
    for &wanted in wanted_entries {
        if cancel.load(Ordering::Relaxed) {
            bail!("ZIP extraction cancelled");
        }
        let wanted_norm = validate_zip_rel_path(wanted)?
            .to_string_lossy()
            .replace('\\', "/");
        let mut matches = normalized_entries
            .iter()
            .filter(|(e, norm)| !e.is_dir && norm.eq_ignore_ascii_case(&wanted_norm));
        let Some(&(entry, _)) = matches.next() else {
            bail!("Required archive entry missing: {wanted}");
        };
        ensure!(
            matches.next().is_none(),
            "Duplicate archive entry found for: {wanted}"
        );
        ensure!(
            entry.uncompressed_size <= MAX_SELECTED_MEMBER_BYTES
                && entry.compressed_size <= MAX_SELECTED_MEMBER_BYTES,
            "Archive entry '{wanted}' exceeds size limit"
        );

        reader.seek(SeekFrom::Start(entry.local_header_offset))?;
        let mut lfh = [0u8; 30];
        reader.read_exact(&mut lfh)?;
        if read_u32_le(&lfh, 0)? != SIG_LOCAL_HEADER {
            bail!("invalid Local File Header for {}", entry.name);
        }
        let lfh_name_len = u64::from(read_u16_le(&lfh, 26)?);
        let lfh_extra_len = u64::from(read_u16_le(&lfh, 28)?);
        let data_off = entry.local_header_offset + 30 + lfh_name_len + lfh_extra_len;
        reader.seek(SeekFrom::Start(data_off))?;

        let mut raw = vec![0u8; entry.compressed_size as usize];
        reader.read_exact(&mut raw)?;

        let decoded = match entry.method {
            METHOD_STORE => {
                ensure!(
                    raw.len() as u64 == entry.uncompressed_size,
                    "Stored entry size mismatch for {}",
                    entry.name
                );
                raw
            }
            METHOD_DEFLATE => {
                inflate_raw_deflate(&raw, entry.uncompressed_size as usize)
                    .with_context(|| format!("inflating {}", entry.name))?
                    .0
            }
            other => bail!(
                "unsupported ZIP compression method {other} for {}",
                entry.name
            ),
        };

        let actual_crc = zlib_rs::crc32::crc32(0, &decoded);
        ensure!(
            actual_crc == entry.crc32,
            "CRC-32 mismatch for {} (expected {:08x}, got {:08x})",
            entry.name,
            entry.crc32,
            actual_crc
        );
        results.push((wanted.to_owned(), decoded));
    }

    Ok(results)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn build_test_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();

        for &(name, data, deflate) in entries {
            let local_offset = out.len() as u32;
            let crc = zlib_rs::crc32::crc32(0, data);
            let (method, payload) = if deflate {
                let mut buf = vec![0u8; zlib_rs::compress_bound(data.len()).max(64)];
                let mut cfg = zlib_rs::DeflateConfig::new(6);
                cfg.window_bits = -15; // Raw deflate (RFC 1951)
                let (slice, rc) = zlib_rs::compress_slice(&mut buf, data, cfg);
                assert_eq!(rc, zlib_rs::ReturnCode::Ok);
                (METHOD_DEFLATE, slice.to_vec())
            } else {
                (METHOD_STORE, data.to_vec())
            };
            let name_bytes = name.as_bytes();

            // Local file header
            out.extend_from_slice(&SIG_LOCAL_HEADER.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(&payload);

            // Central directory header
            central.extend_from_slice(&SIG_CENTRAL_DIR.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&method.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&local_offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }

        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        out.extend_from_slice(&central);

        // EOCD
        let count = entries.len() as u16;
        out.extend_from_slice(&SIG_EOCD.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn extracts_stored_and_deflated_entries_with_crc_verification() {
        let dir = std::env::temp_dir().join("pegasus_launcher_zip_ok");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let zip_path = dir.join("test.zip");
        let repeated = "PegasusVI Obsidian & Gold Launcher! ".repeat(200);
        let zip_bytes = build_test_zip(&[
            ("PegasusVI-v2.5.0/bin/hello.txt", b"stored payload", false),
            (
                "PegasusVI-v2.5.0/shaders/test.hlsl",
                repeated.as_bytes(),
                true,
            ),
        ]);
        fs::write(&zip_path, zip_bytes).unwrap();

        let out_dir = dir.join("out");
        let cancel = AtomicBool::new(false);
        let mut progress_calls = 0usize;
        let report = extract_zip_safe(&zip_path, &out_dir, true, &cancel, |_, _, _| {
            progress_calls += 1;
        })
        .unwrap();

        assert_eq!(report.files_extracted, 2);
        assert_eq!(progress_calls, 2);
        assert_eq!(
            fs::read_to_string(out_dir.join("bin/hello.txt")).unwrap(),
            "stored payload"
        );
        assert_eq!(
            fs::read_to_string(out_dir.join("shaders/test.hlsl")).unwrap(),
            repeated
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_zip_slip_and_reserved_paths() {
        assert!(validate_zip_rel_path("../evil.dll").is_err());
        assert!(validate_zip_rel_path("bin/../../Windows/evil.dll").is_err());
        assert!(validate_zip_rel_path("/etc/passwd").is_err());
        assert!(validate_zip_rel_path("C:/Windows/System32/bad.dll").is_err());
        assert!(validate_zip_rel_path("bin/CON.txt").is_err());
        assert!(validate_zip_rel_path("bin/pegasus.exe").is_ok());

        let dir = std::env::temp_dir().join("pegasus_launcher_zip_slip");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("slip.zip");
        let bytes = build_test_zip(&[("../escaped.txt", b"nope", false)]);
        fs::write(&zip_path, bytes).unwrap();

        let cancel = AtomicBool::new(false);
        let res = extract_zip_safe(&zip_path, &dir.join("dest"), false, &cancel, |_, _, _| {});
        assert!(res.is_err());
        assert!(!dir.join("escaped.txt").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
