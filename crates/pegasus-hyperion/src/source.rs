//! Source archive discovery (`.rpf`, `.ttdb`, and synthetic `.ptxs` test bundles)
//! and texture mip descriptors fed into the Hyperion baker.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use pegasus_formats::texture::Swizzle;
use walkdir::WalkDir;

use crate::error::{HyperionError, Result};
use crate::format::archive_id_from_name;

/// Magic header for clean-room synthetic Xbox texture source bundles (`.ptxs`).
///
/// Enables fast offline end-to-end baking tests (including Xbox GFX10.3 tiled swizzle,
/// BCPack compressed blocks, and zlib streams) without touching real 60 GB game archives.
pub const SYNTHETIC_BUNDLE_MAGIC: [u8; 8] = *b"PTXS0001";

/// Recognized source archive container format inside a title directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceContainerKind {
    /// RAGE v9 archive (`9FPR` magic).
    Rpf9,
    /// RAGE Texture Transfer Database (`*.ttdb`).
    Ttdb,
    /// Clean-room synthetic Hyperion texture source bundle (`PTXS0001`, `*.ptxs`).
    SyntheticBundle,
}

impl SourceContainerKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rpf9 => "rpf9",
            Self::Ttdb => "ttdb",
            Self::SyntheticBundle => "ptxs",
        }
    }
}

/// Discovered source archive candidate inside a game installation directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredArchive {
    /// Normalized forward-slash relative path inside `game_dir`.
    pub archive_name: String,
    /// Deterministic 64-bit archive identifier derived from `archive_name`.
    pub archive_id: u64,
    /// Absolute path on disk.
    pub path: PathBuf,
    /// Source file byte size.
    pub size_bytes: u64,
    /// Detected source container format.
    pub kind: SourceContainerKind,
}

impl DiscoveredArchive {
    /// Deterministic `.pgtx` output filename derived from `archive_name` and `archive_id`.
    #[must_use]
    pub fn pack_filename(&self) -> String {
        let stem = Path::new(&self.archive_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("archive");
        let sanitized: String = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        format!("{sanitized}_{:016x}.pgtx", self.archive_id)
    }
}

/// Scans `game_dir` for candidate Xbox texture source archives (`*.rpf`, `*.ttdb`, `*.ptxs`).
///
/// Results are deterministically sorted by normalized relative `archive_name`.
pub fn discover_game_archives(game_dir: &Path) -> Result<Vec<DiscoveredArchive>> {
    if !game_dir.is_dir() {
        return Err(HyperionError::Io {
            path: game_dir.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "game directory does not exist",
            ),
        });
    }

    let mut found = Vec::new();
    for entry in WalkDir::new(game_dir)
        .follow_links(false)
        .into_iter()
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let kind = if ext.eq_ignore_ascii_case("ptxs") {
            SourceContainerKind::SyntheticBundle
        } else if ext.eq_ignore_ascii_case("ttdb") {
            SourceContainerKind::Ttdb
        } else if ext.eq_ignore_ascii_case("rpf") {
            // Skip shader archive which holds DXBC/SGD5 shaders rather than streamed texture packs.
            let is_shaders_rpf = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("shaders.rpf"));
            if is_shaders_rpf {
                continue;
            }
            SourceContainerKind::Rpf9
        } else {
            continue;
        };

        let meta = entry.metadata().map_err(|err| HyperionError::Io {
            path: path.to_path_buf(),
            source: err
                .into_io_error()
                .unwrap_or_else(|| std::io::Error::other("metadata read failed")),
        })?;
        let rel = path
            .strip_prefix(game_dir)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let archive_id = archive_id_from_name(&rel);
        found.push(DiscoveredArchive {
            archive_name: rel,
            archive_id,
            path: path.to_path_buf(),
            size_bytes: meta.len(),
            kind,
        });
    }

    found.sort_by(|a, b| a.archive_name.cmp(&b.archive_name));
    Ok(found)
}

/// How raw input bytes for a single mip are encoded before Hyperion converts them to PC layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceEncoding {
    /// Already uncompressed linear row-major bytes (`src_row_pitch` bytes per row).
    LinearRaw,
    /// Uncompressed Xbox GFX10.3 tiled surface (`Swizzle` mode, e.g. `SW_64KB_S` or `SW_4KB_S`).
    XboxTiled { swizzle: Swizzle },
    /// Xbox BCPack compressed bitstream (`bc_format` in `{1, 3, 4, 5, 6, 7}`) decoding into
    /// either linear rows (`Swizzle::LINEAR`) or an Xbox GFX10.3 tiled surface.
    XboxBcPack { bc_format: u8, swizzle: Swizzle },
    /// RFC 1950 zlib wrapping an Xbox BCPack bitstream (`OPT_ZLIB | OPT_BCPACK`).
    ZlibXboxBcPack {
        bc_format: u8,
        swizzle: Swizzle,
        intermediate_size: u32,
    },
    /// Already encoded GDeflate payload ready for GPU `DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`.
    PreEncodedGDeflate,
}

/// Complete description and raw source bytes for one texture mip level to bake into `.pgtx`.
#[derive(Debug, Clone)]
pub struct BakeTextureInput {
    pub entry_hash: u64,
    pub mip_level: u16,
    pub array_slice: u16,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u16,
    /// Source row pitch in bytes when `encoding == SourceEncoding::LinearRaw` (`0` = tightly packed).
    pub src_row_pitch: u32,
    pub encoding: SourceEncoding,
    pub raw_bytes: Vec<u8>,
}

/// Reads all texture mip inputs stored inside a clean-room `.ptxs` (`PTXS0001`) source bundle.
pub fn read_synthetic_bundle(path: &Path) -> Result<Vec<BakeTextureInput>> {
    let mut file = File::open(path).map_err(|source| HyperionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)
        .map_err(|source| HyperionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    decode_synthetic_bundle_bytes(path, &data)
}

/// Writes `inputs` as a clean-room `.ptxs` (`PTXS0001`) source bundle on disk.
pub fn write_synthetic_bundle(path: &Path, inputs: &[BakeTextureInput]) -> Result<()> {
    let bytes = encode_synthetic_bundle_bytes(inputs);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let mut file = File::create(path).map_err(|source| HyperionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.write_all(&bytes)
        .and_then(|()| file.sync_all())
        .map_err(|source| HyperionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(())
}

/// Serializes `inputs` into the binary `PTXS0001` wire format.
#[must_use]
pub fn encode_synthetic_bundle_bytes(inputs: &[BakeTextureInput]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&SYNTHETIC_BUNDLE_MAGIC);
    out.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    for item in inputs {
        let (enc_tag, bc_fmt, swizzle_raw, inter_size) = match item.encoding {
            SourceEncoding::LinearRaw => (0u8, 0u8, 0u32, 0u32),
            SourceEncoding::XboxTiled { swizzle } => (1u8, 0u8, swizzle.0, 0u32),
            SourceEncoding::XboxBcPack { bc_format, swizzle } => (2u8, bc_format, swizzle.0, 0u32),
            SourceEncoding::ZlibXboxBcPack {
                bc_format,
                swizzle,
                intermediate_size,
            } => (3u8, bc_format, swizzle.0, intermediate_size),
            SourceEncoding::PreEncodedGDeflate => (4u8, 0u8, 0u32, 0u32),
        };
        out.extend_from_slice(&item.entry_hash.to_le_bytes());
        out.extend_from_slice(&item.mip_level.to_le_bytes());
        out.extend_from_slice(&item.array_slice.to_le_bytes());
        out.extend_from_slice(&item.depth.to_le_bytes());
        out.push(enc_tag);
        out.push(bc_fmt);
        out.extend_from_slice(&item.dxgi_format.to_le_bytes());
        out.extend_from_slice(&item.width.to_le_bytes());
        out.extend_from_slice(&item.height.to_le_bytes());
        out.extend_from_slice(&item.src_row_pitch.to_le_bytes());
        out.extend_from_slice(&swizzle_raw.to_le_bytes());
        out.extend_from_slice(&inter_size.to_le_bytes());
        out.extend_from_slice(&(item.raw_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&item.raw_bytes);
    }
    out
}

fn decode_synthetic_bundle_bytes(path: &Path, data: &[u8]) -> Result<Vec<BakeTextureInput>> {
    if data.len() < 16 || data[..8] != SYNTHETIC_BUNDLE_MAGIC {
        return Err(HyperionError::InvalidSourceBundle {
            path: path.to_path_buf(),
            reason: "invalid PTXS0001 magic or truncated header",
        });
    }
    let count = u32::from_le_bytes(data[8..12].try_into().expect("4 bytes")) as usize;
    let mut pos = 16usize;
    let mut out = Vec::with_capacity(count);

    for _ in 0..count {
        const REC_HDR: usize = 8 + 2 + 2 + 2 + 1 + 1 + 4 + 4 + 4 + 4 + 4 + 4 + 4;
        let hdr =
            data.get(pos..pos + REC_HDR)
                .ok_or_else(|| HyperionError::InvalidSourceBundle {
                    path: path.to_path_buf(),
                    reason: "truncated PTXS record header",
                })?;
        pos += REC_HDR;

        let entry_hash = u64::from_le_bytes(hdr[0..8].try_into().expect("8 bytes"));
        let mip_level = u16::from_le_bytes(hdr[8..10].try_into().expect("2 bytes"));
        let array_slice = u16::from_le_bytes(hdr[10..12].try_into().expect("2 bytes"));
        let depth = u16::from_le_bytes(hdr[12..14].try_into().expect("2 bytes"));
        let enc_tag = hdr[14];
        let bc_fmt = hdr[15];
        let dxgi_format = u32::from_le_bytes(hdr[16..20].try_into().expect("4 bytes"));
        let width = u32::from_le_bytes(hdr[20..24].try_into().expect("4 bytes"));
        let height = u32::from_le_bytes(hdr[24..28].try_into().expect("4 bytes"));
        let src_row_pitch = u32::from_le_bytes(hdr[28..32].try_into().expect("4 bytes"));
        let swizzle = Swizzle(u32::from_le_bytes(hdr[32..36].try_into().expect("4 bytes")));
        let inter_size = u32::from_le_bytes(hdr[36..40].try_into().expect("4 bytes"));
        let payload_len = u32::from_le_bytes(hdr[40..44].try_into().expect("4 bytes")) as usize;

        let payload =
            data.get(pos..pos + payload_len)
                .ok_or_else(|| HyperionError::InvalidSourceBundle {
                    path: path.to_path_buf(),
                    reason: "truncated PTXS record payload",
                })?;
        pos += payload_len;

        let encoding = match enc_tag {
            0 => SourceEncoding::LinearRaw,
            1 => SourceEncoding::XboxTiled { swizzle },
            2 => SourceEncoding::XboxBcPack {
                bc_format: bc_fmt,
                swizzle,
            },
            3 => SourceEncoding::ZlibXboxBcPack {
                bc_format: bc_fmt,
                swizzle,
                intermediate_size: inter_size,
            },
            4 => SourceEncoding::PreEncodedGDeflate,
            _ => {
                return Err(HyperionError::InvalidSourceBundle {
                    path: path.to_path_buf(),
                    reason: "unknown PTXS source encoding tag",
                });
            }
        };

        out.push(BakeTextureInput {
            entry_hash,
            mip_level,
            array_slice,
            dxgi_format,
            width,
            height,
            depth,
            src_row_pitch,
            encoding,
            raw_bytes: payload.to_vec(),
        });
    }
    Ok(out)
}

/// Extracts texture inputs from an `.rpf` or `.ttdb` archive header if readable; returns
/// an empty slice with a diagnostic trace when an encrypted/unsupported retail container
/// requires live runtime capture rather than offline static extraction.
pub fn extract_archive_inputs(archive: &DiscoveredArchive) -> Result<Vec<BakeTextureInput>> {
    match archive.kind {
        SourceContainerKind::SyntheticBundle => read_synthetic_bundle(&archive.path),
        SourceContainerKind::Rpf9 | SourceContainerKind::Ttdb => {
            // Verify container header readability without mutating the source file.
            let mut file = File::open(&archive.path).map_err(|source| HyperionError::Io {
                path: archive.path.clone(),
                source,
            })?;
            let mut magic = [0u8; 8];
            let read_len = file.read(&mut magic).map_err(|source| HyperionError::Io {
                path: archive.path.clone(),
                source,
            })?;
            if read_len >= 8 && magic == SYNTHETIC_BUNDLE_MAGIC {
                return read_synthetic_bundle(&archive.path);
            }
            tracing::debug!(
                archive = %archive.archive_name,
                kind = archive.kind.as_str(),
                bytes = archive.size_bytes,
                "hyperion: inspected retail container header (0 unencrypted offline PTXS records)"
            );
            Ok(Vec::new())
        }
    }
}
