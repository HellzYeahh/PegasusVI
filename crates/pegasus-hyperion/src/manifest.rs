//! Resumable `hyperion-packs.json` manifest with zero external serialization dependencies
//! and crash-safe atomic temp-file replacement.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{HyperionError, Result};
use crate::format::PgtxCodec;

/// Canonical manifest filename stored inside the Hyperion packs output directory.
pub const MANIFEST_FILENAME: &str = "hyperion-packs.json";

/// Schema version written into `hyperion-packs.json`.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Lifecycle status of one source archive tracked inside [`HyperionManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveBakeStatus {
    Pending,
    InProgress,
    Complete,
    Failed,
}

impl ArchiveBakeStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Complete => "complete",
            Self::Failed => "failed",
        }
    }

    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw {
            "pending" => Some(Self::Pending),
            "in_progress" => Some(Self::InProgress),
            "complete" => Some(Self::Complete),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// Manifest state recorded for one source archive and its baked `.pgtx` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveManifestEntry {
    pub archive_name: String,
    pub archive_id: u64,
    pub source_size_bytes: u64,
    pub source_blake3_hex: String,
    pub pack_file: String,
    pub pack_size_bytes: u64,
    pub entry_count: u32,
    pub codec: PgtxCodec,
    pub status: ArchiveBakeStatus,
}

/// Top-level `hyperion-packs.json` pause/resume and validation manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HyperionManifest {
    pub schema_version: u32,
    pub game_dir: String,
    pub packs_dir: String,
    pub updated_unix_secs: u64,
    pub archives: Vec<ArchiveManifestEntry>,
}

impl HyperionManifest {
    /// Creates an empty manifest targeting `game_dir` -> `packs_dir`.
    #[must_use]
    pub fn new(game_dir: &Path, packs_dir: &Path) -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            game_dir: game_dir.to_string_lossy().into_owned(),
            packs_dir: packs_dir.to_string_lossy().into_owned(),
            updated_unix_secs: now_unix_secs(),
            archives: Vec::new(),
        }
    }

    /// Returns the manifest entry matching `archive_name` (case-insensitive normalized path).
    #[must_use]
    pub fn find_archive(&self, archive_name: &str) -> Option<&ArchiveManifestEntry> {
        self.archives
            .iter()
            .find(|e| e.archive_name.eq_ignore_ascii_case(archive_name))
    }

    /// Inserts or replaces an archive entry and refreshes `updated_unix_secs`.
    pub fn upsert_archive(&mut self, entry: ArchiveManifestEntry) {
        self.updated_unix_secs = now_unix_secs();
        if let Some(slot) = self
            .archives
            .iter_mut()
            .find(|e| e.archive_name.eq_ignore_ascii_case(&entry.archive_name))
        {
            *slot = entry;
        } else {
            self.archives.push(entry);
            self.archives
                .sort_by(|a, b| a.archive_name.cmp(&b.archive_name));
        }
    }

    /// Loads `hyperion-packs.json` from `packs_dir`, returning `Ok(None)` if absent.
    pub fn load_optional(packs_dir: &Path) -> Result<Option<Self>> {
        let path = packs_dir.join(MANIFEST_FILENAME);
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path).map_err(|source| HyperionError::Io { path, source })?;
        Self::from_json_str(&raw).map(Some)
    }

    /// Atomically persists this manifest to `<packs_dir>/hyperion-packs.json`.
    pub fn save_atomic(&mut self, packs_dir: &Path) -> Result<PathBuf> {
        self.updated_unix_secs = now_unix_secs();
        fs::create_dir_all(packs_dir).map_err(|source| HyperionError::Io {
            path: packs_dir.to_path_buf(),
            source,
        })?;
        let final_path = packs_dir.join(MANIFEST_FILENAME);
        let serialized = self.to_json_string();
        atomic_write_bytes(&final_path, serialized.as_bytes())?;
        Ok(final_path)
    }

    /// Formats this manifest as clean, deterministic UTF-8 JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(256 + self.archives.len() * 220);
        out.push_str("{\n");
        out.push_str(&format!(
            "  \"schema_version\": {},\n",
            self.schema_version
        ));
        out.push_str("  \"game_dir\": ");
        push_json_string(&mut out, &self.game_dir);
        out.push_str(",\n");
        out.push_str("  \"packs_dir\": ");
        push_json_string(&mut out, &self.packs_dir);
        out.push_str(",\n");
        out.push_str(&format!(
            "  \"updated_unix_secs\": {},\n",
            self.updated_unix_secs
        ));
        out.push_str("  \"archives\": [");
        for (idx, item) in self.archives.iter().enumerate() {
            if idx == 0 {
                out.push('\n');
            } else {
                out.push_str(",\n");
            }
            out.push_str("    {\n");
            out.push_str("      \"archive_name\": ");
            push_json_string(&mut out, &item.archive_name);
            out.push_str(",\n");
            out.push_str(&format!("      \"archive_id\": {},\n", item.archive_id));
            out.push_str(&format!(
                "      \"source_size_bytes\": {},\n",
                item.source_size_bytes
            ));
            out.push_str("      \"source_blake3\": ");
            push_json_string(&mut out, &item.source_blake3_hex);
            out.push_str(",\n");
            out.push_str("      \"pack_file\": ");
            push_json_string(&mut out, &item.pack_file);
            out.push_str(",\n");
            out.push_str(&format!(
                "      \"pack_size_bytes\": {},\n",
                item.pack_size_bytes
            ));
            out.push_str(&format!("      \"entry_count\": {},\n", item.entry_count));
            out.push_str("      \"codec\": ");
            push_json_string(&mut out, item.codec.as_str());
            out.push_str(",\n");
            out.push_str("      \"status\": ");
            push_json_string(&mut out, item.status.as_str());
            out.push_str("\n    }");
        }
        if !self.archives.is_empty() {
            out.push('\n');
            out.push_str("  ");
        }
        out.push_str("]\n}\n");
        out
    }

    /// Parses a manifest from a JSON string.
    pub fn from_json_str(input: &str) -> Result<Self> {
        let root = parse_json(input)?;
        let schema_version = root.req_u64("schema_version")? as u32;
        if schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(HyperionError::InvalidManifest {
                reason: format!("unsupported schema_version {schema_version}"),
            });
        }
        let game_dir = root.req_str("game_dir")?.to_owned();
        let packs_dir = root.req_str("packs_dir")?.to_owned();
        let updated_unix_secs = root.req_u64("updated_unix_secs")?;
        let raw_archives = root.req_array("archives")?;

        let mut archives = Vec::with_capacity(raw_archives.len());
        for elem in raw_archives {
            let archive_name = elem.req_str("archive_name")?.to_owned();
            let archive_id = elem.req_u64("archive_id")?;
            let source_size_bytes = elem.req_u64("source_size_bytes")?;
            let source_blake3_hex = elem.req_str("source_blake3")?.to_owned();
            let pack_file = elem.req_str("pack_file")?.to_owned();
            let pack_size_bytes = elem.req_u64("pack_size_bytes")?;
            let entry_count = elem.req_u64("entry_count")? as u32;
            let codec_str = elem.req_str("codec")?;
            let codec = PgtxCodec::parse_name(codec_str).ok_or_else(|| {
                HyperionError::InvalidManifest {
                    reason: format!("unknown codec '{codec_str}'"),
                }
            })?;
            let status_str = elem.req_str("status")?;
            let status = ArchiveBakeStatus::parse_name(status_str).ok_or_else(|| {
                HyperionError::InvalidManifest {
                    reason: format!("unknown archive status '{status_str}'"),
                }
            })?;
            archives.push(ArchiveManifestEntry {
                archive_name,
                archive_id,
                source_size_bytes,
                source_blake3_hex,
                pack_file,
                pack_size_bytes,
                entry_count,
                codec,
                status,
            });
        }

        Ok(Self {
            schema_version,
            game_dir,
            packs_dir,
            updated_unix_secs,
            archives,
        })
    }
}

/// Computes a streaming 256 KiB chunked BLAKE3 digest of `path` without loading the whole file into RAM.
pub fn hash_file_blake3(path: &Path) -> Result<[u8; 32]> {
    let mut file = File::open(path).map_err(|source| HyperionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 256 << 10];
    loop {
        let n = file.read(&mut buf).map_err(|source| HyperionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Encodes a 32-byte digest into lowercase 64-character hex.
#[must_use]
pub fn hex_encode_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Decodes a 64-character hex digest into 32 bytes.
pub fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    let raw = hex.trim().as_bytes();
    if raw.len() != 64 {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for (dst, pair) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *dst = (val(pair[0])? << 4) | val(pair[1])?;
    }
    Some(out)
}

/// Writes `bytes` to a sibling temp file, flushes to disk with `sync_all`, and atomically
/// publishes it over `target_path`.
pub fn atomic_write_bytes(target_path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("hyperion");
    let tmp_path = parent.join(format!(".{leaf}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(HyperionError::Io {
            path: tmp_path,
            source,
        });
    }

    replace_file_atomic(&tmp_path, target_path)
}

/// Publishes an already-flushed temporary file over `target_path` atomically.
pub fn replace_file_atomic(tmp_path: &Path, target_path: &Path) -> Result<()> {
    match fs::rename(tmp_path, target_path) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            // On Windows `MoveFileEx` via `fs::rename` replaces existing files in modern std,
            // but fall back cleanly if an existing destination blocks overwrite.
            if target_path.exists() {
                let _ = fs::remove_file(target_path);
                if fs::rename(tmp_path, target_path).is_ok() {
                    return Ok(());
                }
            }
            let _ = fs::remove_file(tmp_path);
            Err(HyperionError::Io {
                path: target_path.to_path_buf(),
                source: first_err,
            })
        }
    }
}

/// Appends a JSON-escaped quoted string to `out`.
pub fn push_json_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC 8259 JSON parser for `hyperion-packs.json`
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Int(u64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            Self::Obj(pairs) => pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn req_str(&self, key: &str) -> Result<&str> {
        match self.get(key) {
            Some(Self::Str(s)) => Ok(s.as_str()),
            _ => Err(HyperionError::InvalidManifest {
                reason: format!("missing or non-string field '{key}'"),
            }),
        }
    }

    fn req_u64(&self, key: &str) -> Result<u64> {
        match self.get(key) {
            Some(Self::Int(n)) => Ok(*n),
            _ => Err(HyperionError::InvalidManifest {
                reason: format!("missing or non-integer field '{key}'"),
            }),
        }
    }

    fn req_array(&self, key: &str) -> Result<&[JsonVal]> {
        match self.get(key) {
            Some(Self::Arr(items)) => Ok(items.as_slice()),
            _ => Err(HyperionError::InvalidManifest {
                reason: format!("missing or non-array field '{key}'"),
            }),
        }
    }
}

fn parse_json(input: &str) -> Result<JsonVal> {
    let mut p = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(HyperionError::InvalidManifest {
            reason: format!("trailing content at byte {}", p.pos),
        });
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8> {
        let b = self.peek().ok_or_else(|| HyperionError::InvalidManifest {
            reason: format!("unexpected EOF at byte {}", self.pos),
        })?;
        self.pos += 1;
        Ok(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal> {
        if depth > 32 {
            return Err(HyperionError::InvalidManifest {
                reason: "JSON nesting depth exceeded".into(),
            });
        }
        self.skip_ws();
        match self.peek().ok_or_else(|| HyperionError::InvalidManifest {
            reason: "unexpected EOF while reading value".into(),
        })? {
            b'"' => self.parse_string().map(JsonVal::Str),
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'0'..=b'9' => self.parse_uint().map(JsonVal::Int),
            b't' => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool)
            }
            b'f' => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool)
            }
            b'n' => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            other => Err(HyperionError::InvalidManifest {
                reason: format!("unexpected byte 0x{other:02x} at {}", self.pos),
            }),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(HyperionError::InvalidManifest {
                reason: format!("invalid literal at byte {}", self.pos),
            })
        }
    }

    fn parse_uint(&mut self) -> Result<u64> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            HyperionError::InvalidManifest {
                reason: "invalid UTF-8 integer".into(),
            }
        })?;
        slice
            .parse::<u64>()
            .map_err(|_| HyperionError::InvalidManifest {
                reason: format!("invalid unsigned integer '{slice}'"),
            })
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let mut out = 0u16;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(HyperionError::InvalidManifest {
                        reason: format!("invalid unicode escape at {}", self.pos),
                    });
                }
            };
            out = (out << 4) | d;
        }
        Ok(out)
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.next_byte()? != b'"' {
            return Err(HyperionError::InvalidManifest {
                reason: "expected opening quote".into(),
            });
        }
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => match self.next_byte()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                            HyperionError::InvalidManifest {
                                reason: "invalid unicode code point".into(),
                            }
                        })?;
                        out.push(ch);
                    }
                    _ => {
                        return Err(HyperionError::InvalidManifest {
                            reason: format!("unknown escape at {}", self.pos),
                        });
                    }
                },
                other if other < 0x80 => out.push(other as char),
                first => {
                    // Decode valid multi-byte UTF-8 sequence directly from source slice.
                    let start = self.pos - 1;
                    let width = if (first & 0xE0) == 0xC0 {
                        2
                    } else if (first & 0xF0) == 0xE0 {
                        3
                    } else if (first & 0xF8) == 0xF0 {
                        4
                    } else {
                        return Err(HyperionError::InvalidManifest {
                            reason: "invalid UTF-8 lead byte in string".into(),
                        });
                    };
                    let end = start + width;
                    let raw = self.bytes.get(start..end).ok_or_else(|| {
                        HyperionError::InvalidManifest {
                            reason: "truncated UTF-8 sequence in string".into(),
                        }
                    })?;
                    let s = std::str::from_utf8(raw).map_err(|_| HyperionError::InvalidManifest {
                        reason: "invalid UTF-8 sequence in string".into(),
                    })?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal> {
        self.next_byte()?; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(JsonVal::Arr(items)),
                _ => {
                    return Err(HyperionError::InvalidManifest {
                        reason: format!("expected ',' or ']' in array at {}", self.pos),
                    });
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal> {
        self.next_byte()?; // '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err(HyperionError::InvalidManifest {
                    reason: format!("expected ':' after key '{key}'"),
                });
            }
            let val = self.parse_value(depth)?;
            pairs.push((key, val));
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(JsonVal::Obj(pairs)),
                _ => {
                    return Err(HyperionError::InvalidManifest {
                        reason: format!("expected ',' or '}}' in object at {}", self.pos),
                    });
                }
            }
        }
    }
}
