//! Shader preparation, cache inspection and the opt-in legacy warm-up.

pub mod prepare;

use std::fs;
use std::io::{BufRead, BufReader};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, bail};
use walkdir::WalkDir;

use crate::runtime::{LauncherConfig, format_timestamp_display, pegasus_exe_path};
use crate::settings_io::ConsoleProfile;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
pub(crate) const CACHE_LOCK: &str = ".pegasus-cache.lock";
const MANIFEST_MAGIC_V1: &[u8; 8] = b"PEGMAN01";
const MANIFEST_MAGIC_V2: &[u8; 8] = b"PEGMAN02";
const MANIFEST_HEADER_LEN_V1: usize = 40;
const MANIFEST_HEADER_LEN_V2: usize = 72;
const MANIFEST_ENTRY_BYTES: usize = 32;
const SHADER_ABI_PREFIX: &str = "PEGASUS_SHADER_ABI_V1:";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheFreshness {
    WarmAndFresh,
    StaleExeNewer,
    ColdMissing,
}

impl CacheFreshness {
    pub fn label(self) -> &'static str {
        match self {
            Self::WarmAndFresh => "WARM & FRESH",
            Self::StaleExeNewer => "STALE (RE-WARM RECOMMENDED)",
            Self::ColdMissing => "COLD / NOT WARMED",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShaderCacheStats {
    pub freshness: CacheFreshness,
    pub manifest_entries: u64,
    pub manifest_updated: Option<String>,
    pub cache_total_bytes: u64,
    pub cache_file_count: u64,
    pub cache_dir: PathBuf,
}

impl Default for ShaderCacheStats {
    fn default() -> Self {
        Self {
            freshness: CacheFreshness::ColdMissing,
            manifest_entries: 0,
            manifest_updated: None,
            cache_total_bytes: 0,
            cache_file_count: 0,
            cache_dir: PathBuf::new(),
        }
    }
}

pub fn warm_manifest_path(runtime_root: &Path) -> PathBuf {
    runtime_root
        .join("cache")
        .join("pipelines")
        .join("blobs")
        .join("warm-manifest-pegasus-v1.bin")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedManifestHeader {
    entries: u64,
    static_shader_abi: Option<[u8; 32]>,
}

fn parse_manifest_header(raw: &[u8]) -> Option<ParsedManifestHeader> {
    if raw.len() >= MANIFEST_HEADER_LEN_V2 && &raw[..8] == MANIFEST_MAGIC_V2 {
        let mut abi = [0u8; 32];
        abi.copy_from_slice(&raw[40..72]);
        let entries = ((raw.len() - MANIFEST_HEADER_LEN_V2) / MANIFEST_ENTRY_BYTES) as u64;
        return Some(ParsedManifestHeader {
            entries,
            static_shader_abi: Some(abi),
        });
    }
    if raw.len() >= MANIFEST_HEADER_LEN_V1 && &raw[..8] == MANIFEST_MAGIC_V1 {
        let entries = ((raw.len() - MANIFEST_HEADER_LEN_V1) / MANIFEST_ENTRY_BYTES) as u64;
        return Some(ParsedManifestHeader {
            entries,
            static_shader_abi: None,
        });
    }
    None
}

fn parse_shader_abi_output(stdout: &str) -> Option<[u8; 32]> {
    for line in stdout.lines() {
        let Some(hex) = line.trim().strip_prefix(SHADER_ABI_PREFIX) else {
            continue;
        };
        let bytes = hex.trim().as_bytes();
        if bytes.len() != 64 {
            continue;
        }
        let hex_val = |b: u8| -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                b'A'..=b'F' => Some(b - b'A' + 10),
                _ => None,
            }
        };
        let mut out = [0u8; 32];
        let mut ok = true;
        for (dst, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            if let (Some(hi), Some(lo)) = (hex_val(pair[0]), hex_val(pair[1])) {
                *dst = (hi << 4) | lo;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(out);
        }
    }
    None
}

fn query_exe_shader_abi(exe_path: &Path) -> Option<[u8; 32]> {
    if !exe_path.is_file() {
        return None;
    }
    let output = Command::new(exe_path)
        .arg("shader-abi")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_shader_abi_output(&text)
}

fn evaluate_cache_freshness(
    parsed: Option<ParsedManifestHeader>,
    exe_abi: Option<[u8; 32]>,
    manifest_mtime: Option<SystemTime>,
    exe_mtime: Option<SystemTime>,
) -> CacheFreshness {
    let Some(hdr) = parsed.filter(|h| h.entries > 0) else {
        return CacheFreshness::ColdMissing;
    };
    if let (Some(m_abi), Some(e_abi)) = (hdr.static_shader_abi, exe_abi) {
        return if m_abi == e_abi {
            CacheFreshness::WarmAndFresh
        } else {
            CacheFreshness::StaleExeNewer
        };
    }
    if let (Some(m_ts), Some(e_ts)) = (manifest_mtime, exe_mtime) {
        if m_ts < e_ts {
            return CacheFreshness::StaleExeNewer;
        }
    }
    CacheFreshness::WarmAndFresh
}

/// Inspects the warm-manifest header and cache directory size (safe to run on a worker thread).
pub fn inspect_shader_cache(runtime_root: &Path) -> ShaderCacheStats {
    let cache_dir = runtime_root.join("cache");
    let manifest_path = warm_manifest_path(runtime_root);
    let exe_path = pegasus_exe_path(runtime_root);
    let exe_mtime = fs::metadata(&exe_path).ok().and_then(|m| m.modified().ok());

    let mut manifest_mtime: Option<SystemTime> = None;
    let mut parsed_header: Option<ParsedManifestHeader> = None;

    if let Ok(meta) = fs::metadata(&manifest_path) {
        manifest_mtime = meta.modified().ok();
        let len = meta.len() as usize;
        if len >= MANIFEST_HEADER_LEN_V1 {
            if let Ok(mut f) = fs::File::open(&manifest_path) {
                use std::io::Read;
                let mut hdr_buf = [0u8; MANIFEST_HEADER_LEN_V2];
                let to_read = len.min(MANIFEST_HEADER_LEN_V2);
                if f.read_exact(&mut hdr_buf[..to_read]).is_ok() {
                    if let Some(mut hdr) = parse_manifest_header(&hdr_buf[..to_read]) {
                        let hdr_len = if hdr.static_shader_abi.is_some() {
                            MANIFEST_HEADER_LEN_V2
                        } else {
                            MANIFEST_HEADER_LEN_V1
                        };
                        hdr.entries = ((len - hdr_len) / MANIFEST_ENTRY_BYTES) as u64;
                        parsed_header = Some(hdr);
                    }
                }
            }
        }
    }

    let mut total_bytes = 0u64;
    let mut file_count = 0u64;
    if cache_dir.is_dir() {
        for entry in WalkDir::new(&cache_dir).into_iter().flatten() {
            if entry.file_type().is_file() && entry.file_name() != CACHE_LOCK {
                file_count += 1;
                if let Ok(meta) = entry.metadata() {
                    total_bytes += meta.len();
                }
            }
        }
    }

    let exe_abi = if parsed_header.and_then(|h| h.static_shader_abi).is_some() {
        query_exe_shader_abi(&exe_path)
    } else {
        None
    };
    let manifest_entries = parsed_header.map_or(0, |h| h.entries);
    let freshness = evaluate_cache_freshness(parsed_header, exe_abi, manifest_mtime, exe_mtime);

    ShaderCacheStats {
        freshness,
        manifest_entries,
        manifest_updated: manifest_mtime.map(format_timestamp_display),
        cache_total_bytes: total_bytes,
        cache_file_count: file_count,
        cache_dir,
    }
}

#[derive(Debug, Clone, Default)]
pub struct PrewarmProgress {
    pub running: bool,
    pub phase: String,
    pub compiled: u64,
    pub total: u64,
    pub manifest_skipped: u64,
    pub elapsed_secs: f32,
    pub eta_secs: Option<f32>,
    pub completed_ok: Option<bool>,
    pub last_message: String,
}

impl PrewarmProgress {
    pub fn fraction(&self) -> f32 {
        if self.completed_ok == Some(true) {
            return 1.0;
        }
        if self.total == 0 {
            return if self.running { 0.08 } else { 0.0 };
        }
        (self.compiled as f32 / self.total as f32).clamp(0.0, 1.0)
    }
}

/// Parses a single `pegasus.exe` stdout/stderr log line to update live pre-warm progress.
pub fn parse_prewarm_line(line: &str, prog: &mut PrewarmProgress) -> bool {
    let mut changed = false;

    if let Some(q) = extract_kv_u64(line, "queued=") {
        if q > prog.total {
            prog.total = q;
            changed = true;
        }
    }
    if let Some(l) = extract_kv_u64(line, "listed=") {
        if l > prog.total {
            prog.total = l;
            changed = true;
        }
    }
    if let Some(b) = extract_kv_u64(line, "built=") {
        prog.compiled = prog.compiled.max(b);
        if prog.total < prog.compiled {
            prog.total = prog.compiled;
        }
        changed = true;
    }
    if let Some(sk) = extract_kv_u64(line, "manifest_skipped=") {
        prog.manifest_skipped = sk;
        changed = true;
    }
    if line.contains("earlier runs' creations are queued") {
        prog.phase = "Compiling & warming D3D12 pipelines...".to_owned();
        changed = true;
    } else if line.contains("every queued one is built") {
        prog.phase = "Flushing pipeline blobs & warm manifest...".to_owned();
        if prog.total > 0 {
            prog.compiled = prog.total;
        }
        changed = true;
    } else if line.contains("loaded shader replacement catalog") {
        prog.phase = "Loaded shader replacements; queuing catalog...".to_owned();
        changed = true;
    } else if let Some((done, tot)) = parse_slash_progress(line) {
        prog.compiled = prog.compiled.max(done);
        prog.total = prog.total.max(tot);
        changed = true;
    }

    changed
}

fn extract_kv_u64(line: &str, prefix: &str) -> Option<u64> {
    let idx = line.find(prefix)?;
    let rest = &line[idx + prefix.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

fn parse_slash_progress(line: &str) -> Option<(u64, u64)> {
    // Matches forms like `12400 / 58003` or `12400/58003` when pipeline progress is printed.
    if !line.to_ascii_lowercase().contains("pipeline") {
        return None;
    }
    let slash = line.find('/')?;
    let left_str: String = line[..slash]
        .trim_end()
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let right_str: String = line[slash + 1..]
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let done = left_str.parse::<u64>().ok()?;
    let tot = right_str.parse::<u64>().ok()?;
    (tot > 0 && done <= tot).then_some((done, tot))
}

/// Runs `pegasus.exe` silently with `PEGASUS_PRELOAD=1` and `PEGASUS_HIDDEN_WINDOW=1`,
/// streaming progress callbacks until completion or cancellation.
pub fn run_offline_prewarm<F>(
    runtime_root: &Path,
    cfg: &LauncherConfig,
    console: ConsoleProfile,
    cancel: Arc<AtomicBool>,
    mut on_update: F,
) -> Result<PrewarmProgress>
where
    F: FnMut(&PrewarmProgress),
{
    let exe = pegasus_exe_path(runtime_root);
    if !exe.is_file() {
        bail!("pegasus.exe not found at {}", exe.display());
    }
    let title_exe = cfg
        .title_exe()
        .context("Locate game_scarlett_master.exe before pre-warming shaders")?;
    let game_dir = title_exe.parent().unwrap_or(runtime_root);
    let bin_dir = exe.parent().unwrap_or(runtime_root);

    let cache_dir = runtime_root.join("cache");
    let data_dir = runtime_root.join("data");
    fs::create_dir_all(&cache_dir)?;
    fs::create_dir_all(&data_dir)?;

    let mut prog = PrewarmProgress {
        running: true,
        phase: "Starting silent offline pre-warmer...".to_owned(),
        last_message: "Spawning pegasus.exe (PEGASUS_PRELOAD=1, hidden)".to_owned(),
        ..Default::default()
    };
    on_update(&prog);

    let mut child = Command::new(&exe)
        .current_dir(runtime_root)
        .env("PEGASUS_PRELOAD", "1")
        .env("PEGASUS_HIDDEN_WINDOW", "1")
        .env("PEGASUS_CACHE_DIR", &cache_dir)
        .env("PEGASUS_DATA_DIR", &data_dir)
        .env("PEGASUS_GAME_DIR", game_dir)
        .env("PEGASUS_SHADER_REPLACE", bin_dir.join("shader-replace"))
        .env("PEGASUS_DLSS_PATH", bin_dir.join("dlss"))
        .env("PEGASUS_FSR_PATH", bin_dir.join("fsr"))
        .arg("run")
        .arg(&title_exe)
        .arg("--execute")
        .arg("--console")
        .arg(console.as_ini())
        .arg("--")
        .arg("-skipToIIS")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .with_context(|| format!("spawning pre-warm {}", exe.display()))?;

    let started = Instant::now();
    let stderr = child.stderr.take();
    let stdout = child.stdout.take();

    // Drain stdout on a small helper thread so pipes can never deadlock.
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    if let Some(out) = stdout {
        let tx_out = tx.clone();
        let _ = std::thread::Builder::new()
            .name("prewarm-stdout".into())
            .spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    let _ = tx_out.send(line);
                }
            });
    }
    if let Some(err) = stderr {
        let tx_err = tx.clone();
        let _ = std::thread::Builder::new()
            .name("prewarm-stderr".into())
            .spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    let _ = tx_err.send(line);
                }
            });
    }
    drop(tx);

    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            prog.running = false;
            prog.completed_ok = Some(false);
            prog.phase = "Pre-warm cancelled by user.".to_owned();
            prog.last_message = "Stopped cleanly.".to_owned();
            on_update(&prog);
            return Ok(prog);
        }

        match rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(line) => {
                let updated = parse_prewarm_line(&line, &mut prog);
                prog.elapsed_secs = started.elapsed().as_secs_f32();
                if prog.compiled > 0 && prog.total > prog.compiled {
                    let rate = prog.compiled as f32 / prog.elapsed_secs.max(0.5);
                    prog.eta_secs = Some((prog.total - prog.compiled) as f32 / rate.max(0.1));
                } else {
                    prog.eta_secs = None;
                }
                if updated {
                    prog.last_message = line.chars().take(120).collect();
                    on_update(&prog);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                prog.elapsed_secs = started.elapsed().as_secs_f32();
                on_update(&prog);
                if let Ok(Some(_)) = child.try_wait() {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    let status = child.wait()?;
    prog.running = false;
    prog.elapsed_secs = started.elapsed().as_secs_f32();
    prog.eta_secs = None;
    if status.success() {
        prog.completed_ok = Some(true);
        prog.phase = "Shader cache warm & verified!".to_owned();
        prog.last_message = format!("Completed in {:.1}s", prog.elapsed_secs);
    } else {
        prog.completed_ok = Some(false);
        prog.phase = format!(
            "Pre-warmer exited with code {}",
            status.code().unwrap_or(-1)
        );
        prog.last_message = "Check Crash Doctor tab for details.".to_owned();
    }
    on_update(&prog);
    Ok(prog)
}

/// Probe the runtime's cache lease without creating a marker or touching the cache.
pub fn cache_in_use(runtime_root: &Path) -> bool {
    let path = runtime_root
        .join("cache")
        .join("pipelines")
        .join(CACHE_LOCK);
    match fs::File::options().read(true).share_mode(0).open(path) {
        Ok(_) => false,
        Err(e) => e.kind() != std::io::ErrorKind::NotFound,
    }
}

/// Clears `cache\pipelines` and `cache\shaders` cleanly.
pub fn clear_shader_cache(runtime_root: &Path) -> Result<u64> {
    let cache = runtime_root.join("cache");
    let pipelines = cache.join("pipelines");
    let shaders = cache.join("shaders");
    if !pipelines.try_exists()? && !shaders.try_exists()? {
        return Ok(0);
    }
    // Coordinate with direct CLI sessions and games launched before this
    // window opened. Match the runtime's sharing mode and keep the marker.
    for dir in [&cache, &pipelines, &shaders] {
        if dir.try_exists()? {
            let meta = dir.symlink_metadata()?;
            if crate::runtime::path_is_unsafe_reparse(dir, &meta) {
                bail!("Cannot clear a linked cache.");
            }
        }
    }
    fs::create_dir_all(&pipelines)?;
    let lock = pipelines.join(CACHE_LOCK);
    let _access = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .open(&lock)
        .context("Cache in use or unavailable. Close the game and preparation first.")?;
    let mut removed_bytes = 0u64;
    for target in [pipelines, shaders] {
        if !target.is_dir() {
            continue;
        }
        // Inspect directories before descent so linked trees are never cleared.
        let mut dirs = Vec::new();
        for entry in WalkDir::new(&target).min_depth(1) {
            let entry = entry.context("Could not inspect a cache entry.")?;
            let path = entry.path();
            if path == lock {
                continue;
            }
            let meta = path.symlink_metadata()?;
            if crate::runtime::path_is_unsafe_reparse(path, &meta) {
                bail!("Cannot clear a linked cache entry.");
            }
            if meta.is_file() {
                fs::remove_file(path)?;
                removed_bytes += meta.len();
            } else if meta.is_dir() {
                dirs.push(path.to_owned());
            }
        }
        for dir in dirs.into_iter().rev() {
            fs::remove_dir(dir)?;
        }
    }
    Ok(removed_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_cache_lock_blocks_clear_until_the_owner_exits() {
        let root = std::env::temp_dir().join(format!("prepare-lock-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let cache = root.join("cache");
        let pipelines = cache.join("pipelines");
        let shaders = cache.join("shaders");
        let blobs = pipelines.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir(&shaders).unwrap();
        let marker = pipelines.join(CACHE_LOCK);
        let held = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(3)
            .open(&marker)
            .unwrap();
        let blob = blobs.join("fixture");
        let shader = shaders.join("fixture");
        fs::write(&blob, b"sample").unwrap();
        fs::write(&shader, b"test").unwrap();
        assert!(cache_in_use(&root));
        assert!(clear_shader_cache(&root).is_err());
        assert!(blob.is_file() && shader.is_file());
        drop(held);
        assert!(!cache_in_use(&root));
        assert_eq!(clear_shader_cache(&root).unwrap(), 10);
        assert!(!blobs.exists() && !shader.exists());
        assert!(marker.is_file());
        fs::remove_file(marker).unwrap();
        for dir in [pipelines, shaders, cache, root] {
            fs::remove_dir(dir).unwrap();
        }
    }

    #[test]
    fn parses_real_pegasus_prewarm_log_lines() {
        let mut p = PrewarmProgress {
            running: true,
            ..Default::default()
        };
        assert!(parse_prewarm_line(
            "INFO pegasus_gpu::pipeline::make::progress: listed=58003 queued=58003 quad_variants=42 ms=110 pipelines: earlier runs' creations are queued",
            &mut p
        ));
        assert_eq!(p.total, 58003);
        assert!(parse_prewarm_line(
            "INFO pegasus_gpu::pipeline::make::progress: built=58003 manifest_skipped=57910 pipelines: every queued one is built; the title gets its input",
            &mut p
        ));
        assert_eq!(p.compiled, 58003);
        assert_eq!(p.manifest_skipped, 57910);
        assert!((p.fraction() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn v2_manifest_stays_warm_and_fresh_across_newer_exe_with_matching_shader_abi() {
        let abi = [0x42u8; 32];
        let mut raw = Vec::new();
        raw.extend_from_slice(MANIFEST_MAGIC_V2);
        raw.extend_from_slice(&[0x11u8; 32]);
        raw.extend_from_slice(&abi);
        raw.extend_from_slice(&[0xaa; MANIFEST_ENTRY_BYTES * 3]);

        let parsed = parse_manifest_header(&raw).expect("valid v2 manifest");
        assert_eq!(parsed.entries, 3);
        assert_eq!(parsed.static_shader_abi, Some(abi));

        let older = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(100);
        let newer = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(200);
        // Even though pegasus.exe is newer than the manifest, matching shader ABI is WARM & FRESH.
        assert_eq!(
            evaluate_cache_freshness(Some(parsed), Some(abi), Some(older), Some(newer)),
            CacheFreshness::WarmAndFresh
        );
        // A changed shader ABI flags StaleExeNewer even if manifest mtime is newer.
        let mut changed = abi;
        changed[0] ^= 1;
        assert_eq!(
            evaluate_cache_freshness(Some(parsed), Some(changed), Some(newer), Some(older)),
            CacheFreshness::StaleExeNewer
        );
        // Zero entries or missing manifest is ColdMissing.
        assert_eq!(
            evaluate_cache_freshness(
                Some(ParsedManifestHeader {
                    entries: 0,
                    static_shader_abi: Some(abi)
                }),
                Some(abi),
                Some(newer),
                Some(older)
            ),
            CacheFreshness::ColdMissing
        );
        assert_eq!(
            evaluate_cache_freshness(None, Some(abi), None, Some(newer)),
            CacheFreshness::ColdMissing
        );
    }

    #[test]
    fn parses_pegasus_shader_abi_cli_marker() {
        let hex = "0123456789abcdef".repeat(4);
        let parsed = parse_shader_abi_output(&format!("PEGASUS_SHADER_ABI_V1:{hex}\r\n"))
            .expect("valid shader ABI line");
        assert_eq!(parsed[0], 0x01);
        assert_eq!(parsed[1], 0x23);
        assert_eq!(parsed[31], 0xef);
        assert!(parse_shader_abi_output("PEGASUS_SHADER_ABI_V1:short").is_none());
        assert!(parse_shader_abi_output("unrelated output").is_none());
    }
}
