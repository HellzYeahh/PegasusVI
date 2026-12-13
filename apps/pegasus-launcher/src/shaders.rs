//! Tab 3: Smart Commit-Aware Offline Shader Pre-Warmer & Cache Inspector.

use std::fs;
use std::io::{BufRead, BufReader};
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
const MANIFEST_MAGIC: &[u8; 8] = b"PEGMAN01";
const MANIFEST_HEADER_LEN: usize = 40;
const MANIFEST_ENTRY_BYTES: usize = 32;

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

/// Inspects the warm-manifest header and cache directory size (safe to run on a worker thread).
pub fn inspect_shader_cache(runtime_root: &Path) -> ShaderCacheStats {
    let cache_dir = runtime_root.join("cache");
    let manifest_path = warm_manifest_path(runtime_root);
    let exe_mtime = fs::metadata(pegasus_exe_path(runtime_root))
        .ok()
        .and_then(|m| m.modified().ok());

    let mut manifest_entries = 0u64;
    let mut manifest_mtime: Option<SystemTime> = None;
    let mut valid_magic = false;

    if let Ok(meta) = fs::metadata(&manifest_path) {
        manifest_mtime = meta.modified().ok();
        let len = meta.len() as usize;
        if len >= MANIFEST_HEADER_LEN {
            if let Ok(mut f) = fs::File::open(&manifest_path) {
                use std::io::Read;
                let mut hdr = [0u8; 8];
                if f.read_exact(&mut hdr).is_ok() && &hdr == MANIFEST_MAGIC {
                    valid_magic = true;
                    manifest_entries = ((len - MANIFEST_HEADER_LEN) / MANIFEST_ENTRY_BYTES) as u64;
                }
            }
        }
    }

    let mut total_bytes = 0u64;
    let mut file_count = 0u64;
    if cache_dir.is_dir() {
        for entry in WalkDir::new(&cache_dir).into_iter().flatten() {
            if entry.file_type().is_file() {
                file_count += 1;
                if let Ok(meta) = entry.metadata() {
                    total_bytes += meta.len();
                }
            }
        }
    }

    let freshness = if !valid_magic || manifest_entries == 0 {
        CacheFreshness::ColdMissing
    } else if let (Some(m_ts), Some(e_ts)) = (manifest_mtime, exe_mtime) {
        if m_ts < e_ts {
            CacheFreshness::StaleExeNewer
        } else {
            CacheFreshness::WarmAndFresh
        }
    } else {
        CacheFreshness::WarmAndFresh
    };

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

/// Clears `cache\pipelines` and `cache\shaders` cleanly.
pub fn clear_shader_cache(runtime_root: &Path) -> Result<u64> {
    let mut removed_bytes = 0u64;
    for sub in ["pipelines", "shaders"] {
        let target = runtime_root.join("cache").join(sub);
        if target.is_dir() {
            for ent in WalkDir::new(&target).into_iter().flatten() {
                if ent.file_type().is_file() {
                    removed_bytes += ent.metadata().map(|m| m.len()).unwrap_or(0);
                }
            }
            fs::remove_dir_all(&target)
                .with_context(|| format!("removing {}", target.display()))?;
        }
    }
    Ok(removed_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
