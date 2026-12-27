//! Clean-room Launcher backend for optional native PC texture packs (`.pgtx`)
//! and Windows DirectStorage streaming readiness.
//!
//! Provides a self-contained status scanner, real disk-space estimator, NDJSON
//! progress parser for `pegasus.exe bake-packs`, and spawn/pause/resume/cancel
//! session handle ready for direct wiring into the Shaders/Storage UI tab.

use std::io::{BufRead, BufReader, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};

use anyhow::{Context, Result, bail};
use pegasus_hyperion::{
    ArchiveBakeStatus, HyperionManifest, PgtxCodec, PgtxPack, discover_game_archives,
};
use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_core::PCWSTR;

use crate::json;
use crate::runtime::pegasus_exe_path;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// User-facing status badge for optional native PC texture packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackBadge {
    /// Zero-bake instant play active (no texture packs generated yet).
    Absent,
    /// Some archives are baked; remaining archives can be resumed anytime.
    Partial,
    /// All discovered archives are baked and verified ready for fast GPU loading.
    Ready,
    /// Source archives changed since packs were baked; refresh recommended.
    Stale,
    /// One or more `.pgtx` packs failed integrity validation and should be rebuilt.
    Corrupt,
}

impl PackBadge {
    /// Compact uppercase badge label for the Launcher status pill.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Absent => "OPTIONAL (INSTANT PLAY)",
            Self::Partial => "PARTIAL (RESUMABLE)",
            Self::Ready => "READY",
            Self::Stale => "REFRESH RECOMMENDED",
            Self::Corrupt => "REBUILD NEEDED",
        }
    }

    /// Concise player-facing helper description.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Absent => {
                "Zero-bake instant play active. Optional texture packs can speed up streaming."
            }
            Self::Partial => {
                "Texture pack build paused or incomplete. Resume anytime to finish remaining files."
            }
            Self::Ready => {
                "Optional PC texture packs are verified and ready for high-speed streaming."
            }
            Self::Stale => {
                "Game files changed since texture packs were built. Run resume to update changed packs."
            }
            Self::Corrupt => {
                "One or more texture pack files failed integrity checks. Run resume to repair them."
            }
        }
    }
}

/// Disk space estimate for optional PC texture pack storage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskSpaceEstimate {
    /// Total bytes of discovered source archives in `game_dir`.
    pub source_bytes: u64,
    /// Conservative estimated additional disk bytes needed to complete baking.
    pub estimated_required_bytes: u64,
    /// Bytes already occupied by existing `.pgtx` files in `packs_dir`.
    pub existing_pack_bytes: u64,
    /// Free bytes available to the current user on the target volume (`None` if unavailable).
    pub available_disk_bytes: Option<u64>,
    /// `true` when available disk space covers `estimated_required_bytes` (with 1 GiB safety margin).
    pub sufficient_space: bool,
}

impl DiskSpaceEstimate {
    /// Formats a byte count cleanly into GiB/MiB/KiB for Launcher display.
    #[must_use]
    pub fn format_bytes(bytes: u64) -> String {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        const MIB: f64 = 1024.0 * 1024.0;
        const KIB: f64 = 1024.0;
        if bytes as f64 >= GIB {
            format!("{:.2} GiB", bytes as f64 / GIB)
        } else if bytes as f64 >= MIB {
            format!("{:.1} MiB", bytes as f64 / MIB)
        } else if bytes as f64 >= KIB {
            format!("{:.1} KiB", bytes as f64 / KIB)
        } else {
            format!("{bytes} B")
        }
    }
}

/// Complete scanned status of optional PC texture packs and DirectStorage DLL availability.
#[derive(Debug, Clone)]
pub struct HyperionPackStatus {
    pub badge: PackBadge,
    pub packs_dir: PathBuf,
    pub dstorage_dll_present: bool,
    pub total_archives: usize,
    pub ready_archives: usize,
    pub partial_or_pending_archives: usize,
    pub corrupt_archives: usize,
    pub total_entries: u64,
    pub disk: DiskSpaceEstimate,
    pub manifest_updated_unix_secs: Option<u64>,
}

/// Default location of optional Hyperion `.pgtx` packs under `runtime_root`.
#[must_use]
pub fn default_packs_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("cache").join("hyperion").join("packs")
}

/// Checks whether `dstorage.dll` is present beside `pegasus.exe` or inside `runtime_root`.
#[must_use]
pub fn detect_dstorage_dll(runtime_root: &Path) -> bool {
    let exe_dir = pegasus_exe_path(runtime_root)
        .parent()
        .map(Path::to_path_buf);
    if exe_dir
        .as_ref()
        .is_some_and(|dir| dir.join("dstorage.dll").is_file())
    {
        return true;
    }
    runtime_root.join("dstorage.dll").is_file()
        || runtime_root.join("bin").join("dstorage.dll").is_file()
}

/// Queries available free bytes on the volume containing `path` (or its nearest existing ancestor).
pub fn query_available_disk_bytes(path: &Path) -> Option<u64> {
    let mut probe = path;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let mut wide: Vec<u16> = probe.as_os_str().encode_wide().collect();
    wide.push(0);
    let mut free_avail = 0u64;
    let mut total_bytes = 0u64;
    let mut total_free = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers are valid stack locals.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            PCWSTR(wide.as_ptr()),
            Some(&mut free_avail),
            Some(&mut total_bytes),
            Some(&mut total_free),
        )
    };
    ok.is_ok().then_some(free_avail)
}

/// Scans `packs_dir` (and optional `game_dir`) to classify optional PC texture pack state
/// cleanly without mutating disk or reading full texture payloads.
#[must_use]
pub fn scan_pack_status(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    packs_dir_override: Option<&Path>,
) -> HyperionPackStatus {
    let packs_dir = packs_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_packs_dir(runtime_root));
    let dstorage_dll_present = detect_dstorage_dll(runtime_root);

    let discovered = game_dir
        .filter(|d| d.is_dir())
        .and_then(|d| discover_game_archives(d).ok())
        .unwrap_or_default();
    let manifest = HyperionManifest::load_optional(&packs_dir).ok().flatten();

    let source_bytes: u64 = discovered.iter().map(|a| a.size_bytes).sum();
    let mut existing_pack_bytes = 0u64;
    let mut ready_archives = 0usize;
    let mut partial_or_pending_archives = 0usize;
    let mut corrupt_archives = 0usize;
    let mut stale_archives = 0usize;
    let mut total_entries = 0u64;

    if !discovered.is_empty() {
        for archive in &discovered {
            let manifest_entry = manifest
                .as_ref()
                .and_then(|m| m.find_archive(&archive.archive_name));
            let pack_name = manifest_entry
                .map(|e| e.pack_file.clone())
                .unwrap_or_else(|| archive.pack_filename());
            let pack_path = packs_dir.join(&pack_name);

            if !pack_path.is_file() {
                partial_or_pending_archives += 1;
                continue;
            }

            match PgtxPack::open(&pack_path) {
                Ok(pack) => {
                    existing_pack_bytes += pack.header().total_file_size;
                    total_entries += u64::from(pack.header().entry_count);

                    let manifest_size_mismatch =
                        manifest_entry.is_some_and(|e| e.source_size_bytes != archive.size_bytes);
                    let manifest_incomplete =
                        manifest_entry.is_some_and(|e| e.status != ArchiveBakeStatus::Complete);

                    if manifest_size_mismatch {
                        stale_archives += 1;
                    } else if manifest_incomplete {
                        partial_or_pending_archives += 1;
                    } else {
                        ready_archives += 1;
                    }
                }
                Err(_) => {
                    corrupt_archives += 1;
                }
            }
        }
    } else if let Some(ref m) = manifest {
        for entry in &m.archives {
            let pack_path = packs_dir.join(&entry.pack_file);
            if !pack_path.is_file() {
                partial_or_pending_archives += 1;
                continue;
            }
            match PgtxPack::open(&pack_path) {
                Ok(pack) => {
                    existing_pack_bytes += pack.header().total_file_size;
                    total_entries += u64::from(pack.header().entry_count);
                    if entry.status == ArchiveBakeStatus::Complete {
                        ready_archives += 1;
                    } else {
                        partial_or_pending_archives += 1;
                    }
                }
                Err(_) => {
                    corrupt_archives += 1;
                }
            }
        }
    }

    let total_archives = if !discovered.is_empty() {
        discovered.len()
    } else {
        manifest.as_ref().map_or(0, |m| m.archives.len())
    };

    let badge = if corrupt_archives > 0 {
        PackBadge::Corrupt
    } else if total_archives == 0 || (ready_archives == 0 && stale_archives == 0) {
        PackBadge::Absent
    } else if stale_archives > 0 {
        PackBadge::Stale
    } else if ready_archives == total_archives && partial_or_pending_archives == 0 {
        PackBadge::Ready
    } else {
        PackBadge::Partial
    };

    // Estimate ~1.15x remaining source size (conservative headroom for uncompressed PC row alignment).
    let remaining_source: u64 = if total_archives > 0 && ready_archives < total_archives {
        source_bytes.saturating_mul((total_archives - ready_archives) as u64)
            / (total_archives as u64)
    } else {
        0
    };
    let estimated_required_bytes = remaining_source.saturating_add(remaining_source / 6);
    let available_disk_bytes = query_available_disk_bytes(&packs_dir);
    let headroom = 1u64 << 30; // 1 GiB safety reserve
    let sufficient_space = available_disk_bytes
        .is_none_or(|avail| avail >= estimated_required_bytes.saturating_add(headroom));

    HyperionPackStatus {
        badge,
        packs_dir,
        dstorage_dll_present,
        total_archives,
        ready_archives,
        partial_or_pending_archives,
        corrupt_archives,
        total_entries,
        disk: DiskSpaceEstimate {
            source_bytes,
            estimated_required_bytes,
            existing_pack_bytes,
            available_disk_bytes,
            sufficient_space,
        },
        manifest_updated_unix_secs: manifest.map(|m| m.updated_unix_secs),
    }
}

/// Structured event category emitted on stdout by `pegasus.exe bake-packs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeEventKind {
    Progress,
    Paused,
    Complete,
    Checked,
    Cancelled,
    Error,
}

/// One parsed NDJSON progress frame from `pegasus.exe bake-packs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BakeProgressFrame {
    pub event: BakeEventKind,
    pub phase: String,
    pub archives_done: u64,
    pub archives_total: u64,
    pub textures_done: u64,
    pub textures_total: u64,
    pub bytes_written: u64,
    pub skipped: u64,
    pub paused: bool,
    pub current_archive: String,
    pub message: String,
    /// Present only on `Checked` frames.
    pub check_ready: Option<bool>,
}

impl BakeProgressFrame {
    /// Progress fraction in `[0.0, 1.0]`, or `None` when total archive count is unknown yet.
    #[must_use]
    pub fn fraction(&self) -> Option<f32> {
        (self.archives_total > 0)
            .then(|| (self.archives_done as f32 / self.archives_total as f32).clamp(0.0, 1.0))
    }

    /// Returns `true` when this frame marks the end of the child bake process.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self.event,
            BakeEventKind::Complete
                | BakeEventKind::Checked
                | BakeEventKind::Cancelled
                | BakeEventKind::Error
        )
    }

    /// Concise user-facing progress status line for the Launcher UI.
    #[must_use]
    pub fn status_line(&self) -> String {
        match self.event {
            BakeEventKind::Complete => format!(
                "Ready · {} packs ({} skipped, {})",
                self.archives_done,
                self.skipped,
                DiskSpaceEstimate::format_bytes(self.bytes_written)
            ),
            BakeEventKind::Checked => {
                if self.check_ready == Some(true) {
                    format!(
                        "Verified · {}/{} packs ready",
                        self.archives_done, self.archives_total
                    )
                } else {
                    format!(
                        "Incomplete · {}/{} packs ready",
                        self.archives_done, self.archives_total
                    )
                }
            }
            BakeEventKind::Cancelled => {
                "Cancelled · Finished packs saved, resume anytime".to_owned()
            }
            BakeEventKind::Error => format!("Texture pack error · {}", self.message),
            BakeEventKind::Paused => format!(
                "Paused · {}/{} packs",
                self.archives_done, self.archives_total
            ),
            BakeEventKind::Progress => {
                if self.archives_total == 0 {
                    "Scanning game archives…".to_owned()
                } else if self.current_archive.is_empty() {
                    format!(
                        "Building packs · {}/{} ({})",
                        self.archives_done,
                        self.archives_total,
                        DiskSpaceEstimate::format_bytes(self.bytes_written)
                    )
                } else {
                    format!(
                        "Building {} · {}/{}",
                        self.current_archive, self.archives_done, self.archives_total
                    )
                }
            }
        }
    }
}

/// Parses one NDJSON line printed by `pegasus.exe bake-packs` using the Launcher's zero-dep JSON parser.
#[must_use]
pub fn parse_progress_line(line: &str) -> Option<BakeProgressFrame> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let val = json::parse(trimmed).ok()?;
    let event = match val.get("event")?.as_str()? {
        "progress" => BakeEventKind::Progress,
        "paused" => BakeEventKind::Paused,
        "complete" => BakeEventKind::Complete,
        "checked" => BakeEventKind::Checked,
        "cancelled" => BakeEventKind::Cancelled,
        "error" => BakeEventKind::Error,
        _ => return None,
    };
    Some(BakeProgressFrame {
        event,
        phase: val.get("phase")?.as_str()?.to_owned(),
        archives_done: val.get("archives_done")?.as_u64()?,
        archives_total: val.get("archives_total")?.as_u64()?,
        textures_done: val.get("textures_done")?.as_u64()?,
        textures_total: val.get("textures_total")?.as_u64()?,
        bytes_written: val.get("bytes_written")?.as_u64()?,
        skipped: val.get("skipped")?.as_u64()?,
        paused: val.get("paused")?.as_bool()?,
        current_archive: val.get("current_archive")?.as_str()?.to_owned(),
        message: val.get("message")?.as_str()?.to_owned(),
        check_ready: val.get("ready").and_then(json::JsonValue::as_bool),
    })
}

/// Cooperative stdin control commands understood by `pegasus.exe bake-packs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeControl {
    Pause,
    Resume,
    Cancel,
}

impl BakeControl {
    #[must_use]
    pub const fn wire_command(self) -> &'static [u8] {
        match self {
            Self::Pause => b"pause\n",
            Self::Resume => b"resume\n",
            Self::Cancel => b"cancel\n",
        }
    }
}

/// Live handle to a background `pegasus.exe bake-packs` child process driven by the Launcher UI.
pub struct BakeSessionHandle {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<BakeProgressFrame>,
    running: Arc<AtomicBool>,
}

impl BakeSessionHandle {
    /// Spawns `pegasus.exe bake-packs` in a hidden window with piped stdin control and NDJSON stdout stream.
    pub fn spawn(
        runtime_root: &Path,
        game_dir: &Path,
        out_dir: &Path,
        codec: PgtxCodec,
        resume: bool,
    ) -> Result<Self> {
        let exe = pegasus_exe_path(runtime_root);
        if !exe.is_file() {
            bail!("pegasus.exe not found at {}", exe.display());
        }
        let mut cmd = Command::new(&exe);
        cmd.arg("bake-packs")
            .arg("--game-dir")
            .arg(game_dir)
            .arg("--out-dir")
            .arg(out_dir)
            .arg("--codec")
            .arg(codec.as_str());
        if resume {
            cmd.arg("--resume");
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to launch {}", exe.display()))?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .context("bake-packs child stdout was not piped")?;

        let (tx, rx) = mpsc::channel();
        let running = Arc::new(AtomicBool::new(true));
        let running_clone = Arc::clone(&running);

        std::thread::Builder::new()
            .name("launcher-hyperion-reader".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(std::result::Result::ok) {
                    if let Some(frame) = parse_progress_line(&line)
                        && tx.send(frame).is_err()
                    {
                        break;
                    }
                }
                running_clone.store(false, Ordering::Release);
            })
            .context("failed to spawn bake progress reader thread")?;

        Ok(Self {
            child,
            stdin,
            rx,
            running,
        })
    }

    /// Sends a cooperative `pause`, `resume`, or `cancel` command to the running baker.
    pub fn send_control(&mut self, control: BakeControl) -> Result<()> {
        let Some(stdin) = self.stdin.as_mut() else {
            bail!("baker control channel closed");
        };
        stdin.write_all(control.wire_command())?;
        stdin.flush()?;
        if control == BakeControl::Cancel {
            self.stdin = None;
        }
        Ok(())
    }

    /// Drains all currently queued progress frames without blocking the UI thread.
    #[must_use]
    pub fn drain_progress(&self) -> Vec<BakeProgressFrame> {
        let mut frames = Vec::new();
        while let Ok(frame) = self.rx.try_recv() {
            frames.push(frame);
        }
        frames
    }

    /// Returns `true` while the stdout progress stream is still open.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Waits for child exit and returns its numeric exit code if available.
    pub fn wait(&mut self) -> Result<Option<i32>> {
        self.stdin = None;
        let status = self.child.wait()?;
        self.running.store(false, Ordering::Release);
        Ok(status.code())
    }
}

impl Drop for BakeSessionHandle {
    fn drop(&mut self) {
        let _ = self.send_control(BakeControl::Cancel);
        let _ = self.child.try_wait();
    }
}

#[cfg(test)]
mod hyperion_launcher_tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_hyperion::{
        BakeConfig, BakeControl as CoreBakeControl, BakeTextureInput, SourceEncoding,
        bake_directory, write_synthetic_bundle,
    };

    use super::*;

    #[test]
    fn pack_status_scanner_classifies_absent_partial_ready_and_corrupt_badges() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-launcher-hyperion-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let runtime_dir = root.join("runtime");
        let game_dir = root.join("game");
        let packs_dir = default_packs_dir(&runtime_dir);
        fs::create_dir_all(&runtime_dir).unwrap();
        fs::create_dir_all(&game_dir).unwrap();

        let mk = |h: u64| BakeTextureInput {
            entry_hash: h,
            mip_level: 0,
            array_slice: 0,
            dxgi_format: 71,
            width: 16,
            height: 16,
            depth: 1,
            src_row_pitch: 0,
            encoding: SourceEncoding::LinearRaw,
            raw_bytes: vec![0x33; 16 * 8],
        };
        write_synthetic_bundle(&game_dir.join("a.ptxs"), &[mk(1)]).unwrap();
        write_synthetic_bundle(&game_dir.join("b.ptxs"), &[mk(2)]).unwrap();

        // 1. Before bake -> Absent (instant play), free disk space queried cleanly.
        let s_absent = scan_pack_status(&runtime_dir, Some(&game_dir), None);
        assert_eq!(s_absent.badge, PackBadge::Absent);
        assert_eq!(s_absent.total_archives, 2);
        assert_eq!(s_absent.ready_archives, 0);
        assert!(!s_absent.dstorage_dll_present);
        assert!(s_absent.disk.available_disk_bytes.is_some());

        // 2. Full bake -> Ready!
        let cfg = BakeConfig {
            game_dir: game_dir.clone(),
            out_dir: packs_dir.clone(),
            codec: PgtxCodec::Uncompressed,
            jobs: 2,
            resume: true,
            align_row_pitch_256: true,
        };
        bake_directory(&cfg, &CoreBakeControl::new(), |_| {}).unwrap();

        let s_ready = scan_pack_status(&runtime_dir, Some(&game_dir), None);
        assert_eq!(s_ready.badge, PackBadge::Ready);
        assert_eq!(s_ready.ready_archives, 2);
        assert_eq!(s_ready.total_entries, 2);

        // 3. Remove one pack -> Partial (Resumable).
        let manifest = HyperionManifest::load_optional(&packs_dir)
            .unwrap()
            .unwrap();
        let pack_b = packs_dir.join(&manifest.find_archive("b.ptxs").unwrap().pack_file);
        fs::remove_file(&pack_b).unwrap();
        let s_partial = scan_pack_status(&runtime_dir, Some(&game_dir), None);
        assert_eq!(s_partial.badge, PackBadge::Partial);
        assert_eq!(s_partial.ready_archives, 1);
        assert_eq!(s_partial.partial_or_pending_archives, 1);

        // 4. Corrupt the remaining pack -> Corrupt.
        let pack_a = packs_dir.join(&manifest.find_archive("a.ptxs").unwrap().pack_file);
        let mut raw = fs::read(&pack_a).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&pack_a, raw).unwrap();
        let s_corrupt = scan_pack_status(&runtime_dir, Some(&game_dir), None);
        assert_eq!(s_corrupt.badge, PackBadge::Corrupt);
        assert_eq!(s_corrupt.corrupt_archives, 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ndjson_progress_parser_handles_all_events_and_rejects_noise() {
        let running = r#"{"event":"progress","phase":"bake","archives_done":2,"archives_total":8,"textures_done":120,"textures_total":120,"bytes_written":1048576,"skipped":1,"paused":false,"current_archive":"city_02.rpf","message":"ok"}"#;
        let f = parse_progress_line(running).expect("parse progress");
        assert_eq!(f.event, BakeEventKind::Progress);
        assert_eq!(f.archives_done, 2);
        assert_eq!(f.archives_total, 8);
        assert_eq!(f.fraction(), Some(0.25));
        assert!(!f.is_terminal());
        assert!(f.status_line().contains("city_02.rpf"));

        let checked = r#"{"event":"checked","phase":"verify","archives_done":8,"archives_total":8,"textures_done":512,"textures_total":512,"bytes_written":8388608,"skipped":0,"paused":false,"ready":true,"missing_or_stale":0,"corrupt":0,"current_archive":"","message":"ok"}"#;
        let c = parse_progress_line(checked).expect("parse checked");
        assert_eq!(c.event, BakeEventKind::Checked);
        assert_eq!(c.check_ready, Some(true));
        assert!(c.is_terminal());

        assert!(parse_progress_line("not json at all").is_none());
        assert!(parse_progress_line("{\"event\":\"unknown\"}").is_none());
        assert_eq!(BakeControl::Pause.wire_command(), b"pause\n");
        assert_eq!(BakeControl::Resume.wire_command(), b"resume\n");
        assert_eq!(BakeControl::Cancel.wire_command(), b"cancel\n");
    }
}
