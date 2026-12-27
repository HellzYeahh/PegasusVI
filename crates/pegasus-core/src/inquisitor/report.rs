//! Background AI-first & human-readable autopsy dossier writer and live HUD status.
//!
//! # Zero-Noise / Lazy-Directory Guarantee
//! - `<captures_dir>\inquisitor_<YYYYMMDD_HHMMSS>\` is **NEVER created** until at
//!   least one verified incident fires. Clean sessions produce zero directories
//!   and zero files on disk.
//! - Clean frames never hit `incidents.jsonl` or disk — only `[T-5 .. T+0 .. T+2]`
//!   context frames embedded inside a verified incident's `VERDICT.md` & `autopsy.json`.
//! - All disk I/O runs on a single lazily-spawned background thread so the render
//!   thread is never stalled, with synchronous [`flush`] for clean shutdown & crashes.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use super::classifier::{IncidentDossier, IncidentSummaryRow, current_summary_rows, hud_counters};
use super::config::{
    InquisitorSensitivity, SceneState, environment_context, is_enabled, is_window_focused,
    resolved_captures_dir, scene_state, sensitivity,
};
use super::stackwalk::CapturedStack;
use super::watchdog::is_pause_active;

/// Live status snapshot exposed to the in-game F2 HUD and Launcher Diagnostics tab.
#[derive(Debug, Clone, Default)]
pub struct InquisitorHudStatus {
    pub armed: bool,
    pub paused: bool,
    pub sensitivity: InquisitorSensitivity,
    pub scene_state: SceneState,
    pub window_focused: bool,
    pub incident_count: u64,
    pub unique_culprits: usize,
    pub last_verdict_short: String,
    pub session_dir: Option<PathBuf>,
}

enum WriterCmd {
    SetRoot(PathBuf),
    WriteIncident {
        dossier: Box<IncidentDossier>,
        write_folder: bool,
        summary_rows: Vec<IncidentSummaryRow>,
        total_hits: u64,
    },
    UpdateSummary {
        summary_rows: Vec<IncidentSummaryRow>,
        total_hits: u64,
    },
    Flush(Arc<(Mutex<bool>, Condvar)>),
    Shutdown,
}

struct WriterHandle {
    tx: Option<Sender<WriterCmd>>,
    thread: Option<JoinHandle<()>>,
    captures_root: PathBuf,
    session_dir: Option<PathBuf>,
}

static WRITER: OnceLock<Mutex<WriterHandle>> = OnceLock::new();
static ACTIVE_SESSION_DIR: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();

fn writer_state() -> &'static Mutex<WriterHandle> {
    WRITER.get_or_init(|| {
        Mutex::new(WriterHandle {
            tx: None,
            thread: None,
            captures_root: resolved_captures_dir(),
            session_dir: None,
        })
    })
}

fn active_session_dir() -> &'static Mutex<Option<PathBuf>> {
    ACTIVE_SESSION_DIR.get_or_init(|| Mutex::new(None))
}

/// Returns the live status snapshot for HUD and Launcher UI display (zero disk I/O).
pub fn status_snapshot() -> InquisitorHudStatus {
    let (incident_count, unique_culprits, last_verdict_short) = hud_counters();
    let session_dir = active_session_dir().lock().ok().and_then(|g| g.clone());
    InquisitorHudStatus {
        armed: is_enabled(),
        paused: is_pause_active(),
        sensitivity: sensitivity(),
        scene_state: scene_state(),
        window_focused: is_window_focused(),
        incident_count,
        unique_culprits,
        last_verdict_short,
        session_dir,
    }
}

/// Returns the 1-line F2 HUD readout `(value, is_alert)` when Inquisitor is ON, or
/// `None` immediately (`1` relaxed atomic load, `0` allocations) when OFF.
///
/// Mirrors `pegasus_gpu::sentinel::hud_line()`:
/// - Paused for 1-frame deep autopsy: `("AUTOPSY PAUSE", true)`
/// - Armed with zero verified incidents: `("ARMED · 0 HITS", false)`
/// - Armed with incidents: `("<N> HITS [<SHORT_VERDICT>]", true)`
#[inline]
pub fn hud_line() -> Option<(String, bool)> {
    if !is_enabled() {
        return None;
    }
    Some(hud_line_slow())
}

#[cold]
#[inline(never)]
fn hud_line_slow() -> (String, bool) {
    if is_pause_active() {
        return (String::from("AUTOPSY PAUSE"), true);
    }
    let (hits, _, last_verdict) = hud_counters();
    if hits == 0 {
        return (String::from("ARMED · 0 HITS"), false);
    }
    let short_tag = compact_hud_verdict(&last_verdict);
    (format!("{hits} HITS [{short_tag}]"), true)
}

fn compact_hud_verdict(raw: &str) -> String {
    let head = raw.split(':').next().unwrap_or(raw).trim();
    let head = head.split('(').next().unwrap_or(head).trim();
    let token = if head.is_empty() { "INCIDENT" } else { head };
    if token.chars().count() <= 20 {
        token.to_string()
    } else {
        let mut s: String = token.chars().take(17).collect();
        s.push_str("...");
        s
    }
}

/// Ensures the active Inquisitor session folder (`<captures_root>\inquisitor_<YYYYMMDD_HHMMSS>`)
/// exists on disk when a verified incident requires attaching a deep GPU autopsy bundle
/// directly into the incident folder. Reused verbatim by the background dossier writer.
pub(crate) fn ensure_session_dir_sync() -> Option<PathBuf> {
    let root = writer_state()
        .lock()
        .ok()
        .map(|w| w.captures_root.clone())
        .unwrap_or_else(resolved_captures_dir);
    let mut sd = active_session_dir().lock().ok()?;
    if let Some(existing) = sd.as_ref()
        && existing.starts_with(&root)
    {
        return Some(existing.clone());
    }
    let (stamp_dir, _) = current_timestamp_strings();
    let mut candidate = root.join(format!("inquisitor_{stamp_dir}"));
    if candidate.exists() {
        for suffix in 1..1000u32 {
            let next = root.join(format!("inquisitor_{stamp_dir}_{suffix}"));
            if !next.exists() {
                candidate = next;
                break;
            }
        }
    }
    fs::create_dir_all(&candidate).ok()?;
    *sd = Some(candidate.clone());
    Some(candidate)
}

/// Renders the current in-memory `SUMMARY.md` table (even before disk flush).
pub fn summary_markdown() -> String {
    let rows = current_summary_rows();
    let (total_hits, _, _) = hud_counters();
    render_summary_markdown(&rows, total_hits, &format_timestamp_human())
}

pub(crate) fn set_captures_root(root: PathBuf) {
    if let Ok(mut w) = writer_state().lock() {
        let changed = w.captures_root != root;
        w.captures_root = root.clone();
        if changed {
            w.session_dir = None;
            if let Ok(mut sd) = active_session_dir().lock() {
                *sd = None;
            }
        }
        if let Some(tx) = &w.tx {
            let _ = tx.send(WriterCmd::SetRoot(root));
        }
    }
}

fn ensure_writer_tx() -> Option<Sender<WriterCmd>> {
    let Ok(mut w) = writer_state().lock() else {
        return None;
    };
    if let Some(tx) = &w.tx {
        return Some(tx.clone());
    }
    let root = w.captures_root.clone();
    let (tx, rx) = mpsc::channel::<WriterCmd>();
    let handle = std::thread::Builder::new()
        .name("pegasus-inquisitor-io".to_string())
        .spawn(move || writer_thread_main(root, rx))
        .ok()?;
    w.tx = Some(tx.clone());
    w.thread = Some(handle);
    Some(tx)
}

pub(crate) fn enqueue_incident(
    dossier: IncidentDossier,
    write_folder: bool,
    summary_rows: Vec<IncidentSummaryRow>,
    total_hits: u64,
) {
    if let Some(tx) = ensure_writer_tx() {
        let _ = tx.send(WriterCmd::WriteIncident {
            dossier: Box::new(dossier),
            write_folder,
            summary_rows,
            total_hits,
        });
    }
}

pub(crate) fn enqueue_summary_only(summary_rows: Vec<IncidentSummaryRow>, total_hits: u64) {
    // Only send summary updates if a session has already been created (never spawn
    // writer or create folders for zero-incident updates).
    let tx = writer_state().lock().ok().and_then(|w| w.tx.clone());
    if let Some(tx) = tx {
        let _ = tx.send(WriterCmd::UpdateSummary {
            summary_rows,
            total_hits,
        });
    }
}

/// Blocks until all queued incident dossiers and `SUMMARY.md` updates are flushed
/// to disk. Safe to call on shutdown, panic/crash hooks, and tests (no-op if no
/// writer thread was ever spawned).
pub fn flush() {
    let tx = writer_state().lock().ok().and_then(|w| w.tx.clone());
    let Some(tx) = tx else {
        return;
    };
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    if tx.send(WriterCmd::Flush(Arc::clone(&done))).is_err() {
        return;
    }
    let (lock, cvar) = &*done;
    if let Ok(mut guard) = lock.lock() {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !*guard {
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let Ok((next, _)) = cvar.wait_timeout(guard, deadline - now) else {
                break;
            };
            guard = next;
        }
    }
}

pub(crate) fn shutdown_writer() {
    flush();
    let handle = {
        let Ok(mut w) = writer_state().lock() else {
            return;
        };
        if let Some(tx) = w.tx.take() {
            let _ = tx.send(WriterCmd::Shutdown);
        }
        w.session_dir = None;
        w.thread.take()
    };
    if let Some(h) = handle {
        let _ = h.join();
    }
    if let Ok(mut sd) = active_session_dir().lock() {
        *sd = None;
    }
}

fn writer_thread_main(mut captures_root: PathBuf, rx: mpsc::Receiver<WriterCmd>) {
    let mut session_dir: Option<PathBuf> = None;
    let mut session_started_human = String::new();

    while let Ok(cmd) = rx.recv() {
        match cmd {
            WriterCmd::SetRoot(new_root) => {
                if captures_root != new_root {
                    captures_root = new_root;
                    session_dir = None;
                    if let Ok(mut sd) = active_session_dir().lock() {
                        *sd = None;
                    }
                }
            }
            WriterCmd::WriteIncident {
                dossier,
                write_folder,
                summary_rows,
                total_hits,
            } => {
                let dir = match ensure_session_dir(
                    &captures_root,
                    &mut session_dir,
                    &mut session_started_human,
                ) {
                    Some(d) => d,
                    None => continue,
                };

                if write_folder {
                    let folder_name = format!(
                        "inc_{:03}_{}_f{}",
                        dossier.incident_id,
                        dossier.verdict.category.slug(),
                        dossier.first_frame
                    );
                    let inc_dir = dir.join(folder_name);
                    if fs::create_dir_all(&inc_dir).is_ok() {
                        let verdict_md = render_verdict_markdown(&dossier);
                        let _ = fs::write(inc_dir.join("VERDICT.md"), verdict_md);
                        let autopsy_json = render_autopsy_json(&dossier);
                        let _ = fs::write(inc_dir.join("autopsy.json"), autopsy_json);
                    }
                }

                // Append compact JSON line to `incidents.jsonl`.
                let jsonl_line = render_jsonl_line(&dossier);
                if let Ok(mut f) = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join("incidents.jsonl"))
                {
                    let _ = writeln!(f, "{jsonl_line}");
                }

                // Update `SUMMARY.md`.
                let summary_md =
                    render_summary_markdown(&summary_rows, total_hits, &session_started_human);
                let _ = fs::write(dir.join("SUMMARY.md"), summary_md);
            }
            WriterCmd::UpdateSummary {
                summary_rows,
                total_hits,
            } => {
                if let Some(dir) = &session_dir {
                    let summary_md =
                        render_summary_markdown(&summary_rows, total_hits, &session_started_human);
                    let _ = fs::write(dir.join("SUMMARY.md"), summary_md);
                }
            }
            WriterCmd::Flush(done) => {
                let (lock, cvar) = &*done;
                if let Ok(mut guard) = lock.lock() {
                    *guard = true;
                    cvar.notify_all();
                }
            }
            WriterCmd::Shutdown => break,
        }
    }
}

fn ensure_session_dir(
    captures_root: &Path,
    slot: &mut Option<PathBuf>,
    started_human: &mut String,
) -> Option<PathBuf> {
    if let Some(existing) = slot.as_ref() {
        return Some(existing.clone());
    }
    let (stamp_dir, stamp_human) = current_timestamp_strings();
    let mut sd = active_session_dir().lock().ok()?;
    if let Some(existing) = sd.as_ref()
        && existing.starts_with(captures_root)
    {
        if started_human.is_empty() {
            *started_human = stamp_human;
        }
        *slot = Some(existing.clone());
        return Some(existing.clone());
    }
    let mut candidate = captures_root.join(format!("inquisitor_{stamp_dir}"));
    if candidate.exists() {
        for suffix in 1..1000u32 {
            let next = captures_root.join(format!("inquisitor_{stamp_dir}_{suffix}"));
            if !next.exists() {
                candidate = next;
                break;
            }
        }
    }
    if fs::create_dir_all(&candidate).is_err() {
        return None;
    }
    *started_human = stamp_human;
    *slot = Some(candidate.clone());
    *sd = Some(candidate.clone());
    Some(candidate)
}

// ---------------------------------------------------------------------------
// Timestamp formatting (zero external crates)
// ---------------------------------------------------------------------------

fn current_timestamp_strings() -> (String, String) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::SYSTEMTIME;
        use windows_sys::Win32::System::SystemInformation::GetLocalTime;
        // SAFETY: `SYSTEMTIME` is plain C data written by `GetLocalTime`.
        let mut st: SYSTEMTIME = unsafe { core::mem::zeroed() };
        unsafe { GetLocalTime(&mut st) };
        let dir = format!(
            "{:04}{:02}{:02}_{:02}{:02}{:02}",
            st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond
        );
        let human = format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond
        );
        (dir, human)
    }
    #[cfg(not(windows))]
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let dir = format!("{secs}");
        let human = format!("unix:{secs}");
        (dir, human)
    }
}

fn format_timestamp_human() -> String {
    current_timestamp_strings().1
}

// ---------------------------------------------------------------------------
// Markdown Renderers (`SUMMARY.md` & `VERDICT.md`)
// ---------------------------------------------------------------------------

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace(['\r', '\n'], " ")
}

fn render_summary_markdown(
    rows: &[IncidentSummaryRow],
    total_hits: u64,
    session_started: &str,
) -> String {
    let env = environment_context();
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "# PegasusVI Inquisitor — Autopsy Summary\n");
    let _ = writeln!(out, "- **Session Started:** `{session_started}`");
    let _ = writeln!(out, "- **PegasusVI Version:** `{}`", env.pegasus_version);
    let _ = writeln!(out, "- **Sensitivity:** `{}`", sensitivity().as_str());
    let _ = writeln!(
        out,
        "- **Verified Incidents:** `{total_hits}` total across `{}` unique culprit(s)",
        rows.len()
    );
    if !env.gpu_name.is_empty() || !env.cpu_name.is_empty() {
        let _ = writeln!(
            out,
            "- **Hardware:** CPU=`{}` | GPU=`{}` | Preset=`{}` | Upscaler=`{}` | FG=`{}`",
            env.cpu_name, env.gpu_name, env.preset, env.upscaler, env.frame_gen
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| # | Category | Occurrences | Worst ms | p95 ms | Confidence | Primary Culprit | Exact Causal Chain |"
    );
    let _ = writeln!(out, "|---:|---|---:|---:|---:|---:|---|---|");
    for row in rows {
        let _ = writeln!(
            out,
            "| [{}]({}/VERDICT.md) | `{}` | {} | {:.1} | {:.1} | {}% | {} | {} |",
            row.incident_id,
            row.folder_name,
            row.category.as_str(),
            row.occurrences,
            sanitize_f32(row.worst_ms),
            sanitize_f32(row.p95_ms),
            row.confidence,
            md_cell(&row.primary_culprit),
            md_cell(&row.causal_chain_compact),
        );
    }
    out
}

fn render_verdict_markdown(d: &IncidentDossier) -> String {
    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "# Inquisitor Verdict #{} — `{}` (Frame {})",
        d.incident_id,
        d.verdict.category.as_str(),
        d.frame_seq
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "## Verdict Header");
    let _ = writeln!(out, "- **Category:** `{}`", d.verdict.category.as_str());
    let _ = writeln!(out, "- **Confidence:** `{}%`", d.verdict.confidence);
    let _ = writeln!(
        out,
        "- **Impact:** `{:.2} ms` (Worst: `{:.2} ms`, p95: `{:.2} ms`)",
        sanitize_f32(d.verdict.impact_ms),
        sanitize_f32(d.worst_ms),
        sanitize_f32(d.p95_ms)
    );
    let _ = writeln!(
        out,
        "- **Occurrences:** `{}` (Frames `{}..={}`)",
        d.occurrences, d.first_frame, d.last_frame
    );
    let _ = writeln!(
        out,
        "- **Scene / Sensitivity:** `{}` / `{}`",
        d.scene_state.as_str(),
        d.sensitivity_label
    );
    let _ = writeln!(out, "- **Signature:** `{}`", d.verdict.culprit_signature);

    let _ = writeln!(out, "\n## Primary Culprit");
    let _ = writeln!(out, "> **{}**", d.verdict.primary_culprit);

    let _ = writeln!(out, "\n## Exact Causal Chain");
    for (i, step) in d.verdict.causal_chain.iter().enumerate() {
        let _ = writeln!(out, "{}. {step}", i + 1);
    }

    if !d.lock_contentions.is_empty() {
        let _ = writeln!(out, "\n## Lock Contention");
        for c in &d.lock_contentions {
            let owner = c
                .owner_tid
                .map(|t| format!("TID {t}"))
                .unwrap_or_else(|| "unknown".to_string());
            let owner_loc = c.owner_location.as_deref().unwrap_or("<untracked>");
            let _ = writeln!(
                out,
                "- Lock `{}`: Waiter TID {} waiting `{:.2} ms` at `{}` -> Owner `{owner}` holding `{:.2} ms` at `{owner_loc}`",
                c.lock_name,
                c.waiter_tid,
                sanitize_f32(c.wait_ms),
                c.waiter_location,
                sanitize_f32(c.owner_hold_ms)
            );
        }
    }

    if !d.active_spans.is_empty() || !d.completed_spans.is_empty() {
        let _ = writeln!(out, "\n## Top Spans (>= 0.5 ms)");
        if !d.active_spans.is_empty() {
            let _ = writeln!(out, "### In-Flight Spans at Mid-Stall Capture");
            let _ = writeln!(out, "| TID | Depth | Kind | Tag | Detail | Elapsed ms |");
            let _ = writeln!(out, "|---:|---:|---|---|---|---:|");
            for s in d.active_spans.iter().take(16) {
                let _ = writeln!(
                    out,
                    "| {} | {} | `{}` | `{}` | `0x{:X}` | {:.2} |",
                    s.tid,
                    s.depth,
                    s.kind.as_str(),
                    s.tag,
                    s.detail,
                    sanitize_f32(s.elapsed_ms)
                );
            }
        }
        if !d.completed_spans.is_empty() {
            let _ = writeln!(out, "\n### Recent Completed Spans (>= 0.5 ms)");
            let _ = writeln!(out, "| TID | Depth | Kind | Tag | Detail | Duration ms |");
            let _ = writeln!(out, "|---:|---:|---|---|---|---:|");
            for s in d.completed_spans.iter().take(16) {
                let _ = writeln!(
                    out,
                    "| {} | {} | `{}` | `{}` | `0x{:X}` | {:.2} |",
                    s.tid,
                    s.depth,
                    s.kind.as_str(),
                    s.tag,
                    s.detail,
                    sanitize_f32(s.duration_ms)
                );
            }
        }
    }

    if !d.stalled_stacks.is_empty() {
        let _ = writeln!(out, "\n## Symbolized Mid-Stall Call Stacks");
        for (idx, stack) in d.stalled_stacks.iter().enumerate() {
            let is_worker_holder = (d.frame_owner_tid == 0 && idx > 0)
                || (d.frame_owner_tid != 0 && stack.tid != d.frame_owner_tid);
            let held_span = is_worker_holder
                .then(|| {
                    d.active_spans
                        .iter()
                        .find(|s| s.tid == stack.tid && s.elapsed_ms >= 5.0)
                })
                .flatten();
            if let Some(sp) = held_span {
                write_span_holder_stack_section(&mut out, stack, sp);
            } else {
                write_stack_section(&mut out, "Stalled Thread", stack);
            }
        }
    }

    if !d.lock_owner_stacks.is_empty() {
        let _ = writeln!(out, "\n## Lock Owner Call Stacks");
        for stack in &d.lock_owner_stacks {
            write_stack_section(&mut out, "Lock Owner Thread", stack);
        }
    }

    if !d.shader_misses.is_empty() {
        let _ = writeln!(out, "\n## Missed Shaders / PSO Compilations");
        let _ = writeln!(out, "| Hash | Stage | Kind | Compile ms | Pass | Reason |");
        let _ = writeln!(out, "|---|---|---|---:|---|---|");
        for m in &d.shader_misses {
            let _ = writeln!(
                out,
                "| `0x{:016x}` | `{}` | `{}` | {:.2} | `{}` | {} |",
                m.shader_hash,
                m.stage,
                m.kind.as_str(),
                sanitize_f32(m.compile_ms),
                m.pass_name,
                md_cell(&m.reason)
            );
        }
    }

    if let Some(gpu) = &d.gpu_breakdown {
        let _ = writeln!(out, "\n## GPU Breakdown (Frame {})", gpu.frame_seq);
        let _ = writeln!(
            out,
            "- Total GPU: `{:.2} ms` | RT Build: `{:.2} ms` | OMM Bake: `{:.2} ms` | BAR Upload: `{:.1} MB` | Barriers: `{}` | Queue: `{:.2} ms` | Draws: `{}` (Dropped: `{}`) | Active Divergence: `{:.2} ms`",
            sanitize_f32(gpu.total_gpu_ms),
            sanitize_f32(gpu.rt_build_ms),
            sanitize_f32(gpu.omm_bake_ms),
            sanitize_f32(gpu.bar_upload_mb),
            gpu.barrier_flushes,
            sanitize_f32(gpu.que_ms),
            gpu.draws_total,
            gpu.draws_dropped,
            sanitize_f32(gpu.active_gpu_ms_divergence)
        );
        if !gpu.top_passes.is_empty() {
            let _ = writeln!(out, "\n| Pass | GPU ms | Draws | Dispatches | Shader |");
            let _ = writeln!(out, "|---|---:|---:|---:|---|");
            for p in &gpu.top_passes {
                let sh = p
                    .shader_hash
                    .map(|h| format!("`0x{h:016x}`"))
                    .unwrap_or_else(|| "-".to_string());
                let _ = writeln!(
                    out,
                    "| `{}` | {:.2} | {} | {} | {sh} |",
                    p.pass_name,
                    sanitize_f32(p.gpu_ms),
                    p.draws,
                    p.dispatches
                );
            }
        }
    }

    if let Some(v) = &d.visual_anomaly {
        let _ = writeln!(out, "\n## Visual Anomaly Evidence");
        let _ = writeln!(
            out,
            "- Kind: `{}` | Region: `{}` | Tiles: `{}` | Pre-Delta: `{:.4}` | Post-Delta: `{:.4}` | Sustained: `{}f` | Cam Delta: `{:.2} deg`",
            v.kind.as_str(),
            v.region,
            v.cluster_tiles,
            sanitize_f32(v.pre_delta),
            sanitize_f32(v.post_delta),
            v.sustained_frames,
            sanitize_f32(v.camera_delta_deg)
        );
    }

    if !d.frame_context.is_empty() {
        let _ = writeln!(out, "\n## Frame Context Window ([T-5 .. T+0 .. T+2])");
        let _ = writeln!(
            out,
            "| Frame | Total ms | Med ms | Sim | Sub | Prs | Drv | Que | GPU | Draws | Drop | RT ms | BAR MB | Starved |"
        );
        let _ = writeln!(
            out,
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        );
        for f in &d.frame_context {
            let mark = if f.frame_seq == d.frame_seq { "*" } else { "" };
            let _ = writeln!(
                out,
                "| {}{mark} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {} |",
                f.frame_seq,
                sanitize_f32(f.frame_ms),
                sanitize_f32(f.median_ms),
                sanitize_f32(f.sim_ms),
                sanitize_f32(f.submit_ms),
                sanitize_f32(f.present_ms),
                sanitize_f32(f.driver_ms),
                sanitize_f32(f.queue_ms),
                sanitize_f32(f.gpu_ms),
                f.draws_total,
                f.draws_dropped,
                sanitize_f32(f.rt_build_ms),
                sanitize_f32(f.bar_upload_mb),
                if f.cpu_starved { "yes" } else { "no" }
            );
        }
    }

    let _ = writeln!(out, "\n## Environment & Settings Context");
    let _ = writeln!(out, "- PegasusVI: `{}`", d.env_context.pegasus_version);
    if !d.env_context.cpu_name.is_empty() {
        let _ = writeln!(out, "- CPU: `{}`", d.env_context.cpu_name);
    }
    if !d.env_context.gpu_name.is_empty() {
        let _ = writeln!(
            out,
            "- GPU: `{}` (Driver `{}`)",
            d.env_context.gpu_name, d.env_context.driver_version
        );
    }
    if !d.env_context.preset.is_empty() {
        let _ = writeln!(
            out,
            "- Preset: `{}` | Resolution: `{}` | Upscaler: `{}` | FrameGen: `{}`",
            d.env_context.preset,
            d.env_context.resolution,
            d.env_context.upscaler,
            d.env_context.frame_gen
        );
    }
    if !d.env_context.non_default_settings.is_empty() {
        let _ = writeln!(out, "- Non-default settings:");
        for (k, v) in &d.env_context.non_default_settings {
            let _ = writeln!(out, "  - `{k}` = `{v}`");
        }
    }

    out
}

fn write_span_holder_stack_section(
    out: &mut String,
    stack: &CapturedStack,
    span: &super::spans::ActiveSpanSample,
) {
    let tname = stack.thread_name.as_deref().unwrap_or("<unnamed>");
    let _ = writeln!(
        out,
        "\n### Stalled Span Holder — TID {} ({}::{} detail=0x{:X} open {:.1} ms) [`{tname}` | {} | suspend={} us | walk={} us | user={:.1} ms | kern={:.1} ms]",
        stack.tid,
        span.kind.as_str(),
        span.tag,
        span.detail,
        sanitize_f32(span.elapsed_ms),
        stack.exec_state.as_str(),
        stack.suspend_us,
        stack.total_capture_us,
        stack.user_time_ms,
        stack.kernel_time_ms
    );
    if let Some(err) = &stack.error {
        let _ = writeln!(out, "- Capture error: `{err}`");
    }
    let _ = writeln!(out, "```text");
    for line in stack.format_lines(32) {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "```");
}

fn write_stack_section(out: &mut String, heading: &str, stack: &CapturedStack) {
    let tname = stack.thread_name.as_deref().unwrap_or("<unnamed>");
    let _ = writeln!(
        out,
        "\n### {heading} — TID {} (`{tname}`) [{} | suspend={} us | walk={} us | user={:.1} ms | kern={:.1} ms]",
        stack.tid,
        stack.exec_state.as_str(),
        stack.suspend_us,
        stack.total_capture_us,
        stack.user_time_ms,
        stack.kernel_time_ms
    );
    if let Some(err) = &stack.error {
        let _ = writeln!(out, "- Capture error: `{err}`");
    }
    let _ = writeln!(out, "```text");
    for line in stack.format_lines(32) {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "```");
}

// ---------------------------------------------------------------------------
// Zero-Dependency Deterministic JSON Serialization (`autopsy.json` & `incidents.jsonl`)
// ---------------------------------------------------------------------------

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn render_jsonl_line(d: &IncidentDossier) -> String {
    let mut out = String::with_capacity(512);
    let _ = write!(
        out,
        "{{\"incident_id\":{},\"frame\":{},\"category\":{},\"confidence\":{},\"occurrences\":{},\"impact_ms\":{:.2},\"worst_ms\":{:.2},\"p95_ms\":{:.2},\"signature\":{},\"primary_culprit\":{},\"scene\":{}}}",
        d.incident_id,
        d.frame_seq,
        json_str(d.verdict.category.as_str()),
        d.verdict.confidence,
        d.occurrences,
        sanitize_f32(d.verdict.impact_ms),
        sanitize_f32(d.worst_ms),
        sanitize_f32(d.p95_ms),
        json_str(&d.verdict.culprit_signature),
        json_str(&d.verdict.primary_culprit),
        json_str(d.scene_state.as_str()),
    );
    out
}

fn render_stack_json(s: &CapturedStack) -> String {
    let mut out = String::with_capacity(1024);
    let _ = write!(
        out,
        "{{\"tid\":{},\"thread_name\":{},\"exec_state\":{},\"suspend_us\":{},\"total_capture_us\":{},\"user_time_ms\":{:.2},\"kernel_time_ms\":{:.2},\"frames\":[",
        s.tid,
        s.thread_name
            .as_deref()
            .map(json_str)
            .unwrap_or_else(|| "null".to_string()),
        json_str(s.exec_state.as_str()),
        s.suspend_us,
        s.total_capture_us,
        if s.user_time_ms.is_finite() {
            s.user_time_ms
        } else {
            0.0
        },
        if s.kernel_time_ms.is_finite() {
            s.kernel_time_ms
        } else {
            0.0
        },
    );
    for (i, f) in s.frames.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"addr\":\"0x{:016x}\",\"module\":{},\"rva\":\"0x{:08x}\",\"symbol\":{},\"file\":{},\"line\":{},\"is_pegasus\":{},\"is_title\":{},\"is_os_or_driver\":{},\"display\":{}}}",
            f.address,
            json_str(&f.module_name),
            f.module_rva,
            f.symbol_name
                .as_deref()
                .map(json_str)
                .unwrap_or_else(|| "null".to_string()),
            f.source_file
                .as_deref()
                .map(json_str)
                .unwrap_or_else(|| "null".to_string()),
            f.source_line
                .map(|l| l.to_string())
                .unwrap_or_else(|| "null".to_string()),
            f.is_pegasus_code,
            f.is_title_code,
            f.is_driver_or_os,
            json_str(&f.format_display()),
        );
    }
    out.push_str("]}");
    out
}

fn render_autopsy_json(d: &IncidentDossier) -> String {
    let mut out = String::with_capacity(4096);
    let _ = write!(
        out,
        "{{\n  \"incident_id\": {},\n  \"frame_seq\": {},\n  \"scene_state\": {},\n  \"sensitivity\": {},\n  \"occurrences\": {},\n  \"first_frame\": {},\n  \"last_frame\": {},\n  \"impact_ms\": {:.3},\n  \"worst_ms\": {:.3},\n  \"p95_ms\": {:.3},\n  \"category\": {},\n  \"confidence\": {},\n  \"culprit_signature\": {},\n  \"primary_culprit\": {},\n  \"causal_chain\": [",
        d.incident_id,
        d.frame_seq,
        json_str(d.scene_state.as_str()),
        json_str(d.sensitivity_label),
        d.occurrences,
        d.first_frame,
        d.last_frame,
        sanitize_f32(d.verdict.impact_ms),
        sanitize_f32(d.worst_ms),
        sanitize_f32(d.p95_ms),
        json_str(d.verdict.category.as_str()),
        d.verdict.confidence,
        json_str(&d.verdict.culprit_signature),
        json_str(&d.verdict.primary_culprit),
    );
    for (i, step) in d.verdict.causal_chain.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_str(step));
    }
    out.push_str("],\n  \"lock_contentions\": [");
    for (i, c) in d.lock_contentions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"lock_name\":{},\"waiter_tid\":{},\"wait_ms\":{:.2},\"waiter_location\":{},\"owner_tid\":{},\"owner_hold_ms\":{:.2},\"owner_location\":{}}}",
            json_str(&c.lock_name),
            c.waiter_tid,
            sanitize_f32(c.wait_ms),
            json_str(&c.waiter_location),
            c.owner_tid
                .map(|t| t.to_string())
                .unwrap_or_else(|| "null".to_string()),
            sanitize_f32(c.owner_hold_ms),
            c.owner_location
                .as_deref()
                .map(json_str)
                .unwrap_or_else(|| "null".to_string()),
        );
    }
    out.push_str("],\n  \"active_spans\": [");
    for (i, s) in d.active_spans.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"tid\":{},\"depth\":{},\"kind\":{},\"tag\":{},\"detail\":\"0x{:x}\",\"elapsed_ms\":{:.2}}}",
            s.tid,
            s.depth,
            json_str(s.kind.as_str()),
            json_str(s.tag),
            s.detail,
            sanitize_f32(s.elapsed_ms),
        );
    }
    out.push_str("],\n  \"completed_spans\": [");
    for (i, s) in d.completed_spans.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"tid\":{},\"depth\":{},\"kind\":{},\"tag\":{},\"detail\":\"0x{:x}\",\"duration_ms\":{:.2}}}",
            s.tid,
            s.depth,
            json_str(s.kind.as_str()),
            json_str(s.tag),
            s.detail,
            sanitize_f32(s.duration_ms),
        );
    }
    out.push_str("],\n  \"stalled_stacks\": [");
    for (i, st) in d.stalled_stacks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&render_stack_json(st));
    }
    out.push_str("],\n  \"lock_owner_stacks\": [");
    for (i, st) in d.lock_owner_stacks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&render_stack_json(st));
    }
    out.push_str("],\n  \"shader_misses\": [");
    for (i, m) in d.shader_misses.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"shader_hash\":\"0x{:016x}\",\"stage\":{},\"kind\":{},\"reason\":{},\"compile_ms\":{:.2},\"pass_name\":{},\"frame_seq\":{}}}",
            m.shader_hash,
            json_str(&m.stage),
            json_str(m.kind.as_str()),
            json_str(&m.reason),
            sanitize_f32(m.compile_ms),
            json_str(&m.pass_name),
            m.frame_seq,
        );
    }
    out.push_str("],\n  \"frame_context\": [");
    for (i, f) in d.frame_context.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"frame_seq\":{},\"frame_ms\":{:.2},\"median_ms\":{:.2},\"sim_ms\":{:.2},\"submit_ms\":{:.2},\"present_ms\":{:.2},\"driver_ms\":{:.2},\"queue_ms\":{:.2},\"gpu_ms\":{:.2},\"draws_total\":{},\"draws_dropped\":{},\"bar_upload_mb\":{:.2},\"rt_build_ms\":{:.2},\"omm_bake_ms\":{:.2},\"cpu_starved\":{}}}",
            f.frame_seq,
            sanitize_f32(f.frame_ms),
            sanitize_f32(f.median_ms),
            sanitize_f32(f.sim_ms),
            sanitize_f32(f.submit_ms),
            sanitize_f32(f.present_ms),
            sanitize_f32(f.driver_ms),
            sanitize_f32(f.queue_ms),
            sanitize_f32(f.gpu_ms),
            f.draws_total,
            f.draws_dropped,
            sanitize_f32(f.bar_upload_mb),
            sanitize_f32(f.rt_build_ms),
            sanitize_f32(f.omm_bake_ms),
            f.cpu_starved,
        );
    }
    let _ = write!(
        out,
        "],\n  \"environment\": {{\"pegasus_version\":{},\"cpu\":{},\"gpu\":{},\"driver\":{},\"preset\":{},\"resolution\":{},\"upscaler\":{},\"frame_gen\":{}}}\n}}\n",
        json_str(&d.env_context.pegasus_version),
        json_str(&d.env_context.cpu_name),
        json_str(&d.env_context.gpu_name),
        json_str(&d.env_context.driver_version),
        json_str(&d.env_context.preset),
        json_str(&d.env_context.resolution),
        json_str(&d.env_context.upscaler),
        json_str(&d.env_context.frame_gen),
    );
    out
}

#[cfg(test)]
pub(crate) fn reset_report_for_tests() {
    shutdown_writer();
}
