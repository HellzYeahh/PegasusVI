//! Live disk scanner & privacy-scrubbed verdict builder for PegasusVI diagnostic captures
//! (`<runtime_dir>\captures\inquisitor_*`, `sentinel_*`, and `diag_*`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::crash_doctor::scrub_privacy_paths;
use crate::hardware::HardwareProfile;
use crate::json::{self, JsonValue};
use crate::runtime;
use crate::settings_io::QuickSettings;

/// Active dossier source displayed on the Diagnostics tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DossierKind {
    None,
    Inquisitor,
    Sentinel,
}

impl DossierKind {
    pub fn pill_label(self) -> &'static str {
        match self {
            Self::Inquisitor => "INQUISITOR DOSSIER",
            Self::Sentinel => "SENTINEL FALLBACK",
            Self::None => "NO DOSSIERS YET",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Inquisitor => "Inquisitor Autopsy Harness",
            Self::Sentinel => "Augur Sentinel",
            Self::None => "None",
        }
    }
}

/// Summary of `<runtime_dir>\captures\` forensic dossiers and F10 snapshots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DossierSummary {
    pub captures_dir: PathBuf,
    pub kind: DossierKind,
    pub session_name: Option<String>,
    pub session_dir: Option<PathBuf>,
    pub verdict_file: Option<PathBuf>,
    pub incident_count: u64,
    pub unique_culprits: usize,
    pub top_verdict: String,
    pub detail_line: String,
    pub inquisitor_sessions: usize,
    pub sentinel_sessions: usize,
    pub diag_snapshot_count: usize,
    pub excerpt_lines: Vec<String>,
}

impl DossierSummary {
    pub fn empty(captures_dir: PathBuf) -> Self {
        Self {
            captures_dir,
            kind: DossierKind::None,
            session_name: None,
            session_dir: None,
            verdict_file: None,
            incident_count: 0,
            unique_culprits: 0,
            top_verdict: "No autopsy dossiers captured yet.".to_owned(),
            detail_line: "Enable Inquisitor Watchdog or Augur Sentinel above, play a session, or press F10 in-game for a black-box snapshot."
                .to_owned(),
            inquisitor_sessions: 0,
            sentinel_sessions: 0,
            diag_snapshot_count: 0,
            excerpt_lines: Vec::new(),
        }
    }

    pub fn has_dossier(&self) -> bool {
        self.kind != DossierKind::None
    }
}

/// Scans `<runtime_root>\captures\` for:
/// 1. Newest `inquisitor_*\SUMMARY.md` / `incidents.jsonl` (primary),
/// 2. Newest `sentinel_*\session_summary.json` (fallback when no Inquisitor dossier exists),
/// 3. Count of `diag_*` (F10) snapshot bundles.
///
/// Every user-facing string extracted from disk is privacy-scrubbed before being returned.
pub fn scan_captures(runtime_root: &Path, game_dir: Option<&Path>) -> DossierSummary {
    let captures_dir = runtime_root.join("captures");
    let Ok(rd) = fs::read_dir(&captures_dir) else {
        return DossierSummary::empty(captures_dir);
    };

    let mut inquisitor_dirs: Vec<(String, u64, PathBuf)> = Vec::new();
    let mut sentinel_dirs: Vec<(String, u64, PathBuf)> = Vec::new();
    let mut diag_snapshot_count = 0usize;

    for ent in rd.flatten() {
        let path = ent.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_dir() || runtime::path_is_unsafe_reparse(&path, &meta) {
            continue;
        }
        let Some(name) = ent.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());

        if lower.starts_with("inquisitor_") {
            inquisitor_dirs.push((name, mtime, path));
        } else if lower.starts_with("sentinel_") {
            sentinel_dirs.push((name, mtime, path));
        } else if lower.starts_with("diag_") {
            diag_snapshot_count += 1;
        }
    }

    // Sort newest first by lexicographic timestamp name (all PegasusVI capture stamps use
    // `prefix_YYYYMMDD_HHMMSS`), breaking ties by filesystem mtime.
    let sort_newest = |list: &mut Vec<(String, u64, PathBuf)>| {
        list.sort_by(|a, b| {
            b.0.to_ascii_lowercase()
                .cmp(&a.0.to_ascii_lowercase())
                .then_with(|| b.1.cmp(&a.1))
        });
    };
    sort_newest(&mut inquisitor_dirs);
    sort_newest(&mut sentinel_dirs);

    let inquisitor_sessions = inquisitor_dirs.len();
    let sentinel_sessions = sentinel_dirs.len();

    // 1. Prefer the newest Inquisitor directory that has `SUMMARY.md` or `incidents.jsonl`.
    for (name, _, dir) in &inquisitor_dirs {
        let summary_md = dir.join("SUMMARY.md");
        let incidents_jsonl = dir.join("incidents.jsonl");
        let has_summary = is_safe_regular_file(&summary_md);
        let has_incidents = is_safe_regular_file(&incidents_jsonl);
        if has_summary || has_incidents {
            let mut summary = parse_inquisitor_session(
                captures_dir.clone(),
                name,
                dir,
                has_summary.then_some(summary_md),
                has_incidents.then_some(incidents_jsonl),
                runtime_root,
                game_dir,
            );
            summary.inquisitor_sessions = inquisitor_sessions;
            summary.sentinel_sessions = sentinel_sessions;
            summary.diag_snapshot_count = diag_snapshot_count;
            return summary;
        }
    }

    // 2. Fallback to the newest Sentinel directory that has `session_summary.json`.
    for (name, _, dir) in &sentinel_dirs {
        let summary_json = dir.join("session_summary.json");
        if is_safe_regular_file(&summary_json) {
            let mut summary = parse_sentinel_session(
                captures_dir.clone(),
                name,
                dir,
                &summary_json,
                runtime_root,
                game_dir,
            );
            summary.inquisitor_sessions = inquisitor_sessions;
            summary.sentinel_sessions = sentinel_sessions;
            summary.diag_snapshot_count = diag_snapshot_count;
            return summary;
        }
    }

    let mut empty = DossierSummary::empty(captures_dir);
    empty.inquisitor_sessions = inquisitor_sessions;
    empty.sentinel_sessions = sentinel_sessions;
    empty.diag_snapshot_count = diag_snapshot_count;
    if diag_snapshot_count > 0 {
        empty.top_verdict = format!(
            "{diag_snapshot_count} F10 black-box snapshot(s) in captures\\ — no Inquisitor/Sentinel dossier yet."
        );
    }
    empty
}

fn is_safe_regular_file(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    meta.file_type().is_file() && !runtime::path_is_unsafe_reparse(path, &meta)
}

fn clean_md_inline(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_start_matches(['#', '-', '*', '>', ' '])
        .trim()
        .replace("**", "")
        .replace("__", "")
        .replace('`', "");
    // Collapse consecutive ASCII whitespace to single spaces for crisp single-line display.
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    s = out.trim().to_owned();
    s
}

fn extract_leading_u64(text: &str) -> Option<u64> {
    let digits: String = text
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u64>().ok()
    }
}

fn parse_inquisitor_session(
    captures_dir: PathBuf,
    session_name: &str,
    session_dir: &Path,
    summary_md: Option<PathBuf>,
    incidents_jsonl: Option<PathBuf>,
    runtime_root: &Path,
    game_dir: Option<&Path>,
) -> DossierSummary {
    let mut incident_count = 0u64;
    let mut per_sig_occ: BTreeMap<String, (String, u64)> = BTreeMap::new();
    let mut culprits: BTreeSet<String> = BTreeSet::new();
    let mut kind_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut jsonl_top_verdict: Option<String> = None;
    let mut worst_ms: f64 = -1.0;

    if let Some(ref jsonl_path) = incidents_jsonl
        && let Ok(text) = fs::read_to_string(jsonl_path)
    {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(val) = json::parse(trimmed) else {
                continue;
            };

            let culprit = first_str(
                &val,
                &[
                    "primary_culprit",
                    "culprit",
                    "culprit_id",
                    "signature",
                    "root_cause",
                    "category",
                    "kind",
                ],
            );
            if let Some(c) = culprit {
                culprits.insert(c.to_owned());
            }

            let kind = first_str(&val, &["category", "kind", "type"]).unwrap_or("incident");
            let occ = val.get("occurrences").and_then(JsonValue::as_u64);
            let sig = first_str(&val, &["signature", "culprit_signature", "primary_culprit"]);
            if let (Some(occ_n), Some(sig_key)) = (occ, sig) {
                let entry = per_sig_occ
                    .entry(sig_key.to_owned())
                    .or_insert_with(|| (kind.to_owned(), 0));
                if occ_n > entry.1 {
                    entry.1 = occ_n;
                }
            } else {
                incident_count = incident_count.saturating_add(occ.unwrap_or(1));
                *kind_counts.entry(kind.to_owned()).or_insert(0) += occ.unwrap_or(1);
            }

            let dur = first_f64(
                &val,
                &[
                    "worst_ms",
                    "impact_ms",
                    "stall_ms",
                    "duration_ms",
                    "frame_ms",
                    "delta_ms",
                ],
            )
            .unwrap_or(0.0);
            let candidate = first_str(&val, &["verdict", "summary", "reason", "title"])
                .map(ToOwned::to_owned)
                .or_else(|| {
                    culprit.map(|c| {
                        let conf = val.get("confidence").and_then(JsonValue::as_u64);
                        if dur > 0.0 {
                            if let Some(pct) = conf {
                                format!("{kind} ({pct}%): {c} ({dur:.1} ms)")
                            } else {
                                format!("{kind}: {c} ({dur:.1} ms)")
                            }
                        } else {
                            format!("{kind}: {c}")
                        }
                    })
                });
            if let Some(cand) = candidate
                && (jsonl_top_verdict.is_none() || dur > worst_ms)
            {
                worst_ms = dur;
                jsonl_top_verdict = Some(cand);
            }
        }
    }
    if !per_sig_occ.is_empty() {
        for (kind, occ) in per_sig_occ.values() {
            incident_count = incident_count.saturating_add(*occ);
            *kind_counts.entry(kind.clone()).or_insert(0) += *occ;
        }
    }

    let mut md_verdict: Option<String> = None;
    let mut md_incidents: Option<u64> = None;
    let mut md_culprits: Option<usize> = None;
    let mut excerpt_lines: Vec<String> = Vec::new();

    if let Some(ref md_path) = summary_md
        && let Ok(md_text) = fs::read_to_string(md_path)
    {
        let mut in_verdict_section = false;
        for raw_line in md_text.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let cleaned = clean_md_inline(trimmed);
            if cleaned.is_empty() {
                continue;
            }

            let scrubbed = scrub_privacy_paths(&cleaned, runtime_root, game_dir);
            if excerpt_lines.len() < 12 {
                excerpt_lines.push(scrubbed.clone());
            }

            let lower = cleaned.to_ascii_lowercase();
            if trimmed.starts_with('#') {
                in_verdict_section = lower.contains("verdict")
                    || lower.contains("top culprit")
                    || lower.contains("bottleneck")
                    || lower.contains("root cause");
                continue;
            }

            if md_incidents.is_none()
                && (lower.starts_with("incidents:")
                    || lower.starts_with("total incidents:")
                    || lower.starts_with("verified incidents:"))
            {
                md_incidents = extract_leading_u64(&cleaned);
                if md_culprits.is_none()
                    && let Some(pos) = lower.find("across ")
                {
                    md_culprits = extract_leading_u64(&cleaned[pos + 7..]).map(|n| n as usize);
                }
            }
            if md_culprits.is_none()
                && (lower.starts_with("unique culprits:")
                    || lower.starts_with("culprits:")
                    || lower.starts_with("distinct culprits:"))
            {
                md_culprits = extract_leading_u64(&cleaned).map(|n| n as usize);
            }

            if md_verdict.is_none() {
                if let Some(after_colon) = strip_verdict_prefix(&cleaned) {
                    md_verdict = Some(after_colon.to_owned());
                } else if in_verdict_section {
                    md_verdict = Some(cleaned);
                } else if trimmed.starts_with("| [") {
                    let cols: Vec<&str> = trimmed.split('|').map(str::trim).collect();
                    // | [id](folder/VERDICT.md) | `CAT` | occ | worst | p95 | conf% | primary_culprit | chain |
                    if cols.len() >= 8 {
                        let cat = clean_md_inline(cols[2]);
                        let worst = clean_md_inline(cols[4]);
                        let conf = clean_md_inline(cols[6]);
                        let prim = clean_md_inline(cols[7]);
                        if !prim.is_empty() {
                            md_verdict = Some(format!("{cat} ({conf}): {prim} ({worst} ms)"));
                        }
                    }
                }
            }
        }
    }

    if incident_count == 0
        && let Some(n) = md_incidents
    {
        incident_count = n;
    }
    let unique_culprits = if !culprits.is_empty() {
        culprits.len()
    } else {
        md_culprits.unwrap_or(0)
    };

    let raw_top = md_verdict.or(jsonl_top_verdict).unwrap_or_else(|| {
        if incident_count == 0 {
            "Clean session — 0 verified anomalies or hitches recorded.".to_owned()
        } else {
            format!("{incident_count} verified incident(s) logged in {session_name}.")
        }
    });
    let top_verdict = scrub_privacy_paths(&raw_top, runtime_root, game_dir);

    let detail_raw = if !kind_counts.is_empty() {
        let mut pairs: Vec<(&String, &u64)> = kind_counts.iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let breakdown: Vec<String> = pairs
            .into_iter()
            .take(4)
            .map(|(k, v)| format!("{k}: {v}"))
            .collect();
        let culprit_preview: String = culprits
            .iter()
            .take(2)
            .cloned()
            .collect::<Vec<_>>()
            .join(" · ");
        if culprit_preview.is_empty() {
            format!("Breakdown: {}", breakdown.join(" · "))
        } else {
            format!(
                "Breakdown: {}  |  Culprits: {culprit_preview}",
                breakdown.join(" · ")
            )
        }
    } else if !excerpt_lines.is_empty() {
        excerpt_lines
            .iter()
            .skip(1)
            .find(|l| l.as_str() != top_verdict.as_str())
            .cloned()
            .unwrap_or_else(|| format!("Source: captures\\{session_name}\\SUMMARY.md"))
    } else {
        format!("Source: captures\\{session_name}\\")
    };
    let detail_line = scrub_privacy_paths(&detail_raw, runtime_root, game_dir);

    if excerpt_lines.is_empty() {
        excerpt_lines.push(top_verdict.clone());
        excerpt_lines.push(detail_line.clone());
    }

    DossierSummary {
        captures_dir,
        kind: DossierKind::Inquisitor,
        session_name: Some(session_name.to_owned()),
        session_dir: Some(session_dir.to_path_buf()),
        verdict_file: summary_md.or(incidents_jsonl),
        incident_count,
        unique_culprits,
        top_verdict,
        detail_line,
        inquisitor_sessions: 0,
        sentinel_sessions: 0,
        diag_snapshot_count: 0,
        excerpt_lines,
    }
}

fn strip_verdict_prefix(cleaned: &str) -> Option<&str> {
    let lower = cleaned.to_ascii_lowercase();
    for prefix in [
        "top verdict:",
        "verdict:",
        "primary culprit:",
        "top culprit:",
        "bottleneck verdict:",
        "bottleneck:",
        "root cause:",
    ] {
        if lower.starts_with(prefix) {
            let rest = cleaned[prefix.len()..].trim();
            if !rest.is_empty() {
                return Some(rest);
            }
        }
    }
    None
}

fn parse_sentinel_session(
    captures_dir: PathBuf,
    session_name: &str,
    session_dir: &Path,
    summary_json: &Path,
    runtime_root: &Path,
    game_dir: Option<&Path>,
) -> DossierSummary {
    let Ok(raw_text) = fs::read_to_string(summary_json) else {
        return DossierSummary {
            captures_dir,
            kind: DossierKind::Sentinel,
            session_name: Some(session_name.to_owned()),
            session_dir: Some(session_dir.to_path_buf()),
            verdict_file: Some(summary_json.to_path_buf()),
            incident_count: 0,
            unique_culprits: 0,
            top_verdict: format!("Sentinel session {session_name} (unreadable summary)."),
            detail_line: format!("Source: captures\\{session_name}\\session_summary.json"),
            inquisitor_sessions: 0,
            sentinel_sessions: 0,
            diag_snapshot_count: 0,
            excerpt_lines: Vec::new(),
        };
    };

    let Ok(doc) = json::parse(&raw_text) else {
        return DossierSummary {
            captures_dir,
            kind: DossierKind::Sentinel,
            session_name: Some(session_name.to_owned()),
            session_dir: Some(session_dir.to_path_buf()),
            verdict_file: Some(summary_json.to_path_buf()),
            incident_count: 0,
            unique_culprits: 0,
            top_verdict: format!("Sentinel session {session_name} (invalid JSON summary)."),
            detail_line: format!("Source: captures\\{session_name}\\session_summary.json"),
            inquisitor_sessions: 0,
            sentinel_sessions: 0,
            diag_snapshot_count: 0,
            excerpt_lines: Vec::new(),
        };
    };

    let frames_watched = doc
        .get("frames_watched")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let total_anomalies = doc
        .get("total_anomalies")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);

    let mut kinds: Vec<(String, u64)> = Vec::new();
    if let Some(JsonValue::Object(pairs)) = doc.get("anomalies_by_kind") {
        for (k, v) in pairs {
            if let Some(count) = v.as_u64()
                && count > 0
            {
                kinds.push((k.clone(), count));
            }
        }
    }
    kinds.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut shaders: Vec<(String, u64)> = Vec::new();
    if let Some(arr) = doc
        .get("top_offending_shaders")
        .and_then(JsonValue::as_array)
    {
        for entry in arr {
            if let Some(name) = entry.get("shader").and_then(JsonValue::as_str) {
                let hits = entry.get("hits").and_then(JsonValue::as_u64).unwrap_or(1);
                shaders.push((name.to_owned(), hits));
            }
        }
    }

    let worst_spike = doc
        .get("worst_frame_spikes")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.first())
        .and_then(|v| {
            let ms = match v.get("frame_ms") {
                Some(JsonValue::Number(n)) if n.is_finite() => *n,
                _ => return None,
            };
            let seq = v.get("frame_seq").and_then(JsonValue::as_u64).unwrap_or(0);
            Some((seq, ms))
        });

    let unique_culprits = if !shaders.is_empty() {
        shaders.len()
    } else {
        kinds.len()
    };

    let top_raw = if total_anomalies == 0 {
        format!("Clean Sentinel session · {frames_watched} frames watched · 0 visual anomalies")
    } else {
        let top_kind = kinds
            .first()
            .map(|(k, c)| format!("{k} ({c}x)"))
            .unwrap_or_else(|| "visual anomaly".to_owned());
        let top_shader = shaders
            .first()
            .map(|(s, h)| format!(" · top shader: {s} ({h}x)"))
            .unwrap_or_default();
        format!(
            "{total_anomalies} anomaly(s) across {frames_watched} frames · top: {top_kind}{top_shader}"
        )
    };
    let top_verdict = scrub_privacy_paths(&top_raw, runtime_root, game_dir);

    let mut detail_parts = Vec::new();
    if !kinds.is_empty() {
        let joined: Vec<String> = kinds
            .iter()
            .take(4)
            .map(|(k, c)| format!("{k}: {c}"))
            .collect();
        detail_parts.push(format!("Kinds: {}", joined.join(" · ")));
    }
    if let Some((seq, ms)) = worst_spike {
        detail_parts.push(format!("Worst frame: {ms:.1} ms (f{seq})"));
    }
    if detail_parts.is_empty() {
        detail_parts.push(format!(
            "Source: captures\\{session_name}\\session_summary.json"
        ));
    }
    let detail_line = scrub_privacy_paths(&detail_parts.join("  |  "), runtime_root, game_dir);

    let excerpt_lines = vec![
        format!("frames_watched={frames_watched}, total_anomalies={total_anomalies}"),
        top_verdict.clone(),
        detail_line.clone(),
    ];

    DossierSummary {
        captures_dir,
        kind: DossierKind::Sentinel,
        session_name: Some(session_name.to_owned()),
        session_dir: Some(session_dir.to_path_buf()),
        verdict_file: Some(summary_json.to_path_buf()),
        incident_count: total_anomalies,
        unique_culprits,
        top_verdict,
        detail_line,
        inquisitor_sessions: 0,
        sentinel_sessions: 0,
        diag_snapshot_count: 0,
        excerpt_lines,
    }
}

fn first_str<'a>(val: &'a JsonValue, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| val.get(k).and_then(JsonValue::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn first_f64(val: &JsonValue, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|k| match val.get(k) {
        Some(JsonValue::Number(n)) if n.is_finite() => Some(*n),
        _ => None,
    })
}

/// Builds a concise, privacy-scrubbed clipboard verdict block safe to paste into chat or
/// GitHub issues (zero Windows usernames, `%USERPROFILE%`, or local install/game paths).
pub fn build_clipboard_verdict(
    summary: &DossierSummary,
    runtime_root: &Path,
    game_dir: Option<&Path>,
    hw: &HardwareProfile,
    qs: &QuickSettings,
    d3d12_debug: bool,
) -> String {
    let session = summary.session_name.as_deref().unwrap_or("none");
    let mut out = format!(
        "=== PegasusVI v{} Diagnostics Verdict ===\n\
         Source      : {} ({session})\n\
         Hardware    : {} ({:.1} GiB VRAM) · {} ({}T)\n\
         Config      : profile={}, inquisitor={}, pause={}, sensitivity={}, sentinel={}, hud={}, d3d12_debug={}\n\
         Incidents   : {} total · {} unique culprit(s) · {} F10 snapshot(s)\n\
         Top Verdict : {}\n\
         Details     : {}\n",
        pegasus_core::VERSION,
        summary.kind.display_name(),
        hw.gpu_name,
        hw.vram_gib(),
        hw.cpu_brand,
        hw.cpu_threads,
        qs.console_profile.short_label(),
        if qs.inquisitor_mode { "on" } else { "off" },
        if qs.inquisitor_pause { "on" } else { "off" },
        qs.inquisitor_sensitivity.as_ini(),
        if qs.visual_sentinel { "on" } else { "off" },
        qs.hud_mode.label(),
        if d3d12_debug { "on" } else { "off" },
        summary.incident_count,
        summary.unique_culprits,
        summary.diag_snapshot_count,
        summary.top_verdict,
        summary.detail_line,
    );
    if !summary.excerpt_lines.is_empty() {
        out.push_str("\n--- Dossier Excerpt ---\n");
        for line in summary.excerpt_lines.iter().take(10) {
            out.push_str(line);
            out.push('\n');
        }
    }
    scrub_privacy_paths(&out, runtime_root, game_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{GpuVendor, VramTier};

    fn test_hw() -> HardwareProfile {
        HardwareProfile {
            gpu_name: "NVIDIA GeForce RTX 5090".into(),
            gpu_vendor: GpuVendor::Nvidia,
            vram_total_bytes: 32 << 30,
            vram_budget_bytes: 30 << 30,
            vram_usage_bytes: 2 << 30,
            rebar_gpu_upload: Some(true),
            pending_rebar: None,
            vram_tier: VramTier::HighVramResident24G,
            cpu_vendor: "AMD".into(),
            cpu_brand: "AMD Ryzen 7 7800X3D".into(),
            cpu_threads: 16,
            has_avx512: true,
            has_clzero: true,
            ram_total_bytes: 32 << 30,
            ram_avail_bytes: 24 << 30,
            pagefile_total_bytes: 48 << 30,
            disk_free_bytes: 500 << 30,
        }
    }

    #[test]
    fn empty_captures_dir_returns_clean_default_summary() {
        let root = std::env::temp_dir().join(format!("pegasus-diag-empty-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let summary = scan_captures(&root, None);
        assert_eq!(summary.kind, DossierKind::None);
        assert!(!summary.has_dossier());
        assert_eq!(summary.incident_count, 0);
        assert_eq!(summary.unique_culprits, 0);
        assert_eq!(summary.diag_snapshot_count, 0);
        assert!(summary.verdict_file.is_none());

        // Add only F10 `diag_*` bundles and ensure count is reported.
        fs::create_dir_all(root.join("captures").join("diag_20261226_100000_f42")).unwrap();
        fs::create_dir_all(root.join("captures").join("diag_20261226_100500_f99")).unwrap();
        let with_diag = scan_captures(&root, None);
        assert_eq!(with_diag.kind, DossierKind::None);
        assert_eq!(with_diag.diag_snapshot_count, 2);
        assert!(with_diag.top_verdict.contains("2 F10"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_newest_inquisitor_summary_and_incidents_jsonl_with_privacy_scrubbing() {
        let root =
            std::env::temp_dir().join(format!("pegasus-diag-inquisitor-{}", std::process::id()));
        let game = root.join("SecretGameRoot");
        let _ = fs::remove_dir_all(&root);

        let caps = root.join("captures");
        let older = caps.join("inquisitor_20261225_090000");
        let newer = caps.join("inquisitor_20261226_180000");
        let sentinel = caps.join("sentinel_20261226_190000");
        fs::create_dir_all(&older).unwrap();
        fs::create_dir_all(&newer).unwrap();
        fs::create_dir_all(&sentinel).unwrap();
        fs::create_dir_all(caps.join("diag_20261226_180500_f300")).unwrap();

        fs::write(older.join("SUMMARY.md"), "# Old\nVerdict: Old session\n").unwrap();
        fs::write(
            newer.join("SUMMARY.md"),
            "# Inquisitor Autopsy Summary\n\
             - **Top Verdict:** CPU lock stall in `subrender_ring_mutex` (68.4 ms) near C:\\Users\\AliceSecret\\Docs\\trace.log\n\
             - Incidents: 3\n\
             - Unique Culprits: 2\n",
        )
        .unwrap();
        fs::write(
            newer.join("incidents.jsonl"),
            r#"{"kind":"cpu_stall","culprit":"subrender_ring_mutex","stall_ms":68.4,"summary":"Main thread blocked on subrender lock"}
{"kind":"pso_miss","culprit":"pso_0xDEADBEEF","duration_ms":42.1,"summary":"Late PSO compile hitch"}
{"kind":"cpu_stall","culprit":"subrender_ring_mutex","stall_ms":51.0,"summary":"Repeat lock wait"}
"#,
        )
        .unwrap();
        fs::write(
            sentinel.join("session_summary.json"),
            r#"{"frames_watched":100,"total_anomalies":1}"#,
        )
        .unwrap();

        let summary = scan_captures(&root, Some(&game));
        assert_eq!(summary.kind, DossierKind::Inquisitor);
        assert_eq!(
            summary.session_name.as_deref(),
            Some("inquisitor_20261226_180000")
        );
        assert_eq!(summary.verdict_file, Some(newer.join("SUMMARY.md")));
        assert_eq!(summary.incident_count, 3);
        assert_eq!(summary.unique_culprits, 2);
        assert_eq!(summary.inquisitor_sessions, 2);
        assert_eq!(summary.sentinel_sessions, 1);
        assert_eq!(summary.diag_snapshot_count, 1);
        assert!(summary.top_verdict.contains("subrender_ring_mutex"));
        assert!(
            !summary.top_verdict.contains("AliceSecret"),
            "username must be scrubbed from top_verdict: {}",
            summary.top_verdict
        );
        assert!(summary.top_verdict.contains("<USERPROFILE>"));

        let clip = build_clipboard_verdict(
            &summary,
            &root,
            Some(&game),
            &test_hw(),
            &QuickSettings::default(),
            false,
        );
        assert!(clip.contains("Inquisitor Autopsy Harness"));
        assert!(clip.contains("3 total"));
        assert!(clip.contains("2 unique culprit(s)"));
        assert!(clip.contains("1 F10 snapshot(s)"));
        assert!(!clip.contains("AliceSecret"));
        assert!(!clip.contains("SecretGameRoot"));
        assert!(!clip.contains(&root.to_string_lossy().to_string()));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn falls_back_to_newest_sentinel_session_summary_when_no_inquisitor_exists() {
        let root =
            std::env::temp_dir().join(format!("pegasus-diag-sentinel-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let caps = root.join("captures");
        let s1 = caps.join("sentinel_20261225_120000");
        let s2 = caps.join("sentinel_20261226_143000");
        fs::create_dir_all(&s1).unwrap();
        fs::create_dir_all(&s2).unwrap();

        fs::write(
            s1.join("session_summary.json"),
            r#"{"frames_watched":50,"total_anomalies":0,"anomalies_by_kind":{},"top_offending_shaders":[],"worst_frame_spikes":[]}"#,
        )
        .unwrap();
        fs::write(
            s2.join("session_summary.json"),
            r#"{
                "frames_watched": 1800,
                "total_anomalies": 5,
                "anomalies_by_kind": {"shadow_drop": 3, "exposure_flash": 2},
                "top_offending_shaders": [
                    {"shader": "ps_csm_shadow_0x44AA", "hits": 3},
                    {"shader": "cs_auto_exposure_0x11BB", "hits": 2}
                ],
                "worst_frame_spikes": [{"frame_seq": 912, "frame_ms": 48.6}]
            }"#,
        )
        .unwrap();

        let summary = scan_captures(&root, None);
        assert_eq!(summary.kind, DossierKind::Sentinel);
        assert_eq!(
            summary.session_name.as_deref(),
            Some("sentinel_20261226_143000")
        );
        assert_eq!(summary.verdict_file, Some(s2.join("session_summary.json")));
        assert_eq!(summary.incident_count, 5);
        assert_eq!(summary.unique_culprits, 2);
        assert_eq!(summary.sentinel_sessions, 2);
        assert!(summary.top_verdict.contains("shadow_drop"));
        assert!(summary.top_verdict.contains("ps_csm_shadow_0x44AA"));
        assert!(summary.detail_line.contains("48.6 ms"));

        let _ = fs::remove_dir_all(&root);
    }
}
