//! Non-blocking background disk writer for Augur Sentinel sessions
//! (`captures\sentinel_<YYYYMMDD_HHMMSS>\`), rate-limited visual evidence PNGs,
//! `session_summary.json`, and atomic `CRASH_BLACKBOX.json`.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Mutex, OnceLock};

use super::detectors::{AnomalyEvent, FrameRecord, SessionSummary};
use crate::capture::{encode_rgb8_png, texels};
use crate::diag_snapshot::json::JsonWriter;

/// Maximum downscaled width/height for auto-captured visual anomaly evidence PNGs.
const EVIDENCE_MAX_W: usize = 1280;
const EVIDENCE_MAX_H: usize = 720;

pub(crate) enum WriterMsg {
    Event(AnomalyEvent),
    Summary(SessionSummary),
    RingDump {
        filename: String,
        tag: String,
        frames: Vec<FrameRecord>,
    },
    VisualEvidence {
        idx: u32,
        kind: &'static str,
        frame_seq: u64,
        format_id: u32,
        width: usize,
        height: usize,
        row_pitch: usize,
        raw_bytes: Vec<u8>,
        ring_30: Vec<FrameRecord>,
    },
}

static SESSION_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static WRITER_TX: OnceLock<SyncSender<WriterMsg>> = OnceLock::new();

/// Resolves the `captures\` root directory matching `diag_snapshot` conventions.
pub(crate) fn captures_root() -> PathBuf {
    if let Ok(custom) = pegasus_core::env::var("PEGASUS_CAPTURES_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    if let Ok(exe) = pegasus_core::runtime_exe_path()
        && let Some(bin_dir) = exe.parent()
    {
        let root = if bin_dir
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
        {
            bin_dir.parent().unwrap_or(bin_dir)
        } else {
            bin_dir
        };
        return root.join("captures");
    }
    PathBuf::from("captures")
}

/// Ensures the active session directory (`captures\sentinel_<YYYYMMDD_HHMMSS>\`) exists
/// and returns its path.
pub(crate) fn ensure_session_dir() -> PathBuf {
    let mut guard = SESSION_DIR.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(existing) = guard.as_ref() {
        return existing.clone();
    }
    let stamp = crate::diag_snapshot::state::format_utc_folder_stamp();
    let dir = captures_root().join(format!("sentinel_{stamp}"));
    let _ = fs::create_dir_all(&dir);
    *guard = Some(dir.clone());
    dir
}

fn writer_tx() -> &'static SyncSender<WriterMsg> {
    WRITER_TX.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<WriterMsg>(128);
        let _ = std::thread::Builder::new()
            .name(String::from("pegasus-sentinel-io"))
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    let dir = ensure_session_dir();
                    match msg {
                        WriterMsg::Event(ev) => {
                            let line = ev.to_jsonl();
                            if let Ok(mut f) = OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(dir.join("events.jsonl"))
                            {
                                let _ = f.write_all(line.as_bytes());
                                let _ = f.write_all(b"\n");
                            }
                        }
                        WriterMsg::Summary(summary) => {
                            let json = summary.to_json();
                            let _ =
                                write_atomic(&dir.join("session_summary.json"), json.as_bytes());
                        }
                        WriterMsg::RingDump {
                            filename,
                            tag,
                            frames,
                        } => {
                            let json = format_ring_json(&tag, &frames);
                            let _ = write_atomic(&dir.join(filename), json.as_bytes());
                        }
                        WriterMsg::VisualEvidence {
                            idx,
                            kind,
                            frame_seq,
                            format_id,
                            width,
                            height,
                            row_pitch,
                            raw_bytes,
                            ring_30,
                        } => {
                            let stem = format!("evidence_{idx:02}_{kind}_f{frame_seq}");
                            let ring_json = format_ring_json(kind, &ring_30);
                            let _ = write_atomic(
                                &dir.join(format!("{stem}_ring30.json")),
                                ring_json.as_bytes(),
                            );
                            if let Some(png) = encode_downscaled_720p_png(
                                format_id, width, height, row_pitch, &raw_bytes,
                            ) {
                                let _ = write_atomic(&dir.join(format!("{stem}.png")), &png);
                            }
                        }
                    }
                }
            });
        tx
    })
}

/// Non-blocking enqueue to the background Sentinel writer thread (never stalls render threads).
pub(crate) fn send_nonblocking(msg: WriterMsg) {
    let _ = writer_tx().try_send(msg);
}

/// Atomically writes `bytes` to `path` via a sibling `.tmp` file + rename (fallback direct write).
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
    }
    if fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(&tmp);
        let mut f = fs::File::create(path)?;
        f.write_all(bytes)?;
        f.flush()?;
    }
    Ok(())
}

/// Formats a standalone `frame_ring_30.json` or marked ring dump cleanly.
pub(crate) fn format_ring_json(tag: &str, frames: &[FrameRecord]) -> String {
    let mut j = JsonWriter::with_capacity(4096);
    j.begin_object();
    j.key_str("tag", tag);
    j.key_str(
        "timestamp_utc",
        &crate::diag_snapshot::state::format_utc_iso_now(),
    );
    j.key_u64("frame_count", frames.len() as u64);
    j.key_array("frames");
    for fr in frames {
        fr.write_json(&mut j);
    }
    j.end_array();
    j.end_object();
    j.into_string()
}

/// Formats `CRASH_BLACKBOX.json` containing the full 120-frame rolling ring, active settings,
/// anomaly summary, and crash/device-removal reason.
pub(crate) fn format_crash_blackbox_json(
    reason: &str,
    summary: &SessionSummary,
    frames: &[FrameRecord],
) -> String {
    let mut j = JsonWriter::with_capacity(16384);
    j.begin_object();
    j.key_str("schema", "pegasus_sentinel_crash_blackbox_v1");
    j.key_str("reason", reason);
    j.key_str(
        "timestamp_utc",
        &crate::diag_snapshot::state::format_utc_iso_now(),
    );
    j.key_u64("frames_watched", summary.frames_watched);
    j.key_u64("total_anomalies", summary.total_anomalies);
    j.key_object("anomalies_by_kind");
    for (k, &v) in &summary.counts_by_kind {
        j.key_u64(k, v);
    }
    j.end_object();
    if let Some(last) = frames.last() {
        j.key_object("last_settings");
        for (k, v) in &last.non_default_settings {
            j.key_str(k, v);
        }
        j.end_object();
    }
    j.key_array("frame_ring_120");
    for fr in frames {
        fr.write_json(&mut j);
    }
    j.end_array();
    j.end_object();
    j.into_string()
}

/// Decodes raw GPU color buffer bytes and downscales cleanly to at most `1280x720` RGB8 PNG.
pub(crate) fn encode_downscaled_720p_png(
    format_id: u32,
    width: usize,
    height: usize,
    row_pitch: usize,
    raw_bytes: &[u8],
) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || raw_bytes.len() < row_pitch.saturating_mul(height) {
        return None;
    }
    let pic = texels::picture(format_id, width, height, row_pitch, raw_bytes)?;
    let scale_x = (width as f64 / EVIDENCE_MAX_W as f64).max(1.0);
    let scale_y = (height as f64 / EVIDENCE_MAX_H as f64).max(1.0);
    let scale = scale_x.max(scale_y);
    let out_w = ((width as f64 / scale).round() as usize).clamp(1, width);
    let out_h = ((height as f64 / scale).round() as usize).clamp(1, height);

    let mut scanlines = Vec::with_capacity((out_w * 3 + 1) * out_h);
    for dy in 0..out_h {
        scanlines.push(0u8);
        let sy = ((dy * height) / out_h).min(height - 1);
        let row_off = sy * width * 4;
        for dx in 0..out_w {
            let sx = ((dx * width) / out_w).min(width - 1);
            let p = row_off + sx * 4;
            scanlines.extend_from_slice(&pic.rgba[p..p + 3]);
        }
    }
    Some(encode_rgb8_png(out_w as u32, out_h as u32, &scanlines))
}
