//! PegasusVI ped sun-tan texture read/write diagnostic tracker.
//!
//! Monitors 256x256 single-mip R10G10B10A2 UAV-capable textures used by the
//! title's character skin pipeline to verify writes occur before SRV reads.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12 as d3d12;

const REOPEN_FRAME_GAP: u64 = 16;

#[derive(Default)]
struct SkinTextureLog {
    interval_reads: u64,
    interval_writes: u64,
    total_reads: u64,
    total_writes: u64,
    reads_prior_to_write: u64,
    first_read_frame: Option<u64>,
    first_write_frame: Option<u64>,
    last_read_frame: u64,
    last_write_frame: u64,
}

fn tracker() -> &'static Mutex<HashMap<usize, SkinTextureLog>> {
    static TRACKER: OnceLock<Mutex<HashMap<usize, SkinTextureLog>>> = OnceLock::new();
    TRACKER.get_or_init(|| Mutex::new(HashMap::new()))
}

fn matches_skin_tan_desc(desc: &d3d12::D3D12_RESOURCE_DESC) -> bool {
    let is_r10g10b10a2 = matches!(desc.Format.0, 23..=25);
    let has_uav = (desc.Flags.0 & d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0;
    let is_256_sq = desc.Width == 256 && desc.Height == 256 && desc.MipLevels == 1;
    desc.Dimension == d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && is_256_sq
        && is_r10g10b10a2
        && has_uav
}

fn update_entry(
    res_id: usize,
    desc: &d3d12::D3D12_RESOURCE_DESC,
    update: impl FnOnce(&mut SkinTextureLog, u64),
) {
    if !matches_skin_tan_desc(desc) {
        return;
    }
    let current_frame = crate::frame::frame_index();
    let mut guard = tracker().lock().unwrap_or_else(|p| p.into_inner());
    let entry = guard.entry(res_id).or_default();
    update(entry, current_frame);
}

/// Records an SRV read of a candidate skin-tan texture.
pub(crate) fn read(res_id: usize, desc: &d3d12::D3D12_RESOURCE_DESC) {
    update_entry(res_id, desc, |log, frame| {
        let reopened = log.first_read_frame.is_none()
            || frame > log.last_read_frame.saturating_add(REOPEN_FRAME_GAP);
        if reopened {
            tracing::debug!(
                resource = format_args!("{res_id:#x}"),
                frame,
                gap = log
                    .first_read_frame
                    .map(|_| frame.saturating_sub(log.last_read_frame)),
                total_writes = log.total_writes,
                last_write = log.first_write_frame.map(|_| log.last_write_frame),
                "skin-tan texture SRV read span opened"
            );
        }
        if log.total_writes == 0 {
            log.reads_prior_to_write += 1;
        }
        log.first_read_frame.get_or_insert(frame);
        log.last_read_frame = frame;
        log.interval_reads += 1;
        log.total_reads += 1;
    });
}

/// Records a UAV write to a candidate skin-tan texture.
pub(crate) fn written(res_id: usize, desc: &d3d12::D3D12_RESOURCE_DESC) {
    update_entry(res_id, desc, |log, frame| {
        let reopened = log.first_write_frame.is_none()
            || frame > log.last_write_frame.saturating_add(REOPEN_FRAME_GAP);
        if reopened {
            tracing::debug!(
                resource = format_args!("{res_id:#x}"),
                frame,
                gap = log
                    .first_write_frame
                    .map(|_| frame.saturating_sub(log.last_write_frame)),
                total_reads = log.total_reads,
                reads_prior_to_write = log.reads_prior_to_write,
                "skin-tan texture UAV write span opened"
            );
        }
        log.first_write_frame.get_or_insert(frame);
        log.last_write_frame = frame;
        log.interval_writes += 1;
        log.total_writes += 1;
    });
}

/// Logs per-frame read/write counts for every observed skin-tan texture.
pub(crate) fn line(frame_count: f64) {
    let denom = frame_count.max(1.0);
    let mut guard = tracker().lock().unwrap_or_else(|p| p.into_inner());
    for (&resource, log) in guard.iter_mut() {
        let reads_f = std::mem::take(&mut log.interval_reads) as f64 / denom;
        let writes_f = std::mem::take(&mut log.interval_writes) as f64 / denom;
        tracing::debug!(
            resource = format_args!("{resource:#x}"),
            reads_per_frame = format_args!("{reads_f:.1}"),
            writes_per_frame = format_args!("{writes_f:.2}"),
            total_reads = log.total_reads,
            total_writes = log.total_writes,
            reads_prior_to_write = log.reads_prior_to_write,
            first_read = ?log.first_read_frame,
            first_write = ?log.first_write_frame,
            last_write = log.last_write_frame,
            "skin-tan texture activity"
        );
    }
}
