//! PegasusVI heap-view constant stability and bounds verifier (`feature = "diagnostics"`).
//!
//! Snapshots guest constant ranges referenced through the fed graphics heap at
//! submission time and compares them upon command-list completion to catch
//! in-flight mutations, while also auditing static/dynamic out-of-bounds CBV reads.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::host::{self, ClearKeepingRoom};

const MAX_LOGS_PER_BUCKET: u32 = 6;
const MAX_LOGS_GLOBAL: u32 = 96;
const MAX_OOB_REPORTS: usize = 64;
const MAX_DYN_REPORTS: usize = 32;

struct CheckStats {
    compared: AtomicU64,
    unreadable: AtomicU64,
    mutated_transient: AtomicU64,
    mutated_other: AtomicU64,
    mutated_unaligned: AtomicU64,
    mutated_bytes: AtomicU64,
    affected_lists: AtomicU64,
    affected_frames: AtomicU64,
    last_mutated_frame: AtomicU64,
    cbv_total: AtomicU64,
    cbv_past_size: AtomicU64,
    cbv_past_256: AtomicU64,
    cbv_dynamic_idx: AtomicU64,
}

impl CheckStats {
    const fn new() -> Self {
        Self {
            compared: AtomicU64::new(0),
            unreadable: AtomicU64::new(0),
            mutated_transient: AtomicU64::new(0),
            mutated_other: AtomicU64::new(0),
            mutated_unaligned: AtomicU64::new(0),
            mutated_bytes: AtomicU64::new(0),
            affected_lists: AtomicU64::new(0),
            affected_frames: AtomicU64::new(0),
            last_mutated_frame: AtomicU64::new(u64::MAX),
            cbv_total: AtomicU64::new(0),
            cbv_past_size: AtomicU64::new(0),
            cbv_past_256: AtomicU64::new(0),
            cbv_dynamic_idx: AtomicU64::new(0),
        }
    }
}

static STATS: CheckStats = CheckStats::new();

#[derive(Default)]
struct MutationBucket {
    occurrences: u64,
    logged: u32,
}

fn size_buckets() -> &'static Mutex<HashMap<(u32, bool), MutationBucket>> {
    static BUCKETS: OnceLock<Mutex<HashMap<(u32, bool), MutationBucket>>> = OnceLock::new();
    BUCKETS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn oob_seen() -> &'static Mutex<Vec<(usize, u8, u32)>> {
    static SEEN: OnceLock<Mutex<Vec<(usize, u8, u32)>>> = OnceLock::new();
    SEEN.get_or_init(|| Mutex::new(Vec::new()))
}

fn dyn_seen() -> &'static Mutex<Vec<(usize, u8, u32)>> {
    static SEEN: OnceLock<Mutex<Vec<(usize, u8, u32)>>> = OnceLock::new();
    SEEN.get_or_init(|| Mutex::new(Vec::new()))
}

#[derive(Clone, Copy)]
struct ConstantSpan {
    addr: u64,
    len: u32,
    pso_id: usize,
}

/// Per-command-list snapshot buffer of heap-view constant ranges.
#[derive(Default)]
pub(crate) struct ConstantSnapshot {
    spans: Vec<ConstantSpan>,
    dedup: host::FastSet<(u64, u32)>,
    snapshot: Vec<u8>,
    submitted: Option<(u64, Instant)>,
}
pub(crate) use ConstantSnapshot as Held;

fn lock_title_span(start: u64, end: u64) -> Option<crate::watch::Reading> {
    let base = start as usize;
    let byte_len = end.saturating_sub(start) as usize;
    let guard = crate::watch::title_memory_reading_now(base, byte_len)?;
    crate::titleviews::shown(base, byte_len).then_some(guard)
}

/// Copies `byte_len` bytes from mapped title address `src_addr` onto `dst`.
///
/// # Safety
/// Caller must hold a live `Reading` guard covering `[src_addr, src_addr + byte_len)`.
unsafe fn copy_title_into(dst: &mut Vec<u8>, src_addr: u64, byte_len: usize) {
    let prev_len = dst.len();
    dst.reserve(byte_len);
    unsafe {
        std::ptr::copy_nonoverlapping(
            src_addr as *const u8,
            dst.as_mut_ptr().add(prev_len),
            byte_len,
        );
        dst.set_len(prev_len + byte_len);
    }
}

impl ConstantSnapshot {
    /// Registers a constant range observed during command-list recording.
    pub(crate) fn note(&mut self, addr: u64, len: u32, pso_id: usize) {
        if len == 0 || self.submitted.is_some() {
            return;
        }
        if self.dedup.insert((addr, len)) {
            self.spans.push(ConstantSpan { addr, len, pso_id });
        }
    }

    fn bounding_interval(&self) -> (u64, u64) {
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for span in &self.spans {
            lo = lo.min(span.addr);
            hi = hi.max(span.addr.saturating_add(u64::from(span.len)));
        }
        (lo, hi)
    }

    /// Captures the bytes of all recorded constant spans right before GPU submission.
    #[inline]
    pub(crate) fn snapshot_at_submit(&mut self) {
        // snapshot at submit
        if self.spans.is_empty() || self.submitted.is_some() {
            return;
        }
        self.submitted = Some((crate::frame::frame_index(), Instant::now()));
        self.snapshot.clear();
        let (lo, hi) = self.bounding_interval();
        let Some(_pin) = lock_title_span(lo, hi) else {
            return;
        };
        for span in &self.spans {
            // SAFETY: `_pin` keeps `[lo, hi)` mapped for the duration of the copy.
            unsafe { copy_title_into(&mut self.snapshot, span.addr, span.len as usize) };
        }
    }

    /// Compares current title memory against the pre-submission snapshot once GPU execution lands.
    #[inline]
    pub(crate) fn compare_after_finish(&mut self) {
        // verify at land
        let Some((sub_frame, sub_time)) = self.submitted.take() else {
            return;
        };
        let (lo, hi) = self.bounding_interval();
        let pin = (!self.snapshot.is_empty())
            .then(|| lock_title_span(lo, hi))
            .flatten();

        if let Some(_pin) = pin {
            STATS
                .compared
                .fetch_add(self.spans.len() as u64, Ordering::Relaxed);
            let mut cursor = 0usize;
            let mut list_dirty = false;
            let mut live_buf = Vec::new();

            for span in &self.spans {
                let len = span.len as usize;
                let before = &self.snapshot[cursor..cursor + len];
                cursor += len;
                live_buf.clear();
                // SAFETY: `_pin` holds `[lo, hi)` mapped.
                unsafe { copy_title_into(&mut live_buf, span.addr, len) };
                if before != live_buf.as_slice() {
                    list_dirty = true;
                    record_mutation(*span, before, &live_buf, sub_frame, sub_time);
                }
            }

            if list_dirty {
                STATS.affected_lists.fetch_add(1, Ordering::Relaxed);
                if STATS.last_mutated_frame.swap(sub_frame, Ordering::Relaxed) != sub_frame {
                    STATS.affected_frames.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            STATS
                .unreadable
                .fetch_add(self.spans.len() as u64, Ordering::Relaxed);
        }

        self.spans.clear();
        self.dedup.clear();
        self.snapshot.clear();
    }

    /// Clears recorded spans while retaining backing allocations on list recycle.
    #[inline]
    pub(crate) fn clear_for_reuse(&mut self) {
        // recycle buffers
        self.spans.clear_keeping_room();
        self.dedup.clear_keeping_room();
        self.snapshot.clear_keeping_room();
        self.submitted = None;
    }
}

fn format_preview_dwords(slice: &[u8], start_byte: usize) -> String {
    let words: Vec<String> = slice
        .get(start_byte..)
        .unwrap_or(&[])
        .chunks_exact(4)
        .take(4)
        .map(|chunk| {
            format!(
                "{:08x}",
                u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
            )
        })
        .collect();
    words.join(" ")
}

fn should_log_bucket(size: u32, is_transient: bool) -> bool {
    let mut map = size_buckets().lock().unwrap_or_else(|p| p.into_inner());
    let total_logged: u32 = map.values().map(|b| b.logged).sum();
    let bucket = map.entry((size, is_transient)).or_default();
    bucket.occurrences += 1;
    if bucket.logged < MAX_LOGS_PER_BUCKET && total_logged < MAX_LOGS_GLOBAL {
        bucket.logged += 1;
        true
    } else {
        false
    }
}

fn record_mutation(
    span: ConstantSpan,
    before: &[u8],
    after: &[u8],
    sub_frame: u64,
    sub_time: Instant,
) {
    let diff_count = before.iter().zip(after).filter(|(a, b)| a != b).count();
    let first_diff = before
        .iter()
        .zip(after)
        .position(|(a, b)| a != b)
        .unwrap_or(0)
        & !3;
    let is_transient = crate::regions::in_execute_read(span.addr as usize, span.len as usize);

    if is_transient {
        STATS.mutated_transient.fetch_add(1, Ordering::Relaxed);
    } else {
        STATS.mutated_other.fetch_add(1, Ordering::Relaxed);
    }
    if !span.addr.is_multiple_of(256) {
        STATS.mutated_unaligned.fetch_add(1, Ordering::Relaxed);
    }
    STATS
        .mutated_bytes
        .fetch_add(diff_count as u64, Ordering::Relaxed);

    if !should_log_bucket(span.len, is_transient) {
        return;
    }
    let region_desc = crate::regions::describe(crate::regions::base_of(span.addr as usize));
    tracing::warn!(
        addr = format_args!("{:#x}", span.addr),
        size = format_args!("{:#x}", span.len),
        aligned_256 = span.addr.is_multiple_of(256),
        region = %region_desc,
        pso = format_args!("{:#x}", span.pso_id),
        diff_bytes = diff_count,
        first_offset = format_args!("+{first_diff:#x}"),
        at_submit = %format_preview_dwords(before, first_diff),
        at_land = %format_preview_dwords(after, first_diff),
        submit_frame = sub_frame,
        elapsed_ms = format_args!("{:.1}", sub_time.elapsed().as_secs_f64() * 1000.0),
        now_frame = crate::frame::frame_index(),
        "in-flight heap-view constant mutation detected"
    );
}

/// Audits whether a shader stage reads a heap-view CBV beyond its declared byte size.
pub(crate) use audit_cbv_bounds as read_past;

pub(crate) fn audit_cbv_bounds(
    site: (usize, u8, u32),
    addr: u64,
    declared_size: u32,
    max_static_end: u32,
    dynamic_reads: u32,
    shader_label: impl FnOnce() -> String,
) {
    STATS.cbv_total.fetch_add(1, Ordering::Relaxed);
    let exceeds_declared = max_static_end > declared_size;
    let exceeds_aligned = max_static_end > declared_size.next_multiple_of(256);
    if exceeds_declared {
        STATS.cbv_past_size.fetch_add(1, Ordering::Relaxed);
    }
    if exceeds_aligned {
        STATS.cbv_past_256.fetch_add(1, Ordering::Relaxed);
    }
    if dynamic_reads > 0 {
        STATS.cbv_dynamic_idx.fetch_add(1, Ordering::Relaxed);
    }
    if !exceeds_declared && dynamic_reads == 0 {
        return;
    }

    let (store, cap) = if exceeds_declared {
        (oob_seen(), MAX_OOB_REPORTS)
    } else {
        (dyn_seen(), MAX_DYN_REPORTS)
    };
    {
        let mut seen = store.lock().unwrap_or_else(|p| p.into_inner());
        if seen.len() >= cap || seen.contains(&site) {
            return;
        }
        seen.push(site);
    }

    tracing::debug!(
        shader = %shader_label(),
        root = site.1,
        dword = site.2,
        addr = format_args!("{addr:#x}"),
        size = declared_size,
        max_static_end,
        exceeds_aligned,
        dynamic_reads,
        "heap-view constant read beyond declared bounds or dynamically indexed"
    );
}

/// Logs per-frame summary metrics for heap-view constant stability and bounds checks.
pub(crate) fn line(frame_count: f64) {
    let denom = frame_count.max(1.0);
    let compared = STATS.compared.swap(0, Ordering::Relaxed) as f64 / denom;
    let unreadable = STATS.unreadable.swap(0, Ordering::Relaxed) as f64 / denom;
    let mut_trans = STATS.mutated_transient.swap(0, Ordering::Relaxed) as f64 / denom;
    let mut_other = STATS.mutated_other.swap(0, Ordering::Relaxed) as f64 / denom;
    let mut_unaligned = STATS.mutated_unaligned.swap(0, Ordering::Relaxed) as f64 / denom;
    let mut_bytes = STATS.mutated_bytes.swap(0, Ordering::Relaxed) as f64 / denom;
    let lists = STATS.affected_lists.swap(0, Ordering::Relaxed) as f64 / denom;
    let frames = STATS.affected_frames.swap(0, Ordering::Relaxed);

    let mut top_buckets: Vec<((u32, bool), u64)> = {
        let map = size_buckets().lock().unwrap_or_else(|p| p.into_inner());
        map.iter().map(|(&k, v)| (k, v.occurrences)).collect()
    };
    top_buckets.sort_unstable_by_key(|&(_, count)| Reverse(count));
    let bucket_str: Vec<String> = top_buckets
        .into_iter()
        .take(16usize)
        .map(|((sz, transient), cnt)| {
            let pool = if transient { "transient" } else { "other" };
            format!("{cnt}x {sz}B ({pool})")
        })
        .collect();

    tracing::debug!(
        compared = format_args!("{compared:.0}"),
        unreadable = format_args!("{unreadable:.0}"),
        mutated_transient = format_args!("{mut_trans:.2}"),
        mutated_other = format_args!("{mut_other:.2}"),
        unaligned_256 = format_args!("{mut_unaligned:.2}"),
        diff_bytes = format_args!("{mut_bytes:.0}"),
        dirty_lists = format_args!("{lists:.2}"),
        dirty_frames = frames,
        top_sizes = %if bucket_str.is_empty() { String::from("none") } else { bucket_str.join(", ") },
        "constcheck stability summary per frame"
    );

    let cbv_total = STATS.cbv_total.swap(0, Ordering::Relaxed) as f64 / denom;
    let cbv_past = STATS.cbv_past_size.swap(0, Ordering::Relaxed) as f64 / denom;
    let cbv_past_256 = STATS.cbv_past_256.swap(0, Ordering::Relaxed) as f64 / denom;
    let cbv_dyn = STATS.cbv_dynamic_idx.swap(0, Ordering::Relaxed) as f64 / denom;
    let oob_sites = oob_seen().lock().unwrap_or_else(|p| p.into_inner()).len();
    let dyn_sites = dyn_seen().lock().unwrap_or_else(|p| p.into_inner()).len();

    tracing::debug!(
        cbv_per_frame = format_args!("{cbv_total:.0}"),
        past_size = format_args!("{cbv_past:.1}"),
        past_256 = format_args!("{cbv_past_256:.1}"),
        dynamic_indexed = format_args!("{cbv_dyn:.1}"),
        oob_sites,
        dyn_sites,
        "constcheck bounds summary per frame"
    );
}
