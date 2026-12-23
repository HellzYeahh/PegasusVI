//! Constant-table fills deferred to command-list close.
//!
//! Offloads constant-buffer copies sourced from the GPU-immutable transient
//! execute-read pool from the serialized submission thread onto the worker
//! thread closing the recording command list (`HostList::close`). Fills from
//! outside that pool remain ordinary submission-time steps.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "diagnostics")]
struct CloseTelemetry {
    closed_fills: AtomicU64,
    closed_bytes: AtomicU64,
    closed_us: AtomicU64,
    close_batches: AtomicU64,
    deferred_non_transient: AtomicU64,
    deferred_total: AtomicU64,
    deferred_bytes: AtomicU64,
    unclosed_fallbacks: AtomicU64,
    verified_fills: AtomicU64,
    mismatch_fills: AtomicU64,
    mismatch_bytes: AtomicU64,
}

#[cfg(feature = "diagnostics")]
impl CloseTelemetry {
    const fn zero() -> Self {
        Self {
            closed_fills: AtomicU64::new(0),
            closed_bytes: AtomicU64::new(0),
            closed_us: AtomicU64::new(0),
            close_batches: AtomicU64::new(0),
            deferred_non_transient: AtomicU64::new(0),
            deferred_total: AtomicU64::new(0),
            deferred_bytes: AtomicU64::new(0),
            unclosed_fallbacks: AtomicU64::new(0),
            verified_fills: AtomicU64::new(0),
            mismatch_fills: AtomicU64::new(0),
            mismatch_bytes: AtomicU64::new(0),
        }
    }
}

#[cfg(feature = "diagnostics")]
static CLOSE_TELEMETRY: CloseTelemetry = CloseTelemetry::zero();

#[derive(Clone, Copy)]
struct PendingConstantCopy {
    scratch_dst: usize,
    title_src: usize,
    byte_len: usize,
}

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct CapturedAuditEntry {
    title_src: usize,
    byte_len: usize,
    snapshot_offset: usize,
}

/// Per-list queue of constant-table copies eligible to execute on command-list close.
#[derive(Default)]
pub(crate) struct CloseWork {
    pending: Vec<PendingConstantCopy>,
    #[cfg(feature = "diagnostics")]
    audit_bytes: Vec<u8>,
    #[cfg(feature = "diagnostics")]
    audit_entries: Vec<CapturedAuditEntry>,
}

impl CloseWork {
    /// Captures a `StepSource::TableFill` copy for execution at list close if its
    /// source range sits entirely inside the execute-read transient pool.
    ///
    /// Returns `true` when deferred to list close, or `false` if the caller
    /// should retain it as a regular submission-time step.
    pub(crate) fn hold(
        &mut self,
        scratch_dst: usize,
        title_src: usize,
        byte_len: usize,
        producer: crate::host::StepSource,
    ) -> bool {
        if producer != crate::host::StepSource::TableFill {
            return false;
        }
        if !crate::regions::in_execute_read(title_src, byte_len) {
            #[cfg(feature = "diagnostics")]
            {
                CLOSE_TELEMETRY
                    .deferred_non_transient
                    .fetch_add(1, Ordering::Relaxed);
                CLOSE_TELEMETRY
                    .deferred_total
                    .fetch_add(1, Ordering::Relaxed);
                CLOSE_TELEMETRY
                    .deferred_bytes
                    .fetch_add(byte_len as u64, Ordering::Relaxed);
            }
            return false;
        }
        self.pending.push(PendingConstantCopy {
            scratch_dst,
            title_src,
            byte_len,
        });
        true
    }

    /// Executes every queued close-time constant copy on the current thread.
    ///
    /// `at_list_close` distinguishes normal recording-thread close execution
    /// (`true`) from submission-thread fallback for lists submitted without close (`false`).
    pub(crate) fn run(&mut self, at_list_close: bool) {
        if self.is_empty() {
            return;
        }
        let _tracy = pegasus_tracy::zone!("list: close-time constant fills");
        #[cfg(feature = "diagnostics")]
        let started_at = std::time::Instant::now();

        for job in &self.pending {
            let step_guard = crate::safecopy::begin_step();
            #[cfg(feature = "diagnostics")]
            {
                let base_off = self.audit_bytes.len();
                self.audit_bytes.resize(base_off + job.byte_len, 0);
                crate::host::copy_mapped(
                    self.audit_bytes[base_off..].as_mut_ptr(),
                    job.title_src as *const u8,
                    job.byte_len,
                    false,
                );
                // SAFETY: `scratch_dst` is the list's valid mapped scratch buffer
                // for `byte_len` bytes, disjoint from `self.audit_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.audit_bytes[base_off..].as_ptr(),
                        job.scratch_dst as *mut u8,
                        job.byte_len,
                    );
                }
                self.audit_entries.push(CapturedAuditEntry {
                    title_src: job.title_src,
                    byte_len: job.byte_len,
                    snapshot_offset: base_off,
                });
                crate::safecopy::count_step(
                    crate::host::StepSource::TableFill,
                    step_guard.first_read(),
                    job.byte_len,
                );
                if at_list_close {
                    CLOSE_TELEMETRY
                        .closed_bytes
                        .fetch_add(job.byte_len as u64, Ordering::Relaxed);
                } else {
                    CLOSE_TELEMETRY
                        .deferred_bytes
                        .fetch_add(job.byte_len as u64, Ordering::Relaxed);
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            crate::host::copy_mapped(
                job.scratch_dst as *mut u8,
                job.title_src as *const u8,
                job.byte_len,
                false,
            );
            let _ = step_guard;
        }

        #[cfg(feature = "diagnostics")]
        {
            let batch_count = self.pending.len() as u64;
            if at_list_close {
                CLOSE_TELEMETRY
                    .closed_fills
                    .fetch_add(batch_count, Ordering::Relaxed);
                CLOSE_TELEMETRY
                    .close_batches
                    .fetch_add(1, Ordering::Relaxed);
                CLOSE_TELEMETRY
                    .closed_us
                    .fetch_add(started_at.elapsed().as_micros() as u64, Ordering::Relaxed);
            } else {
                CLOSE_TELEMETRY
                    .unclosed_fallbacks
                    .fetch_add(batch_count, Ordering::Relaxed);
                CLOSE_TELEMETRY
                    .deferred_total
                    .fetch_add(batch_count, Ordering::Relaxed);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = at_list_close;

        self.pending.clear();
    }

    /// Diagnostics verification run at submission time: re-reads each close-filled
    /// source range and checks for unexpected post-close mutation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn check_fills(&mut self) {
        if self.audit_entries.is_empty() {
            return;
        }
        static WARN_BUDGET: AtomicU64 = AtomicU64::new(0);
        let mut live_copy: Vec<u8> = Vec::new();
        for entry in &self.audit_entries {
            live_copy.clear();
            live_copy.resize(entry.byte_len, 0);
            let step_guard = crate::safecopy::begin_step();
            crate::host::copy_mapped(
                live_copy.as_mut_ptr(),
                entry.title_src as *const u8,
                entry.byte_len,
                false,
            );
            drop(step_guard);
            CLOSE_TELEMETRY
                .verified_fills
                .fetch_add(1, Ordering::Relaxed);

            let captured =
                &self.audit_bytes[entry.snapshot_offset..entry.snapshot_offset + entry.byte_len];
            if captured != live_copy.as_slice() {
                let mut diff_count = 0usize;
                let mut first_diff = None;
                for (offset, (&a, &b)) in captured.iter().zip(live_copy.iter()).enumerate() {
                    if a != b {
                        diff_count += 1;
                        if first_diff.is_none() {
                            first_diff = Some(offset);
                        }
                    }
                }
                CLOSE_TELEMETRY
                    .mismatch_fills
                    .fetch_add(1, Ordering::Relaxed);
                CLOSE_TELEMETRY
                    .mismatch_bytes
                    .fetch_add(diff_count as u64, Ordering::Relaxed);
                if WARN_BUDGET.fetch_add(1, Ordering::Relaxed) < 16 {
                    let first_at = first_diff.unwrap_or(0);
                    let region_label =
                        crate::regions::describe(crate::regions::base_of(entry.title_src));
                    tracing::warn!(
                        "close-time constant fill mismatch at {:#x}+{:#x}: {diff_count} bytes changed (first +{first_at:#x}, {region_label})",
                        entry.title_src,
                        entry.byte_len,
                    );
                }
            }
        }
        self.audit_bytes.clear();
        self.audit_entries.clear();
    }

    /// Returns `true` when no close-time copies are pending.
    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Clears buffers while preserving backing capacity across command-list reuse.
    pub(crate) fn clear_for_reuse(&mut self) {
        use crate::host::ClearKeepingRoom as _;
        self.pending.clear_keeping_room();
        #[cfg(feature = "diagnostics")]
        {
            self.audit_bytes.clear_keeping_room();
            self.audit_entries.clear_keeping_room();
        }
    }
}

/// Emits a per-frame diagnostics summary of close-time vs. submission-time constant fills.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    let take_rate = |ctr: &AtomicU64| ctr.swap(0, Ordering::Relaxed) as f64 / frames;
    let tel = &CLOSE_TELEMETRY;
    // Every counter is emptied for this period before the quiet check, so a
    // period with no fills clears them all and none carries into the next.
    let [
        done_n,
        left_n,
        done_b,
        done_us,
        batches,
        left_b,
        non_trans,
        unclosed,
        verified,
        diff_n,
        diff_b,
    ] = [
        &tel.closed_fills,
        &tel.deferred_total,
        &tel.closed_bytes,
        &tel.closed_us,
        &tel.close_batches,
        &tel.deferred_bytes,
        &tel.deferred_non_transient,
        &tel.unclosed_fallbacks,
        &tel.verified_fills,
        &tel.mismatch_fills,
        &tel.mismatch_bytes,
    ]
    .map(take_rate);
    if done_n + left_n == 0.0 {
        return;
    }
    let (done_mb, done_ms, left_mb) = (done_b / 1e6, done_us / 1e3, left_b / 1e6);
    tracing::debug!(
        "  close-time table fills/frame: {done_n:.0} on close ({done_mb:.2} MB, {done_ms:.2} ms across {batches:.0} closes) | {left_n:.0} at submit ({left_mb:.2} MB; non-transient {non_trans:.0}, unclosed {unclosed:.0}) | audit {verified:.0} checked, {diff_n:.1} changed ({diff_b:.0} B)"
    );
}
