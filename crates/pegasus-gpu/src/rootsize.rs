//! Thread-local propagation of engine-known root SRV byte lengths.
//!
//! Console root descriptor binds carry only a GPU virtual address, forcing conservative
//! full-tail buffer synchronization by default. When the launcher hooks the title's
//! graphics/compute root-view setters (`apps/pegasus/src/pieces.rs`), each setter records
//! the `(address, byte_length)` pair on the calling thread via [`learned`]. The immediately
//! following SRV bind on the same thread and pipeline domain consumes that hint via [`bound`]
//! (within the current or immediately preceding frame), allowing exact byte-range refreshes
//! instead of scanning the entire remainder of the backing buffer.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "diagnostics")]
use std::collections::{BTreeMap, HashMap};
#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;

/// Pipeline domain distinguishing graphics vs. compute root-view setter slots.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Domain {
    Graphics = 0,
    Compute = 1,
}

impl Domain {
    #[inline]
    fn from_flag(is_compute: bool) -> usize {
        if is_compute {
            Self::Compute as usize
        } else {
            Self::Graphics as usize
        }
    }
}

/// Pending byte-length hint handed off from a hooked engine setter to the next bind.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PendingSizeHint {
    gpu_va: u64,
    byte_len: u64,
    recorded_frame: u64,
}

static SETTER_HOOKS_ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static PENDING_HINTS: [Cell<Option<PendingSizeHint>>; 2] = const { [Cell::new(None), Cell::new(None)] };
}

/// Enables thread-local consumption of root view byte lengths supplied by setter hooks.
pub fn note_hooked() {
    SETTER_HOOKS_ENABLED.store(true, Ordering::Relaxed);
}

/// Returns whether the title's root-view setter hooks are currently active.
#[cfg(feature = "diagnostics")]
pub(crate) fn hook_installed() -> bool {
    SETTER_HOOKS_ENABLED.load(Ordering::Relaxed)
}

/// Records an engine-supplied `(gpu_va, byte_len)` hint on the active thread for `is_compute`
/// (true = compute setter, false = graphics setter).
pub fn learned(is_compute: bool, gpu_va: u64, byte_len: u64) {
    if gpu_va == 0 {
        return;
    }
    let current_frame = crate::frame::frame_index();
    let incoming = PendingSizeHint {
        gpu_va,
        byte_len,
        recorded_frame: current_frame,
    };
    let domain_idx = Domain::from_flag(is_compute);
    let displaced = PENDING_HINTS.with(|slots| slots[domain_idx].replace(Some(incoming)));

    #[cfg(feature = "diagnostics")]
    diag::record_hint(gpu_va, byte_len, displaced.is_some());
    #[cfg(not(feature = "diagnostics"))]
    let _ = displaced;
}

/// Attempts to consume a thread-local size hint for a root descriptor bind at `param_slot`.
///
/// Always returns `None` when hooks are inactive, for UAV binds, for null addresses,
/// or when no matching non-zero hint was stored on this thread in the current or previous frame.
pub(crate) fn bound(is_compute: bool, is_uav: bool, param_slot: u32, gpu_va: u64) -> Option<u64> {
    if !SETTER_HOOKS_ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    let resolved = if is_uav || gpu_va == 0 {
        None
    } else {
        consume_matching_hint(is_compute, gpu_va, crate::frame::frame_index())
    };

    #[cfg(feature = "diagnostics")]
    diag::record_bind(is_compute, is_uav, param_slot, gpu_va, resolved);
    #[cfg(not(feature = "diagnostics"))]
    let _ = param_slot;

    resolved
}

fn consume_matching_hint(compute: bool, address: u64, now_frame: u64) -> Option<u64> {
    let domain_idx = Domain::from_flag(compute);
    PENDING_HINTS.with(|slots| {
        let slot_cell = &slots[domain_idx];
        let hint = slot_cell.get()?;
        let fresh_enough = now_frame.saturating_sub(hint.recorded_frame) <= 1;
        if hint.gpu_va != address || !fresh_enough {
            return None;
        }
        slot_cell.set(None);
        (hint.byte_len > 0).then_some(hint.byte_len)
    })
}

#[cfg(feature = "diagnostics")]
pub(crate) fn used(
    is_uav: bool,
    gpu_va: u64,
    declared_bytes: u64,
    synced_bytes: u64,
    tail_bytes: u64,
) {
    if !SETTER_HOOKS_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    diag::record_usage(is_uav, gpu_va, declared_bytes, synced_bytes, tail_bytes);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn taken_exact(span_count: usize, copied_bytes: u64, busy_bytes: u64, elapsed_us: u64) {
    diag::record_exact_copy(span_count, copied_bytes, busy_bytes, elapsed_us);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    if !SETTER_HOOKS_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    diag::emit_report(frame_count);
}

#[cfg(feature = "diagnostics")]
mod diag {
    use super::*;

    static HINTS_STORED: AtomicU64 = AtomicU64::new(0);
    static HINTS_CLOBBERED: AtomicU64 = AtomicU64::new(0);
    static SEEN_BY_VA: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
    static METRICS: Mutex<Option<TelemetryBucket>> = Mutex::new(None);

    #[derive(Default)]
    struct BindCounters {
        matched_tls: u64,
        unmatched: u64,
        null_va: u64,
        would_match_va_map: u64,
    }

    #[derive(Default)]
    struct UsageCounters {
        sized_draws: u64,
        declared_bytes: u64,
        synced_bytes: u64,
        min_bytes: u64,
        max_bytes: u64,
        unsized_draws: u64,
        unsized_synced_bytes: u64,
    }

    #[derive(Clone, Copy)]
    struct BoundsOverrun {
        gpu_va: u64,
        declared_len: u64,
        remaining: u64,
    }

    impl BoundsOverrun {
        fn excess(self) -> u64 {
            self.declared_len.saturating_sub(self.remaining)
        }
    }

    #[derive(Default)]
    struct TelemetryBucket {
        per_slot: BTreeMap<(bool, bool, u32), BindCounters>,
        per_access: [UsageCounters; 2],
        overrun_count: u64,
        largest_overrun: Option<BoundsOverrun>,
        exact_spans: u64,
        exact_copied_bytes: u64,
        exact_skipped_busy_bytes: u64,
        exact_elapsed_us: u64,
    }

    pub(super) fn record_hint(va: u64, byte_len: u64, replaced_prior: bool) {
        HINTS_STORED.fetch_add(1, Ordering::Relaxed);
        if replaced_prior {
            HINTS_CLOBBERED.fetch_add(1, Ordering::Relaxed);
        }
        let mut table = SEEN_BY_VA.lock().unwrap_or_else(|p| p.into_inner());
        table.get_or_insert_with(HashMap::new).insert(va, byte_len);
    }

    fn known_in_va_history(va: u64) -> bool {
        let table = SEEN_BY_VA.lock().unwrap_or_else(|p| p.into_inner());
        table.as_ref().is_some_and(|map| map.contains_key(&va))
    }

    pub(super) fn record_bind(compute: bool, uav: bool, slot: u32, va: u64, matched: Option<u64>) {
        let legacy_hit = va != 0 && matched.is_none() && known_in_va_history(va);
        let mut guard = METRICS.lock().unwrap_or_else(|p| p.into_inner());
        let bucket = guard.get_or_insert_with(TelemetryBucket::default);
        let entry = bucket.per_slot.entry((compute, uav, slot)).or_default();
        if va == 0 {
            entry.null_va += 1;
        } else if matched.is_some() {
            entry.matched_tls += 1;
        } else {
            entry.unmatched += 1;
            if legacy_hit {
                entry.would_match_va_map += 1;
            }
        }
    }

    pub(super) fn record_usage(uav: bool, va: u64, declared: u64, synced: u64, remaining: u64) {
        let mut guard = METRICS.lock().unwrap_or_else(|p| p.into_inner());
        let bucket = guard.get_or_insert_with(TelemetryBucket::default);
        let stats = &mut bucket.per_access[usize::from(uav)];
        if declared == 0 {
            stats.unsized_draws += 1;
            stats.unsized_synced_bytes += synced;
            return;
        }
        if stats.sized_draws == 0 {
            stats.min_bytes = declared;
        } else {
            stats.min_bytes = stats.min_bytes.min(declared);
        }
        stats.max_bytes = stats.max_bytes.max(declared);
        stats.sized_draws += 1;
        stats.declared_bytes += declared;
        stats.synced_bytes += synced;

        if declared > remaining {
            bucket.overrun_count += 1;
            let candidate = BoundsOverrun {
                gpu_va: va,
                declared_len: declared,
                remaining,
            };
            let replace = match bucket.largest_overrun {
                None => true,
                Some(prev) => candidate.excess() > prev.excess(),
            };
            if replace {
                bucket.largest_overrun = Some(candidate);
            }
        }
    }

    pub(super) fn record_exact_copy(spans: usize, copied: u64, skipped_busy: u64, elapsed_us: u64) {
        let mut guard = METRICS.lock().unwrap_or_else(|p| p.into_inner());
        let bucket = guard.get_or_insert_with(TelemetryBucket::default);
        bucket.exact_spans += spans as u64;
        bucket.exact_copied_bytes += copied;
        bucket.exact_skipped_busy_bytes += skipped_busy;
        bucket.exact_elapsed_us += elapsed_us;
    }

    pub(super) fn emit_report(frame_count: f64) {
        let distinct_vas = SEEN_BY_VA
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map_or(0, HashMap::len);
        let snapshot = METRICS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
            .unwrap_or_default();

        let stored_per_frame = HINTS_STORED.swap(0, Ordering::Relaxed) as f64 / frame_count;
        let clobbered_per_frame = HINTS_CLOBBERED.swap(0, Ordering::Relaxed) as f64 / frame_count;
        let to_mb_per_frame = |bytes: u64| bytes as f64 / (1_000_000.0 * frame_count);

        tracing::debug!(
            "  rootsize summary: {stored_per_frame:.0}/frame hints captured, \
             {clobbered_per_frame:.1}/frame overwritten unused, {distinct_vas} distinct VAs tracked"
        );

        for (&(is_compute, is_uav, param_slot), counts) in &snapshot.per_slot {
            let domain_label = if is_compute { "compute" } else { "graphics" };
            let access_label = if is_uav { "UAV" } else { "SRV" };
            tracing::debug!(
                "  rootsize bind [{domain_label} {access_label} param={param_slot}]: \
                 {:.1}/frame sized, {:.1}/frame fallback ({:.1}/frame va-history hit), {:.1}/frame null",
                counts.matched_tls as f64 / frame_count,
                counts.unmatched as f64 / frame_count,
                counts.would_match_va_map as f64 / frame_count,
                counts.null_va as f64 / frame_count,
            );
        }

        for (access_label, usage) in [
            ("SRV", &snapshot.per_access[0]),
            ("UAV", &snapshot.per_access[1]),
        ] {
            tracing::debug!(
                "  rootsize draw [{access_label}]: {:.1}/frame sized (declared {:.3} MB/frame, \
                 range {}..={} B, synced {:.3} MB/frame); {:.1}/frame unsized (synced {:.3} MB/frame)",
                usage.sized_draws as f64 / frame_count,
                to_mb_per_frame(usage.declared_bytes),
                usage.min_bytes,
                usage.max_bytes,
                to_mb_per_frame(usage.synced_bytes),
                usage.unsized_draws as f64 / frame_count,
                to_mb_per_frame(usage.unsized_synced_bytes),
            );
        }

        tracing::debug!(
            "  rootsize exact sync: {:.1} spans/frame, {:.3} MB/frame copied in {:.2} ms/frame, \
             {:.3} MB/frame deferred (GPU busy)",
            snapshot.exact_spans as f64 / frame_count,
            to_mb_per_frame(snapshot.exact_copied_bytes),
            snapshot.exact_elapsed_us as f64 / (1_000.0 * frame_count),
            to_mb_per_frame(snapshot.exact_skipped_busy_bytes),
        );

        if let Some(peak) = snapshot.largest_overrun {
            tracing::debug!(
                "  rootsize bounds overruns: {} total; max {:#x} B declared at {:#x} with {:#x} B remaining",
                snapshot.overrun_count,
                peak.declared_len,
                peak.gpu_va,
                peak.remaining,
            );
        } else {
            tracing::debug!("  rootsize bounds overruns: none");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_local_hint_consumes_once_and_separates_domains() {
        PENDING_HINTS.with(|slots| {
            slots[0].set(None);
            slots[1].set(None);
        });

        let gfx_hint = PendingSizeHint {
            gpu_va: 0x1000_0000,
            byte_len: 4096,
            recorded_frame: 10,
        };
        let cs_hint = PendingSizeHint {
            gpu_va: 0x2000_0000,
            byte_len: 8192,
            recorded_frame: 10,
        };
        PENDING_HINTS.with(|slots| {
            slots[Domain::from_flag(false)].set(Some(gfx_hint));
            slots[Domain::from_flag(true)].set(Some(cs_hint));
        });

        // Wrong VA leaves the pending hint intact.
        assert_eq!(consume_matching_hint(false, 0x9999, 10), None);
        // Too-old frame (>1 frame later) rejects without consuming.
        assert_eq!(consume_matching_hint(false, 0x1000_0000, 12), None);
        // Same or next frame consumes cleanly and returns byte_len.
        assert_eq!(consume_matching_hint(false, 0x1000_0000, 11), Some(4096));
        // Second consumption returns None.
        assert_eq!(consume_matching_hint(false, 0x1000_0000, 11), None);
        // Compute hint stayed isolated.
        assert_eq!(consume_matching_hint(true, 0x2000_0000, 10), Some(8192));
    }

    #[test]
    fn zero_length_hint_yields_none_after_consuming() {
        PENDING_HINTS.with(|slots| {
            slots[0].set(Some(PendingSizeHint {
                gpu_va: 0x4000,
                byte_len: 0,
                recorded_frame: 5,
            }));
        });
        assert_eq!(consume_matching_hint(false, 0x4000, 5), None);
        PENDING_HINTS.with(|slots| assert!(slots[0].get().is_none()));
    }
}
