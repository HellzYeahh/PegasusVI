//! Thread-local handoff of engine-known root SRV byte sizes.
//!
//! D3D12.X root descriptor binds carry only a GPU virtual address without a
//! byte length, which otherwise forces full-tail buffer synchronization. When
//! `apps/pegasus/src/pieces.rs` hooks the title's graphics and compute root
//! view setters, each setter deposits `(gpu_va, byte_len)` into a per-thread
//! graphics or compute slot via [`learned`]. The subsequent SRV bind on the
//! same thread consumes that hint via [`bound`] (provided it was recorded in
//! the current or immediately preceding frame), bounding VRAM synchronization
//! to the exact byte range.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Single-frame thread-local byte-length hint from an engine root-view setter.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SizeHint {
    va: u64,
    bytes: u64,
    frame: u64,
}

/// Separate graphics and compute thread-local hint slots.
struct ThreadHintSlots {
    graphics: Cell<Option<SizeHint>>,
    compute: Cell<Option<SizeHint>>,
}

impl ThreadHintSlots {
    const fn empty() -> Self {
        Self {
            graphics: Cell::new(None),
            compute: Cell::new(None),
        }
    }

    #[inline]
    fn slot(&self, is_compute: bool) -> &Cell<Option<SizeHint>> {
        if is_compute {
            &self.compute
        } else {
            &self.graphics
        }
    }
}

static HOOKS_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TLS_HINTS: ThreadHintSlots = const { ThreadHintSlots::empty() };
}

/// Marks the title's root-view setter hooks as active so [`bound`] consumes TLS hints.
pub fn note_hooked() {
    HOOKS_ACTIVE.store(true, Ordering::Relaxed);
}

/// Reports whether the engine root-view setter hooks have been installed.
#[cfg(feature = "diagnostics")]
pub(crate) fn hook_installed() -> bool {
    HOOKS_ACTIVE.load(Ordering::Relaxed)
}

/// Deposits an engine-known `(gpu_va, byte_len)` pair into this thread's
/// graphics (`is_compute == false`) or compute (`is_compute == true`) slot.
pub fn learned(is_compute: bool, gpu_va: u64, byte_len: u64) {
    if gpu_va == 0 {
        return;
    }
    let next = SizeHint {
        va: gpu_va,
        bytes: byte_len,
        frame: crate::frame::frame_index(),
    };
    let prior = TLS_HINTS.with(|slots| slots.slot(is_compute).replace(Some(next)));

    #[cfg(feature = "diagnostics")]
    telemetry::on_hint_stored(gpu_va, byte_len, prior.is_some());
    #[cfg(not(feature = "diagnostics"))]
    let _ = prior;
}

/// Consumes a matching thread-local root SRV byte length for `gpu_va` when hooks
/// are active. Always returns `None` for UAV binds, null addresses, disabled hooks,
/// or stale (>1 frame old) hints.
pub(crate) fn bound(is_compute: bool, is_uav: bool, param_slot: u32, gpu_va: u64) -> Option<u64> {
    if !HOOKS_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let matched = if is_uav || gpu_va == 0 {
        None
    } else {
        take_fresh_hint(is_compute, gpu_va, crate::frame::frame_index())
    };

    #[cfg(feature = "diagnostics")]
    telemetry::on_bind_observed(is_compute, is_uav, param_slot, gpu_va, matched);
    #[cfg(not(feature = "diagnostics"))]
    let _ = param_slot;

    matched
}

fn take_fresh_hint(is_compute: bool, gpu_va: u64, current_frame: u64) -> Option<u64> {
    TLS_HINTS.with(|slots| {
        let cell = slots.slot(is_compute);
        let hint = cell.get()?;
        if hint.va != gpu_va || current_frame.saturating_sub(hint.frame) > 1 {
            return None;
        }
        cell.set(None);
        (hint.bytes != 0).then_some(hint.bytes)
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
    if HOOKS_ACTIVE.load(Ordering::Relaxed) {
        telemetry::on_draw_usage(is_uav, gpu_va, declared_bytes, synced_bytes, tail_bytes);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn taken_exact(span_count: usize, copied_bytes: u64, busy_bytes: u64, elapsed_us: u64) {
    telemetry::on_exact_sync(span_count, copied_bytes, busy_bytes, elapsed_us);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    if HOOKS_ACTIVE.load(Ordering::Relaxed) {
        telemetry::log_summary(frame_count);
    }
}

#[cfg(feature = "diagnostics")]
mod telemetry {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static STORED_COUNT: AtomicU64 = AtomicU64::new(0);
    static OVERWRITTEN_COUNT: AtomicU64 = AtomicU64::new(0);
    static KNOWN_VA_SIZES: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
    static AGGREGATE: Mutex<Option<RootSizeMetrics>> = Mutex::new(None);

    #[derive(Default)]
    struct SlotTally {
        tls_hit: u64,
        fallback: u64,
        null_addr: u64,
        history_hit: u64,
    }

    #[derive(Default)]
    struct AccessTally {
        sized_count: u64,
        declared_sum: u64,
        synced_sum: u64,
        min_declared: u64,
        max_declared: u64,
        unsized_count: u64,
        unsized_synced_sum: u64,
    }

    #[derive(Clone, Copy)]
    struct PeakOverrun {
        va: u64,
        declared: u64,
        tail: u64,
    }

    impl PeakOverrun {
        fn overflow(self) -> u64 {
            self.declared.saturating_sub(self.tail)
        }
    }

    #[derive(Default)]
    struct RootSizeMetrics {
        slots: BTreeMap<(bool, bool, u32), SlotTally>,
        access: [AccessTally; 2],
        overruns: u64,
        worst_overrun: Option<PeakOverrun>,
        exact_spans: u64,
        exact_copied: u64,
        exact_busy_skipped: u64,
        exact_us: u64,
    }

    pub(super) fn on_hint_stored(va: u64, byte_len: u64, displaced: bool) {
        STORED_COUNT.fetch_add(1, Ordering::Relaxed);
        if displaced {
            OVERWRITTEN_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        let mut guard = KNOWN_VA_SIZES.lock().unwrap_or_else(|e| e.into_inner());
        guard.get_or_insert_with(HashMap::new).insert(va, byte_len);
    }

    fn va_seen_before(va: u64) -> bool {
        let guard = KNOWN_VA_SIZES.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().is_some_and(|m| m.contains_key(&va))
    }

    pub(super) fn on_bind_observed(
        compute: bool,
        uav: bool,
        param_slot: u32,
        va: u64,
        resolved: Option<u64>,
    ) {
        let in_history = va != 0 && resolved.is_none() && va_seen_before(va);
        let mut guard = AGGREGATE.lock().unwrap_or_else(|e| e.into_inner());
        let metrics = guard.get_or_insert_with(RootSizeMetrics::default);
        let tally = metrics.slots.entry((compute, uav, param_slot)).or_default();
        if va == 0 {
            tally.null_addr += 1;
        } else if resolved.is_some() {
            tally.tls_hit += 1;
        } else {
            tally.fallback += 1;
            if in_history {
                tally.history_hit += 1;
            }
        }
    }

    pub(super) fn on_draw_usage(uav: bool, va: u64, declared: u64, synced: u64, tail: u64) {
        let mut guard = AGGREGATE.lock().unwrap_or_else(|e| e.into_inner());
        let metrics = guard.get_or_insert_with(RootSizeMetrics::default);
        let bucket = &mut metrics.access[usize::from(uav)];
        if declared == 0 {
            bucket.unsized_count += 1;
            bucket.unsized_synced_sum += synced;
            return;
        }
        bucket.min_declared = if bucket.sized_count == 0 {
            declared
        } else {
            bucket.min_declared.min(declared)
        };
        bucket.max_declared = bucket.max_declared.max(declared);
        bucket.sized_count += 1;
        bucket.declared_sum += declared;
        bucket.synced_sum += synced;

        if declared > tail {
            metrics.overruns += 1;
            let sample = PeakOverrun { va, declared, tail };
            if metrics
                .worst_overrun
                .is_none_or(|prev| sample.overflow() > prev.overflow())
            {
                metrics.worst_overrun = Some(sample);
            }
        }
    }

    pub(super) fn on_exact_sync(spans: usize, copied: u64, busy_skipped: u64, elapsed_us: u64) {
        let mut guard = AGGREGATE.lock().unwrap_or_else(|e| e.into_inner());
        let metrics = guard.get_or_insert_with(RootSizeMetrics::default);
        metrics.exact_spans += spans as u64;
        metrics.exact_copied += copied;
        metrics.exact_busy_skipped += busy_skipped;
        metrics.exact_us += elapsed_us;
    }

    pub(super) fn log_summary(frame_count: f64) {
        let tracked_vas = KNOWN_VA_SIZES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, HashMap::len);
        let data = AGGREGATE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();

        let captured = STORED_COUNT.swap(0, Ordering::Relaxed) as f64 / frame_count;
        let clobbered = OVERWRITTEN_COUNT.swap(0, Ordering::Relaxed) as f64 / frame_count;
        let mb_pf = |bytes: u64| bytes as f64 / (1_000_000.0 * frame_count);

        tracing::debug!(
            "  rootsize summary: {captured:.0}/frame hints captured, \
             {clobbered:.1}/frame overwritten unused, {tracked_vas} distinct VAs tracked"
        );

        for (&(is_cs, is_uav, slot), t) in &data.slots {
            let domain = if is_cs { "compute" } else { "graphics" };
            let kind = if is_uav { "UAV" } else { "SRV" };
            tracing::debug!(
                "  rootsize bind [{domain} {kind} param={slot}]: \
                 {:.1}/frame sized, {:.1}/frame fallback ({:.1}/frame va-history hit), {:.1}/frame null",
                t.tls_hit as f64 / frame_count,
                t.fallback as f64 / frame_count,
                t.history_hit as f64 / frame_count,
                t.null_addr as f64 / frame_count,
            );
        }

        for (label, u) in [("SRV", &data.access[0]), ("UAV", &data.access[1])] {
            tracing::debug!(
                "  rootsize draw [{label}]: {:.1}/frame sized (declared {:.3} MB/frame, \
                 range {}..={} B, synced {:.3} MB/frame); {:.1}/frame unsized (synced {:.3} MB/frame)",
                u.sized_count as f64 / frame_count,
                mb_pf(u.declared_sum),
                u.min_declared,
                u.max_declared,
                mb_pf(u.synced_sum),
                u.unsized_count as f64 / frame_count,
                mb_pf(u.unsized_synced_sum),
            );
        }

        tracing::debug!(
            "  rootsize exact sync: {:.1} spans/frame, {:.3} MB/frame copied in {:.2} ms/frame, \
             {:.3} MB/frame deferred (GPU busy)",
            data.exact_spans as f64 / frame_count,
            mb_pf(data.exact_copied),
            data.exact_us as f64 / (1_000.0 * frame_count),
            mb_pf(data.exact_busy_skipped),
        );

        match data.worst_overrun {
            Some(peak) => tracing::debug!(
                "  rootsize bounds overruns: {} total; max {:#x} B declared at {:#x} with {:#x} B remaining",
                data.overruns,
                peak.declared,
                peak.va,
                peak.tail,
            ),
            None => tracing::debug!("  rootsize bounds overruns: none"),
        }
    }
}

// Unit coverage for thread-local root size hint handoff.
#[cfg(test)]
mod unit_tests {
    use super::{SizeHint, TLS_HINTS, take_fresh_hint};

    #[test]
    fn hints_are_single_use_and_isolated_by_pipeline_domain() {
        TLS_HINTS.with(|slots| {
            slots.graphics.set(Some(SizeHint {
                va: 0x1000_0000,
                bytes: 4096,
                frame: 10,
            }));
            slots.compute.set(Some(SizeHint {
                va: 0x2000_0000,
                bytes: 8192,
                frame: 10,
            }));
        });

        assert_eq!(take_fresh_hint(false, 0x9999, 10), None);
        assert_eq!(take_fresh_hint(false, 0x1000_0000, 12), None);
        assert_eq!(take_fresh_hint(false, 0x1000_0000, 11), Some(4096));
        assert_eq!(take_fresh_hint(false, 0x1000_0000, 11), None);
        assert_eq!(take_fresh_hint(true, 0x2000_0000, 10), Some(8192));
    }

    #[test]
    fn zero_byte_hint_is_consumed_and_returns_none() {
        TLS_HINTS.with(|slots| {
            slots.graphics.set(Some(SizeHint {
                va: 0x4000,
                bytes: 0,
                frame: 5,
            }));
        });
        assert_eq!(take_fresh_hint(false, 0x4000, 5), None);
        TLS_HINTS.with(|slots| assert!(slots.graphics.get().is_none()));
    }
}
