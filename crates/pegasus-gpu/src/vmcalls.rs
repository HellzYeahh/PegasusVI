//! Timing of the layer's virtual-memory calls, split by submission phase.
//!
//! Instruments OS memory-map transitions (`GetWriteWatch`, `VirtualProtect`,
//! `VirtualQuery`, kernel title reads and writes, placeholder
//! splits, view mappings, and VEH in-place reads) partitioned by submission
//! execution phase when built with `--features diagnostics`. Compiles to
//! zero-overhead passthrough calls in standard release builds.

/// Category of virtual-memory or in-place memory operation tracked by [`timed`].
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) enum VmCall {
    /// Successful `GetWriteWatch` query.
    WriteWatch,
    /// `GetWriteWatch` call rejected (range not write-watched or spanning reservations).
    WatchFailed,
    /// `VirtualProtect` guard or unguard transition.
    ProtectCall,
    /// `VirtualQuery` address-space probe.
    QueryCall,
    /// Kernel `ReadProcessMemory` fallback read.
    KernelRead,
    /// Kernel `WriteProcessMemory` / `NtWriteVirtualMemory` write.
    KernelWrite,
    /// Runtime (`pegasus-hle` xmem) view mapping into a placeholder.
    ViewMap,
    /// Runtime view unmapping back to a placeholder.
    ViewUnmap,
    /// Successful placeholder split or coalesce.
    PlaceholderSplit,
    /// Rejected placeholder split (range already single or spanning views).
    PlaceholderSplitFailed,
    /// Direct VEH-guarded in-place read (`crate::safecopy`), avoiding a kernel call.
    InPlaceRead,
}

/// Active execution phase on a submission or recording thread.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) enum SubmitPhase {
    #[allow(dead_code)]
    NotSubmitting,
    Start,
    Prefetch,
    Refreshing,
    Snapshotting,
    BeforeCard,
    CardRun,
    CardBack,
    HeapPassing,
    RelayWaiting,
    RelayLanding,
    RefreshSingle,
    RefreshFew,
    RefreshMany,
    StepRun,
    Declaring,
}

#[cfg(feature = "diagnostics")]
mod telemetry {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;

    pub(super) const VM_KIND_COUNT: usize = 11;
    pub(super) const PHASE_COUNT: usize = 16;
    pub(super) const TRACKED_CALLER_SLOTS: usize = 4;
    pub(super) const SLOW_CALL_THRESHOLD_US: u64 = 1_000;

    pub(super) const VM_LABELS: [&str; VM_KIND_COUNT] = [
        "write-watch ok",
        "write-watch miss",
        "virtual-protect",
        "virtual-query",
        "kernel-read",
        "kernel-write",
        "xmem-map",
        "xmem-unmap",
        "placeholder-split",
        "placeholder-split-miss",
        "in-place-read",
    ];

    pub(super) const PHASE_LABELS: [&str; PHASE_COUNT] = [
        "outside-submission",
        "submit:begin",
        "submit:ask-once",
        "submit:refresh",
        "submit:snapshot",
        "submit:card-upload",
        "submit:card-wait",
        "submit:copyback",
        "record:heap-pass",
        "submit:relay-wait",
        "relay:land",
        "submit:refresh-single",
        "submit:refresh-small",
        "submit:refresh-wide",
        "submit:cpu-steps",
        "submit:declare-writes",
    ];

    pub(super) struct CallBucket {
        invocations: AtomicU64,
        total_us: AtomicU64,
        slow_invocations: AtomicU64,
        slow_us: AtomicU64,
    }

    impl CallBucket {
        const fn zero() -> Self {
            Self {
                invocations: AtomicU64::new(0),
                total_us: AtomicU64::new(0),
                slow_invocations: AtomicU64::new(0),
                slow_us: AtomicU64::new(0),
            }
        }

        pub(super) fn add(&self, elapsed_us: u64) {
            self.invocations.fetch_add(1, Ordering::Relaxed);
            self.total_us.fetch_add(elapsed_us, Ordering::Relaxed);
            if elapsed_us >= SLOW_CALL_THRESHOLD_US {
                self.slow_invocations.fetch_add(1, Ordering::Relaxed);
                self.slow_us.fetch_add(elapsed_us, Ordering::Relaxed);
            }
        }

        pub(super) fn take(&self) -> (u64, u64, u64, u64) {
            (
                self.invocations.swap(0, Ordering::Relaxed),
                self.total_us.swap(0, Ordering::Relaxed),
                self.slow_invocations.swap(0, Ordering::Relaxed),
                self.slow_us.swap(0, Ordering::Relaxed),
            )
        }
    }

    pub(super) struct OriginCounters {
        map_calls: AtomicU64,
        mapped_pages: AtomicU64,
        clear_calls: AtomicU64,
        cleared_pages: AtomicU64,
    }

    impl OriginCounters {
        const fn zero() -> Self {
            Self {
                map_calls: AtomicU64::new(0),
                mapped_pages: AtomicU64::new(0),
                clear_calls: AtomicU64::new(0),
                cleared_pages: AtomicU64::new(0),
            }
        }

        pub(super) fn record(&self, is_map: bool, pages: u64) {
            if is_map {
                self.map_calls.fetch_add(1, Ordering::Relaxed);
                self.mapped_pages.fetch_add(pages, Ordering::Relaxed);
            } else {
                self.clear_calls.fetch_add(1, Ordering::Relaxed);
                self.cleared_pages.fetch_add(pages, Ordering::Relaxed);
            }
        }

        pub(super) fn take(&self) -> (u64, u64, u64, u64) {
            (
                self.map_calls.swap(0, Ordering::Relaxed),
                self.mapped_pages.swap(0, Ordering::Relaxed),
                self.clear_calls.swap(0, Ordering::Relaxed),
                self.cleared_pages.swap(0, Ordering::Relaxed),
            )
        }
    }

    pub(super) struct VmTelemetry {
        pub(super) matrix: [[CallBucket; VM_KIND_COUNT]; PHASE_COUNT],
        pub(super) phase_wall_us: [AtomicU64; PHASE_COUNT],
        pub(super) watch_spared: [AtomicU64; PHASE_COUNT],
        pub(super) remap_views: AtomicU64,
        pub(super) remap_bytes: AtomicU64,
        pub(super) remap_us: AtomicU64,
        pub(super) map_notes: [AtomicU64; 6],
        pub(super) direct_callers: [AtomicUsize; TRACKED_CALLER_SLOTS],
        pub(super) title_image_base: AtomicUsize,
        pub(super) origins: [OriginCounters; TRACKED_CALLER_SLOTS + 2],
        pub(super) alias_blocks_released: AtomicU64,
        pub(super) alias_protects_opened: AtomicU64,
        pub(super) peak_call_us: AtomicU64,
        pub(super) peak_call_kind: AtomicU64,
    }

    impl VmTelemetry {
        const fn new() -> Self {
            Self {
                matrix: [const { [const { CallBucket::zero() }; VM_KIND_COUNT] }; PHASE_COUNT],
                phase_wall_us: [const { AtomicU64::new(0) }; PHASE_COUNT],
                watch_spared: [const { AtomicU64::new(0) }; PHASE_COUNT],
                remap_views: AtomicU64::new(0),
                remap_bytes: AtomicU64::new(0),
                remap_us: AtomicU64::new(0),
                map_notes: [const { AtomicU64::new(0) }; 6],
                direct_callers: [const { AtomicUsize::new(0) }; TRACKED_CALLER_SLOTS],
                title_image_base: AtomicUsize::new(0),
                origins: [const { OriginCounters::zero() }; TRACKED_CALLER_SLOTS + 2],
                alias_blocks_released: AtomicU64::new(0),
                alias_protects_opened: AtomicU64::new(0),
                peak_call_us: AtomicU64::new(0),
                peak_call_kind: AtomicU64::new(0),
            }
        }

        pub(super) fn intern_caller(&self, ret_addr: usize) -> usize {
            if ret_addr == 0 {
                return TRACKED_CALLER_SLOTS;
            }
            // The first slot that is free or already holds this caller.
            let claimed = self.direct_callers.iter().position(|slot| {
                let won = slot.compare_exchange(0, ret_addr, Ordering::Relaxed, Ordering::Relaxed);
                won.unwrap_or_else(|held| held) == ret_addr || won.is_ok()
            });
            claimed.unwrap_or(TRACKED_CALLER_SLOTS)
        }
    }

    pub(super) static TELEMETRY: VmTelemetry = VmTelemetry::new();

    #[derive(Clone, Copy)]
    pub(super) struct ThreadPhaseState {
        pub(super) active: u8,
        pub(super) entered_at: Option<Instant>,
    }

    thread_local! {
        pub(super) static THREAD_PHASE: Cell<ThreadPhaseState> = const {
            Cell::new(ThreadPhaseState { active: 0, entered_at: None })
        };
    }

    pub(super) fn transition_phase(next_phase: u8) -> u8 {
        let now = Instant::now();
        THREAD_PHASE.with(|cell| {
            let prev = cell.get();
            if prev.active != 0 {
                if let Some(started) = prev.entered_at {
                    let delta_us = now.saturating_duration_since(started).as_micros() as u64;
                    TELEMETRY.phase_wall_us[usize::from(prev.active)]
                        .fetch_add(delta_us, Ordering::Relaxed);
                }
            }
            cell.set(ThreadPhaseState {
                active: next_phase,
                entered_at: Some(now),
            });
            prev.active
        })
    }
}

/// Runs `op`, classifying and timing it under the current thread's [`SubmitPhase`] in diagnostics builds.
#[inline]
pub(crate) fn timed<T>(op: impl FnOnce() -> T, classify: impl FnOnce(&T) -> VmCall) -> T {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering;
        let t0 = std::time::Instant::now();
        let output = op();
        let elapsed_us = t0.elapsed().as_micros() as u64;
        let kind_idx = classify(&output) as usize;
        let phase_idx = telemetry::THREAD_PHASE.with(|cell| usize::from(cell.get().active));
        telemetry::TELEMETRY.matrix[phase_idx][kind_idx].add(elapsed_us);
        if telemetry::TELEMETRY
            .peak_call_us
            .fetch_max(elapsed_us, Ordering::Relaxed)
            < elapsed_us
        {
            telemetry::TELEMETRY
                .peak_call_kind
                .store(kind_idx as u64, Ordering::Relaxed);
        }
        output
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = classify;
        op()
    }
}

/// Counts a skipped `GetWriteWatch` call for a range already known to belong to a mapped view.
#[inline]
pub(crate) fn watch_call_spared() {
    #[cfg(feature = "diagnostics")]
    {
        let phase_idx = telemetry::THREAD_PHASE.with(|cell| usize::from(cell.get().active));
        telemetry::TELEMETRY.watch_spared[phase_idx]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Records a remapped view event and measures bookkeeping duration until the returned guard drops.
#[cfg(feature = "diagnostics")]
pub(crate) fn remapped(byte_len: usize) -> impl Drop {
    use std::sync::atomic::Ordering;
    struct RemapTimer(std::time::Instant);
    impl Drop for RemapTimer {
        fn drop(&mut self) {
            telemetry::TELEMETRY
                .remap_us
                .fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
    telemetry::TELEMETRY
        .remap_views
        .fetch_add(1, Ordering::Relaxed);
    telemetry::TELEMETRY
        .remap_bytes
        .fetch_add(byte_len as u64, Ordering::Relaxed);
    RemapTimer(std::time::Instant::now())
}

/// Records runtime mapping telemetry counters forwarded from `crate::mapping_note`.
#[cfg(feature = "diagnostics")]
pub(crate) fn mapping_note(bucket: usize, delta: u64) {
    if let Some(counter) = telemetry::TELEMETRY.map_notes.get(bucket) {
        counter.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Records an `XMemMapPhysicalPages` / scatter mapping change by caller origin.
#[cfg(feature = "diagnostics")]
pub(crate) fn mapping_change(origin: crate::MappingSource, is_map: bool, page_count: u64) {
    use std::sync::atomic::Ordering;
    let slot_idx = match origin {
        crate::MappingSource::ScatterPages => 0,
        crate::MappingSource::TitleDirect {
            return_at: call_site,
            image_base,
        } => {
            telemetry::TELEMETRY
                .title_image_base
                .store(image_base, Ordering::Relaxed);
            1 + telemetry::TELEMETRY.intern_caller(call_site)
        }
    };
    telemetry::TELEMETRY.origins[slot_idx].record(is_map, page_count);
}

/// Records guarded-block alias teardown performed during `title_memory_remapped`.
#[cfg(feature = "diagnostics")]
pub(crate) fn aliases_released(protects_opened: usize) {
    use std::sync::atomic::Ordering;
    telemetry::TELEMETRY
        .alias_blocks_released
        .fetch_add(1, Ordering::Relaxed);
    telemetry::TELEMETRY
        .alias_protects_opened
        .fetch_add(protects_opened as u64, Ordering::Relaxed);
}

/// RAII phase token that restores the thread's previous [`SubmitPhase`] on drop.
pub(crate) struct PhaseScope(#[cfg(feature = "diagnostics")] u8);

/// Enters `phase` on the current thread until the returned [`PhaseScope`] token is dropped.
#[inline]
pub(crate) fn enter(phase: SubmitPhase) -> PhaseScope {
    #[cfg(feature = "diagnostics")]
    {
        PhaseScope(telemetry::transition_phase(phase as u8))
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = phase;
        PhaseScope()
    }
}

/// Replaces the current thread's active [`SubmitPhase`] without pushing a nested scope.
#[inline]
pub(crate) fn set(phase: SubmitPhase) {
    #[cfg(feature = "diagnostics")]
    {
        let _ = telemetry::transition_phase(phase as u8);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = phase;
}

impl Drop for PhaseScope {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        {
            let _ = telemetry::transition_phase(self.0);
        }
    }
}

/// Emits a per-frame summary of VM call counts, latencies, and xmem mapping activity.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    use std::sync::atomic::Ordering;
    crate::watch::calls::report(frame_count);

    let per_frame = |raw: u64| raw as f64 / frame_count;
    let mut grand = [0u64; 4];

    for (phase_idx, phase_name) in telemetry::PHASE_LABELS.iter().enumerate() {
        let wall_us = telemetry::TELEMETRY.phase_wall_us[phase_idx].swap(0, Ordering::Relaxed);
        let spared_cnt = telemetry::TELEMETRY.watch_spared[phase_idx].swap(0, Ordering::Relaxed);
        let mut parts: Vec<String> = Vec::new();
        let mut call_us_sum = 0u64;

        for (kind_idx, kind_name) in telemetry::VM_LABELS.iter().enumerate() {
            let (calls, us, slow, slow_us) =
                telemetry::TELEMETRY.matrix[phase_idx][kind_idx].take();
            if calls == 0 {
                continue;
            }
            call_us_sum += us;
            grand[0] += calls;
            grand[1] += us;
            grand[2] += slow;
            grand[3] += slow_us;
            parts.push(format!(
                "{kind_name} {:.0} ({:.1} ms; >=1ms {:.1} / {:.1} ms)",
                per_frame(calls),
                per_frame(us) / 1e3,
                per_frame(slow),
                per_frame(slow_us) / 1e3,
            ));
        }
        if spared_cnt > 0 {
            parts.push(format!("watch-spared {:.0}", per_frame(spared_cnt)));
        }
        if wall_us == 0 && parts.is_empty() {
            continue;
        }
        let wall_text = if phase_idx == 0 {
            "wall n/a".to_owned()
        } else {
            format!("wall {:.1} ms", per_frame(wall_us) / 1e3)
        };
        let detail = if parts.is_empty() {
            String::from("none")
        } else {
            parts.join(", ")
        };
        tracing::debug!(
            "  vmcalls/frame [{phase_name}]: {wall_text}, calls {:.1} ms | {detail}",
            per_frame(call_us_sum) / 1e3,
        );
    }

    let r_views = telemetry::TELEMETRY.remap_views.swap(0, Ordering::Relaxed);
    let r_bytes = telemetry::TELEMETRY.remap_bytes.swap(0, Ordering::Relaxed);
    let r_us = telemetry::TELEMETRY.remap_us.swap(0, Ordering::Relaxed);
    tracing::debug!(
        "  vmcalls/frame remaps: {:.0} views ({:.1} MB), bookkeeping {:.1} ms",
        per_frame(r_views),
        per_frame(r_bytes) / 1e6,
        per_frame(r_us) / 1e3,
    );

    let notes: [u64; 6] =
        std::array::from_fn(|i| telemetry::TELEMETRY.map_notes[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  vmcalls/frame xmem scatter: {:.0} calls, {:.0} pages in {:.0} runs, {:.0} unchanged | splits avoided {:.0} (fallback {:.0})",
        per_frame(notes[0]),
        per_frame(notes[1]),
        per_frame(notes[2]),
        per_frame(notes[3]),
        per_frame(notes[4]),
        per_frame(notes[5]),
    );

    let img_base = telemetry::TELEMETRY
        .title_image_base
        .load(Ordering::Relaxed);
    let caller_addrs: [usize; telemetry::TRACKED_CALLER_SLOTS] =
        std::array::from_fn(|i| telemetry::TELEMETRY.direct_callers[i].load(Ordering::Relaxed));
    for (idx, origin_ctr) in telemetry::TELEMETRY.origins.iter().enumerate() {
        let (maps, mapped_pg, clears, cleared_pg) = origin_ctr.take();
        let idle = maps == 0 && clears == 0;
        if idle {
            continue;
        }
        let origin_label = if idx == 0 {
            String::from("XMemMapPhysicalPagesScatter")
        } else if let Some(&addr) = caller_addrs.get(idx - 1) {
            if img_base != 0 && addr >= img_base {
                format!("title+{:#x}", addr - img_base)
            } else {
                format!("{addr:#x}")
            }
        } else {
            format!("other title callers (>{})", telemetry::TRACKED_CALLER_SLOTS)
        };
        tracing::debug!(
            "  vmcalls/frame map-origin [{origin_label}]: map {:.0} ({:.0} pg), clear {:.0} ({:.0} pg)",
            per_frame(maps),
            per_frame(mapped_pg),
            per_frame(clears),
            per_frame(cleared_pg),
        );
    }

    let rel_blocks = telemetry::TELEMETRY
        .alias_blocks_released
        .swap(0, Ordering::Relaxed);
    let rel_opens = telemetry::TELEMETRY
        .alias_protects_opened
        .swap(0, Ordering::Relaxed);
    let peak_us = telemetry::TELEMETRY.peak_call_us.swap(0, Ordering::Relaxed);
    let peak_idx = telemetry::TELEMETRY.peak_call_kind.load(Ordering::Relaxed) as usize;
    let peak_label = telemetry::VM_LABELS
        .get(peak_idx)
        .copied()
        .unwrap_or("unknown");
    tracing::debug!(
        "  vmcalls/frame aliases released {:.0} blocks ({:.0} protects) | total {:.0} calls {:.1} ms (>=1ms {:.1} / {:.1} ms), peak {:.1} ms ({peak_label})",
        per_frame(rel_blocks),
        per_frame(rel_opens),
        per_frame(grand[0]),
        per_frame(grand[1]) / 1e3,
        per_frame(grand[2]),
        per_frame(grand[3]) / 1e3,
        peak_us as f64 / 1e3,
    );
}
