//! PegasusVI stale-descriptor lifetime diagnostic tracker.
//!
//! Tracks live resource pointers written into host D3D12 descriptor slots so
//! any resource destroyed while still referenced by a descriptor is flagged
//! immediately (and whenever a shader binding table subsequently references it).
//! Compiles down to a no-op outside `feature = "diagnostics"`.

use windows::Win32::Graphics::Direct3D12 as d3d12;

#[cfg(feature = "diagnostics")]
pub(crate) use tracker::{WHAT, gone, has_stale as stale_any, heap, listed, log_summary as line};

/// Records a descriptor write at `handle` referencing `resource` (or null).
#[inline]
pub(crate) fn wrote(
    handle: d3d12::D3D12_CPU_DESCRIPTOR_HANDLE,
    resource: Option<&d3d12::ID3D12Resource>,
    source: &'static str,
) {
    #[cfg(feature = "diagnostics")]
    tracker::record_write(handle.ptr, resource, source);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (handle, resource, source);
}

#[cfg(feature = "diagnostics")]
mod tracker {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
    use windows::core::Interface;

    use crate::host;

    /// Private-data tag attached to watched host resources.
    pub(crate) const WHAT: &str = "pegasus descriptor-referenced resource";

    const MAX_DIAG_LOGS: u64 = 600;

    #[derive(Clone, Copy)]
    struct BindingEntry {
        resource_ptr: usize,
        writer_tag: &'static str,
        written_frame: u64,
    }

    struct StaleEntry {
        desc_text: Arc<str>,
        writer_tag: &'static str,
        written_frame: u64,
        destroyed_frame: u64,
        reported_bound: bool,
    }

    #[derive(Clone, Copy)]
    struct HeapLayout {
        base_cpu: usize,
        stride: usize,
        bounds: [u32; 3],
    }

    impl HeapLayout {
        fn byte_range(&self) -> std::ops::Range<usize> {
            let span = self.stride.saturating_mul(self.bounds[2] as usize);
            self.base_cpu..self.base_cpu.saturating_add(span)
        }

        fn classify(&self, ptr: usize) -> Option<(u32, &'static str)> {
            let delta = ptr.checked_sub(self.base_cpu)?;
            let slot = delta / self.stride.max(1);
            if slot >= self.bounds[2] as usize {
                return None;
            }
            let idx = slot as u32;
            let zone = if idx < self.bounds[0] {
                "title slot"
            } else if idx < self.bounds[1] {
                "single-list slot"
            } else {
                "staged-view slot"
            };
            Some((idx, zone))
        }
    }

    #[derive(Default)]
    struct DescriptorLedger {
        active_slots: host::FastMap<usize, BindingEntry>,
        resource_refcount: host::FastMap<usize, u32>,
        stale_slots: host::FastMap<usize, StaleEntry>,
        heaps: Vec<HeapLayout>,
    }

    impl DescriptorLedger {
        fn describe_handle(&self, ptr: usize) -> String {
            for h in &self.heaps {
                if let Some((idx, zone)) = h.classify(ptr) {
                    return format!("slot {idx} ({zone})");
                }
            }
            format!("external descriptor {ptr:#x}")
        }
    }

    static STALE_COUNT: AtomicUsize = AtomicUsize::new(0);
    static DESTROYED_OBJECTS: AtomicU64 = AtomicU64::new(0);
    static STALE_SLOTS_TOTAL: AtomicU64 = AtomicU64::new(0);
    static OVERWRITTEN_STALE: AtomicU64 = AtomicU64::new(0);
    static BOUND_STALE_HITS: AtomicU64 = AtomicU64::new(0);

    fn ledger() -> &'static Mutex<DescriptorLedger> {
        static LEDGER: OnceLock<Mutex<DescriptorLedger>> = OnceLock::new();
        LEDGER.get_or_init(|| Mutex::new(DescriptorLedger::default()))
    }

    /// Registers a newly allocated host descriptor heap and clears any stale entries in its range.
    pub(crate) fn heap(cpu_base: usize, descriptor_stride: u32, region_ends: [u32; 3]) {
        let layout = HeapLayout {
            base_cpu: cpu_base,
            stride: descriptor_stride as usize,
            bounds: region_ends,
        };
        let range = layout.byte_range();
        let mut state = ledger().lock().unwrap_or_else(|p| p.into_inner());
        let DescriptorLedger {
            active_slots,
            resource_refcount,
            stale_slots,
            heaps: ledger_heaps,
        } = &mut *state;

        active_slots.retain(|addr, entry| {
            if range.contains(addr) {
                if let Some(rc) = resource_refcount.get_mut(&entry.resource_ptr) {
                    *rc = rc.saturating_sub(1);
                }
                false
            } else {
                true
            }
        });
        stale_slots.retain(|addr, _| !range.contains(addr));
        STALE_COUNT.store(stale_slots.len(), Ordering::Relaxed);

        ledger_heaps.retain(|existing| !range.contains(&existing.base_cpu));
        ledger_heaps.push(layout);
    }

    /// One more descriptor shows `object`; whether it was never seen before
    /// and so needs its end watched. Watched once per object: one whose count
    /// fell back to 0 stays in the map and is not watched again (watching it
    /// twice would release the first watcher and report a live object as
    /// gone).
    fn count_showing(counts: &mut host::FastMap<usize, u32>, object: usize) -> bool {
        match counts.get_mut(&object) {
            Some(count) => {
                *count += 1;
                false
            }
            None => {
                counts.insert(object, 1);
                true
            }
        }
    }

    pub(super) fn record_write(
        handle_ptr: usize,
        resource: Option<&ID3D12Resource>,
        writer_tag: &'static str,
    ) {
        let current_frame = crate::frame::frame_index();
        let raw_ptr = resource.map_or(0usize, |res| res.as_raw() as usize);

        let needs_watch = {
            let mut state = ledger().lock().unwrap_or_else(|p| p.into_inner());
            if state.stale_slots.remove(&handle_ptr).is_some() {
                STALE_COUNT.store(state.stale_slots.len(), Ordering::Relaxed);
                OVERWRITTEN_STALE.fetch_add(1, Ordering::Relaxed);
            }

            let prev = if raw_ptr == 0 {
                state.active_slots.remove(&handle_ptr)
            } else {
                state.active_slots.insert(
                    handle_ptr,
                    BindingEntry {
                        resource_ptr: raw_ptr,
                        writer_tag,
                        written_frame: current_frame,
                    },
                )
            };

            if prev.is_some_and(|p| p.resource_ptr == raw_ptr) {
                return;
            }
            if let Some(old_entry) = prev
                && let Some(rc) = state.resource_refcount.get_mut(&old_entry.resource_ptr)
            {
                *rc = rc.saturating_sub(1);
            }
            if raw_ptr == 0 {
                return;
            }

            count_showing(&mut state.resource_refcount, raw_ptr)
        };

        if needs_watch && let Some(res) = resource {
            // SAFETY: `res` is a live COM `ID3D12Resource` owned by caller.
            let desc = unsafe { res.GetDesc() };
            let summary = format!(
                "{}x{}x{} mips={} fmt={} flags={:#x} dim={} ptr={raw_ptr:#x}",
                desc.Width,
                desc.Height,
                desc.DepthOrArraySize,
                desc.MipLevels,
                desc.Format.0,
                desc.Flags.0,
                desc.Dimension.0,
            );
            crate::host::watch_shown(res, summary);
        }
    }

    /// Called by D3D12 object destruction callback when a watched resource is released.
    pub(crate) fn gone(resource_ptr: usize, description: &str) {
        let frame_now = crate::frame::frame_index();
        let mut affected_descriptions = Vec::new();
        {
            let mut state = ledger().lock().unwrap_or_else(|p| p.into_inner());
            let live_refs = state.resource_refcount.remove(&resource_ptr).unwrap_or(0);
            if live_refs == 0 {
                return;
            }
            let matching_slots: Vec<(usize, BindingEntry)> = state
                .active_slots
                .iter()
                .filter_map(|(&ptr, &entry)| {
                    (entry.resource_ptr == resource_ptr).then_some((ptr, entry))
                })
                .collect();
            if matching_slots.is_empty() {
                return;
            }
            DESTROYED_OBJECTS.fetch_add(1, Ordering::Relaxed);
            STALE_SLOTS_TOTAL.fetch_add(matching_slots.len() as u64, Ordering::Relaxed);

            let shared_desc: Arc<str> = Arc::from(description);
            for (slot_ptr, entry) in matching_slots {
                state.active_slots.remove(&slot_ptr);
                let loc = state.describe_handle(slot_ptr);
                affected_descriptions.push(format!(
                    "{loc} by '{}' at frame {}",
                    entry.writer_tag, entry.written_frame
                ));
                state.stale_slots.insert(
                    slot_ptr,
                    StaleEntry {
                        desc_text: Arc::clone(&shared_desc),
                        writer_tag: entry.writer_tag,
                        written_frame: entry.written_frame,
                        destroyed_frame: frame_now,
                        reported_bound: false,
                    },
                );
            }
            STALE_COUNT.store(state.stale_slots.len(), Ordering::Relaxed);
        }

        static LOGS: AtomicU64 = AtomicU64::new(0);
        if LOGS.fetch_add(1, Ordering::Relaxed) < MAX_DIAG_LOGS {
            let total = affected_descriptions.len();
            affected_descriptions.truncate(12);
            tracing::error!(
                frame = frame_now,
                stale_slots = total,
                resource = description,
                slots = %affected_descriptions.join("; "),
                "stale descriptor detected on resource destruction"
            );
        }
    }

    /// Returns true if any descriptor slot currently points at a destroyed resource.
    pub(crate) fn has_stale() -> bool {
        STALE_COUNT.load(Ordering::Relaxed) > 0
    }

    /// Checks a shader's bound slot table for any references to stale descriptors.
    pub(crate) fn listed(
        slot_words: &[u32],
        to_cpu: impl Fn(u32) -> usize,
        shader_name: impl FnOnce() -> String,
    ) {
        if !has_stale() {
            return;
        }
        let frame_now = crate::frame::frame_index();
        let mut fresh_reports = Vec::new();
        let mut stale_hits = 0usize;
        {
            let mut state = ledger().lock().unwrap_or_else(|p| p.into_inner());
            // Split borrows: the heaps are read while a stale entry is marked,
            // without copying them on every bind.
            let DescriptorLedger {
                stale_slots, heaps, ..
            } = &mut *state;
            for (idx, &word) in slot_words.iter().enumerate() {
                if (word >> 31) != 0 {
                    continue;
                }
                let cpu_ptr = to_cpu(word);
                if let Some(stale) = stale_slots.get_mut(&cpu_ptr) {
                    stale_hits += 1;
                    if !stale.reported_bound {
                        stale.reported_bound = true;
                        let loc = heaps
                            .iter()
                            .find_map(|h| {
                                h.classify(cpu_ptr).map(|(s, z)| format!("slot {s} ({z})"))
                            })
                            .unwrap_or_else(|| format!("external {cpu_ptr:#x}"));
                        fresh_reports.push(format!(
                            "table[{idx}]->{loc} ({}; written '{}' f{}, freed f{})",
                            stale.desc_text,
                            stale.writer_tag,
                            stale.written_frame,
                            stale.destroyed_frame
                        ));
                    }
                }
            }
        }
        if stale_hits == 0 {
            return;
        }
        BOUND_STALE_HITS.fetch_add(1, Ordering::Relaxed);
        static BIND_LOGS: AtomicU64 = AtomicU64::new(0);
        if !fresh_reports.is_empty() && BIND_LOGS.fetch_add(1, Ordering::Relaxed) < MAX_DIAG_LOGS {
            tracing::error!(
                frame = frame_now,
                shader = %shader_name(),
                stale_hits,
                details = %fresh_reports.join("; "),
                "shader binding references stale descriptor(s)"
            );
        }
    }

    /// Emits a periodic summary of any stale-descriptor incidents observed.
    pub(crate) fn log_summary() {
        let destroyed = DESTROYED_OBJECTS.load(Ordering::Relaxed);
        if destroyed == 0 {
            return;
        }
        let (active_stale, breakdown) = {
            let state = ledger().lock().unwrap_or_else(|p| p.into_inner());
            let mut grouped: BTreeMap<(&'static str, &'static str), u32> = BTreeMap::new();
            for (&ptr, entry) in &state.stale_slots {
                let zone = state
                    .heaps
                    .iter()
                    .find_map(|h| h.classify(ptr).map(|(_, z)| z))
                    .unwrap_or("external");
                *grouped.entry((zone, entry.writer_tag)).or_default() += 1;
            }
            (state.stale_slots.len(), grouped)
        };
        let detail: Vec<String> = breakdown
            .into_iter()
            .map(|((zone, tag), count)| format!("{count} {zone} ({tag})"))
            .collect();
        tracing::debug!(
            destroyed_objects = destroyed,
            total_stale_slots = STALE_SLOTS_TOTAL.load(Ordering::Relaxed),
            overwritten_slots = OVERWRITTEN_STALE.load(Ordering::Relaxed),
            stale_binds = BOUND_STALE_HITS.load(Ordering::Relaxed),
            active_stale,
            breakdown = %if detail.is_empty() { String::from("none") } else { detail.join(", ") },
            "stale descriptor audit summary"
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The first descriptor of an object asks for its end to be watched;
        /// later ones do not, even after every descriptor showing it was
        /// rewritten and its count went back to 0.
        #[test]
        fn an_object_is_watched_once() {
            let mut counts = host::FastMap::default();
            assert!(count_showing(&mut counts, 0x5000));
            assert!(!count_showing(&mut counts, 0x5000));
            *counts.get_mut(&0x5000).unwrap() = 0;
            assert!(!count_showing(&mut counts, 0x5000));
            assert_eq!(counts[&0x5000], 1);
            assert!(count_showing(&mut counts, 0x6000));
        }
    }
}
