//! Per-slot bookkeeping: where a slot is, what it keeps alive, the side
//! tables shaders read beside it, the set of buffer slots, and the raw
//! views of the host's own slots.

use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::nulls::{
    null_buffer_view, null_for, null_sampler, null_view, raw_read_desc, raw_write_desc,
};
use super::{HostHeap, View, make};
use crate::host::host;

impl HostHeap {
    /// The CPU handle of slot `slot`.
    #[inline]
    pub(crate) fn cpu(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let offset = self.place.step as usize * slot as usize;
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.place.cpu + offset,
        }
    }

    /// The shader-visible handle of slot `slot`.
    #[inline]
    pub(crate) fn gpu_handle(&self, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let offset = u64::from(self.place.step) * u64::from(slot);
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.place.gpu + offset,
        }
    }

    /// The CPU-only (`FLAG_NONE`) shadow handle of title slot `slot`, if paired.
    #[inline]
    pub(super) fn shadow_cpu(&self, slot: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let (_, base) = self.shadow.as_ref()?;
        if slot >= self.count {
            return None;
        }
        let offset = (self.place.step as usize).checked_mul(slot as usize)?;
        Some(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: base.checked_add(offset)?,
        })
    }

    /// Returns `true` when this heap carries a paired CPU-only shadow heap for direct copies.
    #[inline]
    pub(in super::super) fn has_shadow_heap(&self) -> bool {
        self.shadow.is_some()
    }

    /// Returns the Stage `43B` [`crate::native_desc::NativeHeapMapping`] for this heap, if active.
    #[inline]
    pub(crate) fn native_map(&self) -> Option<&crate::native_desc::NativeHeapMapping> {
        self.native_map.as_deref()
    }

    /// Lock-free invalidation of title slot `slot` in [`Self::native_map`].
    #[inline]
    pub(in super::super) fn invalidate_native_slot(&self, slot: u32) {
        if let Some(map) = self.native_map.as_deref() {
            map.invalidate_slot(slot);
        }
    }

    /// Lock-free range invalidation of `[first_slot .. first_slot + count)` in [`Self::native_map`].
    #[inline]
    pub(in super::super) fn invalidate_native_range(&self, first_slot: u32, count: u32) {
        if let Some(map) = self.native_map.as_deref() {
            map.invalidate_range(first_slot, count);
        }
    }

    /// The null slot right after the title's slots in a view heap; a list
    /// points entries that have no view at it.
    #[inline]
    pub(crate) fn null_slot(&self) -> u32 {
        self.ring.base - 1
    }

    /// The title slots this heap mirrors; fewer than the title's when the
    /// host caps heap sizes.
    #[inline]
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Where the bytes at title address `address` (`len` of them: a
    /// table's constant view's constants, a buffer view's bytes) lie in the
    /// heap view, in units of 16 bytes, when they lie in it on 16 bytes:
    /// this is the number a list's dword carries with
    /// `pegasus_shader::emit::CONSTANTS_IN_HEAP` or `BYTES_IN_HEAP`.
    ///
    /// The heap view is one raw view over the copy of the title's graphics
    /// heap that `crate::heapfeed` keeps in video memory (its card buffer,
    /// counted from the start of the heap's title buffer). It sits in the
    /// first dynamic slot of a view heap
    /// (`pegasus_shader::emit::heap_view_slot`, the same in every translated
    /// shader). It is made once, at the first ask after the card buffer is
    /// made, and never made again or let go: an offset a list names stands
    /// for the run. Memory outside it has no offset, and neither has any
    /// before the card buffer is made, when the heap is not fed, or when the
    /// slot is not the one shaders know.
    pub(crate) fn heap_view(&self, address: u64, len: u32) -> Option<u32> {
        let [start, end] = &self.heap_view.range;
        let offset_in = |from: u64, to: u64| {
            let inside = address >= from && address + u64::from(len) <= to;
            (inside && (address - from).is_multiple_of(16)).then(|| ((address - from) / 16) as u32)
        };
        // The end is published last: when it is there, so is the start.
        let shown_to = end.load(Acquire);
        let shown_from = start.load(Acquire);
        if shown_to != 0 {
            return offset_in(shown_from, shown_to);
        }
        // Tried and never to be made.
        if shown_from == u64::MAX || self.sampler || self.ring.len == 0 {
            return None;
        }
        let known = pegasus_shader::emit::heap_view_slot();
        if self.ring.base != known {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    "heap view: skipped, the view heap's first dynamic slot is {} but shaders look in slot {known}; \
                     table constants will be read through per-bind views instead",
                    self.ring.base,
                );
            });
            return None;
        }
        let mut attempted = self
            .heap_view
            .tried
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *attempted {
            let shown_to = end.load(Acquire);
            let shown_from = start.load(Acquire);
            return if shown_to == 0 {
                None
            } else {
                offset_in(shown_from, shown_to)
            };
        }
        // The callers ask only for bytes of a fed copy, so the card buffer is
        // made by now; if not, a later ask makes the view.
        let (buffer, from, bytes) = crate::heapfeed::card_copy()?;
        *attempted = true;
        let bytes = bytes.min(pegasus_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.ring.base, &buffer, 0, bytes);
        tracing::debug!(
            "heap view: view heap slot {} reads {from:#x}+{bytes:#x} of the title's graphics heap fed in the card's \
             memory; tables' constants there are read through it by offset",
            self.ring.base
        );
        start.store(from, Release);
        end.store(from + bytes, Release);
        offset_in(from, from + bytes)
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.tables.strides.as_ref().map(|(_, at, _)| *at)
    }

    /// The table of strides' buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.tables.strides.as_ref().map(|(buffer, ..)| buffer)
    }

    /// GPU address of the per-slot raw view shift table; view heaps only.
    pub(crate) fn shift_table_address(&self) -> Option<u64> {
        self.tables.shifts.as_ref().map(|(_, at, _)| *at)
    }

    /// The table of raw view shifts' buffer.
    pub(crate) fn shift_table_buffer(&self) -> Option<&ID3D12Resource> {
        self.tables.shifts.as_ref().map(|(buffer, ..)| buffer)
    }

    /// Returns the cached raw-view byte shift (`0..=12`) for host descriptor `slot`.
    #[inline]
    pub(crate) fn shift_of(&self, slot: u32) -> u32 {
        self.tables
            .shifts
            .as_ref()
            .and_then(|(_, _, table)| table.shift_of(slot))
            .unwrap_or(0)
    }

    /// Returns `true` when `slot` falls inside the per-list dynamic slot ring.
    #[inline]
    pub(crate) fn is_dynamic_slot(&self, slot: u32) -> bool {
        slot >= self.ring.base && slot < self.ring.base.saturating_add(self.ring.len)
    }

    /// Returns the permanent heap-view base slot (`HEAP_VIEW_SLOT`) when initialized.
    #[inline]
    pub(crate) fn heap_view_slot_base(&self) -> u32 {
        self.ring.base
    }

    /// Records that host slot `slot` now holds a view starting `lead` bytes
    /// ahead of the title view it came from (always 0 except for a raw
    /// buffer view built that way). Stored alongside the slot's descriptor,
    /// before any list that reads the slot goes to the GPU.
    pub(crate) fn set_shift(&self, slot: u32, lead: u32) {
        let shifts = self.tables.shifts.as_ref();
        super::write_shift(shifts.map(|(_, _, table)| &**table), slot, lead);
    }

    /// The title slots that hold buffer views, in ascending order across stripes.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for stripe in &self.buffers.stripes {
            let set = relock(&stripe.set);
            out.extend(set.iter().copied());
        }
        out
    }

    /// The buffer view slots numbered `first` or higher, ascending, at most
    /// `limit` of them.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, first: u32, limit: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(limit.min(64));
        let start_stripe = ((first / self.buffers.stripe_width) as usize)
            .min(self.buffers.stripes.len().saturating_sub(1));
        for stripe in &self.buffers.stripes[start_stripe..] {
            if out.len() >= limit {
                break;
            }
            let set = relock(&stripe.set);
            let remain = limit - out.len();
            out.extend(set.range(first..).take(remain).copied());
        }
        out
    }

    /// The number of title slots currently holding a buffer view.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_views_held(&self) -> usize {
        self.buffers
            .stripes
            .iter()
            .map(|stripe| relock(&stripe.set).len())
            .sum()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for stripe in &self.buffers.stripes {
            if stripe.changed_count.load(Acquire) == 0 {
                continue;
            }
            let mut changed = relock(&stripe.changed);
            if !changed.is_empty() {
                out.extend(changed.drain());
            }
            stripe.changed_count.store(0, Release);
        }
        out
    }

    /// True when the next [`HostHeap::buffer_changes`] will report title
    /// slot `slot`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, slot: u32) -> bool {
        let stripe = self.buffers.stripe(slot);
        stripe.changed_count.load(Acquire) != 0 && relock(&stripe.changed).contains(&slot)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn buffer_set_contains(&self, slot: u32) -> bool {
        relock(&self.buffers.stripe(slot).set).contains(&slot)
    }

    /// The title returned title slot `slot` to its view pool
    /// (`super::super::view_slot_freed`). If it held a buffer view, the next
    /// [`HostHeap::buffer_changes`] reports it just like a rewritten slot,
    /// and anyone checking it then sees no view. Both cases are counted.
    pub(crate) fn buffer_slot_freed(&self, slot: u32) {
        let [freed, of_buffers] = &super::FREED_SLOTS;
        freed.fetch_add(1, Relaxed);
        let word = self.buffers.bits.get(slot as usize / 64);
        let bit = 1u64 << (slot % 64);
        // Fast lock-free filter: slots that never held a buffer view skip `buffer_set` mutex.
        if crate::perf_flags::opt_view_mirror() && word.is_some_and(|w| w.load(Acquire) & bit == 0)
        {
            return;
        }
        let stripe = self.buffers.stripe(slot);
        let held_buffer = relock(&stripe.set).contains(&slot);
        if held_buffer {
            of_buffers.fetch_add(1, Relaxed);
            if relock(&stripe.changed).insert(slot) {
                stripe.changed_count.fetch_add(1, Release);
            }
        }
    }

    /// Notes what title slot `slot` holds now for shaders that pick
    /// buffers out of the heap: its stride in the table of strides, and
    /// whether it is a buffer view at all.
    pub(super) fn note_buffer(&self, slot: u32, view: Option<&View>) {
        if self.sampler {
            return;
        }
        // Counted: slots written with a view placed over a texture's memory,
        // and with a view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != super::classify::BUFFER => {
                super::PLACED_TEXTURE_SLOTS.fetch_add(1, Relaxed);
            }
            Some(View::Shader(object, _)) if !super::classify::object_is_buffer(*object) => {
                super::OBJECT_TEXTURE_SLOTS.fetch_add(1, Relaxed);
            }
            _ => {}
        }
        let fast = crate::perf_flags::opt_view_mirror();
        // The stride, with marks above `VIEW_STRIDE_BITS` for a typed view of
        // an integer format (its 16-bit accesses move bits), which readers
        // of the stride mask off.
        let (entry, is_buffer) = super::classify::stride_entry(view);
        if let Some((_, _, mapped)) = &self.tables.strides
            && slot < pegasus_shader::emit::SLOT_STRIDES_COUNT
        {
            let differs = match self.tables.strides_held.get(slot as usize) {
                Some(held) if fast => held.swap(entry, Relaxed) != entry,
                _ => true,
            };
            if differs {
                // SAFETY: a dword inside the mapping. Shaders may read it
                // meanwhile and see either value, both the slot's.
                unsafe {
                    (*mapped as *mut u32)
                        .add(slot as usize)
                        .write_volatile(entry)
                };
            }
        }
        let word = self.buffers.bits.get(slot as usize / 64);
        let bit = 1u64 << (slot % 64);
        // Not a buffer view now and not one before: nothing to change.
        if fast && !is_buffer && word.is_some_and(|w| w.load(Relaxed) & bit == 0) {
            return;
        }
        let stripe = self.buffers.stripe(slot);
        let mut set = relock(&stripe.set);
        let touched = if is_buffer {
            if let Some(word) = word {
                word.fetch_or(bit, Release);
            }
            set.insert(slot);
            true
        } else {
            if let Some(word) = word {
                word.fetch_and(!bit, Release);
            }
            set.remove(&slot)
        };
        if touched {
            // Still under the stripe set's lock here.
            if relock(&stripe.changed).insert(slot) {
                stripe.changed_count.fetch_add(1, Release);
            }
        }
    }

    /// The `crate::nullviews` code for slot `slot`: why it reads nothing even
    /// though it was made from a placed texture view or a buffer view, or
    /// that its structured buffer view is read raw. 0 if neither applies or
    /// the slot holds no view of those kinds.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, slot: u32) -> u8 {
        self.null_why
            .get(slot as usize)
            .map_or(0, |why| why.load(Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, slot: u32, reason: u8) {
        if let Some(cell) = self.null_why.get(slot as usize) {
            cell.store(reason, Relaxed);
        }
    }

    /// Makes slot `slot` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, slot: u32) {
        let at = self.cpu(slot);
        if self.sampler {
            null_sampler(at);
        } else {
            null_view(at);
        }
        self.set_shift(slot, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(slot, 0);
        // Past the title's slots a list holds what the slot shows, and
        // what another user kept there went when the slot was given back
        // ([`HostHeap::release`]).
        if slot < self.count {
            self.keep(slot, None);
        }
    }

    /// Makes slot `slot` (a single slot of a list) from `view`, or the null
    /// that stands for it when the host cannot: the host resource it shows,
    /// for the list to hold.
    pub(crate) fn make_held(&self, slot: u32, view: &View) -> Option<ID3D12Resource> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::forget_note();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let at = self.cpu(slot);
        let made = make(view, at);
        if made.is_none() {
            null_for(view, at);
        }
        let (shown, shift) = made.unwrap_or((None, 0));
        self.set_shift(slot, shift);
        #[cfg(feature = "diagnostics")]
        {
            self.set_null_why(slot, crate::nullviews::last_note());
            if let Some(resource) = &shown {
                crate::host::shown_after_let_go(resource, slot, "held by a list");
            }
        }
        shown
    }

    /// Makes slot `slot` (as [`HostHeap::make_held`]) the null that stands
    /// for `view`.
    pub(crate) fn make_null_for(&self, slot: u32, view: &View) {
        null_for(view, self.cpu(slot));
        self.set_shift(slot, 0);
    }

    /// Writes a typed D3D12 null descriptor matching a promoted `space2`
    /// binding's `(kind, dxil_shape)` into dynamic `slot`.
    pub(crate) fn make_null_promoted(
        &self,
        slot: u32,
        kind: pegasus_shader::emit::PromotedKind,
        dxil_shape: u32,
    ) {
        super::nulls::null_promoted(kind, dxil_shape, self.cpu(slot));
        self.set_shift(slot, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(slot, 0);
    }

    /// Writes a constant buffer view (`CBV`) into dynamic slot `slot`.
    /// Caller guarantees `gpu_va` is 256-byte aligned and `size_bytes` is a
    /// non-zero multiple of 256 up to `65536`.
    pub(crate) fn make_cbv(
        &self,
        slot: u32,
        gpu_va: u64,
        size_bytes: u32,
        resource: Option<&ID3D12Resource>,
    ) {
        let Some(device) = host().map(|h| &h.device) else {
            return;
        };
        let at = self.cpu(slot);
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu_va,
            SizeInBytes: size_bytes,
        };
        // SAFETY: `slot` is an owned dynamic slot in this heap and `desc` is valid.
        unsafe { device.CreateConstantBufferView(Some(&desc), at) };
        crate::shows::wrote(at, resource, "as a promoted compact CBV");
        self.set_shift(slot, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(slot, 0);
    }

    /// Strict variant of [`HostHeap::make_held`] for promoted `space2` compact
    /// texture tables: builds `view` into dynamic `slot` and returns its kept host
    /// resource ONLY when creation succeeds with a live resource and zero raw shift.
    /// Never substitutes a null descriptor on failure.
    pub(crate) fn make_held_strict(&self, slot: u32, view: &View) -> Option<ID3D12Resource> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::forget_note();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let at = self.cpu(slot);
        let (shown, shift) = make(view, at)?;
        if shift != 0 {
            return None;
        }
        let resource = shown?;
        self.set_shift(slot, 0);
        #[cfg(feature = "diagnostics")]
        {
            self.set_null_why(slot, crate::nullviews::last_note());
            crate::host::shown_after_let_go(&resource, slot, "held by a promoted compact table");
        }
        Some(resource)
    }

    /// Slot `slot` now shows `resource`, or nothing of the host's. What it
    /// showed before may still be read by a running submission: it is
    /// retired, not released.
    pub(super) fn keep(&self, slot: u32, resource: Option<ID3D12Resource>) {
        #[cfg(feature = "diagnostics")]
        if let Some(shown) = &resource {
            crate::host::shown_after_let_go(shown, slot, "kept by the slot");
        }
        let Some(cell) = self.kept.get(slot as usize) else {
            return;
        };
        let before = std::mem::replace(
            &mut *cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
            resource,
        );
        before.into_iter().for_each(crate::host::retire);
    }

    /// Slot `slot` now shows `resource`; a slot that showed it already is
    /// left alone. The views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one retired for
    /// each would be a count every recording thread writes and, with a
    /// submission running, a shared lock and an allocation.
    fn keep_shown(&self, slot: u32, resource: &ID3D12Resource) {
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, slot, "kept by the slot");
        let Some(cell) = self.kept.get(slot as usize) else {
            return;
        };
        let mut shown = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if shown
            .as_ref()
            .is_some_and(|held| held.as_raw() == resource.as_raw())
        {
            return;
        }
        let before = shown.replace(resource.clone());
        drop(shown);
        before.into_iter().for_each(crate::host::retire);
    }

    /// Whether title slot `slot` keeps a host resource alive for what it
    /// shows.
    pub(crate) fn keeps(&self, slot: u32) -> bool {
        let Some(cell) = self.kept.get(slot as usize) else {
            return false;
        };
        cell.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }

    /// Clones the host resource currently kept alive in title slot `slot`, if any.
    pub(crate) fn kept_clone(&self, slot: u32) -> Option<ID3D12Resource> {
        let cell = self.kept.get(slot as usize)?;
        cell.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Total descriptor count of this host descriptor heap (`1_000_000` or `2_097_152`).
    #[inline]
    pub(crate) fn heap_capacity(&self) -> u32 {
        // SAFETY: a live descriptor heap owned by `HostHeap`.
        unsafe { self.heap.GetDesc().NumDescriptors }
    }

    /// Makes slot `slot` (a dynamic one) a raw shader view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it give zeros instead of whatever the host
    /// placed after the buffer.
    pub(crate) fn raw_at(&self, slot: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let desc = raw_read_desc(offset / 4, dwords_of(len));
        crate::byteviews::srv(&host.device, buffer, &desc, 4, self.cpu(slot));
        self.set_shift(slot, 0);
        self.keep_shown(slot, buffer);
    }

    /// Makes slot `slot` (a dynamic one) a raw shader view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, slot: u32) {
        null_buffer_view(self.cpu(slot));
        self.set_shift(slot, 0);
        self.keep(slot, None);
    }

    /// Makes slot `slot` (a dynamic one) a raw unordered view of `len`
    /// bytes of `buffer` from byte `offset` (a multiple of 16): a root UAV
    /// with a size, whose accesses past it do nothing instead of reaching
    /// whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, slot: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let at = self.cpu(slot);
        let desc = raw_write_desc(offset / 4, dwords_of(len));
        // SAFETY: a slot of our heap and a live buffer that covers the range.
        unsafe {
            host.device
                .CreateUnorderedAccessView(buffer, None::<&ID3D12Resource>, Some(&desc), at);
            crate::shows::wrote(at, Some(buffer), "as a root view's raw buffer view")
        };
        self.set_shift(slot, 0);
        self.keep_shown(slot, buffer);
    }

    /// Turns dynamic slot `slot` into a raw unordered view with no resource
    /// behind it: loads return zeros and stores go nowhere.
    pub(crate) fn null_raw_uav_at(&self, slot: u32) {
        self.keep(slot, None);
        self.set_shift(slot, 0);
        let Some(host) = host() else { return };
        let cpu = self.cpu(slot);
        let desc = raw_write_desc(0, 1);
        // SAFETY: a slot of our heap; a description makes a view of no
        // resource legal.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                cpu,
            )
        };
        crate::shows::wrote(cpu, None, "null");
    }
}

/// Locks `lock`, taking the data over from a thread that panicked holding it.
fn relock<T>(lock: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The dwords of a raw view of `len` bytes: at least one, at most what a
/// view can count.
fn dwords_of(len: u64) -> u32 {
    (len / 4).clamp(1, u64::from(u32::MAX)) as u32
}
