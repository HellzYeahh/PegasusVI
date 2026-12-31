//! Making a title slot's host slot from the record the title keeps there.
//!
//! Every making of slot `i` holds slot `i`'s stripe lock from its read of
//! the record to the end of its judgement: a making that read the record
//! before the lock could make the slot from a record older than the one a
//! making on another thread used meanwhile, and the layer's own writes of a
//! slot's record (`super::super::write_event_record`) are made under the same lock
//! ([`HostHeap::apart`]).

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::nulls::{self, kind, null_for, null_view};
use super::{HostHeap, MirrorCause, VIEW_TAG, View, make, view_at};

/// What `made` holds for a slot that still shows the view its record used
/// to name after the record moved on to another texture. No record yields
/// this value: its upper half (the generation) is 0, which a table entry's
/// record never carries and a record of any other kind cannot, since its
/// generation has kind bits set. It also differs from 0, an empty slot.
pub(super) const MOVED_ON: u64 = 0xffff_ffff;

/// What [`HostHeap::pick_key`] gives for a sampler heap or a slot beyond the
/// title's.
#[cfg(feature = "diagnostics")]
const NO_PICK: (u64, usize, u64, u8) = (0, 0, 0, 4);

/// A record's key in `made`: its generation above its view index.
/// Generations start at 1, so a made slot's key is never 0.
fn key_of(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) + u64::from(index)
}

/// The view a key in `made` names, if it is still alive.
fn view_of(key: u64) -> Option<View> {
    view_at(key as u32, (key >> 32) as u32)
}

/// The title's record at `handle`: its key, and the view it names (none for
/// a record of another kind or a view that has ended).
fn read_title(handle: u64) -> (u64, Option<View>) {
    let [tag, index, generation] = super::super::read_record::<3>(handle);
    let view = if tag == VIEW_TAG {
        view_at(index, generation)
    } else {
        None
    };
    (key_of(index, generation), view)
}

impl HostHeap {
    /// Makes host slot `slot` null again if it shows `texture` (a texture
    /// of `crate::texevents` whose memory the title released), at the end
    /// of its linger; true if it did.
    ///
    /// The registry settles that the linger is over before this lock is
    /// taken. In between, a recording thread may have made the slot: it may
    /// have started holding the slot on the texture it shows, or made it of
    /// that texture again. Nulling it now would leave every bind reading a
    /// null until that hold ended. The question is therefore put to the
    /// registry once more with the lock held (`crate::texevents::linger_over`),
    /// so that no making can fall between the answer and the null.
    pub(crate) fn unmake_shown(&self, slot: u32, record: u64, texture: &ID3D12Resource) -> bool {
        let _stripe = self
            .records
            .stripe(slot)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let shows_it = self.kept.get(slot as usize).is_some_and(|cell| {
            let shown = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            shown
                .as_ref()
                .is_some_and(|resource| resource.as_raw() == texture.as_raw())
        });
        if !shows_it {
            return false;
        }
        let still_over = crate::texevents::linger_over(record);
        if !still_over {
            #[cfg(feature = "diagnostics")]
            super::super::RECORDS[super::super::LINGER_REFUSED].fetch_add(1, Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        crate::texevents::nulled_naming(read_title(record).1.as_ref());
        self.unmake(slot);
        true
    }

    /// Runs `write`, which changes slot `slot`'s record, with the slot's
    /// stripe lock held, the lock under which every making reads the record
    /// and judges it (`super::super::write_event_record`).
    pub(crate) fn apart<R>(&self, slot: u32, write: impl FnOnce() -> R) -> R {
        let stripe = self.records.stripe(slot);
        let _held = match stripe.try_lock() {
            Ok(free) => free,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                #[cfg(feature = "diagnostics")]
                super::super::RECORDS[super::super::EVENT_WRITES_WAITED].fetch_add(1, Relaxed);
                stripe
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            }
        };
        write()
    }

    /// Puts host slot `slot` back to the null it had before any view was
    /// made there: the null that matches the kind of view it last held.
    fn unmake(&self, slot: u32) {
        self.invalidate_native_slot(slot);
        let Some(made) = self.records.made.get(slot as usize) else {
            return;
        };
        let was = made.swap(0, AcqRel);
        if was == 0 {
            return;
        }
        let at = self.cpu(slot);
        let null = match view_of(was) {
            Some(view) => {
                null_for(&view, at);
                nulls::kind_for(&view)
            }
            None => {
                null_view(at);
                kind::PLAIN
            }
        };
        self.records.null[slot as usize].store(null, Relaxed);
        self.keep(slot, None);
    }

    /// Makes host slot `slot` again from the title's record at `record`,
    /// whether or not that record changed (`super::super::remake`); `by`
    /// says on whose behalf.
    pub(crate) fn remake(&self, slot: u32, record: u64, by: MirrorCause) {
        #[cfg(feature = "diagnostics")]
        super::super::RECORDS[super::super::REMADE].fetch_add(1, Relaxed);
        self.make_from(slot, record, by, true);
    }

    /// [`HostHeap::mirror_by`] with a flag in place of [`MirrorCause`]: true for a
    /// draw's read, false for the title's write of the record.
    pub(crate) fn mirror(&self, slot: u32, record: u64, for_draw: bool) -> Option<View> {
        let by = if for_draw {
            MirrorCause::Draw
        } else {
            MirrorCause::Write
        };
        self.make_from(slot, record, by, false)
    }

    /// Gives the view the title recorded at `record`, and remakes host slot
    /// `slot` from it first if it changed. A buffer view's slot is only
    /// made for a draw ([`MirrorCause::Draw`]), which copies the buffer's data too,
    /// so a buffer's host copy is made when something first reads it.
    pub(crate) fn mirror_by(&self, slot: u32, record: u64, by: MirrorCause) -> Option<View> {
        self.make_from(slot, record, by, false)
    }

    /// Stage `43B` hardware `CopyDescriptorsSimple` fast path for a planned contiguous
    /// [`crate::native_desc::CopyRunKind::Direct`] subrange between two shader-visible heaps.
    ///
    /// Acquires source and destination stripe locks in strictly ascending `(heap_ptr, stripe_idx)`
    /// global order (zero deadlock), verifies every slot under lock (re-checking `records.made`,
    /// `NativeHeapMapping::is_slot_direct_copyable`, `entry_generation_matches`, and the copied
    /// title record key), executes ONE hardware `CopyDescriptorsSimple` per verified contiguous
    /// subrun from `src_host`'s CPU-only shadow heap (100% D3D12-legal on NV/AMD 32B & Intel Arc
    /// 64B), synchronizes `records.made`, `records.null`, `kept`, `shifts`, `strides`, `buffers`,
    /// `texevents`, and `NativeHeapMapping`, and falls back cleanly to `mirror_copy_batch` for
    /// any slot that raced or failed verification under lock.
    pub(in super::super) fn copy_direct_from(
        &self,
        src_host: &HostHeap,
        src_first: u32,
        dst_first: u32,
        dst_first_record: u64,
        count: u32,
        step: u64,
    ) {
        if count == 0 {
            return;
        }
        let Some(host) = crate::host::host() else {
            self.mirror_copy_batch(dst_first, dst_first_record, count, step);
            return;
        };
        let (Some(src_map), Some(dst_map)) =
            (src_host.native_map.as_deref(), self.native_map.as_deref())
        else {
            crate::native_desc::note_direct_copy_fallback(count);
            self.mirror_copy_batch(dst_first, dst_first_record, count, step);
            return;
        };
        if self.sampler != src_host.sampler
            || !src_host.has_shadow_heap()
            || !self.has_shadow_heap()
        {
            crate::native_desc::note_direct_copy_fallback(count);
            self.mirror_copy_batch(dst_first, dst_first_record, count, step);
            return;
        }

        let heap_type = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let src_ptr = std::ptr::from_ref(src_host) as usize;
        let dst_ptr = std::ptr::from_ref(self) as usize;

        const CHUNK: u32 = 32;
        struct Verified {
            src_key: u64,
            class: crate::native_desc::ViewClass,
            kept: Option<ID3D12Resource>,
        }

        let mut offset = 0u32;
        while offset < count {
            let chunk_len = (count - offset).min(CHUNK);
            let src_base = src_first + offset;
            let dst_base = dst_first + offset;
            if src_base.saturating_add(chunk_len) > src_host.count
                || dst_base.saturating_add(chunk_len) > self.count
            {
                crate::native_desc::note_direct_copy_fallback(chunk_len);
                self.mirror_copy_batch(
                    dst_base,
                    dst_first_record + u64::from(offset) * step,
                    chunk_len,
                    step,
                );
                offset += chunk_len;
                continue;
            }

            let lock_order = crate::native_desc::views::canonical_copy_stripes(
                src_ptr,
                src_base,
                dst_ptr,
                dst_base,
                chunk_len,
                super::STRIPES,
            );
            let mut guards = Vec::with_capacity(lock_order.len());
            for &(h_ptr, sid) in &lock_order {
                let target_heap = if h_ptr == src_ptr { src_host } else { self };
                guards.push(
                    target_heap.records.stripes[sid]
                        .0
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner()),
                );
            }

            let mut verified: [Option<Verified>; CHUNK as usize] = std::array::from_fn(|_| None);
            let mut fallback_indices = [0u32; CHUNK as usize];
            let mut fallback_len = 0usize;

            for k in 0..chunk_len {
                let src_slot = src_base + k;
                let dst_record = dst_first_record + u64::from(offset + k) * step;

                let src_key = src_host.records.made[src_slot as usize].load(Acquire);
                let ok_basic = src_key != 0
                    && src_key != MOVED_ON
                    && src_map.is_slot_direct_copyable(src_slot);
                let src_class = if ok_basic {
                    src_map.view_class(src_slot)
                } else {
                    crate::native_desc::ViewClass::Unset
                };
                let ok_class = !matches!(
                    src_class,
                    crate::native_desc::ViewClass::Unset | crate::native_desc::ViewClass::Null
                );

                let slot_verified = if ok_basic && ok_class {
                    let [tag, idx, gen_word] = super::super::read_record::<3>(dst_record);
                    let record_matches = tag == VIEW_TAG && key_of(idx, gen_word) == src_key;
                    if !record_matches {
                        None
                    } else if self.sampler {
                        Some(Verified {
                            src_key,
                            class: src_class,
                            kept: None,
                        })
                    } else {
                        let table_entry_ok = (gen_word >> super::super::KIND_SHIFT) == 0
                            && crate::descriptor::entry_generation_matches(idx, gen_word);
                        if table_entry_ok && let Some(res) = src_host.kept_clone(src_slot) {
                            Some(Verified {
                                src_key,
                                class: src_class,
                                kept: Some(res),
                            })
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };

                if let Some(v) = slot_verified {
                    verified[k as usize] = Some(v);
                } else {
                    fallback_indices[fallback_len] = k;
                    fallback_len += 1;
                }
            }

            // Execute hardware `CopyDescriptorsSimple` across each contiguous verified subrun.
            let mut k = 0u32;
            while k < chunk_len {
                if verified[k as usize].is_none() {
                    k += 1;
                    continue;
                }
                let run_start = k;
                while k < chunk_len && verified[k as usize].is_some() {
                    k += 1;
                }
                let run_len = k - run_start;
                let src_run = src_base + run_start;
                let dst_run = dst_base + run_start;

                if let (Some(src_shadow), Some(dst_shadow)) =
                    (src_host.shadow_cpu(src_run), self.shadow_cpu(dst_run))
                {
                    let dst_gpu_cpu = self.cpu(dst_run);
                    for j in 0..run_len {
                        let dst_slot = dst_run + j;
                        self.records.made[dst_slot as usize].store(0, Release);
                    }
                    dst_map.invalidate_remade_range(dst_run, run_len);
                    // SAFETY: `src_shadow` resides in a CPU-only (`FLAG_NONE`) heap;
                    // `dst_shadow` and `dst_gpu_cpu` are in-bounds disjoint destination spans.
                    unsafe {
                        host.device
                            .CopyDescriptorsSimple(run_len, dst_shadow, src_shadow, heap_type);
                        host.device.CopyDescriptorsSimple(
                            run_len,
                            dst_gpu_cpu,
                            src_shadow,
                            heap_type,
                        );
                    }
                    for j in 0..run_len {
                        let slot_k = run_start + j;
                        let dst_slot = dst_run + j;
                        let dst_record = dst_first_record + u64::from(offset + slot_k) * step;
                        let v = verified[slot_k as usize].take().unwrap();
                        #[cfg(feature = "diagnostics")]
                        super::DEVICE_WRITES[0].fetch_max(u64::from(dst_slot) + 1, Relaxed);
                        self.records.null[dst_slot as usize].store(kind::NOT_NULL, Relaxed);
                        if !self.sampler {
                            crate::texevents::clear_freed_held_overwrite(dst_record);
                            crate::texevents::not_shown(dst_record);
                            self.set_shift(dst_slot, 0);
                            self.note_buffer(dst_slot, None);
                            #[cfg(feature = "diagnostics")]
                            {
                                self.set_null_why(dst_slot, 0);
                                crate::shows::wrote(
                                    self.cpu(dst_slot),
                                    v.kept.as_ref(),
                                    "native_desc direct copy",
                                );
                            }
                            self.keep(dst_slot, v.kept);
                        }
                        self.records.made[dst_slot as usize].store(v.src_key, Release);
                        dst_map.mark_valid(dst_slot, v.class, true, false);
                    }
                    crate::native_desc::note_direct_copy(run_len);
                } else {
                    for j in run_start..run_start + run_len {
                        verified[j as usize] = None;
                        fallback_indices[fallback_len] = j;
                        fallback_len += 1;
                    }
                }
            }

            drop(guards);

            // Process any slots that failed verification under lock via the full fallback path.
            if fallback_len > 0 {
                let fb = &mut fallback_indices[..fallback_len];
                fb.sort_unstable();
                let mut i = 0usize;
                while i < fb.len() {
                    let start_k = fb[i];
                    let mut run_len = 1u32;
                    while i + (run_len as usize) < fb.len()
                        && fb[i + (run_len as usize)] == start_k + run_len
                    {
                        run_len += 1;
                    }
                    crate::native_desc::note_direct_copy_fallback(run_len);
                    self.mirror_copy_batch(
                        dst_base + start_k,
                        dst_first_record + u64::from(offset + start_k) * step,
                        run_len,
                        step,
                    );
                    i += run_len as usize;
                }
            }

            offset += chunk_len;
        }
    }

    /// Mirrors a contiguous `CopyDescriptorsSimple` destination range
    /// `[first_slot .. first_slot + count)` in canonical ascending stripe-lock
    /// chunks, coalescing consecutive null/deferred-buffer descriptor writes into
    /// batched `ID3D12Device::CopyDescriptorsSimple` transfers from CPU-only
    /// `NullBlocks`.
    pub(crate) fn mirror_copy_batch(
        &self,
        first_slot: u32,
        first_record: u64,
        count: u32,
        step: u64,
    ) {
        if count == 0 {
            return;
        }
        if count == 1 || self.sampler {
            for k in 0..count {
                self.make_from(
                    first_slot + k,
                    first_record + u64::from(k) * step,
                    MirrorCause::Write,
                    false,
                );
            }
            return;
        }

        const CHUNK: usize = 32;
        let mut offset = 0u32;
        while offset < count {
            let chunk_len = ((count - offset) as usize).min(CHUNK);
            let base_slot = first_slot + offset;
            // Slots past the capped host heap are still handled one-by-one for the warn-once path.
            if base_slot + (chunk_len as u32) > self.count {
                for k in 0..chunk_len as u32 {
                    self.make_from(
                        base_slot + k,
                        first_record + u64::from(offset + k) * step,
                        MirrorCause::Write,
                        false,
                    );
                }
                offset += chunk_len as u32;
                continue;
            }

            // Acquire all stripes for this chunk in strictly ascending stripe index order
            // so concurrent batch or single-slot lockers can never deadlock.
            let mut stripe_ids = [0usize; CHUNK];
            let stripe_count =
                unique_sorted_stripes(base_slot, chunk_len, super::STRIPES, &mut stripe_ids);
            let mut guards = Vec::with_capacity(stripe_count);
            for &sid in &stripe_ids[..stripe_count] {
                guards.push(
                    self.records.stripes[sid]
                        .0
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner()),
                );
            }

            let mut pending_nulls = [(0u32, 0u8); CHUNK];
            let mut pending_len = 0usize;
            for k in 0..chunk_len as u32 {
                let slot = base_slot + k;
                let record = first_record + u64::from(offset + k) * step;
                if let Some(null_kind) = self.make_write_locked_batch(slot, record) {
                    pending_nulls[pending_len] = (slot, null_kind);
                    pending_len += 1;
                }
            }

            // Flush all coalesced null/deferred-buffer runs via batched `CopyDescriptorsSimple`
            // while still holding the canonical ascending stripe locks.
            if pending_len > 0 {
                let mut runs = [(0u32, 0u32, 0u8); CHUNK];
                let run_count = coalesce_null_runs(&pending_nulls[..pending_len], &mut runs);
                for &(run_start, run_len, kind_code) in &runs[..run_count] {
                    if !nulls::copy_null_run(
                        kind_code,
                        self.cpu(run_start),
                        run_len,
                        self.place.step,
                    ) {
                        for s in run_start..run_start + run_len {
                            self.make_null(s);
                        }
                    }
                }
            }

            drop(guards);
            offset += chunk_len as u32;
        }
    }

    /// Processes one `MirrorCause::Write` slot inside `mirror_copy_batch` with
    /// its stripe lock already held. Returns `Some(null_kind)` when the actual
    /// D3D12 null descriptor write can be deferred into the chunk's batched
    /// `CopyDescriptorsSimple` flush.
    fn make_write_locked_batch(&self, slot: u32, record: u64) -> Option<u8> {
        #[cfg(feature = "diagnostics")]
        {
            let [highest, past] = &super::DEVICE_WRITES;
            highest.fetch_max(u64::from(slot) + 1, Relaxed);
            if slot >= self.count {
                past.fetch_add(1, Relaxed);
            }
        }
        let made = &self.records.made[slot as usize];
        let before = made.load(Relaxed);
        let (key, named) = read_title(record);
        let would_be = if named.is_some() { key } else { 0 };
        let changes = before != would_be;
        if changes && crate::texevents::freed_held(record, named.as_ref(), false) {
            return None;
        }
        let Some(live) = named else {
            if before == 0 {
                crate::texevents::not_held(record);
                return None;
            }
            #[cfg(feature = "diagnostics")]
            self.say_let_go(slot, record, MirrorCause::Write, false, before);
            made.store(0, Release);
            self.invalidate_native_slot(slot);
            self.records.null[slot as usize].store(kind::PLAIN, Relaxed);
            self.set_shift(slot, 0);
            #[cfg(feature = "diagnostics")]
            self.set_null_why(slot, 0);
            self.keep(slot, None);
            self.note_buffer(slot, None);
            crate::texevents::not_shown(record);
            return Some(kind::PLAIN);
        };
        if before == key {
            crate::texevents::record_as_made(record);
            if before != 0
                && before != MOVED_ON
                && let Some(map) = self.native_map.as_deref()
                && !map.is_slot_valid(slot)
            {
                let of_registry = crate::texevents::takes(&live);
                let has_res = self.keeps(slot);
                let cls = crate::native_desc::classify_view(&live, of_registry, has_res);
                if !cls.is_buffer {
                    let class = if !self.sampler && !has_res {
                        crate::native_desc::ViewClass::Null
                    } else {
                        cls.class
                    };
                    map.ensure_valid(slot, class, cls.direct_copy_ok, false);
                }
            }
            return None;
        }

        // Fast batch deferral path: non-registry views that are deferred at `Write`
        // (`views_buffer()` or waiting texture) need only a typed null descriptor.
        if !crate::texevents::takes(&live) {
            let waiting = self.texture_to_wait_for(&live, record, MirrorCause::Write);
            let later = live.views_buffer() || waiting.is_some();
            if later {
                if live.views_buffer() && before == 0 {
                    crate::texevents::not_held(record);
                } else {
                    crate::texevents::not_shown(record);
                }
                self.note_buffer(slot, Some(&live));
                made.store(0, Release);
                self.invalidate_native_slot(slot);
                let wanted = nulls::kind_for(&live);
                let null_now = &self.records.null[slot as usize];
                let same_null = crate::perf_flags::opt_view_mirror()
                    && before == 0
                    && wanted != kind::NOT_NULL
                    && null_now.load(Relaxed) == wanted;
                self.set_shift(slot, 0);
                #[cfg(feature = "diagnostics")]
                self.set_null_why(slot, 0);
                if same_null {
                    return None;
                }
                self.keep(slot, None);
                if wanted != kind::NOT_NULL {
                    null_now.store(wanted, Relaxed);
                    return Some(wanted);
                }
                null_for(&live, self.cpu(slot));
                null_now.store(kind::NOT_NULL, Relaxed);
                return None;
            }
        }

        self.make_changed(slot, record, MirrorCause::Write, false, before, key, &live);
        None
    }

    /// The work behind [`HostHeap::mirror_by`]. With `again` the record is
    /// treated as changed whatever it holds ([`HostHeap::remake`]).
    ///
    /// For each slot, `made` holds the key of the record it was last made
    /// from. It is 0 while the slot is null or left for later, and
    /// [`MOVED_ON`] while a hold (`crate::texevents::hold`) keeps the slot on
    /// a view its record no longer names; any making of the record then
    /// redoes the slot, and a record without a view nulls it.
    fn make_from(&self, slot: u32, record: u64, by: MirrorCause, again: bool) -> Option<View> {
        let _zone = pegasus_tracy::zone_fine!("descriptor: host slot from its title record");
        let drawing = matches!(by, MirrorCause::Draw);
        // Diagnostics: the title slots device calls write, which must lie
        // below the host's own regions.
        #[cfg(feature = "diagnostics")]
        if !drawing {
            let [highest, past] = &super::DEVICE_WRITES;
            highest.fetch_max(u64::from(slot) + 1, Relaxed);
            if slot >= self.count {
                past.fetch_add(1, Relaxed);
            }
        }
        if slot >= self.count {
            // Only when the host caps the heap (NVIDIA): the highest title
            // slot beyond the cap seen so far, to warn once per new high.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if slot > HIGHEST.fetch_max(slot, Relaxed) {
                tracing::warn!(
                    slot,
                    count = self.count,
                    drawing,
                    "host view heap: title slot beyond the capped heap, left unmade"
                );
            }
            return None;
        }
        // Linearizable lock-free fast path for unchanged draw reads (`MirrorCause::Draw`, `!again`):
        // Writers clear `made` to `0` before modifying the host slot and only publish `key` with
        // `Release` AFTER descriptor, shift table, buffer bitmap, and `keep` are all written.
        // Confirming `made.load(Acquire) == key` after `read_title` guarantees zero torn/raced reads.
        if drawing && !again {
            let made = &self.records.made[slot as usize];
            let before = made.load(Acquire);
            if before != 0 && before != MOVED_ON {
                let (key, named) = read_title(record);
                if key == before
                    && let Some(live) = named
                    && made.load(Acquire) == key
                {
                    #[cfg(feature = "diagnostics")]
                    super::drawstat::add(super::drawstat::STRIPE_LOOKS, 1);
                    return Some(live);
                }
            }
        }
        let stripe_lock = self.records.stripe(slot);
        #[cfg(not(feature = "diagnostics"))]
        let _held = stripe_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // For a draw, the wait is timed only when another thread holds the
        // lock.
        #[cfg(feature = "diagnostics")]
        let _held = {
            use super::drawstat;
            let uncontended = drawing.then(|| {
                drawstat::add(drawstat::STRIPE_LOOKS, 1);
                stripe_lock.try_lock().ok()
            });
            uncontended.flatten().unwrap_or_else(|| {
                let _waiting =
                    drawing.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                stripe_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
        };
        let made = &self.records.made[slot as usize];
        let before = made.load(Relaxed);
        let (key, named) = read_title(record);
        // When the title freed a slot that showed one of the registry's
        // textures, the slot goes on showing it until the title's pool hands
        // the slot out again: lists may still pick it through an index taken
        // before the free (`crate::texevents::freed_held`; `crate::slotfree`
        // nulls it later). Only a making that would change the slot asks.
        let would_be = if named.is_some() { key } else { 0 };
        let changes = again || before != would_be;
        if changes && crate::texevents::freed_held(record, named.as_ref(), drawing) {
            return named;
        }
        let Some(live) = named else {
            self.record_gone(slot, record, by, again, before);
            return None;
        };
        if again || before != key {
            self.make_changed(slot, record, by, again, before, key, &live);
        } else if !drawing {
            // The title wrote the slot's own view back, which ends any hold
            // that kept the slot for a different record.
            crate::texevents::record_as_made(record);
            if before != 0
                && before != MOVED_ON
                && let Some(map) = self.native_map.as_deref()
                && !map.is_slot_valid(slot)
            {
                let of_registry = crate::texevents::takes(&live);
                let has_res = self.keeps(slot);
                let cls = crate::native_desc::classify_view(&live, of_registry, has_res);
                if !cls.is_buffer {
                    let class = if !self.sampler && !has_res {
                        crate::native_desc::ViewClass::Null
                    } else {
                        cls.class
                    };
                    map.ensure_valid(slot, class, cls.direct_copy_ok, false);
                }
            }
        }
        Some(live)
    }

    /// [`HostHeap::make_from`] when the record names no view of ours (it
    /// was never written, or its resource was released): the slot is left
    /// reading nothing.
    fn record_gone(&self, slot: u32, record: u64, by: MirrorCause, again: bool, before: u64) {
        if before == 0 {
            if by == MirrorCause::Draw {
                // Left for later and stale since: out of the set and the
                // table of strides.
                self.note_buffer(slot, None);
            } else {
                // (A slot made null meanwhile whose record names no view
                // now: a hold of it is over; the title's write ends it, not
                // a bind.)
                crate::texevents::not_held(record);
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.say_let_go(slot, record, by, again, before);
        #[cfg(not(feature = "diagnostics"))]
        let _ = again;
        self.records.made[slot as usize].store(0, Release);
        self.invalidate_native_slot(slot);
        let null = if self.sampler {
            kind::NOT_NULL
        } else {
            kind::PLAIN
        };
        self.records.null[slot as usize].store(null, Relaxed);
        self.make_null(slot);
        self.note_buffer(slot, None);
        crate::texevents::not_shown(record);
    }

    /// [`HostHeap::make_from`] for a record that changed since the slot was
    /// made (or is taken for changed). A hold may keep the slot as it is.
    #[allow(clippy::too_many_arguments)]
    fn make_changed(
        &self,
        slot: u32,
        record: u64,
        by: MirrorCause,
        again: bool,
        prior: u64,
        key: u64,
        named: &View,
    ) {
        let drawing = matches!(by, MirrorCause::Draw);
        let made = &self.records.made[slot as usize];
        // A record of `crate::texevents` whose texture's copy may not have
        // run before a list that reads this slot: the slot keeps showing the
        // same texture at its old levels until it has
        // (`crate::texevents::hold`; made then by the drain). `judged` is
        // what the registry had for the record when that was decided: the
        // slot is made of it.
        let of_registry = crate::texevents::takes(named);
        let judged = if of_registry {
            match crate::texevents::hold(record, key, named, drawing) {
                crate::texevents::Hold::Stay => {
                    // Made again and kept: the slot shows what this record
                    // made it of, while the record names another texture
                    // now; the making that ends the hold makes it.
                    if again && prior == key {
                        made.store(MOVED_ON, Release);
                        #[cfg(feature = "diagnostics")]
                        super::super::RECORDS[super::super::REMADE_KEPT].fetch_add(1, Relaxed);
                    }
                    return;
                }
                crate::texevents::Hold::MakeNow(making, found) => Some((making, found)),
            }
        } else {
            if named.views_buffer() && prior == 0 {
                // A buffer view in a slot made from nothing (as written buffer
                // views are) showed no texture: the registry is not asked.
                crate::texevents::not_held(record);
            } else {
                // Any other record (buffer, structure, a texture the registry
                // does not track) means the slot no longer shows a registry
                // texture, and whatever hold it had has ended.
                crate::texevents::not_shown(record);
            }
            None
        };
        self.note_buffer(slot, Some(named));
        let waiting = if drawing {
            None
        } else {
            self.texture_to_wait_for(named, record, by)
        };
        let later = !drawing && (named.views_buffer() || waiting.is_some());
        // Invalidate `made` BEFORE modifying the host slot so lock-free `Draw` readers fall
        // back to the stripe lock until descriptor, shift, and `keep` are all published below.
        made.store(0, Release);
        self.invalidate_native_slot(slot);
        let mut publish_key = if later { 0 } else { key };
        #[cfg(feature = "diagnostics")]
        let _timed = drawing.then(|| {
            use super::drawstat;
            let buffers = u64::from(named.views_buffer());
            drawstat::add(drawstat::MADE_BUFFERS, buffers);
            drawstat::span(drawstat::MIRRORS_MADE, drawstat::MIRRORS_MADE_T)
        });
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::forget_note();
            crate::nullviews::path(if drawing {
                crate::nullviews::PATH_DRAW
            } else {
                crate::nullviews::PATH_BY_WRITE
            });
        }
        let at = self.cpu(slot);
        // Only direct-copy candidates (samplers and non-buffer, non-RTAS, non-registry,
        // non-placed resource views) stage through the CPU-only shadow heap; buffers
        // (including `byteviews::srv` failure paths), RTAS, registry textures, and placed
        // textures write straight to `at` (`gpu_cpu`) with zero shadow copy overhead.
        let shadow_at = if !later
            && !of_registry
            && !named.views_buffer()
            && super::super::structure_address(named).is_none()
            && !matches!(named, View::Placed(..))
            && crate::native_desc::enabled()
        {
            self.shadow_cpu(slot)
        } else {
            None
        };
        let build_at = shadow_at.unwrap_or(at);
        // What the slot shows, with the bytes a raw buffer view begins early
        // by.
        let shown = if later {
            None
        } else if let Some(title) = super::super::structure_address(named) {
            // Ray tracing structure: the slot gets the host top-level
            // structure that lives at that address (`crate::rt`), for programs
            // that fetch it from the heap; the shift is the mark those
            // programs look for on exactly such slots.
            crate::rt::show(record, title, build_at)
                .map(|top| (Some(top), pegasus_shader::emit::SHIFT_STRUCTURE))
        } else if let Some((making, found)) = judged {
            // A placed texture of the registry, judged above: the texture
            // `crate::texevents::hold` found for it, under which it noted the
            // slot in the same step, so that a level handle's exchange or a
            // release after the judgement finds the slot and acts on it once
            // this making lets the lock go.
            let event = super::make::make_event_found(build_at, found.take());
            if event.is_none() {
                // The registry has no entry for it yet (or the texture cannot
                // be shown): the slot reads null and is not counted as made,
                // so the record's own event, which writes the same words,
                // makes it later. It shows nothing of the registry meanwhile.
                publish_key = 0;
                crate::texevents::unshown(record);
            } else if let Some(making) = making {
                crate::texevents::slot_made(making);
            }
            event.map(|(texture, _)| (texture, 0))
        } else {
            make(named, build_at)
        };
        if let Some(src_shadow) = shadow_at
            && let Some((ref shown_res, _)) = shown
            && let Some(host_ctx) = crate::host::host()
        {
            let heap_type = if self.sampler {
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            } else {
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            };
            // SAFETY: `src_shadow` lies in this heap's CPU-only (`FLAG_NONE`) shadow heap
            // and `at` lies in this heap's shader-visible heap.
            unsafe {
                host_ctx
                    .device
                    .CopyDescriptorsSimple(1, at, src_shadow, heap_type);
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::shows::wrote(src_shadow, None, "native_desc shadow staging");
                crate::shows::wrote(at, shown_res.as_ref(), "native_desc mirrored");
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = shown_res;
        }
        let shown_some = shown.is_some();
        // A slot with nothing to show gets the null that stands for its
        // view, unless it holds that null already (a slot made from nothing).
        let mut null_kept = false;
        let null_now = &self.records.null[slot as usize];
        match &shown {
            None if !self.sampler => {
                let wanted = nulls::kind_for(named);
                let same_null = crate::perf_flags::opt_view_mirror()
                    && prior == 0
                    && wanted != kind::NOT_NULL
                    && null_now.load(Relaxed) == wanted;
                if same_null {
                    null_kept = true;
                } else {
                    null_for(named, at);
                    null_now.store(wanted, Relaxed);
                }
            }
            None => {}
            Some(_) => null_now.store(kind::NOT_NULL, Relaxed),
        }
        // Diagnostics: a shader view the title placed over an object's
        // memory, made at its write.
        #[cfg(feature = "diagnostics")]
        if by == MirrorCause::Write
            && !of_registry
            && matches!(named, View::Placed(false, resource, _) if resource[0] != 1)
        {
            super::super::STATEMENT_MAKINGS[super::super::PLACED_WRITTEN].fetch_add(1, Relaxed);
            if shown.is_none() {
                super::super::STATEMENT_MAKINGS[super::super::PLACED_WRITTEN_NULL]
                    .fetch_add(1, Relaxed);
            }
        }
        let (resource, shift) = shown.unwrap_or((None, 0));
        let has_kept_resource = resource.is_some();
        self.set_shift(slot, shift);
        // A title slot keeps why it reads nothing for the draws that read it
        // later; a texture not copied yet is copied by then.
        #[cfg(feature = "diagnostics")]
        {
            let why = crate::nullviews::last_note();
            self.set_null_why(
                slot,
                if why == crate::nullviews::NOT_FILLED {
                    0
                } else {
                    why
                },
            );
        }
        if !null_kept {
            self.keep(slot, resource);
        }
        if publish_key != 0 {
            // Publish `key` strictly last with `Release` so lock-free `Draw` readers observe
            // the completed host descriptor, shift table, buffer bitmap, and held resource.
            made.store(publish_key, Release);
            if let Some(map) = self.native_map.as_deref() {
                let cls = crate::native_desc::classify_view(named, of_registry, has_kept_resource);
                if shown_some {
                    map.mark_valid(slot, cls.class, cls.direct_copy_ok, cls.is_buffer);
                } else {
                    map.mark_valid(
                        slot,
                        crate::native_desc::ViewClass::Null,
                        false,
                        cls.is_buffer,
                    );
                }
            }
        }
    }

    /// The texture object a view written outside a draw waits for: one
    /// with no host copy yet waits for it, as buffer views wait for a draw,
    /// and the slot is made when the texture gets its copy
    /// (`super::super::make_waiting`), or here when a draw reads the slot
    /// through a table. One the title fills and has stated written does not
    /// wait: its copy is made here, and its making queues its fill from the
    /// statement ahead of the next submission's lists (`crate::texevents`
    /// `object_made`); until then the copy holds the zeros a null slot
    /// reads. Not inside a submission's drain, whose lists that fill would
    /// be sent behind: there the slot waits and the next submission makes
    /// copy and slot (`super::super::stated_late`).
    fn texture_to_wait_for(&self, view: &View, handle: u64, by: MirrorCause) -> Option<usize> {
        let texture = view.waiting_texture()?;
        let this = texture as crate::object::This;
        let filled_by_title =
            |object| crate::resource::title_fills(object) && crate::texevents::object_told(object);
        if filled_by_title(this) {
            let drain = by == MirrorCause::Drain;
            if drain {
                super::super::stated_late(texture);
            }
            #[cfg(feature = "diagnostics")]
            super::super::STATEMENT_MAKINGS[if drain {
                super::super::COPY_LEFT_BY_DRAIN
            } else {
                super::super::COPY_AT_WRITE
            }]
            .fetch_add(1, Relaxed);
            if !drain {
                return None;
            }
        }
        super::super::wait_for(texture, handle);
        // A statement recorded between the question above and the slot's
        // waiting found no slot to make the copy for (`crate::texevents`
        // `feed`): asked again now that the slot waits, and the next
        // submission makes the copy.
        if by != MirrorCause::Drain && filled_by_title(this) {
            super::super::stated_late(texture);
        }
        Some(texture)
    }
}

/// Diagnostics: what a slot showed when its record went, and the texture it
/// lets go of with the null (`crate::slotfree::nulled`,
/// `crate::host::let_go_at_null`).
#[cfg(feature = "diagnostics")]
impl HostHeap {
    fn say_let_go(&self, slot: u32, record: u64, by: MirrorCause, again: bool, was: u64) {
        let of_buffer = self.buffer_set_contains(slot);
        let kept_now = || {
            self.kept.get(slot as usize).and_then(|cell| {
                cell.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone()
            })
        };
        const MOVED_TEXT: &str = "a record that has named a different texture since";
        const ENDED_TEXT: &str = "a view no longer alive";
        const OTHER_TEXT: &str = "some other kind of view";
        let what = || match view_of(was) {
            _ if was == MOVED_ON => MOVED_TEXT.to_owned(),
            // The title makes views of no resource (null views).
            Some(View::Shader(0, _) | View::Unordered(0, _, _)) => {
                "the title's own null view (no resource behind it)".to_owned()
            }
            Some(View::Shader(object, _) | View::Unordered(object, _, _)) => {
                format!(
                    "a view of an object, {}",
                    crate::resource::shape(object as crate::object::This)
                )
            }
            Some(View::Placed(_, desc, _)) => format!(
                "placed view of resource dimension {}, {} by {}, format {}",
                desc[0], desc[4], desc[6], desc[8]
            ),
            Some(_) => OTHER_TEXT.to_owned(),
            None => ENDED_TEXT.to_owned(),
        };
        let showed = crate::slotfree::nulled(record, of_buffer, what, || {
            let from = match view_of(was) {
                _ if was == MOVED_ON => MOVED_TEXT.to_owned(),
                Some(View::Placed(buffer, desc, words)) => {
                    let address = super::classify::placed_at(&words);
                    format!(
                        "placed view at {address:#x} (buffer {buffer}, resource dimension {}, view dimension {}), \
                         mip handle: {}",
                        desc[0],
                        words[1],
                        crate::mips::is_handle(address)
                    )
                }
                Some(View::Shader(_, words)) => format!(
                    "a view of an object, view dimension {:?}",
                    words.map(|w| w[1])
                ),
                Some(_) => OTHER_TEXT.to_owned(),
                None => ENDED_TEXT.to_owned(),
            };
            let remade = if again { ", remade" } else { "" };
            format!(
                "by {by:?}{remade}, made from {from}; host resource kept: {}; null reason until now: {}",
                kept_now().is_some(),
                self.null_why(slot)
            )
        });
        if let (Some(showed), Some(texture)) = (showed, kept_now()) {
            crate::host::let_go_at_null(&texture, slot, record, &showed, || {
                let mut sample = Vec::new();
                let mut others = 0;
                for (other, cell) in self.kept.iter().enumerate() {
                    let same = other != slot as usize && {
                        let shown = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        shown
                            .as_ref()
                            .is_some_and(|resource| resource.as_raw() == texture.as_raw())
                    };
                    if same {
                        others += 1;
                        if sample.len() < 8 {
                            sample.push(other as u32);
                        }
                    }
                }
                (others, sample)
            });
        }
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (a buffer view's slot must show the host copy that is
    /// brought up to date for it).
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let slot = self.kept.get(index as usize)?;
        let shown = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        Some(shown.as_ref()?.as_raw() == buffer.as_raw())
    }

    /// The key of the record title slot `index` was made from, read under
    /// its stripe lock.
    fn made_key(&self, index: u32) -> u64 {
        let _stripe = self
            .records
            .stripe(index)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.records
            .made
            .get(index as usize)
            .map_or(0, |made| made.load(Relaxed))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view; "null" for a slot never
    /// made or left null.
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let _stripe = self
            .records
            .stripe(index)
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = self.records.made.get(index as usize)?.load(Relaxed);
        if key == 0 {
            return Some("null".into());
        }
        let view = view_of(key)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = super::buffer_range(&view) {
            let on_host = crate::shadow::find(address, len.max(1)).map(|copy| copy.gpu(address));
            text += &format!(" title {address:#x}+{len:#x} host {on_host:#x?}");
        }
        Some(text)
    }

    /// The key of the view record the title's slot `handle` holds now; none
    /// for a record of another kind.
    fn title_key(handle: u64) -> Option<u64> {
        let [tag, index, generation] = super::super::read_record::<3>(handle);
        (tag == VIEW_TAG).then(|| key_of(index, generation))
    }

    /// [`HostHeap::describe_pick`] boiled down to numbers that show when
    /// something changed (`crate::pickwatch`): the key the host slot was
    /// made from, the raw pointer of the resource it keeps, the key of the
    /// view in the title's slot at `record` (0 when it is not one of ours),
    /// and for a registry texture its fill state (1 first copy drained, 2
    /// not yet, 3 no entry; 0 when the registry does not track it).
    /// [`NO_PICK`] for a sampler heap or a slot past the title's range.
    pub(crate) fn pick_key(&self, slot: u32, record: Option<u64>) -> (u64, usize, u64, u8) {
        let limit = pegasus_shader::emit::view_title_limit();
        let clamped = limit != 0 && slot >= limit;
        if self.sampler || slot >= self.count || clamped {
            return NO_PICK;
        }
        let from = self.made_key(slot);
        let held = self.kept.get(slot as usize).and_then(|cell| {
            let shown = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            shown.as_ref().map(|resource| resource.as_raw() as usize)
        });
        let now = record
            .filter(|&at| at != 0)
            .and_then(Self::title_key)
            .unwrap_or(0);
        let fill = view_of(now)
            .filter(crate::texevents::takes)
            .map_or(0, |tracked| {
                crate::texevents::peek_ready(&tracked)
                    .map_or(3, |drained| if drained { 1 } else { 2 })
            });
        (from, held.unwrap_or(0), now, fill)
    }

    /// [`HostHeap::describe_pick`]'s answer for a heap or an index whose
    /// pick never reaches a title slot of ours; `None` for one that does.
    fn pick_outside(&self, slot: u32) -> Option<String> {
        // Programs clamp a computed index to the last of the host's title
        // slots (`pegasus_shader::emit::view_title_limit`), which is null.
        let limit = pegasus_shader::emit::view_title_limit();
        let text = if self.sampler {
            "sampler heap: no views to pick".to_owned()
        } else if limit != 0 && slot >= limit {
            format!(
                "CLAMPED: index at or beyond {limit}, where the host's title slots stop (title heap size {}), so the \
                 program reads the null slot and gets zeros",
                self.count
            )
        } else if slot >= self.count {
            format!(
                "index beyond the title's {} slots: a host-owned slot (the null slot follows the title's range)",
                self.count
            )
        } else {
            return None;
        };
        Some(text)
    }

    /// One line on what a shader picking title slot `slot` of this view heap
    /// actually reads (`PEGASUS_DUMP_DRAW_BYTES` `slot@`). It names the
    /// resource the host slot keeps (dimension, size, levels, format) or says
    /// the slot is null and reads zeros; the view the slot was made from and
    /// whether the title's slot at `record` still holds that view; the
    /// reason a placed texture view reads nothing, if any; and, for a
    /// registry texture (`crate::texevents`), whether its first copy has
    /// drained. It describes the moment of the call on the recording thread:
    /// slots waiting for a texture's host copy are only made at submission
    /// (`crate::descriptor::make_waiting`).
    pub(crate) fn describe_pick(&self, slot: u32, record: Option<u64>) -> String {
        use core::fmt::Write;
        if let Some(outside) = self.pick_outside(slot) {
            return outside;
        }
        let from = self.made_key(slot);
        let held = self
            .kept
            .get(slot as usize)
            .and_then(|cell| cell.lock().unwrap_or_else(|p| p.into_inner()).clone());
        let mut line = match &held {
            Some(kept) => {
                // SAFETY: the slot keeps this resource alive while we hold it.
                let desc = unsafe { kept.GetDesc() };
                format!(
                    "keeps {:?}, {} by {} by {}, {} levels, format {}",
                    desc.Dimension,
                    desc.Width,
                    desc.Height,
                    desc.DepthOrArraySize,
                    desc.MipLevels,
                    desc.Format.0
                )
            }
            None => "NULL (holds no resource: reads zeros)".to_owned(),
        };
        let words = |key: u64| -> String {
            view_of(key)
                .map_or("a view gone since".to_owned(), |view| format!("{view:?}"))
                .chars()
                .take(200)
                .collect()
        };
        match from {
            0 => line.push_str("; not made from any view (never made, nulled, or waiting)"),
            source => {
                let _ = write!(line, "; made from {}", words(source));
            }
        }
        let in_title = record.filter(|&at| at != 0).map(Self::title_key);
        match in_title {
            None => line.push_str("; no title slot"),
            Some(None) => line.push_str("; title slot holds a record that is not one of our views"),
            Some(Some(key)) if key == from => line.push_str("; the title's slot holds that view"),
            Some(Some(other)) => {
                let _ = write!(
                    line,
                    "; title slot now holds a DIFFERENT view: {}",
                    words(other)
                );
            }
        }
        let reason = self.null_why(slot);
        if reason == crate::nullviews::MISMATCH {
            let _ = write!(line, "; {}", crate::nullviews::name(reason));
        } else if reason != 0 {
            let _ = write!(line, "; reads nothing: {}", crate::nullviews::name(reason));
        }
        // For a registry texture: whether its first copy has landed.
        let current = in_title.flatten().and_then(view_of);
        if let Some(tracked) = current
            .as_ref()
            .filter(|view| crate::texevents::takes(view))
        {
            let state = match crate::texevents::peek_ready(tracked) {
                Some(true) => "first copy done",
                Some(false) => "first copy still pending",
                None => "no registry entry with that description at its address",
            };
            let _ = write!(line, "; registry texture: {state}");
        }
        line
    }
}

/// Computes the strictly ascending, deduplicated list of stripe indices guarding
/// `[first_slot .. first_slot + len)` into `out`, returning the unique count.
fn unique_sorted_stripes(
    first_slot: u32,
    len: usize,
    stripe_count: usize,
    out: &mut [usize],
) -> usize {
    debug_assert!(len <= out.len());
    for i in 0..len {
        out[i] = crate::pegasus_record::made_stripe_index(first_slot + i as u32, stripe_count);
    }
    let slice = &mut out[..len];
    slice.sort_unstable();
    let mut write = 0usize;
    for read in 0..len {
        if write == 0 || slice[read] != slice[write - 1] {
            slice[write] = slice[read];
            write += 1;
        }
    }
    write
}

/// Coalesces ascending `(slot, kind_code)` null writes into contiguous
/// `(run_start, run_len, kind_code)` runs suitable for batched `CopyDescriptorsSimple`.
fn coalesce_null_runs(pending: &[(u32, u8)], out: &mut [(u32, u32, u8)]) -> usize {
    if pending.is_empty() {
        return 0;
    }
    let mut runs = 0usize;
    let (mut cur_start, mut cur_kind) = pending[0];
    let mut cur_len = 1u32;
    for &(slot, kind_code) in &pending[1..] {
        if kind_code == cur_kind && slot == cur_start + cur_len {
            cur_len += 1;
        } else {
            out[runs] = (cur_start, cur_len, cur_kind);
            runs += 1;
            cur_start = slot;
            cur_kind = kind_code;
            cur_len = 1;
        }
    }
    out[runs] = (cur_start, cur_len, cur_kind);
    runs + 1
}

#[cfg(test)]
mod batch_mirror_tests {
    use super::*;

    #[test]
    fn unique_sorted_stripes_is_strictly_ascending_and_deduplicated() {
        let mut buf = [0usize; 32];
        // Across a small stripe count (8), 32 contiguous slots must deduplicate cleanly to 0..8.
        let n = unique_sorted_stripes(5, 32, 8, &mut buf);
        assert_eq!(n, 8);
        assert_eq!(&buf[..n], &[0, 1, 2, 3, 4, 5, 6, 7]);
        // Across full STRIPES (512), 32 contiguous slots wrapping past 512 stay sorted & unique.
        let n2 = unique_sorted_stripes(500, 32, super::super::STRIPES, &mut buf);
        assert_eq!(n2, 32);
        assert!(buf[..n2].windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn coalesce_null_runs_groups_contiguous_same_kind_slots() {
        let pending = [
            (10, kind::BUFFER_READ),
            (11, kind::BUFFER_READ),
            (12, kind::BUFFER_READ),
            (13, kind::PLAIN),
            (15, kind::PLAIN),
            (16, kind::PLAIN),
            (17, kind::CONSTANTS),
        ];
        let mut runs = [(0u32, 0u32, 0u8); 8];
        let count = coalesce_null_runs(&pending, &mut runs);
        assert_eq!(
            &runs[..count],
            &[
                (10, 3, kind::BUFFER_READ),
                (13, 1, kind::PLAIN),
                (15, 2, kind::PLAIN),
                (17, 1, kind::CONSTANTS),
            ]
        );
    }
}
