//! Memory a host list hands out while it records and keeps until its
//! reset: upload buffers, bump-allocated scratch in chunks of upload
//! memory, the indirect-work budget words, and the device-local buffer
//! the clamped indirect arguments are written to.

use std::ptr::NonNull;
use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::{
    self as d3d12, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, ID3D12Resource,
};
use windows::core::{Interface, InterfaceRef};

use super::list_notes::locked;
use super::steps::Step;
use super::{
    BUDGET_SPENT, CLAMP_NOTES, DIRTY_SCRATCH, Host, HostList, MESH_GROUPS, SCRATCH_CHUNK,
    SCRATCH_FIRST, host, name, scratch_buffer, take_chunk, transition,
};
use crate::heaps::{self, HeapKind};
use crate::{hostmem::HostPool, pegasus_record::bump_aligned};

/// A buffer the list holds, lent without a reference of its own.
type Lent<'a> = InterfaceRef<'a, ID3D12Resource>;

/// Where scratch bytes were placed: with a view asked for, the buffer and
/// the offset in it; the card's address; the CPU's pointer.
type Placed<'a> = (Option<(Lent<'a>, u64)>, u64, *mut u8);

/// The budget's 32-bit words that the clamp writes and the list's start
/// zeroes: the budget, the largest and the total mesh group counts, two
/// unused, two clamp counters, and three of the record check.
const BUDGET_WORDS: usize = 10;

/// Bytes of the budget the list's end copies from the card's copy.
const BUDGET_BYTES: u64 = 4 * BUDGET_WORDS as u64;

/// Spent budget from which a run counts as having run out of it.
const RAN_OUT: u64 = 1 << 27;

/// The least size of the indirect arguments buffer, and its step.
const INDIRECT_STEP: u64 = 64 << 10;

/// `buffer`, lent for as long as the list's borrow.
///
/// # Safety
/// The list holds `buffer` until its reset or release, which no
/// recording call that borrows the list sees happen.
unsafe fn lend<'a>(buffer: &ID3D12Resource) -> Lent<'a> {
    // SAFETY: a live COM pointer is not null; the caller vouches for its life.
    unsafe { InterfaceRef::from_raw(NonNull::new_unchecked(buffer.as_raw())) }
}

/// Reads what the clamp noted in the budget's words during the list's
/// last run into the frame's counters, then zeroes the words.
///
/// # Safety
/// `words` points at the list's mapped budget, which the card is not
/// using (the list is not running).
unsafe fn take_budget_notes(words: *mut u32) {
    // SAFETY: promised by the caller; every index is below BUDGET_WORDS.
    unsafe {
        let word = |k: usize| u64::from(words.add(k).read_volatile());
        // Mesh dispatches: the largest group count asked for, and all.
        let (largest, all) = (word(1), word(2));
        MESH_GROUPS[0].fetch_max(largest, Relaxed);
        MESH_GROUPS[1].fetch_add(all, Relaxed);
        // What the run spent of the budget, and whether it ran out.
        let spent = word(0);
        BUDGET_SPENT[0].fetch_max(spent, Relaxed);
        if spent >= RAN_OUT {
            BUDGET_SPENT[1].fetch_add(1, Relaxed);
        }
        for (counter, k) in CLAMP_NOTES.iter().zip(5..) {
            counter.fetch_add(word(k), Relaxed);
        }
        // The check of records executed as made (`crate::indirect::record_check`).
        #[cfg(feature = "diagnostics")]
        {
            let exempt = &crate::indirect::EXEMPT_ASKED;
            exempt[0].fetch_add(word(7), Relaxed);
            exempt[1].fetch_max(word(8), Relaxed);
            exempt[2].fetch_max(word(9), Relaxed);
        }
        for k in 0..BUDGET_WORDS {
            words.add(k).write_volatile(0);
        }
    }
}

impl HostList {
    /// Pooled 512-byte-aligned (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`) upload
    /// slice cut from the list's reusable scratch chunks for `CopyTextureRegion`
    /// uploads `<= SCRATCH_CHUNK` (`4 MiB`), avoiding per-call `CreatePlacedResource`
    /// and `Release` BAR churn (`D46-P3`).
    pub(crate) fn scratch_texture_upload(
        &self,
        bytes: u64,
    ) -> Option<(ID3D12Resource, u64, *mut u8)> {
        if bytes > SCRATCH_CHUNK {
            return None;
        }
        let (place, _, cpu) = self.scratch_at_aligned(bytes, 512, true)?;
        let (lent, offset) = place?;
        Some((lent.to_owned(), offset, cpu))
    }

    /// A mapped write-only upload buffer of `bytes` bytes that the list holds
    /// until its reset (one buffer per call). Routes to ReBAR `GPU_UPLOAD` VRAM
    /// when Resident Mode has headroom (strictly CPU-write-only via `Step::UploadFill`),
    /// falling back to L0 `UPLOAD`.
    pub(crate) fn upload(&self, on: &Host, bytes: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, mapped) = if crate::resident::use_bar_upload(bytes)
            && let Some(bar) = on.card_mapped_buffer(HostPool::Upload, bytes)
        {
            crate::resident::note_bar_upload(bytes);
            bar
        } else {
            on.upload_buffer(HostPool::Upload, bytes)?
        };
        name(&buffer, || format!("list upload {bytes:#x}"));
        self.deferred().hold_upload(buffer.clone(), bytes);
        Some((buffer, mapped))
    }

    /// `bytes` bytes of upload memory on 256 bytes, held until the reset:
    /// the card's address and the CPU's pointer.
    pub(crate) fn scratch(&self, bytes: u64) -> Option<(u64, *mut u8)> {
        let (_, card, cpu) = self.scratch_at_aligned(bytes, 256, false)?;
        Some((card, cpu))
    }

    /// [`HostList::scratch`] for a view of the bytes: the buffer, their
    /// offset in it, the card's address and the CPU's pointer.
    ///
    /// The buffer is lent, not counted: no reference is added, and none is
    /// let go when the caller is done (under vkd3d-proton every recording
    /// thread's binds moved that count). The list holds the buffer until
    /// its reset or release (`HostList::forget_recording` gives its chunks back and
    /// lets go of its uploads), which happens only with the list closed
    /// and its submissions run, never during a recording call that holds
    /// the list; within such a call the buffer lives. A caller keeping it
    /// longer takes its own reference (`InterfaceRef::to_owned`).
    pub(crate) fn scratch_view(&self, bytes: u64) -> Option<(Lent<'_>, u64, u64, *mut u8)> {
        let (place, card, cpu) = self.scratch_at_aligned(bytes, 256, true)?;
        let (lent, at) = place?;
        Some((lent, at, card, cpu))
    }

    /// [`HostList::scratch_view`] for raw byte-address views (the slot
    /// tables, `t252`): on 16 bytes with `PEGASUS_OPT_FAST_RECORD`, which
    /// saves the padding a constant view's 256 would cost; else on 256.
    pub(crate) fn scratch_raw_view(&self, bytes: u64) -> Option<(Lent<'_>, u64, u64, *mut u8)> {
        let packing = match crate::perf_flags::opt_fast_record() {
            true => 16,
            false => 256,
        };
        let (place, card, cpu) = self.scratch_at_aligned(bytes, packing, true)?;
        let (lent, at) = place?;
        Some((lent, at, card, cpu))
    }

    /// Places `bytes` bytes on `packing` in the list's scratch chunks
    /// (constant views on 256 bytes and raw views on 16 share them), with
    /// the buffer lent when `view`. More than a chunk gets a buffer of its
    /// own, held as an upload.
    fn scratch_at_aligned(&self, bytes: u64, packing: u64, view: bool) -> Option<Placed<'_>> {
        let on = host()?;
        let mut scratch = locked(&self.scratch);
        let rounded = bytes.max(1).next_multiple_of(packing);
        if rounded > SCRATCH_CHUNK {
            let whole = rounded.next_multiple_of(256);
            let (buffer, cpu) = scratch_buffer(on, whole)?;
            name(&buffer, || format!("list scratch {whole:#x}"));
            // SAFETY: the buffer is alive.
            let card = unsafe { buffer.GetGPUVirtualAddress() };
            // SAFETY: held as an upload just below, until the reset.
            let lent = view.then(|| (unsafe { lend(&buffer) }, 0));
            self.deferred().hold_upload(buffer, whole);
            return Some((lent, card, cpu));
        }
        // The chunk in use if the bytes fit what is left of it, else the
        // next one that has room, else a new one: a small one if it is
        // the list's first, else a whole chunk.
        let mut fitted = None;
        while scratch.current < scratch.chunks.len() {
            let room = scratch.chunks[scratch.current].1;
            fitted = bump_aligned(scratch.used, room, bytes, packing);
            if fitted.is_some() {
                break;
            }
            scratch.current += 1;
            scratch.used = 0;
        }
        let (offset, after) = match fitted {
            Some(found) => found,
            None => {
                let small = scratch.chunks.is_empty() && rounded <= SCRATCH_FIRST;
                let size = if small { SCRATCH_FIRST } else { SCRATCH_CHUNK };
                let chunk = take_chunk(on, size)?;
                scratch.chunks.push((chunk, size));
                scratch.used = 0;
                self.mark_dirty(DIRTY_SCRATCH);
                bump_aligned(0, size, bytes, packing)?
            }
        };
        scratch.used = after;
        let chunk = &scratch.chunks[scratch.current].0;
        // SAFETY: the chunk is the list's until its reset or release.
        let lent = view.then(|| (unsafe { lend(&chunk.buffer) }, offset));
        let cpu = (chunk.data + offset as usize) as *mut u8;
        Some((lent, chunk.gpu + offset, cpu))
    }

    /// The bytes of scratch chunks the list holds now (none after a reset).
    pub(crate) fn scratch_kept(&self) -> u64 {
        if !self.is_dirty(DIRTY_SCRATCH) {
            return 0;
        }
        let scratch = locked(&self.scratch);
        scratch.chunks.iter().map(|(_, size)| size).sum()
    }

    /// The card's address of the list's indirect-work budget. The budget
    /// lives in mapped memory and, where the list can zero it itself, in
    /// the card's own memory too (the address is then that copy's). The
    /// first ask after a reset has the budget zeroed at each submission:
    /// the mapped words by a host step that first takes what the last run
    /// noted there, the card's copy at this point of the list.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (mapped, words) = self
            .budget
            .get_or_init(|| {
                let (buffer, cpu) = host()?.shared_buffer(HostPool::Bind, 256)?;
                Some((buffer, cpu as usize))
            })
            .as_ref()?;
        let on_card = self
            .card_budget
            .get_or_init(|| self.budget_on_card())
            .as_ref();
        let first_ask = {
            let mut work = self.deferred();
            let first = !work.budget_zeroed;
            if first {
                work.budget_zeroed = true;
                let at = *words;
                // SAFETY: the list's own mapped words; the step runs at the
                // submission, before the list does.
                let take = move || unsafe { take_budget_notes(at as *mut u32) };
                work.copies.push(Step::Host(Box::new(take)));
            }
            first
        };
        if let (true, Some(card)) = (first_ask, on_card) {
            self.record_budget_zeroing(card);
        }
        let used = on_card.unwrap_or(mapped);
        // SAFETY: the buffer is alive.
        Some(unsafe { used.GetGPUVirtualAddress() })
    }

    /// A copy of the budget's words in device-local memory, made only when
    /// the list can write zeros there itself (`WriteBufferImmediate`): the
    /// clamp charges the budget with two atomics or more per clamp, and on
    /// a card with memory of its own each would cross the bus to mapped
    /// memory.
    fn budget_on_card(&self) -> Option<ID3D12Resource> {
        let words = host()?.uav_buffer(HostPool::Bind, 256)?;
        name(&words, || "indirect budget".to_owned());
        Some(words)
    }

    /// Records the zeroing of the card's budget before the list's first
    /// clamp: from common to a copy destination, written, then left for
    /// unordered access until the close copies it out
    /// ([`HostList::budget_back_at_close`]).
    fn record_budget_zeroing(&self, card: &ID3D12Resource) {
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        let writer = &self.list_v7;
        // SAFETY: the buffer is alive.
        let base = unsafe { card.GetGPUVirtualAddress() };
        let mut zeros = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER::default(); BUDGET_WORDS];
        for (k, zero) in zeros.iter_mut().enumerate() {
            zero.Dest = base + 4 * k as u64;
        }
        let list = &self.list;
        // SAFETY: the list is open; the buffer is the list's and in the
        // common state when each recording starts.
        unsafe {
            let to_copy = transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            list.ResourceBarrier(&[to_copy]);
            writer.WriteBufferImmediate(BUDGET_WORDS as u32, zeros.as_ptr(), None);
            let to_clamp = transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            list.ResourceBarrier(&[to_clamp]);
        }
    }

    /// At the close, if this recording zeroed the card's budget: its words
    /// (the budget spent and the notes on mesh records) are copied to the
    /// mapped ones, read at the next submission, and it goes back to
    /// common.
    pub(super) fn budget_back_at_close(&self) {
        // Lock-free fast-path: `budget` and `card_budget` are lazily allocated via
        // `OnceLock` only when a clamped indirect dispatch uses them, avoiding a
        // per-list `deferred()` mutex lock on every `HostList::close()`.
        let Some(Some(card)) = self.card_budget.get() else {
            return;
        };
        let Some(Some((mapped, _))) = self.budget.get() else {
            return;
        };
        if !self.deferred().budget_zeroed {
            return;
        }
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        let list = &self.list;
        // SAFETY: the list is open; both buffers are the list's. The mapped
        // one is promoted from common to a copy destination.
        unsafe {
            let to_source = transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.ResourceBarrier(&[to_source]);
            list.CopyBufferRegion(mapped, 0, card, 0, BUDGET_BYTES);
            let to_rest = transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            );
            list.ResourceBarrier(&[to_rest]);
        }
    }

    /// A device-local buffer of at least `bytes` bytes, open to unordered
    /// access, for clamped indirect arguments, kept across the list's
    /// executions and resets. Outgrown, it is replaced by one at least
    /// twice as big; the old one is held until the reset.
    pub(crate) fn indirect_scratch(&self, bytes: u64) -> Option<ID3D12Resource> {
        let wanted = bytes.max(INDIRECT_STEP);
        let mut current = locked(&self.indirect_args);
        let had = match current.as_ref() {
            Some((buffer, size)) if *size >= wanted => return Some(buffer.clone()),
            Some((_, size)) => *size,
            None => 0,
        };
        let size = had
            .saturating_mul(2)
            .max(wanted)
            .next_multiple_of(INDIRECT_STEP);
        // Placed in a heap of ours (`crate::heaps`): a clamp writes its
        // place before the execution it serves fetches from there.
        let on = host()?;
        let counted_in = HostPool::Bind;
        let placed = heaps::placed_buffer(
            &on.device,
            HeapKind::CardMemory,
            counted_in,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let buffer = placed.or_else(|| on.uav_buffer(counted_in, size))?;
        name(&buffer, || format!("indirect arguments {size:#x}"));
        let outgrown = current.replace((buffer.clone(), size));
        drop(current);
        if let Some((old, _)) = outgrown {
            self.keep(&old);
        }
        Some(buffer)
    }

    /// A place of `bytes` bytes in the indirect arguments buffer
    /// (see [`HostList::indirect_scratch`]) not written by an earlier
    /// clamp of this recording: where the last one ended, in a bigger buffer when
    /// this one is full (nothing of this recording reads the full one). A
    /// clamp's write is ordered behind nothing, so it must not land where
    /// an earlier execution of the list fetches. The buffer and the offset.
    pub(crate) fn indirect_slot(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let start = self.deferred().indirect_used;
        let end = start.checked_add(bytes)?;
        let buffer = self.indirect_scratch(end)?;
        self.deferred().indirect_used = end;
        Some((buffer, start))
    }
}
