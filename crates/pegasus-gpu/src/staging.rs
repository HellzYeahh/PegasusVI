//! Upload staging: slices of persistently mapped 16 MiB upload arenas.
//!
//! Sub-allocates 16-byte-aligned upload slices out of `16 MiB` persistent-mapped
//! `D3D12_HEAP_TYPE_UPLOAD` arenas while keeping all D3D12 `CreateCommittedResource`
//! calls completely outside the caller's staging mutex (`cut` / `cut_raw` returns
//! `Err(ArenaAsk)` when fresh memory is needed; the caller drops its lock, invokes
//! `ArenaAsk::allocate()`, re-acquires the lock, and completes via `cut_with` / `cut_from`).
//!
//! # GPU Fence-Gated Recycling Invariant
//! An arena slot is ONLY reused or trimmed when `pending_cuts == 0` AND
//! `completed_fence >= highest_submit_fence`. Slot indices remain strictly stable
//! across idle trims so queued copy descriptors referencing an arena index never
//! invalidate.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

const ARENA_CAPACITY: u64 = 16 << 20;
const MAX_ARENA_SLICE: u64 = 4 << 20;
const SLICE_ALIGN: u64 = 16;
const SPARE_IDLE_MS: u64 = 5_000;

/// Upload slice holding a cloned `ID3D12Resource` handle.
pub(crate) struct UploadPiece {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) cpu_ptr: *mut u8,
    pub(crate) arena_index: Option<usize>,
    /// True when backed by ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` (strictly write-only + WC fence).
    pub(crate) is_bar: bool,
}

/// Zero-COM-overhead arena slice: avoids per-cut `AddRef`/`Release` under a hot
/// staging lock; `own_buffer` is populated only for standalone `> 4 MiB` uploads.
pub(crate) struct RawPiece {
    pub(crate) own_buffer: Option<ID3D12Resource>,
    pub(crate) offset: u64,
    pub(crate) cpu_ptr: *mut u8,
    pub(crate) arena_index: Option<usize>,
    /// True when backed by ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` (strictly write-only + WC fence).
    pub(crate) is_bar: bool,
}

/// Pure GPU-fence-gated lifecycle ledger for a single staging arena.
#[derive(Default, Debug, Clone, Copy)]
struct ArenaFenceState {
    /// Cuts handed out and not yet claimed by a GPU submission.
    pending_cuts: u32,
    /// Highest GPU submission fence that references any slice of this arena.
    retired_fence: u64,
    /// Timestamp (ms) when this arena first became idle and reusable.
    idle_since_ms: Option<u64>,
}

impl ArenaFenceState {
    #[inline]
    fn can_recycle(&self, completed_fence: u64) -> bool {
        self.pending_cuts == 0 && completed_fence >= self.retired_fence
    }

    #[inline]
    fn note_cut(&mut self) {
        self.pending_cuts += 1;
        self.idle_since_ms = None;
    }

    #[inline]
    fn note_submitted(&mut self, cut_count: u32, submit_fence: u64) {
        self.pending_cuts = self.pending_cuts.saturating_sub(cut_count);
        self.retired_fence = self.retired_fence.max(submit_fence);
    }

    #[inline]
    fn check_expired(&mut self, completed_fence: u64, now_ms: u64, idle_ms: u64) -> bool {
        if !self.can_recycle(completed_fence) {
            return false;
        }
        let first_idle = *self.idle_since_ms.get_or_insert(now_ms);
        now_ms.saturating_sub(first_idle) >= idle_ms
    }
}

struct ArenaSlot {
    upload: ID3D12Resource,
    mapped_base: *mut u8,
    used: u64,
    is_bar: bool,
    fence_state: ArenaFenceState,
}

impl ArenaSlot {
    fn from_made(made: MadeUpload) -> Self {
        Self {
            upload: made.upload,
            mapped_base: made.mapped_base,
            used: 0,
            is_bar: made.is_bar,
            fence_state: ArenaFenceState::default(),
        }
    }

    #[inline]
    fn fits(&self, aligned_len: u64) -> bool {
        self.used + aligned_len <= ARENA_CAPACITY
    }

    #[inline]
    fn bump(&mut self, aligned_len: u64) -> (u64, *mut u8) {
        let offset = self.used;
        self.used += aligned_len;
        self.fence_state.note_cut();
        // SAFETY: `offset + aligned_len <= ARENA_CAPACITY`, inside the persistent upload map.
        let dst = unsafe { self.mapped_base.add(offset as usize) };
        (offset, dst)
    }
}

/// Per-subsystem collection of reusable `16 MiB` upload arenas.
pub(crate) struct Staging {
    /// Arenas by stable index (`None` = trimmed idle slot reusable by later arenas).
    arenas: Vec<Option<ArenaSlot>>,
    active_slot: Option<usize>,
    debug_label: &'static str,
    on_alloc: fn(bool, u64),
}

// SAFETY: caller serializes access to `Staging` behind its mutex; `ID3D12Resource` is free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// Creates an empty staging pool labeled `debug_label` with allocation callback `on_alloc`.
    pub(crate) const fn new(debug_label: &'static str, on_alloc: fn(bool, u64)) -> Self {
        Self {
            arenas: Vec::new(),
            active_slot: None,
            debug_label,
            on_alloc,
        }
    }

    #[inline]
    fn build_want(&self, byte_len: u64, standalone: bool) -> ArenaAsk {
        ArenaAsk {
            byte_len,
            standalone,
            debug_label: self.debug_label,
            on_alloc: self.on_alloc,
        }
    }

    /// Whether the active arena has room. The active arena is never
    /// trimmed, so its slot being empty is a bug and panics.
    #[inline]
    fn active_fits(&self, aligned_len: u64) -> bool {
        self.active_slot.is_some_and(|idx| {
            let slot = self.arenas[idx].as_ref();
            slot.expect("the active arena is never trimmed")
                .fits(aligned_len)
        })
    }

    fn ensure_active_slot(&mut self, raw_len: u64) -> Result<(usize, u64), ArenaAsk> {
        if raw_len > MAX_ARENA_SLICE {
            return Err(self.build_want(raw_len, true));
        }
        let aligned = raw_len.max(1).next_multiple_of(SLICE_ALIGN);
        if !self.active_fits(aligned) {
            let completed = crate::host::finished_through();
            let recyclable = self.arenas.iter().position(|entry| {
                entry
                    .as_ref()
                    .is_some_and(|slot| slot.fence_state.can_recycle(completed))
            });
            let Some(chosen) = recyclable else {
                return Err(self.build_want(raw_len, false));
            };
            if let Some(slot) = self.arenas[chosen].as_mut() {
                slot.used = 0;
            }
            self.active_slot = Some(chosen);
        }
        Ok((self.active_slot.expect("active slot guaranteed"), aligned))
    }

    fn install_arena(&mut self, made: MadeUpload, aligned_len: u64) -> usize {
        let new_slot = ArenaSlot::from_made(made);
        let idx = match self.arenas.iter().position(Option::is_none) {
            Some(reused) => {
                self.arenas[reused] = Some(new_slot);
                reused
            }
            None => {
                self.arenas.push(Some(new_slot));
                self.arenas.len() - 1
            }
        };
        if !self.active_fits(aligned_len) {
            self.active_slot = Some(idx);
        }
        self.active_slot.expect("active slot initialized")
    }

    /// Takes `aligned` bytes from arena `slot_idx` (which must be live).
    fn take_from(&mut self, slot_idx: usize, aligned: u64) -> Landed {
        let arena = self.arenas[slot_idx].as_mut().expect("live active slot");
        let is_bar = arena.is_bar;
        let (offset, data) = arena.bump(aligned);
        Landed::Arena {
            slot_idx,
            offset,
            data,
            is_bar,
        }
    }

    /// Puts out-of-lock memory to use: a standalone buffer becomes the whole
    /// piece, an arena is installed and the piece cut from it. Gives `made`
    /// back when it cannot serve `byte_len`.
    fn land(&mut self, byte_len: u64, made: MadeUpload) -> Result<Landed, MadeUpload> {
        let fits = if made.standalone {
            made.capacity >= byte_len
        } else {
            byte_len <= MAX_ARENA_SLICE
        };
        match (fits, made.standalone) {
            (false, _) => Err(made),
            (true, true) => Ok(Landed::Alone {
                buffer: made.upload,
                data: made.mapped_base,
                is_bar: made.is_bar,
            }),
            (true, false) => {
                let aligned = byte_len.max(1).next_multiple_of(SLICE_ALIGN);
                let slot_idx = self.install_arena(made, aligned);
                Ok(self.take_from(slot_idx, aligned))
            }
        }
    }

    /// A new handle on the buffer of arena `slot_idx` (which must be live).
    fn upload_of(&self, slot_idx: usize) -> ID3D12Resource {
        let arena = self.arenas[slot_idx].as_ref().expect("live active slot");
        arena.upload.clone()
    }

    fn piece(&self, landed: Landed) -> UploadPiece {
        match landed {
            Landed::Arena {
                slot_idx,
                offset,
                data,
                is_bar,
            } => UploadPiece {
                buffer: self.upload_of(slot_idx),
                offset,
                cpu_ptr: data,
                arena_index: Some(slot_idx),
                is_bar,
            },
            Landed::Alone {
                buffer,
                data,
                is_bar,
            } => UploadPiece {
                buffer,
                offset: 0,
                cpu_ptr: data,
                arena_index: None,
                is_bar,
            },
        }
    }

    fn raw_piece(landed: Landed) -> RawPiece {
        match landed {
            Landed::Arena {
                slot_idx,
                offset,
                data,
                is_bar,
            } => RawPiece {
                own_buffer: None,
                offset,
                cpu_ptr: data,
                arena_index: Some(slot_idx),
                is_bar,
            },
            Landed::Alone {
                buffer,
                data,
                is_bar,
            } => RawPiece {
                own_buffer: Some(buffer),
                offset: 0,
                cpu_ptr: data,
                arena_index: None,
                is_bar,
            },
        }
    }

    /// Attempts to cut a `UploadPiece` of `byte_len` bytes without performing any D3D12 allocation.
    pub(crate) fn cut(&mut self, byte_len: u64) -> Result<UploadPiece, ArenaAsk> {
        let (slot_idx, aligned) = self.ensure_active_slot(byte_len)?;
        let landed = self.take_from(slot_idx, aligned);
        Ok(self.piece(landed))
    }

    /// Completes a cut using memory allocated out-of-lock via [`ArenaAsk::allocate`].
    pub(crate) fn cut_with(
        &mut self,
        byte_len: u64,
        made: MadeUpload,
    ) -> Result<UploadPiece, MadeUpload> {
        let landed = self.land(byte_len, made)?;
        Ok(self.piece(landed))
    }

    /// Tries `cut_with` on `made` if present and suitable, otherwise falls back to `cut`.
    pub(crate) fn cut_from(
        &mut self,
        byte_len: u64,
        made: &mut Option<MadeUpload>,
    ) -> Result<UploadPiece, ArenaAsk> {
        if let Some(offered) = made.take() {
            match self.cut_with(byte_len, offered) {
                Ok(done) => return Ok(done),
                Err(kept) => *made = Some(kept),
            }
        }
        self.cut(byte_len)
    }

    /// Variant of [`Self::cut`] that clones no COM handle, for busy upload feeds.
    pub(crate) fn cut_raw(&mut self, byte_len: u64) -> Result<RawPiece, ArenaAsk> {
        let (slot_idx, aligned) = self.ensure_active_slot(byte_len)?;
        Ok(Self::raw_piece(self.take_from(slot_idx, aligned)))
    }

    /// Variant of [`Self::cut_with`] that clones no COM handle.
    pub(crate) fn cut_raw_with(
        &mut self,
        byte_len: u64,
        made: MadeUpload,
    ) -> Result<RawPiece, MadeUpload> {
        Ok(Self::raw_piece(self.land(byte_len, made)?))
    }

    /// Variant of [`Self::cut_from`] that clones no COM handle.
    pub(crate) fn cut_raw_from(
        &mut self,
        byte_len: u64,
        made: &mut Option<MadeUpload>,
    ) -> Result<RawPiece, ArenaAsk> {
        if let Some(offered) = made.take() {
            match self.cut_raw_with(byte_len, offered) {
                Ok(done) => return Ok(done),
                Err(kept) => *made = Some(kept),
            }
        }
        self.cut_raw(byte_len)
    }

    /// Snapshots one cloned `ID3D12Resource` handle per live arena slot for a submission drain.
    pub(crate) fn arena_buffers(&self) -> Vec<Option<ID3D12Resource>> {
        let handle = |entry: &Option<ArenaSlot>| entry.as_ref().map(|arena| arena.upload.clone());
        self.arenas.iter().map(handle).collect()
    }

    /// Marks one queued slice from `arena` as submitted under GPU fence `submit_fence`.
    pub(crate) fn taken(&mut self, arena: Option<usize>, submit_fence: u64) {
        self.taken_n(arena, 1, submit_fence);
    }

    /// O(1) batched retirement marking `piece_count` coalesced slices from `arena` submitted.
    /// An arena with cuts still waiting is never trimmed, so a slot that is
    /// out of range or empty here is a bug and panics.
    pub(crate) fn taken_n(&mut self, arena: Option<usize>, piece_count: u32, submit_fence: u64) {
        let Some(slot_idx) = arena else {
            return;
        };
        let slot = self.arenas[slot_idx].as_mut();
        let slot = slot.expect("a piece's arena stays until its cuts are taken");
        slot.fence_state.note_submitted(piece_count, submit_fence);
    }

    /// Releases idle non-active arenas whose GPU fence completed at least the active idle timeout ago.
    /// Caller drops the returned `ID3D12Resource` handles outside the staging lock.
    pub(crate) fn trim(&mut self, completed_fence: u64, now_ms: u64) -> Vec<ID3D12Resource> {
        let idle_ms = if crate::resident::is_active() {
            crate::resident::staging_spare_idle_ms()
        } else if crate::low_vram::is_active() {
            crate::low_vram::staging_spare_idle_ms()
        } else {
            SPARE_IDLE_MS
        };
        let mut evicted = Vec::new();
        let active = self.active_slot;
        let idle = self
            .arenas
            .iter_mut()
            .enumerate()
            .filter(|&(idx, _)| Some(idx) != active);
        for (_, entry) in idle {
            let gone = entry.as_mut().is_some_and(|arena| {
                arena
                    .fence_state
                    .check_expired(completed_fence, now_ms, idle_ms)
            });
            if let Some(arena) = entry.take_if(|_| gone) {
                evicted.push(arena.upload);
            }
        }
        evicted
    }
}

/// Out-of-lock allocation request returned by [`Staging::cut`] / [`Staging::cut_raw`].
pub(crate) struct ArenaAsk {
    byte_len: u64,
    standalone: bool,
    debug_label: &'static str,
    on_alloc: fn(bool, u64),
}

impl ArenaAsk {
    /// Allocates the requested D3D12 upload buffer with no staging lock held.
    pub(crate) fn allocate(self) -> Option<MadeUpload> {
        let h = host()?;
        let alloc_bytes = if self.standalone {
            self.byte_len
        } else {
            ARENA_CAPACITY
        };
        let (upload, mapped_base, is_bar) = if crate::resident::use_bar_upload(alloc_bytes) {
            if let Some((buf, ptr)) =
                h.card_mapped_buffer(crate::hostmem::HostPool::Upload, alloc_bytes)
            {
                crate::resident::note_bar_upload(alloc_bytes);
                (buf, ptr, true)
            } else {
                let (buf, ptr) = h.upload_buffer(crate::hostmem::HostPool::Upload, alloc_bytes)?;
                (buf, ptr, false)
            }
        } else {
            let (buf, ptr) = h.upload_buffer(crate::hostmem::HostPool::Upload, alloc_bytes)?;
            (buf, ptr, false)
        };
        if !self.standalone {
            let label = self.debug_label;
            crate::host::name(&upload, || label.to_owned());
        }
        (self.on_alloc)(!self.standalone, alloc_bytes);
        Some(MadeUpload {
            upload,
            mapped_base,
            standalone: self.standalone,
            capacity: alloc_bytes,
            is_bar,
        })
    }
}

/// Where a cut landed: inside arena `slot_idx`, or in a standalone buffer.
enum Landed {
    Arena {
        slot_idx: usize,
        offset: u64,
        data: *mut u8,
        is_bar: bool,
    },
    Alone {
        buffer: ID3D12Resource,
        data: *mut u8,
        is_bar: bool,
    },
}

/// Upload allocation produced by [`ArenaAsk::allocate`] and handed back into [`Staging::cut_with`].
pub(crate) struct MadeUpload {
    upload: ID3D12Resource,
    mapped_base: *mut u8,
    standalone: bool,
    capacity: u64,
    is_bar: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_fence_state_enforces_strict_fence_and_idle_window() {
        let mut st = ArenaFenceState::default();
        st.note_cut();
        st.note_cut();
        assert!(!st.can_recycle(100));
        assert!(!st.check_expired(100, 0, SPARE_IDLE_MS));

        // Submitting only 1 of 2 cuts leaves the arena non-recyclable.
        st.note_submitted(1, 25);
        assert!(!st.can_recycle(25));

        // Submitting the remaining cut arms fence gating at fence 30.
        st.note_submitted(1, 30);
        assert!(!st.can_recycle(29));
        assert!(st.can_recycle(30));

        // Idle expiration starts only after fence 30 has completed.
        assert!(!st.check_expired(29, 10_000, SPARE_IDLE_MS));
        assert!(!st.check_expired(30, 10_000, SPARE_IDLE_MS));
        assert!(!st.check_expired(30, 10_000 + SPARE_IDLE_MS - 1, SPARE_IDLE_MS));
        assert!(st.check_expired(30, 10_000 + SPARE_IDLE_MS, SPARE_IDLE_MS));

        // A new cut clears the idle timer.
        st.note_cut();
        assert!(st.idle_since_ms.is_none());
        assert!(!st.can_recycle(30));
    }

    /// An arena waits for every cut of it to be taken, then for the last
    /// submission that took one to finish, then for the idle time.
    #[test]
    fn an_arena_is_reused_only_after_its_pieces_its_submission_and_idle_time() {
        let mut ledger = ArenaFenceState {
            pending_cuts: 1,
            retired_fence: 12,
            idle_since_ms: None,
        };
        assert!(!ledger.check_expired(12, 0, SPARE_IDLE_MS));
        assert!(!ledger.check_expired(12, SPARE_IDLE_MS, SPARE_IDLE_MS));
        ledger.pending_cuts = 0;
        ledger.retired_fence = 14;
        assert!(!ledger.check_expired(13, 2 * SPARE_IDLE_MS, SPARE_IDLE_MS));
        let quiet_from = 3 * SPARE_IDLE_MS;
        assert!(!ledger.check_expired(14, quiet_from, SPARE_IDLE_MS));
        assert!(!ledger.check_expired(14, quiet_from + SPARE_IDLE_MS - 1, SPARE_IDLE_MS));
        assert!(ledger.check_expired(14, quiet_from + SPARE_IDLE_MS, SPARE_IDLE_MS));
    }

    /// A trimmed arena leaves its index empty, so pieces still queued keep
    /// naming the right arenas; the next arena made fills the hole.
    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut ring = Staging::new("test upload", |_, _| {});
        let fresh_arena = || {
            ArenaAsk {
                byte_len: MAX_ARENA_SLICE,
                standalone: false,
                debug_label: "test upload",
                on_alloc: |_, _| {},
            }
            .allocate()
            .expect("an upload arena")
        };
        let opening = ring.cut_with(MAX_ARENA_SLICE, fresh_arena()).ok().unwrap();
        for _ in 1..ARENA_CAPACITY / MAX_ARENA_SLICE {
            let filler = ring.cut(MAX_ARENA_SLICE).ok().unwrap();
            ring.taken(filler.arena_index, 7);
        }
        let current = ring.cut_with(MAX_ARENA_SLICE, fresh_arena()).ok().unwrap();
        assert_eq!(opening.arena_index, Some(0));
        assert_eq!(current.arena_index, Some(1));

        // Arena 0 still has the opening piece waiting.
        assert!(ring.trim(7, SPARE_IDLE_MS).is_empty());
        ring.taken(opening.arena_index, 8);
        // Its last submission (8) has not finished.
        assert!(ring.trim(7, SPARE_IDLE_MS * 2).is_empty());
        // Finished: the idle time starts now.
        assert!(ring.trim(8, SPARE_IDLE_MS * 3).is_empty());
        let released = ring.trim(8, SPARE_IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[opening.buffer]);
        assert!(ring.arenas[0].is_none());

        ring.taken(current.arena_index, 9);
        let _ = ring.cut_with(MAX_ARENA_SLICE, fresh_arena()).ok().unwrap();
        assert_eq!(ring.arenas.len(), 2);
        let kept = ring.arenas[1].as_ref().unwrap();
        assert_eq!(kept.fence_state.retired_fence, 9);
    }

    /// Marking a piece taken in an arena that is not there is a bug, and
    /// panics as it always did, instead of being ignored.
    #[test]
    #[should_panic]
    fn taking_a_piece_of_a_missing_arena_panics() {
        let mut ring = Staging::new("test upload", |_, _| {});
        ring.taken(Some(0), 1);
    }

    #[test]
    fn taken_n_coalesces_bulk_retirements_without_underflow() {
        let mut st = ArenaFenceState::default();
        for _ in 0..5 {
            st.note_cut();
        }
        st.note_submitted(5, 42);
        assert_eq!(st.pending_cuts, 0);
        assert_eq!(st.retired_fence, 42);
        // Out-of-order lower fence never regresses retired_fence.
        st.note_submitted(0, 10);
        assert_eq!(st.retired_fence, 42);
    }
}
