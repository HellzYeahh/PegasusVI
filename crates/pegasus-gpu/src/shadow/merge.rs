//! Putting what shaders wrote back into title memory, and the book-keeping
//! of copies in the card's memory that it needs.
//!
//! Every path here follows the module's merge rule: title memory gets only
//! the runs the card changed that it does not already hold
//! ([`merge_piece`], [`store_runs`]), because title threads may be storing
//! to the bytes in between. The reference a merge compares the card's bytes
//! with (the snapshot, or a card copy's CPU side) is updated under the
//! snapshot's lock, the same lock [`Shadow::merge_under_writes`] holds while
//! it puts title bytes in, so neither sees the other half done.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::bytes::{back_piece, first_difference, last_difference, merge_piece, store_runs};
use super::facts::tally;
use super::spans::{CardSpan, card_hash_bytes, card_piece_of, card_span_of, outside};
use super::{BACK_CLASS, CARD_BYTES, Shadow, mapped_read, race};

/// A copy in the card's memory as the card's compare pass sees it: its
/// demand-allocated CPU side (if allocated), the card side's "before" twin
/// if made, and their bytes.
pub(super) type Sides<'a> = (Option<&'a ID3D12Resource>, Option<ID3D12Resource>, u64);

/// Where `now` and `was` first and last differ, as the offset of the first
/// differing byte and the bytes up to and including the last.
fn stretch(now: &[u8], was: &[u8]) -> Option<(usize, usize)> {
    let lo = first_difference(now, was)?;
    let hi = last_difference(now, was).unwrap_or(lo);
    Some((lo, hi + 1 - lo))
}

impl Shadow {
    /// After the submission ran: puts what its shaders wrote in `len` bytes
    /// at `address` back into title memory, unmapped pages left alone.
    /// Returns the bytes stored.
    ///
    /// Only the runs the GPU changed are stored, not the copy's older bytes
    /// and not the title's bytes as just read: title threads write the same
    /// buffers while the GPU runs (their command memory shares the big GPU
    /// heap with what shaders write), and putting older bytes back broke the
    /// title's own records once (a fence list read as -1, title+0x4e9b54a).
    ///
    /// The range lies in ranges declared with [`Shadow::writing`] and not yet
    /// released: `Host::execute` passes the union of a submission's ranges,
    /// each byte once, then calls [`Shadow::copy_back_done`]. `found` lists
    /// the 64 KiB pieces found differing from the snapshot beforehand
    /// ([`super::find_all`]); title memory is read only there.
    pub(crate) fn copy_back_with(
        &self,
        at: usize,
        bytes: usize,
        changed_pieces: Vec<(usize, usize)>,
    ) -> usize {
        let _profiled = pegasus_tracy::zone!("what shaders wrote: copy back");
        // Memory the GPU owns declares nothing to send back.
        if !self.mirrored() {
            return 0;
        }
        let reference = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let (lo, hi) = self.inside(at, bytes);
        self.compared(lo, hi);
        let Some(snapshot) = reference.as_ref().filter(|_| lo < hi) else {
            return 0;
        };
        // SAFETY: the snapshot has room for the whole copy and `writing` set
        // the bytes of every declared range at the copy's offsets.
        let was = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(lo), hi - lo) };
        #[cfg(feature = "diagnostics")]
        let began = {
            crate::copystat::add(crate::copystat::C::BackDiffer, changed_pieces.len() as u64);
            std::time::Instant::now()
        };
        // All the pieces' guards are opened in one go.
        self.opening(changed_pieces.iter().copied());
        let first = self.start as usize;
        // Scratch sized to each stretch read (`back_piece`): a zeroed 64 KiB
        // per range was most of the cost of small ranges that differ nowhere.
        let (mut read_back, mut changes) = (Vec::new(), Vec::new());
        let mut put_back = 0;
        for (offset, n) in changed_pieces {
            // SAFETY: inside the copy's mapping; only the submitting thread
            // writes it.
            let ours = unsafe { std::slice::from_raw_parts_mut(self.data.add(offset), n) };
            let theirs = &was[offset - lo..offset - lo + n];
            let fetch = |skip: usize, into: &mut [u8]| {
                crate::host::read_into((first + offset + skip) as *const u8, into)
            };
            if let Some(skip) = back_piece(ours, theirs, &mut read_back, &mut changes, fetch) {
                put_back += store_runs(first + offset + skip, &read_back, &changes);
            }
        }
        // The copy's next refresh will see our stores as title writes and
        // take those pages again (some dozens of MB a frame). Asking the
        // watch about the whole range now to note them current was dearer:
        // 19-31 asks a frame over 110-174 MB of view memory, each a walk of
        // its guards.
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::BackSyncUs,
            began.elapsed().as_micros() as u64,
        );
        put_back
    }

    /// Offsets `[lo, hi)` of the copy were compared with its snapshot: the
    /// frame line's counts, split between windows and buffers' copies.
    fn compared(&self, lo: usize, hi: usize) {
        let bytes = (hi - lo) as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, bytes);
        let (bytes_slot, ranges_slot) = match self.window {
            true => (2, 5),
            false => (3, 6),
        };
        tally(&BACK_CLASS[bytes_slot], bytes);
        tally(&BACK_CLASS[ranges_slot], 1);
        // Of buffers' copies, those big enough for the card to search.
        let card_sized = !self.window && self.len >= 1 << 20;
        card_sized.then(|| tally(&BACK_CLASS[4], bytes));
    }

    /// The relay is about to search `len` bytes at `address`, a declared
    /// range of a copy in the PC's memory ([`super::find_all`]): counted as
    /// [`Shadow::copy_back_with`] counts its ranges.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (lo, hi) = self.inside(address, len);
        self.compared(lo, hi);
    }

    /// Before a merge stores into title memory: opens the guards over
    /// `stretches` (offset in the copy, bytes) in one go, with
    /// `crate::watch::opening`.
    pub(crate) fn opening(&self, stretches: impl Iterator<Item = (usize, usize)>) {
        let first = self.start as usize;
        crate::watch::opening(stretches.map(move |(offset, n)| (first + offset, n)));
    }

    /// The relay, for a copy in the PC's memory: `n` bytes at offset `at`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when searched. Whatever the card wrote there since the
    /// snapshot was last brought up goes into title memory (those bytes
    /// only), and the snapshot takes the card's bytes from the first change
    /// to the last, so the next flight's merge sees only later writes.
    ///
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it right now. `now` and `title` are scratch. Returns
    /// the bytes stored into title memory.
    pub(crate) fn relay_merge(
        &self,
        at: usize,
        n: usize,
        now: &mut Vec<u8>,
        title: &mut Vec<u8>,
    ) -> usize {
        let past_end = at + n > self.len as usize;
        if self.gpu_only || self.card.is_some() || n == 0 || past_end {
            return 0;
        }
        let first = self.start as usize;
        let mut reference = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(snapshot) = reference.as_mut() else {
            let (who, piece) = (self.id, first + at);
            race(4, || {
                format!("copy {who}: merge of {piece:#x}+{n:#x} found no snapshot")
            });
            return 0;
        };
        self.bar_mapped.then(|| mapped_read(3, n));
        now.clear();
        now.reserve(n);
        // SAFETY: the piece is inside the copy's mapping (checked above) and
        // lands in room just reserved. The card may be writing the mapping;
        // each byte read is one it held at some moment.
        unsafe {
            self.data
                .add(at)
                .copy_to_nonoverlapping(now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot has room for the whole copy and holds the
        // bytes of this declared, unreleased range; only holders of the lock
        // taken above touch them.
        let kept = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
        let Some((skip, width)) = stretch(now, kept) else {
            return 0;
        };
        let (now, kept) = (&now[skip..skip + width], &mut kept[skip..skip + width]);
        let target = first + at + skip;
        title.clear();
        title.resize(width, 0);
        // Title memory not there: the snapshot stays as it is and the piece
        // is tried again when the next flight that declared it lands.
        if !crate::host::read_into(target as *const u8, title) {
            let who = self.id;
            race(5, || {
                format!("copy {who}: merge of {target:#x}+{width:#x} left, title memory not there")
            });
            return 0;
        }
        let mut changes = Vec::new();
        merge_piece(now, kept, title, 0, &mut changes);
        kept.copy_from_slice(now);
        store_runs(target, title, &changes)
    }

    /// The CPU side's bytes at offsets `[from, to)` changed and must reach
    /// the card's side before the next submission. A range that meets or
    /// touches the last one noted joins it.
    pub(super) fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = self.card.as_ref().filter(|_| from < to) else {
            return;
        };
        let mut waiting = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match waiting
            .last_mut()
            .filter(|tail| from <= tail.1 && tail.0 <= to)
        {
            Some(tail) => *tail = (from.min(tail.0), to.max(tail.1)),
            None => waiting.push((from, to)),
        }
        card.has_dirty
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// For a copy in the card's memory: its CPU side (if demand-allocated),
    /// the card side's "before" twin if one was made, and their bytes.
    pub(crate) fn card_sides(&self) -> Option<Sides<'_>> {
        let card = self.card.as_ref()?;
        let twin = card
            .before
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Some((card.existing_cpu_side(), twin, card.size))
    }

    /// Shader writes were declared for a copy in the card's memory: gives it
    /// a "before" twin made by `make` (bytes in, buffer out) unless it has
    /// one. Whether one was made now, for the caller to fill whole from the
    /// card's side before the lists run. With no twin (no memory) every
    /// piece of a declared range is fetched.
    pub(crate) fn card_make_before(
        &self,
        make: impl FnOnce(u64) -> Option<ID3D12Resource>,
    ) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut twin = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if twin.is_some() {
            return false;
        }
        *twin = make(card.size);
        let made = twin.is_some();
        if made {
            tally(&CARD_BYTES[1], card_hash_bytes(card.size));
        }
        made
    }

    /// The declared range `[address, end)` as the card's compare takes it,
    /// if any of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (lo, hi) = self.inside(address, end.saturating_sub(address));
        if lo >= hi {
            return None;
        }
        Some(card_span_of(self.start as usize, lo, hi))
    }

    /// The pieces holding offsets `[from, to)` of the copy, cut to it, as
    /// the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let hi = to.min(self.len as usize);
        let lo = from.min(hi.saturating_sub(1));
        card_span_of(self.start as usize, lo, hi)
    }

    /// The offsets of `span`'s piece `i` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds from offset `at` on, in a piece the compare
    /// found changed. Bytes that differ from the CPU side (what the card
    /// held when the shaders started) are the shaders'; they go into title
    /// memory as in [`Shadow::copy_back_with`]. The CPU side takes the merged
    /// stretch, the title's bytes as read in between, and sends it up before
    /// the next submission. `title` is scratch. Returns the bytes stored.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let fits = self.card.is_some() && at + gpu.len() <= self.len as usize;
        if !fits {
            return 0;
        }
        let Some(base) = self.cpu_data_ptr() else {
            return 0;
        };
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes the CPU side.
        let side = unsafe { std::slice::from_raw_parts_mut(base.add(at), gpu.len()) };
        let Some((skip, width)) = stretch(gpu, side) else {
            return 0;
        };
        let (gpu, side) = (&gpu[skip..skip + width], &mut side[skip..skip + width]);
        let offset = at + skip;
        let target = self.start as usize + offset;
        title.clear();
        title.resize(width, 0);
        let put_back = match crate::host::read_into(target as *const u8, title) {
            true => {
                let mut changes = Vec::new();
                merge_piece(gpu, side, title, 0, &mut changes);
                side.copy_from_slice(title);
                store_runs(target, title, &changes)
            }
            // No title memory there: the copy keeps the card's bytes.
            false => {
                side.copy_from_slice(gpu);
                0
            }
        };
        // The card side and its twin take the result.
        self.card_changed(offset, offset + width);
        put_back
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the card's
    /// side held from offset `at` on when a fetch ran that was sent after
    /// send `fetched_after` (`crate::host`'s queue order), in a piece the
    /// compare found changed. Bytes differing from the CPU side are the
    /// shaders': they go into title memory (those bytes only) and into the
    /// CPU side. Nothing goes up afterwards, since the card already holds
    /// these bytes or newer ones, and the title's other bytes are left to
    /// the refresh.
    ///
    /// Skipped: CPU-side bytes the card had not yet received when the fetch
    /// ran, whether still waiting to go up or sent after it. There the card
    /// is the older side, and taking it for a shader write would undo the
    /// title's. Runs under the snapshot's lock (such a copy has no snapshot
    /// to guard), as [`Shadow::merge_under_writes`] does. `title` is
    /// scratch. Returns the bytes stored into title memory.
    pub(crate) fn card_merge_relay(
        &self,
        at: usize,
        gpu: &[u8],
        fetched_after: u64,
        title: &mut Vec<u8>,
    ) -> usize {
        let fits = |_: &_| at + gpu.len() <= self.len as usize;
        let Some(card) = self.card.as_ref().filter(fits) else {
            return 0;
        };
        let _reference = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(base) = self.cpu_data_ptr() else {
            return 0;
        };
        // SAFETY: inside the mapping (checked above), in a declared range no
        // refresh writes; the only other writer (title bytes put in under
        // shader writes) holds the lock taken above.
        let side = unsafe { std::slice::from_raw_parts_mut(base.add(at), gpu.len()) };
        let Some((skip, width)) = stretch(gpu, side) else {
            return 0;
        };
        let (gpu, side) = (&gpu[skip..skip + width], &mut side[skip..skip + width]);
        let (lo, hi) = (at + skip, at + skip + width);
        let not_received = {
            let waiting = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.noted.lock().unwrap_or_else(|e| e.into_inner());
            let later = sent
                .iter()
                .filter(|note| note.2 > fetched_after)
                .map(|note| (note.0, note.1));
            waiting
                .iter()
                .copied()
                .chain(later)
                .filter(|&(a, b)| a < hi && b > lo)
                .collect()
        };
        let target = self.start as usize + lo;
        title.clear();
        title.resize(width, 0);
        let there = crate::host::read_into(target as *const u8, title);
        let mut changes = Vec::new();
        for (a, b) in outside(lo, hi, not_received) {
            let part = a - lo..b - lo;
            // With no title memory `title` is only scratch, and the CPU side
            // still takes the card's bytes.
            merge_piece(
                &gpu[part.clone()],
                &side[part.clone()],
                &mut title[part.clone()],
                part.start,
                &mut changes,
            );
            side[part.clone()].copy_from_slice(&gpu[part]);
        }
        if there {
            return store_runs(target, title, &changes);
        }
        let who = self.id;
        let say = || {
            format!(
                "copy {who} (card): merge of {target:#x}+{width:#x} into its CPU side only, title memory not there"
            )
        };
        (!changes.is_empty()).then(|| race(5, say));
        0
    }
}
