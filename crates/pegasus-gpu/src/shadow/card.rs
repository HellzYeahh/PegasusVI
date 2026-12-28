//! Copies whose bytes shaders read from the card's own memory, and the
//! byte budgets that decide when one may be made.
//!
//! Title buffers. A buffer of at least [`CARD_LEAST`] bytes gets two sides.
//! Shaders bind `Shadow::buffer` in the card's memory; a twin in the PC's
//! memory (`Card::cpu_side`, what `Shadow::data` points into) takes title
//! memory as every copy does, and the offsets that change on it go up to
//! the card before each submission (`Host::card_before`, [`card_dirty`]).
//! After the submission's lists, a compute pass of ours compares every
//! declared range, 64 KiB at a time, with the card side's bytes from before
//! (`Card::before`); only differing pieces are fetched and merged into
//! title memory byte by byte, as [`Shadow::copy_back_with`] does
//! (`Host::card_back`, [`Shadow::card_merge`]). The CPU never snapshots or
//! compares such a copy. This relies on shaders writing a copy only inside
//! ranges declared written: a stray write is still seen by later shaders,
//! and reaches title memory the next time a declared range covers its
//! piece.
//!
//! Why: with every copy in the PC's memory, each shader load crossed the
//! bus. Most buffer reads of a frame go to a few big title buffers (one
//! gameplay frame read 190-330 MB of distinct ranges of the 174 MB heap per
//! list, 0-13 MB elsewhere), and a skinning dispatch of a single 32-thread
//! group took 1.8 ms, the time of about 170 loads in a row. On the card the
//! BVH skinning list went from 50.5 ms to 4.5 ms. The floor came down from
//! 16 MiB to 1 MiB and the total went up from 512 MiB to 1,024 MiB
//! ([`CARD_MOST`]): with the smaller buffers' writes also found by the
//! card's hashes, the first room's walls were drawn in every run (one run's
//! gameplay had ten title buffers of 16 MiB or more, 494 MB in all, with
//! 1,650 MB of the card's budget free).
//!
//! Windows outside buffers. A window may instead be a single buffer in a
//! GPU upload heap, write-combined over the large BAR: the refresh stores
//! title memory straight into it across the bus and shaders read it in the
//! card's memory, with nothing staged, hashed or sent. Windows carry what
//! draws and dispatches read from the title's own allocator (root views,
//! vertices, indices, memory views); one run had 1,452 of them alive,
//! 5,976 MB, all in the PC's memory, and the walks paid 71 ms a frame for
//! their page directory there against 12 ms on the card. The condition is
//! that the CPU never loads from such a copy. Only the shader-write paths
//! read a copy (the snapshot before a submission, the compare and copy-back
//! after) and windows do not take them (that run compared 0.0 MB in 0
//! ranges of windows); if one ever does, it still works, slowly, and is
//! counted in [`MAPPED_READ`]. Diagnostics may read too, also counted.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::alive::{drain, read, zeroed};
use super::facts::tally;
use super::spans::{card_hash_bytes, joined};
use super::{Card, Shadow};
use crate::{host::host, hostmem::HostPool};

/// Smallest title buffer, in bytes, whose copy goes to the card's memory.
pub(super) const CARD_LEAST: u64 = 1 << 20;

/// Most bytes of card sides alive at once, 1,024 MiB. Their "before" twins
/// are not counted against it, so a copy shaders write takes its size twice.
pub(super) const CARD_MOST: u64 = 1 << 30;

/// A card copy must stay below this size: the card's compare counts bytes
/// in 32 bits.
const CARD_TOO_BIG: u64 = 1 << 30;

/// Most bytes of windows mapped in the card's memory, 4,096 MiB. Below it,
/// and while the layer's card budget has room (as for title buffers,
/// [`card_for`]), a window is mapped.
pub(super) const WINDOW_MAPPED_MOST: u64 = 4 << 30;

/// Bytes alive of card sides (0) and of their "before" twins (1).
pub(super) static CARD_BYTES: [AtomicU64; 2] = zeroed();

/// Every copy with a card side, weakly; [`card_dirty`] sweeps out the dead.
pub(super) static CARDED: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// Card traffic since the last frame line: bytes sent up to card sides (0)
/// and the ranges they made (1); pieces compared on the card (2), pieces
/// fetched back (3) and their bytes (4); waits for the card those fetches
/// added (5) and their microseconds (6).
pub(crate) static CARD_STATS: [AtomicU64; 7] = zeroed();

/// Windows mapped in the card's memory: bytes alive (0), windows made (1),
/// windows left in the PC's memory for lack of room (2), and shader-write
/// declarations on them (3), each of which has the CPU read the copy across
/// the bus.
pub(crate) static MAPPED: [AtomicU64; 4] = zeroed();

/// Bytes the CPU loaded from mapped copies since the last frame-rate line,
/// by who loaded them: a declared range's snapshot (0); the compare of the
/// relay's landing or of a waited-for submission, [`find_all`] (1); nobody
/// (2); the relay's merge (3); diagnostics, `cpu_side` (4).
///
/// [`find_all`]: super::find_all
pub(crate) static MAPPED_READ: [AtomicU64; 5] = zeroed();

/// The newest send of changed card ranges that every fetch still waiting
/// to be merged was issued after (`crate::host` numbers the sends in queue
/// order). Notes of sends up to it can go.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// The frame line's card numbers: [`CARD_STATS`], taken, then how many
/// card copies are alive, the bytes of their card sides and of their twins.
pub(crate) fn card_stats() -> [u64; 10] {
    let traffic = drain(&CARD_STATS);
    let alive = CARDED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter(|copy| copy.strong_count() > 0)
        .count();
    let [sides, twins] = read(&CARD_BYTES);
    let mut line = [0; 10];
    line[..7].copy_from_slice(&traffic);
    line[7..].copy_from_slice(&[alive as u64, sides, twins]);
    line
}

/// Adds `bytes` to `total` unless that would take it past `most`; says
/// whether they were added.
fn book_within(total: &AtomicU64, bytes: u64, most: u64) -> bool {
    let fits = total.fetch_add(bytes, Ordering::Relaxed) + bytes <= most;
    if !fits {
        unbook(total, bytes);
    }
    fits
}

/// Takes `bytes` booked earlier back off `total`.
fn unbook(total: &AtomicU64, bytes: u64) {
    total.fetch_sub(bytes, Ordering::Relaxed);
}

/// The card side for a title buffer's copy of `size` bytes, when the copy
/// belongs on the card: the size is in range, the host can run the card's
/// compare, the PC's free memory is above its floor, the layer's card
/// budget has room and [`CARD_MOST`] is not passed.
pub(super) fn card_for(size: u64) -> Option<ID3D12Resource> {
    let (card_least, card_most) = if crate::resident::is_active() {
        (
            crate::resident::shadow_card_least(),
            crate::resident::shadow_card_most(),
        )
    } else {
        (CARD_LEAST, CARD_MOST)
    };
    if !(card_least..CARD_TOO_BIG).contains(&size) {
        return None;
    }
    let maker = host()?;
    // Below the PC's memory floor the copy simply stays in the PC's memory;
    // the uploads that give memory back never wait on that floor.
    let allowed =
        maker.card_ready() && crate::host::host_memory_ok() && crate::cardmem::may_place(size);
    if !allowed || !book_within(&CARD_BYTES[0], size, card_most) {
        return None;
    }
    let side = maker.uav_buffer(HostPool::Copies, size);
    if side.is_none() {
        unbook(&CARD_BYTES[0], size);
    }
    side
}

/// A card buffer the CPU maps, with its mapping, for a window of `size`
/// bytes, when the window may be mapped ([`WINDOW_MAPPED_MOST`]).
pub(super) fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    buffer_mapped_for(size, size)
}

/// A ReBAR `GPU_UPLOAD` VRAM buffer of `alloc_size` bytes mapped for CPU writes,
/// booking `book_len` (`Shadow::len`) against `MAPPED[0]` so `Shadow::drop` unbooks
/// the exact byte count. Eliminates L0 `SHARED` mirrors for small-to-medium mirrored
/// title buffers on ReBAR GPUs in Resident Mode.
pub(super) fn buffer_mapped_for(
    alloc_size: u64,
    book_len: u64,
) -> Option<(ID3D12Resource, *mut u8)> {
    let maker = host()?;
    let window_most = if crate::resident::is_active() {
        crate::resident::shadow_window_mapped_most()
    } else {
        WINDOW_MAPPED_MOST
    };
    let booked =
        crate::cardmem::may_place(alloc_size) && book_within(&MAPPED[0], book_len, window_most);
    if !booked {
        tally(&MAPPED[2], 1);
        return None;
    }
    let mapped = maker.mapped_card_buffer(HostPool::Copies, alloc_size, true);
    match mapped {
        Some(_) => tally(&MAPPED[1], 1),
        None => unbook(&MAPPED[0], book_len),
    }
    mapped
}

/// Adds `bytes` loaded by the CPU from a mapped copy to the slot of
/// [`MAPPED_READ`] for reader `caller`.
pub(super) fn mapped_read(caller: usize, bytes: usize) {
    tally(&MAPPED_READ[caller], bytes as u64);
}

/// Hands up what changed on the CPU sides of card copies: each copy with
/// changes, and its changed offsets sorted and joined where they touch.
/// The changes are taken; the caller copies them to the card side
/// (`Host::card_before`).
///
/// `send` numbers the send that carries them (`crate::host`'s queue
/// order). Each range is noted with it while still under the lock it was
/// taken in, so that merging pieces fetched before this send knows the
/// card did not have these bytes yet ([`Shadow::card_merge_relay`]). Notes
/// of sends that every fetch still to be merged came after are dropped.
pub(crate) fn card_dirty(send: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut going_up = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(PoisonError::into_inner);
    let settled = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|entry| {
        let Some(copy) = entry.upgrade() else {
            return false;
        };
        let changed = copy
            .card
            .as_ref()
            .map_or_else(Vec::new, |side| side.hand_up(send, settled));
        if !changed.is_empty() {
            going_up.push((copy, joined(changed)));
        }
        true
    });
    going_up
}

/// Every fetch still to be merged was issued after send `number`
/// ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

impl Card {
    /// Takes the offsets waiting to go up and notes each as carried by send
    /// `send`, after dropping the notes of sends up to `settled`. The notes
    /// are locked while the waiting list still is, as the merge expects.
    pub(super) fn hand_up(&self, send: u64, settled: u64) -> Vec<(usize, usize)> {
        let dirty = self.has_dirty.load(Ordering::Acquire);
        let notes_need_prune = self.has_notes.load(Ordering::Acquire)
            && settled > self.last_pruned_settled.load(Ordering::Relaxed);
        if !dirty && !notes_need_prune {
            return Vec::new();
        }
        let mut waiting = self.dirty.lock().unwrap_or_else(PoisonError::into_inner);
        let mut notes = self.noted.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = std::mem::take(&mut *waiting);
        self.has_dirty.store(false, Ordering::Release);
        notes.retain(|&(_, _, carried_by)| carried_by > settled);
        notes.extend(taken.iter().map(|&(from, to)| (from, to, send)));
        self.has_notes.store(!notes.is_empty(), Ordering::Release);
        self.last_pruned_settled.store(settled, Ordering::Relaxed);
        taken
    }

    /// Gives back the card bytes this side booked, and its twin's once the
    /// twin was made.
    pub(super) fn release_budget(&mut self) {
        unbook(&CARD_BYTES[0], self.size);
        let twin_made = self
            .before
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some();
        if twin_made {
            unbook(&CARD_BYTES[1], card_hash_bytes(self.size));
        }
    }
}
