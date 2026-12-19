//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! A root view whose size the engine gives is copied for exactly that
//! length, in one go (`crate::rootsize`, `Shadow::take_exact`); anything
//! shaders write inside it is handled like everywhere else.
//!
//! Shader writes are carried back by a thread of their own, the relay,
//! which runs next to the submitting thread and never takes the
//! submission lock (`crate::host::late` describes it; the timing run turns
//! it off, the rules below apply either way). Three rules keep that sound:
//!
//! - every range a submission declares written is counted for that
//!   submission ([`Flights`]); while any submission that declared it is
//!   still out, refreshes leave it alone;
//! - a merge of card results never stores into memory the card might still
//!   be writing ([`merge_piece`]). Its result goes to title memory and to
//!   the copy's reference bytes (the snapshot, or the CPU side of a card
//!   copy) with that reference locked, and title memory receives only the
//!   bytes the card really changed, because title threads may be storing
//!   to the bytes around them ([`store_runs`]);
//! - each upload to a card copy carries a send number ([`card_dirty`]), so
//!   a merge can tell title bytes the card never received from bytes the
//!   card produced.
//!
//! The lock of the title-buffer table and the lock of queued uploads
//! ([`first_sends`]) guard only what they contain. Host calls that
//! allocate run with neither held, since the frame's threads block on
//! them; the result is stored afterwards, under the lock, once the entry
//! has been found again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! Known gap: refreshes cover only the ranges draws are known to read
//! (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables). A buffer reached only through a
//! directly indexed heap keeps the bytes its first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAGS, ID3D12Heap, ID3D12Resource};

use crate::host::host;
#[cfg(test)]
use crate::watch::PAGE;

mod alive;
mod asks;
mod bytes;
mod card;
mod declare;
mod facts;
mod flights;
mod idle;
mod lookup;
mod make;
mod merge;
mod pool;
mod refresh;
mod spans;
mod spread;
mod table;
mod uploads;
mod writes;

#[cfg(feature = "diagnostics")]
use bytes::STORED;
#[cfg(test)]
use bytes::{back_piece, changed_runs, first_difference, last_difference, merge_piece};
use flights::{Flights, Pending};
use lookup::LOOSE;
pub(crate) use lookup::{Found, find, found, in_null_page, near, null_page};
#[cfg(test)]
use lookup::{NULL_REFUSED, WINDOW};
#[cfg(feature = "diagnostics")]
pub(crate) use lookup::{kept_report, window_cover};
use pool::POOL;
#[cfg(test)]
use pool::{SNAPSHOT_POOL_KEPT, give_back, pooled};
#[cfg(any(test, feature = "diagnostics"))]
use spans::cover;
use spans::window_of;
pub(crate) use spans::{CardSpan, card_hash_bytes, joined, outside};
#[cfg(test)]
use spans::{card_piece_of, card_span_of};
#[cfg(test)]
use spans::{piece_at, pieces_of};
#[cfg(test)]
use spread::WIDE_JOB;
#[cfg(feature = "diagnostics")]
pub(crate) use spread::spread_counts;
use spread::{copy_jobs, find_pieces, wide};
pub(crate) use spread::{mark_landing_thread, wide_run};
#[cfg(any(test, feature = "diagnostics"))]
use table::buffers;
pub(crate) use table::{
    BarrierResolution, BarrierTargetId, RegisteredAs, ResolvedBuffers, bump_barrier_epoch,
    let_go_object, let_go_taken, meets_registered, object_written, readback_written, register,
    register_object, resolve_barrier_buffers, resolve_barrier_res_ids, taken_written, unregister,
    view_extent,
};
#[cfg(feature = "diagnostics")]
pub(crate) use table::{extent, padded_report};
#[cfg(test)]
use table::{holding, holding_span, insert};
#[cfg(feature = "diagnostics")]
pub(crate) use uploads::OWNED_UPLOADS;
pub(crate) use uploads::{QueuedUpload, owned_sends, owned_uploads_pending, trim_uploads};

pub(crate) use alive::{LIVE, SMALL, owned_copy_counts};
use alive::{OWNED_LIVE, TAKEN_LIVE, UPLOADED_LIVE};
#[cfg(feature = "diagnostics")]
pub(crate) use alive::{object_copy_totals, owned_in, taken_copy_totals};
use card::{CARD_BYTES, CARD_LEAST, CARDED, card_for, mapped_read, window_mapped_for};
#[cfg(test)]
use card::{CARD_MOST, WINDOW_MAPPED_MOST};
pub(crate) use card::{CARD_STATS, MAPPED, MAPPED_READ, card_dirty, card_stats, relay_fetched};
#[cfg(test)]
use idle::windows_held;
pub(crate) use idle::{let_go_idle, log_memory_line};
#[cfg(feature = "diagnostics")]
pub(crate) use idle::{memory, window_use_counts, windows};
use writes::{BACK_CLASS, MERGED, PREPARED, SNAPS, locked};
#[cfg(feature = "diagnostics")]
use writes::{GAPS, SNAP_STATS, Stopwatch};
pub(crate) use writes::{
    MERGE_SETTLES, RACE, back_line, find_all, merge_counts, preparing, race, take_snapshots,
};
#[cfg(feature = "diagnostics")]
pub(crate) use writes::{gap_counts, snap_counts};

/// The value of `Shadow::watched` once the write watch has turned the
/// copy's memory down (0 means not asked yet, 1 watched).
const NOT_WATCHED: u8 = 2;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    /// Width and creation flags of `buffer`, read from the host the first
    /// time they are needed ([`Shadow::host_shape`]).
    host_shape: OnceLock<(u64, D3D12_RESOURCE_FLAGS)>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// The ranges that shaders of a submission not yet carried back may be
    /// writing; title memory under them is older than the copy.
    open_writes: Mutex<Pending>,
    /// How many submissions not yet carried back declared each range of
    /// `open_writes` ([`Flights`]). Only locked while `open_writes` is.
    flights: Mutex<Flights>,
    /// The snapshot: the copy's bytes from before the submission ran, for
    /// the ranges in `open_writes`, each at its own offset, so that what the
    /// GPU wrote shows as a difference. Sized for the whole copy; only the
    /// bytes of those ranges are filled and read.
    before: Mutex<Option<Vec<u8>>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// The last frame in which this title buffer's copy was asked for, so
    /// that a small copy is counted once per frame in [`SMALL`].
    asked_frame: AtomicU64,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// The buffer sits in a GPU upload heap and `data` is the CPU's
    /// write-combined view of it across the bus. The CPU may store there
    /// but must not load ([`WINDOW_MAPPED_MOST`]).
    bar_mapped: bool,
    /// The bytes belong to the GPU ([`Shadow::owned`]): the buffer in the
    /// card's memory is their only home, `data` is null, and nothing is
    /// copied to or from title memory.
    gpu_only: bool,
    /// For such a copy: `buffer` is a placed resource inside the alias pool's
    /// shared `ID3D12Heap` (`crate::poolheap`), so distinct `ID3D12Resource`
    /// objects can alias the same underlying memory.
    pool_placed: bool,
    /// For such a copy: the buffer comes from the write-combined heap the
    /// GPU keeps from creation to release (`crate::wcheap`) rather than from
    /// the alias pool.
    wc_taken: bool,
    /// For such a copy: a buffer of pieces (`crate::pieces`) spanning the
    /// pieces' slot addresses, not any title buffer.
    pieces_slots: bool,
    /// For such a copy: the title's graphics heap kept in the card's memory
    /// (`crate::heapfeed`, [`Shadow::fed_copy`]). It looks like GPU-owned
    /// memory, yet title memory is its truth: the bytes go up when it is
    /// made and whenever the title announces a range written, and whatever
    /// shaders store stays in it.
    heap_fed: bool,
    /// For the fed heap: the host heap `buffer` is placed in, from which
    /// buffers on other element grids are cut ([`Shadow::on_element`]).
    grid: Option<Grid>,
    /// A store-only CPU pointer into the fed heap when it lives in
    /// `GPU_UPLOAD` memory (`bar_memory`). Kept apart from `data` so that no
    /// path that reads or compares a copy can load across the BAR.
    bar_pointer: Option<*mut u8>,
    /// For such a copy: a buffer object (`crate::bufobj`) that the CPU fills
    /// and the GPU only reads. It looks like GPU-owned memory, yet title
    /// memory is its truth, sent up at first use and whenever a write lock
    /// on it closes.
    buffer_object: Option<Arc<crate::bufobj::BufferObject>>,
    /// For a taken buffer's copy: its readback object (`crate::copyback`);
    /// ranges the lists declare written are copied into title memory after
    /// their submission.
    copyback: Option<Arc<crate::copyback::readbacks::TrackedReadback>>,
    /// Which final ranges the copy holds (streamed chunks, buffers of the
    /// write-combined heap) and their generation (`crate::finals`).
    finals: crate::finals::HostHolding,
    /// Where the copy sits in a heap it shares with others
    /// (`crate::ownedslab`), if it does.
    slab_place: Option<crate::ownedslab::Placed>,
    /// Last frame number on which an unwatched copy was whole-refreshed by
    /// `crate::draw::State::heap_buffers` (`u64::MAX`: never). Lock-free
    /// replacement for a global mutex so parallel recording threads do not
    /// serialize across every heap pass.
    last_whole_frame: AtomicU64,
}

/// Immutable snapshot of a descriptor heap's picked spans (`crate::draw::Picks`).
///
/// Shared via `Arc` across command lists and `QueueReach` flight records so
/// `heap_buffers`, `HostList::hold_copy_batch`, and `Touch::of` pay one
/// `Arc::clone` instead of cloning and hashing ~6,300 `Arc<Shadow>` entries
/// per command list and per submission.
pub(crate) struct HeldBatch {
    pub(crate) spans: Box<[(Arc<Shadow>, u64, u64)]>,
    pub(crate) bytes: u64,
    /// Pointer keys (`Arc::as_ptr(s) as usize`) of every pure-held copy in
    /// `spans` (`Shadow::is_pure_held`).
    pub(crate) held_keys: crate::host::FastSet<usize>,
    /// Indices into `spans` requiring per-span `Shadow::refresh` work beyond
    /// holding the copy alive (non-owned buffers, buffer objects with
    /// open-lock checks, or all spans in diagnostics builds).
    pub(crate) active_indices: Box<[u32]>,
}

/// The fed heap's own host heap, which its buffer fills whole, and the
/// extra buffers cut from it at later 64 KiB lines ([`Shadow::on_element`]).
struct Grid {
    host_heap: ID3D12Heap,
    /// Size of the heap, equal to the copy's buffer.
    span: u64,
    /// Line number and the buffer from that line to the heap's end, made by
    /// the first view needing that line and kept for the copy's life.
    placed_by_line: Mutex<Vec<(u64, ID3D12Resource)>>,
}

/// The parts of a card copy ([`cards`]) beyond the buffer shaders bind.
struct Card {
    /// Demand-allocated twin in PC L0 `SHARED` memory: left unallocated until CPU refresh or
    /// merge actually touches the copy, eliminating upfront `SHARED` pinning for VRAM-resident
    /// buffers that never require CPU staging.
    cpu_side: OnceLock<(ID3D12Resource, usize)>,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Offsets already sent from `dirty`, each with the number of the send
    /// that carried it ([`card_dirty`]); kept until a fetch issued after
    /// that send has been merged. Only locked while `dirty` is.
    noted: Mutex<Vec<(usize, usize, u64)>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

impl Card {
    /// Constructs a VRAM card side with no upfront L0 `SHARED` mirror; `cpu_side` is allocated
    /// on demand only if CPU refresh/merge requires it.
    pub(super) fn new_lazy(size: u64) -> Self {
        Self {
            cpu_side: OnceLock::new(),
            before: Mutex::new(None),
            dirty: Mutex::new(Vec::new()),
            noted: Mutex::new(Vec::new()),
            size,
        }
    }

    /// Returns the demand-allocated L0 `SHARED` resource and CPU pointer, allocating it lazily
    /// on first call.
    pub(super) fn ensure_cpu_side(
        &self,
        start: u64,
        len: u64,
    ) -> Option<(&ID3D12Resource, *mut u8)> {
        if let Some((res, ptr)) = self.cpu_side.get() {
            return Some((res, *ptr as *mut u8));
        }
        let (in_pc, ptr) =
            crate::host::host()?.shared_buffer(crate::hostmem::HostPool::Copies, self.size)?;
        crate::host::name(&in_pc, || {
            format!("title buffer {start:#x}+{len:#x} cpu_side (on-demand)")
        });
        let _ = self.cpu_side.set((in_pc, ptr as usize));
        self.cpu_side.get().map(|(res, p)| (res, *p as *mut u8))
    }

    /// Returns the CPU-side resource if it has already been allocated on demand.
    #[inline]
    pub(super) fn existing_cpu_side(&self) -> Option<&ID3D12Resource> {
        self.cpu_side.get().map(|(res, _)| res)
    }
}

impl Shadow {
    /// Returns the mapped CPU pointer for writes/merges. Non-card copies (and unit tests that
    /// supply a direct `data` slice) return `self.data`; lazy `Card` copies allocate `cpu_side`
    /// on first demand.
    #[inline]
    pub(super) fn cpu_data_ptr(&self) -> Option<*mut u8> {
        if !self.data.is_null() {
            return Some(self.data);
        }
        self.card
            .as_ref()
            .and_then(|c| c.ensure_cpu_side(self.start, self.len))
            .map(|(_, ptr)| ptr)
    }
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

#[cfg(test)]
mod pins;

#[cfg(test)]
pub(crate) mod outside_cases;

#[cfg(test)]
mod copy_pins;

#[cfg(test)]
mod count_pins;

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool's lock, whoever poisoned it.
    fn pool_now() -> std::sync::MutexGuard<'static, Vec<Vec<u8>>> {
        POOL.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn the_pool_keeps_within_its_cap_and_refuses_one_buffer_over_it() {
        const SLICE: usize = 30 << 20;
        let _one = super::pins::serial();
        let earlier = std::mem::take(&mut *pool_now());

        // One buffer above the cap by itself is never kept.
        let over_cap = SNAPSHOT_POOL_KEPT + 4096;
        give_back(Vec::with_capacity(over_cap));
        assert!(pool_now().is_empty());

        // Three 30 MiB buffers handed back: the pool keeps two (60 MiB),
        // staying within the 64 MiB cap.
        (0..3).for_each(|_| give_back(Vec::with_capacity(SLICE)));
        let (count, kept) = {
            let pool = pool_now();
            (pool.len(), pool.iter().map(Vec::capacity).sum::<usize>())
        };
        assert!(
            kept <= SNAPSHOT_POOL_KEPT,
            "total {kept} exceeded {SNAPSHOT_POOL_KEPT}"
        );
        assert_eq!(count, 2);

        // Asking for 20 MiB takes one of them back out.
        let again = pooled(20 << 20);
        assert!(again.capacity() >= 20 << 20);
        assert_eq!(pool_now().len(), 1);
        std::mem::drop((again, earlier));
        pool_now().clear();
    }

    #[test]
    fn each_window_counts_once_by_what_holds_it() {
        // (copy, bytes, holders of the Arc, references on its buffer); the
        // first copy appears twice and counts once.
        let seen: [(usize, u64, usize, u32); 5] = [
            (0x1000, 4 << 20, 1, 1),
            (0x2000, 4 << 20, 2, 1),
            (0x3000, 8 << 20, 1, 2),
            (0x4000, 4 << 20, 3, 5),
            (0x1000, 4 << 20, 1, 1),
        ];
        let want = [4, 20 << 20, 2, 8 << 20, 2, 12 << 20];
        assert_eq!(windows_held(seen.into_iter()), want);
        let nothing: [(usize, u64, usize, u32); 0] = [];
        assert_eq!(windows_held(nothing.into_iter()), [0; 6]);
    }

    #[test]
    fn asks_within_one_window_get_its_key() {
        let base = 0x4000_0000;
        // A one-byte ask, and one ending exactly at the window's end, share a
        // key; one byte further needs a window twice as long.
        let one_byte = window_of(base + 0x1000, base + 0x1001, WINDOW);
        assert_eq!(one_byte, (base, WINDOW));
        let to_the_end = window_of(base + 0x3f_ff00, base + 0x40_0000, WINDOW);
        assert_eq!(to_the_end, one_byte);
        let one_past = window_of(base + 0x3f_ff00, base + 0x40_0001, WINDOW);
        assert_eq!(one_past, (base, 2 * WINDOW));
    }
}
