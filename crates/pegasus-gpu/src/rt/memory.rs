//! Where host structures live.
//!
//! **The title's structure memory.** Every block the title asks `xmem_alloc_wc_256_or_break`
//! for (its arena's block, each top level's, the cube's, the quad's) is made as a host buffer in
//! the acceleration-structure state and the title is handed the buffer's card address. The
//! title's own arena then carves card addresses, so a structure it allocates is named by a card
//! address, its build or copy goes to that address inside the block, and an update stays in
//! place. A block is a reserved buffer mapped tile by tile where structures are placed
//! ([`placed`]), or a whole one where a reserved buffer cannot be made.
//!
//! **Prebuilt structures** (made by a rehydrate, inside a drawable's streamed resource) are
//! named by a title address of streamed memory instead. Each sits in a 256-byte aligned range of
//! a shared buffer of the layer's ([`SlabLease`] of a slab). No buffer made here has a card range
//! that overlaps streamed memory's address range ([`structure_buffer`]), so a name is always
//! clearly one kind or the other.
//!
//! Lock order: the title's arena lock (taken inside `crate::bvh::handed_out` and `in_arena`) is
//! never taken while a lock of this module is held. The blocks' lock is taken alone or before
//! the structure map's, never after. The slabs' lock is held while a slab's buffer is made, which
//! takes no other lock of this module. The reserved buffers' lock (`crate::sparse`) is always
//! taken last.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, Once};

use windows::Win32::Graphics::Direct3D12::*;

use super::build::arrays_end;
use super::device::{BLOCK_CHUNK, buffer, made, ready};
use super::records::{end_at, ended, gone, map};
use super::tallies::{Counted, MET_AT_OPEN};
use crate::sparse::{self, ChunkHold, Purpose, Reserved};

/// A slab's size. A prebuilt structure costs its own bytes rounded to 256 instead of the 64 KiB
/// a buffer of its own would be placed on, and one slab is one heap piece of `crate::heaps`.
const SLAB_BYTES: u64 = 4 << 20;

/// A structure larger than this gets a slab of exactly its size: more than half a slab would
/// leave the rest to small structures only.
const OWN_SLAB_ABOVE: u64 = SLAB_BYTES / 2;

/// A buffer shared by prebuilt structures.
struct Slab {
    id: u64,
    buffer: ID3D12Resource,
    gpu: u64,
    len: u64,
    free: super::pool::FreeList,
    /// Bytes leased out.
    in_use: u64,
}

/// The slabs in the order they were made, which is also the order a free range is looked for
/// in: the oldest fill first, so the newest are the first to empty and go.
struct Shelf {
    slabs: Vec<Slab>,
    next_id: u64,
    /// Live leases and their bytes, for the report.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    live_leases: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    live_bytes: u64,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for Shelf {}

static SHELF: Mutex<Shelf> = Mutex::new(Shelf {
    slabs: Vec::new(),
    next_id: 0,
    live_leases: 0,
    live_bytes: 0,
});

fn shelf() -> MutexGuard<'static, Shelf> {
    SHELF.lock().unwrap_or_else(|e| e.into_inner())
}

/// A prebuilt structure's range of a slab. Its holders are the structure's record and every top
/// level built while it lived (with the lists that built or bound one, until their reset), so a
/// range only goes to another structure once nothing that could name the first can run. When a
/// slab's last range goes, the slab leaves the shelf and its buffer is retired behind the
/// submissions in flight (`crate::host::retire`).
pub(super) struct SlabLease {
    slab_id: u64,
    offset: u64,
    pub(super) len: u64,
    pub(super) resource: ID3D12Resource,
    /// Card address of the range.
    pub(super) gpu: u64,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for SlabLease {}

impl SlabLease {
    /// A range for a structure of `size` bytes in the oldest slab with room, else in a new
    /// slab (of exactly its size above [`OWN_SLAB_ABOVE`]). `None` when no buffer can be made.
    pub(super) fn for_structure(bytes: u64) -> Option<SlabLease> {
        let len = bytes.max(1).next_multiple_of(256);
        let own_slab = len > OWN_SLAB_ABOVE;
        let mut shelf = shelf();
        let mut found = None;
        if !own_slab {
            for slab in shelf.slabs.iter_mut() {
                if let Some(offset) = slab.free.take(len) {
                    found = Some((slab.id, offset));
                    break;
                }
            }
        }
        let (slab_id, offset) = match found {
            Some(place) => place,
            None => {
                let slab_len = if own_slab { len } else { SLAB_BYTES };
                let (buffer, _) =
                    structure_buffer(slab_len, "ray tracing prebuilt structures", false)?;
                crate::host::name(&buffer, || {
                    "host ray tracing: slab of prebuilt structures".into()
                });
                // SAFETY: a live buffer.
                let base = unsafe { buffer.GetGPUVirtualAddress() };
                let mut free = super::pool::FreeList::new(slab_len);
                let offset = free.take(len)?;
                let id = shelf.next_id;
                shelf.next_id += 1;
                shelf.slabs.push(Slab {
                    id,
                    buffer,
                    gpu: base,
                    len: slab_len,
                    free,
                    in_use: 0,
                });
                Counted::SlabsMade.note();
                (id, offset)
            }
        };
        let slab = shelf.slabs.iter_mut().find(|s| s.id == slab_id)?;
        slab.in_use += len;
        let lease = SlabLease {
            slab_id,
            offset,
            len,
            resource: slab.buffer.clone(),
            gpu: slab.gpu + offset,
        };
        shelf.live_leases += 1;
        shelf.live_bytes += len;
        Some(lease)
    }
}

impl Drop for SlabLease {
    fn drop(&mut self) {
        let empty_slab = {
            let mut shelf = shelf();
            shelf.live_leases -= 1;
            shelf.live_bytes -= self.len;
            let at = shelf.slabs.iter().position(|s| s.id == self.slab_id);
            at.and_then(|at| {
                let slab = &mut shelf.slabs[at];
                slab.free.give(self.offset, self.len);
                slab.in_use -= self.len;
                (slab.in_use == 0).then(|| shelf.slabs.remove(at))
            })
        };
        if let Some(slab) = empty_slab {
            Counted::SlabsReleased.note();
            crate::host::retire(slab.buffer);
        }
    }
}

/// The slabs now: (leases, their bytes, slabs, the slabs' bytes, slabs of one structure).
#[cfg(feature = "diagnostics")]
pub(super) fn slab_counts() -> (u64, u64, usize, u64, usize) {
    let shelf = shelf();
    let mut bytes = 0;
    let mut single = 0;
    for slab in &shelf.slabs {
        bytes += slab.len;
        single += usize::from(slab.len != SLAB_BYTES);
    }
    (
        shelf.live_leases,
        shelf.live_bytes,
        shelf.slabs.len(),
        bytes,
        single,
    )
}

/// A block of the title's structure memory: a host buffer named by its card address.
struct Block {
    buffer: ID3D12Resource,
    /// The reserved buffer it is, `None` when it was made whole.
    reservation: Option<Arc<Reserved>>,
    /// Bytes the title asked for.
    len: u64,
    /// The buffer's real width (rounded to a heap or chunk step).
    width: u64,
    /// The title's arena lies over it (seen when a build or copy got a range of it).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    under_arena: bool,
}

/// The live blocks by card address, and the addresses of blocks the title's own function made
/// because no buffer could be (title memory: nothing is built there and their free is the title's).
struct BlockTable {
    host: BTreeMap<u64, Block>,
    by_title: BTreeSet<u64>,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for BlockTable {}

static BLOCK_TABLE: Mutex<BlockTable> = Mutex::new(BlockTable {
    host: BTreeMap::new(),
    by_title: BTreeSet::new(),
});

/// Fast-reject count and address envelope of live host ray-tracing structure blocks in [`BLOCK_TABLE`].
static BLOCK_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BLOCK_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static BLOCK_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn sync_block_envelope(host: &BTreeMap<u64, Block>) {
    let mut min_addr = u64::MAX;
    let mut max_end = 0u64;
    for (&base, block) in host {
        min_addr = min_addr.min(base);
        max_end = max_end.max(base.saturating_add(block.width.max(block.len)));
    }
    BLOCK_MIN.store(min_addr, std::sync::atomic::Ordering::Release);
    BLOCK_MAX.store(max_end, std::sync::atomic::Ordering::Release);
    BLOCK_COUNT.store(host.len(), std::sync::atomic::Ordering::Release);
    crate::shadow::bump_barrier_epoch();
}

/// Returns `true` if `[lo, hi)` overlaps any live host ray-tracing structure block.
#[inline]
pub(crate) fn overlaps_rt_block(lo: u64, hi: u64) -> bool {
    if lo >= hi || BLOCK_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    let min_addr = BLOCK_MIN.load(std::sync::atomic::Ordering::Acquire);
    let max_end = BLOCK_MAX.load(std::sync::atomic::Ordering::Acquire);
    if hi <= min_addr || lo >= max_end {
        return false;
    }
    let all = blocks();
    for (&base, block) in all.host.range(..hi) {
        if base.saturating_add(block.width.max(block.len)) > lo {
            return true;
        }
    }
    false
}

fn blocks() -> MutexGuard<'static, BlockTable> {
    let guard = BLOCK_TABLE.lock();
    guard.unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Buffers that met streamed memory's range set aside in a row before giving up.
const MOST_SET_ASIDE: usize = 16;

/// A card buffer of `size` bytes in the acceleration-structure state whose card range does not
/// overlap streamed memory's address range (`crate::pager::meets_window`). One that does is set
/// aside, so the next attempt cannot land on the same range, and released once a good one is
/// found. Keeping the two address spaces apart means no structure name is both a card address
/// and a streamed one, and the title's window test on a top level's view address
/// (`xmem_bvh_tlas_srv_init_q`) never fires. With `reserved` it is a reserved buffer (chunks of
/// [`BLOCK_CHUNK`]; one set aside costs no memory) where possible, else whole. `None` when no
/// buffer can be made or every attempt met the range.
pub(super) fn structure_buffer(
    bytes: u64,
    what: &'static str,
    tiled: bool,
) -> Option<(ID3D12Resource, Option<Arc<Reserved>>)> {
    const AS_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    let mut set_aside = Vec::new();
    loop {
        let reservation = tiled
            .then(|| Reserved::make(bytes, BLOCK_CHUNK, AS_STATE, Purpose::Structures))
            .flatten();
        let candidate = match reservation {
            Some(reserved_buffer) => {
                crate::host::note_buffer(what, reserved_buffer.buffer(), bytes);
                (reserved_buffer.buffer().clone(), Some(reserved_buffer))
            }
            None if tiled => {
                sparse::whole(Purpose::Structures);
                (buffer(bytes, AS_STATE, what)?, None)
            }
            None => (buffer(bytes, AS_STATE, what)?, None),
        };
        // SAFETY: a live buffer.
        let (start, width) = unsafe {
            (
                candidate.0.GetGPUVirtualAddress(),
                candidate.0.GetDesc().Width,
            )
        };
        if !crate::pager::meets_window(start, width) {
            return Some(candidate);
        }
        Counted::SetAside.note();
        if set_aside.len() == MOST_SET_ASIDE {
            tracing::warn!(
                tries = MOST_SET_ASIDE + 1,
                size = bytes,
                "host ray tracing: every structure buffer made overlapped streamed memory's address range; giving up"
            );
            return None;
        }
        set_aside.push(candidate);
    }
}

/// Replaces `xmem_alloc_wc_256_or_break(size)`: a host buffer of `size` bytes and its card
/// address, the block's name from now on. Without host ray tracing, and when no buffer can be
/// made, the title's own function (`title`) makes it in title memory instead of returning null
/// (which the title breaks on); nothing is ever built there and its free stays the title's.
pub(crate) fn block(bytes: u64, original: impl FnOnce(u64) -> u64) -> u64 {
    let Some(_) = ready() else {
        return original(bytes);
    };
    let Some((made_buffer, reservation)) =
        structure_buffer(bytes, "ray tracing structure memory", true)
    else {
        Counted::BlocksByTitle.note();
        static ONCE_WARNED: Once = Once::new();
        ONCE_WARNED.call_once(|| {
            tracing::warn!(
                size = bytes,
                "host ray tracing: no buffer for a block of the title's structure memory; the title's own function \
                 makes it in title memory and no structure is built in it"
            );
        });
        let fallback = original(bytes);
        if fallback != 0 {
            blocks().by_title.insert(fallback);
        }
        return fallback;
    };
    crate::host::name(&made_buffer, || {
        format!("host ray tracing: block of title structure memory, {bytes} bytes")
    });
    // SAFETY: a live buffer.
    let (card_address, width) = unsafe {
        (
            made_buffer.GetGPUVirtualAddress(),
            made_buffer.GetDesc().Width,
        )
    };
    let entry = Block {
        buffer: made_buffer,
        reservation,
        len: bytes,
        width,
        under_arena: false,
    };
    {
        let mut all = blocks();
        all.host.insert(card_address, entry);
        sync_block_envelope(&all.host);
    }
    Counted::BlocksMade.note();
    tracing::trace!(
        at = format_args!("{card_address:#x}"),
        size = bytes,
        "host ray tracing: block of structure memory made"
    );
    card_address
}

/// Replaces `xmem_free_bvh(at)`. True when the title's own function must still run after.
///
/// - A range the title's arena handed out (its owns entry, then a non-zero size entry): the
///   record there ends and the arena gets the range back through the title's own free.
/// - A block of ours: every record in it ends and the buffer is retired behind the work in
///   flight. The arena's block starts at the arena's first range, but the arena's size entry
///   for its base is 0 whenever the title frees the block, which tells the two apart.
/// - A block the title's function made: the title's.
/// - Anything else (no caller passing one was found): counted, any record there ends, and the
///   title's function does what it does with it.
pub(crate) fn freed(memory: u64) -> bool {
    if memory == 0 || made().is_none() {
        return true;
    }
    // The arena first: its entries take a lock of the title's.
    if crate::bvh::in_arena(memory) && crate::bvh::handed_out(memory) != 0 {
        end_at(memory);
        arrays_end(memory, 1);
        return true;
    }
    let (ours, the_titles) = {
        let mut all = blocks();
        let ours = all.host.remove(&memory);
        if ours.is_some() {
            sync_block_envelope(&all.host);
        }
        let the_titles = ours.is_none() && all.by_title.remove(&memory);
        (ours, the_titles)
    };
    match ours {
        Some(block) => {
            let inside: Vec<_> = {
                let mut records = map();
                match records.as_mut() {
                    Some(records) => {
                        let names: Vec<u64> = records
                            .range(memory..memory + block.len)
                            .map(|(&name, _)| name)
                            .collect();
                        names
                            .into_iter()
                            .filter_map(|name| gone(records, name).map(|s| (name, s)))
                            .collect()
                    }
                    None => Vec::new(),
                }
            };
            for (name, structure) in inside {
                ended(name, Some(structure));
            }
            super::records::clear_gpu_built_range(memory, memory.saturating_add(block.len));
            super::static_index_cache::retire_range(memory, memory.saturating_add(block.len));
            super::empty_scene::forget_range(memory, memory.saturating_add(block.len));
            arrays_end(memory, block.len);
            Counted::BlocksReleased.note();
            // A reserved block's memory goes once no span of it is held either.
            crate::host::retire((block.buffer, block.reservation));
            false
        }
        None if the_titles => true,
        None => {
            Counted::FreedNeither.note();
            static WARNED: AtomicU32 = AtomicU32::new(0);
            if WARNED.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(
                    memory = format_args!("{memory:#x}"),
                    "host ray tracing: the title frees structure memory that is neither an arena range nor a block; \
                     its own function frees it (said for the first 8)"
                );
            }
            end_at(memory);
            arrays_end(memory, 1);
            true
        }
    }
}

/// Where a title-allocated structure at `dest` lies: its block's buffer, the bytes the title
/// gave it (the arena's size entry inside the arena, which is 0 for an address it did not hand
/// out; the block's size at a block's own address; else 0), and the block's reserved buffer with
/// `dest`'s offset in it. `None` outside every block. Calls the arena's entries, so no lock of
/// the layer may be held.
#[allow(clippy::type_complexity)]
pub(super) fn range_at(name: u64) -> Option<(ID3D12Resource, u64, Option<(Arc<Reserved>, u64)>)> {
    let in_arena = crate::bvh::in_arena(name);
    let arena_size = if in_arena {
        crate::bvh::handed_out(name)
    } else {
        0
    };
    let mut all = blocks();
    let (&base, block) = all.host.range_mut(..=name).next_back()?;
    let offset = name - base;
    if offset >= block.len {
        return None;
    }
    let given = match (in_arena, offset) {
        (true, _) => {
            block.under_arena = true;
            arena_size
        }
        (false, 0) => block.len,
        (false, _) => 0,
    };
    let reservation = block.reservation.clone().map(|sparse| (sparse, offset));
    Some((block.buffer.clone(), given, reservation))
}

/// Upper sanity bound for routing an oversized title-allocated bottom-level BLAS into a host
/// `SlabLease` (protects against corrupt prebuild sizes while easily covering every valid BLAS).
pub(super) const MAX_SLAB_FALLBACK_BYTES: u64 = 256 << 20;

/// Result of attempting to place a title-allocated structure inside its block without refusing
/// or deleting any standing record.
pub(super) enum Placement {
    /// Fits inside the title's block at `name` (with optional sparse tile mapping).
    InBlock(ID3D12Resource, Option<Arc<ChunkHold>>),
    /// `name` lies in a valid handed-out title range (`given > 0`), but `host_bytes > given`
    /// (for example: OMM-attached BLAS, post-update compaction growth, or full rebuild into a
    /// compacted arena slot). When `allow_slab` is true, bottom-level callers route safely into
    /// a `SlabLease`.
    Oversized { given: u64, allow_slab: bool },
    /// Outside any live handed-out block/range, zero size, or sparse tile allocation failed.
    Unavailable { counted: bool },
}

/// Pure routing decision for a title-allocated structure build or copy (unit-tested offline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlacementDecision {
    /// Place directly in the title's block at `name`.
    UseTitleBlock,
    /// Allocate or reuse a host `SlabLease` directly (e.g. OMM-linked or standing-slab BLAS).
    UseSlabDirect,
    /// Valid title range was smaller than `host_bytes`; route bottom-level BLAS into a `SlabLease`.
    UseSlabOversizedFallback { given: u64 },
    /// Refuse as oversized (top-level TLAS or corrupt size above [`MAX_SLAB_FALLBACK_BYTES`]).
    RefuseTooLarge { given: u64 },
    /// Refuse as unplaced (no live title block/range at `name`).
    RefuseUnplaced,
}

/// Decides how a title-allocated structure of `host_bytes` should be backed given whether it is
/// top-level, whether slab backing is already required (OMM / standing slab), and the handed-out
/// title range `range_given`.
pub(super) const fn classify_placement(
    is_top: bool,
    prefer_slab: bool,
    range_given: Option<u64>,
    host_bytes: u64,
) -> PlacementDecision {
    if !is_top && prefer_slab {
        if host_bytes == 0 || host_bytes > MAX_SLAB_FALLBACK_BYTES {
            return PlacementDecision::RefuseUnplaced;
        }
        return PlacementDecision::UseSlabDirect;
    }
    let Some(given) = range_given else {
        return PlacementDecision::RefuseUnplaced;
    };
    if given == 0 {
        return PlacementDecision::RefuseUnplaced;
    }
    if host_bytes <= given {
        return PlacementDecision::UseTitleBlock;
    }
    if !is_top && host_bytes <= MAX_SLAB_FALLBACK_BYTES {
        PlacementDecision::UseSlabOversizedFallback { given }
    } else {
        PlacementDecision::RefuseTooLarge { given }
    }
}

/// Logs the first 8 oversized bottom-level BLAS slab fallbacks at `DEBUG` so diagnostics remain
/// observable without emitting false `WARN` refusals.
pub(super) fn note_oversized_slab_fallback(
    name: u64,
    host_bytes: u64,
    given: u64,
    what: &'static str,
) {
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Relaxed) < 8 {
        tracing::debug!(
            at = format_args!("{name:#x}"),
            host = host_bytes,
            range = given,
            what,
            "host ray tracing: bottom-level host size exceeds title arena range; routing safely to SlabLease"
        );
    }
}

/// Non-destructive placement probe for `name`: takes the sparse mapping when `host_bytes` fits
/// the handed-out range, reports [`Placement::Oversized`] without removing any standing record
/// when `host_bytes > given`, and reports [`Placement::Unavailable`] otherwise.
pub(super) fn try_place(name: u64, host_bytes: u64) -> Placement {
    let Some((resource, given, reservation)) = range_at(name) else {
        return Placement::Unavailable { counted: false };
    };
    match classify_placement(false, false, Some(given), host_bytes) {
        PlacementDecision::UseTitleBlock => {}
        PlacementDecision::UseSlabOversizedFallback { given } => {
            return Placement::Oversized {
                given,
                allow_slab: true,
            };
        }
        PlacementDecision::RefuseTooLarge { given } => {
            return Placement::Oversized {
                given,
                allow_slab: false,
            };
        }
        PlacementDecision::RefuseUnplaced | PlacementDecision::UseSlabDirect => {
            return Placement::Unavailable { counted: false };
        }
    }
    let Some((tiles, offset)) = reservation else {
        return Placement::InBlock(resource, None);
    };
    let Some(span) = tiles.span(offset, host_bytes) else {
        return Placement::Unavailable { counted: true };
    };
    Placement::InBlock(resource, Some(Arc::new(span)))
}

/// Records an unrecoverable placement refusal (count + delete any standing record at `name`).
pub(super) fn refuse_placement(name: u64, why: Option<Counted>) {
    if let Some(event) = why {
        event.note();
    }
    if let Some(records) = map().as_mut() {
        gone(records, name);
    }
}

/// The buffer a build or copy at `name` writes into, when the host's size `need` fits what the
/// title gave it ([`range_at`]), with the mapping of those `need` bytes in a reserved block. The
/// mapping is taken now so it exists before the list that writes the bytes runs (mapping a tile
/// under an acceleration structure invalidates it). Otherwise refused and counted, and any
/// record at `name` ends; also refused when no heap memory is left for the mapping (counted by
/// `crate::sparse`). `what` names the call for the log.
pub(super) fn placed(
    name: u64,
    host_bytes: u64,
    what: &'static str,
) -> Option<(ID3D12Resource, Option<Arc<ChunkHold>>)> {
    match try_place(name, host_bytes) {
        Placement::InBlock(resource, hold) => Some((resource, hold)),
        Placement::Oversized { given, .. } => {
            static WARNED: AtomicU32 = AtomicU32::new(0);
            if WARNED.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{name:#x}"),
                    host = host_bytes,
                    range = given,
                    what,
                    "host ray tracing: a structure's host size exceeds the range the title gave it; refused (said for the first 8)"
                );
            }
            refuse_placement(name, Some(Counted::TooLarge));
            None
        }
        Placement::Unavailable { counted } => {
            refuse_placement(name, (!counted).then_some(Counted::Unplaced));
            None
        }
    }
}

/// Streamed memory's range `[base, base + len)` was just reserved (`crate::pager::open`).
/// HostStructure buffers made earlier that overlap it are counted and logged; none are expected,
/// since the title makes its structure memory after its pager.
pub(crate) fn window_opened(window_base: u64, window_len: u64) {
    let end = window_base + window_len;
    let overlaps = |start: u64, width: u64| start < end && window_base < start + width;
    let mut met = blocks()
        .host
        .iter()
        .filter(|&(&start, block)| overlaps(start, block.width))
        .count();
    met += shelf()
        .slabs
        .iter()
        .filter(|slab| overlaps(slab.gpu, slab.len))
        .count();
    if met != 0 {
        MET_AT_OPEN.fetch_add(met as u64, Relaxed);
        tracing::warn!(
            n = met,
            "host ray tracing: structure buffers made before streamed memory's range was reserved overlap it"
        );
    }
}

/// The live blocks: (the arena's count and bytes, the others' count and bytes).
#[cfg(feature = "diagnostics")]
pub(super) fn block_counts() -> (u64, u64, u64, u64) {
    let mut arena = (0u64, 0u64);
    let mut other = (0u64, 0u64);
    for block in blocks().host.values() {
        let side = if block.under_arena {
            &mut arena
        } else {
            &mut other
        };
        side.0 += 1;
        side.1 += block.width;
    }
    (arena.0, arena.1, other.0, other.1)
}

#[cfg(test)]
mod tests {
    use super::{MAX_SLAB_FALLBACK_BYTES, PlacementDecision, classify_placement};

    #[test]
    fn oversized_bottom_level_blas_routes_to_slab_instead_of_refusal() {
        // Exact sizes observed at 0x3cc299c00 in play.log:320-328:
        // compacted title arena range = 258,304 B; OMM/updated copy = 284,672 B; full rebuild = 382,336 B.
        assert_eq!(
            classify_placement(false, false, Some(258_304), 284_672),
            PlacementDecision::UseSlabOversizedFallback { given: 258_304 }
        );
        assert_eq!(
            classify_placement(false, false, Some(258_304), 382_336),
            PlacementDecision::UseSlabOversizedFallback { given: 258_304 }
        );
        // Normal fit stays inside the title's structure block with zero slab overhead.
        assert_eq!(
            classify_placement(false, false, Some(258_304), 258_304),
            PlacementDecision::UseTitleBlock
        );
        assert_eq!(
            classify_placement(false, false, Some(258_304), 128_000),
            PlacementDecision::UseTitleBlock
        );
        // OMM / standing-slab bottom-level BLAS goes directly to SlabLease without probing block fit.
        assert_eq!(
            classify_placement(false, true, Some(258_304), 284_672),
            PlacementDecision::UseSlabDirect
        );
        assert_eq!(
            classify_placement(false, true, None, 284_672),
            PlacementDecision::UseSlabDirect
        );
    }

    #[test]
    fn top_level_unplaced_and_corrupt_sizes_stay_guarded() {
        // Top-level TLASes must fit the title's block (never silently slab-fallback).
        assert_eq!(
            classify_placement(true, false, Some(258_304), 284_672),
            PlacementDecision::RefuseTooLarge { given: 258_304 }
        );
        assert_eq!(
            classify_placement(true, false, Some(258_304), 258_304),
            PlacementDecision::UseTitleBlock
        );
        // Unallocated or zero-sized title ranges are still refused (no slab leak on bogus names).
        assert_eq!(
            classify_placement(false, false, None, 65_536),
            PlacementDecision::RefuseUnplaced
        );
        assert_eq!(
            classify_placement(false, false, Some(0), 65_536),
            PlacementDecision::RefuseUnplaced
        );
        // Corrupt oversized prebuild sizes above MAX_SLAB_FALLBACK_BYTES are still refused.
        assert_eq!(
            classify_placement(false, false, Some(258_304), MAX_SLAB_FALLBACK_BYTES + 256),
            PlacementDecision::RefuseTooLarge { given: 258_304 }
        );
        assert_eq!(
            classify_placement(false, true, Some(258_304), MAX_SLAB_FALLBACK_BYTES + 256),
            PlacementDecision::RefuseUnplaced
        );
    }
}
