//! The layer's records of the host structures it built, by name.
//!
//! A structure the title allocates is named by its card address inside a block of structure
//! memory; a prebuilt one (made by a rehydrate) by a title address in streamed memory. The two
//! never meet (`super::memory::structure_buffer`). A record says what was built there: level
//! and flags (an update and a compaction need them), where the card writes its compacted size,
//! its copy of positions or instance array, and the buffer it lies in.
//!
//! Lifetimes: a buffer goes only when the title frees it (a block) or its last range goes (a
//! slab), and while no top level built over it and no list that used it (until that list's
//! reset) still holds it. A top level holds the buffers, slab ranges and mappings of every
//! bottom level alive when it was built ([`BottomKeep`]), since its instances may name any of
//! them.
//!
//! Lock order: the records' lock is taken before the pool's and the slabs' (a record dropped
//! under it gives its ranges back), and before the diagnostics maps; never the other way round.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Once, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::device::made;
use super::memory::SlabLease;
use super::pool::{NONE, Slice};
use super::tallies::{Bound, Counted, TABLES_MADE};
use crate::host::HostList;
use crate::sparse::ChunkHold;

/// A qword of a [`SizeBuffer`] buffer: where the card writes one structure's compacted size.
pub(super) type SizeSlot = (Arc<SizeBuffer>, u32);

/// A mapped buffer the builds of one call write their compacted sizes into, one qword per
/// structure built with `ALLOW_COMPACTION`, zero until the card has written it. Held by the
/// records whose sizes it carries and by the list that writes it.
pub(super) struct SizeBuffer {
    pub(super) resource: ID3D12Resource,
    pub(super) data: *mut u8,
}

// SAFETY: D3D12 interfaces are free-threaded; the mapping is only read on the CPU.
unsafe impl Send for SizeBuffer {}
// SAFETY: as above.
unsafe impl Sync for SizeBuffer {}

/// The qword of `slot` as the card last wrote it (0 until then).
fn written(slot: &SizeSlot) -> u64 {
    // SAFETY: the mapping has at least `slot.1 + 1` qwords and lives while the buffer does;
    // the card writes it behind the CPU's back, hence the volatile read.
    let (buffer, qword) = slot;
    unsafe {
        buffer
            .data
            .cast::<u64>()
            .add(*qword as usize)
            .read_volatile()
    }
}

/// What the card has written of a structure's compacted sizes.
#[derive(Clone, Default)]
pub(super) struct Compaction {
    /// Built with `ALLOW_COMPACTION`. A clone keeps it; a compacted structure is not compacted
    /// again.
    pub(super) allowed: bool,
    /// The size slot of the full build the structure stands on, kept through its updates.
    pub(super) full: Option<SizeSlot>,
    /// The size slot of its newest update.
    pub(super) latest: Option<SizeSlot>,
}

impl Compaction {
    /// The size a compacting copy recorded now shrinks a structure of `bytes` to, if the card
    /// has written one: the newest update's once it ran, else the full build's, and never 0 or
    /// more than `bytes`.
    ///
    /// The title compacts two fills after the build and updates the structure in between, so
    /// the copy is usually recorded before the last update ran on the card. D3D12 does not say
    /// whether an update keeps the compacted size; the title assumes it does when it sizes the
    /// copy's destination. A larger written size is refused by `placed` (counted), and
    /// [`Compaction::resized`] counts whether updates change it at all.
    pub(super) fn shrunk_size(&self, bytes: u64) -> Option<u64> {
        let newest = [&self.latest, &self.full]
            .into_iter()
            .flatten()
            .map(written)
            .find(|&n| n != 0)?;
        (newest <= bytes).then_some(newest)
    }

    /// Whether the newest update wrote another compacted size than the full build.
    pub(super) fn resized(&self) -> bool {
        let value = |slot: &Option<SizeSlot>| slot.as_ref().map(written).filter(|&n| n != 0);
        match (value(&self.latest), value(&self.full)) {
            (Some(update), Some(build)) => update != build,
            _ => false,
        }
    }
}

/// The layer's record of one host structure.
pub(super) struct HostStructure {
    /// The buffer it lies in: its block of structure memory, or its slab.
    pub(super) buffer: ID3D12Resource,
    /// Its card address: its name for a title-allocated one, its slab range's for a prebuilt one.
    pub(super) address: u64,
    /// Its size as the host built it.
    pub(super) bytes: u64,
    /// A prebuilt structure's slab range; `None` for one the title allocates.
    pub(super) slab_range: Option<Arc<SlabLease>>,
    /// The mapping of its bytes in a reserved block, held by the record, the top levels built
    /// over it and every list and slot that names it; `None` in a slab or a whole block.
    pub(super) mapping: Option<Arc<ChunkHold>>,
    pub(super) is_top: bool,
    /// Whether it was built to take updates (`ALLOW_UPDATE`).
    pub(super) takes_updates: bool,
    /// A top level: what it keeps of the bottom levels alive at its build.
    pub(super) keep: Option<Arc<BottomKeep>>,
    /// A bottom level's copy of positions, or a top level's instance array (none for a bottom
    /// level without triangles or whose copy was refused).
    pub(super) positions: Option<Arc<Slice>>,
    /// A top level: the copies of the bottom levels alive at its build.
    pub(super) bottom_copies: Option<Arc<Vec<Arc<Slice>>>>,
    pub(super) compaction: Compaction,
    /// Content-addressed key for immutable static BLASes eligible for `BlasVault` parking.
    pub(super) vault_key: Option<super::vault::VaultKey>,
    /// True once this static BLAS has already been shrunk via `COMPACT`.
    pub(super) vault_compacted: bool,
    /// Attached DXR 1.2 OMM arrays & Tier-0 `FORCE_OPAQUE` decisions for this bottom level.
    pub(super) omm: Option<Arc<super::omm::OmmBundle>>,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for HostStructure {}

pub(super) type Records = BTreeMap<u64, HostStructure>;

static RECORDS: RwLock<Option<Records>> = RwLock::new(None);

/// The records, for changing them.
pub(super) fn map() -> RwLockWriteGuard<'static, Option<Records>> {
    RECORDS.write().unwrap_or_else(|e| e.into_inner())
}

/// The records, for reading them.
pub(super) fn map_read() -> RwLockReadGuard<'static, Option<Records>> {
    RECORDS.read().unwrap_or_else(|e| e.into_inner())
}

/// Bumped (under the records' lock) whenever something an instance pass reads of the bottom
/// levels changes: their names, addresses, buffers or copies. [`live`] rebuilds its table only
/// after a bump.
static BOTTOM_GENERATION: AtomicU64 = AtomicU64::new(1);

/// What an instance pass reads of a bottom level, plus its mapping's chunks; `None` for a top.
#[allow(clippy::type_complexity)]
fn instance_view(s: &HostStructure) -> Option<(u64, usize, usize, Option<(u64, u32, u32)>)> {
    if s.is_top {
        return None;
    }
    let copy = s.positions.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize);
    Some((
        s.address,
        s.buffer.as_raw() as usize,
        copy,
        s.mapping.as_ref().map(|m| m.held_chunks()),
    ))
}

/// Records `s` at `name`.
pub(super) fn put(records: &mut Records, name: u64, s: HostStructure) {
    let seen_now = instance_view(&s);
    #[cfg(feature = "diagnostics")]
    super::hits::mapped_again(name);
    let before = records.insert(name, s);
    if before.as_ref().and_then(instance_view) != seen_now {
        BOTTOM_GENERATION.fetch_add(1, Relaxed);
    }
}

/// Bumps `BOTTOM_GENERATION` after an in-place record update (e.g. deferred BLAS compaction).
pub(super) fn bump_bottom_generation() {
    BOTTOM_GENERATION.fetch_add(1, Relaxed);
}

/// Takes the record at `name` out.
pub(super) fn gone(records: &mut Records, name: u64) -> Option<HostStructure> {
    let taken = records.remove(&name);
    if taken.as_ref().is_some_and(|s| !s.is_top) {
        BOTTOM_GENERATION.fetch_add(1, Relaxed);
    }
    taken
}

/// Takes the record at `name` out, if the records exist.
pub(super) fn forget(name: u64) {
    if let Some(records) = map().as_mut() {
        gone(records, name);
    }
}

/// What a top level keeps alive of the bottom levels standing at its build: each buffer once
/// (the arena's block, the slabs), the prebuilt ones' slab ranges and the others' mappings. So
/// no buffer, slab range or mapped chunk its instances may name goes while the top level stands
/// or a list that built or used it is unreset, since a top-level build may read its bottom levels.
pub(super) struct BottomKeep {
    _buffers: Vec<ID3D12Resource>,
    _slab_ranges: Vec<Arc<SlabLease>>,
    _mappings: Vec<Arc<ChunkHold>>,
    _omms: Vec<Arc<super::omm::OmmBundle>>,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for BottomKeep {}
// SAFETY: as above.
unsafe impl Sync for BottomKeep {}

/// A [`BottomKeep`] handed to a list as one held object.
struct KeptByList {
    _kept: Arc<BottomKeep>,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for KeptByList {}

/// `list` keeps `keep` until its reset, once however often it is asked.
pub(super) fn keep_holds(list: &HostList, keep: &Arc<BottomKeep>) {
    if list.first(Arc::as_ptr(keep) as usize) {
        list.hold(Box::new(KeptByList {
            _kept: Arc::clone(keep),
        }));
    }
}

/// `list` keeps a structure's mapping (if it has one) until its reset, once.
pub(super) fn keep_span(list: &HostList, mapping: &Option<Arc<ChunkHold>>) {
    let Some(mapping) = mapping else { return };
    if list.first(Arc::as_ptr(mapping) as usize) {
        list.hold(Box::new(Arc::clone(mapping)));
    }
}

/// The live bottom levels as a top level's instance pass reads them: (name, card address)
/// pairs in name order (equal for title-allocated structures; the pass swaps a prebuilt one's
/// title address for its card address), the pool offset of each one's copy, and what a top level
/// built from it keeps.
pub(super) struct LiveBottoms {
    pub(super) pairs: Vec<u64>,
    pub(super) copy_offsets: Vec<u32>,
    /// Open-addressed 32B/slot hash table `(slots_u32, mask)` for SM 6.6 `INSTANCES_HASH`.
    pub(super) hash_slots: Vec<u32>,
    pub(super) hash_mask: u32,
    /// `pairs` and `copy_offsets` (plus `hash_slots` when present) uploaded once per generation
    /// to card memory the CPU writes directly (ReBAR `GPU_UPLOAD`):
    /// `(buffer, pairs_gpu, offsets_gpu, hash_slots_gpu)`. `None` without ReBAR; callers then
    /// upload through the list's own memory.
    pub(super) uploaded: Option<(ID3D12Resource, u64, u64, u64)>,
    pub(super) keep: Arc<BottomKeep>,
    pub(super) copies: Arc<Vec<Arc<Slice>>>,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for LiveBottoms {}
// SAFETY: as above.
unsafe impl Sync for LiveBottoms {}

/// The last [`LiveBottoms`] made and the generation it was made at.
static LIVE: Mutex<Option<(u64, Arc<LiveBottoms>)>> = Mutex::new(None);

/// The live bottom levels: the cached table while no bottom level changed since, else a new
/// one (the records are locked only while their entries are read).
pub(super) fn live() -> Arc<LiveBottoms> {
    struct Entry {
        name: u64,
        address: u64,
        buffer: ID3D12Resource,
        positions: Option<Arc<Slice>>,
        slab_range: Option<Arc<SlabLease>>,
        mapping: Option<Arc<ChunkHold>>,
        omm: Option<Arc<super::omm::OmmBundle>>,
    }
    let mut cache = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let (generation, entries) = {
        let records = map_read();
        let generation = BOTTOM_GENERATION.load(Relaxed);
        if let Some((made_at, table)) = cache.as_ref()
            && *made_at == generation
        {
            return Arc::clone(table);
        }
        let entries: Vec<Entry> = records
            .iter()
            .flat_map(|r| r.iter())
            .filter(|(_, s)| !s.is_top)
            .map(|(&name, s)| Entry {
                name,
                address: s.address,
                buffer: s.buffer.clone(),
                positions: s.positions.clone(),
                slab_range: s.slab_range.clone(),
                mapping: s.mapping.clone(),
                omm: s.omm.clone(),
            })
            .collect();
        (generation, entries)
    };
    let mut buffers: Vec<ID3D12Resource> = entries.iter().map(|e| e.buffer.clone()).collect();
    buffers.sort_unstable_by_key(|b| b.as_raw() as usize);
    buffers.dedup_by_key(|b| b.as_raw() as usize);
    let pairs: Vec<u64> = entries.iter().flat_map(|e| [e.name, e.address]).collect();
    let copy_offsets: Vec<u32> = entries
        .iter()
        .map(|e| e.positions.as_ref().map_or(NONE, |p| p.at as u32))
        .collect();
    let (hash_slots, hash_mask) = super::vault::build_instance_hash_table(&pairs, &copy_offsets);
    let uploaded =
        crate::host::host().and_then(|host| upload_table(host, &pairs, &copy_offsets, &hash_slots));
    let table = Arc::new(LiveBottoms {
        uploaded,
        hash_slots,
        hash_mask,
        keep: Arc::new(BottomKeep {
            _buffers: buffers,
            _slab_ranges: entries
                .iter()
                .filter_map(|e| e.slab_range.clone())
                .collect(),
            _mappings: entries.iter().filter_map(|e| e.mapping.clone()).collect(),
            _omms: entries.iter().filter_map(|e| e.omm.clone()).collect(),
        }),
        copies: Arc::new(entries.iter().filter_map(|e| e.positions.clone()).collect()),
        pairs,
        copy_offsets,
    });
    TABLES_MADE.fetch_add(1, Relaxed);
    *cache = Some((generation, Arc::clone(&table)));
    table
}

/// `pairs` at offset 0 and `offsets` at the next 256 bytes of a card buffer the CPU writes
/// directly (ReBAR `GPU_UPLOAD`, never read back): steady-state top-level builds then copy
/// nothing on the CPU, and the instance pass's binary search reads card memory. `None` on a
/// card without ReBAR or with too little of it.
fn upload_table(
    host: &crate::host::Host,
    pairs: &[u64],
    offsets: &[u32],
    hash_slots: &[u32],
) -> Option<(ID3D12Resource, u64, u64, u64)> {
    let pair_bytes = (pairs.len() * 8).max(16) as u64;
    let offsets_at = pair_bytes.next_multiple_of(256);
    let offset_bytes = (offsets.len() * 4).max(16) as u64;
    let hash_at = (offsets_at + offset_bytes).next_multiple_of(256);
    let hash_bytes = (hash_slots.len() * 4).max(32) as u64;
    let bytes = (hash_at + hash_bytes).next_multiple_of(256);
    let (buffer, cpu) =
        host.mapped_card_buffer(crate::hostmem::HostPool::RayTracing, bytes, false)?;
    // SAFETY: `cpu` maps all `bytes` of `buffer`; all three tables fit below that.
    unsafe {
        std::ptr::copy_nonoverlapping(pairs.as_ptr().cast::<u8>(), cpu, pairs.len() * 8);
        std::ptr::copy_nonoverlapping(
            offsets.as_ptr().cast::<u8>(),
            cpu.add(offsets_at as usize),
            offsets.len() * 4,
        );
        std::ptr::copy_nonoverlapping(
            hash_slots.as_ptr().cast::<u8>(),
            cpu.add(hash_at as usize),
            hash_slots.len() * 4,
        );
    }
    // Drain this core's WC fill buffers so the GPU instance-rewrite pass
    // never observes stale or partially flushed BLAS address/offset/hash entries.
    crate::bar_memory::flush_wc();
    // SAFETY: a live buffer.
    let base = unsafe { buffer.GetGPUVirtualAddress() };
    Some((buffer, base, base + offsets_at, base + hash_at))
}

/// The record at `name` ends as the title gives that memory back (counted: whether a
/// structure stood there).
pub(super) fn end_at(name: u64) {
    let taken = map().as_mut().and_then(|records| gone(records, name));
    if taken.is_some() {
        Counted::FreedStructure
    } else {
        Counted::FreedOther
    }
    .note();
    ended(name, taken);
}

/// The structure at `name`, already out of the records, ends: view-heap slots stop treating it
/// as built, the diagnostics forget it, and immutable static slab-backed BLASes with a vault
/// key are parked in `BlasVault` (with no `RECORDS` lock held) instead of being destroyed.
pub(super) fn ended(name: u64, taken: Option<HostStructure>) {
    super::slots::top_ended(name);
    super::omm::forget_blas(name);
    super::build::forget_static_seed(name);
    #[cfg(feature = "diagnostics")]
    super::hits::forget(name);
    if let Some(mut record) = taken {
        if !record.is_top
            && !record.takes_updates
            && let (Some(key), Some(slab_range)) = (record.vault_key, record.slab_range.take())
        {
            super::vault::park(
                key,
                super::vault::ParkedBlas {
                    buffer: record.buffer,
                    address: record.address,
                    bytes: record.bytes,
                    slab_range,
                    positions: record.positions,
                    omm: record.omm,
                    compacted: record.vault_compacted,
                },
            );
            return;
        }
        std::mem::drop(record);
    }
}

/// The streaming allocator takes `[at, at + len)` back (`crate::pager`, beside
/// `crate::pieces::released`): the structures named inside end. On the console a prebuilt
/// structure is bytes of its resource's memory and goes with it. Title-allocated structures are
/// named by card addresses outside streamed memory, so only prebuilt ones are found here.
///
/// Runs on a title thread under the title's pager and allocator locks: this module's locks are
/// taken one at a time and none is held where the pager's are taken.
pub(crate) fn released(start_at: usize, bytes: usize) {
    if bytes == 0 || made().is_none() {
        return;
    }
    let (start, end) = (start_at as u64, (start_at + bytes) as u64);
    let inside: Vec<(u64, HostStructure)> = {
        let mut guard = map();
        let Some(records) = guard.as_mut() else {
            return;
        };
        let names: Vec<u64> = records.range(start..end).map(|(&name, _)| name).collect();
        names
            .into_iter()
            .filter_map(|name| gone(records, name).map(|record| (name, record)))
            .collect()
    };
    for (name, record) in inside {
        Counted::EndedWithMemory.note();
        if record.slab_range.is_none() {
            Counted::EndedOutsideSlab.note();
        }
        #[cfg(feature = "diagnostics")]
        super::hits::ended_with_memory(name);
        ended(name, Some(record));
    }
}

/// For a translated query (`draw.rs`): the card address of the top level its structure view
/// names, i.e. the host structure recorded at `title`, else the empty top level, kept alive
/// with everything it keeps until `list`'s reset; and beside it the address of that top
/// level's instance array ([`super::SLOT_INSTANCES`]), or the pool's start for the empty top level
/// or one without instances (no hit can read it then). `None` before the host side is ready:
/// the dispatch is dropped. Counted for program `hash`; `view` is the structure view's slot.
pub(crate) fn structure(
    bind_list: &HostList,
    view_name: Option<u64>,
    program_hash: &str,
    view_slot: u32,
) -> Option<(u64, u64)> {
    #[cfg(feature = "diagnostics")]
    if let (Some(name), Some(program)) = (
        view_name,
        u64::from_str_radix(program_hash, 16)
            .ok()
            .and_then(pegasus_shader::emit::sites::program),
    ) {
        super::hits::bound(program, view_slot, name);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _unused = view_slot;
    let Some(setup) = made() else {
        Bound::DroppedUnready.note(program_hash);
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries was dispatched before the host side was ready \
                 (no builder call yet, the builder not hooked, or the tier too low); such dispatches are dropped until it is"
            );
        });
        return None;
    };
    bind_list.mark_reads_rt();
    let pool_start = setup.copies.pool.gpu;
    let records = map_read();
    let standing = view_name
        .and_then(|name| records.as_ref()?.get(&name))
        .filter(|s| s.is_top);
    let Some(top) = standing else {
        drop(records);
        bind_list.keep(&setup.empty.resource);
        Bound::Empty.note(program_hash);
        return Some((setup.empty.gpu, pool_start));
    };
    bind_list.keep(&top.buffer);
    keep_span(bind_list, &top.mapping);
    if let Some(keep) = &top.keep {
        keep_holds(bind_list, keep);
    }
    if let Some(copies) = &top.bottom_copies {
        bind_list.hold(Box::new(Arc::clone(copies)));
    }
    let array = top.positions.as_ref().map_or(pool_start, |array| {
        bind_list.hold(Box::new(Arc::clone(array)));
        pool_start + array.at
    });
    Bound::Host.note(program_hash);
    Some((top.address, array))
}

/// The last answer given for each post-build slot of the title's staging buffer, by the slot's
/// address: the buffer holding the compacted size and the CPU address of its qword. The title
/// numbers slots from 0 in every build call, so there are at most its per-call limit of them.
static ANSWERED_SLOTS: Mutex<BTreeMap<u64, (Arc<SizeBuffer>, usize)>> = Mutex::new(BTreeMap::new());

/// Remembers that the post-build slot at `slot` was answered from `qword` of `post`.
pub(super) fn answered(slot: u64, post: &Arc<SizeBuffer>, qword: usize) {
    ANSWERED_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(slot, (Arc::clone(post), qword));
}

/// The title copies `len` bytes from `from` to `to` on `list` (its `CopyBufferRegion`). When
/// `from` is a post-build slot the host answered, this is the title copying a compacted size
/// into the readback buffer its CPU maps (`tex_readback_first_qword_q`): the host's size is
/// written at `to` once `list` has run, in place of the copy (the slot's bytes in title memory
/// are not the answer when the copy is recorded). True when taken over.
pub(crate) fn size_copied(title_copy_list: &HostList, to: usize, from: usize, bytes: u64) -> bool {
    if bytes != 8 {
        return false;
    }
    let found = ANSWERED_SLOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(from as u64))
        .cloned();
    let Some((post, qword)) = found else {
        return false;
    };
    title_copy_list.defer_write(to as *mut u8, crate::queue::Written::MappedQword(qword), 8);
    title_copy_list.hold(Box::new(post));
    Counted::SizeGiven.note();
    true
}
