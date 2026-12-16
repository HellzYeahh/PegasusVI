//! The title's resource maps, handed their memory and taken back: the two entry points the
//! front end puts in place of the pager's.

use super::arena::{self, Side};
use super::blocks::round64k;
use super::slots::{SLOT, slots_for};
use super::tally::{Tally, count};
use super::title::TitleLock;

/// The smallest chunk that gets a block of its own; smaller ones get slots (the title's
/// `xmem_pager_alloc_resource_map` gives slots to chunks of 0 to 61441 bytes).
pub(super) const BLOCK_FROM: u64 = 61442;

/// A resource map as the title lays it out: the count of virtual chunks (a byte at +0), of
/// physical chunks (a byte at +1), a slot count for its release (u16 at +2), its base (u64 at
/// +8), then its chunks from +16, 24 bytes each: `{source, destination, size}` as u64s, the
/// virtual chunks first.
struct ResourceMap {
    header: *mut u8,
    virtuals: usize,
    physicals: usize,
}

impl ResourceMap {
    /// # Safety
    /// `header` is a live resource map the caller holds for the call, with the chunks it
    /// counts.
    unsafe fn read(header: *mut u8) -> ResourceMap {
        // SAFETY: the two count bytes, by the contract.
        let counts = unsafe { [header.read(), header.add(1).read()] };
        ResourceMap {
            virtuals: usize::from(counts[0]),
            physicals: usize::from(counts[1]),
            header,
        }
    }

    fn chunks(&self) -> usize {
        self.virtuals + self.physicals
    }

    /// The slot count its release keeps of the last virtual chunk (`small_pages`).
    fn kept(&self) -> u16 {
        // SAFETY: the header's u16 at +2, by `read`'s contract.
        unsafe { self.header.add(2).cast::<u16>().read_unaligned() }
    }

    /// The `field`th u64 of chunk `chunk` (0 source, 1 destination, 2 size).
    fn word(&self, chunk: usize, field: usize) -> *mut u64 {
        let offset = 16 + 24 * chunk + 8 * field;
        // SAFETY: a field of a chunk the header counts (or, for the base, the first chunk's
        // destination, which the title's map always has room for).
        unsafe { self.header.add(offset).cast::<u64>() }
    }

    fn size(&self, chunk: usize) -> u64 {
        // SAFETY: a word of the map, as `word` describes.
        unsafe { self.word(chunk, 2).read_unaligned() }
    }

    fn destination(&self, chunk: usize) -> usize {
        // SAFETY: a word of the map, as `word` describes.
        unsafe { self.word(chunk, 1).read_unaligned() as usize }
    }

    fn set_destination(&self, chunk: usize, address: usize) {
        // SAFETY: a word of the map, as `word` describes.
        unsafe { self.word(chunk, 1).write_unaligned(address as u64) }
    }

    /// The map's base becomes its first chunk's destination (whatever that word holds when the
    /// map has no chunk), as the title's map takes it.
    fn set_base_to_first(&self) {
        let first = self.word(0, 1);
        // SAFETY: a word of the map, as `word` describes; the base is the u64 at +8.
        unsafe {
            let value = first.read_unaligned();
            self.header.add(8).cast::<u64>().write_unaligned(value);
        }
    }

    fn side(&self, chunk: usize) -> Side {
        Side::of(chunk >= self.virtuals)
    }
}

/// What the title estimates a map will add to its count before any of it is handed out: each
/// block chunk's size rounded to 64 KiB, plus the slots of the small chunks (by the estimate's
/// own test: under 64 KiB once rounded up to slots), summed in 32 bits and rounded up to whole
/// pages. All of it wraps as the title's arithmetic does.
fn estimate(map: &ResourceMap) -> u64 {
    const PAGE_BYTES: u32 = super::PAGE as u32;
    let mut slot_bytes = 0u32;
    let mut block_bytes = 0u64;
    for chunk in 0..map.chunks() {
        let size = map.size(chunk);
        let in_slots = size.wrapping_add(SLOT as u64 - 1);
        if in_slots < u64::from(PAGE_BYTES) {
            slot_bytes = slot_bytes.wrapping_add(in_slots as u32 & !(SLOT as u32 - 1));
        } else {
            block_bytes = block_bytes.wrapping_add(round64k(size));
        }
    }
    let slot_pages = slot_bytes.wrapping_add(PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
    block_bytes.wrapping_add(u64::from(slot_pages))
}

/// The tally for chunks handed out or given back on `side`, picked from (virtual, physical).
fn by_side(side: Side, tallies: (Tally, Tally)) -> Tally {
    match side {
        Side::Virtual => tallies.0,
        Side::Physical => tallies.1,
    }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of the map gets memory
/// (its destination written into the map, and the map's base set to the first chunk's), or
/// none keeps any. True when all did.
///
/// # Safety
/// `resource_map` points at the title's resource map, laid out as `ResourceMap` describes; it
/// stays alive, and no one else touches it, until this returns.
pub unsafe fn alloc_map(resource_map: *mut u8) -> bool {
    let title = TitleLock::acquire();
    // SAFETY: the caller's map, as this function's contract says.
    let map = unsafe { ResourceMap::read(resource_map) };
    let need = estimate(&map);
    if title.used().wrapping_add(need) > title.budget() {
        title.starve();
        count(Tally::OverBudget, 1);
        return false;
    }
    let mut guard = arena::lock();
    let Some(arena) = guard.as_mut() else {
        broken!("a resource map asked for memory before the arena was opened; it is refused");
        return false;
    };
    let chunks = map.chunks();
    let mut given = 0;
    while given < chunks {
        let size = map.size(given);
        let side = map.side(given);
        let got = if size < BLOCK_FROM {
            arena.take_slots(&title, slots_for(size), side == Side::Physical)
        } else {
            arena.take_block(round64k(size), side)
        };
        let Some(address) = got else {
            break;
        };
        map.set_destination(given, address);
        given += 1;
    }
    if given != chunks {
        // Everything this map was given goes back, the last first. The title's count keeps
        // only what new small pages added (and lost again as they empty).
        const UNDO: &str = "a refused map's chunk going back";
        for chunk in (0..given).rev() {
            let size = map.size(chunk);
            let address = map.destination(chunk);
            if size < BLOCK_FROM {
                arena.give_slots(&title, address, slots_for(size), UNDO);
            } else {
                arena.give_block(address, round64k(size), map.side(chunk), UNDO);
            }
        }
        count(Tally::MapsUndone, 1);
        let pending = arena.take_pending_decommits();
        drop(guard);
        drop(title);
        arena::finish_pending_decommits(pending);
        return false;
    }
    for chunk in 0..chunks {
        let size = map.size(chunk);
        let tallies = if size < BLOCK_FROM {
            (Tally::CpuSlots, Tally::GpuSlots)
        } else {
            title.set_used(title.used().wrapping_add(round64k(size)));
            (Tally::CpuBlocks, Tally::GpuBlocks)
        };
        count(by_side(map.side(chunk), tallies), 1);
    }
    title.raise_peak();
    map.set_base_to_first();
    let pending = arena.take_pending_decommits();
    drop(guard);
    drop(title);
    arena::finish_pending_decommits(pending);
    true
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks go back. With a
/// slot count in the header (`small_pages`), the last virtual chunk is trimmed to that many
/// slots instead, and the walk over the rest stops one chunk short of the map's end, as the
/// title's does.
///
/// # Safety
/// As for [`alloc_map`].
pub unsafe fn free_map(resource_map: *mut u8) {
    let title = TitleLock::acquire();
    // SAFETY: the caller's map, as this function's contract says.
    let map = unsafe { ResourceMap::read(resource_map) };
    let kept = map.kept();
    let mut guard = arena::lock();
    let Some(arena) = guard.as_mut() else {
        broken!("a resource map was released before the arena was opened; nothing goes back");
        return;
    };
    let mut walk = map.chunks();
    if kept != 0 {
        if map.virtuals > 0 {
            let last = map.virtuals - 1;
            arena.trim(&title, map.destination(last), map.size(last), kept);
            walk -= 1;
        } else {
            broken!("a map with a slot count but no virtual chunk; the count is ignored");
        }
        if map.physicals > 0 {
            broken!(
                "a map with a slot count and {} physical chunks: the walk goes from the first \
                 chunk to the one before the last, as the title's release does",
                map.physicals
            );
        }
    }
    for chunk in 0..walk {
        let address = map.destination(chunk);
        let size = map.size(chunk);
        let side = map.side(chunk);
        if size < BLOCK_FROM {
            arena.give_slots(&title, address, slots_for(size), "a map's small chunk");
            let tally = by_side(side, (Tally::CpuSlotsBack, Tally::GpuSlotsBack));
            count(tally, 1);
            continue;
        }
        let rounded = round64k(size);
        if !arena.give_block(address, rounded, side, "a map's chunk") {
            continue;
        }
        title.set_used(title.used().wrapping_sub(rounded));
        count(
            by_side(side, (Tally::CpuBlocksBack, Tally::GpuBlocksBack)),
            1,
        );
        if side == Side::Physical {
            crate::texevents::unmapped(address, rounded as usize);
        }
    }
    let pending = arena.take_pending_decommits();
    drop(guard);
    drop(title);
    arena::finish_pending_decommits(pending);
}
