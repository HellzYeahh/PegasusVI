//! Host lists' scratch memory and their place in the memory line.
//!
//! A list writes scratch data at submission or while recording: constants
//! that draws read through constant buffer views, root views not on a
//! 256-byte line, rectangles it makes, replay tables. It takes chunks of
//! mapped memory for that the first time it needs some (a small chunk
//! first: most lists put a few constants or a rectangle's corners there,
//! and a 4 MiB chunk each cost the PC that much memory), and gives all of
//! them back when it is reset or dropped. Chunks given back are kept for
//! the next list, up to [`SPARE_MOST`]. Before, every list kept every chunk
//! for its whole life, and the host lists of held submissions, which live
//! for one submission, made theirs anew: some 57 upload buffers of 4 MiB
//! made, zeroed and freed per frame of play.
//!
//! The chunks are in the card's memory mapped for the CPU where the host
//! has GPU upload heaps. Left to vkd3d-proton, upload memory goes through
//! the large BAR within a sixteenth of the card only until anything is
//! made in a GPU upload heap (the walks' page directory, `crate::memory`;
//! `crate::shadow`'s mapped windows); from then on every upload buffer is
//! in the PC's memory (`libs/vkd3d/memory.c` says so), and every draw's
//! constants would cross the bus. A buffer asked for in a GPU upload heap
//! is in the card's memory whatever came before. The CPU only writes
//! scratch memory; nothing reads it back.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use super::{ALIVE, Host, LISTS, name};

/// A chunk's size, but for a list's first.
pub(super) const SCRATCH_CHUNK: u64 = 4 << 20;

/// A list's first chunk.
pub(super) const SCRATCH_FIRST: u64 = 256 << 10;

/// The most bytes of chunks kept while no list holds them.
pub(super) const SPARE_MOST: u64 = 128 << 20;

/// Reduced spare cap on `< 10 GiB` GPUs or tight host RAM/commit so idle list
/// scratch does not hoard WDDM-committed upload memory.
const SPARE_MOST_TIGHT: u64 = 32 << 20;

/// Chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Places in [`ALIVE`]: chunks alive and their bytes; of those, chunks kept
/// spare and their bytes; chunks taken from the spares.
const CHUNKS: usize = 1;
const SPARES: usize = 3;
const REUSED: usize = 5;

/// Counts one thing of `bytes` bytes into the pair of counters at `pair`
/// of [`ALIVE`], or with `grow` false out of it.
fn alive(pair: usize, grow: bool, bytes: u64) {
    let [count, size] = [&ALIVE[pair], &ALIVE[pair + 1]];
    if grow {
        count.fetch_add(1, Ordering::Relaxed);
        size.fetch_add(bytes, Ordering::Relaxed);
    } else {
        count.fetch_sub(1, Ordering::Relaxed);
        size.fetch_sub(bytes, Ordering::Relaxed);
    }
}

/// Counts a host list while it lives (in [`ALIVE`]`[0]`) and, until its
/// first reset, as one never used (in [`LISTS`]`[3]`).
pub(super) struct Counted {
    /// Not yet reset.
    fresh: AtomicBool,
}

impl Counted {
    pub(super) fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: AtomicBool::new(true),
        }
    }

    /// The list was reset, so it is used: it leaves [`LISTS`]`[3]` once.
    pub(super) fn used(&self) {
        let was_fresh = self.fresh.swap(false, Ordering::Relaxed);
        if was_fresh {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        // A list dropped unused stops counting as fresh too.
        self.used();
    }
}

/// A chunk of mapped memory for scratch data: the buffer, where the CPU
/// sees it, and its address on the card.
pub(super) struct Chunk {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
    pub(super) gpu: u64,
    /// In a GPU upload heap: the card may copy into it ([`super::fills_on_card`]),
    /// which an upload heap's buffer does not allow.
    pub(super) card: bool,
}

// SAFETY: the resource is free-threaded, and its mapping is written only by
// the list that holds the chunk.
unsafe impl Send for Chunk {}

/// A list's chunks, each with its size, used front to back: the one in use
/// (`current`) and how many of its bytes are taken (`used`).
#[derive(Default)]
pub(super) struct Scratch {
    pub(super) chunks: Vec<(Chunk, u64)>,
    pub(super) current: usize,
    pub(super) used: u64,
}

// SAFETY: as for `Chunk`; the mappings stay for the buffers' lives.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

/// A mapped buffer of `bytes` bytes for scratch data: in the card's memory
/// ([`SCRATCH_ON_CARD`]) where the host can, else in an upload heap.
#[track_caller]
pub(super) fn scratch_buffer(host: &Host, bytes: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let pool = crate::hostmem::HostPool::Bind;
    let Some(on_card) = host.card_mapped_buffer(pool, bytes) else {
        return host.upload_buffer(pool, bytes);
    };
    crate::made::at("card-mapped buffer", bytes);
    let [made, made_bytes] = &SCRATCH_ON_CARD;
    made.fetch_add(1, Ordering::Relaxed);
    made_bytes.fetch_add(bytes, Ordering::Relaxed);
    Some(on_card)
}

/// Things that nothing holds now, each with its size, kept for whoever
/// next asks for one of the same size; and their bytes in all.
pub(super) struct Spare<T> {
    pub(super) kept: Vec<(T, u64)>,
    pub(super) bytes: u64,
}

impl<T> Spare<T> {
    pub(super) const fn new() -> Self {
        Spare {
            kept: Vec::new(),
            bytes: 0,
        }
    }

    /// The last thing given back of `size` bytes, if any. The others keep
    /// their order.
    pub(super) fn take(&mut self, size: u64) -> Option<T> {
        let last = self
            .kept
            .iter()
            .rposition(|&(_, kept_size)| kept_size == size)?;
        let (thing, _) = self.kept.remove(last);
        self.bytes -= size;
        Some(thing)
    }

    /// Keeps `thing` of `size` bytes unless the kept bytes would pass
    /// `most`; then hands it back.
    pub(super) fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        let after = self.bytes + size;
        if after > most {
            return Some(thing);
        }
        self.kept.push((thing, size));
        self.bytes = after;
        None
    }
}

/// Chunks that no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A chunk of `size` bytes: a spare one if there is one, else a new one.
/// The new buffer is made without holding [`SPARE`].
pub(super) fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    let mut spares = SPARE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let kept = spares.take(size);
    drop(spares);
    if let Some(reused) = kept {
        alive(SPARES, false, size);
        ALIVE[REUSED].fetch_add(1, Ordering::Relaxed);
        return Some(reused);
    }
    let (buffer, mapped) = scratch_buffer(host, size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: plain queries of a live buffer.
    let (gpu, card) = unsafe {
        let gpu = buffer.GetGPUVirtualAddress();
        let mut props = D3D12_HEAP_PROPERTIES::default();
        let card = buffer.GetHeapProperties(Some(&mut props), None).is_ok()
            && props.Type == D3D12_HEAP_TYPE_GPU_UPLOAD;
        (gpu, card)
    };
    alive(CHUNKS, true, size);
    Some(Chunk {
        buffer,
        data: mapped as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): each is kept spare, or freed when that would pass
/// [`SPARE_MOST`]. Freed ones are released after [`SPARE`] is let go.
pub(super) fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed: Vec<Chunk> = Vec::new();
    let mut spares = SPARE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let spare_most = if crate::low_vram::is_active()
        || crate::resident::host_memory_pressure() >= crate::resident::Pressure::SoftCapped
    {
        SPARE_MOST_TIGHT
    } else if crate::resident::is_active() {
        crate::resident::list_scratch_spare_most()
    } else {
        SPARE_MOST
    };
    for (given, bytes) in chunks {
        match spares.give(given, bytes, spare_most) {
            None => alive(SPARES, true, bytes),
            Some(unkept) => {
                alive(CHUNKS, false, bytes);
                freed.push(unkept);
            }
        }
    }
    // The buffers are released once the lock is let go.
    drop(spares);
    std::mem::drop(freed);
}
