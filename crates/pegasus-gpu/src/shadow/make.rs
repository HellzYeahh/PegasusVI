//! Making copies. Every copy starts from [`Shadow::new`]; the copies whose
//! bytes live only in the card's memory (memory the GPU owns, pieces
//! buffers, buffer objects, the fed heap) share one more step
//! ([`Shadow::card_only`]) and differ in where their buffer comes from and
//! what they count. Title buffers' copies and windows are made by
//! `lookup`, which sets their remaining flags.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::facts::{LINE, tally};
use super::{Grid, LIVE, NOT_WATCHED, OWNED_LIVE, Shadow, TAKEN_LIVE, UPLOADED_LIVE};
use crate::{host::host, hostmem::HostPool, ownedslab::Placed, watch::PAGE};

impl Shadow {
    /// A copy of `len` title bytes at `start` held in `buffer`, which the
    /// host GPU sees at `gpu` and the CPU (if anything) at `data`. It is a
    /// plain title buffer's copy until the maker changes its flags; it is
    /// counted alive from here.
    pub(super) fn new(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
    ) -> Shadow {
        static NUMBERS: AtomicU64 = AtomicU64::new(1);
        let page = PAGE as u64;
        let pages = ((start + len).div_ceil(page) - start / page) as usize;
        tally(&LIVE[0], 1);
        tally(&LIVE[1], len);
        let never = u64::MAX;
        // Locks start empty, the sort flags all off, the optional parts
        // absent.
        let (open_writes, flights, before) = Default::default();
        let (windowed, bar_mapped, gpu_only, pool_placed, wc_taken, pieces_slots, heap_fed) =
            Default::default();
        let (card, grid, bar_pointer, buffer_object, copyback, slab_place) = Default::default();
        Shadow {
            id: NUMBERS.fetch_add(1, Ordering::Relaxed),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(std::iter::repeat_n(0, pages).collect()),
            watched: AtomicU8::new(0),
            host_shape: OnceLock::new(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(never), AtomicU64::new(0)],
            unsized_asks: AtomicU64::default(),
            asked_frame: AtomicU64::new(never),
            last_whole_frame: AtomicU64::new(never),
            finals: Default::default(),
            open_writes,
            flights,
            before,
            window: windowed,
            bar_mapped,
            gpu_only,
            pool_placed,
            wc_taken,
            pieces_slots,
            heap_fed,
            card,
            grid,
            bar_pointer,
            buffer_object,
            copyback,
            slab_place,
            clwb: None,
        }
    }

    /// A copy over `buffer`, a buffer of the card's memory no CPU maps that
    /// holds `len` title bytes at `start` by itself: never asked of the
    /// write watch and marked as the layer's to hold.
    fn card_only(buffer: ID3D12Resource, start: u64, len: u64) -> Shadow {
        // SAFETY: the buffer was just made and is alive.
        let seen_at = unsafe { buffer.GetGPUVirtualAddress() };
        let mut made = Shadow::new(buffer, std::ptr::null_mut(), seen_at, start, len);
        *made.watched.get_mut() = NOT_WATCHED;
        made.gpu_only = true;
        made
    }

    /// The copy object over a pieces buffer (`crate::pieces`) covering
    /// `bytes` from `first`, which lies on a line. Treated as memory the GPU
    /// owns, with no page book of its own and not among the live copies.
    pub(crate) fn pieces(buffer: ID3D12Resource, first: u64, bytes: u64) -> Shadow {
        let mut over_pieces = Shadow::card_only(buffer, first, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        over_pieces.len = bytes;
        over_pieces.pieces_slots = true;
        over_pieces
    }

    /// The copy of `[start, start + len)` of memory the GPU owns
    /// (`crate::regions::owned`): a buffer of the card's memory, whole lines,
    /// that no CPU maps, so that binding, viewing and keeping work as for
    /// any copy while refreshes, write declarations and merges do nothing.
    ///
    /// Where it comes from, first that works: the alias pool's heap, so the
    /// copies of one pool overlap in memory as the console's buffers do (not
    /// zeroed then; windows never go there); a slab shared with other such
    /// copies (`crate::ownedslab`); a committed buffer of its own.
    pub(super) fn owned_copy(start: u64, len: u64, window: bool) -> Option<Shadow> {
        let bytes = len.next_multiple_of(LINE);
        let (buffer, pool_placed, place) = Self::in_pool_heap(start, bytes, window)
            .map(|pooled| (pooled, true, None))
            .or_else(|| Self::in_slab(bytes).map(|(slabbed, place)| (slabbed, false, Some(place))))
            .or_else(|| Some((host()?.title_buffer_of_ours(bytes, None)?, false, None)))?;
        let label = || format!("title memory {start:#x}+{len:#x}, the GPU's");
        crate::host::name(&buffer, label);
        let mut gpu_owned = Shadow::card_only(buffer, start, len);
        gpu_owned.window = window;
        gpu_owned.pool_placed = pool_placed;
        gpu_owned.slab_place = place;
        gpu_owned.wc_taken = !window && crate::regions::in_taken(start as usize, len as usize);
        for (slot, by) in OWNED_LIVE.iter().zip([1, bytes, u64::from(window)]) {
            tally(slot, by);
        }
        if gpu_owned.wc_taken {
            TAKEN_LIVE
                .iter()
                .zip([1, bytes])
                .for_each(|(slot, by)| tally(slot, by));
            gpu_owned.copyback = crate::copyback::readbacks::of(start as usize, len as usize);
        }
        let note = "host copy: of memory the GPU owns, made in the card's memory";
        tracing::trace!(start = format_args!("{start:#x}"), len, window, "{note}");
        Some(gpu_owned)
    }

    /// A buffer of `bytes` placed in the alias pool's heap over title
    /// address `start`, if the pool has one there and the host takes it.
    fn in_pool_heap(start: u64, bytes: u64, window: bool) -> Option<ID3D12Resource> {
        if window {
            return None;
        }
        let (heap, at) = crate::poolheap::buffer(start as usize, bytes)?;
        let placed = host()?.title_buffer_of_ours(bytes, Some((&heap, at)));
        let held = placed.filter(|buffer| crate::poolheap::hold(buffer, &heap));
        held.is_none()
            .then(crate::poolheap::count_placement_failure);
        held
    }

    /// A buffer of `bytes` placed in a shared slab, with its place there.
    fn in_slab(bytes: u64) -> Option<(ID3D12Resource, Placed)> {
        let (heap, at, place) = crate::ownedslab::place(bytes)?;
        let placed = host()?.title_buffer_of_ours(bytes, Some((&heap, at)))?;
        crate::poolheap::hold(&placed, &heap).then_some((placed, place))
    }

    /// The title's graphics heap held in the card's memory
    /// (`crate::heapfeed`): a zeroed buffer of the heap's size in whole lines
    /// over a host heap of its own, so that [`Shadow::on_element`] can place
    /// more buffers in it. Shaped as a card-only copy, so nothing refreshes,
    /// guards, compares or sends it back; the feed brings title bytes up.
    /// Where the host can, the heap is `GPU_UPLOAD` memory and the CPU gets a
    /// write-only pointer to it (not in diagnostics runs that check the
    /// feed). Not counted with the GPU's own copies.
    pub(super) fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        let bytes = len.next_multiple_of(LINE);
        let maker = host()?;
        #[cfg(feature = "diagnostics")]
        let bar_allowed = !crate::heapfeed::checking_feed();
        #[cfg(not(feature = "diagnostics"))]
        let bar_allowed = true;
        let over_bar = if bar_allowed {
            maker.uav_bar_buffer_in_heap(HostPool::FedHeap, bytes)
        } else {
            None
        };
        let (buffer, heap, bar_write) = match over_bar {
            Some(bar) => (bar.buffer, bar.heap, Some(bar.write_ptr)),
            None => {
                let (plain, its_heap) = maker.uav_buffer_in_heap(HostPool::FedHeap, bytes)?;
                (plain, its_heap, None)
            }
        };
        let label =
            || format!("the title's graphics heap {start:#x}+{len:#x}, fed in the card's memory");
        crate::host::name(&buffer, label);
        let mut heap_copy = Shadow::card_only(buffer, start, len);
        heap_copy.heap_fed = true;
        heap_copy.bar_pointer = bar_write;
        heap_copy.grid = Some(Grid {
            host_heap: heap,
            span: bytes,
            placed_by_line: Mutex::default(),
        });
        Some(heap_copy)
    }

    /// The copy of buffer object `object` (`crate::bufobj`): a zeroed buffer
    /// of the card's memory in whole lines that no CPU maps, counted on its
    /// own rather than with the GPU's copies.
    pub(super) fn uploaded_copy(object: Arc<crate::bufobj::BufferObject>) -> Option<Shadow> {
        let (first, count) = (object.base as u64, object.bytes as u64);
        let bytes = count.next_multiple_of(LINE);
        let buffer = host()?.uav_buffer(HostPool::Copies, bytes)?;
        let label = || format!("buffer object {first:#x}+{count:#x}, uploaded");
        crate::host::name(&buffer, label);
        let mut object_copy = Shadow::card_only(buffer, first, count);
        object_copy.buffer_object = Some(object);
        UPLOADED_LIVE
            .iter()
            .zip([1, bytes])
            .for_each(|(slot, by)| tally(slot, by));
        Some(object_copy)
    }

    /// A buffer showing this copy's bytes in which title address `at` sits
    /// a whole number of `stride`s past the first byte: the buffer, `at`'s
    /// offset in it and its width. Only the fed heap has such buffers; every
    /// other copy answers `None`.
    ///
    /// The host starts a typed view a whole number of elements into its
    /// buffer, the console at any 4-byte address. For 12-byte elements (the
    /// entity boxes `CS_ShadowTileClassify` reads off a transient page on 16
    /// bytes) only one view in three lands on the copy's own grid. A buffer
    /// placed `k` lines further into the same heap shifts the grid by
    /// `k * 65536 mod stride` bytes, so one of the first `stride - 1` lines
    /// puts the view on a whole element.
    ///
    /// Those buffers take no memory: they alias the fed heap's buffer, and
    /// every byte reaches the card through that buffer (the feed's own
    /// submissions ahead of the lists, and shader writes). No aliasing
    /// barrier separates a write through the main buffer from a read
    /// through one of these in the same submission; the host is taken to
    /// read the bytes where they lie. A view that would need a line below
    /// the heap's first gets nothing and stays null, as do off-grid views of
    /// every other copy; off-grid unordered views are never made here
    /// (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(&self, at: u64, stride: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let grid = self.grid.as_ref().filter(|_| stride != 0)?;
        let into = at.checked_sub(self.start)?;
        // The grid repeats every `stride` lines; line 0 is the copy's own
        // buffer and is never asked for here.
        let shift = (1..stride)
            .take_while(|&k| k * LINE <= into)
            .find(|&k| (into - k * LINE).is_multiple_of(stride))?;
        let from = shift * LINE;
        let width = grid.span.checked_sub(from).filter(|&left| left > 0)?;
        let mut placed = grid
            .placed_by_line
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((_, known)) = placed.iter().find(|(line, _)| *line == shift) {
            return Some((known.clone(), into - from, width));
        }
        let fresh = host()?.uav_buffer_from(&grid.host_heap, from, width)?;
        let label = || {
            format!(
                "the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element"
            )
        };
        crate::host::name(&fresh, label);
        let (width_mb, heap_mb, element) = (width >> 20, grid.span >> 20, stride);
        tracing::debug!(
            "fed heap typed-view buffer: {} MB placed at offset {from:#x} in a {} MB host heap, aligned \
             to its grid of {element}-byte elements",
            width_mb,
            heap_mb
        );
        placed.push((shift, fresh.clone()));
        super::bump_barrier_epoch();
        Some((fresh, into - from, width))
    }

    /// Appends `self.buffer` plus every placed typed-view alias buffer in
    /// `self.grid` (for the fed graphics heap) to `out`, deduplicated by COM
    /// pointer identity. Returns `false` (fail-closed) if the total exceeds
    /// `max_resources`.
    pub(crate) fn collect_barrier_resources(
        &self,
        out: &mut super::table::ResolvedBuffers,
        max_resources: usize,
    ) -> bool {
        if !out.push_unique(&self.buffer, max_resources) {
            return false;
        }
        if let Some(grid) = &self.grid {
            let placed = grid
                .placed_by_line
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (_, alias) in placed.iter() {
                if !out.push_unique(alias, max_resources) {
                    return false;
                }
            }
        }
        !out.is_empty()
    }
}
