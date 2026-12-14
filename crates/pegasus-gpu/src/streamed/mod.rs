//! The physical chunks of streamed resources. The loader writes a chunk
//! once; from the moment its resource is placed until the chunk is given
//! back, its bytes do not change. `crate::finals` keeps such ranges (class
//! [`FinalKind::StreamedChunk`]); this module turns the pager's calls into them.
//!
//! **The title's side.** The streaming thread places every streamed
//! resource through its store's place function, and all 31 of those end in
//! `xmem_pager_writeback_ranges_if_unaliased_q(map)` (0x1450F75C0), which
//! walks the map's physical chunks to write their cache lines back on the
//! console when the pager's two windows coincide. None of the place
//! functions writes a chunk, and no later writer of one was found in the
//! title. Chunks return to the pager through
//! `xmem_stream_free_single_chunk_q(address, size, is_physical)`
//! (0x144F8EB60). Two cases go another way, through
//! `xmem_resource_map_release_q` (0x144F8EA40), which walks the map: chunks
//! under 0x801 bytes, cut from the tiny slab (whose 4 KiB block only goes
//! back through the single-chunk function once it is empty), and maps that
//! carry a page count. A returned range may be handed out again at once,
//! even to owners that write it and are never placed, such as the request
//! pool's external allocations, whose tiny chunks share that slab.
//!
//! **Our side.** The front end detours all three (`pegasus_game::hooks`,
//! per build) and reports each placed physical chunk ([`placed`]) and each
//! returned one ([`released`]). A placed chunk becomes a final range with a
//! fresh generation. A placement over a final range takes its place (the
//! tiny slab giving a range to another resource); a return ends it; so does
//! a write of this layer's own (a buffer placed in a chunk keeps its file's
//! bind flags, so the GPU may write it). Pages of a placed chunk holding
//! nothing but loaded textures' bytes, which the card already has under the
//! textures' handles, are given back to the system ([`placed`]). Pieces of
//! buffers whose memory lies in a chunk are let go by the allocator when
//! that memory comes back to it (`crate::pager`, `crate::pieces`).
//!
//! **What address the GPU uses.** A buffer placed in a chunk is read at its
//! piece's address (`crate::pieces`), not inside the chunk. A map names a
//! chunk by where it sits in the pager's CPU window, window A. Other
//! conversions in the title move an address `x` with `A <= x < A + size`
//! to `x - A + B`, inside the GPU window, window B; they read the globals
//! `xmem_pager_cpu_window_A` at 0x149E1DAC0, `xmem_pager_window_size` at
//! 0x149E1DAC8 and `xmem_pager_gpu_window_B` at 0x149E1DAD0. Our arena is
//! published as both windows (`crate::pager`). Ranges are therefore kept at
//! the addresses the GPU is handed ([`PagerWindows::bound`]), which covers an
//! arena address reaching the card without a piece; host copies are keyed
//! by that same bound address.
//!
//! Diagnostics builds add frame lines ([`report`]). Setting
//! `PEGASUS_STREAMED_FINAL_CHECK=1` tests the title's promise, as
//! `crate::finals` describes.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::finals::EndReason;
use crate::finals::FinalKind;

/// The pager's two windows, as the title's globals read at one call.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct PagerWindows {
    /// Window A's start (`xmem_pager_cpu_window_A`).
    pub cpu_window: usize,
    /// Window B's start (`xmem_pager_gpu_window_B`).
    pub gpu_window: usize,
    /// How many bytes each window spans (`xmem_pager_window_size`).
    pub span: usize,
}

impl PagerWindows {
    /// The address the GPU is handed for title address `title`: carried
    /// from window A into window B as `gctx_set_root_srv` does, or left
    /// alone outside window A.
    pub(crate) fn bound(&self, title: usize) -> usize {
        match title.checked_sub(self.cpu_window) {
            Some(into) if into < self.span => into + self.gpu_window,
            _ => title,
        }
    }
}

/// The windows the front end last reported. Our own writes into window A
/// find their final ranges through them ([`alias`]).
struct Told {
    cpu: AtomicUsize,
    gpu: AtomicUsize,
    size: AtomicUsize,
}

static TOLD: Told = Told {
    cpu: AtomicUsize::new(0),
    gpu: AtomicUsize::new(0),
    size: AtomicUsize::new(0),
};

impl Told {
    /// The windows, once any were reported.
    fn get(&self) -> Option<PagerWindows> {
        let seen = PagerWindows {
            cpu_window: self.cpu.load(Relaxed),
            gpu_window: self.gpu.load(Relaxed),
            span: self.size.load(Relaxed),
        };
        (seen.span != 0).then_some(seen)
    }

    /// Keeps `now` if it differs from what is kept, logging the change.
    /// The size goes in last: it is what [`Told::get`] tests.
    fn keep(&self, now: PagerWindows) {
        let same = self.size.load(Relaxed) == now.span
            && self.cpu.load(Relaxed) == now.cpu_window
            && self.gpu.load(Relaxed) == now.gpu_window;
        if same {
            return;
        }
        self.cpu.store(now.cpu_window, Relaxed);
        self.gpu.store(now.gpu_window, Relaxed);
        self.size.store(now.span, Relaxed);
        tracing::debug!(
            cpu = format_args!("{:#x}", now.cpu_window),
            gpu = format_args!("{:#x}", now.gpu_window),
            size = format_args!("{:#x}", now.span),
            "streamed chunks: pager windows reported (chunk ranges are kept at their window-B addresses, which is \
             what the GPU is handed)"
        );
    }
}

/// For a title address inside window A, its window-B twin, where a write
/// of ours there meets a chunk's final range.
pub(crate) fn alias(title: usize) -> Option<usize> {
    let windows = TOLD.get()?;
    Some(windows.bound(title)).filter(|&twin| twin != title)
}

/// Diagnostics: placements reported, and returns reported.
#[cfg(feature = "diagnostics")]
mod heardof {
    use std::sync::atomic::AtomicU64;
    pub(super) static PLACEMENTS: AtomicU64 = AtomicU64::new(0);
    pub(super) static RETURNS: AtomicU64 = AtomicU64::new(0);
}

/// The title placed a resource whose physical chunks are `spans`
/// (window-A address as the map names it, byte count). Each becomes final
/// now, with a fresh generation, in place of any final range it overlaps;
/// an entry with no address or no bytes is passed over, as is one whose
/// end would overflow. Called from the front end's detour of
/// `xmem_pager_writeback_ranges_if_unaliased_q`, on the thread that ran the
/// place constructors.
///
/// **Pages of loaded textures.** The place's loaded textures were handed
/// out with their bytes, detiled into upload memory at that point
/// (`crate::mips::hand_out_loaded`), and noted for this thread. The 4 KiB
/// pages lying wholly inside this place's chunks that hold only those
/// bytes (`crate::mips::placed_pages`) are given back to the system with
/// the range kept committed ([`give_up`]). Nothing reads such a page after
/// the place: its bytes belong to textures whose views and objects are the
/// handles' (a view or object inside a resource's chunk is counted,
/// `crate::mips`); the write watch only counts writes; a final range is read
/// only by a host copy passing over it (and by the check, at such a copy);
/// a piece's system copy (`crate::pieces`) belongs to a buffer, and the
/// page holds no buffer bytes. If the range is handed out later, it is
/// written as usual.
pub fn placed(windows: PagerWindows, spans: &[(usize, usize)]) {
    let _zone = pegasus_tracy::zone_fine!("streamed: a placement's chunks");
    TOLD.keep(windows);
    #[cfg(feature = "diagnostics")]
    heardof::PLACEMENTS.fetch_add(1, Relaxed);
    let kept: Vec<(usize, usize)> = spans
        .iter()
        .filter(|&&(from, bytes)| from != 0 && bytes != 0)
        .copied()
        .collect();
    // Window-A addresses: where the title's memory lies.
    let loaded_pages = crate::mips::placed_pages(&kept);
    crate::mips::placed_arena_textures(&kept);
    for &(from, bytes) in &kept {
        let start = windows.bound(from);
        if let Some(stop) = start.checked_add(bytes) {
            crate::finals::make(FinalKind::StreamedChunk, start, stop, from, "a placement");
        }
    }
    give_up(&loaded_pages);
    crate::pieces::reclaim_placed(&kept);
}

/// How one run of pages went back to the system.
enum Returned {
    /// `DiscardVirtualMemory` took it: on Windows the pages leave the
    /// working set at once.
    Discarded,
    /// That was refused and `VirtualAlloc` with `MEM_RESET` took it.
    ResetTook,
    /// Both refused; the pages stay as they were.
    Untouched,
}

/// Gives the content of the run `[from, to)` (title memory, committed) back
/// to the system, the range staying committed. Under Wine both calls come
/// down to `madvise(MADV_DONTNEED)`: the memory is let go at once and a
/// later read finds zeros.
fn return_run(from: usize, to: usize) -> Returned {
    use windows_sys::Win32::System::Memory as memory;
    let bytes = to - from;
    // SAFETY: committed pages of a chunk the title has just placed, holding
    // only loaded textures' bytes, which the card has and which nothing
    // reads here again (see `placed`).
    if unsafe { memory::DiscardVirtualMemory(from as *mut _, bytes) } == 0 {
        return Returned::Discarded;
    }
    // SAFETY: as above; a reset ignores the protection given.
    let reset = unsafe {
        memory::VirtualAlloc(
            from as *const _,
            bytes,
            memory::MEM_RESET,
            memory::PAGE_NOACCESS,
        )
    };
    if reset.is_null() {
        Returned::Untouched
    } else {
        Returned::ResetTook
    }
}

/// Gives back the pages `runs` (sorted, apart), counting what each call
/// did (`crate::mips::given_up`).
fn give_up(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    let _zone = pegasus_tracy::zone!("streamed: loaded textures' pages returned");
    let mut bytes = [0u64; 3];
    for &(from, to) in runs {
        let how = return_run(from, to) as usize;
        bytes[how] += (to - from) as u64;
    }
    let [discarded, reset, kept] = bytes;
    crate::mips::given_up(discarded, reset, kept);
}

/// The title has written the vertices of a vertex-buffer editor copy whose
/// vertex buffer spans `bytes` bytes at `system` (0 when the owner has no
/// copy); they go up into the buffer's piece (`crate::pieces`). Called from
/// the front end's detours of the three fill functions, once each returns.
pub fn filled(windows: PagerWindows, system: usize, bytes: usize) {
    let _zone = pegasus_tracy::zone_fine!("streamed: a fill");
    if system == 0 || bytes == 0 {
        return;
    }
    TOLD.keep(windows);
    crate::pieces::filled(system, bytes);
}

/// Which of the title's paths a [`released`] came through.
#[derive(Debug, Clone, Copy)]
pub enum ChunkRelease {
    /// `xmem_stream_free_single_chunk_q` with a physical chunk.
    SingleChunk,
    /// A physical chunk of a map that `xmem_resource_map_release_q` lets go
    /// without that function.
    MapReturn,
}

/// The title returns the physical chunk at window-A address `from`,
/// `bytes` long, to the pager; whatever is final there stops being so.
/// Runs before the title's function does, so before the range can be
/// handed out again.
pub fn released(windows: PagerWindows, from: usize, bytes: usize, path: ChunkRelease) {
    let _zone = pegasus_tracy::zone_fine!("streamed: a return");
    let start = windows.bound(from);
    let span = bytes.max(1);
    // Textures the title placed there leave `crate::texevents` first,
    // while the windows kept are still the earlier ones.
    crate::texevents::released(start, span);
    TOLD.keep(windows);
    #[cfg(feature = "diagnostics")]
    heardof::RETURNS.fetch_add(1, Relaxed);
    let why = if let ChunkRelease::MapReturn = path {
        EndReason::MapReturned
    } else {
        EndReason::ChunkFreed
    };
    crate::finals::end(start, start.saturating_add(span), why);
}

/// The frame lines (diagnostics; called by `crate::finals::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames_spanned: f64) {
    use crate::finals::counts::{
        CHECK_BYTES, CHECKS, ENDED, EVER_CHANGED, EVER_COPIED_BACK, EVER_UNREADABLE, MADE,
        MADE_BYTES, READ_INSIDE, REMAPS, SKIP_BYTES, SKIPPED_WHOLE, SKIPS, UPLOAD_BYTES, UPLOADS,
        VIEWS_INSIDE, VIEWS_OUTSIDE, VIEWS_PARTLY, ever, now, take,
    };
    let tally = take(FinalKind::StreamedChunk);
    let placements = heardof::PLACEMENTS.swap(0, Relaxed);
    let returns = heardof::RETURNS.swap(0, Relaxed);
    let (live, live_bytes) = now(FinalKind::StreamedChunk);
    let rate = |n: u64| n as f64 / frames_spanned;
    let at = |slot: usize| rate(tally[slot]);
    let megabytes = |slot: usize| tally[slot] as f64 / 1e6 / frames_spanned;
    let since_start = |which: usize| ever(FinalKind::StreamedChunk, which);
    let ended = |why: EndReason| at(ENDED + why as usize);
    // The two lanes of a tally: buffer refreshes, then root views by size.
    let (buffers, views) = (0, 1);
    tracing::debug!(
        "  streamed chunks: {} ranges final now, {:.1} MB; per frame {:.1} placements reported, making {:.1} \
         ranges ({:.2} MB), and {:.1} returns; ranges ended per frame by a placement over them {:.1}, a return \
         {:.1}, a return inside a map (tiny chunks, whole maps going back) {:.1}, a copy-back of shader writes \
         {:.2}, another write of ours {:.2}; remaps by the runtime over final ranges {:.2} (they end nothing); \
         ranges ended by copy-backs since the start (final ranges the GPU wrote): {}",
        live,
        live_bytes as f64 / 1e6,
        rate(placements),
        at(MADE),
        megabytes(MADE_BYTES),
        rate(returns),
        ended(EndReason::Superseded),
        ended(EndReason::ChunkFreed),
        ended(EndReason::MapReturned),
        ended(EndReason::ShaderOutputBack),
        ended(EndReason::OurWrite),
        at(REMAPS),
        since_start(EVER_COPIED_BACK),
    );
    tracing::debug!(
        "  streamed chunks per frame, skipped as final (neither asked for nor copied): buffer refreshes {:.0} \
         pieces, {:.2} MB ({:.0} refreshes left with nothing to do), root views by size {:.0} pieces, {:.2} MB \
         ({:.0} whole); copied once: buffer refreshes {:.0} ({:.2} MB), root views by size {:.0} ({:.2} MB); root \
         views bound with a size: wholly inside one final range {:.0}, partly in final ranges {:.1}, in none {:.0}",
        at(SKIPS + buffers),
        megabytes(SKIP_BYTES + buffers),
        at(SKIPPED_WHOLE + buffers),
        at(SKIPS + views),
        megabytes(SKIP_BYTES + views),
        at(SKIPPED_WHOLE + views),
        at(UPLOADS + buffers),
        megabytes(UPLOAD_BYTES + buffers),
        at(UPLOADS + views),
        megabytes(UPLOAD_BYTES + views),
        at(VIEWS_INSIDE),
        at(VIEWS_PARTLY),
        at(VIEWS_OUTSIDE),
    );
    // Built only when the line is logged.
    let by_reader = || {
        use std::fmt::Write;
        let mut text = String::new();
        // The first three reader lanes, by `crate::finals::TitleReader`.
        const LANES: [&str; 3] = ["other readers", "buffer refreshes", "root views by size"];
        for (lane, who) in LANES.into_iter().enumerate() {
            let gap = if lane == 0 { "" } else { ", " };
            let _ = write!(text, "{gap}{who} {:.2} MB", megabytes(READ_INSIDE + lane));
        }
        text
    };
    tracing::debug!(
        "  streamed chunks per frame, title memory read inside final ranges: {}; once per generation {:.2} MB; \
         read by the check {:.2} MB",
        by_reader(),
        megabytes(READ_INSIDE + crate::finals::TitleReader::SingleCopy as usize),
        megabytes(READ_INSIDE + crate::finals::TitleReader::PromiseCheck as usize),
    );
    let checked = crate::finals::check::on(FinalKind::StreamedChunk);
    if checked {
        tracing::debug!(
            "  streamed chunks under check (PEGASUS_STREAMED_FINAL_CHECK), per frame: ranges hashed again {:.0} \
             ({:.1} MB read for hashing in all); since the start: ranges whose title bytes changed while final \
             {} (expected none), ranges unreadable at their first copy {} (not checked)",
            at(CHECKS),
            megabytes(CHECK_BYTES),
            since_start(EVER_CHANGED),
            since_start(EVER_UNREADABLE),
        );
    }
}

#[cfg(test)]
pub(crate) mod heard;
#[cfg(test)]
mod pins;
