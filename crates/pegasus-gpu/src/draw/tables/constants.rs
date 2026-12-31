//! Where a table's constant view, or a record carrying fed-heap bytes, is
//! read from by the translated shader (which loads constants raw through
//! `pegasus_shader::emit::SLOT_TABLES`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::askwhy::{self, Ask};
use crate::descriptor::host::HostHeap;
use crate::draw::{FindAnswers, Seeker};
use crate::host::{CARD_CONSTANTS as TALLY, HostList};
use crate::shadow::Shadow;

/// How many entries of a table starting at handle `table` (inside `heap`)
/// lie in the heap. Entry k sits at `table + 32k`, so it is inside exactly
/// while it is below the heap's end; worked out once per table so no entry
/// needs a division. Entries past this have no record.
pub(in crate::draw) fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    let bytes = heap.past_end().saturating_sub(table);
    u32::try_from(bytes.div_ceil(32)).unwrap_or(u32::MAX)
}

/// Where a draw reads a constant view's bytes.
pub(super) enum ConstSource {
    /// In the heap view (`HostHeap::heap_view`), this many 16-byte units in:
    /// the card reads the fed heap's bytes in place.
    HeapView(u32),
    /// At this byte of one of the host's buffers, 256-aligned with room for
    /// the view; the list makes a raw view of it at a slot of its own.
    Buffer(ID3D12Resource, u64),
    /// An ordered copy which is valid only at this bind.
    Snapshot(ID3D12Resource, u64),
}

impl ConstSource {
    pub(super) fn is_snapshot(&self) -> bool {
        matches!(self, Self::Snapshot(..))
    }
}

/// Only an ordered GPU copy depends on the current position in the stream.
/// Both immutable piece scratch and a live in-place view can be reused.
enum CardSource {
    InPlace(ID3D12Resource, u64),
    Piece(ID3D12Resource, u64),
    Snapshot(ID3D12Resource, u64),
}

impl CardSource {
    fn into_buffer(self) -> ConstSource {
        match self {
            Self::InPlace(buffer, offset) | Self::Piece(buffer, offset) => {
                ConstSource::Buffer(buffer, offset)
            }
            Self::Snapshot(buffer, offset) => ConstSource::Snapshot(buffer, offset),
        }
    }
}

/// For a constant view of `size` bytes at `address` that lies inside a
/// piece (`crate::pieces`) off a 256-byte boundary of its buffer: the
/// piece's system copy is final while the piece lives, so unless a program
/// was declared to write it, its bytes are read into the list's scratch
/// memory now and the view reads them there. None when a program writes
/// the piece or there is no scratch memory; the card copy is used then.
fn from_piece(list: &HostList, address: u64, size: u32) -> Option<CardSource> {
    let bytes_n = u64::from(size);
    let Some(source) =
        crate::pieces::readable_unwritten(address, bytes_n, crate::pieces::PieceReader::Constants)
    else {
        TALLY[10].fetch_add(1, Relaxed);
        return None;
    };
    let Some((buffer, offset, _, dest)) = list.scratch_view(bytes_n) else {
        TALLY[11].fetch_add(1, Relaxed);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, held until its reset.
    let dest = unsafe { std::slice::from_raw_parts_mut(dest, size as usize) };
    crate::host::read_title(source as *const u8, dest)
        .then(|| CardSource::Piece(buffer.to_owned(), offset))
}

/// The card copy `copy` of a constant view of `size` bytes at `address`,
/// given its refresh: read where it lies when that is 256-aligned with the
/// room the view needs (as the console reads it, ordered by the title's
/// barriers); else, inside a piece no program writes, its system copy
/// read now ([`from_piece`]); else copied on the card into the list's
/// constants. `tally` picks the counters of the path that found the copy.
fn from_card(
    list: &HostList,
    copy: &Arc<Shadow>,
    address: u64,
    size: u32,
    tally: usize,
) -> Option<CardSource> {
    let bytes_n = u64::from(size);
    copy.refresh(
        list,
        address,
        bytes_n,
        Ask::sized(askwhy::Who::TableCbv, bytes_n),
    );
    let room = bytes_n.next_multiple_of(256);
    let why = if !copy.gpu(address).is_multiple_of(256) {
        let title_aligned = address.is_multiple_of(256);
        if title_aligned {
            TALLY[7].fetch_add(1, Relaxed);
        }
        if copy.pieces_buffer() {
            TALLY[8].fetch_add(1, Relaxed);
            if let Some(source) = from_piece(list, address, size) {
                TALLY[9].fetch_add(1, Relaxed);
                return Some(source);
            }
        }
        TALLY[tally + 1].fetch_add(1, Relaxed);
        "its copy starts off a 256-byte boundary of the card buffer"
    } else if copy.room(address) < room {
        TALLY[tally + 2].fetch_add(1, Relaxed);
        "the card buffer ends before the view's room"
    } else if let Some(offset) = copy.offset_in(address).filter(|at| at.is_multiple_of(256)) {
        TALLY[tally].fetch_add(1, Relaxed);
        return Some(CardSource::InPlace(copy.buffer.clone(), offset));
    } else {
        "its offset in the card buffer is off 256 bytes"
    };
    name_first_copies(copy, address, size, why);
    let (buffer, at) = list.card_constant_slot(copy, address, bytes_n)?;
    Some(CardSource::Snapshot(buffer, at))
}

/// Logs the first card copies made in each 64 KiB of title memory (32 at
/// most): what the title keeps there tells what would let the view be read
/// in place.
fn name_first_copies(copy: &Shadow, address: u64, size: u32, why: &str) {
    static PAGES_NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let (start, span) = copy.span();
    let page = address >> 16;
    let mut pages = PAGES_NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if pages.len() >= 32 || pages.contains(&page) {
        return;
    }
    pages.push(page);
    let offset_in_copy = address - start;
    tracing::debug!(
        "constant view: copied on the card ({why}): title {address:#x}, {size} bytes, {offset_in_copy:#x} bytes into \
         the copy of {start:#x}+{span:#x}"
    );
}

/// Where a table's constant view of `size` bytes at `address` is read from
/// in a draw of `list`, in order of preference:
/// 1. the fed heap (`crate::heapfeed`) through the heap view of `host`, or
///    its card buffer in place;
/// 2. the card copy, for memory only flights' shaders write;
/// 3. the card copy, for memory the GPU owns or inside a piece;
/// 4. the list's scratch memory, filled from title memory at submission.
///
/// None if the required scratch or GPU destination is unavailable.
pub(super) fn table_constants(
    list: &HostList,
    host: &HostHeap,
    memo: &mut FindAnswers,
    in_place: &mut u64,
    address: u64,
    size: u32,
) -> Option<ConstSource> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat as ds;
    let bytes_n = u64::from(size);
    let (from, to) = (address as usize, address as usize + size as usize);
    // The fed heap's bytes are complete before the list is closed, and its
    // submission waits for their copies; asking for a refresh moves no bytes
    // and stands as the list's read of that memory.
    if let Some(fed) = crate::heapfeed::copy_holding(address, bytes_n).filter(|c| c.fed()) {
        if let Some(sixteens) = host.heap_view(address, size) {
            fed.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            *in_place += 1;
            #[cfg(feature = "diagnostics")]
            ds::add(
                ds::CONSTANTS_OFF_256,
                u64::from(!address.is_multiple_of(256)),
            );
            return Some(ConstSource::HeapView(sixteens));
        }
        // Without a heap view, prefer the card buffer in place when aligned.
        if fed.room(address) >= bytes_n.next_multiple_of(256)
            && let Some(offset) = fed.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            fed.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            return Some(ConstSource::Buffer(fed.buffer.clone(), offset));
        }
        #[cfg(feature = "diagnostics")]
        ds::add(ds::CONSTANTS_NOT_VIEWED, 1);
        // Promotion can fall back here. GPU-written fed bytes still require
        // an ordered copy when neither in-place path fits.
        if crate::heapfeed::touches_card_only(from, to)
            || (crate::host::sending_ahead() && crate::host::flights_write(from, to))
        {
            return from_card(list, fed, address, size, 3).map(CardSource::into_buffer);
        }
    }
    if crate::host::sending_ahead()
        && crate::host::flights_write(from, to)
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && !copy.writes_stay()
        && crate::host::flights_write_only(copy, from, to)
    {
        return from_card(list, copy, address, size, 0).map(CardSource::into_buffer);
    }
    if (crate::regions::owned(from, size as usize) || crate::pieces::holds(address, bytes_n))
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && copy.owned()
    {
        return from_card(list, copy, address, size, 3).map(CardSource::into_buffer);
    }
    if crate::regions::touches_owned(from, size as usize) {
        crate::regions::refused(crate::regions::FellBack::Constants, from, size as usize);
    }
    let (buffer, offset, _, fill_at) = list.scratch_view(bytes_n)?;
    let (title_bytes, span) = (address as *const u8, size as usize);
    list.defer_fill(
        fill_at,
        title_bytes,
        span,
        crate::host::StepSource::TableFill,
    );
    #[cfg(feature = "diagnostics")]
    ds::add(ds::CONSTANTS_FILLED, 1);
    Some(ConstSource::Buffer(buffer.to_owned(), offset))
}

/// Lazily initializes the process-wide 64 KiB read-only zeroed CBV buffer.
fn zero_cbv_backing() -> Option<&'static (ID3D12Resource, u64)> {
    use std::sync::OnceLock;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

    static ZERO_CBV: OnceLock<Option<(ID3D12Resource, u64)>> = OnceLock::new();
    ZERO_CBV
        .get_or_init(|| {
            let host = crate::host::host()?;
            let size = u64::from(pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES);
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid 64 KiB upload buffer creation on the live host device.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &mut out,
                    )
                    .ok()?;
            }
            let buf = out?;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let empty_read = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: upload heap buffer of `size` bytes is CPU-mappable and zero-initialized here.
            unsafe {
                buf.Map(0, Some(&empty_read), Some(&mut ptr)).ok()?;
                std::ptr::write_bytes(ptr.cast::<u8>(), 0, size as usize);
                buf.Unmap(0, None);
            }
            // SAFETY: live D3D12 buffer resource.
            let va = unsafe { buf.GetGPUVirtualAddress() };
            if va == 0 || !va.is_multiple_of(256) {
                return None;
            }
            Some((buf, va))
        })
        .as_ref()
}

/// Returns `(gpu_va, size_bytes)` for the process-lifetime 64 KiB zeroed CBV
/// buffer without COM `AddRef`/`Release` (safe because the static lives forever).
#[inline]
pub(in crate::draw) fn promoted_zero_cbv_va(min_bytes: u32) -> Option<(u64, u32)> {
    let (_, gpu_va) = zero_cbv_backing()?;
    let size_bytes = min_bytes
        .max(256)
        .next_multiple_of(256)
        .min(pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES);
    Some((*gpu_va, size_bytes))
}

/// Returns a lazily allocated 64 KiB read-only zeroed host CBV buffer for
/// promoted `space2` constant buffer slots left null/unbound by the title on
/// conditional shader branches (never binds VA 0, preserves exact zero reads).
fn promoted_zero_cbv(min_bytes: u32) -> Option<(ID3D12Resource, u64, u32)> {
    let (res, gpu_va) = zero_cbv_backing()?;
    let size_bytes = min_bytes
        .max(256)
        .next_multiple_of(256)
        .min(pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES);
    Some((res.clone(), *gpu_va, size_bytes))
}

/// Outcome of resolving a Compiler 3.0 promoted `space2` CBV source buffer.
pub(in crate::draw) enum PromotedCbvFetch {
    /// Ready CBV/RawCbvSrv source `(resource, gpu_va, size_bytes)` requiring `KeptAlive`.
    Ready(ID3D12Resource, u64, u32),
    /// Ordered GPU copy, valid only for the bind that issued it.
    Snapshot(ID3D12Resource, u64, u32),
    /// Backing already held through the recording and all its submissions (global,
    /// pinned constant epoch or list scratch). Only cache this VA within this list.
    ReadyStatic(u64, u32),
    /// Requires a GPU-side `card_constants` copy/barrier, which is disallowed mid-`MegaIndirect`
    /// capture so pending buffered draws flush first in exact program order.
    DeferredCardCopy,
    /// Cannot satisfy promoted CBV invariants; fall back to baseline pipeline.
    Unavailable,
}

impl PromotedCbvFetch {
    fn aligned<const ALIGN: u64>(buffer: ID3D12Resource, offset: u64, size: u32) -> Self {
        // SAFETY: live D3D12 buffer resource.
        let base_va = unsafe { buffer.GetGPUVirtualAddress() };
        let Some(va) = base_va.checked_add(offset) else {
            return Self::Unavailable;
        };
        if va == 0 || !va.is_multiple_of(ALIGN) {
            return Self::Unavailable;
        }
        Self::Ready(buffer, va, size)
    }

    fn from_card(source: Option<CardSource>, size: u32, raw: bool) -> Self {
        let (buffer, offset, snapshot, counter) = match source {
            Some(CardSource::InPlace(b, at)) => (b, at, false, &S2_RAW_SRV_SHADOW_ZERO_COPY),
            Some(CardSource::Piece(b, at)) => (b, at, false, &S2_RAW_SRV_SCRATCH),
            Some(CardSource::Snapshot(b, at)) => (b, at, true, &S2_RAW_SRV_CARD_COPY),
            // A failed GPU copy cannot be recovered by reading stale title memory.
            None => return Self::Unavailable,
        };
        let fetch = if raw {
            counter.fetch_add(1, Relaxed);
            Self::aligned::<4>(buffer, offset, size)
        } else {
            Self::aligned::<256>(buffer, offset, size)
        };
        if snapshot {
            fetch.into_snapshot()
        } else {
            fetch
        }
    }

    pub(in crate::draw) fn into_snapshot(self) -> Self {
        match self {
            Self::Ready(res, va, size) => Self::Snapshot(res, va, size),
            other => other,
        }
    }
}

/// Resolution decision for a `space2` promoted CBV whose range lies inside `heapfeed`.
///
/// Ranges covered by `heapfeed` MUST NEVER fall through to deferred CPU `list.defer_fill`
/// (which corrupts GPU-written `cards_own` ranges and races recycled transient pages).
/// Instead:
/// - 256B-aligned ranges with `size >= min_bytes` bind zero-copy (`ReadyStatic`).
/// - CPU-authored (`!cards_own`) misaligned or short ranges snapshot live title bytes
///   synchronously at draw-recording time into zero-padded 256B scratch (`ImmediateCpuScratch`).
/// - GPU-written (`cards_own`) misaligned ranges with `size >= min_bytes` copy on the GPU
///   in command-list order (`CardCopy`), respecting `allow_card_copy`.
/// - GPU-written (`cards_own`) short ranges (`size < min_bytes`) or oversized views fall
///   back cleanly to baseline (`Unavailable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeapfeedCbvDecision {
    /// Zero-copy `'static` GPU VA bind directly inside the fed heap.
    ReadyStatic { gpu_va: u64, size_bytes: u32 },
    /// Synchronous draw-time CPU snapshot into zero-padded 256B-aligned list scratch
    /// (safe for `!cards_own` material/transient CBs; immune to `defer_fill` recycle races).
    ImmediateCpuScratch { padded_bytes: u32 },
    /// GPU-side `CopyBufferRegion` into a 256B-aligned card constant slot (safe for
    /// GPU-written `cards_own` ranges in command-list order).
    CardCopy { size_bytes: u32 },
    /// Cannot satisfy promoted CBV invariants; fall back cleanly to baseline `t252`.
    Unavailable,
}

#[inline]
fn classify_heapfeed_cbv(
    size: u32,
    min_bytes: u32,
    gpu_va: u64,
    room: u64,
    is_cards_own: impl FnOnce() -> bool,
) -> HeapfeedCbvDecision {
    let required = size.max(min_bytes);
    if required == 0 || required > pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES {
        return HeapfeedCbvDecision::Unavailable;
    }
    let padded = required.next_multiple_of(256);
    if size >= min_bytes && gpu_va != 0 && gpu_va.is_multiple_of(256) && room >= padded as u64 {
        return HeapfeedCbvDecision::ReadyStatic {
            gpu_va,
            size_bytes: padded,
        };
    }
    // Ownership only decides between CPU scratch, an ordered copy and fallback.
    if !is_cards_own() {
        return HeapfeedCbvDecision::ImmediateCpuScratch {
            padded_bytes: padded,
        };
    }
    if size >= min_bytes && room >= size as u64 {
        HeapfeedCbvDecision::CardCopy { size_bytes: padded }
    } else {
        HeapfeedCbvDecision::Unavailable
    }
}

/// The cached address already includes the offset. Reject a missing base,
/// wrapping addition or a misaligned view before publishing the root address.
#[inline]
fn valid_scratch_va<const ALIGN: u64>(offset: u64, va: u64) -> bool {
    va > offset && va.is_multiple_of(ALIGN) && offset.is_multiple_of(ALIGN)
}

/// Scratch and oversized uploads are held through all submissions of this
/// recording, just like the pinned ring. Do not take another COM reference.
#[inline]
fn promoted_scratch<const ALIGN: u64>(list: &HostList, padded: u32) -> Option<(u64, *mut u8)> {
    let (_, offset, va, cpu) = if ALIGN == 16 {
        list.scratch_raw_view(u64::from(padded))?
    } else {
        list.scratch_view(u64::from(padded))?
    };
    valid_scratch_va::<ALIGN>(offset, va).then_some((va, cpu))
}

/// SAFETY: `fill_at` must hold `padded >= size` exclusive writable bytes for this recording.
#[inline]
unsafe fn defer_padded(list: &HostList, fill_at: *mut u8, address: u64, size: u32, padded: u32) {
    if padded > size {
        // SAFETY: the tail lies entirely within this allocation.
        unsafe { std::ptr::write_bytes(fill_at.add(size as usize), 0, (padded - size) as usize) };
    }
    list.defer_fill(
        fill_at,
        address as *const u8,
        size as usize,
        crate::host::StepSource::TableFill,
    );
}

/// CPU-authored, non-heapfeed views keep submission-time fill ordering on both paths.
#[inline]
fn deferred_constants<const ALIGN: u64>(
    list: &HostList,
    address: u64,
    size: u32,
    padded: u32,
) -> PromotedCbvFetch {
    let (va, cpu) = if let Some(slice) =
        crate::native_book::const_heap::alloc_for_list(list, padded as usize, ALIGN as usize)
    {
        (slice.gpu_va, slice.cpu_ptr)
    } else if let Some(scratch) = promoted_scratch::<ALIGN>(list, padded) {
        scratch
    } else {
        return PromotedCbvFetch::Unavailable;
    };
    // SAFETY: both allocations reserve padded bytes exclusively until list reset.
    unsafe { defer_padded(list, cpu, address, size, padded) };
    if ALIGN == 16 {
        S2_RAW_SRV_SCRATCH.fetch_add(1, Relaxed);
    }
    PromotedCbvFetch::ReadyStatic(va, padded)
}

/// Live heapfeed bytes must be read synchronously, even on a spill.
#[inline]
fn immediate_constants<const ALIGN: u64>(
    list: &HostList,
    address: u64,
    size: u32,
    padded: u32,
) -> PromotedCbvFetch {
    let va = if let Some((va, _)) = crate::native_book::const_heap::stage_copy_zero_padded_for_list(
        list,
        address,
        size,
        padded,
        ALIGN as usize,
    ) {
        va
    } else if let Some((va, cpu)) = promoted_scratch::<ALIGN>(list, padded) {
        // SAFETY: this scratch reservation owns the whole padded range.
        let dest = unsafe { std::slice::from_raw_parts_mut(cpu, padded as usize) };
        let (payload, tail) = dest.split_at_mut(size as usize);
        if !crate::host::read_title(address as *const u8, payload) {
            return PromotedCbvFetch::Unavailable;
        }
        tail.fill(0);
        va
    } else {
        return PromotedCbvFetch::Unavailable;
    };
    if ALIGN == 16 {
        S2_RAW_SRV_SCRATCH.fetch_add(1, Relaxed);
    }
    PromotedCbvFetch::ReadyStatic(va, padded)
}

/// Resolves a promoted `space2` constant buffer view `(address, size)` into a
/// live `(resource, gpu_va, size_bytes)` triple satisfying D3D12's 256-byte
/// alignment, `<= 65536` size, and backing-room invariants.
///
/// Null/empty views bind [`promoted_zero_cbv`]. Ranges inside `heapfeed` are
/// checked FIRST and handled without ever using deferred `list.defer_fill`:
/// aligned `size >= min_bytes` views bind zero-copy (`ReadyStatic`), CPU-authored
/// (`!cards_own`) misaligned/short views snapshot synchronously at record time into
/// zero-padded 256B scratch, and GPU-written (`cards_own`) misaligned views copy on
/// the GPU via `card_constant_slot`. Non-`heapfeed` short CPU-authored views
/// (`0 < size < min_bytes`) stage into 256B-aligned list scratch with zero-padded
/// tails so unrelated memory is never exposed. When `allow_card_copy` is `false`
/// and a GPU-side `card_constants` copy/barrier is needed, returns
/// [`PromotedCbvFetch::DeferredCardCopy`] without mutating `list`.
pub(in crate::draw) fn promoted_cbv_source(
    list: &HostList,
    memo: &mut FindAnswers,
    address: u64,
    size: u32,
    min_bytes: u32,
    allow_card_copy: bool,
) -> PromotedCbvFetch {
    if address == 0 || size == 0 {
        return match promoted_zero_cbv(min_bytes) {
            Some((res, va, sz)) => PromotedCbvFetch::Ready(res, va, sz),
            None => PromotedCbvFetch::Unavailable,
        };
    }
    if size > pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES
        || min_bytes > pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES
    {
        return PromotedCbvFetch::Unavailable;
    }
    let aligned_va = PromotedCbvFetch::aligned::<256>;

    let bytes_n = u64::from(size);
    let (from, to) = (address as usize, address as usize + size as usize);

    // 1. Fed graphics heap MUST be checked before both the `size < min_bytes` scratch path
    //    and Step 4 (`defer_fill`): ranges inside `heapfeed` must NEVER fall through to
    //    deferred CPU `list.defer_fill` (which corrupts GPU-written `cards_own` ranges and
    //    races recycled transient pages).
    if let Some(fed) = crate::heapfeed::copy_holding(address, bytes_n).filter(|c| c.fed()) {
        return match classify_heapfeed_cbv(
            size,
            min_bytes,
            fed.gpu(address),
            fed.room(address),
            || {
                crate::heapfeed::touches_card_only(from, to)
                    || (crate::host::sending_ahead() && crate::host::flights_write(from, to))
            },
        ) {
            HeapfeedCbvDecision::ReadyStatic { gpu_va, size_bytes } => {
                fed.refresh(
                    list,
                    address,
                    bytes_n,
                    Ask::sized(askwhy::Who::TableCbv, bytes_n),
                );
                PromotedCbvFetch::ReadyStatic(gpu_va, size_bytes)
            }
            HeapfeedCbvDecision::ImmediateCpuScratch { padded_bytes } => {
                immediate_constants::<256>(list, address, size, padded_bytes)
            }
            HeapfeedCbvDecision::CardCopy { size_bytes } => {
                if !allow_card_copy {
                    return PromotedCbvFetch::DeferredCardCopy;
                }
                fed.refresh(
                    list,
                    address,
                    bytes_n,
                    Ask::sized(askwhy::Who::TableCbv, bytes_n),
                );
                match list.card_constant_slot(fed, address, bytes_n) {
                    Some((buffer, offset)) => {
                        aligned_va(buffer, offset, size_bytes).into_snapshot()
                    }
                    None => PromotedCbvFetch::Unavailable,
                }
            }
            HeapfeedCbvDecision::Unavailable => PromotedCbvFetch::Unavailable,
        };
    }

    // Short non-heapfeed view (`size < min_bytes`): zero-pad `[size..padded]` in 256B-aligned
    // scratch whenever the source is CPU-readable (not GPU-written). Uses `list.defer_fill`
    // so `pieces::readable`, `Step::TitleCopy` ordering, `fillclose`, and flight-write
    // hazards match `list.scratch_view` semantics with zero COM AddRef/Release churn.
    if size < min_bytes {
        let gpu_written = (crate::host::sending_ahead() && crate::host::flights_write(from, to))
            || crate::regions::owned(from, size as usize);
        if gpu_written {
            return PromotedCbvFetch::Unavailable;
        }
        return deferred_constants::<256>(list, address, size, min_bytes.next_multiple_of(256));
    }

    let size_bytes = size.next_multiple_of(256);
    if size_bytes == 0 || size_bytes > pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES {
        return PromotedCbvFetch::Unavailable;
    }

    // 2. Flights-written GPU memory via card copy.
    if crate::host::sending_ahead()
        && crate::host::flights_write(from, to)
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && !copy.writes_stay()
        && crate::host::flights_write_only(copy, from, to)
    {
        if !allow_card_copy {
            return PromotedCbvFetch::DeferredCardCopy;
        }
        return PromotedCbvFetch::from_card(
            from_card(list, copy, address, size, 0),
            size_bytes,
            false,
        );
    }

    // 3. GPU-owned region or piece via card copy.
    if (crate::regions::owned(from, size as usize) || crate::pieces::holds(address, bytes_n))
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && copy.owned()
    {
        if !allow_card_copy {
            return PromotedCbvFetch::DeferredCardCopy;
        }
        return PromotedCbvFetch::from_card(
            from_card(list, copy, address, size, 3),
            size_bytes,
            false,
        );
    }

    if crate::regions::touches_owned(from, size as usize) {
        crate::regions::refused(crate::regions::FellBack::Constants, from, size as usize);
    }

    deferred_constants::<256>(list, address, size, size_bytes)
}

/// Direct Iron (`PromotedKind::RawCbvSrv`) zero-copy/scratch/fallback telemetry counters.
static S2_RAW_SRV_ZERO_COPY: AtomicU64 = AtomicU64::new(0);
static S2_RAW_SRV_SHADOW_ZERO_COPY: AtomicU64 = AtomicU64::new(0);
static S2_RAW_SRV_CACHE_HIT: AtomicU64 = AtomicU64::new(0);
static S2_RAW_SRV_SCRATCH: AtomicU64 = AtomicU64::new(0);
static S2_RAW_SRV_CARD_COPY: AtomicU64 = AtomicU64::new(0);
static S2_RAW_SRV_ZERO_NULL: AtomicU64 = AtomicU64::new(0);
static S2_RAW_SRV_FALLBACK: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(in crate::draw) fn note_raw_srv_cache_hit() {
    S2_RAW_SRV_CACHE_HIT.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::draw) fn note_raw_srv_zero_null() {
    S2_RAW_SRV_ZERO_NULL.fetch_add(1, Relaxed);
}

#[inline]
pub(in crate::draw) fn note_raw_srv_fallback() {
    S2_RAW_SRV_FALLBACK.fetch_add(1, Relaxed);
}

/// Coined telemetry identity for the PegasusVI promoted root-binding engine (`DirectIron`).
pub(crate) const IRON_BIND_IDENTITY: &str = "IronBind";

/// Periodic Direct Iron (`space2` graphics `RawCbvSrv`) telemetry line.
pub(crate) fn report_space2_raw_srv_line(frames: f64) {
    crate::pipeline::host::report_promotion_counts();
    let zc_fed = S2_RAW_SRV_ZERO_COPY.swap(0, Relaxed);
    let zc_sh = S2_RAW_SRV_SHADOW_ZERO_COPY.swap(0, Relaxed);
    let cache = S2_RAW_SRV_CACHE_HIT.swap(0, Relaxed);
    let scratch = S2_RAW_SRV_SCRATCH.swap(0, Relaxed);
    let card = S2_RAW_SRV_CARD_COPY.swap(0, Relaxed);
    let null = S2_RAW_SRV_ZERO_NULL.swap(0, Relaxed);
    let fb = S2_RAW_SRV_FALLBACK.swap(0, Relaxed);
    let total = zc_fed + zc_sh + cache + scratch + card + null + fb;
    if total == 0 {
        return;
    }
    let zero_copy_total = zc_fed + zc_sh + cache + null;
    let zc_pct = 100.0 * (zero_copy_total as f64) / (total as f64);
    tracing::info!(
        subsystem = IRON_BIND_IDENTITY,
        "IronBind space2 direct-iron raw_cbv_srv: total={:.1}/f, zero_copy={:.1}% [fed={:.1}/f shadow={:.1}/f cache={:.1}/f null={:.1}/f], scratch={:.1}/f, card_copy={:.1}/f, fallback={:.1}/f",
        total as f64 / frames,
        zc_pct,
        zc_fed as f64 / frames,
        zc_sh as f64 / frames,
        cache as f64 / frames,
        null as f64 / frames,
        scratch as f64 / frames,
        card as f64 / frames,
        fb as f64 / frames,
    );
}

/// Resolves a Direct Iron graphics promoted `space2` Root `ByteAddressBuffer` SRV
/// `(address, size)` into a live `(resource, gpu_va, size_bytes)` triple requiring only
/// 4-byte GPU VA alignment (`SetGraphicsRootShaderResourceView`) — binding fed graphics
/// heap and aligned `Shadow` constant buffers zero-copy with zero 256B `scratch_view`
/// or `defer_fill` churn.
pub(in crate::draw) fn promoted_raw_cbv_srv_source(
    list: &HostList,
    memo: &mut FindAnswers,
    address: u64,
    size: u32,
    min_bytes: u32,
    allow_card_copy: bool,
) -> PromotedCbvFetch {
    if address == 0 || size == 0 {
        S2_RAW_SRV_ZERO_NULL.fetch_add(1, Relaxed);
        return match promoted_zero_cbv_va(min_bytes) {
            Some((va, sz)) => PromotedCbvFetch::ReadyStatic(va, sz),
            None => PromotedCbvFetch::Unavailable,
        };
    }
    if min_bytes > pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES {
        return PromotedCbvFetch::Unavailable;
    }
    let aligned_srv_va = PromotedCbvFetch::aligned::<4>;

    let bytes_n = u64::from(size);
    let (from, to) = (address as usize, address as usize + size as usize);
    let needed_n = u64::from(min_bytes).max(bytes_n);

    // 1. Zero-Copy Fed Graphics Heap fast path MUST run before `size < min_bytes` and
    //    Step 4 (`defer_fill`): ranges inside `heapfeed` must never fall through to deferred
    //    CPU `list.defer_fill`. `fed.refresh` moves no bytes on `list`, safe mid-`MegaIndirect`.
    if let Some(fed) = crate::heapfeed::copy_holding(address, bytes_n).filter(|c| c.fed()) {
        if size >= min_bytes && fed.room(address) >= needed_n {
            let gpu_va = fed.gpu(address);
            if gpu_va != 0 && gpu_va.is_multiple_of(4) {
                fed.refresh(
                    list,
                    address,
                    bytes_n,
                    Ask::sized(askwhy::Who::TableCbv, bytes_n),
                );
                S2_RAW_SRV_ZERO_COPY.fetch_add(1, Relaxed);
                return PromotedCbvFetch::ReadyStatic(gpu_va, size);
            }
        }
        // Short CPU-authored (`!cards_own`) view inside `heapfeed`: snapshot live bytes
        // synchronously at draw-record time into zero-padded 16B scratch (immune to both
        // `cards_own` corruption and `defer_fill` transient-page recycling races).
        let is_cards_own = crate::heapfeed::touches_card_only(from, to)
            || (crate::host::sending_ahead() && crate::host::flights_write(from, to));
        if size < min_bytes && !is_cards_own {
            return immediate_constants::<16>(list, address, size, min_bytes.next_multiple_of(16));
        }
        return PromotedCbvFetch::Unavailable;
    }

    // Short non-heapfeed view (`size < min_bytes`): zero-pad `[size..padded]` in 16B-aligned
    // scratch whenever the source is CPU-readable so out-of-bounds reads return 0.0.
    // Uses `list.defer_fill` to preserve `pieces::readable`, `Step::TitleCopy`, and `fillclose` ordering.
    if size < min_bytes {
        let gpu_written = (crate::host::sending_ahead() && crate::host::flights_write(from, to))
            || crate::regions::owned(from, size as usize);
        if gpu_written {
            return PromotedCbvFetch::Unavailable;
        }
        return deferred_constants::<16>(list, address, size, min_bytes.next_multiple_of(16));
    }

    // 2. Flights-written GPU memory: zero-copy direct Shadow bind when 4B-aligned with room,
    //    respecting `allow_card_copy` so mid-`MegaIndirect` flushes before mutating `list`.
    if crate::host::sending_ahead()
        && crate::host::flights_write(from, to)
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && !copy.writes_stay()
        && crate::host::flights_write_only(copy, from, to)
    {
        if !allow_card_copy {
            return PromotedCbvFetch::DeferredCardCopy;
        }
        if copy.room(address) >= needed_n
            && copy.gpu(address).is_multiple_of(4)
            && let Some(offset) = copy.offset_in(address).filter(|at| at.is_multiple_of(4))
        {
            copy.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            S2_RAW_SRV_SHADOW_ZERO_COPY.fetch_add(1, Relaxed);
            return aligned_srv_va(copy.buffer.clone(), offset, size);
        }
        return PromotedCbvFetch::from_card(from_card(list, copy, address, size, 0), size, true);
    }

    // 3. GPU-owned region or piece: zero-copy direct Shadow bind when 4B-aligned with room.
    if (crate::regions::owned(from, size as usize) || crate::pieces::holds(address, bytes_n))
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && copy.owned()
    {
        if !allow_card_copy {
            return PromotedCbvFetch::DeferredCardCopy;
        }
        if copy.room(address) >= needed_n
            && copy.gpu(address).is_multiple_of(4)
            && let Some(offset) = copy.offset_in(address).filter(|at| at.is_multiple_of(4))
        {
            copy.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            S2_RAW_SRV_SHADOW_ZERO_COPY.fetch_add(1, Relaxed);
            return aligned_srv_va(copy.buffer.clone(), offset, size);
        }
        return PromotedCbvFetch::from_card(from_card(list, copy, address, size, 3), size, true);
    }

    if crate::regions::touches_owned(from, size as usize) {
        crate::regions::refused(crate::regions::FellBack::Constants, from, size as usize);
    }

    let Some(padded) = size.checked_next_multiple_of(16) else {
        return PromotedCbvFetch::Unavailable;
    };
    deferred_constants::<16>(list, address, size, padded)
}

/// The word for a table entry whose record carries fed-heap bytes
/// (`crate::descriptor::stage::fed_bytes_of`): their place in the heap
/// view (`pegasus_shader::emit::BYTES_IN_HEAP`), with the list's read of
/// them noted as for constants. Nothing is made or held and the word stands
/// with the list. None for any other record, or bytes the heap view does
/// not show; such an entry is an ordinary view.
#[inline]
pub(super) fn bytes_word(
    list: &HostList,
    host: &HostHeap,
    record: &crate::descriptor::SlotRecord,
) -> Option<u32> {
    let (at, bytes_n) = crate::descriptor::stage::fed_bytes_of(record)?;
    let place = host.heap_view(at, bytes_n)?;
    let bytes = u64::from(bytes_n);
    let fed = crate::heapfeed::copy_holding(at, bytes)?;
    fed.refresh(list, at, bytes, Ask::sized(askwhy::Who::TableSrv, bytes));
    Some(place | pegasus_shader::emit::BYTES_IN_HEAP)
}

#[cfg(test)]
mod tests {
    use super::{HeapfeedCbvDecision, classify_heapfeed_cbv};

    #[test]
    fn d47_scratch_requires_a_live_aligned_cached_address() {
        use super::valid_scratch_va;

        assert!(valid_scratch_va::<256>(256, 0x1100));
        assert!(valid_scratch_va::<16>(16, 0x1010));
        assert!(!valid_scratch_va::<256>(16, 0x1010));
        assert!(!valid_scratch_va::<16>(0, 0x1004));
        assert!(!valid_scratch_va::<256>(0, 0));
        assert!(!valid_scratch_va::<256>(256, 256));
        assert!(!valid_scratch_va::<16>(32, 16));
    }

    #[test]
    fn d47_deferred_padding_clears_only_the_reused_tail() {
        for (size, padded) in [(17, 256), (19, 32), (256, 256)] {
            let source = [7u8; 256];
            let mut dest = [0xabu8; 257];
            let (list, _journal) = crate::host::pix_test_support::mock_host_list();
            // SAFETY: independent writable scratch, kept through the recording.
            unsafe {
                super::defer_padded(
                    &list,
                    dest.as_mut_ptr(),
                    source.as_ptr() as u64,
                    size,
                    padded,
                );
            }
            assert!(dest[..size as usize].iter().all(|&v| v == 0xab));
            assert!(dest[size as usize..padded as usize].iter().all(|&v| v == 0));
            assert!(dest[padded as usize..].iter().all(|&v| v == 0xab));
        }
    }

    #[test]
    fn d47_ordered_copy_cannot_stand_after_a_gpu_write_with_unchanged_descriptors() {
        use super::super::TableList;
        use super::CardSource;
        use crate::host::fake_resource::stand_in;

        let mut tl = TableList {
            made: true,
            ..Default::default()
        };
        let (home, epochs) = (tl.home, tl.epochs);
        let snapshot = CardSource::Snapshot(stand_in(0x4000), 0x100).into_buffer();
        tl.has_snapshot |= snapshot.is_snapshot();
        // A later reusable slot must not hide the first slot's dependency.
        let piece = CardSource::Piece(stand_in(0x5000), 0).into_buffer();
        tl.has_snapshot |= piece.is_snapshot();
        // An intervening GPU write changes neither home nor descriptor epochs.
        assert!(tl.made);
        assert!(!tl.stands_clean(&home, &epochs));
        assert!(!tl.reusable());
        tl.prior = true;
        assert_eq!(tl.take_carry(), (false, false));

        // A fresh table with only immutable or live locations can stand again.
        tl.made = true;
        tl.has_snapshot |= piece.is_snapshot();
        tl.has_snapshot |= CardSource::InPlace(stand_in(0x6000), 0)
            .into_buffer()
            .is_snapshot();
        assert!(tl.stands_clean(&home, &epochs));
        assert_eq!(tl.take_carry(), (true, false));
    }

    #[test]
    fn d47_immutable_piece_scratch_is_reusable_but_card_copies_are_not() {
        use super::{CardSource, PromotedCbvFetch};
        use crate::host::fake_resource::stand_in;
        for raw in [false, true] {
            let immutable = CardSource::Piece(stand_in(0x4000), 0x100);
            let ordered = CardSource::Snapshot(stand_in(0x5000), 0x100);
            assert!(matches!(
                PromotedCbvFetch::from_card(Some(immutable), 256, raw),
                PromotedCbvFetch::Ready(_, 0x4100, 256)
            ));
            assert!(matches!(
                PromotedCbvFetch::from_card(Some(ordered), 256, raw),
                PromotedCbvFetch::Snapshot(_, 0x5100, 256)
            ));
            assert!(matches!(
                PromotedCbvFetch::from_card(None, 65536, raw),
                PromotedCbvFetch::Unavailable
            ));
        }
    }

    #[test]
    fn d47_cbv_only_queries_ownership_for_copy_decisions() {
        use HeapfeedCbvDecision::*;
        let direct = |size, min, room| {
            classify_heapfeed_cbv(size, min, 0x4000, room, || {
                panic!("unexpected ownership query")
            })
        };
        assert_eq!(
            direct(192, 192, 256),
            ReadyStatic {
                gpu_va: 0x4000,
                size_bytes: 256
            }
        );
        assert_eq!(
            direct(65536, 16, 65536),
            ReadyStatic {
                gpu_va: 0x4000,
                size_bytes: 65536
            }
        );
        assert_eq!(direct(65552, 16, 131072), Unavailable);
        for (va, room, min, expected) in [
            (0x4000, 255, 128, CardCopy { size_bytes: 256 }),
            (0x4010, 256, 128, CardCopy { size_bytes: 256 }),
            (0, 256, 128, CardCopy { size_bytes: 256 }),
            (0x4000, 256, 256, Unavailable),
            (0x4000, 191, 128, Unavailable),
        ] {
            let mut queries = 0;
            let result = classify_heapfeed_cbv(192, min, va, room, || {
                queries += 1;
                true
            });
            assert_eq!((result, queries), (expected, 1));
        }
    }

    #[test]
    fn heapfeed_cbv_routes_aligned_cpu_scratch_and_cards_own_soundly() {
        // 256B-aligned `heapfeed` CBV with `size >= min_bytes` and enough room binds zero-copy
        // regardless of `cards_own`.
        assert_eq!(
            classify_heapfeed_cbv(192, 128, 0x1_0000_0400, 512, || false),
            HeapfeedCbvDecision::ReadyStatic {
                gpu_va: 0x1_0000_0400,
                size_bytes: 256,
            }
        );
        assert_eq!(
            classify_heapfeed_cbv(192, 128, 0x1_0000_0400, 512, || true),
            HeapfeedCbvDecision::ReadyStatic {
                gpu_va: 0x1_0000_0400,
                size_bytes: 256,
            }
        );

        // 16B-aligned (non-256B) CPU-authored (`!cards_own`) `heapfeed` CBV snapshots synchronously
        // into 256B-aligned scratch (no `defer_fill` race, no baseline PSO compile storm).
        assert_eq!(
            classify_heapfeed_cbv(256, 256, 0x1_0000_0410, 1024, || false),
            HeapfeedCbvDecision::ImmediateCpuScratch { padded_bytes: 256 }
        );

        // Short CPU-authored (`!cards_own`) `heapfeed` CBV snapshots synchronously with zero-padded tail.
        assert_eq!(
            classify_heapfeed_cbv(128, 256, 0x1_0000_0400, 4096, || false),
            HeapfeedCbvDecision::ImmediateCpuScratch { padded_bytes: 256 }
        );

        // 16B-aligned GPU-written (`cards_own`) `heapfeed` CBV with `size >= min_bytes` MUST NOT
        // read title CPU memory — routes to GPU-side `CardCopy`.
        assert_eq!(
            classify_heapfeed_cbv(256, 256, 0x1_0000_0410, 1024, || true),
            HeapfeedCbvDecision::CardCopy { size_bytes: 256 }
        );

        // Short GPU-written (`cards_own`) `heapfeed` CBV (`size < min_bytes`) MUST return
        // `Unavailable` (never CPU-read GPU bytes, never expose uninitialized tail).
        assert_eq!(
            classify_heapfeed_cbv(128, 256, 0x1_0000_0400, 4096, || true),
            HeapfeedCbvDecision::Unavailable
        );

        // Oversized (> 64 KiB) or tight-room `cards_own` MUST return `Unavailable`.
        assert_eq!(
            classify_heapfeed_cbv(300, 256, 0x1_0000_0400, 200, || true),
            HeapfeedCbvDecision::Unavailable
        );
        assert_eq!(
            classify_heapfeed_cbv(
                pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES + 16,
                256,
                0x1_0000_0400,
                131_072,
                || false
            ),
            HeapfeedCbvDecision::Unavailable
        );
    }
}
