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
}

/// For a constant view of `size` bytes at `address` that lies inside a
/// piece (`crate::pieces`) off a 256-byte boundary of its buffer: the
/// piece's system copy is final while the piece lives, so unless a program
/// was declared to write it, its bytes are read into the list's scratch
/// memory now and the view reads them there. None when a program writes
/// the piece or there is no scratch memory; the card copy is used then.
fn from_piece(list: &HostList, address: u64, size: u32) -> Option<ConstSource> {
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
        .then(|| ConstSource::Buffer(buffer.to_owned(), offset))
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
) -> Option<ConstSource> {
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
        return Some(ConstSource::Buffer(copy.buffer.clone(), offset));
    } else {
        "its offset in the card buffer is off 256 bytes"
    };
    name_first_copies(copy, address, size, why);
    let (buffer, at) = list.card_constant_slot(copy, address, bytes_n)?;
    Some(ConstSource::Buffer(buffer, at))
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
/// None only without scratch memory.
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
        // No heap view: the card buffer in place when aligned with room,
        // as a root view; else filled from title memory below.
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
    }
    if crate::host::sending_ahead()
        && crate::host::flights_write(from, to)
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && !copy.writes_stay()
        && crate::host::flights_write_only(copy, from, to)
        && let Some(source) = from_card(list, copy, address, size, 0)
    {
        return Some(source);
    }
    if (crate::regions::owned(from, size as usize) || crate::pieces::holds(address, bytes_n))
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && copy.owned()
        && let Some(source) = from_card(list, copy, address, size, 3)
    {
        return Some(source);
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
    /// Ready process-lifetime `'static` backing `(gpu_va, size_bytes)` (`heapfeed` or zero CBV):
    /// zero COM `AddRef`/`Release`, zero `GetGPUVirtualAddress()` call, zero `KeptAlive` push.
    ReadyStatic(u64, u32),
    /// Requires a GPU-side `card_constants` copy/barrier, which is disallowed mid-`MegaIndirect`
    /// capture so pending buffered draws flush first in exact program order.
    DeferredCardCopy,
    /// Cannot satisfy promoted CBV invariants; fall back to baseline pipeline.
    Unavailable,
}

/// Resolves a promoted `space2` constant buffer view `(address, size)` into a
/// live `(resource, gpu_va, size_bytes)` triple satisfying D3D12's 256-byte
/// alignment, `<= 65536` size, and backing-room invariants.
///
/// Null/empty views bind [`promoted_zero_cbv`]. Short CPU-authored views
/// (`0 < size < min_bytes`, common on conditional uber-shader branches) are
/// staged into 256B-aligned list scratch with zero-padded tails so unrelated
/// memory is never exposed. When `allow_card_copy` is `false` and the view
/// requires a GPU-side `card_constants` copy/barrier, returns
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
    let aligned_va = |buffer: ID3D12Resource, offset: u64, sz: u32| -> PromotedCbvFetch {
        // SAFETY: live D3D12 buffer resource.
        let base_va = unsafe { buffer.GetGPUVirtualAddress() };
        let Some(gpu_va) = base_va.checked_add(offset) else {
            return PromotedCbvFetch::Unavailable;
        };
        if gpu_va == 0 || !gpu_va.is_multiple_of(256) {
            return PromotedCbvFetch::Unavailable;
        }
        PromotedCbvFetch::Ready(buffer, gpu_va, sz)
    };

    let bytes_n = u64::from(size);
    let (from, to) = (address as usize, address as usize + size as usize);

    // Short view (`size < min_bytes`): zero-pad `[size..padded]` in 256B-aligned
    // scratch whenever the source is CPU-readable (not GPU-written).
    if size < min_bytes {
        let gpu_written = (crate::host::sending_ahead() && crate::host::flights_write(from, to))
            || crate::regions::owned(from, size as usize);
        if gpu_written {
            return PromotedCbvFetch::Unavailable;
        }
        let padded = min_bytes.next_multiple_of(256);
        let Some((buffer, offset, _, fill_at)) = list.scratch_view(u64::from(padded)) else {
            return PromotedCbvFetch::Unavailable;
        };
        if !offset.is_multiple_of(256) {
            return PromotedCbvFetch::Unavailable;
        }
        // SAFETY: `fill_at` owns `padded` bytes in mapped list upload scratch; zero the tail past `size`.
        unsafe {
            std::ptr::write_bytes(fill_at.add(size as usize), 0, (padded - size) as usize);
        }
        list.defer_fill(
            fill_at,
            address as *const u8,
            size as usize,
            crate::host::StepSource::TableFill,
        );
        return aligned_va(buffer.to_owned(), offset, padded);
    }

    let size_bytes = size.next_multiple_of(256);
    if size_bytes == 0 || size_bytes > pegasus_shader::emit::MAX_PROMOTED_CBV_BYTES {
        return PromotedCbvFetch::Unavailable;
    }
    let room_n = u64::from(size_bytes);

    // 1. Fed graphics heap in place when 256B-aligned with sufficient room (`'static` lifetime).
    if let Some(fed) = crate::heapfeed::copy_holding(address, bytes_n).filter(|c| c.fed())
        && fed.room(address) >= room_n
    {
        let gpu_va = fed.gpu(address);
        if gpu_va != 0 && gpu_va.is_multiple_of(256) {
            fed.refresh(
                list,
                address,
                bytes_n,
                Ask::sized(askwhy::Who::TableCbv, bytes_n),
            );
            return PromotedCbvFetch::ReadyStatic(gpu_va, size_bytes);
        }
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
        if let Some(ConstSource::Buffer(buffer, offset)) = from_card(list, copy, address, size, 0) {
            return aligned_va(buffer, offset, size_bytes);
        }
    }

    // 3. GPU-owned region or piece via card copy.
    if (crate::regions::owned(from, size as usize) || crate::pieces::holds(address, bytes_n))
        && let Some(copy) = memo.find_ref(address, bytes_n, Seeker::Constants)
        && copy.owned()
    {
        if !allow_card_copy {
            return PromotedCbvFetch::DeferredCardCopy;
        }
        if let Some(ConstSource::Buffer(buffer, offset)) = from_card(list, copy, address, size, 3) {
            return aligned_va(buffer, offset, size_bytes);
        }
    }

    if crate::regions::touches_owned(from, size as usize) {
        crate::regions::refused(crate::regions::FellBack::Constants, from, size as usize);
    }

    // 4. CPU-authored title memory via 256B-aligned list scratch view.
    let Some((buffer, offset, _, fill_at)) = list.scratch_view(room_n) else {
        return PromotedCbvFetch::Unavailable;
    };
    if !offset.is_multiple_of(256) {
        return PromotedCbvFetch::Unavailable;
    }
    let (title_bytes, span) = (address as *const u8, size as usize);
    list.defer_fill(
        fill_at,
        title_bytes,
        span,
        crate::host::StepSource::TableFill,
    );
    aligned_va(buffer.to_owned(), offset, size_bytes)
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
    let aligned_srv_va = |buffer: ID3D12Resource, offset: u64, sz: u32| -> PromotedCbvFetch {
        // SAFETY: live D3D12 buffer resource.
        let base_va = unsafe { buffer.GetGPUVirtualAddress() };
        let Some(gpu_va) = base_va.checked_add(offset) else {
            return PromotedCbvFetch::Unavailable;
        };
        if gpu_va == 0 || !gpu_va.is_multiple_of(4) {
            return PromotedCbvFetch::Unavailable;
        }
        PromotedCbvFetch::Ready(buffer, gpu_va, sz)
    };

    let bytes_n = u64::from(size);
    let (from, to) = (address as usize, address as usize + size as usize);

    // Short view (`size < min_bytes`): zero-pad `[size..padded]` in 16B-aligned
    // scratch whenever the source is CPU-readable so out-of-bounds reads return 0.0.
    if size < min_bytes {
        let gpu_written = (crate::host::sending_ahead() && crate::host::flights_write(from, to))
            || crate::regions::owned(from, size as usize);
        if gpu_written {
            return PromotedCbvFetch::Unavailable;
        }
        let padded = min_bytes.next_multiple_of(16);
        let Some((buffer, offset, _, fill_at)) = list.scratch_view(u64::from(padded)) else {
            return PromotedCbvFetch::Unavailable;
        };
        if !offset.is_multiple_of(4) {
            return PromotedCbvFetch::Unavailable;
        }
        // SAFETY: `fill_at` owns `padded` bytes in mapped list upload scratch; zero the tail past `size`.
        unsafe {
            std::ptr::write_bytes(fill_at.add(size as usize), 0, (padded - size) as usize);
        }
        list.defer_fill(
            fill_at,
            address as *const u8,
            size as usize,
            crate::host::StepSource::TableFill,
        );
        S2_RAW_SRV_SCRATCH.fetch_add(1, Relaxed);
        return aligned_srv_va(buffer.to_owned(), offset, padded);
    }

    let needed_n = u64::from(min_bytes).max(bytes_n);

    // 1. Zero-Copy Fed Graphics Heap fast path: 4B-aligned `'static` GPU VA with zero COM
    //    `AddRef`/`Release`, zero `GetGPUVirtualAddress()`, zero scratch/defer_fill/card_copy.
    //    `fed.refresh` moves no bytes on `list`, so it is safe even mid-`MegaIndirect` capture.
    if let Some(fed) = crate::heapfeed::copy_holding(address, bytes_n).filter(|c| c.fed())
        && fed.room(address) >= needed_n
    {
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
        if let Some(ConstSource::Buffer(buffer, offset)) = from_card(list, copy, address, size, 0) {
            S2_RAW_SRV_CARD_COPY.fetch_add(1, Relaxed);
            return aligned_srv_va(buffer, offset, size);
        }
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
        if let Some(ConstSource::Buffer(buffer, offset)) = from_card(list, copy, address, size, 3) {
            S2_RAW_SRV_CARD_COPY.fetch_add(1, Relaxed);
            return aligned_srv_va(buffer, offset, size);
        }
    }

    if crate::regions::touches_owned(from, size as usize) {
        crate::regions::refused(crate::regions::FellBack::Constants, from, size as usize);
    }

    // 4. Fallback for non-fed CPU-authored title memory: 16B-aligned scratch + `defer_fill`.
    let padded = size.next_multiple_of(16);
    let Some((buffer, offset, _, fill_at)) = list.scratch_view(u64::from(padded)) else {
        return PromotedCbvFetch::Unavailable;
    };
    if !offset.is_multiple_of(4) {
        return PromotedCbvFetch::Unavailable;
    }
    if padded > size {
        // SAFETY: `fill_at` owns `padded` bytes in mapped list upload scratch; zero tail padding.
        unsafe {
            std::ptr::write_bytes(fill_at.add(size as usize), 0, (padded - size) as usize);
        }
    }
    list.defer_fill(
        fill_at,
        address as *const u8,
        size as usize,
        crate::host::StepSource::TableFill,
    );
    S2_RAW_SRV_SCRATCH.fetch_add(1, Relaxed);
    aligned_srv_va(buffer.to_owned(), offset, padded)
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
