//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::Instant;

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

/// Periodically samples Windows `Sleep(1)` granularity in diagnostics builds
/// when trace logging is enabled (distinguishes 1 ms timer resolution vs 15.6 ms).
#[cfg(feature = "diagnostics")]
pub fn sleep_granularity_probe() {
    // spawns 1 Hz Sleep(1) trace probe
    if tracing::enabled!(tracing::Level::TRACE) {
        let _ = std::thread::Builder::new()
            .name("pegasus-timer-probe".into())
            .spawn(|| {
                use windows_sys::Win32::System::Threading::Sleep as win_sleep;
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let started = Instant::now();
                    // SAFETY: win32 timer sleep with fixed 1 ms duration.
                    unsafe { win_sleep(1) };
                    let elapsed_ms = started.elapsed().as_secs_f32() * 1000.0;
                    tracing::trace!(elapsed_ms, "host timer Sleep(1) probe");
                }
            });
    }
}

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// The APU heap.

struct Block {
    size: usize,
    apu: u32,
    layout: Layout,
    /// From the non-cached heap (`APU_ALLOC_NONCACHED`).
    non_cached: bool,
    /// Resident in the process working set (`PEGASUS_AUDIO_LOCK`).
    pinned: bool,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The cached and non-cached sizes `ApuCreateHeap` was given (0 for a
    /// heap made by the first allocation).
    sizes: [u32; 2],
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
    sizes: [0; 2],
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Why the APU heap could not give a block.
#[derive(Debug)]
enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held: a host refusal is
    /// written to `crashes.log`, so its cause is on record if the title fails
    /// following the allocation refusal.
    fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => tracing::warn!(
                size,
                align,
                "no free APU device-address range fits the request"
            ),
            Self::HostAllocator { len_bytes } => {
                tracing::warn!(len_bytes, "host allocator refused APU heap allocation")
            }
        }
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize, non_cached: bool) -> Result<(*mut u8, u32), HeapRefusal> {
    let mut heap = lock(&HEAP);
    let fit = Layout::from_size_align(size.max(1), align.max(16))
        .ok()
        .and_then(|layout| {
            let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
            Some((layout, apu))
        });
    let Some((layout, apu)) = fit else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    let pinned = pin_audio_region(ptr, layout.size());
    heap.blocks.insert(
        ptr as usize,
        Block {
            size,
            apu,
            layout,
            non_cached,
            pinned,
        },
    );
    heap.by_apu.insert(apu, ptr as usize);
    // The big ones are named in the log: they are the title's audio memory
    // given out of our allocator, which the memory line counts as ours.
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Ok((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = lock(&HEAP);
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    heap.give_back(block.apu, block.apu + block.layout.size() as u32);
    drop(heap);
    if block.pinned {
        unpin_audio_region(ptr, block.layout.size());
    }
    // SAFETY: allocated by `heap_alloc` with this layout.
    unsafe { std::alloc::dealloc(ptr, block.layout) };
}

/// Evaluates an opt-in boolean environment string: unset, empty, `0`, `off`, or
/// `false` (case-insensitive) disable the flag; any other value enables it.
fn parse_opt_in_flag(raw: Option<&str>) -> bool {
    let Some(token) = raw.map(str::trim) else {
        return false;
    };
    !(token.is_empty()
        || token == "0"
        || token.eq_ignore_ascii_case("off")
        || token.eq_ignore_ascii_case("false"))
}

/// Opt-in working-set page pinning for APU heap blocks (`PEGASUS_AUDIO_LOCK`).
/// Keeping XMA input/output rings resident prevents paging stalls on voice
/// bursts during long sessions. Disabled by default and capped at 1 GiB.
fn audio_page_pinning_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let val = pegasus_core::env::var("PEGASUS_AUDIO_LOCK").ok();
        parse_opt_in_flag(val.as_deref())
    })
}

/// Cumulative bytes currently pinned in the working set via `VirtualLock`.
static PINNED_AUDIO_BYTES: AtomicUsize = AtomicUsize::new(0);
const MAX_PINNED_AUDIO_BYTES: usize = 1024 * 1024 * 1024;

/// Pins `region_bytes` at `addr` into the host working set when
/// `PEGASUS_AUDIO_LOCK` is active and the 1 GiB cap allows it.
fn pin_audio_region(addr: *mut u8, region_bytes: usize) -> bool {
    if region_bytes == 0 || !audio_page_pinning_enabled() {
        return false;
    }
    let current = PINNED_AUDIO_BYTES.load(Ordering::Relaxed);
    if current.saturating_add(region_bytes) > MAX_PINNED_AUDIO_BYTES {
        tracing::warn!(
            region_bytes,
            pinned = current,
            "skipping audio page pin: 1 GiB working-set cap reached"
        );
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualLock as win_virtual_lock;
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess as win_current_process, GetProcessWorkingSetSize as win_get_ws_size,
            SetProcessWorkingSetSize as win_set_ws_size,
        };
        // SAFETY: pseudo-handle for current process; out pointers are valid stack locals.
        let proc_handle = unsafe { win_current_process() };
        let mut ws_min: usize = 0;
        let mut ws_max: usize = 0;
        if unsafe { win_get_ws_size(proc_handle, &mut ws_min, &mut ws_max) } != 0 {
            let headroom = region_bytes.saturating_mul(2).max(64 * 1024 * 1024);
            let next_min = ws_min.saturating_add(headroom);
            let next_max = ws_max.max(next_min).saturating_add(headroom);
            // SAFETY: raises working-set quota to accommodate the newly pinned audio slab.
            unsafe { win_set_ws_size(proc_handle, next_min, next_max) };
        }
        // SAFETY: `addr` points to a live APU heap allocation of `region_bytes` bytes.
        let pinned = unsafe { win_virtual_lock(addr.cast(), region_bytes) } != 0;
        if pinned {
            PINNED_AUDIO_BYTES.fetch_add(region_bytes, Ordering::Relaxed);
            if region_bytes >= 1024 * 1024 {
                tracing::info!(
                    mib = region_bytes >> 20,
                    "pinned audio heap block in working set (PEGASUS_AUDIO_LOCK)"
                );
            }
        } else {
            tracing::warn!(region_bytes, "host VirtualLock refused audio heap block");
        }
        pinned
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, region_bytes);
        false
    }
}

fn unpin_audio_region(addr: *mut u8, region_bytes: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualUnlock as win_virtual_unlock;
        // SAFETY: `addr`/`region_bytes` were previously locked by `pin_audio_region`.
        unsafe { win_virtual_unlock(addr.cast(), region_bytes) };
        PINNED_AUDIO_BYTES.fetch_sub(region_bytes, Ordering::Relaxed);
    }
    #[cfg(not(windows))]
    {
        let _ = (addr, region_bytes);
    }
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.sizes = [cached, non_cached];
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

/// `len` bytes of title memory at a device address, if one heap block holds
/// them all.
fn heap_bytes<'a>(apu: u32, len: usize) -> Option<&'a mut [u8]> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let offset = (apu - start) as usize;
    (offset + len <= heap.blocks[&host].size)
        // SAFETY: inside a live heap block, which the title and the audio
        // hardware share like on the console.
        .then(|| unsafe { std::slice::from_raw_parts_mut((host + offset) as *mut u8, len) })
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    const NON_CACHED: u32 = 2;
    let (ptr, address) = match heap_alloc(size as usize, align as usize, flags & NON_CACHED != 0) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

/// `ApuHeapState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    pub bytes_free: u32,
    pub bytes_allocated: u32,
    pub bytes_lost: u32,
    pub largest_free_block: u32,
    pub allocations: u32,
}

/// `ApuHeapGetState(state out, APU_ALLOC_CACHED or _NONCACHED)`: what the
/// title allocated from that heap; free is what is left of the size it
/// created the heap with (nothing for a heap made by the first
/// allocation), lost what blocks were rounded up by.
// shortcut: blocks are separate host allocations, so the free space is one
// block, as large as all of it.
pub extern "system" fn ApuHeapGetState(state: *mut ApuHeapState, flags: u32) -> HRESULT {
    const NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;
    let non_cached = match flags {
        1 => false,
        2 => true,
        _ => return E_INVALIDARG,
    };
    if state.is_null() {
        return E_INVALIDARG;
    }
    let heap = lock(&HEAP);
    if !heap.created {
        return NOT_ALLOCATED;
    }
    let mut s = ApuHeapState::default();
    let mut committed_bytes: u64 = 0;
    for block in heap.blocks.values().filter(|b| b.non_cached == non_cached) {
        s.allocations += 1;
        s.bytes_allocated = s.bytes_allocated.saturating_add(block.size as u32);
        s.bytes_lost = s
            .bytes_lost
            .saturating_add((block.layout.size() - block.size) as u32);
        committed_bytes += block.layout.size() as u64;
    }
    s.bytes_free =
        u64::from(heap.sizes[usize::from(non_cached)]).saturating_sub(committed_bytes) as u32;
    s.largest_free_block = s.bytes_free;
    // SAFETY: checked non-null.
    unsafe { state.write(s) };
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let (ptr, apu) = match heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256, false) {
            Ok(block) => block,
            Err(refusal) => {
                arrays.iter().for_each(|&p| heap_free(p.cast()));
                drop(allocated);
                refusal.report();
                return E_OUTOFMEMORY;
            }
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.channels = (0..counts[4]).map(|_| XmaChannel::default()).collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            clear_overlap_carries();
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) links consecutive XMA contexts belonging to one
// voice: when input runs out on a context with an overlap buffer, we preserve
// the decoder's half-frame overlap state instead of flushing it so the next
// context resumes seamlessly across the boundary.
//
// Because titles allocate overlap buffers sized for hardware state (which can
// be smaller than our software decoder's full carry), the carry itself lives
// in a bounded host-side cache and the title's buffer stores only a 16-byte
// opaque ticket (`OVERLAP_TICKET_LEN`). Both buffer-address reuse and title
// byte copies carry the ticket safely to the successor context.
//
// shortcut: a voice that ends on a context with an overlap buffer loses
// its last half frame (5 ms at 48 kHz), which the next context would have
// added to.

use pegasus_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

/// 16-byte ticket written into a title's XMA overlap buffer:
/// `[magic: 4][channels: 1][zero_pad: 3][ticket_id_le: 8]`.
const OVERLAP_MAGIC: [u8; 4] = *b"PGXO";
const OVERLAP_TICKET_LEN: usize = 16;
/// Upper bound on cached host-side carries; oldest entries evict first.
const MAX_OVERLAP_CARRIES: usize = 1024;

struct OverlapCarryCache {
    next_id: u64,
    entries: BTreeMap<u64, xma::Carry>,
}

static OVERLAP_CARRIES: Mutex<OverlapCarryCache> = Mutex::new(OverlapCarryCache {
    next_id: 1,
    entries: BTreeMap::new(),
});

fn clear_overlap_carries() {
    lock(&OVERLAP_CARRIES).entries.clear();
}

/// Parses an overlap ticket if `buf` matches our magic tag and channel count.
fn parse_overlap_ticket(buf: &[u8], expected_channels: usize) -> Option<u64> {
    if buf.len() < OVERLAP_TICKET_LEN
        || buf[..4] != OVERLAP_MAGIC
        || usize::from(buf[4]) != expected_channels
    {
        return None;
    }
    let id_bytes: [u8; 8] = buf[8..16].try_into().ok()?;
    Some(u64::from_le_bytes(id_bytes))
}

/// Stashes `decoder`'s overlap carry in the host cache and writes its 16-byte
/// ticket into the context's word-8 overlap buffer. Returns `false` if no valid
/// heap buffer of at least 16 bytes is attached.
fn store_overlap_carry(words: HwWordSnapshot, decoder: &xma::Decoder) -> bool {
    let address = words.word(8);
    let channels = decoder.channels();
    if address == 0 {
        return false;
    }
    let Some(buf) = heap_bytes(address, OVERLAP_TICKET_LEN) else {
        return false;
    };
    let mut cache = lock(&OVERLAP_CARRIES);
    // Replace any unclaimed ticket previously stamped into this buffer.
    if let Some(prev_id) = parse_overlap_ticket(buf, channels) {
        cache.entries.remove(&prev_id);
    }
    let ticket_id = cache.next_id;
    cache.next_id = cache.next_id.wrapping_add(1).max(1);
    cache.entries.insert(ticket_id, decoder.carry());
    while cache.entries.len() > MAX_OVERLAP_CARRIES {
        cache.entries.pop_first();
    }
    buf[..4].copy_from_slice(&OVERLAP_MAGIC);
    buf[4] = channels as u8;
    buf[5..8].copy_from_slice(&[0; 3]);
    buf[8..16].copy_from_slice(&ticket_id.to_le_bytes());
    true
}

/// Consumes a one-shot overlap carry from the context's word-8 buffer and
/// returns a pre-warmed decoder if the ticket matches `channels` and has not
/// been evicted. Clears the buffer magic tag unconditionally on match.
fn take_overlap_carry(words: HwWordSnapshot, channels: usize, rate: u32) -> Option<xma::Decoder> {
    let address = words.word(8);
    if address == 0 {
        return None;
    }
    let buf = heap_bytes(address, OVERLAP_TICKET_LEN)?;
    let ticket_id = parse_overlap_ticket(buf, channels)?;
    buf[..4].fill(0);
    let saved = lock(&OVERLAP_CARRIES).entries.remove(&ticket_id)?;
    let mut decoder = xma::Decoder::new(channels, rate);
    decoder.resume(&saved).then_some(decoder)
}

struct Voice {
    decoder: Option<xma::Decoder>,
    pcm: VecDeque<i16>,
    /// Reusable per-voice decode staging buffers (zero per-frame heap traffic).
    decoded_tmp: Vec<i16>,
    packet_buf: Vec<u8>,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    trace: Trace,
}

impl Voice {
    fn clear_exhausted_state(&mut self) {
        self.ended = false;
    }

    #[cfg(test)]
    fn from_pcm_queue(pcm_queue: VecDeque<i16>, ended: bool) -> Self {
        Self {
            decoder: None,
            pcm: pcm_queue,
            decoded_tmp: Vec::new(),
            packet_buf: Vec::new(),
            skip: 0usize,
            ended,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        }
    }
}

const PHASE_IDLE: u8 = 0;
const PHASE_RUNNING: u8 = 1;
const PHASE_EXHAUSTED: u8 = 2;

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
}

/// Per-channel mixer read counters tracked under `hw_mutex` so `ADVANCE_XMA_READ`
/// never contends with active XMA decoding.
#[derive(Clone, Copy, Default)]
struct MixerReadStats {
    blocks_read: usize,
    read_calls: u32,
    partial_reads: u32,
}

/// Lock-split XMA hardware context slot:
/// - `hw_mutex` guards ONLY short volatile snapshots and masked bitfield merges
///   on the shared 16-word hardware context (so mixer read commands never wait
///   on XMA decoding).
/// - `voice_mutex` guards the decoder state and PCM ring buffer, acquired for
///   at most one 256-byte block per round-robin turn.
/// - Lock hierarchy: ALWAYS acquire `voice_mutex` before `hw_mutex`.
/// - `phase` provides a lock-free fast skip for inactive or exhausted voices.
#[derive(Default)]
struct XmaChannel {
    voice_mutex: Mutex<Option<Voice>>,
    hw_mutex: Mutex<MixerReadStats>,
    phase: AtomicU8,
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// Lock-split channel table, one entry per SHAPE XMA context.
    channels: Vec<XmaChannel>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        channels: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    /// Captures all 16 shared hardware context words while the caller holds
    /// this channel's `hw_mutex`.
    fn capture_words(self, _guard: &MutexGuard<'_, MixerReadStats>) -> HwWordSnapshot {
        HwWordSnapshot(std::array::from_fn(|idx| self.get(idx)))
    }
}

/// Immutable-by-default worker snapshot of the 16 shared hardware context words,
/// captured under `hw_mutex` so decoding never races with mixer bitfield updates.
#[derive(Clone, Copy)]
struct HwWordSnapshot([u32; 16]);

impl HwWordSnapshot {
    fn word(&self, idx: usize) -> u32 {
        self.0[idx]
    }

    fn bits(&self, idx: usize, shift: u32, width: u32) -> u32 {
        (self.0[idx] >> shift) & ((1u32 << width) - 1)
    }

    fn update_bits(&mut self, idx: usize, shift: u32, width: u32, value: u32) {
        let mask = ((1u32 << width) - 1) << shift;
        self.0[idx] = (self.0[idx] & !mask) | ((value << shift) & mask);
    }

    fn channel_count(&self) -> usize {
        1 + self.bits(1, 29, 1) as usize
    }

    fn sample_rate_hz(&self) -> u32 {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        RATES[self.bits(1, 27, 2) as usize]
    }
}

/// Synchronized hardware context facade for one decode step: reads come from
/// the private snapshot without holding `hw_mutex`, while bitfield writes merge
/// ONLY the modified bits into live title memory under `hw_mutex`.
struct SyncedContext<'a> {
    hw: Context,
    snap: HwWordSnapshot,
    hw_mutex: &'a Mutex<MixerReadStats>,
}

impl<'a> SyncedContext<'a> {
    fn acquire(hw: Context, hw_mutex: &'a Mutex<MixerReadStats>) -> Self {
        let snap = hw.capture_words(&lock(hw_mutex));
        Self { hw, snap, hw_mutex }
    }

    fn snapshot(&self) -> HwWordSnapshot {
        self.snap
    }

    fn word(&self, idx: usize) -> u32 {
        self.snap.word(idx)
    }

    fn bits(&self, idx: usize, shift: u32, width: u32) -> u32 {
        self.snap.bits(idx, shift, width)
    }

    fn channel_count(&self) -> usize {
        self.snap.channel_count()
    }

    fn sample_rate_hz(&self) -> u32 {
        self.snap.sample_rate_hz()
    }

    fn write_bits(&mut self, idx: usize, shift: u32, width: u32, value: u32) {
        self.snap.update_bits(idx, shift, width, value);
        let _guard = lock(self.hw_mutex);
        self.hw.set_field(idx, shift, width, value);
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.channels.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn enable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let chan = &self.channels[index as usize];
        let mut voice_slot = lock(&chan.voice_mutex);
        let snap = {
            let mut stats = lock(&chan.hw_mutex);
            context.set_field(2, 26, 6, 0);
            *stats = MixerReadStats::default();
            context.capture_words(&stats)
        };
        tracing::debug!(
            index,
            words = ?snap.0[..10].iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_xma_input(index, snap);
        // Resume seamless overlap state if a predecessor context stored a carry.
        let ch = snap.channel_count();
        let resumed = take_overlap_carry(snap, ch, snap.sample_rate_hz());
        if resumed.is_some() {
            tracing::debug!(index, "XMA voice goes on from its overlap buffer");
        }
        *voice_slot = Some(Voice {
            decoder: resumed,
            pcm: VecDeque::with_capacity(xma::FRAME_SAMPLES * ch),
            decoded_tmp: Vec::with_capacity(xma::FRAME_SAMPLES * ch),
            packet_buf: Vec::with_capacity(xma::PACKET_BYTES),
            skip: snap.bits(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        });
        chan.phase.store(PHASE_RUNNING, Ordering::Release);
        drop(voice_slot);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let chan = &self.channels[index as usize];
        let (removed, stats, snap) = {
            let mut voice_slot = lock(&chan.voice_mutex);
            let hw_guard = lock(&chan.hw_mutex);
            chan.phase.store(PHASE_IDLE, Ordering::Release);
            (
                voice_slot.take(),
                *hw_guard,
                context.capture_words(&hw_guard),
            )
        };
        let Some(voice) = removed else {
            return;
        };
        let t = &voice.trace;
        tracing::debug!(
            index,
            ms = t.since.elapsed().as_millis(),
            produced = t.produced,
            taken = stats.blocks_read * SAMPLES_PER_BLOCK / snap.channel_count(),
            takes = stats.read_calls,
            partial_takes = stats.partial_reads,
            frames = t.frames,
            bad_frames = t.bad_frames,
            peak = t.peak,
            input_ended_ms = ?t.ended_ms,
            read_bit = snap.bits(2, 0, 26),
            input_bits = snap.bits(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // Acquire only `hw_mutex` (never `voice_mutex`) so mixer commands stay unblocked.
        let mut stats = lock(&self.channels[index as usize].hw_mutex);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        stats.blocks_read += blocks as usize;
        stats.read_calls += 1;
        stats.partial_reads += u32::from(blocks < size);
        drop(stats);
        wake_decoder();
    }

    /// Round-robin block scheduler: visits every active channel once per sweep,
    /// publishing at most one 256-byte block per turn before releasing
    /// `voice_mutex` so starved voices are never blocked behind busy ones.
    fn run_round_robin_pass(&self, work_list: &mut Vec<u32>) {
        if self.array == 0 || self.channels.is_empty() {
            return;
        }
        let start = Instant::now();
        work_list.clear();
        for (idx, chan) in self.channels.iter().enumerate() {
            if chan.phase.load(Ordering::Acquire) != PHASE_IDLE {
                work_list.push(idx as u32);
            }
        }
        let mut active = 0u32;
        let mut initial_sweep = true;
        while !work_list.is_empty() {
            work_list.retain(|&idx| {
                let Some(context) = self.context(idx) else {
                    return false;
                };
                let chan = &self.channels[idx as usize];
                let current_phase = chan.phase.load(Ordering::Acquire);
                if current_phase == PHASE_IDLE {
                    return false;
                }
                if current_phase == PHASE_EXHAUSTED {
                    let guard = lock(&chan.hw_mutex);
                    let has_valid_input = context.field(0, 20, 2) != 0;
                    drop(guard);
                    if !has_valid_input {
                        return false;
                    }
                }
                let mut voice_guard = lock(&chan.voice_mutex);
                let Some(voice) = voice_guard.as_mut() else {
                    return false;
                };
                if initial_sweep {
                    active += 1;
                }
                let has_more = process_one_block(context, voice, &chan.hw_mutex);
                let next_phase = if voice.ended && voice.pcm.is_empty() {
                    PHASE_EXHAUSTED
                } else {
                    PHASE_RUNNING
                };
                chan.phase.store(next_phase, Ordering::Release);
                has_more
            });
            initial_sweep = false;
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(active, ms = took.as_millis(), "slow XMA decoding pass");
        }
    }
}

/// Copies PCM samples from one contiguous `VecDeque` half into LE `i16` pairs
/// while tracking peak absolute sample magnitude.
fn copy_pcm_slice_le(dst_pairs: &mut [[u8; 2]], src: &[i16], peak: &mut i16) {
    let mut max_abs = *peak;
    for (dst, &sample) in dst_pairs.iter_mut().zip(src.iter()) {
        max_abs = max_abs.max(sample.saturating_abs());
        *dst = sample.to_le_bytes();
    }
    *peak = max_abs;
}

/// Decodes and publishes at most one 256-byte output block for a single voice.
/// Shared context words are accessed from a private snapshot while decoding so
/// mixer `ADVANCE_XMA_READ` commands execute concurrently without stalling.
fn process_one_block(
    context: Context,
    voice: &mut Voice,
    hw_mutex: &Mutex<MixerReadStats>,
) -> bool {
    let mut ctx = SyncedContext::acquire(context, hw_mutex);
    let ring_blocks = ctx.bits(0, 22, 5);
    if ring_blocks == 0 || ctx.bits(1, 31, 1) == 0 {
        return false;
    }
    // Bound empty-decode iterations on skipped subframes or malformed loops.
    for _ in 0..8 {
        if voice.pcm.len() >= SAMPLES_PER_BLOCK || !decode_next_frame(&mut ctx, voice) {
            break;
        }
    }
    let waiting_for_full_block = voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended;
    if voice.pcm.is_empty() || waiting_for_full_block {
        return false;
    }
    // Wrap any out-of-range write block index inside `ring_blocks`.
    let write_blk = ctx.bits(0, 27, 5) % ring_blocks;
    let ring_addr = ctx.word(7) as usize + write_blk as usize * BLOCK_BYTES;
    let Some(out) = heap_bytes(ring_addr as u32, BLOCK_BYTES) else {
        return false;
    };
    let copy_count = voice.pcm.len().min(SAMPLES_PER_BLOCK);
    let (front, back) = voice.pcm.as_slices();
    let from_front = copy_count.min(front.len());
    let from_back = copy_count - from_front;
    let pairs = out.as_chunks_mut::<2>().0;
    copy_pcm_slice_le(
        &mut pairs[..from_front],
        &front[..from_front],
        &mut voice.trace.peak,
    );
    if from_back > 0 {
        copy_pcm_slice_le(
            &mut pairs[from_front..copy_count],
            &back[..from_back],
            &mut voice.trace.peak,
        );
    }
    if copy_count < SAMPLES_PER_BLOCK {
        pairs[copy_count..].fill([0, 0]);
    }
    voice.pcm.drain(..copy_count);
    voice.trace.produced += SAMPLES_PER_BLOCK / ctx.channel_count();
    commit_ring_write(
        context,
        ring_blocks,
        (write_blk + 1) % ring_blocks,
        hw_mutex,
    );
    true
}

/// Publishes the updated write cursor under `hw_mutex` and checks the LIVE
/// wrapped read cursor so space freed by the mixer mid-decode is never lost.
fn commit_ring_write(
    context: Context,
    ring_blocks: u32,
    next_write: u32,
    hw_mutex: &Mutex<MixerReadStats>,
) {
    let _guard = lock(hw_mutex);
    context.set_field(0, 27, 5, next_write);
    if next_write == context.field(9, 0, 5) % ring_blocks {
        context.set_field(1, 31, 1, 0);
    }
}

/// Decodes one XMA frame from the active input buffer into `voice.pcm`; returns
/// `false` once both input buffers are exhausted.
fn decode_next_frame(ctx: &mut SyncedContext<'_>, voice: &mut Voice) -> bool {
    let valid = ctx.bits(0, 20, 2);
    if voice.ended {
        // The title can refill either input while the context stays enabled.
        // Flush the previous tail once and leave the ring idle until a valid
        // buffer is published. The decoder resets its overlap when flushed.
        if valid == 0 {
            return false;
        }
        voice.clear_exhausted_state();
        if ctx.bits(2, 26, 5) == INPUT_INVALID {
            ctx.write_bits(2, 26, 6, 0);
        }
    }
    let channels = ctx.channel_count();
    let mut current = ctx.bits(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input: what the decoder carries goes to the overlap
            // buffer for the context after this one (the decoder keeps it
            // too, should the title refill this one); without a buffer, the
            // overlap tail, then nothing.
            if let Some(decoder) = &mut voice.decoder
                && !store_overlap_carry(ctx.snapshot(), decoder)
            {
                voice.decoded_tmp.clear();
                decoder.flush(&mut voice.decoded_tmp);
                voice.pcm.extend(&voice.decoded_tmp);
            }
            voice.ended = true;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            ctx.write_bits(2, 26, 5, INPUT_INVALID);
            ctx.write_bits(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        ctx.write_bits(4, 31, 1, current);
        ctx.write_bits(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (ctx.word(5), ctx.bits(0, 0, 12)),
        _ => (ctx.word(6), ctx.bits(1, 0, 12)),
    };
    let Some(data) = heap_bytes(address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
        ctx.write_bits(0, 20 + current, 1, 0);
        return true;
    };
    let mut at = ctx.bits(2, 0, 26) as usize;
    if at < 32 {
        at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
    }
    let Some(frame) = xma::read_frame_into(data, at, &mut voice.packet_buf) else {
        // This input is used up.
        ctx.write_bits(0, 20 + current, 1, 0);
        return true;
    };
    let decoder = voice
        .decoder
        .get_or_insert_with(|| xma::Decoder::new(channels, ctx.sample_rate_hz()));
    voice.decoded_tmp.clear();
    voice.trace.frames += 1;
    if let Err(err) = decoder.decode(&voice.packet_buf, frame.bits, &mut voice.decoded_tmp) {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            let preview_len = voice.packet_buf.len().min(8);
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&voice.packet_buf[..preview_len],
                %err,
                "XMA frame did not decode"
            );
        }
    }
    let mut next = frame.next.unwrap_or(0);
    let loops = ctx.bits(0, 12, 8);
    let loop_end = ctx.bits(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (ctx.bits(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        voice.decoded_tmp.truncate(keep);
        next = ctx.bits(3, 0, 26) as usize;
        if loops != 255 {
            ctx.write_bits(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let drop_count = (voice.skip * channels).min(voice.decoded_tmp.len());
    voice.skip -= drop_count / channels;
    voice.pcm.extend(&voice.decoded_tmp[drop_count..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = ctx.bits(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        ctx.write_bits(0, 20 + current, 1, 0);
    }
    ctx.write_bits(2, 0, 26, next as u32);
    true
}

/// `PEGASUS_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_xma_input(index: u32, snap: HwWordSnapshot) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = pegasus_core::env::var_os("PEGASUS_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| snap.word(w).to_le_bytes()).collect();
    let input = heap_bytes(
        snap.word(5) & !0x7ff,
        snap.bits(0, 0, 12) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(
        dir.join(format!("{n:02}-{index}.xma")),
        input.unwrap_or_default(),
    );
}

/// The ms of `PEGASUS_VOICE_LOG=<ms>`, shared with the Opus decoder's log.
#[cfg(feature = "diagnostics")]
pub(crate) fn voice_log_ms() -> Option<u128> {
    static MS: OnceLock<Option<u128>> = OnceLock::new();
    *MS.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_VOICE_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|ms| *ms != 0)
    })
}

/// `PEGASUS_VOICE_LOG=<ms>`: every `ms`, a line per enabled voice with the
/// samples per channel decoded into its ring and taken from it by the title
/// since it was enabled. A voice heard while these stand still would hold a
/// lip sync clip that follows its play position.
#[cfg(feature = "diagnostics")]
fn log_xma_voice_positions(xma: &Xma) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(ms) = voice_log_ms() else {
        return;
    };
    {
        let mut last = lock(&LAST);
        if last.is_some_and(|t| t.elapsed().as_millis() < ms) {
            return;
        }
        *last = Some(Instant::now());
    }
    for (idx, chan) in xma.channels.iter().enumerate() {
        if chan.phase.load(Ordering::Acquire) == PHASE_IDLE {
            continue;
        }
        let Some(context) = xma.context(idx as u32) else {
            continue;
        };
        let voice_guard = lock(&chan.voice_mutex);
        let Some(voice) = voice_guard.as_ref() else {
            continue;
        };
        let (stats, snap) = {
            let hw_guard = lock(&chan.hw_mutex);
            (*hw_guard, context.capture_words(&hw_guard))
        };
        let taken_samples = stats.blocks_read * SAMPLES_PER_BLOCK / snap.channel_count();
        tracing::info!(
            index = idx,
            ms = voice.trace.since.elapsed().as_millis(),
            produced = voice.trace.produced,
            taken = taken_samples,
            read_bit = snap.bits(2, 0, 26),
            ended = voice.ended,
            "XMA voice position"
        );
    }
}

/// Single-atomic 3-state wake protocol for the XMA background worker:
/// - `WORKER_ACTIVE`: running a round-robin decode pass
/// - `WORKER_NOTIFIED`: new work arrived; loop immediately instead of parking
/// - `WORKER_SLEEPING`: parked; waker must issue `Thread::unpark`
const WORKER_ACTIVE: u8 = 0;
const WORKER_NOTIFIED: u8 = 1;
const WORKER_SLEEPING: u8 = 2;

/// Spawns the background XMA decode thread on first use and wakes it when
/// voices are enabled or read positions advance. Thread priority defaults to
/// Above Normal (`+1`, configurable via `PEGASUS_XMA_PRIORITY=-2..=2`) so GPU
/// command-list workers on 8-core CPUs cannot starve audio output rings.
fn wake_decoder() {
    static DECODER_THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
    static WAKE_STATE: AtomicU8 = AtomicU8::new(WORKER_ACTIVE);

    let worker = DECODER_THREAD.get_or_init(|| {
        let prio = pegasus_core::env::var("PEGASUS_XMA_PRIORITY")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .map_or(1, |val| val.clamp(-2, 2));
        tracing::info!(
            prio,
            "XMA worker priority configured (PEGASUS_XMA_PRIORITY)"
        );
        std::thread::Builder::new()
            .name("pegasus-xma-worker".into())
            .spawn(move || {
                #[cfg(windows)]
                if prio != 0 {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread as win_current_thread,
                        SetThreadPriority as win_set_thread_prio,
                    };
                    // SAFETY: adjusts scheduling priority of this worker thread only.
                    unsafe { win_set_thread_prio(win_current_thread(), prio) };
                }
                let mut active_queue: Vec<u32> = Vec::new();
                loop {
                    WAKE_STATE.store(WORKER_ACTIVE, Ordering::SeqCst);
                    #[cfg(feature = "diagnostics")]
                    log_xma_voice_positions(&xma());
                    xma().run_round_robin_pass(&mut active_queue);
                    // Only park if no wake arrived during the decode pass.
                    if WAKE_STATE
                        .compare_exchange(
                            WORKER_ACTIVE,
                            WORKER_SLEEPING,
                            Ordering::SeqCst,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
                        std::thread::park_timeout(std::time::Duration::from_millis(2));
                        let _ = WAKE_STATE.compare_exchange(
                            WORKER_SLEEPING,
                            WORKER_ACTIVE,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        );
                    }
                }
            })
            .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
    });

    if WAKE_STATE.swap(WORKER_NOTIFIED, Ordering::SeqCst) == WORKER_SLEEPING {
        worker.unpark();
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for idx in 0..xma.channels.len() as u32 {
                if word(idx as usize / 32).unwrap_or(0) & (1 << (idx % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(idx),
                        _ => xma.disable(idx),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

/// Past the methods we know: a newer title's.
extern "system" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "audio coprocessor method not implemented"
    );
    E_NOTIMPL
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
    /// So that a method a newer title adds logs instead of jumping into
    /// whatever follows the table.
    spare: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if let Some(mask) = (command < 64).then(|| 1u64 << command) {
        let already = SEEN.load(Ordering::Relaxed) & mask != 0;
        if !already && (SEEN.fetch_or(mask, Ordering::Relaxed) & mask == 0) {
            tracing::info!(command, "first coprocessor command of this kind");
        }
    }
    let mut state = state(this);
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if xma_command(command, word) => {}
        // shortcut: context updates and the other SHAPE units' commands are
        // acknowledged but not carried out; add them when a title sends
        // them (each kind is logged once above).
        _ => {}
    }
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    if notification != 0
        && let Some(word) = heap_unmap(notification)
    {
        // SAFETY: a u32 in a heap block, which the title reads as volatile.
        unsafe { word.cast::<u32>().write_volatile(1) };
    }
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuHeapGetState),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_in_audio_pinning_flag_parsing() {
        for off_case in [
            None,
            Some(""),
            Some("0"),
            Some(" off "),
            Some("False"),
            Some("FALSE"),
        ] {
            assert!(
                !parse_opt_in_flag(off_case),
                "expected false for {off_case:?}"
            );
        }
        for on_case in [Some("1"), Some("on"), Some("TRUE"), Some(" yes ")] {
            assert!(parse_opt_in_flag(on_case), "expected true for {on_case:?}");
        }
    }

    #[test]
    fn the_coprocessor_table_has_room_after_its_last_method() {
        let bytes = size_of::<AcpMethods>();
        assert!(bytes >= (6 + 8) * 8, "{bytes} bytes of table");
        let table = std::ptr::from_ref(&ACP_METHODS).cast::<*const ()>();
        let mut seen = Vec::new();
        for index in 6..6 + 8 {
            // SAFETY: a `repr(C)` table of function pointers, of at least this many.
            let entry = unsafe { table.add(index).read() };
            assert!(!entry.is_null(), "entry {index}");
            assert!(!seen.contains(&entry), "entry {index} repeats");
            seen.push(entry);
            type Spare = extern "system" fn(*mut Acp) -> HRESULT;
            // SAFETY: a spare entry, which takes the object and returns a result.
            let spare: Spare = unsafe { std::mem::transmute(entry) };
            assert_eq!(
                spare(std::ptr::null_mut()),
                crate::modules::xasync::E_NOTIMPL
            );
        }
    }

    #[test]
    fn heap_maps_every_byte_of_a_block() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
        assert!(apu != 0 && apu.is_multiple_of(128));
        let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
        assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
        assert!(ApuIsVirtualAddressValid(ptr, 128));
        assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
        ApuFree(ptr);
        assert_eq!(ApuMapVirtualAddress(ptr), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
    }

    /// The context arrays and the heap exist once per process: tests that
    /// allocate from them run one at a time (a concurrent allocation could
    /// take a freed range a test expects back).
    static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn heap_reuses_freed_addresses() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut a, mut b, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
        assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
        ApuFree(a);
        assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
        // The freed range is free again, whichever part `c` took.
        assert!(
            lock(&HEAP)
                .free
                .iter()
                .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
                || apu_c == apu_a
        );
        assert_eq!(
            ApuMapApuAddress(apu_b + 8),
            b.cast::<u8>().wrapping_add(8).cast()
        );
        assert!(ApuMapApuAddress(0).is_null());
        assert_eq!(
            ApuCreateHeap(64 << 20, 0),
            0x8ACA_0001_u32 as i32,
            "too late"
        );
        ApuFree(b);
        ApuFree(c);
    }

    /// The state of each heap counts what was allocated from it. (Other
    /// tests share the heap, so the counts are lower bounds.)
    #[test]
    fn heap_state_counts_each_heap() {
        let mut ptr = std::ptr::null_mut();
        assert_eq!(ApuAlloc(&mut ptr, std::ptr::null_mut(), 100, 64, 2), S_OK);
        let mut state = ApuHeapState::default();
        assert_eq!(ApuHeapGetState(&mut state, 2), S_OK);
        assert!(
            state.allocations >= 1 && state.bytes_allocated >= 100,
            "{state:?}"
        );
        assert_eq!(ApuHeapGetState(&mut state, 3), E_INVALIDARG);
        assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
        assert_eq!(size_of::<ApuHeapState>(), 20);
        ApuFree(ptr);
    }

    /// Two packets of three silent mono frames each: a fixed one-subframe
    /// layout, no transmitted coefficients.
    fn silent_stream() -> Vec<u8> {
        let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
        let mut put = |at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for packet in 0..2 {
            let base = packet * xma::PACKET_BYTES * 8;
            put(base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(at, 31, 15); // length
                put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
                put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
            }
        }
        data
    }

    fn snapshot_channel(idx: u32) -> HwWordSnapshot {
        let guard = xma();
        let hw_lock = lock(&guard.channels[idx as usize].hw_mutex);
        guard
            .context(idx)
            .expect("valid channel")
            .capture_words(&hw_lock)
    }

    fn write_channel_bits(idx: u32, word: usize, shift: u32, width: u32, val: u32) {
        let guard = xma();
        let _hw_lock = lock(&guard.channels[idx as usize].hw_mutex);
        guard
            .context(idx)
            .expect("valid channel")
            .set_field(word, shift, width, val);
    }

    fn build_idle_voice(pcm: VecDeque<i16>, ended: bool) -> Voice {
        Voice::from_pcm_queue(pcm, ended)
    }

    fn build_queued_voice(blocks: usize, ended: bool) -> Voice {
        let samples = std::iter::repeat_n(0i16, blocks * SAMPLES_PER_BLOCK).collect();
        Voice::from_pcm_queue(samples, ended)
    }

    /// Concurrent decode and mixer read stress test: verifies lock-split
    /// synchronization produces frames while advancing read pointers safely.
    #[test]
    fn concurrent_decode_and_mixer_reads_stay_synchronized() {
        const STRESS_STEPS: usize = 1000;
        let _serial = lock(&CONTEXT_TESTS);
        let mut raw_words = [0u32; 16];
        let (mut in_mem, mut in_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut in_mem, &mut in_apu, 0x1000, 0x800, 1), S_OK);
        let packets = silent_stream();
        // SAFETY: `in_mem` holds both 2 KiB packets.
        unsafe { std::ptr::copy_nonoverlapping(packets.as_ptr(), in_mem.cast(), packets.len()) };
        let (mut ring_mem, mut ring_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut ring_mem, &mut ring_apu, 4 * BLOCK_BYTES as u32, 256, 2),
            S_OK
        );

        let engine = std::sync::Arc::new(Xma {
            array: raw_words.as_mut_ptr() as usize,
            channels: vec![XmaChannel {
                voice_mutex: Mutex::new(Some(build_queued_voice(0, false))),
                hw_mutex: Mutex::new(MixerReadStats::default()),
                phase: AtomicU8::new(PHASE_RUNNING),
            }],
        });
        let hw = engine.context(0).unwrap();
        hw.set(0, 2 | (20 << 12) | (1 << 20) | (4 << 22));
        hw.set(1, (1 << 31) | (3 << 27));
        hw.set(2, 32);
        hw.set(3, 32);
        hw.set(4, 63);
        hw.set(5, in_apu);
        hw.set(7, ring_apu);

        let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
        let worker_engine = std::sync::Arc::clone(&engine);
        let worker_gate = std::sync::Arc::clone(&gate);
        let decode_worker = std::thread::spawn(move || {
            worker_gate.wait();
            let mut active_list = Vec::new();
            for _ in 0..STRESS_STEPS {
                worker_engine.run_round_robin_pass(&mut active_list);
                #[cfg(feature = "diagnostics")]
                log_xma_voice_positions(&worker_engine);
                std::thread::yield_now();
            }
        });
        gate.wait();
        for _ in 0..STRESS_STEPS {
            engine.advance_read(0, 1);
            std::thread::yield_now();
        }
        decode_worker.join().unwrap();
        assert_eq!(lock(&engine.channels[0].hw_mutex).blocks_read, STRESS_STEPS);
        assert!(
            lock(&engine.channels[0].voice_mutex)
                .as_ref()
                .unwrap()
                .trace
                .frames
                > 0
        );
        ApuFree(in_mem);
        ApuFree(ring_mem);
    }

    #[test]
    fn synced_context_merges_only_modified_bitfields() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut raw_words = [0u32; 16];
        let engine = Xma {
            array: raw_words.as_mut_ptr() as usize,
            channels: vec![XmaChannel::default()],
        };
        let hw = engine.context(0).unwrap();
        hw.set(0, 2 | (1 << 20) | (4 << 22) | (3 << 27));
        // 48 kHz stereo with writable bit initially 0 (ring full).
        hw.set(
            1,
            3 | (2 << 12) | (5 << 17) | (2 << 24) | (3 << 27) | (1 << 29),
        );

        let mut synced = SyncedContext::acquire(hw, &engine.channels[0].hw_mutex);
        // Mixer advances read pointer concurrently while snapshot is live.
        engine.advance_read(0, 1);
        {
            let _hw_guard = lock(&engine.channels[0].hw_mutex);
            hw.set_field(0, 0, 12, 9);
            hw.set_field(0, 27, 5, 2);
        }
        // Decoder clears input-0 valid bit; unrelated live updates must survive.
        synced.write_bits(0, 20, 1, 0);
        let merged = hw.capture_words(&lock(&engine.channels[0].hw_mutex));
        assert_eq!(synced.channel_count(), 2);
        assert_eq!(synced.sample_rate_hz(), 48_000);
        assert_eq!(synced.bits(1, 0, 12), 3);
        assert_eq!(synced.bits(1, 12, 2), 2);
        assert_eq!(synced.bits(1, 17, 3), 5);
        assert_eq!(synced.bits(1, 24, 3), 2);
        assert_eq!(synced.bits(1, 31, 1), 0);
        assert_eq!(merged.bits(1, 31, 1), 1);
        assert_eq!(merged.bits(9, 0, 5), 1);
        assert_eq!(merged.bits(0, 20, 1), 0);
        assert_eq!(merged.bits(0, 0, 12), 9);
        assert_eq!(merged.bits(0, 27, 5), 2);
    }

    #[test]
    fn commit_ring_write_checks_live_read_cursor() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut raw_words = [0u32; 16];
        let engine = Xma {
            array: raw_words.as_mut_ptr() as usize,
            channels: vec![XmaChannel::default()],
        };
        let hw = engine.context(0).unwrap();
        hw.set(0, (4 << 22) | (3 << 27));
        hw.set(1, 1 << 31);
        let hw_mu = &engine.channels[0].hw_mutex;
        let snap = SyncedContext::acquire(hw, hw_mu);
        assert_eq!(snap.bits(9, 0, 5), 0);

        // Mixer frees block 0 during decode; committing write=0 keeps ring writable.
        engine.advance_read(0, 1);
        commit_ring_write(hw, 4, 0, hw_mu);
        let after_one = hw.capture_words(&lock(hw_mu));
        assert_eq!(
            (
                after_one.bits(0, 27, 5),
                after_one.bits(9, 0, 5),
                after_one.bits(1, 31, 1)
            ),
            (0, 1, 1)
        );

        // Once live read wraps back to 0, committing write=0 marks ring full.
        engine.advance_read(0, 3);
        commit_ring_write(hw, 4, 0, hw_mu);
        assert_eq!(hw.capture_words(&lock(hw_mu)).bits(1, 31, 1), 0);
    }

    #[test]
    fn mixer_advance_read_never_blocks_on_voice_mutex() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut raw_words = [0u32; 16];
        let engine = std::sync::Arc::new(Xma {
            array: raw_words.as_mut_ptr() as usize,
            channels: vec![XmaChannel::default()],
        });
        let hw = engine.context(0).unwrap();
        hw.set(0, 4 << 22);

        let held_voice = lock(&engine.channels[0].voice_mutex);
        let mixer_engine = std::sync::Arc::clone(&engine);
        let (tx, rx) = std::sync::mpsc::channel();
        let mixer_thread = std::thread::spawn(move || {
            mixer_engine.advance_read(0, 1);
            tx.send(()).expect("notify test thread");
        });
        let finished = rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
        drop(held_voice);
        mixer_thread.join().unwrap();
        assert!(finished, "mixer blocked on voice_mutex");
        assert_eq!(hw.field(9, 0, 5), 1);
        assert_eq!(hw.field(1, 31, 1), 1);
        assert_eq!(lock(&engine.channels[0].hw_mutex).blocks_read, 1);
    }

    #[test]
    fn round_robin_scheduler_limits_each_voice_to_one_block_per_turn() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut raw_words = [0u32; 32];
        let engine = std::sync::Arc::new(Xma {
            array: raw_words.as_mut_ptr() as usize,
            channels: (0..2)
                .map(|_| XmaChannel {
                    voice_mutex: Mutex::new(Some(build_queued_voice(4, true))),
                    hw_mutex: Mutex::new(MixerReadStats::default()),
                    phase: AtomicU8::new(PHASE_RUNNING),
                })
                .collect(),
        });
        let mut rings = Vec::new();
        for ch_idx in 0..2u32 {
            let (mut ring_ptr, mut ring_apu) = (std::ptr::null_mut(), 0);
            assert_eq!(
                ApuAlloc(&mut ring_ptr, &mut ring_apu, 4 * BLOCK_BYTES as u32, 256, 2),
                S_OK
            );
            rings.push(ring_ptr);
            let hw = engine.context(ch_idx).unwrap();
            hw.set(0, 4 << 22);
            hw.set(1, 1 << 31);
            hw.set(7, ring_apu);
        }

        // Hold channel 1's lock so the scheduler pauses after emitting channel 0's first block.
        let ch1_guard = lock(&engine.channels[1].voice_mutex);
        let sched = std::sync::Arc::clone(&engine);
        let worker = std::thread::spawn(move || sched.run_round_robin_pass(&mut Vec::new()));
        let limit = Instant::now() + std::time::Duration::from_secs(5);
        let observed = loop {
            let emitted = engine.channels[0]
                .voice_mutex
                .try_lock()
                .ok()
                .and_then(|guard| guard.as_ref().map(|voice| voice.trace.produced));
            if emitted.is_some_and(|n| n > 0) || Instant::now() >= limit {
                break emitted;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        drop(ch1_guard);
        worker.join().unwrap();
        for ptr in rings {
            ApuFree(ptr);
        }
        assert_eq!(observed, Some(SAMPLES_PER_BLOCK));
    }

    /// A read block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
    /// pass ends. It used to fill the ring for good, holding the voice.
    #[test]
    fn xma_read_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last, and read block 6.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 0x20);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 6);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().run_round_robin_pass(&mut Vec::new());
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            write_channel_bits(1, 1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let snap = snapshot_channel(1);
        let (write, writable) = (snap.bits(0, 27, 5), snap.bits(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
        assert_eq!((write, writable), (2, 0));
        assert!(ring[..0x200].iter().all(|&b| b == 0));
        assert!(ring[0x200..].iter().all(|&b| b == 0x55));
    }

    /// A write block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
    /// used to write block 6 first, past the ring's end.
    #[test]
    fn xma_write_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x800, 0x100, 2),
            S_OK
        );
        // SAFETY: the allocation was just made: the ring (four blocks) and a guard
        // area after it, which the pass must not touch.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x800) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last; write block 6, read block 1.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 0x20);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 1u32);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().run_round_robin_pass(&mut Vec::new());
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            write_channel_bits(1, 1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let snap = snapshot_channel(1);
        let (write, writable) = (snap.bits(0, 27, 5), snap.bits(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
        // nothing past the ring.
        assert_eq!((write, writable), (1, 0));
        assert!(
            ring[0x400..].iter().all(|&b| b == 0x55),
            "written past the ring"
        );
        let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
        assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
        assert!(block(1).iter().all(|&b| b == 0x55));
    }

    #[test]
    fn xma_contexts_decode_into_their_output_rings() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As the title sets one up: two packets, input 0 valid, a ring of
        // four blocks, writable, 48 kHz mono, reading from the first frame.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        xma().run_round_robin_pass(&mut Vec::new());
        // Full: all four blocks written (silence), the write block wrapped
        // onto the read block, and the ring no longer writable.
        assert_eq!(snapshot_channel(1).bits(0, 27, 5), 0);
        assert_eq!(snapshot_channel(1).bits(1, 31, 1), 0);
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        assert!(ring.iter().all(|&b| b == 0));

        // Read four blocks at a time until the input has run out and the
        // ring keeps room (the decoding thread may fill it too).
        for _ in 0..20 {
            submit(ADVANCE_XMA_READ, &[1, 4]);
            xma().run_round_robin_pass(&mut Vec::new());
            let snap = snapshot_channel(1);
            if snap.bits(2, 31, 1) == 1 && snap.bits(1, 31, 1) == 1 {
                break;
            }
        }
        // Six frames and the flushed tail: 3,328 samples, 26 blocks.
        let emitted = |x: &Xma| {
            lock(&x.channels[1].voice_mutex)
                .as_ref()
                .map(|v| v.trace.produced)
        };
        assert_eq!(emitted(&xma()), Some(26 * SAMPLES_PER_BLOCK));
        assert_eq!(snapshot_channel(1).bits(0, 20, 2), 0);
        assert_eq!(snapshot_channel(1).bits(2, 26, 5), INPUT_INVALID);

        // A count near `u32::MAX` wraps the read block like any other
        // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
        // used to overflow.
        write_channel_bits(1, 9, 0, 5, 3);
        submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
        assert_eq!(snapshot_channel(1).bits(9, 0, 5), 2);

        // Refill input buffer 1 without disabling the context: must clear exhaustion flags and decode.
        {
            let guard = xma();
            let _hw_lock = lock(&guard.channels[1].hw_mutex);
            let hw_ch = guard.context(1).expect("channel 1");
            hw_ch.set(6, input_apu);
            hw_ch.set_field(1, 0, 12, 2);
            hw_ch.set_field(0, 21, 1, 1);
        }
        xma().run_round_robin_pass(&mut Vec::new());
        assert!(emitted(&xma()).unwrap() > 26 * SAMPLES_PER_BLOCK);
        let refilled_snap = snapshot_channel(1);
        assert_eq!(refilled_snap.bits(4, 31, 1), 1);
        assert_eq!(refilled_snap.bits(2, 26, 6), 0);

        submit(DISABLE_XMA, &[1]);
        assert_eq!(emitted(&xma()), None);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    fn make_overlap_snapshot(overlap_apu: u32) -> HwWordSnapshot {
        let mut raw = [0u32; 16];
        raw[1] = 3 << 27;
        raw[8] = overlap_apu;
        HwWordSnapshot(raw)
    }

    /// Overlap buffers stash carries in the host cache via a 16-byte ticket
    /// so consecutive contexts resume seamlessly across both shared and copied
    /// overlap buffers, once per ticket.
    #[test]
    fn overlap_carry_tickets_resume_across_shared_and_copied_buffers() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut in_mem, mut in_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut in_mem, &mut in_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: `in_mem` is 4 KiB.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), in_mem.cast(), stream.len()) };
        let (mut ovl_mem, mut ovl_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ovl_mem, &mut ovl_apu, 0x100, 0x80, 2), S_OK);
        // SAFETY: newly allocated 256-byte buffer filled with guard pattern.
        unsafe { ovl_mem.cast::<u8>().write_bytes(0x55, 0x100) };

        let mut raw_words = [0u32; 16];
        let hw = Context(raw_words.as_mut_ptr());
        hw.set(0, 2 | (1 << 20) | (4 << 22));
        hw.set(1, (1 << 31) | (3 << 27));
        hw.set(2, 32);
        hw.set(5, in_apu);
        hw.set(8, ovl_apu);
        let mut voice = build_idle_voice(VecDeque::new(), false);
        let hw_mu = Mutex::new(MixerReadStats::default());
        let mut synced = SyncedContext::acquire(hw, &hw_mu);
        for _ in 0..32 {
            if !decode_next_frame(&mut synced, &mut voice) || voice.ended {
                break;
            }
        }
        assert!(voice.ended);
        assert_eq!(voice.pcm.len(), 6 * xma::FRAME_SAMPLES);
        // SAFETY: 256-byte overlap buffer is live.
        let stamped = unsafe { std::slice::from_raw_parts(ovl_mem.cast::<u8>(), 0x100) }.to_vec();
        assert_eq!((&stamped[..4], stamped[4]), (&OVERLAP_MAGIC[..], 1));
        assert!(stamped[OVERLAP_TICKET_LEN..].iter().all(|&b| b == 0x55));

        let next_snap = make_overlap_snapshot(ovl_apu);
        assert!(take_overlap_carry(next_snap, 1, next_snap.sample_rate_hz()).is_some());
        assert!(take_overlap_carry(next_snap, 1, next_snap.sample_rate_hz()).is_none());

        // Channel mismatch must reject the ticket without consuming it.
        assert!(store_overlap_carry(
            synced.snapshot(),
            voice.decoder.as_ref().unwrap()
        ));
        assert!(take_overlap_carry(next_snap, 2, 48_000).is_none());

        // Copying the 256-byte buffer transfers the ticket to a new buffer address.
        let (mut dup_mem, mut dup_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut dup_mem, &mut dup_apu, 0x100, 0x80, 2), S_OK);
        // SAFETY: both buffers are 256 bytes.
        unsafe { std::ptr::copy_nonoverlapping(ovl_mem.cast::<u8>(), dup_mem.cast::<u8>(), 0x100) };
        let dup_snap = make_overlap_snapshot(dup_apu);
        assert!(take_overlap_carry(dup_snap, 1, dup_snap.sample_rate_hz()).is_some());

        ApuFree(in_mem);
        ApuFree(ovl_mem);
        ApuFree(dup_mem);
    }

    /// Exceeding `MAX_OVERLAP_CARRIES` evicts the oldest entry and invalidates
    /// its ticket cleanly without touching newer entries.
    #[test]
    fn overlap_carry_cache_evicts_oldest_and_fails_closed() {
        let _serial = lock(&CONTEXT_TESTS);
        let dec = xma::Decoder::new(1, 48_000);
        let (mut buf_old, mut apu_old) = (std::ptr::null_mut(), 0);
        let (mut buf_new, mut apu_new) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut buf_old, &mut apu_old, 0x100, 0x80, 2), S_OK);
        assert_eq!(ApuAlloc(&mut buf_new, &mut apu_new, 0x100, 0x80, 2), S_OK);
        clear_overlap_carries();

        let snap_old = make_overlap_snapshot(apu_old);
        let snap_new = make_overlap_snapshot(apu_new);
        assert!(store_overlap_carry(snap_old, &dec));
        for _ in 0..MAX_OVERLAP_CARRIES {
            // SAFETY: clear marker so each store inserts a distinct carry entry.
            unsafe { buf_new.cast::<u8>().write_bytes(0, OVERLAP_TICKET_LEN) };
            assert!(store_overlap_carry(snap_new, &dec));
        }
        assert_eq!(lock(&OVERLAP_CARRIES).entries.len(), MAX_OVERLAP_CARRIES);

        let before = lock(&OVERLAP_CARRIES).entries.len();
        assert!(take_overlap_carry(snap_old, 1, 48_000).is_none());
        // SAFETY: `buf_old` is live.
        let cleared_magic = unsafe { std::slice::from_raw_parts(buf_old.cast::<u8>(), 4) };
        assert_eq!(cleared_magic, [0; 4]);
        assert_eq!(lock(&OVERLAP_CARRIES).entries.len(), before);

        assert!(take_overlap_carry(snap_new, 1, 48_000).is_some());
        assert!(take_overlap_carry(snap_new, 1, 48_000).is_none());
        clear_overlap_carries();
        ApuFree(buf_old);
        ApuFree(buf_new);
    }

    #[test]
    fn releasing_shape_contexts_purges_overlap_carry_cache() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut req = ShapeContexts {
            counts: [0, 0, 0, 0, 2, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut req), S_OK);
        let (mut buf, mut buf_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut buf, &mut buf_apu, 0x100, 0x80, 2), S_OK);
        let snap = make_overlap_snapshot(buf_apu);
        assert!(store_overlap_carry(snap, &xma::Decoder::new(1, 48_000)));
        assert!(!lock(&OVERLAP_CARRIES).entries.is_empty());

        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(lock(&OVERLAP_CARRIES).entries.is_empty());
        assert!(take_overlap_carry(snap, 1, 48_000).is_none());
        ApuFree(buf);
    }

    /// A loop over the first two frames, which ends after the second
    /// frame's second subframe and starts two subframes into the first.
    /// Each end of the loop is cut in its own frame.
    #[test]
    fn a_loop_skips_subframes_of_its_first_frame() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

        // Frames start at bits 32, 63 and 94 of each packet.
        let (first, second, third) = (32, 63, 94);
        let (end_subframe, skip_subframes) = (1, 2);
        let mut raw_words = [0u32; 16];
        let context = Context(raw_words.as_mut_ptr());
        // Two packets, one loop, input 0 valid; 48 kHz mono.
        context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
        context.set(
            1,
            1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
        );
        context.set(2, first);
        context.set(3, first);
        context.set(4, second);
        context.set(5, input_apu);
        let mut voice = build_idle_voice(VecDeque::new(), false);
        let hw_mu = Mutex::new(MixerReadStats::default());
        let mut synced = SyncedContext::acquire(context, &hw_mu);
        let mut run_frame = |expect_next: u32| {
            let prev_len = voice.pcm.len();
            assert!(decode_next_frame(&mut synced, &mut voice));
            assert_eq!(context.field(2, 0, 26), expect_next);
            voice.pcm.len() - prev_len
        };
        let subframe = xma::SUBFRAME_SAMPLES;
        // Before the loop: the first frame whole.
        assert_eq!(run_frame(second), 4 * subframe);
        // The loop's last frame: its first two subframes, then back.
        assert_eq!(run_frame(first), 2 * subframe, "the loop's last frame");
        assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
        // The loop's first frame again: without its first two subframes.
        assert_eq!(run_frame(second), 2 * subframe, "the loop's first frame");
        // No loops left: both frames whole, and on to the third.
        assert_eq!(run_frame(third), 4 * subframe);
        ApuFree(input);
    }

    #[test]
    fn full_message_queues_count_drops() {
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 16, 2), S_OK);
        let mask = COMMAND_COMPLETED;
        assert_eq!(
            (m.submit)(
                acp,
                REGISTER_MESSAGES,
                0,
                u32::MAX,
                (&raw const mask).cast(),
                0
            ),
            S_OK
        );
        for id in 1..=4 {
            assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
        }
        assert_eq!((m.message_count)(acp), 2);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
        assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
        assert!((m.pop_message)(acp, &mut message));
        let dropped = message.dropped;
        assert_eq!(dropped, 2);
        (m.release)(acp);
    }

    #[test]
    fn startup_as_fmod_does_it() {
        let _serial = lock(&CONTEXT_TESTS);
        // Context arrays: rate conversion, DMA and XMA.
        let mut request = ShapeContexts {
            counts: [0x200, 0, 0, 0x400, 0x200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(size_of::<ShapeContexts>(), 0x60);
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let arrays = request.arrays;
        assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
        assert!(arrays[1].is_null());
        // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
        unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

        // Connect, register every message but frame starts, then wait for
        // the registration to be acknowledged.
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
        let mask = 0xfe_u32;
        let data = (&raw const mask).cast();
        assert_eq!(
            (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
            S_OK
        );
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message));
        let (kind, dropped) = (message.kind, message.dropped);
        assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
        assert_eq!(
            u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
            1
        );
        assert!(!(m.pop_message)(acp, &mut message));
        assert_eq!((m.disconnect)(acp), S_OK);
        assert_eq!((m.message_count)(acp), 1, "disconnected");
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    #[test]
    fn process_one_block_handles_wrapped_pcm_deque_and_tracks_peak() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ring_mem, mut ring_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut ring_mem, &mut ring_apu, 0x400, 0x100, 2),
            S_OK
        );

        let mut raw_words = [0u32; 16];
        let hw = Context(raw_words.as_mut_ptr());
        hw.set(0, 2 << 22);
        hw.set(1, (1 << 31) | (3 << 27));
        hw.set(7, ring_apu);
        hw.set(9, 1u32);

        // Force VecDeque internal wrap-around so both `as_slices()` halves are non-empty.
        let mut deque = VecDeque::with_capacity(SAMPLES_PER_BLOCK + 16);
        let shift_n = deque.capacity() - 32;
        for _ in 0..shift_n {
            deque.push_back(0i16);
        }
        for idx in 0..16i16 {
            deque.push_back((idx - 64) * 10);
        }
        for _ in 0..shift_n {
            let _ = deque.pop_front();
        }
        for idx in 16i16..(SAMPLES_PER_BLOCK as i16) {
            deque.push_back((idx - 64) * 10);
        }
        let (front, back) = deque.as_slices();
        assert!(!front.is_empty() && !back.is_empty());

        let mut voice = build_idle_voice(deque, true);
        let hw_mu = Mutex::new(MixerReadStats::default());
        assert!(process_one_block(hw, &mut voice, &hw_mu));
        assert_eq!((voice.pcm.len(), voice.trace.peak), (0, 640));

        // SAFETY: `ring_mem` contains at least one 256-byte output block.
        let block_bytes = unsafe { std::slice::from_raw_parts(ring_mem.cast::<u8>(), BLOCK_BYTES) };
        for (idx, pair) in block_bytes.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(i16::from_le_bytes(*pair), ((idx as i16) - 64) * 10);
        }
        ApuFree(ring_mem);
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod console_abi {
    use super::*;

    #[test]
    fn verify_console_audio_struct_layouts() {
        assert_layout!(ShapeContexts, 96, { counts: 0, arrays: 24, apu: 72 });
        assert_layout!(Message, 28, { kind: 0, dropped: 4, usec: 8, data: 12 });
    }
}
