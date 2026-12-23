//! Where the title meets the console's acceleration-structure builder, `XboxBvhBuilder.dll`.
//!
//! The title reaches the builder in two ways, and both are taken over here:
//!
//! - Four imports (prebuild sizes, batched build, batched rehydrate, copy). `apps/pegasus`
//!   (`run.rs`) rewrites them to [`prebuild`], [`build`], [`rehydrate`] and [`copy`], which hand
//!   the work to the host's own ray tracing in `crate::rt`. Prebuild falls back to the DLL when
//!   the host cannot answer; the other three never call the DLL, so only its constructor,
//!   destructor and `Set64BitMortonCodes` still run.
//! - Two title functions that hand out and take back structure memory,
//!   `xmem_alloc_wc_256_or_break` and `xmem_free_bvh`. `apps/pegasus` (`hooks.rs`) detours them
//!   to [`structure_block`] and [`structure_freed`]. With host ray tracing a block is a host
//!   buffer named by its GPU address, so the title's arena allocator carves GPU addresses and
//!   every size it keeps is the host's. Without it the title's own functions run.
//!
//! The imports and the detours go in together or not at all; [`now_hooked`] marks that moment.
//! Until then [`hooked`] is false, no host structure is built and shader views of structures
//! resolve to nothing.
//!
//! Title memory is read in process (`crate::safecopy`, then `crate::host::read_into` for a page
//! that faults). This file must not grow its own system-call reads: they used to fire on every
//! structure build.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::descriptor::View;
use crate::rt as host_rt;

// ---------------------------------------------------------------------------------------------
// Hook state
// ---------------------------------------------------------------------------------------------

/// True once the imports and the memory detours are all in place.
static PLACED: AtomicBool = AtomicBool::new(false);

/// The DLL's own prebuild entry point, taken from the import before it was rewritten.
static DLL_PREBUILD: AtomicUsize = AtomicUsize::new(0);

/// The DLL's prebuild entry point, as the title calls it.
type PrebuildFn = extern "system" fn(usize, *const u8, *const u8, *mut u8);

/// Whether the builder calls are routed here; host structures are built only then.
#[rustfmt::skip]
pub(crate) fn hooked() -> bool { PLACED.load(Ordering::Relaxed) }

/// Called by `apps/pegasus` after it detoured the two memory functions and rewrote the imports.
/// `dll_entry` is the DLL's prebuild, kept for when the host has no answer.
pub fn now_hooked(dll_entry: usize) {
    // The fallback must be visible before any caller can see the hooks as placed.
    DLL_PREBUILD.store(dll_entry, Ordering::Release);
    PLACED.store(true, Ordering::Release);
    tracing::info!(
        "acceleration-structure builder: prebuild, build, rehydrate and copy now go to the host, \
         and structure memory is allocated and freed through it while host ray tracing is available"
    );
}

// ---------------------------------------------------------------------------------------------
// Reading title memory
// ---------------------------------------------------------------------------------------------

/// Addresses below this are never title data (null page, or a global not known for this build).
const LOWEST_TITLE_ADDRESS: u64 = 0x10000;

/// Fills `out` from title memory at `at`. Tries the fault-guarded in-process copy first and only
/// falls back to the host reader when a page is not mapped for it.
fn fetch(at: u64, out: &mut [u8]) -> bool {
    if at < LOWEST_TITLE_ADDRESS {
        return false;
    }
    let src = at as *const u8;
    crate::safecopy::copy_known(src, out.as_mut_ptr(), out.len())
        || crate::host::read_into(src, out)
}

fn title_u32(at: u64) -> Option<u32> {
    let mut b = [0u8; 4];
    fetch(at, &mut b).then(|| u32::from_le_bytes(b))
}

fn title_u64(at: u64) -> Option<u64> {
    let mut b = [0u8; 8];
    fetch(at, &mut b).then(|| u64::from_le_bytes(b))
}

// ---------------------------------------------------------------------------------------------
// The console's packed index format
// ---------------------------------------------------------------------------------------------
//
// Geometry with index format 53 points at a packed stream the builder's triangle loaders
// understand. Layout:
//   header, 12 bytes: dword 0 bits 0..17 = number of 16-byte block records,
//                     dword 1            = number of triangles
//   block records, 16 bytes each
//   one dword per triangle
//   16-bit indices
// A block record places its indices at a 16-bit-element offset built from bit 14 of its first
// dword (as bit 16) and the low 16 bits of its second dword; a triangle's dword may then reach a
// further 254 bytes.

const PACKED_HEADER: u64 = 12;
const PACKED_RECORD: u64 = 16;
/// Records looked at to find the furthest one; beyond this the stream is not inspected.
const PACKED_RECORDS_READ: u64 = 4096;
/// Element offset assumed when the records cannot be read: the largest one can encode.
const PACKED_UNKNOWN_REACH: u64 = 0x1FFFF;
/// Added after the furthest block's indices: 256 bytes for a triangle's reach of up to 254 bytes,
/// and 4 more.
const PACKED_TAIL: u64 = 256 + 4;

/// Length in bytes of the packed index stream at `ib`, so the whole stream can be copied.
/// Returns 0 when the header cannot be read. A piece address is first mapped to its system copy
/// (`crate::pieces`).
pub(crate) fn packed_indices(stream: u64) -> u64 {
    // If `stream` lives in a static GPU-resident piece whose DDR5 pages were reclaimed after
    // upload, the GPU already holds the exact packed index bytes; return its remaining piece span
    // directly instead of reading discarded zeroed system pages.
    if let Some(remaining) = crate::pieces::reclaimed_remaining(stream) {
        return remaining;
    }
    let base = crate::pieces::readable(stream, 12, crate::pieces::PieceReader::PackedIndices);
    if crate::rt::phase78_opt_enabled() {
        return packed_indices_fast(base);
    }
    let (Some(first), Some(triangles)) = (title_u32(base), title_u32(base + 4)) else {
        return 0;
    };
    let blocks = u64::from(first & 0x1FFFF);
    // One read for all the records we look at, never one per record.
    let mut table = vec![0u8; (blocks.min(PACKED_RECORDS_READ) * PACKED_RECORD) as usize];
    let have_table = !table.is_empty() && fetch(base + PACKED_HEADER, &mut table);
    packed_extent(blocks, triangles, have_table.then_some(table.as_slice()))
}

/// Stack-backed / TLS-reused fast path for [`packed_indices`] (`PEGASUS_PHASE78_OPT=1`):
/// collapses the two 4-byte header reads into one 8-byte read and eliminates per-geometry
/// heap allocation for all streams up to 256 block records (4 KiB stack fast path) while
/// reusing a thread-local buffer for larger streams.
fn packed_indices_fast(base: u64) -> u64 {
    const STACK_TABLE_BYTES: usize = 4096;
    let mut header_bytes = [0u8; 8];
    if !fetch(base, &mut header_bytes) {
        return 0;
    }
    let first = u32::from_le_bytes([
        header_bytes[0],
        header_bytes[1],
        header_bytes[2],
        header_bytes[3],
    ]);
    let triangles = u32::from_le_bytes([
        header_bytes[4],
        header_bytes[5],
        header_bytes[6],
        header_bytes[7],
    ]);
    let blocks = u64::from(first & 0x1FFFF);
    let table_bytes = (blocks.min(PACKED_RECORDS_READ) * PACKED_RECORD) as usize;
    if table_bytes == 0 {
        return packed_extent(blocks, triangles, None);
    }
    if table_bytes <= STACK_TABLE_BYTES {
        let mut stack_buf = [0u8; STACK_TABLE_BYTES];
        let slice = &mut stack_buf[..table_bytes];
        let have_table = fetch(base + PACKED_HEADER, slice);
        return packed_extent(blocks, triangles, have_table.then_some(&*slice));
    }
    thread_local! {
        static PACKED_TABLE_SCRATCH: std::cell::RefCell<Vec<u8>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    PACKED_TABLE_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < table_bytes {
            buf.resize(table_bytes, 0);
        }
        let slice = &mut buf[..table_bytes];
        let have_table = fetch(base + PACKED_HEADER, slice);
        packed_extent(blocks, triangles, have_table.then_some(&*slice))
    })
}

/// The stream length from its header counts and, if it was readable, its block-record table.
/// Without a table the largest encodable reach is assumed.
fn packed_extent(blocks: u64, triangles: u32, table: Option<&[u8]>) -> u64 {
    let indices_start = PACKED_HEADER + PACKED_RECORD * blocks + 4 * u64::from(triangles);
    let reach = match table {
        Some(t) => t
            .chunks_exact(PACKED_RECORD as usize)
            .map(block_reach)
            .max()
            .unwrap_or(0),
        None => PACKED_UNKNOWN_REACH,
    };
    indices_start + 2 * reach + PACKED_TAIL
}

/// The 16-bit-element offset one block record places its indices at.
fn block_reach(record: &[u8]) -> u64 {
    let word =
        |i: usize| u32::from_le_bytes([record[i], record[i + 1], record[i + 2], record[i + 3]]);
    let high = (word(0) >> 14) & 1;
    let low = word(4) & 0xFFFF;
    u64::from(high << 16 | low)
}

// ---------------------------------------------------------------------------------------------
// Shader views of structures
// ---------------------------------------------------------------------------------------------

/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
const SRV_DIMENSION_ACCELERATION_STRUCTURE: u32 = 11;

/// The GPU address a structure view points at, for shaders that receive it as plain numbers
/// (`draw.rs`) and for finding the host structure placed there (`crate::rt`). Such a view has no
/// resource; its location sits in dwords 4 and 5 of the description. Without the hooks no
/// structure exists, so the answer is always None.
pub(crate) fn structure_view(descriptor: &View) -> Option<u64> {
    match descriptor {
        View::Shader(_, Some(desc))
            if hooked() && desc[1] == SRV_DIMENSION_ACCELERATION_STRUCTURE =>
        {
            let location = u64::from(desc[4]) | (u64::from(desc[5]) << 32);
            (location != 0).then_some(location)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// The four builder imports
// ---------------------------------------------------------------------------------------------

/// Replaces `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`. Writes the host's
/// result, scratch and update-scratch sizes (three u64) to `info`; when the host has no answer
/// the DLL's own function fills it.
pub extern "system" fn prebuild(
    builder: usize,
    desc: *const u8,
    geometry: *const u8,
    out: *mut u8,
) {
    let _zone = pegasus_tracy::zone!("ray tracing: builder prebuild sizes");
    match host_rt::prebuild(desc as u64, geometry as u64) {
        Some([result, scratch, update]) if !out.is_null() => {
            let out = out.cast::<u64>();
            // SAFETY: the title's output structure, three u64, possibly unaligned.
            unsafe {
                out.write_unaligned(result);
                out.add(1).write_unaligned(scratch);
                out.add(2).write_unaligned(update);
            }
        }
        Some(_) => {}
        None => {
            // SAFETY: stored by `now_hooked` before the import was redirected here, and called
            // with the title's own arguments.
            let dll: PrebuildFn =
                unsafe { std::mem::transmute(DLL_PREBUILD.load(Ordering::Acquire)) };
            dll(builder, desc, geometry, out);
        }
    }
}

/// Replaces `BuildRaytracingAccelerationStructureBatched2X`: only host structures are built.
pub extern "system" fn build(_builder: usize, command_list: usize, entries: u32, batch: *const u8) {
    let _zone = pegasus_tracy::zone!("ray tracing: builder batched build");
    host_rt::built(command_list, entries, batch);
}

/// Replaces `RehydrateRaytracingAccelerationStructureBatched2X`. The host rebuilds from the
/// geometry and never reads the dehydrated source, so it always reports S_OK (the DLL would
/// return E_INVALIDARG for a source that is not dehydrated).
pub extern "system" fn rehydrate(
    _builder: usize,
    command_list: usize,
    entries: u32,
    batch: *const u8,
    dehydrated: *const u64,
) -> i32 {
    const S_OK: i32 = 0;
    let _zone = pegasus_tracy::zone!("ray tracing: builder batched rehydrate");
    host_rt::rehydrated(command_list, entries, batch, dehydrated);
    S_OK
}

/// Replaces `CopyRaytracingAccelerationStructure`, which the title uses to compact; the host
/// structure is copied or compacted instead.
pub extern "system" fn copy(_builder: usize, command_list: usize, to: u64, from: u64, how: u32) {
    let _zone = pegasus_tracy::zone!("ray tracing: builder copy");
    host_rt::copied(command_list, to, from, how);
}

// ---------------------------------------------------------------------------------------------
// The two memory detours
// ---------------------------------------------------------------------------------------------

/// Detour of `xmem_alloc_wc_256_or_break(size)`: the GPU address of a host buffer of `size`
/// bytes, or what `title` (the original function) returns when there is no host ray tracing or
/// the buffer could not be made.
pub fn structure_block(bytes: u64, original: impl FnOnce(u64) -> u64) -> u64 {
    host_rt::block(bytes, original)
}

/// Detour of `xmem_free_bvh(memory)`. Returns true when the original function must still run:
/// for a range the title's arena handed out, and for memory the host did not make.
pub fn structure_freed(memory: u64) -> bool {
    host_rt::freed(memory)
}

// ---------------------------------------------------------------------------------------------
// The title's structure arena
// ---------------------------------------------------------------------------------------------

/// Image address of `g_mem_bvh_arena_q` (pointer to the arena allocator, or null); 0 if unknown.
static ARENA_GLOBAL: AtomicUsize = AtomicUsize::new(0);

/// Image address of `g_mem_bvh_alloc_fail_count_q` (two u64 counters); 0 if unknown.
static FAIL_COUNTERS: AtomicUsize = AtomicUsize::new(0);

/// The two arena allocator virtual functions used here, by vtable byte offset.
#[derive(Clone, Copy)]
enum ArenaCall {
    /// `(this, address) -> size` of the range handed out at `address`, 0 if none.
    SizeOf = 0x48,
    /// `(this, address) -> bool` whether `address` lies in the arena's block.
    Owns = 0xC0,
}

/// Arena function addresses already looked up, valid for the arena object in `object`. The arena
/// pointer is still read on every call; this saves reading the vtable pointer and the entry,
/// which structure builds would otherwise do often.
struct Resolved {
    object: AtomicU64,
    size_of: AtomicU64,
    owns: AtomicU64,
}

impl Resolved {
    fn entry(&self, which: ArenaCall) -> &AtomicU64 {
        if matches!(which, ArenaCall::SizeOf) {
            &self.size_of
        } else {
            &self.owns
        }
    }

    fn forget_entries(&self) {
        self.size_of.store(0, Ordering::Release);
        self.owns.store(0, Ordering::Release);
    }
}

static RESOLVED: Resolved = Resolved {
    object: AtomicU64::new(0),
    size_of: AtomicU64::new(0),
    owns: AtomicU64::new(0),
};

/// Records where the arena pointer and the failure counters live for this build.
pub fn arena_at(arena_pointer: usize, fail_counts: Option<usize>) {
    ARENA_GLOBAL.store(arena_pointer, Ordering::Release);
    FAIL_COUNTERS.store(fail_counts.unwrap_or(0), Ordering::Release);
    RESOLVED.forget_entries();
    RESOLVED.object.store(0, Ordering::Release);
}

/// The live arena object and the function for `call`. None when the global is unknown, the
/// arena does not exist (yet, or any more), or its vtable cannot be read.
fn arena_function(call: ArenaCall) -> Option<(u64, u64)> {
    let object = title_u64(ARENA_GLOBAL.load(Ordering::Acquire) as u64).filter(|&a| a != 0)?;
    if RESOLVED.object.load(Ordering::Acquire) == object {
        let known = RESOLVED.entry(call).load(Ordering::Acquire);
        if known != 0 {
            return Some((object, known));
        }
    } else {
        // A different arena object: entries resolved for the old one no longer apply.
        RESOLVED.forget_entries();
        RESOLVED.object.store(object, Ordering::Release);
    }
    let vtable = title_u64(object)?;
    let function = title_u64(vtable + call as u64).filter(|&f| f != 0)?;
    RESOLVED.entry(call).store(function, Ordering::Release);
    Some((object, function))
}

/// Size in bytes of the range the title's arena handed out at `at` (the arena rounds to 256
/// bytes), 0 if it did not hand one out there or there is no arena. The title's function
/// takes a title lock: call with no lock of ours held.
pub(crate) fn handed_out(address: u64) -> u64 {
    let Some((arena, function)) = arena_function(ArenaCall::SizeOf) else {
        return 0;
    };
    // SAFETY: the arena's own virtual function, called with its object as the title does.
    let size_of: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(function as usize) };
    size_of(arena, address)
}

/// Whether `at` is inside the title's arena block, the same test `xmem_free_bvh` makes; false
/// without an arena. Takes a title lock, as [`handed_out`] does.
pub(crate) fn in_arena(address: u64) -> bool {
    let Some((arena, function)) = arena_function(ArenaCall::Owns) else {
        return false;
    };
    // SAFETY: the arena's own virtual function, called with its object as the title does.
    let owns: extern "system" fn(u64, u64) -> u8 =
        unsafe { std::mem::transmute(function as usize) };
    let answer = owns(arena, address);
    answer != 0
}

/// Failed structure-memory allocations since the title started. The title keeps two counters
/// (the allocators increment one, `rt_scene_render_update` copies it to the other), so the
/// larger is reported. None when their address is unknown for this build.
#[cfg(feature = "diagnostics")]
#[rustfmt::skip]
pub(crate) fn alloc_failures() -> Option<u64> { counters_max(FAIL_COUNTERS.load(Ordering::Acquire) as u64) }

/// The larger of the two failure counters at `at`; None when the address is not known.
#[cfg(feature = "diagnostics")]
fn counters_max(at: u64) -> Option<u64> {
    if at == 0 {
        return None;
    }
    let (a, b) = (title_u64(at)?, title_u64(at + 8)?);
    Some(a.max(b))
}

// ---------------------------------------------------------------------------------------------
// Diagnostics: the title's compute shaders that traverse structures
// ---------------------------------------------------------------------------------------------

/// Bindings per shader since the last report, keyed by shader hash.
#[cfg(feature = "diagnostics")]
static WALKER_BINDS: std::sync::Mutex<std::collections::BTreeMap<String, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Counts one binding, for a dispatch, of a compute shader that reads title memory by address or
/// traces a host structure. Only shaders with a node test do either; 64 exist and [`WALKERS`]
/// names those identified so far.
#[cfg(feature = "diagnostics")]
pub(crate) fn walker_bound(shader: &str) {
    let mut binds = WALKER_BINDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = binds.get_mut(shader) {
        *n += 1;
    } else {
        binds.insert(shader.to_owned(), 1);
    }
}

/// Per-frame diagnostics line for structure walkers, then the memory report.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    let binds = std::mem::take(&mut *WALKER_BINDS.lock().unwrap_or_else(|e| e.into_inner()));
    if !binds.is_empty() {
        // The map is ordered by hash; a stable sort by count keeps that order among equals.
        let mut rows: Vec<(String, u64)> = binds.into_iter().collect();
        rows.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        use std::fmt::Write as _;
        let shader_count = rows.len();
        let shown = crate::hostmem::report_list(rows, ", ", "", |out, (hash, n)| {
            out.push_str(&hash);
            if let Some(name) = walker_name(&hash) {
                write!(out, " ({name})")?;
            }
            write!(out, " {:.2}", n as f64 / frame_count)
        });
        tracing::debug!(
            "  structure-walking compute shaders, dispatch binds per frame ({shader_count} shaders): {}",
            shown
        );
    }
    crate::memory::report(frame_count);
}

/// Structure-walking shaders identified so far (`image_bvh*`): 64-bit shader hash and name.
#[cfg(feature = "diagnostics")]
const WALKERS: [(u64, &str); 13] = [
    (0x0873_f80d_d84a_3c5c, "RaytraceShadows_Mixed"),
    (
        0x1782_9ac7_1aab_4e8d,
        "RTDistantShadowTraceTemporalUpsample4X32_Tiled",
    ),
    (0x32ed_072b_9f84_5048, "LaserLightShadowRaytracing"),
    (0x3592_426e_3e91_42d8, "Primary_GatherVBuffer_WithFar"),
    (0x36f0_4a4e_d0ad_1d9b, "GatherAlphaVBuffer_WithFar"),
    (0x559d_9f01_84e1_5fe3, "TraceShadowRays_Checkerboard"),
    (
        0x6d7f_e774_5ab9_c6d8,
        "RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar",
    ),
    (0xa1b2_0bc4_7e3c_9597, "RTDistantShadowTrace32_Tiled"),
    (
        0xafee_a48b_bb99_13ad,
        "RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled",
    ),
    (
        0xb58e_b3ca_6ee4_6427,
        "IrradianceCache_GatherVBuffer_WithFar",
    ),
    (
        0xe8c9_6235_8d86_2e3f,
        "RTDistantShadowTraceLeakPlug32_Tiled",
    ),
    (
        0xf22a_76fc_b967_ee59,
        "ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar",
    ),
    (0xf607_780a_a8e5_02d0, "IrradianceCache_ShadowTrace_WithFar"),
];

/// The name of a known structure walker, from its 16-hex-digit shader hash.
#[cfg(feature = "diagnostics")]
fn walker_name(hash: &str) -> Option<&'static str> {
    if hash.len() != 16 {
        return None;
    }
    let value = u64::from_str_radix(hash, 16).ok()?;
    WALKERS
        .iter()
        .find(|(h, _)| *h == value)
        .map(|(_, name)| *name)
}

/// The shader hash in a `copystat.rs` command label of the form `... [compute <hash>...`.
#[cfg(feature = "diagnostics")]
fn compute_hash(label: &str) -> Option<&str> {
    const MARK: &str = "[compute ";
    let rest = &label[label.find(MARK)? + MARK.len()..];
    let end = rest.char_indices().nth(16).map_or(rest.len(), |(i, _)| i);
    Some(&rest[..end])
}

/// GPU time per structure walker in a timing run (`PEGASUS_GPU_TIMING`), from `copystat.rs`
/// totals by command label: (count, microseconds, longest microseconds).
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_line(by_label: &[(String, (u64, u64, u64))], frames: f64) {
    struct Walker {
        name: &'static str,
        dispatches: u64,
        us: u64,
        longest_us: u64,
    }
    let mut walkers: Vec<Walker> = Vec::new();
    for (label, totals) in by_label {
        let (dispatches, us, longest_us) = *totals;
        let Some(name) = compute_hash(label).and_then(walker_name) else {
            continue;
        };
        match walkers.iter_mut().find(|w| w.name == name) {
            Some(w) => {
                w.dispatches += dispatches;
                w.us += us;
                w.longest_us = w.longest_us.max(longest_us);
            }
            None => walkers.push(Walker {
                name,
                dispatches,
                us,
                longest_us,
            }),
        }
    }
    walkers.sort_by_key(|w| std::cmp::Reverse(w.us));
    let ms_per_frame = |us: u64| us as f64 / 1e3 / frames;
    let total = ms_per_frame(walkers.iter().map(|w| w.us).sum());
    let mut detail = String::new();
    for walker in &walkers {
        if !detail.is_empty() {
            detail.push_str(", ");
        }
        detail += &format!(
            "{} {:.2} ms over {:.1} dispatches (longest {:.2} ms)",
            walker.name,
            ms_per_frame(walker.us),
            walker.dispatches as f64 / frames,
            walker.longest_us as f64 / 1e3
        );
    }
    if detail.is_empty() {
        detail.push_str("none");
    }
    tracing::debug!(
        "  GPU time (timing run), structure-walking compute shaders {total:.1} ms per frame: {detail}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(first: u32, second: u32) -> [u8; 16] {
        let mut r = [0u8; 16];
        r[..4].copy_from_slice(&first.to_le_bytes());
        r[4..8].copy_from_slice(&second.to_le_bytes());
        r
    }

    #[test]
    fn block_reach_takes_bit_14_as_bit_16_and_low_half_of_second_dword() {
        assert_eq!(block_reach(&record(0x4000, 0x1234)), 0x1_1234);
        // Bits other than 14 of the first dword and the high half of the second are ignored.
        assert_eq!(block_reach(&record(0x8000_8000, 0x0001_0005)), 5);
        assert_eq!(block_reach(&record(0xFFFF_FFFF, 0xFFFF_FFFF)), 0x1_FFFF);
    }

    #[test]
    fn packed_extent_uses_the_furthest_block() {
        let mut table = Vec::new();
        table.extend_from_slice(&record(0x4000, 0x1234));
        table.extend_from_slice(&record(0, 0xFFFF));
        // 12 + 2*16 + 10*4 = 84 bytes before the indices.
        assert_eq!(packed_extent(2, 10, Some(&table)), 84 + 2 * 0x1_1234 + 260);
    }

    #[test]
    fn packed_extent_without_records_assumes_the_largest_reach() {
        assert_eq!(packed_extent(0, 0, None), 12 + 2 * 0x1_FFFF + 260);
        assert_eq!(packed_extent(3, 1, None), 12 + 48 + 4 + 2 * 0x1_FFFF + 260);
    }

    #[test]
    fn unreadable_addresses_are_rejected_before_any_read() {
        assert_eq!(title_u64(0), None);
        assert_eq!(title_u32(LOWEST_TITLE_ADDRESS - 4), None);
        assert_eq!(packed_indices_fast(0), 0);
        assert_eq!(packed_indices_fast(LOWEST_TITLE_ADDRESS - 4), 0);
    }

    #[test]
    fn packed_indices_fast_matches_packed_extent_for_small_and_large_block_tables() {
        for blocks in [0u32, 3, 256, 300] {
            let triangles = 42u32;
            let mut stream = Vec::with_capacity(12 + (blocks as usize) * 16 + 16);
            stream.extend_from_slice(&blocks.to_le_bytes());
            stream.extend_from_slice(&triangles.to_le_bytes());
            stream.extend_from_slice(&0u32.to_le_bytes());
            let mut table = Vec::with_capacity((blocks as usize) * 16);
            for b in 0..blocks {
                let rec = if b + 1 == blocks {
                    record(0x4000, 0x0500)
                } else {
                    record(0, b)
                };
                table.extend_from_slice(&rec);
            }
            stream.extend_from_slice(&table);
            let expected = if blocks == 0 {
                packed_extent(0, triangles, None)
            } else {
                packed_extent(u64::from(blocks), triangles, Some(&table))
            };
            assert_eq!(
                packed_indices_fast(stream.as_ptr() as u64),
                expected,
                "fast path mismatch for blocks={blocks}"
            );
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn walker_names_and_compute_labels() {
        assert_eq!(
            walker_name("0873f80dd84a3c5c"),
            Some("RaytraceShadows_Mixed")
        );
        assert_eq!(
            walker_name("f607780aa8e502d0"),
            Some("IrradianceCache_ShadowTrace_WithFar")
        );
        assert_eq!(walker_name("0873f80dd84a3c5"), None);
        assert_eq!(walker_name("0000000000000000"), None);
        assert_eq!(
            compute_hash("pass [compute 32ed072b9f845048abcd]"),
            Some("32ed072b9f845048")
        );
        assert_eq!(compute_hash("pass [compute 32ed]"), Some("32ed]"));
        assert_eq!(compute_hash("pass [graphics 32ed072b9f845048]"), None);
    }
}
