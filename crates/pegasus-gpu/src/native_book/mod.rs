//! Wave 2 Stage `43A`: Clean-room Native RAGE Allocation & Purpose Book,
//! 6-queue fence-gated retirement ring, and permanently-mapped cached
//! `WRITE_BACK + L0` (`COMMON`) per-frame constant heap.
//!
//! # Runtime Toggles
//! - `PEGASUS_NATIVE_BOOK`: default ON (`true`); `0`/`off`/`false`/`no` cleanly
//!   disables active watch-bypass and cached constant-heap routing back to Wave 1.
//! - `PEGASUS_SEAM_STRICT`: default OFF (`false`); `1`/`on`/`true`/`yes` turns
//!   invariant violations (conflicting-purpose live overlaps, invalid retirement
//!   generations, `const_heap` double-release) into loud named-seam panics.
//! - `PEGASUS_CONST_HEAP_MB`: optional override for [`CachedConstHeap`] size
//!   (all stages use 24 MiB at >= 10 GiB VRAM and 16 MiB below, other modes use 16/8 MiB).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub mod book;
pub mod const_heap;
pub mod purpose;
pub mod retire;

pub use book::{
    NativeBookStats, NativeEntryDesc, NativeHandle, NativeRecordView, NativeResourceBook,
};
pub use const_heap::{
    CachedConstHeap, ConstHeapBackend, ConstHeapStats, ConstSlice,
    DEFAULT_CONST_HEAP_HIGH_VRAM_BYTES, DEFAULT_CONST_HEAP_LOW_VRAM_BYTES, select_const_heap_bytes,
};
pub use purpose::{
    D3D12MA_BLOCK_BYTES_HIGH_VRAM, D3D12MA_BLOCK_BYTES_LOW_VRAM, HeapBacking, ResourcePurpose,
    VRAM_BLOCK_THRESHOLD_BYTES, classify_buffer_purpose, classify_buffer_purpose_for_ring,
    classify_texture_purpose, current_d3d12ma_block_size_bytes, d3d12ma_block_size_bytes,
    effective_d3d12ma_block_size_bytes, effective_rebar_available, select_heap_backing,
};
pub use retire::{
    FenceTicket, MultiQueueRetireRing, QUEUE_COUNT, QueueKind, RetirePayload, RetireRingStats,
    SendD3D12Resource,
};

/// Pure parser for `PEGASUS_NATIVE_BOOK` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
#[must_use]
pub fn parse_native_book_env(raw: Option<&str>) -> bool {
    let Some(word) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(word == "0"
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("no"))
}

/// Pure parser for `PEGASUS_SEAM_STRICT` (default OFF; `1`/`on`/`true`/`yes` enables).
#[inline]
#[must_use]
pub fn parse_seam_strict_env(raw: Option<&str>) -> bool {
    let Some(word) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    word == "1"
        || word.eq_ignore_ascii_case("on")
        || word.eq_ignore_ascii_case("true")
        || word.eq_ignore_ascii_case("yes")
}

/// Returns `true` when Stage `43A` native resource book, watch bypass, and
/// cached constant heap routing are active (`PEGASUS_NATIVE_BOOK`, default ON).
#[inline]
#[must_use]
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_NATIVE_BOOK").ok();
        parse_native_book_env(raw.as_deref())
    })
}

/// Returns `true` when strict named-seam invariant checks are enabled
/// (`PEGASUS_SEAM_STRICT`, default OFF).
#[inline]
#[must_use]
pub fn seam_strict() -> bool {
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_SEAM_STRICT").ok();
        parse_seam_strict_env(raw.as_deref())
    })
}

/// Alias for [`seam_strict`] shared across Wave 2 native seams (`PEGASUS_SEAM_STRICT=1`).
#[inline]
#[must_use]
pub fn strict_mode() -> bool {
    seam_strict()
}

/// Emits a single startup configuration log line once per process.
pub fn log_startup_config() {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    let env_mb = pegasus_core::env::var("PEGASUS_CONST_HEAP_MB").ok();
    tracing::info!(
        native_book = enabled(),
        seam_strict = seam_strict(),
        const_heap_mb_override = ?env_mb,
        "native_book: Stage 43A configuration initialized"
    );
    crate::direct_native::log_startup_config();
}

static GLOBAL_BOOK: OnceLock<NativeResourceBook> = OnceLock::new();
static GLOBAL_RETIRE: MultiQueueRetireRing = MultiQueueRetireRing::new();
static GLOBAL_CONST_HEAP: OnceLock<Option<CachedConstHeap>> = OnceLock::new();

/// Last 5-second periodic telemetry delta baseline for `const_heap` & `watch_bypassed`.
static PREV_CONST_HITS: AtomicU64 = AtomicU64::new(0);
static PREV_CONST_BYTES: AtomicU64 = AtomicU64::new(0);
static PREV_CONST_OVERFLOWS: AtomicU64 = AtomicU64::new(0);
static PREV_CONST_SPILL_BYTES: AtomicU64 = AtomicU64::new(0);
static PREV_WATCH_BYPASSED: AtomicU64 = AtomicU64::new(0);

/// Returns the process-wide [`NativeResourceBook`].
#[inline]
#[must_use]
pub fn global_book() -> &'static NativeResourceBook {
    GLOBAL_BOOK.get_or_init(|| NativeResourceBook::new(seam_strict()))
}

/// Returns the process-wide 6-queue [`MultiQueueRetireRing`].
#[inline]
#[must_use]
pub fn global_retire_ring() -> &'static MultiQueueRetireRing {
    &GLOBAL_RETIRE
}

/// Returns the lazily initialized process-wide [`CachedConstHeap`], creating it
/// on the live host D3D12 device if `Host` is initialized and `enabled()` is true.
#[inline]
pub fn global_const_heap() -> Option<&'static CachedConstHeap> {
    if !enabled() {
        return None;
    }
    if let Some(existing) = GLOBAL_CONST_HEAP.get() {
        return existing.as_ref();
    }
    // Only initialize once the host D3D12 device exists (never trigger device creation).
    let host = crate::host::host_if_made()?;
    GLOBAL_CONST_HEAP
        .get_or_init(|| {
            let vram = pegasus_core::sim::clamp_vram_dedicated(host.card_memory_bytes());
            let env_mb = pegasus_core::env::var("PEGASUS_CONST_HEAP_MB").ok();
            let scope = pegasus_shader::emit::promote::policy().scope;
            let (bytes, retry) = const_heap::heap_sizes(vram, env_mb.as_deref(), scope);
            for capacity in [Some(bytes), retry].into_iter().flatten() {
                match CachedConstHeap::create_on_device(&host.device, capacity, seam_strict()) {
                    Ok(heap) => return Some(heap),
                    Err(error) => tracing::warn!(
                        %error,
                        bytes = capacity,
                        "native_book::const_heap: initialization failed at requested capacity"
                    ),
                }
            }
            tracing::warn!("native_book::const_heap: falling back to list.scratch_view");
            None
        })
        .as_ref()
}

/// Captures the live 6-queue [`FenceTicket`] from `Host` (or the retirement ring's
/// software submitted watermarks when no D3D12 host device exists yet).
#[must_use]
pub fn current_gpu_ticket() -> FenceTicket {
    if let Some(host) = crate::host::host_if_made() {
        let ticket = host.native_book_submitted_ticket();
        GLOBAL_RETIRE.note_all_submitted(ticket.marks);
        ticket
    } else {
        GLOBAL_RETIRE.current_ticket()
    }
}

/// Creation metadata for a RAGE buffer registered from `gbuf_create_resource`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RageBufferCreateInfo {
    pub title_va: u64,
    pub bytes: u64,
    pub mem_flags: u16,
    pub bind_flags: u16,
    pub is_ring: bool,
    pub is_taken_ring: bool,
    pub is_object_ring: bool,
    pub is_readback: bool,
    pub source_tag: &'static str,
}

/// Registers a RAGE buffer allocation from `gbuf_create_resource` after classifying
/// its [`ResourcePurpose`] once.
pub fn register_rage_buffer(info: RageBufferCreateInfo) -> NativeHandle {
    if !enabled() || info.title_va == 0 || info.bytes == 0 {
        return NativeHandle::INVALID;
    }
    let purpose = classify_buffer_purpose_for_ring(
        info.mem_flags,
        info.bind_flags,
        info.is_ring,
        info.is_taken_ring,
        info.is_object_ring,
        info.is_readback,
    );
    let rebar = crate::host::host_if_made().is_some_and(|h| h.rebar_supported());
    let backing = select_heap_backing(purpose, effective_rebar_available(rebar));
    let watch_exempt = purpose.is_watch_exempt_candidate();
    let handle = global_book().register(NativeEntryDesc::new(
        info.title_va,
        info.bytes,
        purpose,
        backing,
        watch_exempt,
        info.mem_flags,
        info.bind_flags,
        info.source_tag,
    ));
    if handle.is_valid() && purpose != ResourcePurpose::CpuOnly {
        crate::shadow::link_native_buffer(
            handle,
            info.title_va,
            info.bytes,
            info.bind_flags & 7 != 0,
        );
    }
    handle
}

/// Registers a RAGE texture created by `grcTexture::CreateResource` (`+0x0193_DE10`)
/// or `grcPlacedResource::Init` (`+0x01E8_6440`) as [`ResourcePurpose::GpuOnly`].
///
/// Validates `d3d_resource` against the live emulated resource table before touching
/// any fields so stale/null pointers never dereference invalid memory.
pub fn register_title_texture(
    d3d_resource: usize,
    guest_va_hint: u64,
    source_tag: &'static str,
) -> NativeHandle {
    if !enabled() || d3d_resource == 0 {
        return NativeHandle::INVALID;
    }
    let res_ptr = d3d_resource as crate::object::This;
    crate::resource::with_title_texture(res_ptr, |(res_va, size, flags), previous| {
        let title_va = if guest_va_hint != 0 {
            guest_va_hint
        } else {
            res_va
        };
        if title_va == 0 {
            return NativeHandle::INVALID;
        }
        const D3D12_FLAG_RT: u32 = 0x1;
        const D3D12_FLAG_DS: u32 = 0x2;
        const D3D12_FLAG_UAV: u32 = 0x4;
        let purpose = classify_texture_purpose(
            (flags & D3D12_FLAG_RT) != 0,
            (flags & D3D12_FLAG_DS) != 0,
            (flags & D3D12_FLAG_UAV) != 0,
            false,
        );
        let desc = NativeEntryDesc::new(
            title_va,
            size,
            purpose,
            HeapBacking::Default,
            true,
            0,
            0,
            source_tag,
        );
        let handle = global_book().register_texture(desc, *previous);
        if handle.is_valid() && handle != *previous {
            // A changed VA hint may move an object to a disjoint registration.
            // Release only the previous generation, even if it was superseded.
            release_title_texture(std::mem::replace(previous, handle));
        }
        handle
    })
    .unwrap_or(NativeHandle::INVALID)
}

pub(crate) fn release_title_texture(handle: NativeHandle) {
    if handle.is_valid() {
        global_book().release_texture(handle, current_gpu_ticket(), &GLOBAL_RETIRE);
    }
}

/// Registers a GPU-to-CPU readback buffer or texture readback block as
/// [`ResourcePurpose::Readback`].
pub fn register_readback(title_va: u64, bytes: u64, source_tag: &'static str) -> NativeHandle {
    if !enabled() || title_va == 0 || bytes == 0 {
        return NativeHandle::INVALID;
    }
    global_book().register(NativeEntryDesc::new(
        title_va,
        bytes,
        ResourcePurpose::Readback,
        HeapBacking::Readback,
        true,
        purpose::RAGE_MEM_FLAG_READBACK,
        0,
        source_tag,
    ))
}

/// Registers a host CPU texture-readback mirror acquired via `copyback::buffers::mirror_for`
/// using the mirror's exact `Shelf::bytes` byte count as [`ResourcePurpose::Readback`].
///
/// Idempotent on repeat registrations of the same live mirror address and size.
pub fn register_texture_readback(
    host_addr: u64,
    shelf_bytes: u64,
    source_tag: &'static str,
) -> NativeHandle {
    if !enabled() || host_addr == 0 || shelf_bytes == 0 {
        return NativeHandle::INVALID;
    }
    let purpose = classify_texture_purpose(false, false, false, true);
    global_book().register(
        NativeEntryDesc::new(
            host_addr,
            shelf_bytes,
            purpose,
            HeapBacking::Readback,
            true,
            purpose::RAGE_MEM_FLAG_READBACK,
            0,
            source_tag,
        )
        .with_host_shelf(),
    )
}

/// Retires a live registration starting at `title_va` using the current live
/// 6-queue [`FenceTicket`].
#[inline]
pub fn retire_by_va_current(title_va: u64) -> Option<NativeHandle> {
    if !enabled() || title_va == 0 {
        return None;
    }
    let ticket = current_gpu_ticket();
    global_book().retire_by_va(title_va, ticket, &GLOBAL_RETIRE)
}

/// Returns `true` iff `[addr, addr + len)` is registered as `watch_exempt`
/// (`GpuOnly` or `Readback`) in the global [`NativeResourceBook`].
#[inline]
#[must_use]
pub fn is_watch_exempt(addr: u64, len: u64) -> bool {
    enabled() && global_book().is_watch_exempt(addr, len)
}

/// Returns `true` iff `[addr, addr + len)` is BOTH registered as `watch_exempt` in
/// [`NativeResourceBook`] AND already carries authoritative GPU ownership in
/// `crate::regions::owned` (which covers both the alias pool and taken WC-heap buffers),
/// ensuring `watch.rs` NEVER skips genuine CPU writes to mirrored buffers.
#[inline]
#[must_use]
pub fn is_watch_exempt_owned(addr: usize, len: usize) -> bool {
    if len == 0 || !enabled() {
        return false;
    }
    let Some(rec) = global_book().span_metadata(addr as u64, len as u64) else {
        return false;
    };
    if !rec.watch_exempt || rec.retiring {
        return false;
    }
    rec.host_shelf || crate::regions::owned(addr, len)
}

/// Alias for [`is_watch_exempt_owned`] emphasizing authoritative ownership proof
/// (`regions::owned` or layer-owned `D3D12_HEAP_TYPE_READBACK` shelf).
#[inline]
#[must_use]
pub fn is_watch_exempt_authoritative(addr: usize, len: usize) -> bool {
    is_watch_exempt_owned(addr, len)
}

/// Fast-path whole-span exemption check restricted to layer-owned `D3D12_HEAP_TYPE_READBACK`
/// shelves (for callers that already checked `crate::regions::owned(addr, len)`).
/// Rejects out-of-envelope spans in 2 L1 loads with zero locks and zero `BTreeMap` probes.
#[inline]
#[must_use]
pub fn is_watch_exempt_host_shelf(addr: usize, len: usize) -> bool {
    len > 0 && enabled() && global_book().is_watch_exempt_host_shelf(addr as u64, len as u64)
}

/// Fast-path sub-range exemption collector restricted to layer-owned `D3D12_HEAP_TYPE_READBACK`
/// shelves (for callers that already collected `crate::regions::owned_ranges_meeting`).
/// Rejects out-of-envelope spans with zero locks and zero heap allocations.
#[inline]
#[must_use]
pub fn host_shelf_ranges_meeting(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to || !enabled() {
        return Vec::new();
    }
    global_book()
        .host_shelf_ranges_meeting(from as u64, to as u64)
        .into_iter()
        .map(|(s, e)| (s as usize, e as usize))
        .collect()
}

/// Collects all provably watch-exempt sub-ranges inside `[from, to)` backed by EITHER
/// a layer-owned `D3D12_HEAP_TYPE_READBACK` shelf OR `crate::regions::owned`, ascending.
/// Never returns unowned guest ranges where untracked CPU writes could occur.
#[must_use]
pub fn watch_exempt_owned_ranges_meeting(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to || !enabled() {
        return Vec::new();
    }
    let candidates = global_book().watch_exempt_ranges_meeting(from as u64, to as u64);
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(candidates.len());
    for (s_u64, e_u64, host_shelf) in candidates {
        let s = s_u64 as usize;
        let e = e_u64 as usize;
        if s >= e {
            continue;
        }
        if host_shelf || crate::regions::owned(s, e - s) {
            out.push((s, e));
        } else if crate::regions::touches_owned(s, e - s) {
            for (o_lo, o_hi) in crate::regions::owned_ranges_meeting(s, e - s) {
                let a = o_lo.max(s);
                let b = o_hi.min(e);
                if a < b {
                    out.push((a, b));
                }
            }
        }
    }
    out
}

/// Increments the global `watch_bypassed` counter.
#[inline]
pub fn note_watch_bypassed() {
    global_book().note_watch_bypassed();
}

/// Advances the global 6-queue [`MultiQueueRetireRing`] from completed GPU fence
/// watermarks (called on host submission landing & frame present).
pub(crate) fn advance_fences(completed: [u64; QUEUE_COUNT]) -> usize {
    GLOBAL_RETIRE.advance_all_completed(completed)
}

/// Advances completed fences AND seals the active [`CachedConstHeap`] epoch behind
/// the current live 6-queue [`FenceTicket`] on frame present.
pub(crate) fn on_frame_present(submitted: FenceTicket, completed: [u64; QUEUE_COUNT]) {
    GLOBAL_RETIRE.note_all_submitted(submitted.marks);
    GLOBAL_RETIRE.advance_all_completed(completed);
    if let Some(Some(heap)) = GLOBAL_CONST_HEAP.get() {
        let _ = heap.seal_epoch(submitted, &GLOBAL_RETIRE);
    }
}

/// Emits one clean periodic `INFO pegasus_gpu::native_book:` telemetry line
/// every 5-second frame-meter window.
pub(crate) fn report_line(frames: f64) {
    if !enabled() {
        return;
    }
    let denom = frames.max(1.0);
    let book_stats = global_book().stats();
    let physical = global_book().physical_stats();
    let retire_stats = GLOBAL_RETIRE.stats();
    let const_stats = GLOBAL_CONST_HEAP
        .get()
        .and_then(Option::as_ref)
        .map(CachedConstHeap::stats)
        .unwrap_or(ConstHeapStats {
            backend: "uninitialized",
            ..Default::default()
        });

    let hits_now = const_stats.hits;
    let hits_delta = hits_now.saturating_sub(PREV_CONST_HITS.swap(hits_now, Ordering::Relaxed));
    let bytes_now = const_stats.staged_bytes;
    let bytes_delta = bytes_now.saturating_sub(PREV_CONST_BYTES.swap(bytes_now, Ordering::Relaxed));
    let spills = const_stats.overflow_fallbacks;
    let spill_delta = spills.saturating_sub(PREV_CONST_OVERFLOWS.swap(spills, Ordering::Relaxed));
    let spill_bytes = const_stats.overflow_bytes;
    let spill_bytes_delta =
        spill_bytes.saturating_sub(PREV_CONST_SPILL_BYTES.swap(spill_bytes, Ordering::Relaxed));
    let watch_now = book_stats.watch_bypassed;
    let watch_delta =
        watch_now.saturating_sub(PREV_WATCH_BYPASSED.swap(watch_now, Ordering::Relaxed));

    if book_stats.registered_total == 0 && hits_now == 0 && watch_now == 0 && spill_delta == 0 {
        return;
    }

    let strict_total = book_stats
        .strict_violations
        .saturating_add(const_stats.strict_violations);

    tracing::info!(
        target: "pegasus_gpu::native_book",
        native_eligible = physical.eligible,
        native_backed = physical.backed,
        native_used = physical.used,
        native_fallback = physical.eligible - physical.backed,
        native_buffers = physical.buffers,
        native_textures = physical.textures,
        native_shelves = physical.shelves,
        native_missing_shadow = physical.missing_shadow,
        native_missing_texture = physical.missing_texture,
        native_missing_shared = physical.missing_shared,
        native_missing_readback = physical.missing_readback,
        native_missing_shelf = physical.missing_shelf,
        native_unused_shelves = physical.unused_shelves,
        live_gpu_only = book_stats.live_by_purpose[ResourcePurpose::GpuOnly.index()],
        live_upload = book_stats.live_by_purpose[ResourcePurpose::Upload.index()],
        live_readback = book_stats.live_by_purpose[ResourcePurpose::Readback.index()],
        live_cpu_only = book_stats.live_by_purpose[ResourcePurpose::CpuOnly.index()],
        const_heap_hits = format_args!("{:.1}/f", hits_delta as f64 / denom),
        const_heap_kb = format_args!("{:.1}/f", (bytes_delta as f64 / 1024.0) / denom),
        const_heap_backend = const_stats.backend,
        const_heap_overflows = spills,
        const_heap_overflow_delta = spill_delta,
        const_heap_spill_bytes_delta = spill_bytes_delta,
        watch_bypassed = format_args!("{:.1}/f", watch_delta as f64 / denom),
        watch_bypassed_total = watch_now,
        retired_total = retire_stats.retired_total,
        retiring_pending = retire_stats.pending,
        strict_violations = strict_total,
        "native_book: live[gpu={} up={} rb={} cpu={}] const_heap[{:.1} hits/f, {:.1} KB/f, backend={}, overflows={}] watch_bypassed={:.1}/f retired={} strict_violations={}",
        book_stats.live_by_purpose[ResourcePurpose::GpuOnly.index()],
        book_stats.live_by_purpose[ResourcePurpose::Upload.index()],
        book_stats.live_by_purpose[ResourcePurpose::Readback.index()],
        book_stats.live_by_purpose[ResourcePurpose::CpuOnly.index()],
        hits_delta as f64 / denom,
        (bytes_delta as f64 / 1024.0) / denom,
        const_stats.backend,
        const_stats.overflow_fallbacks,
        watch_delta as f64 / denom,
        retire_stats.retired_total,
        strict_total,
    );

    if let Some(sample) = const_stats.spill_sample(spill_delta) {
        tracing::info!(
            target: "pegasus_gpu::native_book",
            const_spill_epoch = sample.epoch,
            const_spill_capacity = const_stats.capacity_bytes,
            const_spill_occupied = sample.occupied_bytes,
            const_spill_open = sample.open_bytes,
            const_spill_align = sample.alignment_bytes,
            const_spill_wrap = sample.wrap_bytes,
            const_spill_oldest = sample.oldest_epoch,
            const_spill_pins = sample.oldest_pins,
            const_spill_fence_pending = sample.fence_pending,
            "const_heap: latest sampled capacity miss (bytes)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_toggle_parsers_match_specification() {
        // PEGASUS_NATIVE_BOOK defaults ON; 0/off/false/no disable.
        assert!(parse_native_book_env(None));
        assert!(parse_native_book_env(Some("")));
        assert!(parse_native_book_env(Some("1")));
        assert!(parse_native_book_env(Some("on")));
        assert!(parse_native_book_env(Some("true")));
        assert!(!parse_native_book_env(Some("0")));
        assert!(!parse_native_book_env(Some("off")));
        assert!(!parse_native_book_env(Some("FALSE")));
        assert!(!parse_native_book_env(Some(" no ")));

        // PEGASUS_SEAM_STRICT defaults OFF; 1/on/true/yes enable.
        assert!(!parse_seam_strict_env(None));
        assert!(!parse_seam_strict_env(Some("")));
        assert!(!parse_seam_strict_env(Some("0")));
        assert!(!parse_seam_strict_env(Some("off")));
        assert!(parse_seam_strict_env(Some("1")));
        assert!(parse_seam_strict_env(Some("on")));
        assert!(parse_seam_strict_env(Some("TRUE")));
        assert!(parse_seam_strict_env(Some(" yes ")));
    }

    #[test]
    fn watch_exempt_owned_requires_both_book_exemption_and_authoritative_gpu_ownership() {
        // Use a dedicated high synthetic test address well away from real process VAs.
        const BASE: usize = 0x0000_743A_1000_0000;
        const LEN: usize = 0x2_0000;

        // 1. Registered as GpuOnly WITHOUT `regions::take` -> NOT watch_exempt_owned (never skips mirrored!).
        let h_unowned = global_book().register(NativeEntryDesc::new(
            BASE as u64,
            LEN as u64,
            ResourcePurpose::GpuOnly,
            HeapBacking::Default,
            true,
            0x0004,
            0x0080,
            "test::unowned_gpu",
        ));
        assert!(is_watch_exempt(BASE as u64, LEN as u64));
        assert!(!is_watch_exempt_owned(BASE, LEN));

        // 2. Once authoritative GPU ownership is registered (`regions::take`), bypass engages.
        assert!(crate::regions::take(BASE, LEN));
        assert!(is_watch_exempt_owned(BASE, LEN));
        assert!(is_watch_exempt_owned(BASE + 0x1000, 0x4000));
        // Spanning outside the owned buffer MUST NOT bypass.
        assert!(!is_watch_exempt_owned(BASE, LEN + 0x1000));

        // 3. Retiring immediately disables bypass cleanly.
        assert!(global_book().retire_handle(h_unowned, FenceTicket::EMPTY, &GLOBAL_RETIRE));
        assert!(!is_watch_exempt_owned(BASE, LEN));

        // 4. Upload purpose NEVER bypasses even if overlapping a taken range.
        let h_upload = global_book().register(NativeEntryDesc::new(
            BASE as u64,
            LEN as u64,
            ResourcePurpose::Upload,
            HeapBacking::GpuUploadRebar,
            true, // book clamps watch_exempt to false for Upload!
            0x0004,
            0x0004,
            "test::upload_not_exempt",
        ));
        assert!(!is_watch_exempt(BASE as u64, LEN as u64));
        assert!(!is_watch_exempt_owned(BASE, LEN));

        // Cleanup global state so sibling tests stay unaffected.
        assert!(global_book().retire_handle(h_upload, FenceTicket::EMPTY, &GLOBAL_RETIRE));
        assert!(crate::regions::untake(BASE));
    }
}
