//! GPU hardware timestamp profiling (`PEGASUS_CARD_TIMES=1`), Tracy GPU row
//! telemetry, and `F10` single-frame forensic pass attribution.
//!
//! Brackets graphics and compute command lists with `D3D12_QUERY_TYPE_TIMESTAMP`
//! queries (copy queues are skipped to keep Vulkan/vkd3d-proton transfer queues
//! spec-legal), resolves readback rings asynchronously when flights land, and
//! breaks down per-pipeline execution time, inter-submission queue gaps, and
//! timestamp readback overhead.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12 as d3d;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::diag_snapshot::passes::{ForensicPassMeta, LandedPass, PassKind};
use crate::host::{Host, HostList};
use crate::pipeline::host::HostPipeline;

/// Initial timestamp label written at command list open before any draw/dispatch.
pub(crate) const LIST_OPEN_ZONE: &str = "list start, before a draw or dispatch";

/// Fence-wait bitmask bits recording inter-queue stalls preceding a submission.
pub(crate) const WAIT_COPY: u8 = 0x01;
pub(crate) const WAIT_OTHER: u8 = 0x02;
pub(crate) const WAIT_FETCH: u8 = 0x04;

const RESOLVE_PROBE_STRIDE: u64 = 8;
const LATE_SUBMIT_THRESHOLD_MS: u64 = 1;
const DRAW_ZONE_PREFIX: &str = "draws: ";
/// Prefix read by `bench_parse.py` to separate inter-list idle gaps from GPU work.
const BETWEEN_LISTS_PREFIX: &str = "between lists";

static DROPPED_MARKS: AtomicU64 = AtomicU64::new(0);
static FRAME_DENOMINATOR: AtomicU64 = AtomicU64::new(0);
static RESOLVE_SEQ: AtomicU64 = AtomicU64::new(0);
static PENDING_WAIT_FLAGS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];
static SUBMISSION_SERIAL: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when `PEGASUS_CARD_TIMES` is set and non-zero (untrimmed: `" 0"` enables).
pub(crate) use card_times_enabled as times;

#[inline(always)]
pub(crate) fn card_times_enabled() -> bool {
    static CARD_TIMES_FLAG: OnceLock<bool> = OnceLock::new();
    *CARD_TIMES_FLAG.get_or_init(|| match pegasus_core::env::var("PEGASUS_CARD_TIMES") {
        Ok(val) => !val.is_empty() && val != "0",
        Err(_) => false,
    })
}

#[inline(always)]
fn any_sink_enabled() -> bool {
    pegasus_tracy::ON || card_times_enabled() || crate::diag_snapshot::is_recording()
}

/// Returns `true` when graphics draws split timing buckets by pipeline instead of render targets.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    card_times_enabled() || crate::diag_snapshot::is_recording()
}

#[inline]
fn per_list_mark_limit() -> usize {
    if draws_by_pipeline() { 4095 } else { 255 }
}

/// Increments the frame denominator consumed by [`report`].
pub(crate) use record_presented_frame as frame;

#[inline(always)]
pub(crate) fn record_presented_frame() {
    if card_times_enabled() {
        FRAME_DENOMINATOR.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    static THREAD_TITLE_PHASE: Cell<Option<&'static str>> = const { Cell::new(None) };
    static THREAD_LAYER_QUEUE: RefCell<Vec<LayerRecord>> = const { RefCell::new(Vec::new()) };
    static THREAD_SUBMIT_STAMP: Cell<SubmitStamp> = const { Cell::new(SubmitStamp::EMPTY) };
}

/// Replaces the calling thread's outer title phase tag and returns the prior tag.
pub fn title_records(label: Option<&'static str>) -> Option<&'static str> {
    THREAD_TITLE_PHASE.replace(label)
}

/// Owned GPU timestamp query heap paired with a persistently mapped readback buffer.
struct TimestampRing {
    heap: d3d::ID3D12QueryHeap,
    readback: d3d::ID3D12Resource,
    mapped_ticks: *const u64,
    capacity: u32,
}

impl TimestampRing {
    fn allocate(capacity: u32) -> Option<Self> {
        let host_ctx = crate::host::host()?;
        let dev = &host_ctx.device;

        let qh_desc = d3d::D3D12_QUERY_HEAP_DESC {
            Type: d3d::D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: capacity,
            ..Default::default()
        };

        let rb_heap = d3d::D3D12_HEAP_PROPERTIES {
            Type: d3d::D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };

        let rb_res_desc = d3d::D3D12_RESOURCE_DESC {
            Dimension: d3d::D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(capacity).saturating_mul(16),
            Layout: d3d::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            MipLevels: 1,
            DepthOrArraySize: 1,
            Height: 1,
            ..Default::default()
        };

        let mut qh_out: Option<d3d::ID3D12QueryHeap> = None;
        let mut rb_out: Option<d3d::ID3D12Resource> = None;
        let mut cpu_va: *mut std::ffi::c_void = std::ptr::null_mut();

        // SAFETY: Valid host D3D12 device and initialized descriptors; persistent map on readback heap.
        unsafe {
            dev.CreateQueryHeap(&qh_desc, &mut qh_out).ok()?;
            dev.CreateCommittedResource(
                &rb_heap,
                d3d::D3D12_HEAP_FLAG_NONE,
                &rb_res_desc,
                d3d::D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb_out,
            )
            .ok()?;
            rb_out.as_ref()?.Map(0, None, Some(&mut cpu_va)).ok()?;
        }

        let readback = rb_out?;
        crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &rb_heap, &readback);
        Some(Self {
            heap: qh_out?,
            readback,
            mapped_ticks: cpu_va.cast(),
            capacity,
        })
    }
}

struct RecordedSpan {
    phase: Option<&'static str>,
    name: Cow<'static, str>,
}

#[derive(Default)]
struct RecorderInner {
    ring: Option<TimestampRing>,
    spans: Vec<RecordedSpan>,
    recording: bool,
    resolved_ticks: usize,
    probed_readback: bool,
    forensic_active: bool,
    forensic_tags: Vec<Option<ForensicPassMeta>>,
}

// SAFETY: `TimestampRing::mapped_ticks` points into a persistently mapped D3D12 readback allocation owned by `ring`.
unsafe impl Send for RecorderInner {}

/// Per-command-list hardware timestamp zone recorder.
#[derive(Default)]
pub(crate) struct ListZones {
    dedup_key: AtomicU64,
    state: Mutex<RecorderInner>,
}
pub(crate) use ListZones as OnList;

impl ListZones {
    #[inline]
    fn guard(&self) -> MutexGuard<'_, RecorderInner> {
        self.state.lock().unwrap_or_else(|err| err.into_inner())
    }

    /// True if any timestamp mark has been recorded since the last reset.
    #[inline(always)]
    pub(crate) fn has_marks(&self) -> bool {
        self.dedup_key.load(Ordering::Relaxed) != 0
    }

    /// Clears recorded spans and forensic metadata so a recycled command list starts empty.
    pub(crate) fn reset(&self) {
        if !any_sink_enabled() && !self.has_marks() {
            return;
        }
        self.dedup_key.store(0, Ordering::Relaxed);
        let mut inner = self.guard();
        inner.spans.clear();
        inner.recording = false;
        inner.resolved_ticks = 0;
        inner.probed_readback = false;
        inner.forensic_active = false;
        inner.forensic_tags.clear();
    }

    /// Clears only the dedup token prior to replaying a captured Coalesce stream onto its own list.
    #[inline]
    pub(crate) fn reset_last_key(&self) {
        self.dedup_key.store(0, Ordering::Relaxed);
    }
}

/// Discards marks on an unsubmitted command list so stale timestamps are never consumed.
pub(crate) fn discard(cmd_list: &HostList) {
    cmd_list.card_zones.reset();
}

/// Inserts a GPU timestamp boundary on `list` whenever `tag_key` or the thread's title phase changes.
#[inline(always)]
pub(crate) fn mark(list: &HostList, tag_key: u64, make_label: impl FnOnce() -> Cow<'static, str>) {
    if !any_sink_enabled() {
        return;
    }
    let phase = THREAD_TITLE_PHASE.get();
    let phase_hash = phase.map_or(0u64, |s| (s.as_ptr() as u64).rotate_left(32));
    let combined = (tag_key ^ phase_hash) | 1;
    if list.card_zones.dedup_key.load(Ordering::Relaxed) == combined {
        return;
    }

    if list.coalesce.is_stream_capturing() {
        let label = make_label();
        let opens_list = matches!(label, Cow::Borrowed(s) if s == LIST_OPEN_ZONE);
        if list
            .coalesce
            .push_card_zone(list, combined, phase, label.clone(), opens_list)
        {
            list.card_zones.dedup_key.store(combined, Ordering::Relaxed);
            return;
        }
        list.flush_native_barriers_pending();
        emit_mark(
            list.raw_d3d_list(),
            &list.card_zones,
            combined,
            phase,
            label,
        );
        return;
    }

    list.flush_native_barriers_pending();
    emit_mark(
        list.raw_d3d_list(),
        &list.card_zones,
        combined,
        phase,
        make_label(),
    );
}

/// Marks a layer-internal GPU work zone on `list`.
#[inline(always)]
pub(crate) fn own(list: &HostList, label: &'static str) {
    mark(list, label.as_ptr() as u64, || Cow::Borrowed(label));
}

/// Marks a layer-internal GPU work zone on an arbitrary open command list and dedicated recorder.
#[inline(always)]
pub(crate) fn own_on(cmd: &d3d::ID3D12GraphicsCommandList, zones: &ListZones, label: &'static str) {
    if !any_sink_enabled() {
        return;
    }
    let token = (label.as_ptr() as u64) | 1;
    if zones.dedup_key.load(Ordering::Relaxed) != token {
        emit_mark(cmd, zones, token, None, Cow::Borrowed(label));
    }
}

/// Closes and resolves recorded timestamps on an arbitrary open command list and dedicated recorder.
pub(crate) fn close_on(cmd: &d3d::ID3D12GraphicsCommandList, zones: &ListZones) {
    if any_sink_enabled() || zones.has_marks() {
        finalize_queries(cmd, zones);
    }
}

/// Attaches or updates `F10` forensic metadata on the most recent open zone of `list`.
pub(crate) fn set_current_forensic_meta(
    list: &HostList,
    mutate: impl FnOnce(&mut ForensicPassMeta),
) {
    if !crate::diag_snapshot::is_recording() {
        return;
    }
    let mut inner = list.card_zones.guard();
    if !inner.recording || inner.spans.is_empty() {
        return;
    }
    inner.forensic_active = true;
    let slot_idx = inner.spans.len() - 1;
    if inner.forensic_tags.len() <= slot_idx {
        inner.forensic_tags.resize_with(slot_idx + 1, || None);
    }
    let entry = inner.forensic_tags[slot_idx].get_or_insert_with(ForensicPassMeta::default);
    mutate(entry);
}

/// Replays a captured `CmdStream` mark onto `cmd` and `zones` while preserving Coalesce order.
pub(crate) fn record_mark_raw(
    cmd: &d3d::ID3D12GraphicsCommandList,
    zones: &ListZones,
    combined_key: u64,
    outer_scope: Option<&'static str>,
    label: Cow<'static, str>,
) {
    if !any_sink_enabled() {
        return;
    }
    if zones.dedup_key.load(Ordering::Relaxed) != combined_key {
        emit_mark(cmd, zones, combined_key, outer_scope, label);
    }
}

fn emit_mark(
    cmd: &d3d::ID3D12GraphicsCommandList,
    zones: &ListZones,
    dedup_token: u64,
    phase: Option<&'static str>,
    name: Cow<'static, str>,
) {
    zones.dedup_key.store(dedup_token, Ordering::Relaxed);
    let mut inner = zones.guard();
    let capturing_f10 = crate::diag_snapshot::is_recording();
    if capturing_f10 {
        inner.forensic_active = true;
    }

    if inner.spans.is_empty() {
        let should_record = card_times_enabled() || pegasus_tracy::connected() || capturing_f10;
        let required_slots = per_list_mark_limit() as u32 + 2;
        if should_record {
            let needs_alloc = inner
                .ring
                .as_ref()
                .is_none_or(|r| r.capacity < required_slots);
            if needs_alloc {
                inner.ring = TimestampRing::allocate(required_slots);
            }
            inner.recording = inner.ring.is_some();
        } else {
            inner.recording = false;
        }
    }

    if !inner.recording {
        return;
    }
    if inner.spans.len() >= per_list_mark_limit() {
        DROPPED_MARKS.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let slot = inner.spans.len() as u32;
    if let Some(ring) = inner.ring.as_ref() {
        // SAFETY: `cmd` is open and `slot < ring.capacity`.
        unsafe { cmd.EndQuery(&ring.heap, d3d::D3D12_QUERY_TYPE_TIMESTAMP, slot) };
    }
    inner.spans.push(RecordedSpan { phase, name });
    if inner.forensic_active {
        inner.forensic_tags.push(None);
    }
}

/// Writes the closing timestamp and issues query resolve commands on `cmd_list`.
pub(crate) fn close(cmd_list: &HostList) {
    if any_sink_enabled() || cmd_list.card_zones.has_marks() {
        finalize_queries(cmd_list.raw_d3d_list(), &cmd_list.card_zones);
    }
}

fn finalize_queries(cmd: &d3d::ID3D12GraphicsCommandList, zones: &ListZones) {
    let mut inner = zones.guard();
    let n_marks = inner.spans.len() as u32;
    if !inner.recording || n_marks == 0 {
        return;
    }
    let Some(ring) = inner.ring.as_ref() else {
        return;
    };

    let measure_rb = card_times_enabled()
        && RESOLVE_SEQ
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(RESOLVE_PROBE_STRIDE);

    // SAFETY: `cmd` is open; indices `0..n_marks + 1 + measure_rb` fit inside `ring.capacity`
    // and both half-buffers fit inside `capacity * 16` bytes.
    unsafe {
        cmd.EndQuery(&ring.heap, d3d::D3D12_QUERY_TYPE_TIMESTAMP, n_marks);
        if measure_rb {
            let probe_offset = u64::from(ring.capacity) * 8;
            cmd.ResolveQueryData(
                &ring.heap,
                d3d::D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                n_marks + 1,
                &ring.readback,
                probe_offset,
            );
            cmd.EndQuery(&ring.heap, d3d::D3D12_QUERY_TYPE_TIMESTAMP, n_marks + 1);
        }
        let resolve_len = n_marks + 1 + u32::from(measure_rb);
        cmd.ResolveQueryData(
            &ring.heap,
            d3d::D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            resolve_len,
            &ring.readback,
            0,
        );
    }

    inner.resolved_ticks = (n_marks as usize) + 1;
    inner.probed_readback = measure_rb;
}

/// Submission metadata capturing serial number, host queue clock, and prior fence wait bits.
#[derive(Clone, Copy, Default)]
pub(crate) struct SubmitStamp {
    serial: u64,
    clock_ticks: u64,
    waits: u8,
}
pub(crate) use SubmitStamp as Sending;

impl SubmitStamp {
    const EMPTY: Self = Self {
        serial: 0,
        clock_ticks: 0,
        waits: 0,
    };

    fn sample(host_ctx: &Host, queue: usize) -> Self {
        let serial = SUBMISSION_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
        let clock_ticks = host_ctx.queue_clock(queue).map_or(0, |(ticks, _)| ticks);
        let waits = PENDING_WAIT_FLAGS[queue].swap(0, Ordering::Relaxed);
        Self {
            serial,
            clock_ticks,
            waits,
        }
    }
}

/// Lock-free cross-thread handoff slot populated on submission and read on flight landing.
pub(crate) struct AsyncSubmitSlot {
    serial: AtomicU64,
    clock_ticks: AtomicU64,
    waits: AtomicU8,
}
pub(crate) use AsyncSubmitSlot as SendingSlot;

impl AsyncSubmitSlot {
    pub(crate) const fn new() -> Self {
        Self {
            serial: AtomicU64::new(0),
            clock_ticks: AtomicU64::new(0),
            waits: AtomicU8::new(0),
        }
    }

    pub(crate) fn record(&self, host_ctx: &Host, queue: usize) {
        if !card_times_enabled() {
            return;
        }
        if self.serial.load(Ordering::Relaxed) != 0 {
            PENDING_WAIT_FLAGS[queue].store(0, Ordering::Relaxed);
            return;
        }
        let stamp = SubmitStamp::sample(host_ctx, queue);
        self.clock_ticks.store(stamp.clock_ticks, Ordering::Relaxed);
        self.waits.store(stamp.waits, Ordering::Relaxed);
        self.serial.store(stamp.serial, Ordering::Release);
    }

    pub(crate) fn load(&self) -> SubmitStamp {
        let serial = self.serial.load(Ordering::Acquire);
        if serial == 0 {
            return SubmitStamp::EMPTY;
        }
        SubmitStamp {
            serial,
            clock_ticks: self.clock_ticks.load(Ordering::Relaxed),
            waits: self.waits.load(Ordering::Relaxed),
        }
    }
}

/// Timestamp record for a layer-internal command list (upload, prelude, present, etc.).
pub(crate) struct LayerRecord {
    list_ptr: usize,
    zones: ListZones,
    queue: usize,
    dispatched_early: bool,
    pre_coalesced: bool,
    before_index: Option<usize>,
    early_stamp: SubmitStamp,
}
pub(crate) use LayerRecord as Layer;

fn recycled_layers() -> &'static Mutex<Vec<LayerRecord>> {
    static FREELIST: OnceLock<Mutex<Vec<LayerRecord>>> = OnceLock::new();
    FREELIST.get_or_init(|| Mutex::new(Vec::new()))
}

/// Starts a timestamp zone on a layer-internal command list.
pub(crate) fn layer(cmd: &d3d::ID3D12GraphicsCommandList, ahead: bool, label: &'static str) {
    start_layer_zone(cmd, ahead, false, label);
}

/// Starts a timestamp zone for a pre-submission layer list merged into `ExecuteCommandLists`.
pub(crate) fn layer_coalesced_ahead(cmd: &d3d::ID3D12GraphicsCommandList, label: &'static str) {
    start_layer_zone(cmd, false, true, label);
}

fn start_layer_zone(
    cmd: &d3d::ID3D12GraphicsCommandList,
    dispatched_early: bool,
    pre_coalesced: bool,
    label: &'static str,
) {
    let live =
        card_times_enabled() || pegasus_tracy::connected() || crate::diag_snapshot::is_recording();
    if !any_sink_enabled() || !live {
        return;
    }

    let cached = recycled_layers()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .pop();
    let mut rec = match cached {
        Some(item) => item,
        None => {
            let Some(ring) = TimestampRing::allocate(3) else {
                return;
            };
            let zones = ListZones::default();
            zones.guard().ring = Some(ring);
            LayerRecord {
                list_ptr: 0,
                zones,
                queue: crate::queues::MAIN,
                dispatched_early: false,
                pre_coalesced: false,
                before_index: None,
                early_stamp: SubmitStamp::EMPTY,
            }
        }
    };

    rec.zones.reset();
    rec.list_ptr = cmd.as_raw() as usize;
    rec.queue = crate::queues::MAIN;
    rec.dispatched_early = dispatched_early;
    rec.pre_coalesced = pre_coalesced;
    rec.before_index = pre_coalesced.then_some(0);
    rec.early_stamp = SubmitStamp::EMPTY;

    emit_mark(
        cmd,
        &rec.zones,
        (label.as_ptr() as u64) | 1,
        None,
        Cow::Borrowed(label),
    );
    THREAD_LAYER_QUEUE.with(|q| q.borrow_mut().push(rec));
}

/// Closes and resolves the timestamp zone of a layer-internal command list.
pub(crate) fn layer_close(cmd: &d3d::ID3D12GraphicsCommandList) {
    if !any_sink_enabled() && THREAD_LAYER_QUEUE.with(|q| q.borrow().is_empty()) {
        return;
    }
    let ptr = cmd.as_raw() as usize;
    THREAD_LAYER_QUEUE.with(|q| {
        let mut queue = q.borrow_mut();
        let found = queue
            .iter_mut()
            .rev()
            .find(|item| item.list_ptr == ptr && item.zones.guard().resolved_ticks == 0);
        if let Some(rec) = found {
            finalize_queries(cmd, &rec.zones);
            if rec.dispatched_early
                && card_times_enabled()
                && let Some(host_ctx) = crate::host::host()
            {
                rec.early_stamp = SubmitStamp::sample(host_ctx, crate::queues::MAIN);
            }
        }
    });
}

/// Sets a fence-wait bit (`WAIT_*`) queued onto `queue` ahead of the next submission.
pub(crate) fn behind(queue: usize, wait_bit: u8) {
    if card_times_enabled() {
        PENDING_WAIT_FLAGS[queue].fetch_or(wait_bit, Ordering::Relaxed);
    }
}

fn wait_reason_phrase(mask: u8) -> &'static str {
    match mask {
        0 => "with no queue wait ahead of it",
        WAIT_COPY => "held by a queue wait on the copy queue",
        WAIT_OTHER => "held by a queue wait on the other queue",
        WAIT_FETCH => "held by a queue wait on the relay's fetch",
        _ => "held by queue waits of more than one kind",
    }
}

/// Captures the submission stamp for the calling thread's upcoming `ExecuteCommandLists`.
pub(crate) fn sending(host_ctx: &Host, queue: usize) {
    if !card_times_enabled() {
        return;
    }
    if THREAD_SUBMIT_STAMP.get().serial == 0 {
        THREAD_SUBMIT_STAMP.set(SubmitStamp::sample(host_ctx, queue));
    } else {
        PENDING_WAIT_FLAGS[queue].store(0, Ordering::Relaxed);
    }
}

/// Consumes and returns the calling thread's recorded submission stamp.
pub(crate) fn sent_at() -> SubmitStamp {
    THREAD_SUBMIT_STAMP.replace(SubmitStamp::EMPTY)
}

/// Orders unplaced layer lists on the calling thread directly ahead of title list `run_idx`.
pub(crate) fn layers_before(run_idx: usize, queue: usize) {
    if !any_sink_enabled() && THREAD_LAYER_QUEUE.with(|q| q.borrow().is_empty()) {
        return;
    }
    THREAD_LAYER_QUEUE.with(|q| {
        for rec in q.borrow_mut().iter_mut() {
            if !rec.dispatched_early && rec.before_index.is_none() {
                rec.before_index = Some(run_idx);
                rec.queue = queue;
            }
        }
    });
}

/// Extracts all layer lists attached to a submission in execution order.
pub(crate) fn layers_sent(run_count: usize, queue: usize) -> Vec<LayerRecord> {
    if !any_sink_enabled() && THREAD_LAYER_QUEUE.with(|q| q.borrow().is_empty()) {
        return Vec::new();
    }
    layers_before(run_count, queue);
    let mut taken = THREAD_LAYER_QUEUE.with(|q| std::mem::take(&mut *q.borrow_mut()));
    taken.sort_by_key(|r| {
        (
            r.before_index.unwrap_or(0),
            !r.dispatched_early,
            !r.pre_coalesced,
        )
    });
    taken
}

/// Recycles layer lists created for a synchronously waited submission without consuming timestamps.
pub(crate) use discard_pending_layers as layers_unread;

pub(crate) fn discard_pending_layers() {
    if !any_sink_enabled() && THREAD_LAYER_QUEUE.with(|q| q.borrow().is_empty()) {
        return;
    }
    let _ = THREAD_SUBMIT_STAMP.replace(SubmitStamp::EMPTY);
    let unused = THREAD_LAYER_QUEUE.with(|q| std::mem::take(&mut *q.borrow_mut()));
    recycled_layers()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .extend(unused);
}

/// Consumes landed layer lists ordered at or before `run_idx` and recycles their query rings.
pub(crate) fn layers_landed(
    layers: &mut Vec<LayerRecord>,
    run_idx: usize,
    flight_stamp: SubmitStamp,
) {
    if layers.is_empty() {
        return;
    }
    let split = layers
        .iter()
        .position(|r| r.before_index.unwrap_or(0) > run_idx)
        .unwrap_or(layers.len());
    let completed: Vec<LayerRecord> = layers.drain(..split).collect();
    for rec in &completed {
        let stamp = if rec.dispatched_early {
            rec.early_stamp
        } else {
            flight_stamp
        };
        ingest_landed(rec.queue, &rec.zones, stamp);
    }
    recycled_layers()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .extend(completed);
}

struct TracyClockRow {
    row: pegasus_tracy::CardRow,
    last_calibrated: Mutex<Instant>,
}

fn tracy_gpu_row(queue: usize) -> Option<&'static pegasus_tracy::CardRow> {
    static GPU_ROWS: [OnceLock<Option<TracyClockRow>>; 2] = [const { OnceLock::new() }; 2];
    let host_ctx = crate::host::host()?;
    let holder = GPU_ROWS[queue]
        .get_or_init(|| {
            let built = host_ctx.queue_clock(queue).and_then(|(ticks, hz)| {
                let title = match queue {
                    0 => "card: graphics queue",
                    _ => "card: compute queue",
                };
                let ns_per_tick = (1e9 / hz.max(1) as f64) as f32;
                pegasus_tracy::CardRow::new(title, ticks as i64, ns_per_tick)
            });
            if built.is_none() {
                tracing::warn!(
                    queue,
                    "cardzones: failed to calibrate Tracy GPU clock for queue"
                );
            }
            built.map(|row| TracyClockRow {
                row,
                last_calibrated: Mutex::new(Instant::now()),
            })
        })
        .as_ref()?;

    let mut last = holder
        .last_calibrated
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    if last.elapsed().as_secs() >= 1
        && let Some((ticks, _)) = host_ctx.queue_clock(queue)
    {
        holder.row.sync(ticks as i64);
        *last = Instant::now();
    }
    Some(&holder.row)
}

/// Samples a submission stamp directly from a standalone D3D12 command queue.
pub(crate) fn stamp_for_queue(queue: &d3d::ID3D12CommandQueue) -> SubmitStamp {
    if !card_times_enabled() {
        return SubmitStamp::EMPTY;
    }
    let serial = SUBMISSION_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
    let mut gpu_ts = 0u64;
    let mut cpu_ts = 0u64;
    // SAFETY: Valid D3D12 command queue and stack output pointers.
    let ok = unsafe { queue.GetClockCalibration(&mut gpu_ts, &mut cpu_ts) }.is_ok();
    SubmitStamp {
        serial,
        clock_ticks: if ok { gpu_ts } else { 0 },
        waits: 0,
    }
}

/// Ingests resolved GPU timestamps from a completed host-side async-compute list.
pub(crate) fn land_compute_zones(zones: &ListZones, stamp: SubmitStamp) {
    if any_sink_enabled() || zones.has_marks() {
        ingest_landed(crate::queues::COMPUTE, zones, stamp);
    }
}

/// Ingests resolved GPU timestamps for `list` once its flight completes on `queue`.
pub(crate) fn landed(queue: usize, list: &HostList, stamp: SubmitStamp) {
    crate::diag_snapshot::targets::mark_list_landed(list.id());
    if any_sink_enabled() || list.card_zones.has_marks() {
        ingest_landed(queue, &list.card_zones, stamp);
    }
}

#[derive(Default, Clone, Copy)]
struct SpanAccumulator {
    count: u64,
    sum_ticks: u64,
    max_ticks: u64,
}

impl SpanAccumulator {
    #[inline]
    fn add_nonzero(&mut self, ticks: u64) {
        if ticks == 0 {
            return;
        }
        self.count += 1;
        self.sum_ticks += ticks;
        if ticks > self.max_ticks {
            self.max_ticks = ticks;
        }
    }

    #[inline]
    fn add_any(&mut self, ticks: u64) {
        self.count += 1;
        self.sum_ticks += ticks;
        if ticks > self.max_ticks {
            self.max_ticks = ticks;
        }
    }
}

struct CompletedSpanWindow {
    start_tick: u64,
    finish_tick: u64,
    stamp: SubmitStamp,
    final_label: Cow<'static, str>,
}

struct QueueAggregator {
    zones: HashMap<String, SpanAccumulator>,
    readback_cost: SpanAccumulator,
    windows: Vec<CompletedSpanWindow>,
    frontier_tick: u64,
    frontier_label: Cow<'static, str>,
    frontier_serial: u64,
}

impl QueueAggregator {
    fn empty() -> Self {
        Self {
            zones: HashMap::new(),
            readback_cost: SpanAccumulator::default(),
            windows: Vec::new(),
            frontier_tick: 0,
            frontier_label: Cow::Borrowed(""),
            frontier_serial: 0,
        }
    }
}

fn queue_aggregator(queue: usize) -> &'static Mutex<QueueAggregator> {
    static AGGREGATORS: [OnceLock<Mutex<QueueAggregator>>; 2] = [const { OnceLock::new() }; 2];
    AGGREGATORS[queue].get_or_init(|| Mutex::new(QueueAggregator::empty()))
}

fn ingest_landed(queue: usize, zones: &ListZones, stamp: SubmitStamp) {
    let mut inner = zones.guard();
    let expected = inner.spans.len() + 1;
    let Some(ring) = inner
        .ring
        .as_ref()
        .filter(|_| inner.resolved_ticks == expected)
    else {
        return;
    };
    let read_len = inner.resolved_ticks + usize::from(inner.probed_readback);
    // SAFETY: The flight has landed, so D3D12 finished writing all `read_len` resolved timestamps.
    let timestamps = unsafe { std::slice::from_raw_parts(ring.mapped_ticks, read_len) };

    if inner.forensic_active {
        inner.forensic_active = false;
        push_forensic_batch(queue, &mut inner, timestamps);
    }

    if card_times_enabled() {
        record_card_times_samples(queue, &inner, timestamps, stamp);
    }

    if pegasus_tracy::ON
        && pegasus_tracy::connected()
        && let Some(row) = tracy_gpu_row(queue)
    {
        emit_tracy_spans(row, &inner.spans, timestamps);
    }
}

fn push_forensic_batch(queue: usize, inner: &mut RecorderInner, timestamps: &[u64]) {
    let hz_opt = crate::host::host()
        .and_then(|h| h.queue_clock(queue))
        .map(|(_, hz)| hz)
        .filter(|&hz| hz > 0);
    let queue_label = if queue == crate::queues::MAIN {
        "graphics"
    } else {
        "compute"
    };
    let mut tags = std::mem::take(&mut inner.forensic_tags);
    if tags.len() < inner.spans.len() {
        tags.resize_with(inner.spans.len(), || None);
    }

    let mut landed_batch = Vec::with_capacity(inner.spans.len());
    for (i, span) in inner.spans.iter().enumerate() {
        let begin_tick = timestamps[i];
        let end_tick = timestamps[i + 1];
        let elapsed = end_tick.saturating_sub(begin_tick);
        let gpu_ms = hz_opt.map_or(0.0, |hz| (elapsed as f64) * 1000.0 / (hz as f64));
        let mut meta = tags[i].take().unwrap_or_default();
        if meta.kind == PassKind::Other {
            if span.name.as_ref() == LIST_OPEN_ZONE {
                meta.kind = PassKind::ListOpen;
            } else if span.name.starts_with("layer:") {
                meta.kind = PassKind::Layer;
            }
        }
        landed_batch.push(LandedPass {
            queue: queue_label,
            outer_scope: span.phase,
            label: span.name.as_ref().to_owned(),
            gpu_ms,
            begin_tick,
            end_tick,
            meta,
        });
    }
    crate::diag_snapshot::passes::push_landed(landed_batch);
}

fn record_card_times_samples(
    queue: usize,
    inner: &RecorderInner,
    timestamps: &[u64],
    stamp: SubmitStamp,
) {
    let mut agg = queue_aggregator(queue)
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    for (i, span) in inner.spans.iter().enumerate() {
        let delta = timestamps[i + 1].saturating_sub(timestamps[i]);
        if let Some(acc) = agg.zones.get_mut(span.name.as_ref()) {
            acc.add_any(delta);
        } else {
            let mut acc = SpanAccumulator::default();
            acc.add_any(delta);
            agg.zones.insert(span.name.as_ref().to_owned(), acc);
        }
    }

    let mut list_finish = timestamps[inner.resolved_ticks - 1];
    if inner.probed_readback {
        let probe_end = timestamps[inner.resolved_ticks];
        agg.readback_cost
            .add_nonzero(probe_end.saturating_sub(list_finish));
        if probe_end > list_finish {
            list_finish = probe_end;
        }
    }
    if let Some(tail) = inner.spans.last() {
        agg.windows.push(CompletedSpanWindow {
            start_tick: timestamps[0],
            finish_tick: list_finish,
            stamp,
            final_label: tail.name.clone(),
        });
    }
}

fn emit_tracy_spans(row: &pegasus_tracy::CardRow, spans: &[RecordedSpan], timestamps: &[u64]) {
    let total = spans.len();
    let mut cursor = 0usize;
    while cursor < total {
        let active_phase = spans[cursor].phase;
        let phase_ptr = active_phase.map(str::as_ptr);
        let run_end = (cursor + 1..total)
            .find(|&j| spans[j].phase.map(str::as_ptr) != phase_ptr)
            .unwrap_or(total);
        if let Some(scope_title) = active_phase {
            row.begin(scope_title, timestamps[cursor] as i64);
        }
        for pos in cursor..run_end {
            row.begin(&spans[pos].name, timestamps[pos] as i64);
            row.end(timestamps[pos + 1] as i64);
        }
        if active_phase.is_some() {
            row.end(timestamps[run_end] as i64);
        }
        cursor = run_end;
    }
}

#[derive(Default)]
struct QueueGapReport {
    all_gaps: SpanAccumulator,
    same_submit: SpanAccumulator,
    unsent_idle: SpanAccumulator,
    queued_wait: SpanAccumulator,
    wait_buckets: [SpanAccumulator; 8],
    late_buckets: [SpanAccumulator; 8],
    lead_buckets: [SpanAccumulator; 8],
    unknown_clock: SpanAccumulator,
    after_zone: HashMap<String, SpanAccumulator>,
}

fn compute_queue_gaps(agg: &mut QueueAggregator, late_window_ticks: u64) -> QueueGapReport {
    let mut ordered = std::mem::take(&mut agg.windows);
    ordered.sort_unstable_by_key(|win| win.start_tick);
    let mut report = QueueGapReport::default();

    for win in ordered {
        if agg.frontier_tick != 0 && win.start_tick > agg.frontier_tick {
            let gap = win.start_tick - agg.frontier_tick;
            report.all_gaps.add_nonzero(gap);

            let attributable = if win.stamp.serial != 0 && win.stamp.serial == agg.frontier_serial {
                report.same_submit.add_nonzero(gap);
                gap
            } else if win.stamp.clock_ticks == 0 {
                report.unknown_clock.add_nonzero(gap);
                0
            } else {
                let midpoint = win
                    .stamp
                    .clock_ticks
                    .clamp(agg.frontier_tick, win.start_tick);
                let pre_submit = midpoint - agg.frontier_tick;
                let post_submit = win.start_tick - midpoint;
                report.unsent_idle.add_nonzero(pre_submit);
                report.queued_wait.add_nonzero(post_submit);

                let mask_idx = usize::from(win.stamp.waits & 7);
                report.wait_buckets[mask_idx].add_nonzero(post_submit);
                let lead_ticks = agg.frontier_tick.saturating_sub(win.stamp.clock_ticks);
                report.lead_buckets[mask_idx].add_nonzero(lead_ticks);
                if lead_ticks < late_window_ticks {
                    report.late_buckets[mask_idx].add_nonzero(post_submit);
                }
                post_submit
            };

            if attributable > 0 {
                let key = agg.frontier_label.as_ref();
                if let Some(entry) = report.after_zone.get_mut(key) {
                    entry.add_nonzero(attributable);
                } else {
                    let mut acc = SpanAccumulator::default();
                    acc.add_nonzero(attributable);
                    report.after_zone.insert(key.to_owned(), acc);
                }
            }
        }

        if win.finish_tick >= agg.frontier_tick {
            agg.frontier_tick = win.finish_tick;
            agg.frontier_label = win.final_label;
            agg.frontier_serial = win.stamp.serial;
        }
    }
    report
}

/// Latest `CARD_TIMES` MAIN-queue per-frame breakdown published lock-free for
/// Operation Chronos (`unsent_idle_ms`, `all_gaps_ms`, `gpu_active_ms` as `f64::to_bits()`).
static CHRONOS_MAIN_UNSENT_BITS: AtomicU64 = AtomicU64::new(0);
static CHRONOS_MAIN_GAPS_BITS: AtomicU64 = AtomicU64::new(0);
static CHRONOS_MAIN_ACTIVE_BITS: AtomicU64 = AtomicU64::new(0);
static CHRONOS_MAIN_PUBLISHED: AtomicBool = AtomicBool::new(false);

/// Returns the most recent `CARD_TIMES` MAIN-queue per-frame timing
/// `(not_yet_sent_ms, between_lists_ms, gpu_active_ms)` when `PEGASUS_CARD_TIMES=1`
/// has published at least one window; `None` otherwise.
#[inline]
pub(crate) fn latest_chronos_timing() -> Option<(f64, f64, f64)> {
    if !CHRONOS_MAIN_PUBLISHED.load(Ordering::Acquire) {
        return None;
    }
    Some((
        f64::from_bits(CHRONOS_MAIN_UNSENT_BITS.load(Ordering::Relaxed)),
        f64::from_bits(CHRONOS_MAIN_GAPS_BITS.load(Ordering::Relaxed)),
        f64::from_bits(CHRONOS_MAIN_ACTIVE_BITS.load(Ordering::Relaxed)),
    ))
}

/// Logs the `PEGASUS_CARD_TIMES` breakdown across graphics and compute queues.
pub(crate) use emit_card_times_report as report;

pub(crate) fn emit_card_times_report() {
    if !card_times_enabled() {
        return;
    }
    let frames = FRAME_DENOMINATOR.swap(0, Ordering::Relaxed).max(1) as f64;
    let mut zone_rows: Vec<(f64, f64, f64, String)> = Vec::new();
    let mut queue_sums = [(0.0f64, 0usize); 2];
    let mut tail_stage_ms: HashMap<String, f64> = HashMap::new();
    let mut wait_lines: Vec<String> = Vec::new();

    for queue_idx in [0usize, 1usize] {
        let clock_hz = crate::host::host()
            .and_then(|h| h.queue_clock(queue_idx))
            .map(|(_, hz)| hz)
            .filter(|&hz| hz > 0);
        let late_ticks = clock_hz.map_or(0, |hz| hz * LATE_SUBMIT_THRESHOLD_MS / 1000);

        let (taken_zones, gaps) = {
            let mut agg = queue_aggregator(queue_idx)
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            let gaps = compute_queue_gaps(&mut agg, late_ticks);
            (std::mem::take(&mut agg.zones), gaps)
        };

        // Leave queue out (and carry readback stats forward) if it has no samples or no clock.
        if taken_zones.is_empty() {
            continue;
        }
        let Some(hz) = clock_hz else {
            continue;
        };
        let rb_stat = std::mem::take(
            &mut queue_aggregator(queue_idx)
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .readback_cost,
        );

        let to_ms = |ticks: u64| (ticks as f64) * 1000.0 / (hz as f64);
        let suffix = if queue_idx == 0 {
            ""
        } else {
            " (compute queue)"
        };

        let queue_total_ms = taken_zones
            .values()
            .map(|acc| to_ms(acc.sum_ticks))
            .sum::<f64>()
            / frames;
        queue_sums[queue_idx] = (queue_total_ms, taken_zones.len());

        for (label, acc) in &taken_zones {
            if let Some(chain) = label.strip_prefix(DRAW_ZONE_PREFIX) {
                let last_stage = chain.rsplit(" + ").next().unwrap_or(chain);
                *tail_stage_ms.entry(last_stage.to_owned()).or_default() +=
                    to_ms(acc.sum_ticks) / frames;
            }
        }

        for (label, acc) in taken_zones {
            zone_rows.push((
                to_ms(acc.sum_ticks) / frames,
                acc.count as f64 / frames,
                to_ms(acc.max_ticks),
                format!("{label}{suffix}"),
            ));
        }

        let mut add_gap_row = |acc: SpanAccumulator, title: String| {
            if acc.count > 0 {
                zone_rows.push((
                    to_ms(acc.sum_ticks) / frames,
                    acc.count as f64 / frames,
                    to_ms(acc.max_ticks),
                    title,
                ));
            }
        };

        add_gap_row(gaps.all_gaps, format!("{BETWEEN_LISTS_PREFIX}{suffix}"));
        add_gap_row(
            gaps.same_submit,
            format!("{BETWEEN_LISTS_PREFIX}: lists of one submission{suffix}"),
        );
        add_gap_row(
            gaps.unsent_idle,
            format!("{BETWEEN_LISTS_PREFIX}: a submission not yet sent{suffix}"),
        );
        add_gap_row(
            gaps.queued_wait,
            format!("{BETWEEN_LISTS_PREFIX}: a submission sent and not begun{suffix}"),
        );

        for (bucket, acc) in gaps.wait_buckets.into_iter().enumerate() {
            let reason = wait_reason_phrase(bucket as u8);
            if acc.count > 0 {
                let late = gaps.late_buckets[bucket];
                let lead = gaps.lead_buckets[bucket];
                wait_lines.push(format!(
                    "{reason}{suffix} {:.3} ms in {:.1} stretches, {:.3} ms of them in {:.1} behind a submission \
                     sent less than {LATE_SUBMIT_THRESHOLD_MS} ms before the list ahead of it ended, or later; {:.1} were \
                     sent earlier than that, by {:.2} ms on average and {:.2} at most",
                    to_ms(acc.sum_ticks) / frames,
                    acc.count as f64 / frames,
                    to_ms(late.sum_ticks) / frames,
                    late.count as f64 / frames,
                    lead.count as f64 / frames,
                    to_ms(lead.sum_ticks) / lead.count.max(1) as f64,
                    to_ms(lead.max_ticks),
                ));
            }
            add_gap_row(
                acc,
                format!(
                    "{BETWEEN_LISTS_PREFIX}: a submission sent and not begun, {reason}{suffix}"
                ),
            );
        }

        add_gap_row(
            gaps.unknown_clock,
            format!("{BETWEEN_LISTS_PREFIX}: when a submission was sent not read{suffix}"),
        );

        let extrapolated_rb = SpanAccumulator {
            count: rb_stat.count.saturating_mul(RESOLVE_PROBE_STRIDE),
            sum_ticks: rb_stat.sum_ticks.saturating_mul(RESOLVE_PROBE_STRIDE),
            max_ticks: rb_stat.max_ticks,
        };
        add_gap_row(
            extrapolated_rb,
            format!(
                "{BETWEEN_LISTS_PREFIX}: the lists' read-backs of their timestamps, by one in {RESOLVE_PROBE_STRIDE} measured{suffix}"
            ),
        );

        if queue_idx == crate::queues::MAIN {
            let unsent_ms = to_ms(gaps.unsent_idle.sum_ticks) / frames;
            let queued_wait_ms = to_ms(gaps.queued_wait.sum_ticks) / frames;
            let all_gaps_ms = to_ms(gaps.all_gaps.sum_ticks) / frames;
            let gpu_active_ms = (queue_total_ms - all_gaps_ms).max(0.0);
            CHRONOS_MAIN_UNSENT_BITS.store(unsent_ms.to_bits(), Ordering::Relaxed);
            CHRONOS_MAIN_GAPS_BITS.store(all_gaps_ms.to_bits(), Ordering::Relaxed);
            CHRONOS_MAIN_ACTIVE_BITS.store(gpu_active_ms.to_bits(), Ordering::Relaxed);
            CHRONOS_MAIN_PUBLISHED.store(true, Ordering::Release);
            crate::hud_telemetry::publish_card_times(
                unsent_ms,
                queued_wait_ms,
                all_gaps_ms,
                gpu_active_ms,
            );

            let mut predecessors: Vec<(String, SpanAccumulator)> =
                gaps.after_zone.into_iter().collect();
            predecessors.sort_by_key(|(_, acc)| Reverse(acc.sum_ticks));
            for (prev_name, acc) in predecessors.into_iter().take(3) {
                add_gap_row(
                    acc,
                    format!(
                        "{BETWEEN_LISTS_PREFIX}: a list the queue had and not begun, after {prev_name}"
                    ),
                );
            }
        }
    }

    zone_rows.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0));
    let heaviest_zones: Vec<String> = zone_rows
        .iter()
        .take(40)
        // Format "<name> <ms> (<stretches>, <longest ms>)" is parsed by bench_parse.py.
        .map(|(ms, cnt, peak, title)| format!("{title} {ms:.3} ({cnt:.1}, {peak:.3})"))
        .collect();

    let mut stage_rows: Vec<(String, f64)> = tail_stage_ms.into_iter().collect();
    stage_rows.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1));
    let heaviest_stages: Vec<String> = stage_rows
        .iter()
        .take(30)
        .map(|(title, ms)| format!("{title} {ms:.3}"))
        .collect();

    let lost_per_frame = DROPPED_MARKS.swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "{}",
        format_card_time_summary(
            frames,
            queue_sums,
            lost_per_frame,
            &heaviest_zones,
            stage_rows.len(),
            &heaviest_stages,
        )
    );

    crate::framewaits::report(frames);
    crate::host::report_present_breakdown(frames);
    crate::tablefill::report(frames);
    crate::descriptor::stage::carry_ways::report(frames);

    if !wait_lines.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (PEGASUS_CARD_TIMES), per frame over {frames:.0} \
             frames, by the waits put on their queue ahead of them: {}",
            wait_lines.join("; ")
        );
    }
}

/// Formats the `PEGASUS_CARD_TIMES` summary line consumed by `tools/bench_gate/bench_parse.py`.
fn format_card_time_summary(
    frames: f64,
    queue_sums: [(f64, usize); 2],
    lost_per_frame: f64,
    heaviest_zones: &[String],
    total_stages: usize,
    heaviest_stages: &[String],
) -> String {
    let [(gfx_ms, gfx_kinds), (cmp_ms, cmp_kinds)] = queue_sums;
    let zones_joined = heaviest_zones.join("; ");
    let stages_joined = heaviest_stages.join("; ");
    format!(
        "the card's time by what ran (PEGASUS_CARD_TIMES), per frame over {frames:.0} frames: graphics queue \
         {gfx_ms:.2} ms in {gfx_kinds} kinds, compute queue {cmp_ms:.2} ms in {cmp_kinds} kinds, \
         {lost_per_frame:.1} marks not taken (list full); the heaviest as ms a frame (stretches a frame, the longest \
         stretch in ms): {zones_joined}; the draws of all pipelines by the program of their last stage (the pixel program \
         where there is one), the heaviest thirty of {total_stages} as ms a frame: {stages_joined}",
    )
}

/// Builds and permanently caches the GPU zone label for a host pipeline.
pub(crate) fn pipeline(pso: &HostPipeline) -> Cow<'static, str> {
    let text: &'static str = pso.zone_name.get_or_init(|| {
        let stage_labels: Vec<Cow<'static, str>> = pso
            .stages
            .iter()
            .map(|st| program(st.shader.stage, &st.shader.hash))
            .collect();
        let combined = stage_labels.join(" + ");
        let owned = match (pso.compute, combined.is_empty()) {
            (true, true) => String::from("dispatches"),
            (true, false) => combined,
            (false, true) => String::from("draws"),
            (false, false) => format!("{DRAW_ZONE_PREFIX}{combined}"),
        };
        Box::leak(owned.into_boxed_str())
    });
    Cow::Borrowed(text)
}

fn friendly_shader_map() -> &'static HashMap<String, String> {
    static SHADER_NAMES: OnceLock<HashMap<String, String>> = OnceLock::new();
    SHADER_NAMES.get_or_init(|| {
        let mut table = HashMap::new();
        let Some(path) = pegasus_core::env::var_os("PEGASUS_SHADER_NAMES") else {
            return table;
        };
        let Ok(raw) = std::fs::read_to_string(path) else {
            return table;
        };
        for row in raw.lines() {
            let mut cols = row.split('\t');
            let (Some(hash_key), Some(friendly)) = (cols.next(), cols.next()) else {
                continue;
            };
            if !friendly.is_empty() {
                table.insert(hash_key.to_owned(), friendly.to_owned());
            }
        }
        table
    })
}

/// Returns a friendly shader label from `PEGASUS_SHADER_NAMES`, if configured.
pub(crate) fn external_shader_name(shader_hash: &str) -> Option<String> {
    friendly_shader_map().get(shader_hash).cloned()
}

/// Formats a shader `(stage, hash)` using `PEGASUS_SHADER_NAMES` when available.
pub(crate) fn program(shader_stage: &str, shader_hash: &str) -> Cow<'static, str> {
    match friendly_shader_map().get(shader_hash) {
        Some(label) if card_times_enabled() => {
            Cow::Owned(format!("{label} [{shader_stage} {shader_hash}]"))
        }
        Some(label) => Cow::Owned(label.clone()),
        None => Cow::Owned(format!("{shader_stage} {shader_hash}")),
    }
}

#[cfg(test)]
mod card_times_summary_tests {
    use super::format_card_time_summary;

    #[test]
    fn card_time_summary_preserves_bench_parse_markers() {
        let zones = [
            "draws: vertex 01 + pixel 02 1.250 (3.0, 0.700)".to_owned(),
            "between lists: lists of one submission 0.400 (12.0, 0.100)".to_owned(),
        ];
        let summary = format_card_time_summary(
            2.0,
            [(5.5, 40), (1.25, 7)],
            0.0,
            &zones,
            1,
            &["pixel 02 1.250".to_owned()],
        );
        println!("BENCHLINE:INFO {summary}");
        assert!(summary.contains(
            "graphics queue 5.50 ms in 40 kinds, compute queue 1.25 ms in 7 kinds, 0.0 marks not taken"
        ));
        assert!(
            summary.contains("(stretches a frame, the longest stretch in ms): draws: vertex 01")
        );
        assert!(summary.contains("0.100); the draws of all pipelines"));
    }
}
