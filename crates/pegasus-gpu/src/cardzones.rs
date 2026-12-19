//! PegasusVI GPU timestamp zone profiler (`PEGASUS_CARD_TIMES=1` & Tracy GPU rows).
//!
//! Records hardware `D3D12_QUERY_TYPE_TIMESTAMP` brackets on graphics and compute
//! command lists (never on copy queues, preserving Vulkan/vkd3d-proton transfer
//! queue legality), resolves them asynchronously without stalling submissions,
//! and aggregates per-pipeline GPU costs, inter-list queue gaps, and readback
//! overhead upon flight landing.

use std::borrow::Cow;
use std::cell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::host::{self as gpu_host};
use crate::pipeline::host::HostPipeline;

/// Initial list zone label before the first draw or dispatch.
pub(crate) const LIST_OPEN_ZONE: &str = "list start, before a draw or dispatch";

/// Queue fence wait bitmask flags tracking inter-submission stalls.
pub(crate) const WAIT_COPY: u8 = 0x01;
pub(crate) const WAIT_OTHER: u8 = 0x02;
pub(crate) const WAIT_FETCH: u8 = 0x04;

const READBACK_SAMPLE_STRIDE: u64 = 8;
const LATE_SUBMIT_MS: u64 = 1;
const DRAW_PREFIX: &str = "draws: ";
/// The name the time between lists goes under; `bench_parse.py` tells it
/// apart from the work by this start.
const GAP_TAG: &str = "between lists";

static OVERFLOW_MARKS: AtomicU64 = AtomicU64::new(0);
static PRESENTED_FRAMES: AtomicU64 = AtomicU64::new(0);
static CLOSE_COUNTER: AtomicU64 = AtomicU64::new(0);
static QUEUE_WAIT_BITS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];
static NEXT_SUBMIT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns true when `PEGASUS_CARD_TIMES` is active (set and non-zero).
pub(crate) use card_times_enabled as times;

#[inline(always)]
pub(crate) fn card_times_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_CARD_TIMES")
            .ok()
            // Taken as written, untrimmed: " 0" switches the times on.
            .is_some_and(|raw| !raw.is_empty() && raw != "0")
    })
}

#[inline(always)]
fn profiling_active() -> bool {
    pegasus_tracy::ON || card_times_enabled() || crate::diag_snapshot::is_recording()
}

/// Returns true when graphics draws are split by pipeline rather than render-target set.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    card_times_enabled() || crate::diag_snapshot::is_recording()
}

fn max_marks_per_list() -> usize {
    if card_times_enabled() || crate::diag_snapshot::is_recording() {
        4095
    } else {
        255
    }
}

/// Increments the frame denominator used by [`report`].
pub(crate) use record_presented_frame as frame;

#[inline(always)]
pub(crate) fn record_presented_frame() {
    if card_times_enabled() {
        PRESENTED_FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    static ACTIVE_TITLE_SCOPE: cell::Cell<Option<&'static str>> = const { cell::Cell::new(None) };
    static PENDING_LAYERS: cell::RefCell<Vec<LayerRecord>> = const { cell::RefCell::new(Vec::new()) };
    static SUBMIT_META: cell::Cell<SubmitStamp> = const { cell::Cell::new(SubmitStamp::BLANK) };
}

/// Sets the calling thread's outer title render-phase label, returning the previous label.
pub fn title_records(label: Option<&'static str>) -> Option<&'static str> {
    ACTIVE_TITLE_SCOPE.replace(label)
}

struct QueryRing {
    heap: d3d12::ID3D12QueryHeap,
    readback: d3d12::ID3D12Resource,
    mapped_u64: *const u64,
    slot_cap: u32,
}

struct ZoneMark {
    outer_scope: Option<&'static str>,
    label: Cow<'static, str>,
}

#[derive(Default)]
struct ListZoneState {
    queries: Option<QueryRing>,
    entries: Vec<ZoneMark>,
    active: bool,
    resolved_count: usize,
    measured_resolve: bool,
    forensic_recorded: bool,
    forensic_meta: Vec<Option<crate::diag_snapshot::passes::ForensicPassMeta>>,
}

// SAFETY: `mapped_u64` points to a persistently mapped D3D12 readback buffer owned by `QueryRing`.
unsafe impl Send for ListZoneState {}

/// Per-command-list GPU timestamp zone recorder.
#[derive(Default)]
pub(crate) struct ListZones {
    last_key: AtomicU64,
    inner: Mutex<ListZoneState>,
}
pub(crate) use ListZones as OnList;

impl ListZones {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, ListZoneState> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// True if at least one timestamp mark was recorded onto this list since last reset.
    #[inline(always)]
    pub(crate) fn has_marks(&self) -> bool {
        self.last_key.load(Ordering::Relaxed) != 0
    }

    /// Clears recorded marks so a recycled command list starts fresh.
    pub(crate) fn reset(&self) {
        if !profiling_active() && !self.has_marks() {
            return;
        }
        self.last_key.store(0, Ordering::Relaxed);
        let mut st = self.lock_state();
        st.entries.clear();
        st.active = false;
        st.resolved_count = 0;
        st.measured_resolve = false;
        st.forensic_recorded = false;
        st.forensic_meta.clear();
    }

    /// Clears only the dedup key before replaying a captured micro-stream onto its own list.
    #[inline]
    pub(crate) fn reset_last_key(&self) {
        self.last_key.store(0, Ordering::Relaxed);
    }
}

/// Resets marks on an unsubmitted command list so landing never reads stale timestamps.
pub(crate) fn discard(cmd_list: &gpu_host::HostList) {
    cmd_list.card_zones.reset();
}

fn allocate_query_ring(slot_cap: u32) -> Option<QueryRing> {
    let host_ref = crate::host::host()?;
    let device = &host_ref.device;
    let heap_desc = d3d12::D3D12_QUERY_HEAP_DESC {
        Type: d3d12::D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        Count: slot_cap,
        NodeMask: 0,
    };
    let mut query_heap: Option<d3d12::ID3D12QueryHeap> = None;
    let rb_props = d3d12::D3D12_HEAP_PROPERTIES {
        Type: d3d12::D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let rb_desc = d3d12::D3D12_RESOURCE_DESC {
        Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(slot_cap).saturating_mul(16),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut rb_buf: Option<d3d12::ID3D12Resource> = None;
    let mut mapped_ptr = std::ptr::null_mut();

    // SAFETY: standard D3D12 timestamp query heap + persistently mapped readback buffer creation.
    unsafe {
        device.CreateQueryHeap(&heap_desc, &mut query_heap).ok()?;
        device
            .CreateCommittedResource(
                &rb_props,
                d3d12::D3D12_HEAP_FLAG_NONE,
                &rb_desc,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb_buf,
            )
            .ok()?;
        rb_buf.as_ref()?.Map(0, None, Some(&mut mapped_ptr)).ok()?;
    }
    let readback = rb_buf?;
    crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &rb_props, &readback);
    Some(QueryRing {
        heap: query_heap?,
        readback,
        mapped_u64: mapped_ptr.cast(),
        slot_cap,
    })
}

/// Inserts a GPU timestamp boundary on `list` when `tag_key` or active title scope changes.
#[inline(always)]
pub(crate) fn mark(
    list: &gpu_host::HostList,
    tag_key: u64,
    label_fn: impl FnOnce() -> Cow<'static, str>,
) {
    if !profiling_active() {
        return;
    }
    let scope = ACTIVE_TITLE_SCOPE.get();
    let scope_mix = scope.map_or(0u64, |s| (s.as_ptr() as u64).rotate_left(32));
    let combined_key = (tag_key ^ scope_mix) | 1;
    if list.card_zones.last_key.load(Ordering::Relaxed) != combined_key {
        if list.coalesce.is_stream_capturing() {
            let label = label_fn();
            let is_list_open = matches!(&label, Cow::Borrowed(s) if *s == LIST_OPEN_ZONE);
            if list
                .coalesce
                .push_card_zone(list, combined_key, scope, label.clone(), is_list_open)
            {
                list.card_zones
                    .last_key
                    .store(combined_key, Ordering::Relaxed);
                return;
            }
            record_mark_on(
                list.raw_d3d_list(),
                &list.card_zones,
                combined_key,
                scope,
                label,
            );
            return;
        }
        record_mark_on(
            list.raw_d3d_list(),
            &list.card_zones,
            combined_key,
            scope,
            label_fn(),
        );
    }
}

/// Marks a layer-internal GPU work zone on `list`.
#[inline(always)]
pub(crate) fn own(list: &gpu_host::HostList, label: &'static str) {
    mark(list, label.as_ptr() as u64, || Cow::Borrowed(label));
}

/// Marks a layer-internal GPU work zone on an arbitrary open command list and
/// its dedicated `ListZones` (used by host-side async-compute RT lists).
#[inline(always)]
pub(crate) fn own_on(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    zones: &ListZones,
    label: &'static str,
) {
    if !profiling_active() {
        return;
    }
    let key = (label.as_ptr() as u64) | 1;
    if zones.last_key.load(Ordering::Relaxed) != key {
        record_mark_on(cmd, zones, key, None, Cow::Borrowed(label));
    }
}

/// Closes and resolves timestamps on an arbitrary open command list and its
/// dedicated `ListZones`.
pub(crate) fn close_on(cmd: &d3d12::ID3D12GraphicsCommandList, zones: &ListZones) {
    if !profiling_active() && !zones.has_marks() {
        return;
    }
    resolve_on(cmd, zones);
}

/// Attaches or updates rich pass metadata on the most recently opened zone of `list`
/// during a 1-frame `F10` forensic snapshot. Zero cost when not recording.
pub(crate) fn set_current_forensic_meta(
    list: &gpu_host::HostList,
    update: impl FnOnce(&mut crate::diag_snapshot::passes::ForensicPassMeta),
) {
    if !crate::diag_snapshot::is_recording() {
        return;
    }
    let mut st = list.card_zones.lock_state();
    if !st.active || st.entries.is_empty() {
        return;
    }
    st.forensic_recorded = true;
    let idx = st.entries.len() - 1;
    if st.forensic_meta.len() <= idx {
        st.forensic_meta.resize_with(idx + 1, || None);
    }
    let slot = st.forensic_meta[idx].get_or_insert_with(Default::default);
    update(slot);
}

/// Replays a captured `CmdStream` timestamp mark onto `cmd` and `zones`, preserving
/// exact GPU timestamp order across merged Coalesce 2.0 command lists.
pub(crate) fn record_mark_raw(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    zones: &ListZones,
    combined_key: u64,
    outer_scope: Option<&'static str>,
    label: Cow<'static, str>,
) {
    if !profiling_active() {
        return;
    }
    if zones.last_key.load(Ordering::Relaxed) != combined_key {
        record_mark_on(cmd, zones, combined_key, outer_scope, label);
    }
}

fn record_mark_on(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    zones: &ListZones,
    combined_key: u64,
    outer_scope: Option<&'static str>,
    label: Cow<'static, str>,
) {
    zones.last_key.store(combined_key, Ordering::Relaxed);
    let mut st = zones.lock_state();
    let forensic = crate::diag_snapshot::is_recording();
    if forensic {
        st.forensic_recorded = true;
    }
    if st.entries.is_empty() {
        st.active = card_times_enabled() || pegasus_tracy::connected() || forensic;
        let needed = max_marks_per_list() as u32 + 2;
        if st.active && st.queries.as_ref().is_none_or(|q| q.slot_cap < needed) {
            st.queries = allocate_query_ring(needed);
            st.active = st.queries.is_some();
        }
    }
    if !st.active {
        return;
    }
    if st.entries.len() >= max_marks_per_list() {
        OVERFLOW_MARKS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let query_idx = st.entries.len() as u32;
    if let Some(q) = &st.queries {
        // SAFETY: `cmd` is open and `query_idx < q.slot_cap`.
        unsafe { cmd.EndQuery(&q.heap, d3d12::D3D12_QUERY_TYPE_TIMESTAMP, query_idx) };
    }
    st.entries.push(ZoneMark { outer_scope, label });
    if st.forensic_recorded {
        st.forensic_meta.push(None);
    }
}

/// Writes the closing timestamp and resolves all recorded timestamps on `cmd_list`.
pub(crate) fn close(cmd_list: &gpu_host::HostList) {
    if !profiling_active() && !cmd_list.card_zones.has_marks() {
        return;
    }
    resolve_on(cmd_list.raw_d3d_list(), &cmd_list.card_zones);
}

fn resolve_on(cmd: &d3d12::ID3D12GraphicsCommandList, zones: &ListZones) {
    let mut st = zones.lock_state();
    let count = st.entries.len() as u32;
    if !st.active || count == 0 {
        return;
    }
    let Some(q) = &st.queries else {
        return;
    };
    let sample_resolve = card_times_enabled()
        && CLOSE_COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(READBACK_SAMPLE_STRIDE);

    // SAFETY: `cmd` is open; query indices and readback buffer offsets stay within `q.slot_cap`.
    unsafe {
        cmd.EndQuery(&q.heap, d3d12::D3D12_QUERY_TYPE_TIMESTAMP, count);
        if sample_resolve {
            let scratch_off = u64::from(q.slot_cap) * 8;
            cmd.ResolveQueryData(
                &q.heap,
                d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                count + 1,
                &q.readback,
                scratch_off,
            );
            cmd.EndQuery(&q.heap, d3d12::D3D12_QUERY_TYPE_TIMESTAMP, count + 1);
        }
        let total_queries = count + 1 + u32::from(sample_resolve);
        cmd.ResolveQueryData(
            &q.heap,
            d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            total_queries,
            &q.readback,
            0,
        );
    }
    st.resolved_count = count as usize + 1;
    st.measured_resolve = sample_resolve;
}

/// Metadata identifying the submission that issued a command list and any prior queue waits.
#[derive(Clone, Copy, Default)]
pub(crate) struct SubmitStamp {
    seq: u64,
    queue_clock: u64,
    wait_mask: u8,
}
pub(crate) use SubmitStamp as Sending;

impl SubmitStamp {
    const BLANK: Self = Self {
        seq: 0,
        queue_clock: 0,
        wait_mask: 0,
    };

    fn capture(host: &gpu_host::Host, queue: usize) -> Self {
        let seq = NEXT_SUBMIT_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let queue_clock = host.queue_clock(queue).map_or(0, |(ticks, _)| ticks);
        let wait_mask = QUEUE_WAIT_BITS[queue].swap(0, Ordering::Relaxed);
        Self {
            seq,
            queue_clock,
            wait_mask,
        }
    }
}

/// Cross-thread handoff slot populated on the async submit thread and consumed on landing.
pub(crate) struct AsyncSubmitSlot {
    submit_id: AtomicU64,
    queue_clock: AtomicU64,
    wait_mask: AtomicU8,
}
pub(crate) use AsyncSubmitSlot as SendingSlot;

impl AsyncSubmitSlot {
    pub(crate) const fn new() -> Self {
        Self {
            submit_id: AtomicU64::new(0),
            queue_clock: AtomicU64::new(0),
            wait_mask: AtomicU8::new(0),
        }
    }

    pub(crate) fn record(&self, host: &gpu_host::Host, queue: usize) {
        if !card_times_enabled() {
            return;
        }
        if self.submit_id.load(Ordering::Relaxed) == 0 {
            let stamp = SubmitStamp::capture(host, queue);
            self.queue_clock.store(stamp.queue_clock, Ordering::Relaxed);
            self.wait_mask.store(stamp.wait_mask, Ordering::Relaxed);
            self.submit_id.store(stamp.seq, Ordering::Release);
        } else {
            QUEUE_WAIT_BITS[queue].store(0, Ordering::Relaxed);
        }
    }

    pub(crate) fn load(&self) -> SubmitStamp {
        let id = self.submit_id.load(Ordering::Acquire);
        if id == 0u64 {
            return SubmitStamp::BLANK;
        }
        SubmitStamp {
            seq: id,
            queue_clock: self.queue_clock.load(Ordering::Relaxed),
            wait_mask: self.wait_mask.load(Ordering::Relaxed),
        }
    }
}

/// Timestamp record for a single layer-internal command list (upload, prelude, present, etc.).
pub(crate) struct LayerRecord {
    raw_list: usize,
    zones: ListZones,
    queue_idx: usize,
    sent_ahead: bool,
    coalesced_pre: bool,
    run_order: Option<usize>,
    own_stamp: SubmitStamp,
}
pub(crate) use LayerRecord as Layer;

fn spare_layer_pool() -> &'static Mutex<Vec<LayerRecord>> {
    static POOL: OnceLock<Mutex<Vec<LayerRecord>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

/// Opens a timestamped zone on a layer-internal command list.
pub(crate) fn layer(cmd: &d3d12::ID3D12GraphicsCommandList, ahead: bool, label: &'static str) {
    begin_layer(cmd, ahead, false, label);
}

/// Opens a timestamped zone for a pre-submission layer list coalesced into `ExecuteCommandLists`.
pub(crate) fn layer_coalesced_ahead(cmd: &d3d12::ID3D12GraphicsCommandList, label: &'static str) {
    begin_layer(cmd, false, true, label);
}

fn begin_layer(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    after_send: bool,
    pre: bool,
    zone: &'static str,
) {
    if !profiling_active()
        || !(card_times_enabled()
            || pegasus_tracy::connected()
            || crate::diag_snapshot::is_recording())
    {
        return;
    }
    let recycled = spare_layer_pool()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .pop();
    let mut rec = if let Some(reuse) = recycled {
        reuse
    } else {
        let Some(queries) = allocate_query_ring(3) else {
            return;
        };
        let zones = ListZones::default();
        zones.lock_state().queries = Some(queries);
        LayerRecord {
            raw_list: 0,
            zones,
            queue_idx: 0,
            sent_ahead: false,
            coalesced_pre: false,
            run_order: None,
            own_stamp: SubmitStamp::BLANK,
        }
    };

    rec.zones.reset();
    rec.raw_list = cmd.as_raw() as usize;
    rec.queue_idx = crate::queues::MAIN;
    rec.sent_ahead = after_send;
    rec.coalesced_pre = pre;
    rec.run_order = pre.then_some(0);
    rec.own_stamp = SubmitStamp::BLANK;

    record_mark_on(
        cmd,
        &rec.zones,
        zone.as_ptr() as u64 | 1,
        None,
        Cow::Borrowed(zone),
    );
    PENDING_LAYERS.with(|cell| cell.borrow_mut().push(rec));
}

/// Closes and resolves the timestamp zone of a layer-internal command list.
pub(crate) fn layer_close(cmd: &d3d12::ID3D12GraphicsCommandList) {
    if !profiling_active() && PENDING_LAYERS.with(|cell| cell.borrow().is_empty()) {
        return;
    }
    let key = cmd.as_raw() as usize;
    PENDING_LAYERS.with(|cell| {
        let mut list = cell.borrow_mut();
        if let Some(rec) = list
            .iter_mut()
            .rev()
            .find(|r| r.raw_list == key && r.zones.lock_state().resolved_count == 0)
        {
            resolve_on(cmd, &rec.zones);
            if rec.sent_ahead
                && card_times_enabled()
                && let Some(host) = crate::host::host()
            {
                rec.own_stamp = SubmitStamp::capture(host, crate::queues::MAIN);
            }
        }
    });
}

/// Records a fence wait (`WAIT_*`) queued onto `queue` ahead of the next submission.
pub(crate) fn behind(queue: usize, wait_bit: u8) {
    if card_times_enabled() {
        QUEUE_WAIT_BITS[queue].fetch_or(wait_bit, Ordering::Relaxed);
    }
}

fn describe_wait_bits(bits: u8) -> &'static str {
    match bits {
        0 => "with no queue wait ahead of it",
        WAIT_COPY => "held by a queue wait on the copy queue",
        WAIT_OTHER => "held by a queue wait on the other queue",
        WAIT_FETCH => "held by a queue wait on the relay's fetch",
        _ => "held by queue waits of more than one kind",
    }
}

/// Captures the submission timestamp for the current thread's upcoming `ExecuteCommandLists`.
pub(crate) fn sending(host: &gpu_host::Host, queue: usize) {
    if !card_times_enabled() {
        return;
    }
    if SUBMIT_META.get().seq == 0 {
        SUBMIT_META.set(SubmitStamp::capture(host, queue));
    } else {
        QUEUE_WAIT_BITS[queue].store(0, Ordering::Relaxed);
    }
}

/// Consumes and returns the current thread's submission timestamp metadata.
pub(crate) fn sent_at() -> SubmitStamp {
    SUBMIT_META.replace(SubmitStamp::BLANK)
}

/// Assigns unplaced layer lists on this thread to run immediately before title list `run_idx`.
pub(crate) fn layers_before(run_idx: usize, queue: usize) {
    if !profiling_active() && PENDING_LAYERS.with(|cell| cell.borrow().is_empty()) {
        return;
    }
    PENDING_LAYERS.with(|cell| {
        for rec in cell.borrow_mut().iter_mut() {
            if !rec.sent_ahead && rec.run_order.is_none() {
                rec.run_order = Some(run_idx);
                rec.queue_idx = queue;
            }
        }
    });
}

/// Extracts all layer lists recorded for a submission, ordered by execution sequence.
pub(crate) fn layers_sent(run_count: usize, queue: usize) -> Vec<LayerRecord> {
    if !profiling_active() && PENDING_LAYERS.with(|cell| cell.borrow().is_empty()) {
        return Vec::new();
    }
    layers_before(run_count, queue);
    let mut out = PENDING_LAYERS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    out.sort_by_key(|r| (r.run_order.unwrap_or(0), !r.sent_ahead, !r.coalesced_pre));
    out
}

/// Returns layer lists recorded for a synchronously waited submission straight to the recycle pool.
pub(crate) use discard_pending_layers as layers_unread;

pub(crate) fn discard_pending_layers() {
    if !profiling_active() && PENDING_LAYERS.with(|cell| cell.borrow().is_empty()) {
        return;
    }
    let _ = SUBMIT_META.replace(SubmitStamp::BLANK);
    let dropped = PENDING_LAYERS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    spare_layer_pool()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .extend(dropped);
}

/// Consumes landed layer lists scheduled at or before `run_idx` and recycles their query rings.
pub(crate) fn layers_landed(
    layers: &mut Vec<LayerRecord>,
    run_idx: usize,
    flight_stamp: SubmitStamp,
) {
    if layers.len() == 0 {
        return;
    }
    let ready = layers
        .iter()
        .take_while(|r| r.run_order.unwrap_or(0) <= run_idx)
        .count();
    let drained: Vec<LayerRecord> = layers.drain(..ready).collect();
    for rec in &drained {
        let stamp = if rec.sent_ahead {
            rec.own_stamp
        } else {
            flight_stamp
        };
        consume_landed_zones(rec.queue_idx, &rec.zones, stamp);
    }
    spare_layer_pool()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .extend(drained);
}

struct TracyQueueRow {
    tracy_row: pegasus_tracy::CardRow,
    last_sync: Mutex<Instant>,
}

fn tracy_row_for(queue: usize) -> Option<&'static pegasus_tracy::CardRow> {
    static ROWS: [OnceLock<Option<TracyQueueRow>>; 2] = [const { OnceLock::new() }; 2];
    let host = crate::host::host()?;
    let entry = ROWS[queue]
        .get_or_init(|| {
            let created = host.queue_clock(queue).and_then(|(ticks, hz)| {
                let row_name = if queue == 0 {
                    "card: graphics queue"
                } else {
                    "card: compute queue"
                };
                pegasus_tracy::CardRow::new(row_name, ticks as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if created.is_none() {
                tracing::warn!(
                    queue,
                    "cardzones: failed to calibrate Tracy GPU clock for queue"
                );
            }
            created.map(|tracy_row| TracyQueueRow {
                tracy_row,
                last_sync: Mutex::new(Instant::now()),
            })
        })
        .as_ref()?;

    let mut sync_at = entry.last_sync.lock().unwrap_or_else(|p| p.into_inner());
    if sync_at.elapsed().as_secs() >= 1
        && let Some((ticks, _)) = host.queue_clock(queue)
    {
        entry.tracy_row.sync(ticks as i64);
        *sync_at = Instant::now();
    }
    Some(&entry.tracy_row)
}

/// Captures a timestamp metadata stamp directly from `queue` (for dedicated
/// host-side async-compute queues outside `Host::queues`).
pub(crate) fn stamp_for_queue(queue: &d3d12::ID3D12CommandQueue) -> SubmitStamp {
    if !card_times_enabled() {
        return SubmitStamp::BLANK;
    }
    let seq = NEXT_SUBMIT_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let mut gpu_ticks = 0u64;
    let mut cpu_ticks = 0u64;
    // SAFETY: valid D3D12 command queue; out pointers are stack locals.
    let queue_clock =
        if unsafe { queue.GetClockCalibration(&mut gpu_ticks, &mut cpu_ticks) }.is_ok() {
            gpu_ticks
        } else {
            0
        };
    SubmitStamp {
        seq,
        queue_clock,
        wait_mask: 0,
    }
}

/// Processes resolved GPU timestamps from a completed host-side async-compute
/// command list into the compute queue's `PEGASUS_CARD_TIMES` / Tracy telemetry.
pub(crate) fn land_compute_zones(zones: &ListZones, stamp: SubmitStamp) {
    if !profiling_active() && !zones.has_marks() {
        return;
    }
    consume_landed_zones(crate::queues::COMPUTE, zones, stamp);
}

/// Processes resolved GPU timestamps for `list` after its flight completes on `queue`.
pub(crate) fn landed(queue: usize, list: &gpu_host::HostList, stamp: SubmitStamp) {
    crate::diag_snapshot::targets::mark_list_landed(list.id());
    if !profiling_active() && !list.card_zones.has_marks() {
        return;
    }
    consume_landed_zones(queue, &list.card_zones, stamp);
}

#[derive(Default, Clone, Copy)]
struct TickStat {
    spans: u64,
    total_ticks: u64,
    peak: u64,
}

impl TickStat {
    fn accumulate(&mut self, delta: u64) {
        if delta > 0 {
            self.spans += 1;
            self.total_ticks += delta;
            self.peak = self.peak.max(delta);
        }
    }
}

struct LandedInterval {
    begin_tick: u64,
    end_tick: u64,
    submit_meta: SubmitStamp,
    tail_label: Cow<'static, str>,
}

struct QueueTelemetry {
    zone_totals: HashMap<String, TickStat>,
    resolve_overhead: TickStat,
    spans_buf: Vec<LandedInterval>,
    high_water_tick: u64,
    high_water_label: Cow<'static, str>,
    high_water_seq: u64,
}

impl QueueTelemetry {
    fn new() -> Self {
        Self {
            zone_totals: HashMap::new(),
            resolve_overhead: TickStat::default(),
            spans_buf: Vec::new(),
            high_water_tick: 0,
            high_water_label: Cow::Borrowed(""),
            high_water_seq: 0,
        }
    }
}

fn queue_telemetry(queue: usize) -> &'static Mutex<QueueTelemetry> {
    static TELEM: [OnceLock<Mutex<QueueTelemetry>>; 2] = [const { OnceLock::new() }; 2];
    TELEM[queue].get_or_init(|| Mutex::new(QueueTelemetry::new()))
}

fn consume_landed_zones(queue: usize, zones: &ListZones, stamp: SubmitStamp) {
    let mut st = zones.lock_state();
    let Some(q) = st
        .queries
        .as_ref()
        .filter(|_| st.resolved_count == st.entries.len() + 1)
    else {
        return;
    };
    let sample_len = st.resolved_count + usize::from(st.measured_resolve);
    // SAFETY: flight has completed so D3D12 wrote all `sample_len` u64 timestamps into `q.mapped_u64`.
    let ticks = unsafe { std::slice::from_raw_parts(q.mapped_u64, sample_len) };

    if st.forensic_recorded {
        st.forensic_recorded = false;
        let freq = crate::host::host()
            .and_then(|h| h.queue_clock(queue))
            .map(|(_, hz)| hz)
            .filter(|&hz| hz > 0);
        let q_name = if queue == crate::queues::MAIN {
            "graphics"
        } else {
            "compute"
        };
        let mut forensic_metas = std::mem::take(&mut st.forensic_meta);
        if forensic_metas.len() < st.entries.len() {
            forensic_metas.resize_with(st.entries.len(), || None);
        }
        let mut batch = Vec::with_capacity(st.entries.len());
        for (idx, mark) in st.entries.iter().enumerate() {
            let delta = ticks[idx + 1].saturating_sub(ticks[idx]);
            let gpu_ms = freq.map_or(0.0, |hz| (delta as f64) * 1000.0 / (hz as f64));
            let mut meta = forensic_metas[idx].take().unwrap_or_default();
            if meta.kind == crate::diag_snapshot::passes::PassKind::Other {
                if mark.label.as_ref() == LIST_OPEN_ZONE {
                    meta.kind = crate::diag_snapshot::passes::PassKind::ListOpen;
                } else if mark.label.starts_with("layer:") {
                    meta.kind = crate::diag_snapshot::passes::PassKind::Layer;
                }
            }
            batch.push(crate::diag_snapshot::passes::LandedPass {
                queue: q_name,
                outer_scope: mark.outer_scope,
                label: mark.label.as_ref().to_owned(),
                gpu_ms,
                begin_tick: ticks[idx],
                end_tick: ticks[idx + 1],
                meta,
            });
        }
        crate::diag_snapshot::passes::push_landed(batch);
    }

    if card_times_enabled() {
        let mut tel = queue_telemetry(queue)
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for (idx, mark) in st.entries.iter().enumerate() {
            let delta = ticks[idx + 1].saturating_sub(ticks[idx]);
            if let Some(stat) = tel.zone_totals.get_mut(mark.label.as_ref()) {
                stat.spans += 1;
                stat.total_ticks += delta;
                stat.peak = stat.peak.max(delta);
            } else {
                let mut stat = TickStat::default();
                stat.spans = 1;
                stat.total_ticks = delta;
                stat.peak = delta;
                tel.zone_totals.insert(mark.label.as_ref().to_owned(), stat);
            }
        }
        let mut list_end = ticks[st.resolved_count - 1];
        if st.measured_resolve {
            let rb_delta = ticks[st.resolved_count].saturating_sub(list_end);
            tel.resolve_overhead.accumulate(rb_delta);
            list_end = list_end.max(ticks[st.resolved_count]);
        }
        if let Some(last_mark) = st.entries.last() {
            tel.spans_buf.push(LandedInterval {
                begin_tick: ticks[0],
                end_tick: list_end,
                submit_meta: stamp,
                tail_label: last_mark.label.clone(),
            });
        }
    }

    let tracy_ready = pegasus_tracy::ON && pegasus_tracy::connected();
    if !tracy_ready {
        return;
    }
    let Some(row) = tracy_row_for(queue) else {
        return;
    };

    let same_scope = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut idx = 0usize;
    while idx < st.entries.len() {
        let scope = st.entries[idx].outer_scope;
        let group_end = (idx + 1..st.entries.len())
            .find(|&j| !same_scope(st.entries[j].outer_scope, scope))
            .unwrap_or(st.entries.len());
        if let Some(scope_name) = scope {
            row.begin(scope_name, ticks[idx] as i64);
        }
        for k in idx..group_end {
            row.begin(&st.entries[k].label, ticks[k] as i64);
            row.end(ticks[k + 1] as i64);
        }
        if let Some(_) = scope {
            row.end(ticks[group_end] as i64);
        }
        idx = group_end;
    }
}

#[derive(Default)]
struct GapSummary {
    total: TickStat,
    intra_submit: TickStat,
    before_submit: TickStat,
    after_submit: TickStat,
    by_wait_mask: [TickStat; 8],
    late_by_wait: [TickStat; 8],
    lead_by_wait: [TickStat; 8],
    unmeasured: TickStat,
    following_zone: HashMap<String, TickStat>,
}

fn analyze_gaps(tel: &mut QueueTelemetry, late_ticks: u64) -> GapSummary {
    let mut sorted = std::mem::take(&mut tel.spans_buf);
    sorted.sort_unstable_by_key(|iv| iv.begin_tick);
    let mut summary = GapSummary::default();

    for iv in sorted {
        if tel.high_water_tick != 0 && iv.begin_tick > tel.high_water_tick {
            let gap = iv.begin_tick - tel.high_water_tick;
            summary.total.accumulate(gap);

            let queued_gap = if iv.submit_meta.seq != 0 && iv.submit_meta.seq == tel.high_water_seq
            {
                summary.intra_submit.accumulate(gap);
                gap
            } else if iv.submit_meta.queue_clock == 0 {
                summary.unmeasured.accumulate(gap);
                0
            } else {
                let split = iv
                    .submit_meta
                    .queue_clock
                    .clamp(tel.high_water_tick, iv.begin_tick);
                let idle_part = split - tel.high_water_tick;
                let wait_part = iv.begin_tick - split;
                summary.before_submit.accumulate(idle_part);
                summary.after_submit.accumulate(wait_part);

                let bucket = usize::from(iv.submit_meta.wait_mask & 7);
                summary.by_wait_mask[bucket].accumulate(wait_part);
                let lead = tel
                    .high_water_tick
                    .saturating_sub(iv.submit_meta.queue_clock);
                summary.lead_by_wait[bucket].accumulate(lead);
                if lead < late_ticks {
                    summary.late_by_wait[bucket].accumulate(wait_part);
                }
                wait_part
            };

            if queued_gap > 0 {
                if let Some(entry) = summary
                    .following_zone
                    .get_mut(tel.high_water_label.as_ref())
                {
                    entry.accumulate(queued_gap);
                } else {
                    let mut st = TickStat::default();
                    st.accumulate(queued_gap);
                    summary
                        .following_zone
                        .insert(tel.high_water_label.as_ref().to_owned(), st);
                }
            }
        }

        if iv.end_tick >= tel.high_water_tick {
            tel.high_water_tick = iv.end_tick;
            tel.high_water_label = iv.tail_label;
            tel.high_water_seq = iv.submit_meta.seq;
        }
    }
    summary
}

/// Logs the `PEGASUS_CARD_TIMES` breakdown across graphics and compute queues.
pub(crate) use emit_card_times_report as report;

pub(crate) fn emit_card_times_report() {
    if !card_times_enabled() {
        return;
    }
    let denom = PRESENTED_FRAMES.swap(0, Ordering::Relaxed).max(1) as f64;
    let mut ranked_zones: Vec<(f64, f64, f64, String)> = Vec::new();
    let mut queue_totals = [(0.0f64, 0usize); 2];
    let mut pixel_stage_ms: HashMap<String, f64> = HashMap::new();
    let mut wait_breakdowns: Vec<String> = Vec::new();

    for q_idx in [0usize, 1usize] {
        let freq = crate::host::host()
            .and_then(|h| h.queue_clock(q_idx))
            .map(|(_, hz)| hz)
            .filter(|&hz| hz > 0);
        let late_ticks = freq.map_or(0, |hz| hz * LATE_SUBMIT_MS / 1000);

        let (zone_map, gaps) = {
            let mut tel = queue_telemetry(q_idx)
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let gaps = analyze_gaps(&mut tel, late_ticks);
            (std::mem::take(&mut tel.zone_totals), gaps)
        };

        // Without sums or a clock the queue is left out, and its read-back
        // times carry over to the next report.
        if zone_map.is_empty() {
            continue;
        }
        let Some(hz) = freq else { continue };
        let resolve_stat = std::mem::take(
            &mut queue_telemetry(q_idx)
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .resolve_overhead,
        );
        let ticks_to_ms = |ticks: u64| (ticks as f64) * 1000.0 / (hz as f64);
        let q_suffix = if q_idx == 0 { "" } else { " (compute queue)" };

        let q_ms: f64 = zone_map
            .values()
            .map(|s| ticks_to_ms(s.total_ticks))
            .sum::<f64>()
            / denom;
        queue_totals[q_idx] = (q_ms, zone_map.len());

        for (label, stat) in &zone_map {
            if let Some(stages) = label.strip_prefix(DRAW_PREFIX) {
                let tail_stage = stages.rsplit(" + ").next().unwrap_or(stages);
                *pixel_stage_ms.entry(tail_stage.to_owned()).or_default() +=
                    ticks_to_ms(stat.total_ticks) / denom;
            }
        }

        for (label, stat) in zone_map {
            ranked_zones.push((
                ticks_to_ms(stat.total_ticks) / denom,
                stat.spans as f64 / denom,
                ticks_to_ms(stat.peak),
                format!("{label}{q_suffix}"),
            ));
        }

        let mut push_gap = |stat: TickStat, label: String| {
            if stat.spans > 0 {
                ranked_zones.push((
                    ticks_to_ms(stat.total_ticks) / denom,
                    stat.spans as f64 / denom,
                    ticks_to_ms(stat.peak),
                    label,
                ));
            }
        };

        push_gap(gaps.total, format!("{GAP_TAG}{q_suffix}"));
        push_gap(
            gaps.intra_submit,
            format!("{GAP_TAG}: lists of one submission{q_suffix}"),
        );
        push_gap(
            gaps.before_submit,
            format!("{GAP_TAG}: a submission not yet sent{q_suffix}"),
        );
        push_gap(
            gaps.after_submit,
            format!("{GAP_TAG}: a submission sent and not begun{q_suffix}"),
        );

        for (mask, stat) in gaps.by_wait_mask.into_iter().enumerate() {
            if stat.spans > 0 {
                let late = gaps.late_by_wait[mask];
                let lead = gaps.lead_by_wait[mask];
                wait_breakdowns.push(format!(
                    "{}{q_suffix} {:.3} ms in {:.1} stretches, {:.3} ms of them in {:.1} behind a submission \
                     sent less than {LATE_SUBMIT_MS} ms before the list ahead of it ended, or later; {:.1} were \
                     sent earlier than that, by {:.2} ms on average and {:.2} at most",
                    describe_wait_bits(mask as u8),
                    ticks_to_ms(stat.total_ticks) / denom,
                    stat.spans as f64 / denom,
                    ticks_to_ms(late.total_ticks) / denom,
                    late.spans as f64 / denom,
                    lead.spans as f64 / denom,
                    ticks_to_ms(lead.total_ticks) / lead.spans.max(1) as f64,
                    ticks_to_ms(lead.peak),
                ));
            }
            push_gap(
                stat,
                format!(
                    "{GAP_TAG}: a submission sent and not begun, {}{q_suffix}",
                    describe_wait_bits(mask as u8)
                ),
            );
        }

        push_gap(
            gaps.unmeasured,
            format!("{GAP_TAG}: when a submission was sent not read{q_suffix}"),
        );

        let scaled_rb = TickStat {
            spans: resolve_stat.spans.saturating_mul(READBACK_SAMPLE_STRIDE),
            total_ticks: resolve_stat
                .total_ticks
                .saturating_mul(READBACK_SAMPLE_STRIDE),
            peak: resolve_stat.peak,
        };
        push_gap(
            scaled_rb,
            format!(
                "{GAP_TAG}: the lists' read-backs of their timestamps, by one in {READBACK_SAMPLE_STRIDE} measured{q_suffix}"
            ),
        );

        if q_idx == crate::queues::MAIN {
            let mut after_list: Vec<(String, TickStat)> = gaps.following_zone.into_iter().collect();
            after_list.sort_by_key(|(_, st)| Reverse(st.total_ticks));
            for (prev_label, st) in after_list.into_iter().take(3) {
                push_gap(
                    st,
                    format!("{GAP_TAG}: a list the queue had and not begun, after {prev_label}"),
                );
            }
        }
    }

    ranked_zones.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top_zones: Vec<String> = ranked_zones
        .iter()
        .take(40)
        // "<name> <ms> (<stretches>, <longest ms>)": bench_parse.py reads each part so.
        .map(|(ms, cnt, peak, lbl)| format!("{lbl} {ms:.3} ({cnt:.1}, {peak:.3})"))
        .collect();

    let mut ranked_stages: Vec<(String, f64)> = pixel_stage_ms.into_iter().collect();
    ranked_stages.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_stages: Vec<String> = ranked_stages
        .iter()
        .take(30)
        .map(|(lbl, ms)| format!("{lbl} {ms:.3}"))
        .collect();

    let marks_lost = OVERFLOW_MARKS.swap(0, Ordering::Relaxed) as f64 / denom;
    tracing::info!(
        "{}",
        card_time_text(
            denom,
            queue_totals,
            marks_lost,
            &top_zones,
            ranked_stages.len(),
            &top_stages
        )
    );

    crate::framewaits::report(denom);
    crate::host::report_present_breakdown(denom);
    crate::tablefill::report(denom);
    crate::descriptor::stage::carry_ways::report(denom);

    if !wait_breakdowns.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (PEGASUS_CARD_TIMES), per frame over {denom:.0} \
             frames, by the waits put on their queue ahead of them: {}",
            wait_breakdowns.join("; ")
        );
    }
}

/// The card's time line. Parsed by `tools/bench_gate/bench_parse.py`: the
/// fixed words around the queue sums, "the heaviest as ms a frame ...: " and
/// "; the draws of all pipelines" must stay, and each heaviest part reads
/// "<name> <ms> (<stretches>, <longest ms>)".
fn card_time_text(
    denom: f64,
    queue_totals: [(f64, usize); 2],
    marks_lost: f64,
    heaviest: &[String],
    stage_count: usize,
    stages: &[String],
) -> String {
    let [(graphics_ms, graphics_kinds), (compute_ms, compute_kinds)] = queue_totals;
    let (heavy_text, stage_text) = (heaviest.join("; "), stages.join("; "));
    format!(
        "the card's time by what ran (PEGASUS_CARD_TIMES), per frame over {denom:.0} frames: graphics queue \
         {graphics_ms:.2} ms in {graphics_kinds} kinds, compute queue {compute_ms:.2} ms in {compute_kinds} kinds, \
         {marks_lost:.1} marks not taken (list full); the heaviest as ms a frame (stretches a frame, the longest \
         stretch in ms): {heavy_text}; the draws of all pipelines by the program of their last stage (the pixel program \
         where there is one), the heaviest thirty of {stage_count} as ms a frame: {stage_text}",
    )
}

/// Builds and caches the GPU timing label for a host pipeline.
pub(crate) fn pipeline(pso: &HostPipeline) -> Cow<'static, str> {
    let cached: &'static str = pso.zone_name.get_or_init(|| {
        let parts: Vec<Cow<'static, str>> = pso
            .stages
            .iter()
            .map(|st| program(st.shader.stage, &st.shader.hash))
            .collect();
        let joined = parts.join(" + ");
        let label = match (pso.compute, joined.is_empty()) {
            (true, true) => String::from("dispatches"),
            (true, false) => joined,
            (false, true) => String::from("draws"),
            (false, false) => format!("{DRAW_PREFIX}{joined}"),
        };
        Box::leak(label.into_boxed_str())
    });
    Cow::Borrowed(cached)
}

fn shader_symbol_table() -> &'static HashMap<String, String> {
    static SYMBOL_TABLE: OnceLock<HashMap<String, String>> = OnceLock::new();
    SYMBOL_TABLE.get_or_init(|| {
        let mut map = HashMap::new();
        if let Some(path) = pegasus_core::env::var_os("PEGASUS_SHADER_NAMES")
            && let Ok(contents) = std::fs::read_to_string(path)
        {
            for line in contents.lines() {
                // The second column is the name; more columns may follow.
                let mut fields = line.split('\t');
                if let (Some(h), Some(friendly)) = (fields.next(), fields.next())
                    && !friendly.is_empty()
                {
                    map.insert(h.to_owned(), friendly.to_owned());
                }
            }
        }
        map
    })
}

/// Looks up a user-supplied friendly shader name from `PEGASUS_SHADER_NAMES`, if configured.
pub(crate) fn external_shader_name(shader_hash: &str) -> Option<String> {
    shader_symbol_table().get(shader_hash).cloned()
}

/// Resolves a shader `(stage, hash)` to its friendly name from `PEGASUS_SHADER_NAMES`, if provided.
pub(crate) fn program(shader_stage: &str, shader_hash: &str) -> Cow<'static, str> {
    let table = shader_symbol_table();
    match table.get(shader_hash) {
        Some(friendly) if card_times_enabled() => {
            Cow::Owned(format!("{friendly} [{shader_stage} {shader_hash}]"))
        }
        Some(friendly) => Cow::Owned(friendly.clone()),
        None => Cow::Owned(format!("{shader_stage} {shader_hash}")),
    }
}

#[cfg(test)]
mod report_text_tests {
    use super::card_time_text;

    #[test]
    fn card_time_line_keeps_the_bench_wording() {
        let heaviest = [
            "draws: vertex 01 + pixel 02 1.250 (3.0, 0.700)".to_owned(),
            "between lists: lists of one submission 0.400 (12.0, 0.100)".to_owned(),
        ];
        let line = card_time_text(
            2.0,
            [(5.5, 40), (1.25, 7)],
            0.0,
            &heaviest,
            1,
            &["pixel 02 1.250".to_owned()],
        );
        println!("BENCHLINE:INFO {line}");
        assert!(line.contains(
            "graphics queue 5.50 ms in 40 kinds, compute queue 1.25 ms in 7 kinds, 0.0 marks not taken"
        ));
        assert!(line.contains("(stretches a frame, the longest stretch in ms): draws: vertex 01"));
        assert!(line.contains("0.100); the draws of all pipelines"));
    }
}
