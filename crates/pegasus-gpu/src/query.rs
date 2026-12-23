//! Emulated D3D12.X query heaps and host-GPU occlusion query segmentation.
//!
//! Each title query heap allocates an [`AnswerCells`] table storing one atomic
//! result word per query slot (plus a pending-flag word in diagnostic builds).
//! Because Vulkan / host D3D12 permits at most one active occlusion query per
//! command list at a time whereas the console title nests occlusion queries,
//! [`ListQueryState`] splits host queries into non-overlapping segments at
//! every title `BeginQuery` / `EndQuery` transition and accumulates every
//! closed segment's readback sample count into all title queries open during
//! that segment via deferred host-list landing writes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::host::HostList;
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUERY_HEAP, Table, This, guid};
use crate::queue::Written;

/// `ID3D12QueryHeap` GUID (`0d9658ae-ed45-469e-a61d-970ec583cab4`) followed by
/// inherited `ID3D12Pageable` interface IIDs.
const HEAP_INTERFACES: [Iid; 4] = [
    guid(
        0x0d96_58ae,
        0xed45,
        0x469e,
        [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
    ),
    crate::resource::PAGEABLE_IIDS[0],
    crate::resource::PAGEABLE_IIDS[1],
    crate::resource::PAGEABLE_IIDS[2],
];

/// Standard D3D12 query type discriminants used by the title.
pub(crate) const OCCLUSION: u32 = D3D12_QUERY_TYPE_OCCLUSION.0 as u32;
pub(crate) const BINARY_OCCLUSION: u32 = D3D12_QUERY_TYPE_BINARY_OCCLUSION.0 as u32;
pub(crate) const TIMESTAMP: u32 = D3D12_QUERY_TYPE_TIMESTAMP.0 as u32;
pub(crate) const PIPELINE_STATISTICS: u32 = D3D12_QUERY_TYPE_PIPELINE_STATISTICS.0 as u32;

const HEAP_TYPE_OCCLUSION: u32 = 0;

/// Fallback visible-sample count written when an occlusion query cannot be
/// measured on the host (passes conservative visibility tests).
pub(crate) const UNCOUNTED: u64 = 1 << 20;

const SLOTS_PER_POOL: u32 = 512;
const MAX_NESTED_QUERIES: usize = 64;

/// Console `D3D12_QUERY_HEAP_DESC` ABI structure.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    heap_type: u32,
    count: u32,
    node_mask: u32,
}

/// Shared per-heap atomic answer cells: `[sample_count, diag_pending_flag]`.
pub(crate) struct AnswerCells {
    slots: Box<[[AtomicU64; 2]]>,
}

impl AnswerCells {
    fn alloc(count: u32) -> Arc<Self> {
        let slots: Box<[[AtomicU64; 2]]> = (0..count)
            .map(|_| [AtomicU64::new(UNCOUNTED), AtomicU64::new(0)])
            .collect();
        Arc::new(Self { slots })
    }

    #[inline]
    fn value_addr(&self, query_idx: u32) -> usize {
        self.slots[query_idx as usize].as_ptr() as usize
    }

    #[cfg(feature = "diagnostics")]
    #[inline]
    fn pending_flag(&self, query_idx: u32) -> &AtomicU64 {
        &self.slots[query_idx as usize][1]
    }
}

/// Emulated `ID3D12QueryHeap` COM container (`Object` at offset `0`).
#[repr(C)]
struct ConsoleQueryHeap {
    header: Object,
    desc: Desc,
    answers: Arc<AnswerCells>,
}

fn as_query_heap<'a>(ptr: This) -> Option<&'a ConsoleQueryHeap> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Valid COM pointer whose vtable identifies emulated `ConsoleQueryHeap`.
    let vtbl = unsafe { (*ptr).table() };
    if !std::ptr::eq(vtbl, QUERY_HEAP_VTABLE.0.as_ptr()) {
        return None;
    }
    // SAFETY: Vtable check confirmed `ptr` points to a `ConsoleQueryHeap`.
    Some(unsafe { &*ptr.cast::<ConsoleQueryHeap>() })
}

fn validate_occlusion_slot<'a>(ptr: This, index: u32) -> Option<&'a ConsoleQueryHeap> {
    let heap = as_query_heap(ptr)?;
    if heap.desc.heap_type != HEAP_TYPE_OCCLUSION {
        return None;
    }
    if index >= heap.desc.count {
        bump_metric(Metric::OutOfHeap, 1);
        return None;
    }
    Some(heap)
}

/// `ID3D12Device::CreateQueryHeap`.
pub(crate) extern "system" fn create(
    _dev: This,
    desc_ptr: *const Desc,
    riid: *const Iid,
    pp_out: *mut This,
) -> HRESULT {
    if desc_ptr.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null pointer to console `D3D12_QUERY_HEAP_DESC`.
    let desc = unsafe { *desc_ptr };
    tracing::debug!(?desc, "query heap: made");
    let boxed = Box::new(ConsoleQueryHeap {
        header: Object::new(&QUERY_HEAP_VTABLE),
        desc,
        answers: AnswerCells::alloc(desc.count),
    });
    object::hand_out(QUERY_HEAP, boxed, riid, &HEAP_INTERFACES, pp_out)
}

extern "system" fn com_query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let matched = object::is(iid, &HEAP_INTERFACES).then_some(this);
    object::answer(QUERY_HEAP, iid, matched, out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<ConsoleQueryHeap>(this)
}

const fn build_query_heap_vtable() -> Table<24> {
    let mut slots = object::d3d12_object(object::missing_table::<QUERY_HEAP, 24>());
    slots[0] = com_query_interface as *const ();
    slots[2] = release as *const ();
    slots[7] = object::parent_device as *const (); // 0x38 GetDevice
    Table(slots)
}

static QUERY_HEAP_VTABLE: Table<24> = build_query_heap_vtable();

/// Resolves an occlusion `ResolveQueryData` range into the owning [`AnswerCells`]
/// handle and per-query atomic cell addresses lying within the heap bounds.
pub(crate) fn resolved(
    heap_ptr: This,
    query_type: u32,
    first: u32,
    count: u32,
) -> Option<(Arc<AnswerCells>, Vec<usize>)> {
    let bucket = query_type_slot(query_type);
    bump_metric(Metric::ResolveBase(bucket), 1);
    bump_metric(Metric::ResolvedCountBase(bucket), u64::from(count));

    if query_type != OCCLUSION {
        return None;
    }
    let heap = as_query_heap(heap_ptr)?;
    if heap.desc.heap_type != HEAP_TYPE_OCCLUSION {
        return None;
    }
    let end = first.saturating_add(count);
    let clamped_end = end.min(heap.desc.count);
    let clipped = end.saturating_sub(clamped_end.max(first));
    bump_metric(Metric::ResolvedOutOfHeap, u64::from(clipped));

    let addrs = (first..clamped_end)
        .map(|idx| heap.answers.value_addr(idx))
        .collect();
    Some((Arc::clone(&heap.answers), addrs))
}

/// Reads an answer cell during resolving-list landing (`Written::QueryAnswer`).
pub(crate) fn landed(cell_addr: usize) -> u64 {
    // SAFETY: `cell_addr` points into an `AnswerCells` kept alive by the resolving list.
    let samples = unsafe { &*(cell_addr as *const AtomicU64) }.load(Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: Second `AtomicU64` word of the same cell pair.
        let pending = unsafe { &*((cell_addr + 8) as *const AtomicU64) }.load(Ordering::Relaxed);
        if pending != 0 {
            bump_metric(Metric::LandedEarly, 1);
        }
        let size_bin = match samples {
            0 => 0,
            1..=16 => 1,
            17..=1023 => 2,
            _ => 3,
        };
        bump_metric(Metric::SizeBin(size_bin), 1);
    }
    samples
}

/// Per-`HostList` occlusion query tracker.
#[derive(Default)]
pub(crate) struct ListQueryState {
    inner: Mutex<ListTracker>,
    open_flag: AtomicBool,
    touched_flag: AtomicBool,
}

impl ListQueryState {
    #[inline]
    pub(crate) fn any_open(&self) -> bool {
        self.open_flag.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn needs_close(&self) -> bool {
        self.any_open() || self.touched_flag.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn touch_for_test(&self) {
        self.touched_flag.store(true, Ordering::Relaxed);
    }

    /// Pins `answers` alive until this host command list is reset.
    pub(crate) fn hold(&self, answers: Arc<AnswerCells>) {
        self.lock_inner().retain_answers(&answers);
    }

    fn lock_inner(&self) -> MutexGuard<'_, ListTracker> {
        self.inner.lock().unwrap_or_else(|err| err.into_inner())
    }
}

struct QueryPool {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    mapped_words: *const u64,
}

// SAFETY: D3D12 interfaces are free-threaded; readback mapping is read only after GPU completion.
unsafe impl Send for QueryPool {}

/// State of an in-progress title occlusion query on a command list.
pub(crate) struct OpenQuery {
    answers: Arc<AnswerCells>,
    index: u32,
    draws_seen: u64,
    draws_recorded: u64,
    finished_slots: Vec<u32>,
    needs_zero_init: bool,
    segment_count: u32,
    carried_over: bool,
    missed_slot: bool,
}

#[derive(Default)]
struct ListTracker {
    pools: Vec<QueryPool>,
    next_slot: u32,
    open: Vec<OpenQuery>,
    active_slot: Option<u32>,
    retained_cells: Vec<Arc<AnswerCells>>,
}

impl ListTracker {
    fn retain_answers(&mut self, answers: &Arc<AnswerCells>) {
        if !self.retained_cells.iter().any(|c| Arc::ptr_eq(c, answers)) {
            self.retained_cells.push(Arc::clone(answers));
        }
    }

    #[inline]
    fn pool_for_slot(&self, slot: u32) -> &QueryPool {
        &self.pools[(slot / SLOTS_PER_POOL) as usize]
    }

    fn find_open(&self, answers: &Arc<AnswerCells>, index: u32) -> Option<usize> {
        self.open
            .iter()
            .position(|q| q.index == index && Arc::ptr_eq(&q.answers, answers))
    }

    fn flush_query_writes(&self, list: &HostList, q: &mut OpenQuery) {
        let dst = q.answers.value_addr(q.index) as *mut u8;
        if q.needs_zero_init {
            q.needs_zero_init = false;
            list.defer_write(dst, Written::OwnValue(0), 8);
        }
        for slot in q.finished_slots.drain(..) {
            let local_idx = (slot % SLOTS_PER_POOL) as usize;
            // SAFETY: `local_idx < SLOTS_PER_POOL`, lying inside mapped readback buffer.
            let mapped_ptr = unsafe { self.pool_for_slot(slot).mapped_words.add(local_idx) };
            list.defer_write(dst, Written::OwnPlusMapped(mapped_ptr as usize), 8);
        }
    }

    fn finish_active_segment(&mut self, list: &HostList) {
        let Some(slot) = self.active_slot.take() else {
            return;
        };
        let pool_heap = &self.pool_for_slot(slot).heap;
        // SAFETY: Open graphics command list; `slot` was opened by `begin_active_segment`.
        unsafe {
            list.d3d_list()
                .EndQuery(pool_heap, D3D12_QUERY_TYPE_OCCLUSION, slot % SLOTS_PER_POOL);
        }
        for q in &mut self.open {
            q.finished_slots.push(slot);
            q.segment_count += 1;
        }
    }

    fn begin_active_segment(&mut self, list: &HostList) {
        if self.open.is_empty() {
            return;
        }
        let slot = self.next_slot;
        let pool_idx = (slot / SLOTS_PER_POOL) as usize;
        if pool_idx >= self.pools.len() {
            let Some(fresh) = allocate_query_pool() else {
                for q in &mut self.open {
                    q.missed_slot = true;
                }
                return;
            };
            self.pools.push(fresh);
        }
        self.next_slot += 1;
        #[cfg(feature = "diagnostics")]
        {
            bump_metric(Metric::Segments, 1);
            PEAK_LIST_SLOTS.fetch_max(u64::from(self.next_slot), Ordering::Relaxed);
        }
        let pool_heap = &self.pool_for_slot(slot).heap;
        // SAFETY: Open graphics command list; sole active occlusion query on this list.
        unsafe {
            list.d3d_list().BeginQuery(
                pool_heap,
                D3D12_QUERY_TYPE_OCCLUSION,
                slot % SLOTS_PER_POOL,
            );
        }
        self.active_slot = Some(slot);
    }
}

#[inline]
fn defer_uncounted(list: &HostList, cell_addr: usize) {
    list.defer_write(cell_addr as *mut u8, Written::OwnValue(UNCOUNTED), 8);
}

fn finalize_closed_query(list: &HostList, q: &OpenQuery) {
    #[cfg(feature = "diagnostics")]
    {
        if q.segment_count > 1 {
            bump_metric(Metric::MultiSegment, 1);
        }
        if q.carried_over {
            bump_metric(Metric::Carried, 1);
        }
        if q.draws_recorded < q.draws_seen {
            bump_metric(Metric::SomeDrawsLost, 1);
        }
    }
    let fallback_cause = if q.missed_slot {
        Some(Metric::NoSlot)
    } else if q.draws_recorded == 0 && q.draws_seen > 0 {
        Some(Metric::NoDrawRan)
    } else {
        None
    };
    if let Some(cause) = fallback_cause {
        bump_metric(cause, 1);
        defer_uncounted(list, q.answers.value_addr(q.index));
    }
}

fn readback_buffer_desc(byte_width: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: byte_width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

fn allocate_query_pool() -> Option<QueryPool> {
    let host = crate::host::host()?;
    let device = &host.device;
    let q_desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        Count: SLOTS_PER_POOL,
        NodeMask: 0,
    };
    let rb_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let rb_desc = readback_buffer_desc(u64::from(SLOTS_PER_POOL) * 8);

    let mut q_heap: Option<ID3D12QueryHeap> = None;
    let mut rb_buf: Option<ID3D12Resource> = None;
    let mut cpu_ptr = std::ptr::null_mut();

    let status = (|| -> windows::core::Result<()> {
        // SAFETY: Valid query heap and readback buffer descriptors.
        unsafe {
            device.CreateQueryHeap(&q_desc, &mut q_heap)?;
            device.CreateCommittedResource(
                &rb_props,
                D3D12_HEAP_FLAG_NONE,
                &rb_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb_buf,
            )?;
            let buf = rb_buf.as_ref().ok_or_else(windows::core::Error::empty)?;
            buf.Map(0, None, Some(&mut cpu_ptr))?;
        }
        Ok(())
    })();

    if let Err(err) = status {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::warn!(
                error = %err,
                "occlusion queries: the host refused a query heap; title queries read a million samples"
            );
        });
        return None;
    }

    bump_metric(Metric::PoolsCreated, 1);
    let readback = rb_buf?;
    crate::hostmem::committed(crate::hostmem::HostPool::ReadBack, &rb_props, &readback);
    crate::host::name(&readback, || String::from("host occlusion query results"));
    Some(QueryPool {
        heap: q_heap?,
        readback,
        mapped_words: cpu_ptr.cast(),
    })
}

/// Records title `BeginQuery` into `host_list`.
pub(crate) fn begin(host_list: &HostList, heap_ptr: This, query_type: u32, index: u32) {
    if host_list.is_compute_type() {
        return;
    }
    bump_metric(Metric::BeginBase(query_type_slot(query_type)), 1);
    if query_type != OCCLUSION {
        return;
    }
    let Some(heap) = validate_occlusion_slot(heap_ptr, index) else {
        return;
    };

    let state = host_list.queries();
    let mut tracker = state.lock_inner();
    state.touched_flag.store(true, Ordering::Relaxed);
    tracker.retain_answers(&heap.answers);
    tracker.finish_active_segment(host_list);

    if let Some(pos) = tracker.find_open(&heap.answers, index) {
        tracker.open.remove(pos);
        bump_metric(Metric::BegunTwice, 1);
    }
    if tracker.open.len() >= MAX_NESTED_QUERIES {
        bump_metric(Metric::TooManyOpen, 1);
        defer_uncounted(host_list, heap.answers.value_addr(index));
        tracker.begin_active_segment(host_list);
        return;
    }

    #[cfg(feature = "diagnostics")]
    if !tracker.open.is_empty() {
        bump_metric(Metric::Nested, 1);
        PEAK_NESTING.fetch_max(tracker.open.len() as u64 + 1, Ordering::Relaxed);
    }

    tracker.open.push(OpenQuery {
        answers: Arc::clone(&heap.answers),
        index,
        draws_seen: 0,
        draws_recorded: 0,
        finished_slots: Vec::new(),
        needs_zero_init: true,
        segment_count: 0,
        carried_over: false,
        missed_slot: false,
    });
    tracker.begin_active_segment(host_list);
    state.open_flag.store(true, Ordering::Relaxed);
}

/// Records title `EndQuery` into `host_list`.
pub(crate) fn end(host_list: &HostList, heap_ptr: This, query_type: u32, index: u32) {
    if host_list.is_compute_type() {
        return;
    }
    bump_metric(Metric::EndBase(query_type_slot(query_type)), 1);
    if query_type != OCCLUSION {
        return;
    }
    let Some(heap) = validate_occlusion_slot(heap_ptr, index) else {
        return;
    };

    let state = host_list.queries();
    let mut tracker = state.lock_inner();
    state.touched_flag.store(true, Ordering::Relaxed);
    tracker.retain_answers(&heap.answers);

    if let Some(pos) = tracker.find_open(&heap.answers, index) {
        tracker.finish_active_segment(host_list);
        let mut closing = tracker.open.remove(pos);
        tracker.flush_query_writes(host_list, &mut closing);
        finalize_closed_query(host_list, &closing);
        tracker.begin_active_segment(host_list);
    } else {
        bump_metric(Metric::NotBegun, 1);
        defer_uncounted(host_list, heap.answers.value_addr(index));
    }
    state
        .open_flag
        .store(!tracker.open.is_empty(), Ordering::Relaxed);

    #[cfg(feature = "diagnostics")]
    {
        let pending = heap.answers.pending_flag(index);
        pending.store(1, Ordering::Relaxed);
        host_list.defer_write(pending.as_ptr().cast(), Written::OwnValue(0), 8);
    }
}

/// Notes a draw occurring while occlusion queries are open on `list`.
pub(crate) fn drawn(list: &HostList, ran: bool, describe: impl FnOnce() -> String) {
    let state = list.queries();
    if !state.any_open() {
        return;
    }
    {
        let mut tracker = state.lock_inner();
        if tracker.open.is_empty() {
            return;
        }
        for q in &mut tracker.open {
            q.draws_seen += 1;
            q.draws_recorded += u64::from(ran);
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        bump_metric(Metric::DrawsInside, 1);
        if !ran {
            bump_metric(Metric::DrawsLost, 1);
        }
        let mut map = PIPELINES_INSIDE.lock().unwrap_or_else(|e| e.into_inner());
        *map.entry(describe()).or_insert(0) += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = describe;
}

/// Suspends any active host occlusion query around internal helper draw work.
pub(crate) fn outside(list: &HostList, work: impl FnOnce()) {
    let state = list.queries();
    if !state.any_open() {
        work();
        return;
    }
    state.lock_inner().finish_active_segment(list);
    work();
    state.lock_inner().begin_active_segment(list);
}

/// Transfers still-open title queries across a command-list mid-stream split.
pub(crate) fn hand_over(list: &HostList) -> Vec<OpenQuery> {
    let state = list.queries();
    let mut tracker = state.lock_inner();
    tracker.finish_active_segment(list);
    state.open_flag.store(false, Ordering::Relaxed);
    let mut transferred = std::mem::take(&mut tracker.open);
    for q in &mut transferred {
        tracker.flush_query_writes(list, q);
        q.carried_over = true;
    }
    transferred
}

/// Resumes queries transferred from an earlier split segment of a title list.
pub(crate) fn take_over(list: &HostList, carried: Vec<OpenQuery>) {
    if carried.is_empty() {
        return;
    }
    let state = list.queries();
    let mut tracker = state.lock_inner();
    for q in &carried {
        tracker.retain_answers(&q.answers);
    }
    tracker.open = carried;
    tracker.begin_active_segment(list);
    state.touched_flag.store(true, Ordering::Relaxed);
    state.open_flag.store(true, Ordering::Relaxed);
}

fn drain_preserving_capacity<T>(vec: &mut Vec<T>, mut visitor: impl FnMut(T)) {
    for item in vec.drain(..) {
        visitor(item);
    }
}

/// Finalizes all host occlusion segments and resolves readback buffers before `Close`.
pub(crate) fn close(host_list: &HostList) {
    if host_list.is_compute_type() {
        return;
    }
    let state = host_list.queries();
    let mut tracker = state.lock_inner();
    if tracker.next_slot == 0 && tracker.open.is_empty() {
        return;
    }
    tracker.finish_active_segment(host_list);
    state.open_flag.store(false, Ordering::Relaxed);
    drain_preserving_capacity(&mut tracker.open, |q| {
        bump_metric(Metric::OpenAtClose, 1);
        defer_uncounted(host_list, q.answers.value_addr(q.index));
    });

    let total_slots = tracker.next_slot;
    let mut base = 0u32;
    for pool in &tracker.pools {
        if base >= total_slots {
            break;
        }
        let batch = (total_slots - base).min(SLOTS_PER_POOL);
        // SAFETY: Open command list resolving valid completed occlusion query slots.
        unsafe {
            host_list.d3d_list().ResolveQueryData(
                &pool.heap,
                D3D12_QUERY_TYPE_OCCLUSION,
                0,
                batch,
                &pool.readback,
                0,
            );
        }
        base += SLOTS_PER_POOL;
    }
}

/// Resets per-list query tracking when the host command list is reset.
pub(crate) fn reset(list: &HostList) {
    let state = list.queries();
    let mut tracker = state.lock_inner();
    tracker.next_slot = 0;
    tracker.active_slot = None;
    tracker.open.clear();
    tracker.retained_cells.clear();
    state.touched_flag.store(false, Ordering::Relaxed);
    state.open_flag.store(false, Ordering::Relaxed);
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy)]
enum Metric {
    BeginBase(usize),
    EndBase(usize),
    ResolveBase(usize),
    ResolvedCountBase(usize),
    OutOfHeap,
    ResolvedOutOfHeap,
    #[cfg(feature = "diagnostics")]
    Nested,
    #[cfg(feature = "diagnostics")]
    Segments,
    #[cfg(feature = "diagnostics")]
    MultiSegment,
    #[cfg(feature = "diagnostics")]
    Carried,
    OpenAtClose,
    NotBegun,
    NoDrawRan,
    NoSlot,
    TooManyOpen,
    BegunTwice,
    #[cfg(feature = "diagnostics")]
    SomeDrawsLost,
    #[cfg(feature = "diagnostics")]
    SizeBin(usize),
    #[cfg(feature = "diagnostics")]
    LandedEarly,
    #[cfg(feature = "diagnostics")]
    DrawsInside,
    #[cfg(feature = "diagnostics")]
    DrawsLost,
    PoolsCreated,
}

#[cfg(feature = "diagnostics")]
impl Metric {
    const TOTAL_SLOTS: usize = 41;

    const fn slot(self) -> usize {
        match self {
            Self::BeginBase(k) => k,
            Self::EndBase(k) => 5 + k,
            Self::ResolveBase(k) => 10 + k,
            Self::ResolvedCountBase(k) => 15 + k,
            Self::OutOfHeap => 20,
            Self::ResolvedOutOfHeap => 21,
            Self::Nested => 22,
            Self::Segments => 23,
            Self::MultiSegment => 24,
            Self::Carried => 25,
            Self::OpenAtClose => 26,
            Self::NotBegun => 27,
            Self::NoDrawRan => 28,
            Self::NoSlot => 29,
            Self::TooManyOpen => 30,
            Self::BegunTwice => 31,
            Self::SomeDrawsLost => 32,
            Self::SizeBin(k) => 33 + k,
            Self::LandedEarly => 37,
            Self::DrawsInside => 38,
            Self::DrawsLost => 39,
            Self::PoolsCreated => 40,
        }
    }
}

#[cfg(feature = "diagnostics")]
static METRICS: [AtomicU64; Metric::TOTAL_SLOTS] =
    [const { AtomicU64::new(0) }; Metric::TOTAL_SLOTS];
#[cfg(feature = "diagnostics")]
static PEAK_LIST_SLOTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PEAK_NESTING: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static PIPELINES_INSIDE: Mutex<std::collections::BTreeMap<String, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

fn bump_metric(metric: Metric, delta: u64) {
    #[cfg(feature = "diagnostics")]
    METRICS[metric.slot()].fetch_add(delta, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (metric, delta);
}

#[inline]
fn query_type_slot(query_type: u32) -> usize {
    if (OCCLUSION..=PIPELINE_STATISTICS).contains(&query_type) {
        query_type as usize
    } else {
        4
    }
}

/// Logs per-frame occlusion query diagnostics.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    let vals: [u64; Metric::TOTAL_SLOTS] =
        std::array::from_fn(|i| METRICS[i].swap(0, Ordering::Relaxed));
    let rate = |m: Metric| vals[m.slot()] as f64 / frame_count;
    let group_str = |make: fn(usize) -> Metric| {
        let [o, b, t, s, other] = std::array::from_fn(|k| rate(make(k)));
        format!(
            "occlusion {o:.1}, binary {b:.1}, timestamp {t:.1}, statistics {s:.1}, other {other:.1}"
        )
    };

    let mut pipelines: Vec<(String, u64)> = {
        let mut guard = PIPELINES_INSIDE.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard).into_iter().collect()
    };
    pipelines.sort_by_key(|a| std::cmp::Reverse(a.1));
    pipelines.truncate(6);
    let top_text = if pipelines.is_empty() {
        String::from("none")
    } else {
        pipelines
            .iter()
            .map(|(name, n)| format!("{:.1} [{name}]", *n as f64 / frame_count))
            .collect::<Vec<_>>()
            .join(", ")
    };

    tracing::debug!(
        "  host occlusion queries/frame: begins {}; ends {}; resolves {}, covering {}; past the heap's end: \
         begun or ended {:.1}, resolved {:.1}; nesting: begins inside another {:.1}, deepest {}; host segments \
         {:.1}; queries over several segments {:.1}, carried across a cut {:.1}; uncounted (a million samples): \
         open at a list's close {:.1}, ended with no begin on the list {:.1}, none of its draws ran {:.1}, no host \
         slot {:.1}, too many open {:.1}, begun again while open {:.1}; queries that lost some draws {:.1}; answers \
         landed by value: 0 {:.1}, 1-16 {:.1}, 17-1023 {:.1}, 1024+ {:.1}, before their End's list ran {:.1}; most \
         host slots on a list {}, chunks made {:.1}; draws inside queries {:.1} (lost {:.1}), by host pipeline: {}",
        group_str(Metric::BeginBase),
        group_str(Metric::EndBase),
        group_str(Metric::ResolveBase),
        group_str(Metric::ResolvedCountBase),
        rate(Metric::OutOfHeap),
        rate(Metric::ResolvedOutOfHeap),
        rate(Metric::Nested),
        PEAK_NESTING.swap(0, Ordering::Relaxed),
        rate(Metric::Segments),
        rate(Metric::MultiSegment),
        rate(Metric::Carried),
        rate(Metric::OpenAtClose),
        rate(Metric::NotBegun),
        rate(Metric::NoDrawRan),
        rate(Metric::NoSlot),
        rate(Metric::TooManyOpen),
        rate(Metric::BegunTwice),
        rate(Metric::SomeDrawsLost),
        rate(Metric::SizeBin(0)),
        rate(Metric::SizeBin(1)),
        rate(Metric::SizeBin(2)),
        rate(Metric::SizeBin(3)),
        rate(Metric::LandedEarly),
        PEAK_LIST_SLOTS.swap(0, Ordering::Relaxed),
        rate(Metric::PoolsCreated),
        rate(Metric::DrawsInside),
        rate(Metric::DrawsLost),
        top_text,
    );
}

// Capacity-retention unit test and FNV-pinned query heap tests.
#[cfg(test)]
mod unit_tests {
    use super::drain_preserving_capacity;

    #[test]
    fn drain_retains_vec_buffer_and_capacity() {
        let mut items = Vec::with_capacity(8);
        items.extend([1, 2, 3]);
        let ptr_before = items.as_ptr();
        let cap_before = items.capacity();
        let mut collected = Vec::new();

        drain_preserving_capacity(&mut items, |v| collected.push(v));

        assert_eq!(collected, [1, 2, 3]);
        assert!(items.is_empty());
        assert_eq!(items.as_ptr(), ptr_before);
        assert_eq!(items.capacity(), cap_before);
    }
}

#[cfg(test)]
mod pins;
