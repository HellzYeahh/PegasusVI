//! Query heaps, and the title's occlusion queries run on the host GPU.
//!
//! Each title query heap holds one answer cell per query ([`AnswerCells`]).
//! The title nests occlusion queries, but Vulkan allows only one active
//! query of a type at a time, so the host sees them as segments
//! ([`ListQueryState`]): at every title Begin or End the host query running on the
//! host list is ended and, while any title query is still open, a new one
//! begun. When the list has run, each segment's sample count is added to
//! every title query that was open during it. The title's
//! `ResolveQueryData` copies the answers into its buffer once the resolving
//! list has run (`crate::list` `resolve_queries`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource as ReadbackBuffer;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, ID3D12QueryHeap,
};

use crate::host::HostList;
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUERY_HEAP, Table, This, guid};
use crate::queue::Written;

/// Interfaces a query heap answers to: `ID3D12QueryHeap`, then those of
/// every pageable object.
const HEAP_INTERFACES: [Iid; 4] = {
    let pageable = crate::resource::PAGEABLE_IIDS;
    let query_heap = guid(
        0x0d96_58ae,
        0xed45,
        0x469e,
        [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
    );
    [query_heap, pageable[0], pageable[1], pageable[2]]
};

/// `D3D12_QUERY_TYPE` values the title uses.
pub(crate) const OCCLUSION: u32 = D3D12_QUERY_TYPE_OCCLUSION.0 as u32;
pub(crate) const BINARY_OCCLUSION: u32 = D3D12_QUERY_TYPE_BINARY_OCCLUSION.0 as u32;
pub(crate) const TIMESTAMP: u32 = D3D12_QUERY_TYPE_TIMESTAMP.0 as u32;
pub(crate) const PIPELINE_STATISTICS: u32 = D3D12_QUERY_TYPE_PIPELINE_STATISTICS.0 as u32;
/// `D3D12_QUERY_HEAP_TYPE_OCCLUSION`.
const OCCLUSION_HEAP: u32 = 0;

/// What an occlusion query reads when the host did not count it: a million
/// samples, so every visibility test passes.
pub(crate) const UNCOUNTED: u64 = 1 << 20;

/// The title's `D3D12_QUERY_HEAP_DESC`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    heap_type: u32,
    count: u32,
    node_mask: u32,
}

/// One heap's answer cells, two words per query: the answer, then
/// (diagnostics) a word set from the recording of the query's End until the
/// list holding that End has run. Shared by the heap and by every host list
/// whose deferred writes name the cells, until that list is reset.
pub(crate) struct AnswerCells {
    cells: Box<[[AtomicU64; 2]]>,
}

impl AnswerCells {
    /// The address of query `index`'s answer word.
    fn address_of(&self, index: u32) -> usize {
        self.cells[index as usize].as_ptr() as usize
    }

    #[cfg(feature = "diagnostics")]
    fn pending_word(&self, query: u32) -> &AtomicU64 {
        &self.cells[query as usize][1]
    }
}

/// Our query heap object; its header comes first, as for every object.
#[repr(C)]
struct QueryHeap {
    base: Object,
    desc: Desc,
    answers: Arc<AnswerCells>,
}

/// The query heap of ours that `this` is, if it is one.
fn ours<'a>(this: This) -> Option<&'a QueryHeap> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title hands us objects of ours; the method table tells
    // which kind.
    let is_heap = unsafe { &*this }.table() == METHODS.0.as_ptr();
    // SAFETY: checked to be a query heap.
    is_heap.then(|| unsafe { &*this.cast::<QueryHeap>() })
}

/// The occlusion heap `this`, when query `index` is inside it (an index
/// past its end is counted and refused).
fn occlusion_heap<'a>(this: This, index: u32) -> Option<&'a QueryHeap> {
    let heap = ours(this).filter(|h| h.desc.heap_type == OCCLUSION_HEAP)?;
    if index < heap.desc.count {
        return Some(heap);
    }
    count(stat::OUT_OF_HEAP, 1);
    None
}

/// The device's `CreateQueryHeap`.
pub(crate) extern "system" fn create(
    _device: This,
    desc: *const Desc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description; null is refused.
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "query heap: made");
    let cells: Box<[[AtomicU64; 2]]> = (0..desc.count)
        .map(|_| [AtomicU64::new(UNCOUNTED), AtomicU64::new(0)])
        .collect();
    let heap = QueryHeap {
        base: Object::new(&METHODS),
        desc,
        answers: Arc::new(AnswerCells { cells }),
    };
    object::hand_out(QUERY_HEAP, Box::new(heap), iid, &HEAP_INTERFACES, out)
}

extern "system" fn query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_INTERFACES).then_some(this);
    object::answer(QUERY_HEAP, iid, found, out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<QueryHeap>(this)
}

/// The heap's methods: IUnknown (3), ID3D12Object (4), ID3D12DeviceChild
/// (1); the rest report themselves missing.
static METHODS: Table<24> = {
    let mut methods = object::d3d12_object(object::missing_table::<QUERY_HEAP, 24>());
    methods[0] = query_interface as *const ();
    methods[2] = release as *const ();
    // GetDevice, at byte 0x38.
    methods[7] = object::parent_device as *const ();
    Table(methods)
};

/// The title's `ResolveQueryData` of `n` queries of `heap` from `first`, of
/// type `query_type`, if we answer it
/// (occlusion queries in an occlusion heap): the heap's answer cells, for
/// the resolving list to hold, and the address of every answer from `first`
/// on that lies in the heap (those past its end are counted and skipped).
pub(crate) fn resolved(
    heap: This,
    query_type: u32,
    first: u32,
    n: u32,
) -> Option<(Arc<AnswerCells>, Vec<usize>)> {
    let place = type_place(query_type);
    count(stat::RESOLVES + place, 1);
    count(stat::RESOLVED + place, u64::from(n));
    if query_type != OCCLUSION {
        return None;
    }
    let heap = ours(heap).filter(|h| h.desc.heap_type == OCCLUSION_HEAP)?;
    let last = first.saturating_add(n);
    let stop = last.min(heap.desc.count);
    count(
        stat::RESOLVED_OUT_OF_HEAP,
        u64::from(last - stop.max(first)),
    );
    let addresses = (first..stop).map(|q| heap.answers.address_of(q)).collect();
    Some((Arc::clone(&heap.answers), addresses))
}

/// The answer whose cell is at `cell`, read as the resolving list's landing
/// writes it into the title's buffer (`crate::queue::Written::QueryAnswer`);
/// diagnostics count it by size.
pub(crate) fn landed(cell: usize) -> u64 {
    // SAFETY: an answer cell of a heap the resolving list holds.
    let answer = unsafe { &*(cell as *const AtomicU64) }.load(Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the pending word is the cell's second word.
        let still_pending = unsafe { &*((cell + 8) as *const AtomicU64) }.load(Relaxed) != 0;
        if still_pending {
            count(stat::LANDED_EARLY, 1);
        }
        let size = match answer {
            0 => 0,
            n if n <= 16 => 1,
            n if n < 1024 => 2,
            _ => 3,
        };
        count(stat::BY_SIZE + size, 1);
    }
    answer
}

/// Host occlusion queries per chunk of a list's slots.
const CHUNK_SLOTS: u32 = 512;

/// Title queries one host list tracks at once; a Begin past that gets the
/// uncounted answer.
const MOST_TRACKED: usize = 64;

/// The occlusion queries of one host list (`crate::host::HostList::queries`).
#[derive(Default)]
pub(crate) struct ListQueryState {
    book: Mutex<ListQueries>,
    /// Whether a title query is open on the list; [`drawn`] tells them its
    /// draws only then.
    any_open: AtomicBool,
    /// Some query work was recorded since the last reset (it stays set after
    /// the queries close).
    used_since_reset: AtomicBool,
}

impl ListQueryState {
    pub(crate) fn any_open(&self) -> bool {
        self.any_open.load(Relaxed)
    }

    pub(crate) fn needs_close(&self) -> bool {
        self.any_open() || self.used_since_reset.load(Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn touch_for_test(&self) {
        self.used_since_reset.store(true, Relaxed);
    }

    /// The list's deferred writes name `answers` (a resolve's): kept alive
    /// until the reset.
    pub(crate) fn hold(&self, answers: Arc<AnswerCells>) {
        self.book().keep(&answers);
    }

    fn book(&self) -> MutexGuard<'_, ListQueries> {
        self.book.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_open(&self, open: bool) {
        self.any_open.store(open, Relaxed);
    }

    fn mark_used(&self, used: bool) {
        self.used_since_reset.store(used, Relaxed);
    }
}

#[derive(Default)]
struct ListQueries {
    /// Host query heaps with mapped read-back buffers, kept over resets.
    pools: Vec<Chunk>,
    /// Host slots taken since the reset, counted from the first chunk's
    /// first slot.
    taken: u32,
    /// Title queries open on the list.
    active: Vec<OpenQuery>,
    /// The slot of the host query running now.
    running: Option<u32>,
    /// Answer cells the list's deferred writes name, each once.
    kept: Vec<Arc<AnswerCells>>,
}

/// A host occlusion heap of [`CHUNK_SLOTS`] queries and the read-back
/// buffer its results are resolved into.
struct Chunk {
    heap: ID3D12QueryHeap,
    readback: ReadbackBuffer,
    results: *const u64,
}

// SAFETY: D3D12 objects are free-threaded; `results` is a persistent
// mapping read only after the list has run.
unsafe impl Send for Chunk {}

/// The host's view of one open title query.
pub(crate) struct OpenQuery {
    answers: Arc<AnswerCells>,
    index: u32,
    /// Title draws while it was open, and those that reached the host.
    draws: u64,
    reached: u64,
    /// Slots of its finished segments on this list whose additions are not
    /// recorded yet ([`ListQueries::write_out`]).
    unwritten: Vec<u32>,
    /// Begun on this list, its zeroing not recorded yet.
    from_zero: bool,
    segments_used: u32,
    /// Carried over from an earlier part of its title list ([`hand_over`]).
    from_earlier_part: bool,
    /// A segment could not get a host slot.
    no_slot: bool,
}

impl ListQueries {
    fn keep(&mut self, answers: &Arc<AnswerCells>) {
        let known = self.kept.iter().any(|kept| Arc::ptr_eq(kept, answers));
        if !known {
            self.kept.push(Arc::clone(answers));
        }
    }

    fn chunk_of(&self, slot: u32) -> &Chunk {
        &self.pools[(slot / CHUNK_SLOTS) as usize]
    }

    /// Records the writes that give `query` its count on this list, done
    /// when the list has run: a zero first if it began here, then one
    /// addition per finished segment. Done when it ends or moves to the next
    /// part, not per segment, so a query the title never ends on the list
    /// (per-item queries of a context whose +0xC is not 1) only gets the
    /// uncounted answer at the close.
    fn write_out(&self, list: &HostList, query: &mut OpenQuery) {
        let cell = query.answers.address_of(query.index) as *mut u8;
        if query.from_zero {
            query.from_zero = false;
            list.defer_write(cell, Written::OwnValue(0), 8);
        }
        for slot in query.unwritten.drain(..) {
            // SAFETY: the slot's word lies inside its chunk's mapping.
            let result = unsafe {
                self.chunk_of(slot)
                    .results
                    .add((slot % CHUNK_SLOTS) as usize)
            };
            list.defer_write(cell, Written::OwnPlusMapped(result as usize), 8);
        }
    }

    /// Ends the running host query, if any; its count belongs to every
    /// open title query.
    fn stop_segment(&mut self, list: &HostList) {
        let Some(slot) = self.running.take() else {
            return;
        };
        let heap = &self.chunk_of(slot).heap;
        // SAFETY: an open list; our heap and the slot begun on this list.
        unsafe {
            list.d3d_list()
                .EndQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, slot % CHUNK_SLOTS)
        };
        for query in &mut self.active {
            query.unwritten.push(slot);
            query.segments_used += 1;
        }
    }

    /// Begins a host query for the open title queries, when there are any.
    fn start_segment(&mut self, list: &HostList) {
        if self.active.is_empty() {
            return;
        }
        let slot = self.taken;
        let needs_chunk = (slot / CHUNK_SLOTS) as usize >= self.pools.len();
        if needs_chunk {
            let Some(made) = new_chunk() else {
                self.active
                    .iter_mut()
                    .for_each(|query| query.no_slot = true);
                return;
            };
            self.pools.push(made);
        }
        self.taken += 1;
        #[cfg(feature = "diagnostics")]
        {
            count(stat::SEGMENTS, 1);
            MOST_SLOTS.fetch_max(u64::from(self.taken), Relaxed);
        }
        let heap = &self.chunk_of(slot).heap;
        // SAFETY: an open list and our heap; this is the only host occlusion
        // query running on the list.
        unsafe {
            list.d3d_list()
                .BeginQuery(heap, D3D12_QUERY_TYPE_OCCLUSION, slot % CHUNK_SLOTS)
        };
        self.running = Some(slot);
    }

    /// Where title query `index` of `answers` sits among the open ones.
    fn find(&self, answers: &Arc<AnswerCells>, index: u32) -> Option<usize> {
        self.active
            .iter()
            .position(|query| query.index == index && Arc::ptr_eq(&query.answers, answers))
    }
}

/// Records the uncounted answer for the query whose cell is `cell`.
fn write_uncounted(list: &HostList, cell: usize) {
    list.defer_write(cell as *mut u8, Written::OwnValue(UNCOUNTED), 8);
}

/// `query`, no longer open on `list`, is settled: the uncounted answer when
/// the host could not count it (no slot, or none of its draws ran).
fn settle(list: &HostList, query: &OpenQuery) {
    #[cfg(feature = "diagnostics")]
    {
        if query.segments_used > 1 {
            count(stat::MULTI_SEGMENT, 1);
        }
        if query.from_earlier_part {
            count(stat::CARRIED, 1);
        }
        if query.reached < query.draws {
            count(stat::SOME_DRAWS_LOST, 1);
        }
    }
    let uncounted = if query.no_slot {
        Some(stat::NO_SLOT)
    } else if query.reached == 0 && query.draws > 0 {
        Some(stat::NO_DRAW_RAN)
    } else {
        None
    };
    if let Some(reason) = uncounted {
        count(reason, 1);
        write_uncounted(list, query.answers.address_of(query.index));
    }
}

/// A new chunk of host slots: an occlusion query heap and a mapped
/// read-back buffer for its results. `None` (said once) when the host
/// refuses either.
fn new_chunk() -> Option<Chunk> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK,
        D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    let host = crate::host::host()?;
    let device = &host.device;
    let heap_desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        Count: CHUNK_SLOTS,
        NodeMask: 0,
    };
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(CHUNK_SLOTS) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut readback: Option<ReadbackBuffer> = None;
    let mut mapped = std::ptr::null_mut();
    // SAFETY: plain creation; the read-back buffer stays mapped for good
    // (read only after the lists resolving into it have run).
    let result = unsafe {
        device
            .CreateQueryHeap(&heap_desc, &mut heap)
            .and_then(|()| {
                device.CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
            })
    }
    .and_then(|()| {
        let buffer = readback.as_ref().ok_or_else(windows::core::Error::empty)?;
        // SAFETY: a read-back buffer of ours, mapped whole.
        unsafe { buffer.Map(0, None, Some(&mut mapped)) }
    });
    if let Err(why) = result {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                error = %why,
                "occlusion queries: the host refused a query heap; title queries read a million samples"
            )
        });
        return None;
    }
    count(stat::CHUNKS, 1);
    let readback = readback?;
    crate::hostmem::committed(
        crate::hostmem::HostPool::ReadBack,
        &readback_heap,
        &readback,
    );
    crate::host::name(&readback, || "host occlusion query results".into());
    Some(Chunk {
        heap: heap?,
        readback,
        results: mapped.cast(),
    })
}

/// The title's `BeginQuery` of query `index` of `heap`, of type `query_type`,
/// recorded into `host_list`.
pub(crate) fn begin(host_list: &HostList, heap: This, query_type: u32, index: u32) {
    if host_list.is_compute_type() {
        return;
    }
    count(stat::BEGINS + type_place(query_type), 1);
    if query_type != OCCLUSION {
        return;
    }
    let Some(heap) = occlusion_heap(heap, index) else {
        return;
    };
    let on_list = host_list.queries();
    let mut book = on_list.book();
    on_list.mark_used(true);
    book.keep(&heap.answers);
    book.stop_segment(host_list);
    // Begun again while open: what it counted so far is dropped.
    if let Some(at) = book.find(&heap.answers, index) {
        book.active.remove(at);
        count(stat::BEGUN_TWICE, 1);
    }
    if book.active.len() >= MOST_TRACKED {
        count(stat::TOO_MANY, 1);
        write_uncounted(host_list, heap.answers.address_of(index));
        book.start_segment(host_list);
        return;
    }
    #[cfg(feature = "diagnostics")]
    if !book.active.is_empty() {
        count(stat::NESTED, 1);
        DEEPEST_NESTING.fetch_max(book.active.len() as u64 + 1, Relaxed);
    }
    book.active.push(OpenQuery {
        answers: Arc::clone(&heap.answers),
        index,
        draws: 0,
        reached: 0,
        unwritten: Vec::new(),
        from_zero: true,
        segments_used: 0,
        from_earlier_part: false,
        no_slot: false,
    });
    book.start_segment(host_list);
    on_list.set_open(true);
}

/// The title's `EndQuery` of query `index` of `heap`, of type `query_type`,
/// recorded into `host_list`.
pub(crate) fn end(host_list: &HostList, heap: This, query_type: u32, index: u32) {
    if host_list.is_compute_type() {
        return;
    }
    count(stat::ENDS + type_place(query_type), 1);
    if query_type != OCCLUSION {
        return;
    }
    let Some(heap) = occlusion_heap(heap, index) else {
        return;
    };
    let on_list = host_list.queries();
    let mut book = on_list.book();
    on_list.mark_used(true);
    book.keep(&heap.answers);
    if let Some(at) = book.find(&heap.answers, index) {
        book.stop_segment(host_list);
        let mut query = book.active.remove(at);
        book.write_out(host_list, &mut query);
        settle(host_list, &query);
        book.start_segment(host_list);
    } else {
        // Begun on another host_list, or never: not counted here.
        count(stat::NOT_BEGUN, 1);
        write_uncounted(host_list, heap.answers.address_of(index));
    }
    on_list.set_open(!book.active.is_empty());
    #[cfg(feature = "diagnostics")]
    {
        let pending = heap.answers.pending_word(index);
        pending.store(1, Relaxed);
        host_list.defer_write(pending.as_ptr().cast(), Written::OwnValue(0), 8);
    }
}

/// A title draw on `list` while title queries are open there; `ran`: it was
/// recorded on the host. `describe` names the host pipeline and targets it
/// used (diagnostics).
pub(crate) fn drawn(list: &HostList, ran: bool, describe: impl FnOnce() -> String) {
    let on_list = list.queries();
    if !on_list.any_open() {
        return;
    }
    let mut book = on_list.book();
    if book.active.is_empty() {
        return;
    }
    for query in book.active.iter_mut() {
        query.draws += 1;
        query.reached += u64::from(ran);
    }
    drop(book);
    #[cfg(feature = "diagnostics")]
    {
        count(stat::DRAWS, 1);
        if !ran {
            count(stat::DRAWS_LOST, 1);
        }
        let mut seen = INSIDE.lock().unwrap_or_else(PoisonError::into_inner);
        *seen.entry(describe()).or_insert(0) += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = describe;
}

/// Records `work`, a draw of our own, into `list` where no title query sees
/// it: the running host query stops before it and a new one starts after.
pub(crate) fn outside(list: &HostList, work: impl FnOnce()) {
    let on_list = list.queries();
    if on_list.any_open() {
        on_list.book().stop_segment(list);
        work();
        on_list.book().start_segment(list);
    } else {
        work();
    }
}

/// `list` closes where its title list waits on a memory value
/// (`crate::list` `cut`): the running host query stops, and the open title
/// queries continue in the next part ([`take_over`]).
pub(crate) fn hand_over(list: &HostList) -> Vec<OpenQuery> {
    let on_list = list.queries();
    let mut book = on_list.book();
    book.stop_segment(list);
    on_list.set_open(false);
    let mut moving = std::mem::take(&mut book.active);
    for query in moving.iter_mut() {
        book.write_out(list, query);
        query.from_earlier_part = true;
    }
    moving
}

/// The title queries `moving`, open at the end of the part before `list`,
/// continue in it.
pub(crate) fn take_over(list: &HostList, moving: Vec<OpenQuery>) {
    if moving.is_empty() {
        return;
    }
    let on_list = list.queries();
    let mut book = on_list.book();
    for query in &moving {
        book.keep(&query.answers);
    }
    book.active = moving;
    book.start_segment(list);
    on_list.mark_used(true);
    on_list.set_open(true);
}

/// Hands each item of `items` to `each`, emptying the vector but keeping
/// its allocation for the list's next recording.
fn drain_keeping<T>(items: &mut Vec<T>, mut each: impl FnMut(T)) {
    items.drain(..).for_each(&mut each);
}

/// Before `host_list` closes: the running host query stops, title queries still
/// open get the uncounted answer, and the taken slots' counts are resolved
/// into the chunks' read-back buffers.
pub(crate) fn close(host_list: &HostList) {
    if host_list.is_compute_type() {
        return;
    }
    let on_list = host_list.queries();
    let mut book = on_list.book();
    if book.taken == 0 && book.active.is_empty() {
        return;
    }
    book.stop_segment(host_list);
    on_list.set_open(false);
    drain_keeping(&mut book.active, |query| {
        count(stat::OPEN_AT_CLOSE, 1);
        write_uncounted(host_list, query.answers.address_of(query.index));
    });
    let taken = book.taken;
    let mut start = 0u32;
    for chunk in &book.pools {
        if start >= taken {
            break;
        }
        let slots = (taken - start).min(CHUNK_SLOTS);
        // SAFETY: an open host_list; our heap and read-back buffer, and slots
        // begun and ended on this host_list.
        unsafe {
            host_list.d3d_list().ResolveQueryData(
                &chunk.heap,
                D3D12_QUERY_TYPE_OCCLUSION,
                0,
                slots,
                &chunk.readback,
                0,
            )
        };
        start += CHUNK_SLOTS;
    }
}

/// `list` is reset: all its slots are free and the cells it kept are let go.
pub(crate) fn reset(list: &HostList) {
    let on_list = list.queries();
    let mut book = on_list.book();
    book.taken = 0;
    book.running = None;
    book.active.clear();
    book.kept.clear();
    on_list.mark_used(false);
    on_list.set_open(false);
}

/// Counter indices (diagnostics builds). Groups of five are per query type
/// ([`type_place`]).
mod stat {
    pub(super) const BEGINS: usize = 0;
    pub(super) const ENDS: usize = 5;
    pub(super) const RESOLVES: usize = 10;
    pub(super) const RESOLVED: usize = 15;
    pub(super) const OUT_OF_HEAP: usize = 20;
    pub(super) const RESOLVED_OUT_OF_HEAP: usize = 21;
    #[cfg(feature = "diagnostics")]
    pub(super) const NESTED: usize = 22;
    #[cfg(feature = "diagnostics")]
    pub(super) const SEGMENTS: usize = 23;
    #[cfg(feature = "diagnostics")]
    pub(super) const MULTI_SEGMENT: usize = 24;
    #[cfg(feature = "diagnostics")]
    pub(super) const CARRIED: usize = 25;
    pub(super) const OPEN_AT_CLOSE: usize = 26;
    pub(super) const NOT_BEGUN: usize = 27;
    pub(super) const NO_DRAW_RAN: usize = 28;
    pub(super) const NO_SLOT: usize = 29;
    pub(super) const TOO_MANY: usize = 30;
    pub(super) const BEGUN_TWICE: usize = 31;
    #[cfg(feature = "diagnostics")]
    pub(super) const SOME_DRAWS_LOST: usize = 32;
    /// Four answer sizes.
    #[cfg(feature = "diagnostics")]
    pub(super) const BY_SIZE: usize = 33;
    #[cfg(feature = "diagnostics")]
    pub(super) const LANDED_EARLY: usize = 37;
    #[cfg(feature = "diagnostics")]
    pub(super) const DRAWS: usize = 38;
    #[cfg(feature = "diagnostics")]
    pub(super) const DRAWS_LOST: usize = 39;
    pub(super) const CHUNKS: usize = 40;
    #[cfg(feature = "diagnostics")]
    pub(super) const ALL: usize = 41;
}

#[cfg(feature = "diagnostics")]
static STATS: [AtomicU64; stat::ALL] = [const { AtomicU64::new(0) }; stat::ALL];

/// Since the last report: the most slots one host list took, and the
/// deepest nesting of title queries.
#[cfg(feature = "diagnostics")]
static MOST_SLOTS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DEEPEST_NESTING: AtomicU64 = AtomicU64::new(0);

/// Since the last report: draws inside title queries, by the host pipeline
/// and targets they used.
#[cfg(feature = "diagnostics")]
static INSIDE: Mutex<std::collections::BTreeMap<String, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Adds `n` to counter `which` (diagnostics builds only).
fn count(which: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    STATS[which].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (which, n);
}

/// A query type's offset in each group of five counters: the four D3D12
/// types in order, then everything else.
fn type_place(query_type: u32) -> usize {
    match query_type {
        OCCLUSION..=PIPELINE_STATISTICS => query_type as usize,
        _ => 4,
    }
}

/// The report line (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    let taken: Vec<u64> = STATS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let rate = |k: usize| taken[k] as f64 / frame_count;
    let by_type = |group: usize| {
        let [o, b, t, s, rest] = std::array::from_fn(|k| rate(group + k));
        format!(
            "occlusion {o:.1}, binary {b:.1}, timestamp {t:.1}, statistics {s:.1}, other {rest:.1}"
        )
    };
    let inside = std::mem::take(&mut *INSIDE.lock().unwrap_or_else(PoisonError::into_inner));
    let mut inside: Vec<(String, u64)> = inside.into_iter().collect();
    inside.sort_by(|x, y| y.1.cmp(&x.1));
    inside.truncate(6);
    let busiest: Vec<String> = inside
        .iter()
        .map(|(pipeline, n)| format!("{:.1} [{pipeline}]", *n as f64 / frame_count))
        .collect();
    let busiest = if busiest.is_empty() {
        String::from("none")
    } else {
        busiest.join(", ")
    };
    tracing::debug!(
        "  host occlusion queries/frame: begins {}; ends {}; resolves {}, covering {}; past the heap's end: \
         begun or ended {:.1}, resolved {:.1}; nesting: begins inside another {:.1}, deepest {}; host segments \
         {:.1}; queries over several segments {:.1}, carried across a cut {:.1}; uncounted (a million samples): \
         open at a list's close {:.1}, ended with no begin on the list {:.1}, none of its draws ran {:.1}, no host \
         slot {:.1}, too many open {:.1}, begun again while open {:.1}; queries that lost some draws {:.1}; answers \
         landed by value: 0 {:.1}, 1-16 {:.1}, 17-1023 {:.1}, 1024+ {:.1}, before their End's list ran {:.1}; most \
         host slots on a list {}, chunks made {:.1}; draws inside queries {:.1} (lost {:.1}), by host pipeline: {}",
        by_type(stat::BEGINS),
        by_type(stat::ENDS),
        by_type(stat::RESOLVES),
        by_type(stat::RESOLVED),
        rate(stat::OUT_OF_HEAP),
        rate(stat::RESOLVED_OUT_OF_HEAP),
        rate(stat::NESTED),
        DEEPEST_NESTING.swap(0, Relaxed),
        rate(stat::SEGMENTS),
        rate(stat::MULTI_SEGMENT),
        rate(stat::CARRIED),
        rate(stat::OPEN_AT_CLOSE),
        rate(stat::NOT_BEGUN),
        rate(stat::NO_DRAW_RAN),
        rate(stat::NO_SLOT),
        rate(stat::TOO_MANY),
        rate(stat::BEGUN_TWICE),
        rate(stat::SOME_DRAWS_LOST),
        rate(stat::BY_SIZE),
        rate(stat::BY_SIZE + 1),
        rate(stat::BY_SIZE + 2),
        rate(stat::BY_SIZE + 3),
        rate(stat::LANDED_EARLY),
        MOST_SLOTS.swap(0, Relaxed),
        rate(stat::CHUNKS),
        rate(stat::DRAWS),
        rate(stat::DRAWS_LOST),
        busiest,
    );
}

#[cfg(test)]
mod drain_tests {
    use super::drain_keeping;

    #[test]
    fn draining_keeps_the_allocation() {
        let mut queue = Vec::with_capacity(8);
        queue.extend([1, 2, 3]);
        let buffer = queue.as_ptr();
        let room = queue.capacity();
        let mut settled = Vec::new();

        drain_keeping(&mut queue, |query| settled.push(query));

        assert_eq!(settled, [1, 2, 3]);
        assert!(queue.is_empty());
        assert_eq!(queue.as_ptr(), buffer);
        assert_eq!(queue.capacity(), room);
    }
}

#[cfg(test)]
mod pins;
