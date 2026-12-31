//! Multi-queue fence-gated retirement ring (`MultiQueueRetireRing`) covering all
//! six PegasusVI GPU/storage queues (`Direct`, `Compute`, `Copy`, `AsyncRt`,
//! `DirectStorage`, `DirectStorageZstd`).
//!
//! Retired `ID3D12Resource` handles, `NativeHandle` generation releases, and
//! `CachedConstHeap` ring slabs are NEVER freed until **every** queue whose
//! ticket mark is non-zero has reached or passed that mark
//! (`completed[q] >= ticket.marks[q]`).
//!
//! Draining is non-head-of-line-blocking: tickets waiting on distinct queue
//! subsets retire independently as soon as their own marks are satisfied, and
//! drops/callbacks always execute outside the internal queue lock.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::book::NativeHandle;

/// Number of hardware/software queues tracked by [`MultiQueueRetireRing`].
pub const QUEUE_COUNT: usize = 6;

/// Hardware/software execution queue tracked in a [`FenceTicket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum QueueKind {
    /// Primary graphics / direct command queue (`Host::queues[MAIN]`).
    Direct = 0,
    /// Host compute command queue (`Host::queues[COMPUTE]`).
    Compute = 1,
    /// Dedicated PCIe copy command queue (`Host::copy_queue`).
    Copy = 2,
    /// Dedicated hardware async-compute RT queue (`pegasus_async`).
    AsyncRt = 3,
    /// Windows DirectStorage / Hyperion primary streaming queue (`hyperion_dstorage`).
    DirectStorage = 4,
    /// Windows DirectStorage / Hyperion independent Zstd queue (`hyperion_dstorage`).
    DirectStorageZstd = 5,
}

impl QueueKind {
    /// All six queue kinds in canonical [`FenceTicket::marks`] order.
    pub const ALL: [Self; QUEUE_COUNT] = [
        Self::Direct,
        Self::Compute,
        Self::Copy,
        Self::AsyncRt,
        Self::DirectStorage,
        Self::DirectStorageZstd,
    ];

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Compute => "compute",
            Self::Copy => "copy",
            Self::AsyncRt => "async_rt",
            Self::DirectStorage => "direct_storage",
            Self::DirectStorageZstd => "direct_storage_zstd",
        }
    }
}

/// Multi-queue GPU fence watermark snapshot.
///
/// An entry tagged with `ticket` may only retire once **every** queue `q` with
/// `ticket.marks[q] > 0` satisfies `completed[q] >= ticket.marks[q]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FenceTicket {
    pub marks: [u64; QUEUE_COUNT],
}

impl FenceTicket {
    /// Ticket with all marks set to `0` (immediately satisfied).
    pub const EMPTY: Self = Self {
        marks: [0; QUEUE_COUNT],
    };

    /// Constructs a ticket from explicit
    /// `[Direct, Compute, Copy, AsyncRt, DirectStorage, DirectStorageZstd]` marks.
    #[inline]
    #[must_use]
    pub const fn new(marks: [u64; QUEUE_COUNT]) -> Self {
        Self { marks }
    }

    /// Constructs a ticket waiting on a single queue's fence value.
    #[inline]
    #[must_use]
    pub const fn single(queue: QueueKind, mark: u64) -> Self {
        let mut marks = [0u64; QUEUE_COUNT];
        marks[queue.index()] = mark;
        Self { marks }
    }

    /// Returns a copy of `self` with `queue`'s mark set to `max(existing, mark)`.
    #[inline]
    #[must_use]
    pub const fn with_mark(mut self, queue: QueueKind, mark: u64) -> Self {
        let idx = queue.index();
        if mark > self.marks[idx] {
            self.marks[idx] = mark;
        }
        self
    }

    /// Element-wise maximum of two tickets.
    #[inline]
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        let mut marks = [0u64; QUEUE_COUNT];
        let mut i = 0;
        while i < QUEUE_COUNT {
            marks[i] = if self.marks[i] >= other.marks[i] {
                self.marks[i]
            } else {
                other.marks[i]
            };
            i += 1;
        }
        Self { marks }
    }

    /// Returns `true` when every queue mark in the ticket is `0`.
    #[inline]
    #[must_use]
    pub const fn is_immediate(&self) -> bool {
        let mut i = 0;
        while i < QUEUE_COUNT {
            if self.marks[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Returns `true` iff **every** queue with `self.marks[q] > 0` has reached
    /// or passed `self.marks[q]` in `completed`.
    #[inline]
    #[must_use]
    pub const fn is_satisfied_by(&self, completed: &[u64; QUEUE_COUNT]) -> bool {
        let mut i = 0;
        while i < QUEUE_COUNT {
            if self.marks[i] > 0 && completed[i] < self.marks[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

/// `Send` wrapper for free-threaded D3D12 `ID3D12Resource` COM handles held in
/// the retirement queue until all referencing GPU queues complete.
pub struct SendD3D12Resource(pub ID3D12Resource);

// SAFETY: `ID3D12Resource` is free-threaded in D3D12; ownership transfers uniquely
// into the retirement ring and its final COM `Release()` runs once on completion.
unsafe impl Send for SendD3D12Resource {}
// SAFETY: Shared references only read immutable COM identity; mutation/drop is exclusive.
unsafe impl Sync for SendD3D12Resource {}

/// Deferred retirement payload held until its [`FenceTicket`] is satisfied across all queues.
pub enum RetirePayload {
    /// Host `ID3D12Resource` handle dropped on fence completion.
    Resource(SendD3D12Resource),
    /// Generation-tagged [`NativeHandle`] finalized on fence completion.
    NativeHandle {
        handle: NativeHandle,
        finalize: Option<Box<dyn FnOnce(NativeHandle) + Send + 'static>>,
    },
    /// `CachedConstHeap` epoch slab released on fence completion.
    ConstSlab {
        epoch: u64,
        end_offset: u64,
        release: Option<Box<dyn FnOnce(u64, u64) + Send + 'static>>,
    },
    /// Arbitrary `Send + 'static` value dropped on fence completion.
    Custom(Box<dyn Any + Send + 'static>),
    /// Arbitrary completion callback invoked once all ticket fences are satisfied.
    Callback(Box<dyn FnOnce() + Send + 'static>),
}

impl RetirePayload {
    /// Executes any completion callback and drops owned handles/resources.
    fn finish(self) {
        match self {
            Self::Resource(res) => drop(res),
            Self::NativeHandle { handle, finalize } => {
                if let Some(cb) = finalize {
                    cb(handle);
                }
            }
            Self::ConstSlab {
                epoch,
                end_offset,
                release,
            } => {
                if let Some(cb) = release {
                    cb(epoch, end_offset);
                }
            }
            Self::Custom(val) => drop(val),
            Self::Callback(cb) => cb(),
        }
    }
}

struct PendingEntry {
    ticket: FenceTicket,
    payload: RetirePayload,
}

/// Snapshot of [`MultiQueueRetireRing`] telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetireRingStats {
    pub pending: usize,
    pub retired_total: u64,
    pub retired_immediate: u64,
    pub submitted: [u64; QUEUE_COUNT],
    pub completed: [u64; QUEUE_COUNT],
}

/// Thread-safe 6-queue fence-gated retirement ring.
pub struct MultiQueueRetireRing {
    submitted: [AtomicU64; QUEUE_COUNT],
    completed: [AtomicU64; QUEUE_COUNT],
    pending: Mutex<VecDeque<PendingEntry>>,
    pending_count: AtomicUsize,
    retired_total: AtomicU64,
    retired_immediate: AtomicU64,
}

impl Default for MultiQueueRetireRing {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiQueueRetireRing {
    /// Creates an empty retirement ring with all queue watermarks at `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            submitted: [const { AtomicU64::new(0) }; QUEUE_COUNT],
            completed: [const { AtomicU64::new(0) }; QUEUE_COUNT],
            pending: Mutex::new(VecDeque::new()),
            pending_count: AtomicUsize::new(0),
            retired_total: AtomicU64::new(0),
            retired_immediate: AtomicU64::new(0),
        }
    }

    /// Monotonically records the newest submitted fence value on `queue`.
    #[inline]
    pub fn note_submitted(&self, queue: QueueKind, mark: u64) {
        self.submitted[queue.index()].fetch_max(mark, Ordering::Release);
    }

    /// Monotonically records newest submitted fence values across all 6 queues.
    #[inline]
    pub fn note_all_submitted(&self, marks: [u64; QUEUE_COUNT]) {
        for q in 0..QUEUE_COUNT {
            if marks[q] > 0 {
                self.submitted[q].fetch_max(marks[q], Ordering::Release);
            }
        }
    }

    /// Returns a [`FenceTicket`] capturing the newest known submitted fence marks
    /// across all 6 queues.
    #[inline]
    #[must_use]
    pub fn current_ticket(&self) -> FenceTicket {
        FenceTicket::new(std::array::from_fn(|q| {
            self.submitted[q].load(Ordering::Acquire)
        }))
    }

    /// Returns the newest completed fence marks across all 6 queues.
    #[inline]
    #[must_use]
    pub fn completed_marks(&self) -> [u64; QUEUE_COUNT] {
        std::array::from_fn(|q| self.completed[q].load(Ordering::Acquire))
    }

    #[inline]
    fn completed_marks_seqcst(&self) -> [u64; QUEUE_COUNT] {
        std::array::from_fn(|q| self.completed[q].load(Ordering::SeqCst))
    }

    /// Advances the completed fence watermark for `queue` monotonically and drains
    /// every pending item whose full 6-queue [`FenceTicket`] is now satisfied.
    /// Returns the number of items retired.
    pub fn advance_completed(&self, queue: QueueKind, mark: u64) -> usize {
        // `SeqCst` pairs with `enqueue`'s `pending_count.store(..., SeqCst)` ->
        // `completed_marks_seqcst()` Dekker sequence so no concurrent enqueue can be stranded.
        self.completed[queue.index()].fetch_max(mark, Ordering::SeqCst);
        self.drain_ready()
    }

    /// Advances completed fence watermarks for all 6 queues monotonically and drains
    /// every newly satisfied item in one pass. Returns the number of items retired.
    pub fn advance_all_completed(&self, marks: [u64; QUEUE_COUNT]) -> usize {
        let mut any = false;
        for q in 0..QUEUE_COUNT {
            if marks[q] > 0 {
                self.completed[q].fetch_max(marks[q], Ordering::SeqCst);
                any = true;
            }
        }
        if !any {
            std::sync::atomic::fence(Ordering::SeqCst);
        }
        self.drain_ready()
    }

    /// Enqueues `payload` behind `ticket`.
    ///
    /// If `ticket` is already satisfied across all 6 queues, executes/drops
    /// `payload` immediately without locking and returns `true`. Otherwise parks
    /// `payload` until every queue with `ticket.marks[q] > 0` reaches `mark`,
    /// returning `false`.
    pub fn enqueue(&self, ticket: FenceTicket, payload: RetirePayload) -> bool {
        if ticket.is_immediate() || ticket.is_satisfied_by(&self.completed_marks()) {
            payload.finish();
            self.retired_total.fetch_add(1, Ordering::Relaxed);
            self.retired_immediate.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let immediate_after_lock = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            // Publish `pending_count` (`SeqCst`) BEFORE re-checking `completed` (`SeqCst`)
            // to form a strict Dekker pair with `advance_completed` -> `drain_ready`:
            // either `drain_ready` observes `pending_count > 0` and drains after we unlock,
            // or we observe the updated `completed` marks here and retire immediately.
            guard.push_back(PendingEntry { ticket, payload });
            self.pending_count.store(guard.len(), Ordering::SeqCst);
            if ticket.is_satisfied_by(&self.completed_marks_seqcst()) {
                let popped = guard.pop_back().map(|e| e.payload);
                self.pending_count.store(guard.len(), Ordering::Release);
                popped
            } else {
                None
            }
        };
        if let Some(ready) = immediate_after_lock {
            ready.finish();
            self.retired_total.fetch_add(1, Ordering::Relaxed);
            self.retired_immediate.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Convenience wrapper retiring a D3D12 resource behind `ticket`.
    #[inline]
    pub fn retire_resource(&self, resource: ID3D12Resource, ticket: FenceTicket) -> bool {
        self.enqueue(ticket, RetirePayload::Resource(SendD3D12Resource(resource)))
    }

    /// Convenience wrapper retiring a [`NativeHandle`] with optional finalizer behind `ticket`.
    #[inline]
    pub fn retire_native_handle(
        &self,
        handle: NativeHandle,
        ticket: FenceTicket,
        finalize: Option<Box<dyn FnOnce(NativeHandle) + Send + 'static>>,
    ) -> bool {
        self.enqueue(ticket, RetirePayload::NativeHandle { handle, finalize })
    }

    /// Convenience wrapper retiring a `CachedConstHeap` slab behind `ticket`.
    #[inline]
    pub fn retire_const_slab(
        &self,
        epoch: u64,
        end_offset: u64,
        ticket: FenceTicket,
        release: Option<Box<dyn FnOnce(u64, u64) + Send + 'static>>,
    ) -> bool {
        self.enqueue(
            ticket,
            RetirePayload::ConstSlab {
                epoch,
                end_offset,
                release,
            },
        )
    }

    /// Drains and finalizes all pending items whose 6-queue [`FenceTicket`] is
    /// satisfied by current completed marks. Executes drops/callbacks outside the lock.
    pub fn drain_ready(&self) -> usize {
        if self.pending_count.load(Ordering::SeqCst) == 0 {
            return 0;
        }
        let ready: Vec<RetirePayload> = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                self.pending_count.store(0, Ordering::Release);
                return 0;
            }
            let completed = self.completed_marks();
            let mut out = Vec::new();
            let mut i = 0;
            while i < guard.len() {
                if guard[i].ticket.is_satisfied_by(&completed) {
                    if let Some(entry) = guard.remove(i) {
                        out.push(entry.payload);
                    }
                } else {
                    i += 1;
                }
            }
            self.pending_count.store(guard.len(), Ordering::Release);
            out
        };
        let count = ready.len();
        if count > 0 {
            for payload in ready {
                payload.finish();
            }
            self.retired_total
                .fetch_add(count as u64, Ordering::Relaxed);
        }
        count
    }

    /// Number of items currently parked awaiting GPU fence completion.
    #[inline]
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending_count.load(Ordering::Acquire)
    }

    /// Cumulative number of items retired (immediate + fence-gated).
    #[inline]
    #[must_use]
    pub fn retired_total(&self) -> u64 {
        self.retired_total.load(Ordering::Relaxed)
    }

    /// Captures a telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> RetireRingStats {
        RetireRingStats {
            pending: self.pending_len(),
            retired_total: self.retired_total(),
            retired_immediate: self.retired_immediate.load(Ordering::Relaxed),
            submitted: std::array::from_fn(|q| self.submitted[q].load(Ordering::Relaxed)),
            completed: self.completed_marks(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    struct DropWitness {
        dropped: Arc<AtomicBool>,
        drop_count: Arc<AtomicUsize>,
    }

    impl Drop for DropWitness {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
            self.drop_count.fetch_add(1, Ordering::AcqRel);
        }
    }

    #[test]
    fn item_never_retires_until_all_six_queues_reach_marks_out_of_order() {
        let ring = MultiQueueRetireRing::new();
        let dropped = Arc::new(AtomicBool::new(false));
        let drop_count = Arc::new(AtomicUsize::new(0));

        // Ticket spans all 6 queues with distinct non-zero marks.
        let ticket = FenceTicket::new([10, 7, 15, 4, 22, 9]);
        let immediate = ring.enqueue(
            ticket,
            RetirePayload::Custom(Box::new(DropWitness {
                dropped: Arc::clone(&dropped),
                drop_count: Arc::clone(&drop_count),
            })),
        );
        assert!(!immediate);
        assert_eq!(ring.pending_len(), 1);
        assert!(!dropped.load(Ordering::Acquire));

        // Advance 5 of 6 queues well past their marks in scrambled order; DirectStorageZstd lags by 1.
        assert_eq!(ring.advance_completed(QueueKind::AsyncRt, 100), 0);
        assert!(!dropped.load(Ordering::Acquire));
        assert_eq!(ring.advance_completed(QueueKind::Copy, 15), 0);
        assert!(!dropped.load(Ordering::Acquire));
        assert_eq!(ring.advance_completed(QueueKind::Direct, 50), 0);
        assert!(!dropped.load(Ordering::Acquire));
        assert_eq!(ring.advance_completed(QueueKind::Compute, 7), 0);
        assert!(!dropped.load(Ordering::Acquire));
        assert_eq!(ring.advance_completed(QueueKind::DirectStorage, 22), 0);
        assert!(!dropped.load(Ordering::Acquire));
        assert_eq!(ring.advance_completed(QueueKind::DirectStorageZstd, 8), 0);
        assert!(!dropped.load(Ordering::Acquire));
        assert_eq!(ring.pending_len(), 1);

        // Final 6th queue reaches exact mark 9 -> retires immediately and exactly once.
        assert_eq!(ring.advance_completed(QueueKind::DirectStorageZstd, 9), 1);
        assert!(dropped.load(Ordering::Acquire));
        assert_eq!(drop_count.load(Ordering::Acquire), 1);
        assert_eq!(ring.pending_len(), 0);
        assert_eq!(ring.retired_total(), 1);
    }

    #[test]
    fn advancing_primary_direct_storage_past_sum_never_retires_zstd_ticket() {
        let ring = MultiQueueRetireRing::new();
        let retired = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&retired);

        // Ticket requires primary DirectStorage=10 AND DirectStorageZstd=5.
        let ticket = FenceTicket::new([0, 0, 0, 0, 10, 5]);
        assert!(!ring.enqueue(
            ticket,
            RetirePayload::Callback(Box::new(move || flag.store(true, Ordering::Release))),
        ));

        // Advancing primary DirectStorage way past `10 + 5 = 15` MUST NOT retire the Zstd ticket!
        assert_eq!(ring.advance_completed(QueueKind::DirectStorage, 1_000), 0);
        assert!(!retired.load(Ordering::Acquire));
        assert_eq!(ring.pending_len(), 1);

        // DirectStorageZstd still short by 1 -> stays parked.
        assert_eq!(ring.advance_completed(QueueKind::DirectStorageZstd, 4), 0);
        assert!(!retired.load(Ordering::Acquire));

        // DirectStorageZstd reaches 5 -> retires cleanly.
        assert_eq!(ring.advance_completed(QueueKind::DirectStorageZstd, 5), 1);
        assert!(retired.load(Ordering::Acquire));
        assert_eq!(ring.pending_len(), 0);
    }

    #[test]
    fn distinct_queue_subsets_do_not_head_of_line_block() {
        let ring = MultiQueueRetireRing::new();
        let a_done = Arc::new(AtomicBool::new(false));
        let b_done = Arc::new(AtomicBool::new(false));

        let a_flag = Arc::clone(&a_done);
        ring.enqueue(
            FenceTicket::new([10, 5, 0, 0, 0, 0]),
            RetirePayload::Callback(Box::new(move || a_flag.store(true, Ordering::Release))),
        );
        let b_flag = Arc::clone(&b_done);
        ring.enqueue(
            FenceTicket::new([10, 0, 0, 0, 0, 0]),
            RetirePayload::Callback(Box::new(move || b_flag.store(true, Ordering::Release))),
        );

        // Direct finishes 10 while Compute is still at 4 -> B must retire without waiting for A.
        assert_eq!(ring.advance_completed(QueueKind::Direct, 10), 1);
        assert!(!a_done.load(Ordering::Acquire));
        assert!(b_done.load(Ordering::Acquire));
        assert_eq!(ring.pending_len(), 1);

        // Compute reaches 5 -> A retires.
        assert_eq!(ring.advance_completed(QueueKind::Compute, 5), 1);
        assert!(a_done.load(Ordering::Acquire));
        assert_eq!(ring.pending_len(), 0);
    }

    #[test]
    fn multithreaded_six_queue_out_of_order_stress() {
        const ITEMS_PER_QUEUE_BATCH: usize = 250;
        let ring = Arc::new(MultiQueueRetireRing::new());
        let completed_mirror: Arc<[AtomicU64; QUEUE_COUNT]> =
            Arc::new([const { AtomicU64::new(0) }; QUEUE_COUNT]);
        let violations = Arc::new(AtomicUsize::new(0));
        let retired = Arc::new(AtomicUsize::new(0));

        let mut producer_handles = Vec::new();
        for tid in 0..4usize {
            let ring = Arc::clone(&ring);
            let mirror = Arc::clone(&completed_mirror);
            let violations = Arc::clone(&violations);
            let retired = Arc::clone(&retired);
            producer_handles.push(std::thread::spawn(move || {
                for i in 1..=ITEMS_PER_QUEUE_BATCH {
                    let base = (i as u64) + (tid as u64 * 17);
                    let ticket = FenceTicket::new([
                        base,
                        (base * 3) % 240 + 1,
                        (base * 5) % 240 + 1,
                        (base * 7) % 240 + 1,
                        (base * 11) % 240 + 1,
                        (base * 13) % 240 + 1,
                    ]);
                    let mirror = Arc::clone(&mirror);
                    let violations = Arc::clone(&violations);
                    let retired = Arc::clone(&retired);
                    ring.enqueue(
                        ticket,
                        RetirePayload::Callback(Box::new(move || {
                            // Verify EVERY queue reached its ticket mark BEFORE this callback ran.
                            let snap: [u64; QUEUE_COUNT] =
                                std::array::from_fn(|q| mirror[q].load(Ordering::Acquire));
                            if !ticket.is_satisfied_by(&snap) {
                                violations.fetch_add(1, Ordering::AcqRel);
                            }
                            retired.fetch_add(1, Ordering::AcqRel);
                        })),
                    );
                }
            }));
        }

        // Advance all 6 queues concurrently out-of-order from separate threads.
        let mut advancer_handles = Vec::new();
        for q_idx in 0..QUEUE_COUNT {
            let ring = Arc::clone(&ring);
            let mirror = Arc::clone(&completed_mirror);
            let queue = QueueKind::ALL[q_idx];
            advancer_handles.push(std::thread::spawn(move || {
                let mut v = 0u64;
                while v < 360 {
                    v += (q_idx as u64) + 1;
                    // Publish mirror BEFORE calling `advance_completed` so callbacks observe it.
                    mirror[q_idx].fetch_max(v, Ordering::Release);
                    ring.advance_completed(queue, v);
                    std::thread::yield_now();
                }
            }));
        }

        for h in producer_handles {
            h.join().unwrap();
        }
        for h in advancer_handles {
            h.join().unwrap();
        }

        // Final sweep past max possible mark.
        for q in 0..QUEUE_COUNT {
            completed_mirror[q].fetch_max(1000, Ordering::Release);
        }
        ring.advance_all_completed([1000; QUEUE_COUNT]);

        assert_eq!(
            violations.load(Ordering::Acquire),
            0,
            "an item retired before all 6 queues reached their marks!"
        );
        assert_eq!(retired.load(Ordering::Acquire), 4 * ITEMS_PER_QUEUE_BATCH);
        assert_eq!(ring.pending_len(), 0);
        assert_eq!(ring.retired_total(), (4 * ITEMS_PER_QUEUE_BATCH) as u64);
    }

    #[test]
    fn enqueue_vs_advance_completed_zero_lost_wakeups() {
        use std::sync::Barrier;

        // Hammer the exact Dekker window: producer enqueues behind mark `i` while consumer
        // concurrently advances `Direct` to `i`, with NO post-iteration drain sweep.
        const ITERS: u64 = 4_000;
        let ring = Arc::new(MultiQueueRetireRing::new());
        let start_barrier = Arc::new(Barrier::new(2));
        let done_barrier = Arc::new(Barrier::new(2));
        let fired = Arc::new(AtomicUsize::new(0));

        let r_adv = Arc::clone(&ring);
        let b_start = Arc::clone(&start_barrier);
        let b_done = Arc::clone(&done_barrier);
        let advancer = std::thread::spawn(move || {
            for i in 1..=ITERS {
                b_start.wait();
                r_adv.advance_completed(QueueKind::Direct, i);
                b_done.wait();
            }
        });

        for i in 1..=ITERS {
            let f = Arc::clone(&fired);
            start_barrier.wait();
            ring.enqueue(
                FenceTicket::single(QueueKind::Direct, i),
                RetirePayload::Callback(Box::new(move || {
                    f.fetch_add(1, Ordering::AcqRel);
                })),
            );
            done_barrier.wait();
            assert_eq!(
                ring.pending_len(),
                0,
                "lost wakeup stranded pending entry on iteration {i}"
            );
            assert_eq!(
                fired.load(Ordering::Acquire),
                i as usize,
                "callback missed on iteration {i}"
            );
        }

        advancer.join().unwrap();
        assert_eq!(ring.retired_total(), ITERS);
    }
}
