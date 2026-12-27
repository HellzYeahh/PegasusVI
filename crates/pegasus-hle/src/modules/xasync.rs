//! Xbox Game Runtime `XTaskQueue` and `XAsync` implementation served via `QueryApiImpl`.
//!
//! Architecture:
//! - Dual-port task queues (`Work` and `Completion`) supporting `Manual`,
//!   `ThreadPool`, `Serialized`, and `Immediate` dispatch modes, plus composite
//!   queues sharing underlying ports with independent termination lifecycles.
//! - A single shared min-heap timer wheel (`SharedTimerWheel`) schedules all
//!   delayed callbacks with zero per-callback OS thread churn, handing off
//!   potentially blocking deliveries (`Immediate` ports, monitors, or canceled
//!   callbacks) to the elastic worker pool so no stalled queue can delay others.
//! - Cycle-free ownership (`QueueLifecycle` + RAII flight/hook permits) ensures
//!   `XTaskQueueCloseHandle` never leaks queues and `XTaskQueueTerminate` enforces
//!   strict ordering for both `wait = true` and `wait = false`.
//! - 16-way sharded `LIVE_OPERATIONS` state machine guarding `OP_CLEANUP`,
//!   `XAsyncGetStatus`, `XAsyncGetResult`, `XAsyncCancel`, and safe `AsyncBlock` reuse.

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::{
    Arc, Condvar, LazyLock, Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// Shared provider and interface GUID for `XTaskQueue` / `XAsync`.
pub const PROVIDER: Guid = Guid::new(
    0x073B_7DCB,
    0x1FCF,
    0x4030,
    [0x94, 0xBE, 0xE3, 0xC9, 0xEB, 0x62, 0x34, 0x28],
);

pub const E_PENDING: HRESULT = -0x7FFF_FFF6; // 0x8000_000A
pub const E_ILLEGAL_METHOD_CALL: HRESULT = -0x7FFF_FFF2; // 0x8000_000E
pub const E_NOTIMPL: HRESULT = -0x7FFF_BFFF; // 0x8000_4001
pub const E_ABORT: HRESULT = -0x7FFF_BFFC; // 0x8000_4004
pub const E_INVALIDARG: HRESULT = -0x7FF8_FFA9; // 0x8007_0057
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = -0x7FF8_FF86; // 0x8007_007A

const WORK_PORT: u32 = 0;
const COMPLETION_PORT: u32 = 1;
const INFINITE_TIMEOUT_MS: u32 = u32::MAX;

type TaskCallbackFn = extern "system" fn(*mut c_void, bool);
type QueueMonitorFn = extern "system" fn(*mut c_void, *const Queue, u32);
type QueueTerminatedFn = extern "system" fn(*mut c_void);
type AsyncCompletionFn = extern "system" fn(*mut AsyncBlock);
type AsyncProviderFn = extern "system" fn(u32, *const ProviderData) -> HRESULT;
type AsyncWorkFn = extern "system" fn(*mut AsyncBlock) -> HRESULT;

#[inline]
fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Launches a background runtime worker bound to the active title placement domain.
fn launch_runtime_thread(label: &'static str, task: impl FnOnce() + Send + 'static) {
    std::thread::spawn(move || {
        pegasus_tracy::thread_name(label);
        crate::modules::placement::pin_title_thread();
        task();
    });
}

// === Dispatch Modes & Send-Safe Callback Wrappers ===

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortDispatchMode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl PortDispatchMode {
    fn from_abi(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Manual),
            1 => Some(Self::ThreadPool),
            2 => Some(Self::Serialized),
            3 => Some(Self::Immediate),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct TaskClosure {
    ctx_va: usize,
    fn_va: usize,
}

impl TaskClosure {
    fn new(context: *mut c_void, cb: TaskCallbackFn) -> Self {
        Self {
            ctx_va: context as usize,
            fn_va: cb as usize,
        }
    }

    fn run(self, canceled: bool) {
        // SAFETY: `fn_va` was constructed from a valid `TaskCallbackFn` in `TaskClosure::new`.
        let func: TaskCallbackFn = unsafe { std::mem::transmute(self.fn_va) };
        func(self.ctx_va as *mut c_void, canceled);
    }
}

struct TerminatedHook {
    ctx_va: usize,
    fn_va: usize,
}

impl TerminatedHook {
    fn new(context: *mut c_void, cb: QueueTerminatedFn) -> Self {
        Self {
            ctx_va: context as usize,
            fn_va: cb as usize,
        }
    }

    fn run(self) {
        // SAFETY: `fn_va` was constructed from a valid `QueueTerminatedFn` in `TerminatedHook::new`.
        let func: QueueTerminatedFn = unsafe { std::mem::transmute(self.fn_va) };
        func(self.ctx_va as *mut c_void);
    }
}

#[derive(Clone, Copy)]
struct RegisteredMonitor {
    token: u64,
    ctx_va: usize,
    fn_va: usize,
}

// === Decoupled Queue Lifecycle & RAII In-Flight Permits ===

#[derive(Default)]
struct GateState {
    terminating: bool,
    in_flight_tasks: usize,
    queued_hooks: Vec<TerminatedHook>,
    running_hooks: usize,
}

/// Termination and in-flight work tracker decoupled from [`Queue`] and [`Port`] so
/// queued items never create strong reference cycles back to their owning `Queue`.
struct QueueLifecycle {
    closed_flag: AtomicBool,
    state: Mutex<GateState>,
    changed: Condvar,
}

impl QueueLifecycle {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            closed_flag: AtomicBool::new(false),
            state: Mutex::new(GateState::default()),
            changed: Condvar::new(),
        })
    }

    #[inline]
    fn is_terminated(&self) -> bool {
        self.closed_flag.load(Ordering::Acquire)
    }

    fn acquire_flight_permit(self: &Arc<Self>) -> Option<FlightPermit> {
        let mut gate = lock_unpoisoned(&self.state);
        if gate.terminating {
            return None;
        }
        gate.in_flight_tasks += 1;
        Some(FlightPermit(Arc::clone(self)))
    }

    fn take_ready_hooks(
        this: &Arc<Self>,
        gate: &mut GateState,
    ) -> Option<(Vec<TerminatedHook>, HookPermit)> {
        if !gate.terminating || gate.in_flight_tasks != 0 || gate.queued_hooks.is_empty() {
            return None;
        }
        let batch = std::mem::take(&mut gate.queued_hooks);
        gate.running_hooks += 1;
        Some((batch, HookPermit(Arc::clone(this))))
    }

    fn dispatch_ready_hooks(self: &Arc<Self>) {
        let batch = {
            let mut gate = lock_unpoisoned(&self.state);
            Self::take_ready_hooks(self, &mut gate)
        };
        if let Some((hooks, permit)) = batch {
            Self::spawn_hook_batch(hooks, permit);
        }
    }

    fn spawn_hook_batch(hooks: Vec<TerminatedHook>, permit: HookPermit) {
        GLOBAL_POOL.submit_closure(move || {
            let _guard = permit;
            for hook in hooks {
                hook.run();
            }
        });
    }
}

struct FlightPermit(Arc<QueueLifecycle>);

impl Drop for FlightPermit {
    fn drop(&mut self) {
        let ready = {
            let mut gate = lock_unpoisoned(&self.0.state);
            gate.in_flight_tasks -= 1;
            if gate.in_flight_tasks == 0 {
                self.0.changed.notify_all();
                QueueLifecycle::take_ready_hooks(&self.0, &mut gate)
            } else {
                None
            }
        };
        if let Some((hooks, permit)) = ready {
            QueueLifecycle::spawn_hook_batch(hooks, permit);
        }
    }
}

struct HookPermit(Arc<QueueLifecycle>);

impl Drop for HookPermit {
    fn drop(&mut self) {
        let mut gate = lock_unpoisoned(&self.0.state);
        gate.running_hooks -= 1;
        if gate.running_hooks == 0 {
            self.0.changed.notify_all();
        }
    }
}

struct QueuedTask {
    closure: TaskClosure,
    permit: FlightPermit,
}

impl QueuedTask {
    #[inline]
    fn belongs_to(&self, lifecycle: &Arc<QueueLifecycle>) -> bool {
        Arc::ptr_eq(&self.permit.0, lifecycle)
    }

    #[inline]
    fn is_canceled(&self) -> bool {
        self.permit.0.is_terminated()
    }

    fn finish(self, canceled: bool) {
        let QueuedTask { closure, permit } = self;
        closure.run(canceled);
        drop(permit);
    }
}

fn drain_tasks_for_lifecycle(
    deque: &mut VecDeque<QueuedTask>,
    lifecycle: &Arc<QueueLifecycle>,
) -> Vec<QueuedTask> {
    let mut removed = Vec::new();
    let count = deque.len();
    for _ in 0..count {
        if let Some(task) = deque.pop_front() {
            if task.belongs_to(lifecycle) {
                removed.push(task);
            } else {
                deque.push_back(task);
            }
        }
    }
    removed
}

// === Ports & Elastic Thread Pool ===

struct Port {
    mode: PortDispatchMode,
    queue: Mutex<VecDeque<QueuedTask>>,
    wake: Condvar,
}

impl Port {
    fn new(mode: PortDispatchMode) -> Arc<Self> {
        let port = Arc::new(Self {
            mode,
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        });
        if mode == PortDispatchMode::Serialized {
            let owned = Arc::clone(&port);
            launch_runtime_thread("xasync: serialized runner", move || {
                loop {
                    match owned.pop_with_timeout(1_000, || false) {
                        Some(task) => {
                            let canceled = task.is_canceled();
                            task.finish(canceled);
                        }
                        None if Arc::strong_count(&owned) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn push(&self, task: QueuedTask) -> Result<(), QueuedTask> {
        match self.mode {
            PortDispatchMode::Immediate => {
                if task.is_canceled() {
                    return Err(task);
                }
                task.finish(false);
                Ok(())
            }
            PortDispatchMode::ThreadPool => GLOBAL_POOL.submit(task),
            PortDispatchMode::Manual | PortDispatchMode::Serialized => {
                let mut q = lock_unpoisoned(&self.queue);
                if task.is_canceled() {
                    return Err(task);
                }
                q.push_back(task);
                drop(q);
                self.wake.notify_one();
                Ok(())
            }
        }
    }

    fn cancel_for(&self, lifecycle: &Arc<QueueLifecycle>) -> Vec<QueuedTask> {
        let mut q = lock_unpoisoned(&self.queue);
        let canceled = drain_tasks_for_lifecycle(&mut q, lifecycle);
        drop(q);
        // Broadcast after releasing lock so manual dispatchers see the terminated flag.
        self.wake.notify_all();
        canceled
    }

    fn pop_with_timeout(&self, timeout_ms: u32, stop_fn: impl Fn() -> bool) -> Option<QueuedTask> {
        let should_wait = |q: &mut VecDeque<QueuedTask>| q.is_empty() && !stop_fn();
        let guard = lock_unpoisoned(&self.queue);
        let mut q = if timeout_ms == INFINITE_TIMEOUT_MS {
            self.wake
                .wait_while(guard, should_wait)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        } else {
            let limit = Duration::from_millis(u64::from(timeout_ms));
            self.wake
                .wait_timeout_while(guard, limit, should_wait)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0
        };
        if stop_fn() {
            return None;
        }
        q.pop_front()
    }
}

enum PoolItem {
    Task(QueuedTask),
    Closure(Box<dyn FnOnce() + Send>),
}

struct PoolQueue {
    items: VecDeque<PoolItem>,
    sleeping_workers: usize,
}

/// Elastic global worker pool backing `PortDispatchMode::ThreadPool` ports,
/// non-blocking timer-wheel deliveries, deferred async work, and termination hooks.
struct GlobalWorkerPool {
    state: Mutex<PoolQueue>,
    wake: Condvar,
}

static GLOBAL_POOL: GlobalWorkerPool = GlobalWorkerPool {
    state: Mutex::new(PoolQueue {
        items: VecDeque::new(),
        sleeping_workers: 0,
    }),
    wake: Condvar::new(),
};

impl GlobalWorkerPool {
    fn submit(&'static self, task: QueuedTask) -> Result<(), QueuedTask> {
        let mut state = lock_unpoisoned(&self.state);
        if task.is_canceled() {
            return Err(task);
        }
        state.items.push_back(PoolItem::Task(task));
        if state.items.len() > state.sleeping_workers {
            launch_runtime_thread("xasync: pool worker", move || self.run_worker());
        } else {
            self.wake.notify_one();
        }
        Ok(())
    }

    fn submit_closure(&'static self, work: impl FnOnce() + Send + 'static) {
        let mut state = lock_unpoisoned(&self.state);
        state.items.push_back(PoolItem::Closure(Box::new(work)));
        if state.items.len() > state.sleeping_workers {
            launch_runtime_thread("xasync: pool worker", move || self.run_worker());
        } else {
            self.wake.notify_one();
        }
    }

    fn cancel_for(&self, lifecycle: &Arc<QueueLifecycle>) -> Vec<QueuedTask> {
        let mut state = lock_unpoisoned(&self.state);
        let mut removed = Vec::new();
        let count = state.items.len();
        for _ in 0..count {
            if let Some(item) = state.items.pop_front() {
                match item {
                    PoolItem::Task(task) if task.belongs_to(lifecycle) => removed.push(task),
                    other => state.items.push_back(other),
                }
            }
        }
        removed
    }

    fn run_worker(&self) {
        let mut state = lock_unpoisoned(&self.state);
        loop {
            while state.items.is_empty() {
                state.sleeping_workers += 1;
                state = self
                    .wake
                    .wait(state)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.sleeping_workers -= 1;
            }
            let next = state.items.pop_front();
            drop(state);
            match next {
                Some(PoolItem::Task(task)) => {
                    let canceled = task.is_canceled();
                    task.finish(canceled);
                }
                Some(PoolItem::Closure(func)) => func(),
                None => {}
            }
            state = lock_unpoisoned(&self.state);
        }
    }
}

// === Shared Min-Heap Timer Wheel (replaces 1-thread-per-delayed-callback) ===

struct ScheduledTimer {
    due_at: Instant,
    seq: u64,
    queue: Arc<Queue>,
    port_idx: u32,
    task: QueuedTask,
}

impl PartialEq for ScheduledTimer {
    fn eq(&self, other: &Self) -> bool {
        self.due_at == other.due_at && self.seq == other.seq
    }
}

impl Eq for ScheduledTimer {}

impl PartialOrd for ScheduledTimer {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScheduledTimer {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.due_at
            .cmp(&other.due_at)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

/// Telemetry snapshot for [`SharedTimerWheel`].
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TimerWheelStats {
    pub(crate) scheduled: u64,
    pub(crate) fired: u64,
    pub(crate) canceled: u64,
    pub(crate) active: usize,
    pub(crate) peak_active: usize,
}

#[derive(Default)]
struct TimerWheelState {
    heap: BinaryHeap<Reverse<ScheduledTimer>>,
    next_seq: u64,
    scheduled: u64,
    fired: u64,
    canceled: u64,
    peak_active: usize,
}

/// Single shared min-heap timer wheel worker thread managing all delayed `XTaskQueue`
/// callbacks without spawning OS threads per callback.
struct SharedTimerWheel {
    state: Mutex<TimerWheelState>,
    wake: Condvar,
}

static TIMER_WHEEL: LazyLock<Arc<SharedTimerWheel>> = LazyLock::new(|| {
    let wheel = Arc::new(SharedTimerWheel {
        state: Mutex::new(TimerWheelState::default()),
        wake: Condvar::new(),
    });
    let worker = Arc::clone(&wheel);
    launch_runtime_thread("xasync: timer wheel", move || worker.run_wheel());
    wheel
});

impl SharedTimerWheel {
    fn schedule(&self, due_at: Instant, queue: Arc<Queue>, port_idx: u32, task: QueuedTask) {
        let mut st = lock_unpoisoned(&self.state);
        if task.is_canceled() {
            drop(st);
            GLOBAL_POOL.submit_closure(move || task.finish(true));
            return;
        }
        let earlier_than_head = st
            .heap
            .peek()
            .is_none_or(|Reverse(head)| due_at < head.due_at);
        let seq = st.next_seq;
        st.next_seq = st.next_seq.wrapping_add(1);
        st.scheduled += 1;
        st.heap.push(Reverse(ScheduledTimer {
            due_at,
            seq,
            queue,
            port_idx,
            task,
        }));
        let active = st.heap.len();
        if active > st.peak_active {
            st.peak_active = active;
        }
        if earlier_than_head {
            self.wake.notify_one();
        }
    }

    fn cancel_for(&self, lifecycle: &Arc<QueueLifecycle>) -> Vec<QueuedTask> {
        let mut st = lock_unpoisoned(&self.state);
        if st.heap.is_empty() {
            return Vec::new();
        }
        let mut canceled = Vec::new();
        let mut kept = Vec::with_capacity(st.heap.len());
        while let Some(Reverse(entry)) = st.heap.pop() {
            if entry.task.belongs_to(lifecycle) {
                canceled.push(entry.task);
            } else {
                kept.push(Reverse(entry));
            }
        }
        st.heap = BinaryHeap::from(kept);
        if !canceled.is_empty() {
            st.canceled += canceled.len() as u64;
            self.wake.notify_one();
        }
        canceled
    }

    #[cfg(test)]
    fn stats(&self) -> TimerWheelStats {
        let st = lock_unpoisoned(&self.state);
        TimerWheelStats {
            scheduled: st.scheduled,
            fired: st.fired,
            canceled: st.canceled,
            active: st.heap.len(),
            peak_active: st.peak_active,
        }
    }

    fn run_wheel(&self) {
        let mut st = lock_unpoisoned(&self.state);
        loop {
            let Some(Reverse(head)) = st.heap.peek() else {
                st = self
                    .wake
                    .wait(st)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                continue;
            };
            let now = Instant::now();
            if head.due_at > now {
                let wait_for = head.due_at.saturating_duration_since(now);
                st = self
                    .wake
                    .wait_timeout(st, wait_for)
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .0;
                continue;
            }

            let mut due_batch = Vec::new();
            while st
                .heap
                .peek()
                .is_some_and(|Reverse(entry)| entry.due_at <= now)
            {
                if let Some(Reverse(entry)) = st.heap.pop() {
                    due_batch.push(entry);
                }
            }
            st.fired += due_batch.len() as u64;
            drop(st);

            for entry in due_batch {
                Self::dispatch_due(entry);
            }
            st = lock_unpoisoned(&self.state);
        }
    }

    /// Delivers an expired timer entry without EVER blocking the shared timer wheel thread:
    /// fast unmonitored non-`Immediate` ports enqueue directly; `Immediate` ports, monitored
    /// queues, and canceled tasks run on the elastic worker pool so one stalled queue cannot
    /// delay any other queue's timers.
    fn dispatch_due(entry: ScheduledTimer) {
        let ScheduledTimer {
            queue,
            port_idx,
            task,
            ..
        } = entry;
        if task.is_canceled() {
            GLOBAL_POOL.submit_closure(move || task.finish(true));
            return;
        }
        let port = &queue.ports[port_idx as usize];
        if port.mode != PortDispatchMode::Immediate && !queue.has_monitors() {
            if let Err(rejected) = port.push(task) {
                GLOBAL_POOL.submit_closure(move || rejected.finish(true));
            }
        } else {
            GLOBAL_POOL.submit_closure(move || {
                if let Err(canceled_task) = Queue::deliver_to_port(&queue, port_idx, task) {
                    canceled_task.finish(true);
                }
            });
        }
    }
}

// === Queue Handle & XTaskQueue Public Exports ===

/// Opaque `XTaskQueueHandle` payload exported to title code via `Arc::into_raw`.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<RegisteredMonitor>>,
    monitor_count: AtomicUsize,
    lifecycle: Arc<QueueLifecycle>,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Self> {
        Arc::new(Self {
            ports,
            monitors: Mutex::new(Vec::new()),
            monitor_count: AtomicUsize::new(0),
            lifecycle: QueueLifecycle::new(),
        })
    }

    #[inline]
    fn has_monitors(&self) -> bool {
        self.monitor_count.load(Ordering::Acquire) != 0
    }

    #[inline]
    fn is_terminated(&self) -> bool {
        self.lifecycle.is_terminated()
    }

    fn submit_task(
        self: &Arc<Self>,
        port_idx: u32,
        delay_ms: u32,
        closure: TaskClosure,
    ) -> HRESULT {
        if port_idx > COMPLETION_PORT {
            return E_INVALIDARG;
        }
        let Some(permit) = self.lifecycle.acquire_flight_permit() else {
            return E_ABORT;
        };
        let task = QueuedTask { closure, permit };
        if delay_ms == 0 {
            if let Err(rejected) = Self::deliver_to_port(self, port_idx, task) {
                drop(rejected);
                return E_ABORT;
            }
            return S_OK;
        }

        // Schedule on the single shared min-heap timer wheel (zero per-callback thread spawn).
        let due_at = Instant::now() + Duration::from_millis(u64::from(delay_ms));
        TIMER_WHEEL.schedule(due_at, Arc::clone(self), port_idx, task);
        S_OK
    }

    fn deliver_to_port(
        this: &Arc<Self>,
        port_idx: u32,
        task: QueuedTask,
    ) -> Result<(), QueuedTask> {
        this.ports[port_idx as usize].push(task)?;
        if !this.has_monitors() {
            return Ok(());
        }
        // Snapshot monitor list before notifying so monitors may unregister re-entrantly.
        let listeners = lock_unpoisoned(&this.monitors).clone();
        for listener in listeners {
            // SAFETY: `fn_va` came from a valid `QueueMonitorFn` supplied at registration.
            let cb: QueueMonitorFn = unsafe { std::mem::transmute(listener.fn_va) };
            cb(listener.ctx_va as *mut c_void, Arc::as_ptr(this), port_idx);
        }
        Ok(())
    }

    fn drain_owned_tasks(&self) -> (Vec<QueuedTask>, Vec<QueuedTask>) {
        let mut port_drained = Vec::new();
        let mut uses_pool = false;
        for port in &self.ports {
            if port.mode == PortDispatchMode::ThreadPool {
                uses_pool = true;
            }
            port_drained.extend(port.cancel_for(&self.lifecycle));
        }
        if uses_pool {
            port_drained.extend(GLOBAL_POOL.cancel_for(&self.lifecycle));
        }
        let timer_drained = TIMER_WHEEL.cancel_for(&self.lifecycle);
        (port_drained, timer_drained)
    }
}

/// Process-default task queue state: `None` lazily creates a thread-pool pair on first use;
/// `Some(None)` records an explicit clear via `XTaskQueueSetCurrentProcessTaskQueue(NULL)`.
static PROCESS_DEFAULT_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn obtain_process_queue() -> Option<Arc<Queue>> {
    lock_unpoisoned(&PROCESS_DEFAULT_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(PortDispatchMode::ThreadPool),
                Port::new(PortDispatchMode::ThreadPool),
            ]))
        })
        .clone()
}

fn retain_queue(raw_handle: *const Queue) -> Option<Arc<Queue>> {
    if raw_handle.is_null() {
        return obtain_process_queue();
    }
    // SAFETY: Non-null handle is an active `Arc::into_raw` pointer managed by `XTaskQueue*`.
    unsafe {
        Arc::increment_strong_count(raw_handle);
        Some(Arc::from_raw(raw_handle))
    }
}

pub fn XTaskQueueCreate(
    work_mode: u32,
    completion_mode: u32,
    out_queue: *mut *const Queue,
) -> HRESULT {
    let (Some(w_mode), Some(c_mode)) = (
        PortDispatchMode::from_abi(work_mode),
        PortDispatchMode::from_abi(completion_mode),
    ) else {
        return E_INVALIDARG;
    };
    if out_queue.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(w_mode), Port::new(c_mode)]);
    // SAFETY: `out_queue` verified non-null.
    unsafe { out_queue.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueGetPort(
    queue_handle: *const Queue,
    port_id: u32,
    out_port: *mut *const c_void,
) -> HRESULT {
    let Some(queue) = retain_queue(queue_handle) else {
        return E_INVALIDARG;
    };
    if port_id > COMPLETION_PORT || out_port.is_null() {
        return E_INVALIDARG;
    }
    let port_ptr = Arc::as_ptr(&queue.ports[port_id as usize]).cast();
    // SAFETY: `out_port` verified non-null.
    unsafe { out_port.write(port_ptr) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work_port: *const c_void,
    completion_port: *const c_void,
    out_queue: *mut *const Queue,
) -> HRESULT {
    if work_port.is_null() || completion_port.is_null() || out_queue.is_null() {
        return E_INVALIDARG;
    }
    let retain_port = |raw: *const c_void| {
        let typed = raw.cast::<Port>();
        // SAFETY: `raw` is a live `Arc<Port>` pointer handed out by `XTaskQueueGetPort`.
        unsafe {
            Arc::increment_strong_count(typed);
            Arc::from_raw(typed)
        }
    };
    let composite = Queue::new([retain_port(work_port), retain_port(completion_port)]);
    // SAFETY: `out_queue` verified non-null.
    unsafe { out_queue.write(Arc::into_raw(composite)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(
    source_handle: *const Queue,
    out_duplicate: *mut *const Queue,
) -> HRESULT {
    if out_duplicate.is_null() {
        return E_INVALIDARG;
    }
    let Some(queue) = retain_queue(source_handle) else {
        return E_INVALIDARG;
    };
    // SAFETY: `out_duplicate` verified non-null.
    unsafe { out_duplicate.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueCloseHandle(queue_handle: *const Queue) {
    if !queue_handle.is_null() {
        // SAFETY: Releases one handle reference previously created with `Arc::into_raw`.
        unsafe { Arc::decrement_strong_count(queue_handle) };
    }
}

pub fn XTaskQueueDispatch(queue_handle: *const Queue, port_id: u32, timeout_ms: u32) -> bool {
    let Some(queue) = retain_queue(queue_handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port_id as usize) else {
        return false;
    };
    if port.mode != PortDispatchMode::Manual || queue.is_terminated() {
        return false;
    }
    let Some(task) = port.pop_with_timeout(timeout_ms, || queue.is_terminated()) else {
        return false;
    };
    let canceled = task.is_canceled();
    task.finish(canceled);
    true
}

pub fn XTaskQueueSubmitDelayedCallback(
    queue_handle: *const Queue,
    port_id: u32,
    delay_ms: u32,
    callback_ctx: *mut c_void,
    callback_fn: Option<TaskCallbackFn>,
) -> HRESULT {
    let (Some(queue), Some(cb)) = (retain_queue(queue_handle), callback_fn) else {
        return E_INVALIDARG;
    };
    queue.submit_task(port_id, delay_ms, TaskClosure::new(callback_ctx, cb))
}

/// Terminates `queue_handle`, rejecting subsequent submissions, canceling queued/delayed
/// callbacks belonging to this queue, and running `callback_fn` once in-flight work finishes.
pub fn XTaskQueueTerminate(
    queue_handle: *const Queue,
    wait_for_drain: bool,
    callback_ctx: *mut c_void,
    callback_fn: Option<QueueTerminatedFn>,
) -> HRESULT {
    let Some(queue) = retain_queue(queue_handle) else {
        return E_INVALIDARG;
    };
    let mut hook = callback_fn.map(|cb| TerminatedHook::new(callback_ctx, cb));
    let lifecycle = Arc::clone(&queue.lifecycle);
    {
        let mut gate = lock_unpoisoned(&lifecycle.state);
        gate.terminating = true;
        lifecycle.closed_flag.store(true, Ordering::Release);
        if !wait_for_drain && let Some(async_hook) = hook.take() {
            gate.queued_hooks.push(async_hook);
        }
        lifecycle.changed.notify_all();
    }

    let (canceled_port_tasks, canceled_timer_tasks) = queue.drain_owned_tasks();
    // Run canceled delayed callbacks off the terminating caller thread via `GLOBAL_POOL`
    // while `FlightPermit` keeps `wait=true` waiting until every canceled callback completes
    // before the termination hook executes.
    for timer_task in canceled_timer_tasks {
        GLOBAL_POOL.submit_closure(move || timer_task.finish(true));
    }
    if !wait_for_drain {
        if !canceled_port_tasks.is_empty() {
            GLOBAL_POOL.submit_closure(move || {
                for task in canceled_port_tasks {
                    task.finish(true);
                }
            });
        }
        lifecycle.dispatch_ready_hooks();
        return S_OK;
    }

    for task in canceled_port_tasks {
        task.finish(true);
    }
    lifecycle.dispatch_ready_hooks();

    let caller_hook = {
        let locked = lock_unpoisoned(&lifecycle.state);
        let mut gate = lifecycle
            .changed
            .wait_while(locked, |g| {
                g.in_flight_tasks > 0 || g.running_hooks > 0 || !g.queued_hooks.is_empty()
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        hook.map(|h| {
            gate.running_hooks += 1;
            (h, HookPermit(Arc::clone(&lifecycle)))
        })
    };
    if let Some((h, permit)) = caller_hook {
        h.run();
        drop(permit);
    }
    S_OK
}

static MONITOR_TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    queue_handle: *const Queue,
    callback_ctx: *mut c_void,
    monitor_fn: Option<QueueMonitorFn>,
    out_token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(cb)) = (retain_queue(queue_handle), monitor_fn) else {
        return E_INVALIDARG;
    };
    if out_token.is_null() {
        return E_INVALIDARG;
    }
    let token = MONITOR_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut monitors = lock_unpoisoned(&queue.monitors);
    monitors.push(RegisteredMonitor {
        token,
        ctx_va: callback_ctx as usize,
        fn_va: cb as usize,
    });
    queue.monitor_count.store(monitors.len(), Ordering::Release);
    drop(monitors);
    // SAFETY: `out_token` verified non-null.
    unsafe { out_token.write(token) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(queue_handle: *const Queue, token: u64) {
    if let Some(queue) = retain_queue(queue_handle) {
        let mut monitors = lock_unpoisoned(&queue.monitors);
        monitors.retain(|entry| entry.token != token);
        queue.monitor_count.store(monitors.len(), Ordering::Release);
    }
}

pub fn XTaskQueueGetCurrentProcessTaskQueue(out_queue: *mut *const Queue) -> bool {
    let current = obtain_process_queue();
    if !out_queue.is_null() {
        let raw = current
            .as_ref()
            .map_or(std::ptr::null(), |q| Arc::into_raw(Arc::clone(q)));
        // SAFETY: `out_queue` verified non-null.
        unsafe { out_queue.write(raw) };
    }
    current.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(queue_handle: *const Queue) {
    let updated = (!queue_handle.is_null())
        .then(|| retain_queue(queue_handle))
        .flatten();
    *lock_unpoisoned(&PROCESS_DEFAULT_QUEUE) = Some(updated);
}

// === XAsync Block Layout & Provider Engine ===

type RawPtr = *mut c_void;

/// Console `XAsyncBlock` C-ABI structure.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: RawPtr,
    pub callback: Option<AsyncCompletionFn>,
    /// Internal runtime storage: `[reserved, atomic status HRESULT, atomic payload size, reserved]`.
    pub internal: [usize; 4],
}

const _: () = assert!(size_of::<AsyncBlock>() == 7 * size_of::<usize>());

/// Console `XAsyncProviderData` C-ABI structure.
#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: RawPtr,
    pub context: RawPtr,
}

const _: () = assert!(size_of::<ProviderData>() == 4 * size_of::<usize>());

const PROVIDER_OP_BEGIN: u32 = 0;
const PROVIDER_OP_DO_WORK: u32 = 1;
const PROVIDER_OP_GET_RESULT: u32 = 2;
const PROVIDER_OP_CANCEL: u32 = 3;
const PROVIDER_OP_CLEANUP: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AsyncPhase {
    Pending,
    Finalizing,
    Published(HRESULT),
}

struct AsyncOperation {
    provider_fn: AsyncProviderFn,
    ctx_va: usize,
    id_va: usize,
    phase: Mutex<AsyncPhase>,
    published_cv: Condvar,
}

impl AsyncOperation {
    fn dispatch_op(
        &self,
        op_code: u32,
        block: *mut AsyncBlock,
        buf_len: usize,
        buf_ptr: *mut c_void,
    ) -> HRESULT {
        let args = ProviderData {
            block,
            buffer_size: buf_len,
            buffer: buf_ptr,
            context: self.ctx_va as *mut c_void,
        };
        (self.provider_fn)(op_code, &args)
    }
}

/// 16-way sharded registry of in-flight/unclaimed `AsyncBlock` operations keyed by block address.
///
/// Sharding slashes cross-core mutex contention on concurrent `XAsyncBegin`/`XAsyncComplete`/
/// `XAsyncGetStatus`/`XAsyncGetResult` calls while strictly preserving the per-block lock order
/// invariant: always acquire the block's shard before `AsyncOperation::phase`.
const LIVE_OP_SHARDS: usize = 16;

static LIVE_OPERATIONS: LazyLock<[Mutex<HashMap<usize, Arc<AsyncOperation>>>; LIVE_OP_SHARDS]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::new(HashMap::new())));

#[inline]
fn live_ops_shard(block_va: usize) -> &'static Mutex<HashMap<usize, Arc<AsyncOperation>>> {
    let idx = (block_va >> 6) & (LIVE_OP_SHARDS - 1);
    &LIVE_OPERATIONS[idx]
}

fn find_operation(block: *mut AsyncBlock) -> Option<Arc<AsyncOperation>> {
    let key = block as usize;
    lock_unpoisoned(live_ops_shard(key)).get(&key).cloned()
}

fn block_status_and_size(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: `block` points to a live `AsyncBlock`; `internal[1]` and `internal[2]` are runtime-owned.
    unsafe {
        let words = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*words.add(1), &*words.add(2))
    }
}

#[inline]
fn load_block_hresult(block: *mut AsyncBlock) -> HRESULT {
    block_status_and_size(block).0.load(Ordering::Acquire) as u32 as i32
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    provider_ctx: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider_fn: Option<AsyncProviderFn>,
) -> HRESULT {
    let Some(provider_cb) = provider_fn else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    let op = Arc::new(AsyncOperation {
        provider_fn: provider_cb,
        ctx_va: provider_ctx as usize,
        id_va: identity as usize,
        phase: Mutex::new(AsyncPhase::Pending),
        published_cv: Condvar::new(),
    });
    {
        let key = block as usize;
        let mut table = lock_unpoisoned(live_ops_shard(key));
        if table.contains_key(&key) {
            return E_INVALIDARG;
        }
        let (status_word, size_word) = block_status_and_size(block);
        status_word.store(E_PENDING as u32 as usize, Ordering::Release);
        size_word.store(0, Ordering::Release);
        table.insert(key, Arc::clone(&op));
    }

    let hr = op.dispatch_op(PROVIDER_OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        XAsyncComplete(block, hr, 0);
    }
    S_OK
}

pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    extern "system" fn execute_provider_work(raw_block: *mut c_void, canceled: bool) {
        let blk = raw_block.cast::<AsyncBlock>();
        let Some(op) = find_operation(blk) else {
            return;
        };
        let hr = if canceled {
            E_ABORT
        } else {
            op.dispatch_op(PROVIDER_OP_DO_WORK, blk, 0, std::ptr::null_mut())
        };
        if hr != E_PENDING {
            XAsyncComplete(blk, hr, 0);
        }
    }

    if block.is_null() || find_operation(block).is_none() {
        return E_INVALIDARG;
    }
    // SAFETY: `block` is live and registered in `LIVE_OPERATIONS`.
    let target_queue = unsafe { (*block).queue };
    let Some(queue) = retain_queue(target_queue) else {
        return E_INVALIDARG;
    };
    queue.submit_task(
        WORK_PORT,
        delay_ms,
        TaskClosure::new(block.cast(), execute_provider_work),
    )
}

pub fn XAsyncComplete(block: *mut AsyncBlock, hr: HRESULT, result_bytes: usize) {
    if let Some(op) = find_operation(block) {
        publish_completion(op, block, hr, result_bytes);
    }
}

/// Completes `block` only if its active entry still matches `expected_ctx_va`,
/// preventing a canceled background worker from touching a reused `AsyncBlock`.
fn complete_if_context_matches(
    block: *mut AsyncBlock,
    expected_ctx_va: usize,
    hr: HRESULT,
    result_bytes: usize,
) {
    if let Some(op) = find_operation(block)
        && op.ctx_va == expected_ctx_va
    {
        publish_completion(op, block, hr, result_bytes);
    }
}

fn publish_completion(
    op: Arc<AsyncOperation>,
    block: *mut AsyncBlock,
    hr: HRESULT,
    result_bytes: usize,
) {
    extern "system" fn run_completion_cb(raw_block: *mut c_void, _canceled: bool) {
        let blk = raw_block.cast::<AsyncBlock>();
        // SAFETY: Caller keeps `block` alive through its completion routine.
        if let Some(cb) = unsafe { (*blk).callback } {
            cb(blk);
        }
    }

    if hr == E_PENDING {
        return;
    }
    {
        let mut phase = lock_unpoisoned(&op.phase);
        if *phase != AsyncPhase::Pending {
            return;
        }
        *phase = AsyncPhase::Finalizing;
    }

    // Snapshot queue handle and callback while status is still `E_PENDING` so the
    // title cannot recycle `block` before publication completes.
    // SAFETY: `block` remains live until terminal HRESULT is stored below.
    let (queue_handle, completion_cb) = unsafe { ((*block).queue, (*block).callback) };
    let (status_word, size_word) = block_status_and_size(block);
    let drop_entry_now = hr < 0 || result_bytes == 0;
    if drop_entry_now {
        // Run cleanup unlocked to permit re-entrant status checks while keeping `E_PENDING`.
        op.dispatch_op(PROVIDER_OP_CLEANUP, block, 0, std::ptr::null_mut());
    }

    {
        let key = block as usize;
        let mut table = lock_unpoisoned(live_ops_shard(key));
        let mut phase = lock_unpoisoned(&op.phase);
        if drop_entry_now
            && table
                .get(&key)
                .is_some_and(|existing| Arc::ptr_eq(existing, &op))
        {
            table.remove(&key);
        }
        size_word.store(result_bytes, Ordering::Release);
        status_word.store(hr as u32 as usize, Ordering::Release);
        *phase = AsyncPhase::Published(hr);
        op.published_cv.notify_all();
    }

    if completion_cb.is_some() {
        let closure = TaskClosure::new(block.cast(), run_completion_cb);
        let dispatched = retain_queue(queue_handle)
            .is_some_and(|q| q.submit_task(COMPLETION_PORT, 0, closure) == S_OK);
        if !dispatched {
            closure.run(true);
        }
    }
}

pub fn XAsyncGetStatus(block: *mut AsyncBlock, should_wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if should_wait && let Some(op) = find_operation(block) {
        let guard = lock_unpoisoned(&op.phase);
        let _done = op
            .published_cv
            .wait_while(guard, |state| !matches!(*state, AsyncPhase::Published(_)));
    }
    load_block_hresult(block)
}

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out_size: *mut usize) -> HRESULT {
    if block.is_null() || out_size.is_null() {
        return E_INVALIDARG;
    }
    let hr = load_block_hresult(block);
    if hr >= 0 {
        let bytes = block_status_and_size(block).1.load(Ordering::Acquire);
        // SAFETY: `out_size` verified non-null.
        unsafe { out_size.write(bytes) };
    }
    hr
}

pub fn XAsyncCancel(block: *mut AsyncBlock) {
    let Some(op) = find_operation(block) else {
        return;
    };
    if *lock_unpoisoned(&op.phase) != AsyncPhase::Pending {
        return;
    }
    op.dispatch_op(PROVIDER_OP_CANCEL, block, 0, std::ptr::null_mut());
    publish_completion(op, block, E_ABORT, 0);
}

pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buf_capacity: usize,
    out_buf: *mut c_void,
    out_written: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = load_block_hresult(block);
    let payload_len = block_status_and_size(block).1.load(Ordering::Acquire);
    if hr < 0 || payload_len == 0 {
        if hr >= 0 && !out_written.is_null() {
            // SAFETY: `out_written` verified non-null.
            unsafe { out_written.write(0) };
        }
        return hr;
    }

    // Atomically validate identity/buffer and claim the operation so concurrent
    // callers cannot double-consume while retriable errors leave the result intact.
    let claimed = {
        let key = block as usize;
        let mut table = lock_unpoisoned(live_ops_shard(key));
        let Some(op) = table.get(&key) else {
            return E_ILLEGAL_METHOD_CALL;
        };
        if op.id_va != identity as usize {
            return E_INVALIDARG;
        }
        if buf_capacity < payload_len || out_buf.is_null() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        match table.remove(&key) {
            Some(entry) => entry,
            None => return E_ILLEGAL_METHOD_CALL,
        }
    };

    let fetch_hr = claimed.dispatch_op(PROVIDER_OP_GET_RESULT, block, buf_capacity, out_buf);
    if !out_written.is_null() {
        // SAFETY: `out_written` verified non-null.
        unsafe { out_written.write(payload_len) };
    }
    claimed.dispatch_op(PROVIDER_OP_CLEANUP, block, 0, std::ptr::null_mut());
    fetch_hr
}

// === HLE Async Provider Helpers ===

/// Immediately completes an `AsyncBlock` with a status code and zero payload bytes.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    let outcome = if hr < 0 { Err(hr) } else { Ok(Vec::new()) };
    finished_with(block, identity, outcome)
}

/// Immediately completes an `AsyncBlock` with an optional byte payload or error HRESULT.
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    outcome: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type StaticOutcome = Result<Vec<u8>, HRESULT>;

    extern "system" fn immediate_result_provider(
        op_code: u32,
        data_ptr: *const ProviderData,
    ) -> HRESULT {
        // SAFETY: Runtime passes a valid `ProviderData` carrying our boxed `StaticOutcome`.
        let data = unsafe { &*data_ptr };
        let boxed_ptr = data.context.cast::<StaticOutcome>();
        match op_code {
            PROVIDER_OP_BEGIN => {
                // SAFETY: `boxed_ptr` remains owned until `PROVIDER_OP_CLEANUP`.
                let (hr, len) = match unsafe { &*boxed_ptr } {
                    Ok(payload) => (S_OK, payload.len()),
                    Err(err_hr) => (*err_hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            PROVIDER_OP_GET_RESULT => {
                // SAFETY: Buffer size validated by `XAsyncGetResult`; payload lives until cleanup.
                unsafe {
                    if let Ok(payload) = &*boxed_ptr {
                        std::ptr::copy_nonoverlapping(
                            payload.as_ptr(),
                            data.buffer.cast::<u8>(),
                            payload.len(),
                        );
                    }
                }
            }
            PROVIDER_OP_CLEANUP => {
                // SAFETY: Consumes the `Box::into_raw` allocation created in `finished_with`.
                drop(unsafe { Box::from_raw(boxed_ptr) });
            }
            _ => {}
        }
        S_OK
    }

    let raw_outcome = Box::into_raw(Box::new(outcome));
    let begin_hr = XAsyncBegin(
        block,
        raw_outcome.cast(),
        identity,
        std::ptr::null(),
        Some(immediate_result_provider),
    );
    if begin_hr < 0 {
        // SAFETY: `XAsyncBegin` rejected the block so cleanup will never fire.
        drop(unsafe { Box::from_raw(raw_outcome) });
    }
    begin_hr
}

/// Runs `work` asynchronously on the elastic worker pool and publishes its result
/// safely against cancellation and `AsyncBlock` reuse (zero per-call OS thread spawn).
pub fn pending_with<F>(block: *mut AsyncBlock, identity: *const c_void, work: F) -> HRESULT
where
    F: FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
{
    match begin_external(block, identity) {
        Ok(completion) => {
            GLOBAL_POOL.submit_closure(move || {
                completion.complete(work());
            });
            S_OK
        }
        Err(hr) => hr,
    }
}

struct ExternalHandle {
    result_bytes: Mutex<Option<Vec<u8>>>,
    cleaned_up: AtomicBool,
}

/// Safe completion handle returned by [`begin_external`] allowing an existing
/// dedicated service worker (such as `pegasus-save-io`) to publish completion
/// directly into an `AsyncBlock` without spawning an extra waiter thread.
pub struct ExternalAsyncCompletion {
    block_va: usize,
    expected_ctx: usize,
    handle: Arc<ExternalHandle>,
    completed: bool,
}

impl ExternalAsyncCompletion {
    /// Publishes `outcome` to the associated `AsyncBlock` unless it was already
    /// canceled/cleaned up (immune to `AsyncBlock` reuse after cancellation).
    pub fn complete(mut self, outcome: Result<Vec<u8>, HRESULT>) {
        self.completed = true;
        if self.handle.cleaned_up.load(Ordering::Acquire) {
            return;
        }
        let (hr, byte_len) = match outcome {
            Ok(bytes) => {
                let len = bytes.len();
                *lock_unpoisoned(&self.handle.result_bytes) = Some(bytes);
                (S_OK, len)
            }
            Err(err_hr) => (err_hr, 0),
        };
        complete_if_context_matches(
            self.block_va as *mut AsyncBlock,
            self.expected_ctx,
            hr,
            byte_len,
        );
    }
}

impl Drop for ExternalAsyncCompletion {
    fn drop(&mut self) {
        if !self.completed && !self.handle.cleaned_up.load(Ordering::Acquire) {
            complete_if_context_matches(
                self.block_va as *mut AsyncBlock,
                self.expected_ctx,
                E_ABORT,
                0,
            );
        }
    }
}

/// Begins an external async operation on `block` whose completion will be published
/// later by an external worker thread via [`ExternalAsyncCompletion::complete`].
pub fn begin_external(
    block: *mut AsyncBlock,
    identity: *const c_void,
) -> Result<ExternalAsyncCompletion, HRESULT> {
    extern "system" fn external_provider(op_code: u32, data_ptr: *const ProviderData) -> HRESULT {
        // SAFETY: Runtime passes a valid `ProviderData` carrying `Arc<ExternalHandle>`.
        let data = unsafe { &*data_ptr };
        let handle_ptr = data.context.cast::<ExternalHandle>();
        match op_code {
            PROVIDER_OP_GET_RESULT => {
                // SAFETY: Caller buffer validated by `XAsyncGetResult`; `handle_ptr` alive until cleanup.
                let guard = lock_unpoisoned(unsafe { &(*handle_ptr).result_bytes });
                if let Some(bytes) = guard.as_deref() {
                    // SAFETY: Output buffer capacity >= `bytes.len()`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            data.buffer.cast::<u8>(),
                            bytes.len(),
                        );
                    }
                }
            }
            PROVIDER_OP_CLEANUP => {
                // SAFETY: Consumes the `Arc` ownership handed to `XAsyncBegin`.
                let owned = unsafe { Arc::from_raw(handle_ptr.cast_const()) };
                owned.cleaned_up.store(true, Ordering::Release);
            }
            _ => {}
        }
        S_OK
    }

    let handle = Arc::new(ExternalHandle {
        result_bytes: Mutex::new(None),
        cleaned_up: AtomicBool::new(false),
    });
    let expected_ctx = Arc::as_ptr(&handle) as usize;
    let raw_for_provider = Arc::into_raw(Arc::clone(&handle));
    let begin_hr = XAsyncBegin(
        block,
        raw_for_provider.cast_mut().cast(),
        identity,
        std::ptr::null(),
        Some(external_provider),
    );
    if begin_hr < 0 {
        // SAFETY: `XAsyncBegin` rejected the block; release provider's strong ref.
        drop(unsafe { Arc::from_raw(raw_for_provider) });
        return Err(begin_hr);
    }
    Ok(ExternalAsyncCompletion {
        block_va: block as usize,
        expected_ctx,
        handle,
        completed: false,
    })
}

/// Copies a typed result struct out of a completed `AsyncBlock`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out_value: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out_value.cast(),
        std::ptr::null_mut(),
    )
}

/// Serializes any `Copy` ABI value into an owned byte vector for `finished_with`/`pending_with`.
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    let ptr = (&raw const value).cast::<u8>();
    // SAFETY: `T: Copy` has a valid `size_of::<T>()`-byte memory representation.
    unsafe { std::slice::from_raw_parts(ptr, size_of::<T>()) }.to_vec()
}

pub fn XAsyncRun(block: *mut AsyncBlock, work_fn: Option<AsyncWorkFn>) -> HRESULT {
    extern "system" fn run_work_provider(op_code: u32, data_ptr: *const ProviderData) -> HRESULT {
        // SAFETY: Runtime passes a valid `ProviderData` pointer.
        let data = unsafe { &*data_ptr };
        match op_code {
            PROVIDER_OP_BEGIN => XAsyncSchedule(data.block, 0),
            PROVIDER_OP_DO_WORK => {
                // SAFETY: `context` holds the `AsyncWorkFn` passed to `XAsyncRun`.
                let callback: AsyncWorkFn = unsafe { std::mem::transmute(data.context) };
                callback(data.block)
            }
            _ => S_OK,
        }
    }

    let Some(cb) = work_fn else {
        return E_INVALIDARG;
    };
    XAsyncBegin(
        block,
        cb as *mut c_void,
        XAsyncRun as *const c_void,
        std::ptr::null(),
        Some(run_work_provider),
    )
}

// === COM Interface Table Exposed via `QueryApiImpl` ===

mod com_bridge {
    use super::*;

    type ComThis = *const Object;

    extern "system" fn abi_get_status(_: ComThis, blk: *mut AsyncBlock, wait: u8) -> HRESULT {
        XAsyncGetStatus(blk, wait != 0)
    }
    extern "system" fn abi_get_result_size(
        _: ComThis,
        blk: *mut AsyncBlock,
        out_len: *mut usize,
    ) -> HRESULT {
        XAsyncGetResultSize(blk, out_len)
    }
    extern "system" fn abi_cancel(_: ComThis, blk: *mut AsyncBlock) {
        XAsyncCancel(blk);
    }
    extern "system" fn abi_run(
        _: ComThis,
        blk: *mut AsyncBlock,
        work: Option<AsyncWorkFn>,
    ) -> HRESULT {
        XAsyncRun(blk, work)
    }
    extern "system" fn abi_begin(
        _: ComThis,
        blk: *mut AsyncBlock,
        ctx: *mut c_void,
        id: *const c_void,
        id_name: *const u8,
        provider: Option<AsyncProviderFn>,
    ) -> HRESULT {
        XAsyncBegin(blk, ctx, id, id_name, provider)
    }
    extern "system" fn abi_schedule(_: ComThis, blk: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
        XAsyncSchedule(blk, delay_ms)
    }
    extern "system" fn abi_complete(_: ComThis, blk: *mut AsyncBlock, hr: HRESULT, size: usize) {
        XAsyncComplete(blk, hr, size);
    }
    extern "system" fn abi_get_result(
        _: ComThis,
        blk: *mut AsyncBlock,
        id: *const c_void,
        cap: usize,
        buf: *mut c_void,
        used: *mut usize,
    ) -> HRESULT {
        XAsyncGetResult(blk, id, cap, buf, used)
    }
    extern "system" fn abi_queue_create(
        _: ComThis,
        work_mode: u32,
        comp_mode: u32,
        out: *mut *const Queue,
    ) -> HRESULT {
        XTaskQueueCreate(work_mode, comp_mode, out)
    }
    extern "system" fn abi_queue_create_composite(
        _: ComThis,
        work_port: *const c_void,
        comp_port: *const c_void,
        out: *mut *const Queue,
    ) -> HRESULT {
        XTaskQueueCreateComposite(work_port, comp_port, out)
    }
    extern "system" fn abi_queue_get_port(
        _: ComThis,
        queue: *const Queue,
        port: u32,
        out: *mut *const c_void,
    ) -> HRESULT {
        XTaskQueueGetPort(queue, port, out)
    }
    extern "system" fn abi_queue_duplicate(
        _: ComThis,
        queue: *const Queue,
        out: *mut *const Queue,
    ) -> HRESULT {
        XTaskQueueDuplicateHandle(queue, out)
    }
    extern "system" fn abi_queue_dispatch(
        _: ComThis,
        queue: *const Queue,
        port: u32,
        timeout_ms: u32,
    ) -> bool {
        XTaskQueueDispatch(queue, port, timeout_ms)
    }
    extern "system" fn abi_queue_close(_: ComThis, queue: *const Queue) {
        XTaskQueueCloseHandle(queue);
    }
    extern "system" fn abi_queue_submit(
        _: ComThis,
        queue: *const Queue,
        port: u32,
        ctx: *mut c_void,
        cb: Option<TaskCallbackFn>,
    ) -> HRESULT {
        XTaskQueueSubmitDelayedCallback(queue, port, 0, ctx, cb)
    }
    extern "system" fn abi_queue_submit_delayed(
        _: ComThis,
        queue: *const Queue,
        port: u32,
        delay_ms: u32,
        ctx: *mut c_void,
        cb: Option<TaskCallbackFn>,
    ) -> HRESULT {
        XTaskQueueSubmitDelayedCallback(queue, port, delay_ms, ctx, cb)
    }
    extern "system" fn abi_queue_terminate(
        _: ComThis,
        queue: *const Queue,
        wait: u8,
        ctx: *mut c_void,
        cb: Option<QueueTerminatedFn>,
    ) -> HRESULT {
        XTaskQueueTerminate(queue, wait != 0, ctx, cb)
    }
    extern "system" fn abi_queue_register_monitor(
        _: ComThis,
        queue: *const Queue,
        ctx: *mut c_void,
        cb: Option<QueueMonitorFn>,
        token: *mut u64,
    ) -> HRESULT {
        XTaskQueueRegisterMonitor(queue, ctx, cb, token)
    }
    extern "system" fn abi_queue_unregister_monitor(_: ComThis, queue: *const Queue, token: u64) {
        XTaskQueueUnregisterMonitor(queue, token);
    }
    extern "system" fn abi_get_process_queue(_: ComThis, out: *mut *const Queue) -> bool {
        XTaskQueueGetCurrentProcessTaskQueue(out)
    }
    extern "system" fn abi_set_process_queue(_: ComThis, queue: *const Queue) {
        XTaskQueueSetCurrentProcessTaskQueue(queue);
    }
    extern "system" fn abi_noop_thread_check(_: ComThis) {}

    pub(super) static TASK_QUEUE_VTABLE: Methods<31> = Methods([
        missing::<0> as *const (),                 // 0x00 QueryInterface
        add_ref as *const (),                      // 0x08 AddRef
        add_ref as *const (),                      // 0x10 Release
        abi_get_status as *const (),               // 0x18 XAsyncGetStatus
        abi_get_result_size as *const (),          // 0x20 XAsyncGetResultSize
        abi_cancel as *const (),                   // 0x28 XAsyncCancel
        abi_run as *const (),                      // 0x30 XAsyncRun
        abi_begin as *const (),                    // 0x38 XAsyncBegin
        missing::<8> as *const (),                 // 0x40 reserved
        abi_schedule as *const (),                 // 0x48 XAsyncSchedule
        abi_complete as *const (),                 // 0x50 XAsyncComplete
        abi_get_result as *const (),               // 0x58 XAsyncGetResult
        abi_queue_create as *const (),             // 0x60 XTaskQueueCreate
        abi_queue_create_composite as *const (),   // 0x68 XTaskQueueCreateComposite
        abi_queue_get_port as *const (),           // 0x70 XTaskQueueGetPort
        abi_queue_duplicate as *const (),          // 0x78 XTaskQueueDuplicateHandle
        abi_queue_dispatch as *const (),           // 0x80 XTaskQueueDispatch
        abi_queue_close as *const (),              // 0x88 XTaskQueueCloseHandle
        abi_queue_submit as *const (),             // 0x90 XTaskQueueSubmitCallback
        abi_queue_submit_delayed as *const (),     // 0x98 XTaskQueueSubmitDelayedCallback
        missing::<20> as *const (),                // 0xA0 reserved
        missing::<21> as *const (),                // 0xA8 reserved
        abi_queue_terminate as *const (),          // 0xB0 XTaskQueueTerminate
        abi_queue_register_monitor as *const (),   // 0xB8 XTaskQueueRegisterMonitor
        abi_queue_unregister_monitor as *const (), // 0xC0 XTaskQueueUnregisterMonitor
        abi_get_process_queue as *const (),        // 0xC8 XTaskQueueGetCurrentProcessTaskQueue
        abi_set_process_queue as *const (),        // 0xD0 XTaskQueueSetCurrentProcessTaskQueue
        missing::<27> as *const (),                // 0xD8 reserved
        missing::<28> as *const (),                // 0xE0 reserved
        abi_noop_thread_check as *const (),        // 0xE8 thread check
        missing::<30> as *const (),                // 0xF0 reserved
    ]);
}

pub static OBJECT: Object = Object::new("task queue", &com_bridge::TASK_QUEUE_VTABLE);

pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

#[cfg(test)]
mod xasync_tests {
    use super::*;
    use std::sync::mpsc::{Receiver, Sender, channel};

    struct BlockingFixture {
        entered: Mutex<Option<Sender<()>>>,
        unblock: Mutex<Option<Receiver<()>>>,
        finished: Mutex<Option<Sender<()>>>,
        log: Mutex<Vec<&'static str>>,
        recorded_on: Mutex<Option<std::thread::ThreadId>>,
    }

    impl BlockingFixture {
        fn new() -> (Arc<Self>, Receiver<()>, Sender<()>, Receiver<()>) {
            let (e_tx, e_rx) = channel();
            let (u_tx, u_rx) = channel();
            let (f_tx, f_rx) = channel();
            let fx = Arc::new(Self {
                entered: Mutex::new(Some(e_tx)),
                unblock: Mutex::new(Some(u_rx)),
                finished: Mutex::new(Some(f_tx)),
                log: Mutex::new(Vec::new()),
                recorded_on: Mutex::new(None),
            });
            (fx, e_rx, u_tx, f_rx)
        }

        fn signal_entered(&self) {
            let sender = lock_unpoisoned(&self.entered).take();
            if let Some(sender) = sender {
                sender.send(()).ok();
            }
        }

        fn wait_unblock(&self) {
            let receiver = lock_unpoisoned(&self.unblock).take();
            if let Some(receiver) = receiver {
                receiver.recv().ok();
            }
        }

        fn signal_finished(&self) {
            let sender = lock_unpoisoned(&self.finished).take();
            if let Some(sender) = sender {
                sender.send(()).ok();
            }
        }

        fn record(&self, tag: &'static str) {
            lock_unpoisoned(&self.log).push(tag);
            *lock_unpoisoned(&self.recorded_on) = Some(std::thread::current().id());
        }
    }

    fn new_queue(work_mode: u32, comp_mode: u32) -> *const Queue {
        let mut handle = std::ptr::null();
        assert_eq!(XTaskQueueCreate(work_mode, comp_mode, &mut handle), S_OK);
        assert!(!handle.is_null());
        handle
    }

    fn empty_block(q: *const Queue) -> Box<AsyncBlock> {
        Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        })
    }

    fn wait_weak_gone<T>(weak: &std::sync::Weak<T>, limit: Duration) {
        let stop = Instant::now() + limit;
        while weak.upgrade().is_some() && Instant::now() < stop {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            weak.upgrade().is_none(),
            "expected strong references to drop"
        );
    }

    #[test]
    fn canceled_pending_with_worker_cannot_corrupt_reused_async_block() {
        let q = new_queue(0, 0);
        let mut blk = empty_block(q);
        let (go1_tx, go1_rx) = channel::<()>();
        let (ran1_tx, ran1_rx) = channel::<()>();
        let id_first = 0xA001usize as *const c_void;
        let id_second = 0xA002usize as *const c_void;

        assert_eq!(
            pending_with(&mut *blk, id_first, move || {
                let _ = go1_rx.recv();
                let _ = ran1_tx.send(());
                Ok(vec![0x10, 0x20, 0x30])
            }),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut *blk, false), E_PENDING);

        XAsyncCancel(&mut *blk);
        assert_eq!(XAsyncGetStatus(&mut *blk, false), E_ABORT);

        let (go2_tx, go2_rx) = channel::<()>();
        assert_eq!(
            pending_with(&mut *blk, id_second, move || {
                let _ = go2_rx.recv();
                Ok(vec![0x77, 0x88])
            }),
            S_OK
        );

        go1_tx.send(()).unwrap();
        ran1_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(XAsyncGetStatus(&mut *blk, false), E_PENDING);

        go2_tx.send(()).unwrap();
        assert_eq!(XAsyncGetStatus(&mut *blk, true), S_OK);
        let mut dest = [0u8; 2];
        let mut written = 0usize;
        assert_eq!(
            XAsyncGetResult(
                &mut *blk,
                id_second,
                dest.len(),
                dest.as_mut_ptr().cast(),
                &mut written
            ),
            S_OK
        );
        assert_eq!(written, 2);
        assert_eq!(dest, [0x77, 0x88]);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn async_get_result_enforces_exclusive_claim_and_retriable_validation() {
        let q = new_queue(0, 0);
        let id = 0xB001usize as *const c_void;
        for _round in 0..32usize {
            let mut blk = empty_block(q);
            assert_eq!(
                finished_with(&mut *blk, id, Ok(vec![0xCA, 0xFE, 0xBA, 0xBE])),
                S_OK
            );
            assert_eq!(XAsyncGetStatus(&mut *blk, true), S_OK);

            let mut short_buf = [0u8; 2];
            assert_eq!(
                XAsyncGetResult(
                    &mut *blk,
                    id,
                    short_buf.len(),
                    short_buf.as_mut_ptr().cast(),
                    std::ptr::null_mut()
                ),
                E_NOT_SUFFICIENT_BUFFER
            );

            let mut scratch = [0u8; 4];
            assert_eq!(
                XAsyncGetResult(
                    &mut *blk,
                    0xDEADusize as *const c_void,
                    scratch.len(),
                    scratch.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                ),
                E_INVALIDARG
            );

            let blk_va = (&mut *blk as *mut AsyncBlock) as usize;
            let id_va = id as usize;
            let gate = Arc::new(std::sync::Barrier::new(2));
            let peer_gate = Arc::clone(&gate);
            let peer = std::thread::spawn(move || {
                let mut peer_buf = [0u8; 4];
                peer_gate.wait();
                let res_hr = XAsyncGetResult(
                    blk_va as *mut AsyncBlock,
                    id_va as *const c_void,
                    peer_buf.len(),
                    peer_buf.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                );
                (res_hr, peer_buf)
            });
            let mut local_out = [0u8; 4];
            gate.wait();
            let local_hr = XAsyncGetResult(
                &mut *blk,
                id,
                local_out.len(),
                local_out.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            );
            let (peer_hr, peer_out) = peer.join().unwrap();

            let winner_ok = (local_hr == S_OK
                && local_out == [0xCA, 0xFE, 0xBA, 0xBE]
                && peer_hr == E_ILLEGAL_METHOD_CALL)
                || (peer_hr == S_OK
                    && peer_out == [0xCA, 0xFE, 0xBA, 0xBE]
                    && local_hr == E_ILLEGAL_METHOD_CALL);
            assert!(
                winner_ok,
                "expected exactly one winner: local={local_hr:#x}, peer={peer_hr:#x}"
            );
        }
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn terminate_promptly_cancels_long_delayed_callbacks_before_hook() {
        extern "system" fn delayed_work(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record(if canceled {
                "delayed_canceled"
            } else {
                "delayed_normal"
            });
        }
        extern "system" fn on_terminated(ctx: *mut c_void) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record("hook_done");
        }

        let q = new_queue(0, 0);
        let (fx, _, _, _) = BlockingFixture::new();
        let ctx_ptr = Arc::as_ptr(&fx) as *mut c_void;

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK_PORT, 5_000, ctx_ptr, Some(delayed_work)),
            S_OK
        );
        let t0 = Instant::now();
        assert_eq!(
            XTaskQueueTerminate(q, true, ctx_ptr, Some(on_terminated)),
            S_OK
        );
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "long timer should cancel immediately"
        );
        assert_eq!(
            *lock_unpoisoned(&fx.log),
            vec!["delayed_canceled", "hook_done"]
        );
        assert!(!XTaskQueueDispatch(q, WORK_PORT, 0));
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK_PORT, 0, ctx_ptr, Some(delayed_work)),
            E_ABORT
        );
        XTaskQueueCloseHandle(q);

        let short_q = new_queue(0, 0);
        let (short_fx, _, _, _) = BlockingFixture::new();
        let short_ptr = Arc::as_ptr(&short_fx) as *mut c_void;
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(short_q, WORK_PORT, 25, short_ptr, Some(delayed_work)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(short_q, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*lock_unpoisoned(&short_fx.log), vec!["delayed_canceled"]);
        assert!(
            !XTaskQueueDispatch(short_q, WORK_PORT, 0),
            "the terminated queue took the delayed callback"
        );
        XTaskQueueCloseHandle(short_q);
    }

    #[test]
    fn terminate_wait_true_drains_all_dispatch_modes_in_order() {
        extern "system" fn active_work_cb(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            assert!(!canceled, "active task began before termination");
            fx.signal_entered();
            fx.wait_unblock();
            fx.record("in_flight_done");
        }
        extern "system" fn backlog_work_cb(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record(if canceled {
                "queued_canceled"
            } else {
                "queued_normal"
            });
        }
        extern "system" fn hook_cb(ctx: *mut c_void) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record("terminated");
        }

        for mode in [0u32, 1, 2, 3] {
            let completion_mode = if mode == 1 || mode == 2 { mode } else { 0 };
            let q = new_queue(mode, completion_mode);
            let (fx, started_rx, unblock_tx, _) = BlockingFixture::new();
            let ctx_va = Arc::as_ptr(&fx) as usize;
            let q_va = q as usize;

            let driver = match mode {
                0 => {
                    assert_eq!(
                        XTaskQueueSubmitDelayedCallback(
                            q,
                            WORK_PORT,
                            0,
                            ctx_va as *mut c_void,
                            Some(active_work_cb)
                        ),
                        S_OK
                    );
                    Some(std::thread::spawn(move || {
                        assert!(XTaskQueueDispatch(
                            q_va as *const Queue,
                            WORK_PORT,
                            INFINITE_TIMEOUT_MS
                        ));
                    }))
                }
                3 => Some(std::thread::spawn(move || {
                    assert_eq!(
                        XTaskQueueSubmitDelayedCallback(
                            q_va as *const Queue,
                            WORK_PORT,
                            0,
                            ctx_va as *mut c_void,
                            Some(active_work_cb)
                        ),
                        S_OK
                    );
                })),
                _ => {
                    assert_eq!(
                        XTaskQueueSubmitDelayedCallback(
                            q,
                            WORK_PORT,
                            0,
                            ctx_va as *mut c_void,
                            Some(active_work_cb)
                        ),
                        S_OK
                    );
                    None
                }
            };

            started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

            let expect_cancel = mode == 1 || mode == 2;
            if mode == 2 {
                assert_eq!(
                    XTaskQueueSubmitDelayedCallback(
                        q,
                        WORK_PORT,
                        0,
                        ctx_va as *mut c_void,
                        Some(backlog_work_cb)
                    ),
                    S_OK
                );
            } else if mode == 1 {
                let late = XTaskQueueSubmitDelayedCallback(
                    q,
                    COMPLETION_PORT,
                    5_000,
                    ctx_va as *mut c_void,
                    Some(backlog_work_cb),
                );
                assert_eq!(late, S_OK);
            }

            let (done_tx, done_rx) = channel();
            let stopper = std::thread::spawn(move || {
                let terminated = XTaskQueueTerminate(
                    q_va as *const Queue,
                    true,
                    ctx_va as *mut c_void,
                    Some(hook_cb),
                );
                done_tx.send(terminated).ok();
            });

            assert!(
                done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
                "mode={mode} must wait for in-flight"
            );
            if !expect_cancel {
                assert!(
                    lock_unpoisoned(&fx.log).is_empty(),
                    "mode={mode}: termination callback ran while work was in flight"
                );
            }
            unblock_tx.send(()).unwrap();
            assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), S_OK);
            stopper.join().unwrap();
            if let Some(th) = driver {
                th.join().unwrap();
            }

            let events = lock_unpoisoned(&fx.log).clone();
            assert_eq!(events.last().copied(), Some("terminated"));
            assert!(events.contains(&"in_flight_done"));
            if expect_cancel {
                assert!(events.contains(&"queued_canceled"));
                assert_eq!(events.len(), 3, "mode={mode}: {events:?}");
            } else {
                assert_eq!(events, ["in_flight_done", "terminated"], "mode={mode}");
            }
            XTaskQueueCloseHandle(q);
        }
    }

    #[test]
    fn terminate_wait_false_runs_hook_off_caller_thread_and_survives_close() {
        extern "system" fn async_hook(ctx: *mut c_void) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.wait_unblock();
            fx.record("hook");
            fx.signal_finished();
        }
        extern "system" fn busy_work(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            assert!(!canceled, "busy task started before terminate");
            fx.signal_entered();
            fx.wait_unblock();
            fx.record("work");
        }
        extern "system" fn deferred_hook(ctx: *mut c_void) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record("hook");
            fx.signal_finished();
        }

        let empty_q = new_queue(0, 0);
        let (fx1, _, unblock1, done1) = BlockingFixture::new();
        assert_eq!(
            XTaskQueueTerminate(
                empty_q,
                false,
                Arc::as_ptr(&fx1) as *mut c_void,
                Some(async_hook)
            ),
            S_OK
        );
        unblock1.send(()).unwrap();
        done1.recv_timeout(Duration::from_secs(2)).unwrap();
        let hook_thread = lock_unpoisoned(&fx1.recorded_on).expect("hook recorded its thread");
        assert_ne!(
            hook_thread,
            std::thread::current().id(),
            "wait=false must not run hook on caller"
        );
        XTaskQueueCloseHandle(empty_q);

        let (fx2, entered2, unblock2, done2) = BlockingFixture::new();
        let raw_fx2 = Arc::as_ptr(&fx2) as *mut c_void;
        let q_arc = Queue::new([
            Port::new(PortDispatchMode::ThreadPool),
            Port::new(PortDispatchMode::ThreadPool),
        ]);
        let q_weak = Arc::downgrade(&q_arc);
        let lc_weak = Arc::downgrade(&q_arc.lifecycle);
        let raw_queue = Arc::into_raw(q_arc);

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(raw_queue, WORK_PORT, 0, raw_fx2, Some(busy_work)),
            S_OK
        );
        entered2.recv_timeout(Duration::from_secs(2)).unwrap();

        assert_eq!(
            XTaskQueueTerminate(raw_queue, false, raw_fx2, Some(deferred_hook)),
            S_OK
        );
        XTaskQueueCloseHandle(raw_queue);
        assert!(
            q_weak.upgrade().is_none(),
            "Queue must drop immediately upon closing final handle"
        );
        assert!(
            done2.recv_timeout(Duration::from_millis(50)).is_err(),
            "hook must wait for in-flight work"
        );

        unblock2.send(()).unwrap();
        done2.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(*lock_unpoisoned(&fx2.log), vec!["work", "hook"]);
        wait_weak_gone(&lc_weak, Duration::from_secs(2));
    }

    #[test]
    fn composite_queue_termination_is_isolated_from_base_queue() {
        extern "system" fn tag_base(ctx: *mut c_void, canceled: bool) {
            let log = unsafe { &*ctx.cast::<Mutex<Vec<(&'static str, bool)>>>() };
            lock_unpoisoned(log).push(("base", canceled));
        }
        extern "system" fn tag_comp(ctx: *mut c_void, canceled: bool) {
            let log = unsafe { &*ctx.cast::<Mutex<Vec<(&'static str, bool)>>>() };
            lock_unpoisoned(log).push(("comp", canceled));
        }

        let primary = new_queue(0, 0);
        let mut p_work = std::ptr::null();
        let mut p_comp = std::ptr::null();
        assert_eq!(XTaskQueueGetPort(primary, WORK_PORT, &mut p_work), S_OK);
        assert_eq!(
            XTaskQueueGetPort(primary, COMPLETION_PORT, &mut p_comp),
            S_OK
        );
        let mut comp = std::ptr::null();
        assert_eq!(XTaskQueueCreateComposite(p_work, p_comp, &mut comp), S_OK);

        let log = Box::new(Mutex::new(Vec::<(&'static str, bool)>::new()));
        let raw_log = (&*log as *const Mutex<Vec<(&'static str, bool)>>)
            .cast_mut()
            .cast();

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(primary, WORK_PORT, 0, raw_log, Some(tag_base)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(comp, WORK_PORT, 0, raw_log, Some(tag_comp)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(primary, WORK_PORT, 0, raw_log, Some(tag_base)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(comp, COMPLETION_PORT, 0, raw_log, Some(tag_comp)),
            S_OK
        );

        assert_eq!(
            XTaskQueueTerminate(comp, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*lock_unpoisoned(&log), vec![("comp", true), ("comp", true)]);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(comp, WORK_PORT, 0, raw_log, Some(tag_comp)),
            E_ABORT
        );
        assert!(!XTaskQueueDispatch(comp, WORK_PORT, 0));

        assert!(XTaskQueueDispatch(primary, WORK_PORT, 0));
        assert!(XTaskQueueDispatch(primary, WORK_PORT, 0));
        assert!(!XTaskQueueDispatch(primary, WORK_PORT, 0));
        assert_eq!(
            *lock_unpoisoned(&log),
            vec![
                ("comp", true),
                ("comp", true),
                ("base", false),
                ("base", false)
            ]
        );
        XTaskQueueCloseHandle(comp);
        XTaskQueueCloseHandle(primary);

        extern "system" fn ser_block(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.signal_entered();
            fx.wait_unblock();
            fx.record(if canceled { "base1_c" } else { "base1" });
        }
        extern "system" fn ser_comp_task(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record(if canceled { "comp_c" } else { "comp" });
        }
        extern "system" fn ser_base_tail(ctx: *mut c_void, canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record(if canceled { "base2_c" } else { "base2" });
            fx.signal_finished();
        }

        let ser_primary = new_queue(2, 2);
        let (mut sw, mut sc, mut ser_comp) = (std::ptr::null(), std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(ser_primary, WORK_PORT, &mut sw), S_OK);
        assert_eq!(
            XTaskQueueGetPort(ser_primary, COMPLETION_PORT, &mut sc),
            S_OK
        );
        assert_eq!(XTaskQueueCreateComposite(sw, sc, &mut ser_comp), S_OK);

        let (fx, entered, unblock, done) = BlockingFixture::new();
        let raw_fx = Arc::as_ptr(&fx) as *mut c_void;

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(ser_primary, WORK_PORT, 0, raw_fx, Some(ser_block)),
            S_OK
        );
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(ser_comp, WORK_PORT, 0, raw_fx, Some(ser_comp_task)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(ser_primary, WORK_PORT, 0, raw_fx, Some(ser_base_tail)),
            S_OK
        );

        assert_eq!(
            XTaskQueueTerminate(ser_comp, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*lock_unpoisoned(&fx.log), vec!["comp_c"]);

        unblock.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(*lock_unpoisoned(&fx.log), vec!["comp_c", "base1", "base2"]);
        XTaskQueueCloseHandle(ser_comp);
        XTaskQueueCloseHandle(ser_primary);
    }

    #[test]
    fn closing_last_handle_with_queued_tasks_has_no_reference_cycle() {
        extern "system" fn noop(_ctx: *mut c_void, _canceled: bool) {}
        extern "system" fn ser_hold(ctx: *mut c_void, _canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.signal_entered();
            fx.wait_unblock();
        }
        extern "system" fn ser_tail(ctx: *mut c_void, _canceled: bool) {
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.signal_finished();
        }

        let manual_q = Queue::new([
            Port::new(PortDispatchMode::Manual),
            Port::new(PortDispatchMode::Manual),
        ]);
        let manual_weak_q = Arc::downgrade(&manual_q);
        let manual_weak_port = Arc::downgrade(&manual_q.ports[WORK_PORT as usize]);
        let manual_weak_lc = Arc::downgrade(&manual_q.lifecycle);
        let raw_manual = Arc::into_raw(manual_q);

        let no_ctx = std::ptr::null_mut();
        for _ in 0..2 {
            let queued =
                XTaskQueueSubmitDelayedCallback(raw_manual, WORK_PORT, 0, no_ctx, Some(noop));
            assert_eq!(queued, S_OK);
        }
        XTaskQueueCloseHandle(raw_manual);
        assert!(manual_weak_q.upgrade().is_none());
        assert!(manual_weak_port.upgrade().is_none());
        assert!(manual_weak_lc.upgrade().is_none());

        let (fx, entered, unblock, done) = BlockingFixture::new();
        let raw_fx = Arc::as_ptr(&fx) as *mut c_void;
        let ser_q = Queue::new([
            Port::new(PortDispatchMode::Serialized),
            Port::new(PortDispatchMode::Manual),
        ]);
        let ser_weak_q = Arc::downgrade(&ser_q);
        let ser_weak_lc = Arc::downgrade(&ser_q.lifecycle);
        let raw_ser = Arc::into_raw(ser_q);

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(raw_ser, WORK_PORT, 0, raw_fx, Some(ser_hold)),
            S_OK
        );
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(raw_ser, WORK_PORT, 0, raw_fx, Some(ser_tail)),
            S_OK
        );

        XTaskQueueCloseHandle(raw_ser);
        assert!(
            ser_weak_q.upgrade().is_none(),
            "serialized Queue must drop immediately"
        );
        unblock.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(2)).unwrap();
        wait_weak_gone(&ser_weak_lc, Duration::from_secs(2));
    }

    #[test]
    fn get_status_wait_never_observes_e_pending_during_cleanup_or_stress() {
        struct CleanupProbe {
            entered: Mutex<Option<Sender<()>>>,
            release: Mutex<Option<Receiver<()>>>,
            polled_status: AtomicUsize,
        }
        extern "system" fn probe_provider(op: u32, raw_data: *const ProviderData) -> HRESULT {
            let data = unsafe { &*raw_data };
            if op == PROVIDER_OP_CLEANUP && !data.context.is_null() {
                let probe = unsafe { &*data.context.cast::<CleanupProbe>() };
                let observed = XAsyncGetStatus(data.block, false);
                probe
                    .polled_status
                    .store(observed as u32 as usize, Ordering::Release);
                XAsyncComplete(data.block, E_INVALIDARG, 0);
                let sender = lock_unpoisoned(&probe.entered).take();
                if let Some(sender) = sender {
                    sender.send(()).ok();
                }
                let receiver = lock_unpoisoned(&probe.release).take();
                if let Some(receiver) = receiver {
                    receiver.recv().ok();
                }
            }
            S_OK
        }
        extern "system" fn trivial_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }

        let q = new_queue(0, 0);
        for final_hr in [S_OK, E_ABORT] {
            let mut blk = empty_block(q);
            let (e_tx, e_rx) = channel();
            let (r_tx, r_rx) = channel();
            let probe = Box::new(CleanupProbe {
                entered: Mutex::new(Some(e_tx)),
                release: Mutex::new(Some(r_rx)),
                polled_status: AtomicUsize::new(0),
            });
            let probe_ptr = (&*probe as *const CleanupProbe).cast_mut().cast();

            assert_eq!(
                XAsyncBegin(
                    &mut *blk,
                    probe_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(probe_provider)
                ),
                S_OK
            );
            let blk_va = (&mut *blk as *mut AsyncBlock) as usize;
            let finish_thread = std::thread::spawn(move || {
                XAsyncComplete(blk_va as *mut AsyncBlock, final_hr, 0);
            });

            e_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert_eq!(
                probe.polled_status.load(Ordering::Acquire) as u32 as i32,
                E_PENDING
            );
            assert_eq!(XAsyncGetStatus(&mut *blk, false), E_PENDING);

            let (w_tx, w_rx) = channel();
            let poll_thread = std::thread::spawn(move || {
                w_tx.send(XAsyncGetStatus(blk_va as *mut AsyncBlock, true))
                    .ok();
            });
            assert!(w_rx.recv_timeout(Duration::from_millis(50)).is_err());

            r_tx.send(()).unwrap();
            assert_eq!(w_rx.recv_timeout(Duration::from_secs(2)).unwrap(), final_hr);
            poll_thread.join().unwrap();
            finish_thread.join().unwrap();

            assert_eq!(
                XAsyncBegin(
                    &mut *blk,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(trivial_provider)
                ),
                S_OK
            );
            XAsyncComplete(&mut *blk, S_OK, 0);
            assert_eq!(XAsyncGetStatus(&mut *blk, true), S_OK);
        }

        for iter in 0..128usize {
            let expected = if iter.is_multiple_of(2) {
                S_OK
            } else {
                E_ABORT
            };
            let mut blk = empty_block(q);
            assert_eq!(
                XAsyncBegin(
                    &mut *blk,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(trivial_provider)
                ),
                S_OK
            );
            let blk_va = (&mut *blk as *mut AsyncBlock) as usize;
            let sync = Arc::new(std::sync::Barrier::new(2));
            let peer_sync = Arc::clone(&sync);
            let race_thread = std::thread::spawn(move || {
                peer_sync.wait();
                XAsyncComplete(blk_va as *mut AsyncBlock, expected, 0);
            });
            sync.wait();
            let got = XAsyncGetStatus(&mut *blk, true);
            race_thread.join().unwrap();
            assert_eq!(
                got, expected,
                "iteration {iter}: wait=true must return terminal status"
            );
        }
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_stalled_delayed_delivery_leaves_other_queues_delayed_callbacks_on_time() {
        struct Stall {
            inside: Mutex<Option<Sender<()>>>,
            go_on: Mutex<Option<Receiver<()>>>,
        }
        extern "system" fn stalling_monitor(ctx: *mut c_void, _queue: *const Queue, _port: u32) {
            let stall = unsafe { &*ctx.cast::<Stall>() };
            let inside = lock_unpoisoned(&stall.inside).take();
            if let Some(inside) = inside {
                inside.send(()).ok();
            }
            let go_on = lock_unpoisoned(&stall.go_on).take();
            if let Some(go_on) = go_on {
                go_on.recv_timeout(Duration::from_secs(5)).ok();
            }
        }
        extern "system" fn ignore(_ctx: *mut c_void, _canceled: bool) {}
        extern "system" fn report(ctx: *mut c_void, canceled: bool) {
            let slot = unsafe { &*ctx.cast::<Mutex<Option<Sender<bool>>>>() };
            let sender = lock_unpoisoned(slot).take();
            if let Some(sender) = sender {
                sender.send(canceled).ok();
            }
        }

        let (inside_tx, inside_rx) = channel();
        let (go_on_tx, go_on_rx) = channel();
        let stall = Box::new(Stall {
            inside: Mutex::new(Some(inside_tx)),
            go_on: Mutex::new(Some(go_on_rx)),
        });
        let stall_ptr = (&*stall as *const Stall).cast_mut().cast();

        let stuck = new_queue(0, 0);
        let mut token = 0u64;
        assert_eq!(
            XTaskQueueRegisterMonitor(stuck, stall_ptr, Some(stalling_monitor), &mut token),
            S_OK
        );
        let no_ctx = std::ptr::null_mut();
        let first = XTaskQueueSubmitDelayedCallback(stuck, WORK_PORT, 10, no_ctx, Some(ignore));
        assert_eq!(first, S_OK);
        inside_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let (ran_tx, ran_rx) = channel();
        let slot = Box::new(Mutex::new(Some(ran_tx)));
        let slot_ptr = (&*slot as *const Mutex<Option<Sender<bool>>>)
            .cast_mut()
            .cast();
        let free = new_queue(1, 1);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(free, WORK_PORT, 20, slot_ptr, Some(report)),
            S_OK
        );
        let arrival = ran_rx.recv_timeout(Duration::from_secs(2));
        go_on_tx.send(()).ok();

        assert_eq!(
            arrival,
            Ok(false),
            "a stalled delivery on another queue held this delayed callback up"
        );

        assert_eq!(
            XTaskQueueTerminate(free, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(stuck, true, std::ptr::null_mut(), None),
            S_OK
        );
        XTaskQueueCloseHandle(free);
        XTaskQueueCloseHandle(stuck);
    }

    #[test]
    fn delayed_callbacks_canceled_by_terminate_run_on_their_own_threads() {
        use std::thread::ThreadId;
        struct Trace {
            seen: Mutex<Vec<(&'static str, ThreadId)>>,
            hook_done: Mutex<Option<Sender<()>>>,
        }
        extern "system" fn delayed(ctx: *mut c_void, canceled: bool) {
            let trace = unsafe { &*ctx.cast::<Trace>() };
            let tag = if canceled { "canceled" } else { "ran" };
            lock_unpoisoned(&trace.seen).push((tag, std::thread::current().id()));
        }
        extern "system" fn terminated(ctx: *mut c_void) {
            let trace = unsafe { &*ctx.cast::<Trace>() };
            lock_unpoisoned(&trace.seen).push(("terminated", std::thread::current().id()));
            let sender = lock_unpoisoned(&trace.hook_done).take();
            if let Some(sender) = sender {
                sender.send(()).ok();
            }
        }

        for wait in [true, false] {
            let (hook_tx, hook_rx) = channel();
            let trace = Box::new(Trace {
                seen: Mutex::new(Vec::new()),
                hook_done: Mutex::new(Some(hook_tx)),
            });
            let trace_ptr = (&*trace as *const Trace).cast_mut().cast();
            let q = new_queue(0, 0);
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK_PORT, 5_000, trace_ptr, Some(delayed)),
                S_OK
            );
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK_PORT, 5_000, trace_ptr, Some(delayed)),
                S_OK
            );

            let caller = std::thread::current().id();
            let began = Instant::now();
            assert_eq!(
                XTaskQueueTerminate(q, wait, trace_ptr, Some(terminated)),
                S_OK
            );
            hook_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(
                began.elapsed() < Duration::from_secs(2),
                "wait={wait}: delays were not cut short"
            );

            let seen = lock_unpoisoned(&trace.seen).clone();
            let tags: Vec<&str> = seen.iter().map(|&(tag, _)| tag).collect();
            assert_eq!(tags, ["canceled", "canceled", "terminated"], "wait={wait}");
            assert_ne!(
                seen[0].1, caller,
                "wait={wait}: canceled callback ran on the terminating thread"
            );
            assert_ne!(
                seen[1].1, caller,
                "wait={wait}: canceled callback ran on the terminating thread"
            );
            if wait {
                assert_eq!(
                    seen[2].1, caller,
                    "wait=true runs the termination callback on the caller"
                );
            }
            XTaskQueueCloseHandle(q);
        }
    }

    #[test]
    fn shared_timer_wheel_orders_deadlines_wakes_early_and_avoids_thread_explosion() {
        struct OrderLog {
            events: Mutex<Vec<u32>>,
            done_tx: Mutex<Option<Sender<()>>>,
            expected: usize,
        }
        extern "system" fn record_id(ctx: *mut c_void, canceled: bool) {
            assert!(!canceled, "expected normal timer expiry");
            // SAFETY: boxed `(Arc<OrderLog>, u32)` allocated per callback and reclaimed here.
            let (log, id) = *unsafe { Box::from_raw(ctx.cast::<(Arc<OrderLog>, u32)>()) };
            let mut ev = lock_unpoisoned(&log.events);
            ev.push(id);
            if ev.len() == log.expected
                && let Some(tx) = lock_unpoisoned(&log.done_tx).take()
            {
                let _ = tx.send(());
            }
        }

        let (done_tx, done_rx) = channel();
        let log = Arc::new(OrderLog {
            events: Mutex::new(Vec::new()),
            done_tx: Mutex::new(Some(done_tx)),
            expected: 3,
        });
        let q = new_queue(2, 2); // Serialized port preserves delivery order cleanly!

        let before = TIMER_WHEEL.stats();
        // Schedule a long timer first (120 ms), then insert an earlier timer (15 ms) and middle (60 ms)
        // proving the single min-heap wheel wakes early when a shorter deadline arrives!
        for (id, delay_ms) in [(3u32, 120u32), (2u32, 60u32), (1u32, 15u32)] {
            let ctx = Box::into_raw(Box::new((Arc::clone(&log), id))).cast();
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK_PORT, delay_ms, ctx, Some(record_id)),
                S_OK
            );
        }

        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("all 3 delayed callbacks must fire");
        assert_eq!(*lock_unpoisoned(&log.events), vec![1, 2, 3]);

        let after = TIMER_WHEEL.stats();
        assert!(after.scheduled >= before.scheduled + 3);
        assert!(after.fired >= before.fired + 3);

        assert_eq!(
            XTaskQueueTerminate(q, true, std::ptr::null_mut(), None),
            S_OK
        );
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn external_async_completion_delivers_payload_and_respects_cancel() {
        let q = new_queue(0, 0);
        let id = 0xE001usize as *const c_void;

        // Normal external completion.
        let mut blk = empty_block(q);
        let handle = begin_external(&mut *blk, id).expect("begin_external");
        assert_eq!(XAsyncGetStatus(&mut *blk, false), E_PENDING);
        handle.complete(Ok(vec![11, 22, 33]));
        assert_eq!(XAsyncGetStatus(&mut *blk, true), S_OK);
        let mut out = [0u8; 3];
        let mut written = 0usize;
        assert_eq!(
            XAsyncGetResult(
                &mut *blk,
                id,
                out.len(),
                out.as_mut_ptr().cast(),
                &mut written
            ),
            S_OK
        );
        assert_eq!(written, 3);
        assert_eq!(out, [11, 22, 33]);

        // Cancel before external worker finishes -> late complete is safely ignored even after reuse.
        let mut blk2 = empty_block(q);
        let stale = begin_external(&mut *blk2, id).expect("begin_external stale");
        XAsyncCancel(&mut *blk2);
        assert_eq!(XAsyncGetStatus(&mut *blk2, false), E_ABORT);

        let fresh = begin_external(&mut *blk2, id).expect("reuse after cancel");
        stale.complete(Ok(vec![99]));
        assert_eq!(XAsyncGetStatus(&mut *blk2, false), E_PENDING);
        fresh.complete(Ok(vec![42]));
        assert_eq!(XAsyncGetStatus(&mut *blk2, true), S_OK);
        let mut out2 = [0u8; 1];
        assert_eq!(
            XAsyncGetResult(
                &mut *blk2,
                id,
                out2.len(),
                out2.as_mut_ptr().cast(),
                std::ptr::null_mut()
            ),
            S_OK
        );
        assert_eq!(out2, [42]);

        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn get_status_wait_reports_the_blocks_status_word() {
        let q = new_queue(0, 0);
        let mut blk = empty_block(q);
        let id = 0xC001usize as *const c_void;
        assert_eq!(finished_with(&mut *blk, id, Ok(vec![5, 6, 7, 8])), S_OK);
        assert_eq!(XAsyncGetStatus(&mut *blk, true), S_OK);

        blk.internal[1] = E_PENDING as u32 as usize;
        assert_eq!(XAsyncGetStatus(&mut *blk, true), E_PENDING);
        assert_eq!(XAsyncGetStatus(&mut *blk, false), E_PENDING);

        blk.internal[1] = S_OK as u32 as usize;
        let mut taken = [0u8; 4];
        assert_eq!(
            XAsyncGetResult(
                &mut *blk,
                id,
                taken.len(),
                taken.as_mut_ptr().cast(),
                std::ptr::null_mut()
            ),
            S_OK
        );
        assert_eq!(taken, [5, 6, 7, 8]);
        XTaskQueueCloseHandle(q);
    }
}
