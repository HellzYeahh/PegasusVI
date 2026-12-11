//! `XTaskQueue` and `XAsync` runtime provider served via `QueryApiImpl`.
//!
//! Implements the Xbox Game Runtime task-queue and async-block ABI:
//! - Dual-port queues (`Work` and `Completion`) supporting `Manual`,
//!   `ThreadPool`, `Serialized`, and `Immediate` dispatch modes, plus
//!   composite queues sharing underlying ports with independent lifetimes.
//! - Delayed callbacks each wait on a thread of their own, which wakes early when
//!   the queue is terminated and then runs the callback canceled itself.
//! - Cycle-free lifetime accounting (`QueueLifecycle` + RAII flight permits)
//!   guaranteeing `XTaskQueueCloseHandle` never leaks queues and
//!   `XTaskQueueTerminate` honors strict ordering for both `wait = true` and
//!   `wait = false`.
//! - Race-free `XAsync` state machine guarding `OP_CLEANUP`, `XAsyncGetStatus`,
//!   `XAsyncGetResult`, `XAsyncCancel`, and `pending_with` block reuse.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// Task-queue provider GUID (also used as its interface GUID).
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const PORT_WORK: u32 = 0;
const PORT_COMPLETION: u32 = 1;
const WAIT_INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;
type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

#[inline]
fn acquire<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Spawns a background runtime worker bound to the active title placement domain.
fn spawn_title_worker(thread_label: &'static str, body: impl FnOnce() + Send + 'static) {
    std::thread::spawn(move || {
        pegasus_tracy::thread_name(thread_label);
        crate::modules::placement::pin_title_thread();
        body();
    });
}

// === Dispatch Modes & Send-Safe Callback Envelopes ===

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DispatchMode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl DispatchMode {
    fn decode(raw: u32) -> Option<Self> {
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
struct WorkClosure {
    ctx_addr: usize,
    fn_addr: usize,
}

impl WorkClosure {
    fn from_raw(context: *mut c_void, callback: Callback) -> Self {
        Self {
            ctx_addr: context as usize,
            fn_addr: callback as usize,
        }
    }

    fn invoke(self, canceled: bool) {
        // SAFETY: `fn_addr` originated from a valid `Callback` pointer in `from_raw`.
        let func: Callback = unsafe { std::mem::transmute(self.fn_addr) };
        func(self.ctx_addr as *mut c_void, canceled);
    }
}

struct TerminationHook {
    ctx_addr: usize,
    fn_addr: usize,
}

impl TerminationHook {
    fn from_raw(context: *mut c_void, callback: TerminatedCallback) -> Self {
        Self {
            ctx_addr: context as usize,
            fn_addr: callback as usize,
        }
    }

    fn invoke(self) {
        // SAFETY: `fn_addr` originated from a valid `TerminatedCallback` in `from_raw`.
        let func: TerminatedCallback = unsafe { std::mem::transmute(self.fn_addr) };
        func(self.ctx_addr as *mut c_void);
    }
}

#[derive(Clone, Copy)]
struct MonitorRecord {
    token: u64,
    ctx_addr: usize,
    fn_addr: usize,
}

// === Independent Queue Lifecycle & RAII Flight Accounting ===

#[derive(Default)]
struct LifecycleGate {
    closing: bool,
    active_work: usize,
    deferred_hooks: Vec<TerminationHook>,
    active_hooks: usize,
}

/// Termination and in-flight work tracker decoupled from [`Queue`] and [`Port`]
/// so queued work items never retain a strong reference back to their `Queue`.
struct QueueLifecycle {
    closed_fast: AtomicBool,
    gate: Mutex<LifecycleGate>,
    signal: Condvar,
}

impl QueueLifecycle {
    fn create() -> Arc<Self> {
        Arc::new(QueueLifecycle {
            closed_fast: AtomicBool::new(false),
            gate: Mutex::new(LifecycleGate::default()),
            signal: Condvar::new(),
        })
    }

    #[inline]
    fn is_closed(&self) -> bool {
        self.closed_fast.load(Ordering::Acquire)
    }

    fn try_begin_work(self: &Arc<Self>) -> Option<FlightPermit> {
        let mut gate = acquire(&self.gate);
        if gate.closing {
            return None;
        }
        gate.active_work += 1;
        Some(FlightPermit(Arc::clone(self)))
    }

    /// Blocks until `due` or until the queue is terminated. `true` means the wait
    /// ended in termination, also when termination is seen just as `due` passes.
    fn sleep_until(&self, due: Instant) -> bool {
        let mut gate = acquire(&self.gate);
        while !gate.closing {
            let left = due.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            let (relocked, outcome) = self
                .signal
                .wait_timeout(gate, left)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            gate = relocked;
            if outcome.timed_out() {
                return gate.closing;
            }
        }
        true
    }

    fn claim_ready_hooks(
        this: &Arc<Self>,
        gate: &mut LifecycleGate,
    ) -> Option<(Vec<TerminationHook>, HookPermit)> {
        if !gate.closing || gate.active_work != 0 || gate.deferred_hooks.is_empty() {
            return None;
        }
        let hooks = std::mem::take(&mut gate.deferred_hooks);
        gate.active_hooks += 1;
        Some((hooks, HookPermit(Arc::clone(this))))
    }

    fn flush_async_hooks(self: &Arc<Self>) {
        let pending_batch = {
            let mut gate = acquire(&self.gate);
            Self::claim_ready_hooks(self, &mut gate)
        };
        if let Some((hooks, permit)) = pending_batch {
            Self::launch_hook_batch(hooks, permit);
        }
    }

    fn launch_hook_batch(hooks: Vec<TerminationHook>, permit: HookPermit) {
        spawn_title_worker("xasync: termination hook", move || {
            let _keep_alive = permit;
            for hook in hooks {
                hook.invoke();
            }
        });
    }
}

/// RAII token representing one queued or executing task owned by a [`Queue`].
struct FlightPermit(Arc<QueueLifecycle>);

impl Drop for FlightPermit {
    fn drop(&mut self) {
        let pending_batch = {
            let mut gate = acquire(&self.0.gate);
            gate.active_work -= 1;
            if gate.active_work == 0 {
                self.0.signal.notify_all();
                QueueLifecycle::claim_ready_hooks(&self.0, &mut gate)
            } else {
                None
            }
        };
        if let Some((hooks, permit)) = pending_batch {
            QueueLifecycle::launch_hook_batch(hooks, permit);
        }
    }
}

/// RAII token representing an executing batch of termination callbacks.
struct HookPermit(Arc<QueueLifecycle>);

impl Drop for HookPermit {
    fn drop(&mut self) {
        let mut gate = acquire(&self.0.gate);
        gate.active_hooks -= 1;
        if gate.active_hooks == 0 {
            self.0.signal.notify_all();
        }
    }
}

struct WorkEnvelope {
    closure: WorkClosure,
    permit: FlightPermit,
}

impl WorkEnvelope {
    fn owned_by(&self, lifecycle: &Arc<QueueLifecycle>) -> bool {
        Arc::ptr_eq(&self.permit.0, lifecycle)
    }

    fn was_canceled(&self) -> bool {
        self.permit.0.is_closed()
    }

    fn execute(self, canceled: bool) {
        let WorkEnvelope { closure, permit } = self;
        closure.invoke(canceled);
        drop(permit);
    }
}

fn extract_matching_work(
    queue: &mut VecDeque<WorkEnvelope>,
    lifecycle: &Arc<QueueLifecycle>,
) -> Vec<WorkEnvelope> {
    let mut matched = Vec::new();
    let total = queue.len();
    for _ in 0..total {
        if let Some(item) = queue.pop_front() {
            if item.owned_by(lifecycle) {
                matched.push(item);
            } else {
                queue.push_back(item);
            }
        }
    }
    matched
}

// === Ports & Elastic Thread Pool ===

struct Port {
    mode: DispatchMode,
    pending: Mutex<VecDeque<WorkEnvelope>>,
    notifier: Condvar,
}

impl Port {
    fn create(mode: DispatchMode) -> Arc<Self> {
        let port = Arc::new(Port {
            mode,
            pending: Mutex::new(VecDeque::new()),
            notifier: Condvar::new(),
        });
        if mode == DispatchMode::Serialized {
            let runner = Arc::clone(&port);
            spawn_title_worker("xasync: serialized runner", move || {
                loop {
                    match runner.take_next(1000, || false) {
                        Some(item) => {
                            let canceled = item.was_canceled();
                            item.execute(canceled);
                        }
                        None if Arc::strong_count(&runner) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn enqueue(&self, item: WorkEnvelope) -> Result<(), WorkEnvelope> {
        match self.mode {
            DispatchMode::Immediate => {
                if item.was_canceled() {
                    return Err(item);
                }
                item.execute(false);
                Ok(())
            }
            DispatchMode::ThreadPool => WORKER_POOL.enqueue(item),
            DispatchMode::Manual | DispatchMode::Serialized => {
                let mut queue = acquire(&self.pending);
                if item.was_canceled() {
                    return Err(item);
                }
                queue.push_back(item);
                drop(queue);
                self.notifier.notify_one();
                Ok(())
            }
        }
    }

    fn extract_for(&self, lifecycle: &Arc<QueueLifecycle>) -> Vec<WorkEnvelope> {
        let mut queue = acquire(&self.pending);
        let drained = extract_matching_work(&mut queue, lifecycle);
        drop(queue);
        // Notify after unlocking so manual dispatchers cannot miss both the closed flag and wake.
        self.notifier.notify_all();
        drained
    }

    fn take_next(&self, timeout_ms: u32, should_stop: impl Fn() -> bool) -> Option<WorkEnvelope> {
        let still_waiting = |q: &mut VecDeque<WorkEnvelope>| q.is_empty() && !should_stop();
        let locked = acquire(&self.pending);
        let mut queue = if timeout_ms == WAIT_INFINITE {
            self.notifier
                .wait_while(locked, still_waiting)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        } else {
            let limit = Duration::from_millis(u64::from(timeout_ms));
            self.notifier
                .wait_timeout_while(locked, limit, still_waiting)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0
        };
        if should_stop() {
            return None;
        }
        queue.pop_front()
    }
}

struct PoolInner {
    pending: VecDeque<WorkEnvelope>,
    idle_workers: usize,
}

/// Elastic worker pool backing `DispatchMode::ThreadPool` ports: grows on demand
/// whenever queued tasks exceed idle workers so blocking callbacks never deadlock.
struct WorkerPool {
    inner: Mutex<PoolInner>,
    notifier: Condvar,
}

static WORKER_POOL: WorkerPool = WorkerPool {
    inner: Mutex::new(PoolInner {
        pending: VecDeque::new(),
        idle_workers: 0,
    }),
    notifier: Condvar::new(),
};

impl WorkerPool {
    fn enqueue(&'static self, item: WorkEnvelope) -> Result<(), WorkEnvelope> {
        let mut inner = acquire(&self.inner);
        if item.was_canceled() {
            return Err(item);
        }
        inner.pending.push_back(item);
        if inner.pending.len() > inner.idle_workers {
            spawn_title_worker("xasync: pool worker", move || self.worker_loop());
        } else {
            self.notifier.notify_one();
        }
        Ok(())
    }

    fn extract_for(&self, lifecycle: &Arc<QueueLifecycle>) -> Vec<WorkEnvelope> {
        let mut inner = acquire(&self.inner);
        extract_matching_work(&mut inner.pending, lifecycle)
    }

    fn worker_loop(&self) {
        let mut inner = acquire(&self.inner);
        loop {
            while inner.pending.is_empty() {
                inner.idle_workers += 1;
                inner = self
                    .notifier
                    .wait(inner)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                inner.idle_workers -= 1;
            }
            let next = inner.pending.pop_front();
            drop(inner);
            if let Some(item) = next {
                let canceled = item.was_canceled();
                item.execute(canceled);
            }
            inner = acquire(&self.inner);
        }
    }
}

// === Queue Handle & XTaskQueue Public API ===

/// Opaque queue handle exported as `Arc::into_raw`.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<MonitorRecord>>,
    lifecycle: Arc<QueueLifecycle>,
}

impl Queue {
    fn create(ports: [Arc<Port>; 2]) -> Arc<Self> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::new(Vec::new()),
            lifecycle: QueueLifecycle::create(),
        })
    }

    #[inline]
    fn is_closed(&self) -> bool {
        self.lifecycle.is_closed()
    }

    fn submit(self: &Arc<Self>, port_idx: u32, delay_ms: u32, closure: WorkClosure) -> HRESULT {
        if port_idx > PORT_COMPLETION {
            return E_INVALIDARG;
        }
        let Some(permit) = self.lifecycle.try_begin_work() else {
            return E_ABORT;
        };
        let envelope = WorkEnvelope { closure, permit };
        if delay_ms == 0 {
            if let Err(rejected) = Self::deliver(self, port_idx, envelope) {
                drop(rejected);
                return E_ABORT;
            }
        } else {
            // One waiting thread per delayed callback. It also performs the delivery
            // (an immediate port's callback, the title's monitor callbacks), so a
            // delivery that blocks holds up only this callback. Termination wakes it
            // early and it runs the callback canceled right here.
            let due = Instant::now() + Duration::from_millis(u64::from(delay_ms));
            let holder = Arc::clone(self);
            spawn_title_worker("xasync: delayed callback", move || {
                let outcome = if holder.lifecycle.sleep_until(due) {
                    Err(envelope)
                } else {
                    Self::deliver(&holder, port_idx, envelope)
                };
                if let Err(refused) = outcome {
                    refused.execute(true);
                }
            });
        }
        S_OK
    }

    fn deliver(
        this: &Arc<Self>,
        port_idx: u32,
        envelope: WorkEnvelope,
    ) -> Result<(), WorkEnvelope> {
        this.ports[port_idx as usize].enqueue(envelope)?;
        // Snapshot monitor list before invoking so monitors may unregister re-entrantly.
        let snapshot = acquire(&this.monitors).clone();
        for entry in snapshot {
            // SAFETY: `fn_addr` originated from a valid `MonitorCallback`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(entry.fn_addr) };
            callback(entry.ctx_addr as *mut c_void, Arc::as_ptr(this), port_idx);
        }
        Ok(())
    }

    fn extract_all_pending(&self) -> Vec<WorkEnvelope> {
        // Delayed callbacks still waiting are not here: their own threads cancel them.
        let mut extracted = Vec::new();
        let mut has_pool_port = false;
        for port_ref in &self.ports {
            if port_ref.mode == DispatchMode::ThreadPool {
                has_pool_port = true;
            }
            extracted.extend(port_ref.extract_for(&self.lifecycle));
        }
        if has_pool_port {
            extracted.extend(WORKER_POOL.extract_for(&self.lifecycle));
        }
        extracted
    }
}

/// Process-default task queue: `None` lazily creates a thread-pool queue on first
/// use; `Some(None)` indicates explicit clearing via `XTaskQueueSetCurrentProcessTaskQueue`.
static DEFAULT_PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn current_process_queue() -> Option<Arc<Queue>> {
    acquire(&DEFAULT_PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::create([
                Port::create(DispatchMode::ThreadPool),
                Port::create(DispatchMode::ThreadPool),
            ]))
        })
        .clone()
}

fn resolve_queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return current_process_queue();
    }
    // SAFETY: `handle` is an open `Queue` handle returned by `Arc::into_raw`.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work_mode), Some(comp_mode)) =
        (DispatchMode::decode(work), DispatchMode::decode(completion))
    else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let created = Queue::create([Port::create(work_mode), Port::create(comp_mode)]);
    // SAFETY: `out` checked non-null.
    unsafe { out.write(Arc::into_raw(created)) };
    S_OK
}

pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    let Some(q) = resolve_queue(handle) else {
        return E_INVALIDARG;
    };
    if port > PORT_COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `out` checked non-null.
    unsafe { out.write(Arc::as_ptr(&q.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let clone_port = |raw: *const c_void| {
        // SAFETY: `raw` is a live port pointer returned by `XTaskQueueGetPort`.
        unsafe {
            Arc::increment_strong_count(raw.cast::<Port>());
            Arc::from_raw(raw.cast::<Port>())
        }
    };
    let composite = Queue::create([clone_port(work), clone_port(completion)]);
    // SAFETY: `out` checked non-null.
    unsafe { out.write(Arc::into_raw(composite)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match resolve_queue(handle) {
        Some(q) if !out.is_null() => {
            // SAFETY: `out` checked non-null.
            unsafe { out.write(Arc::into_raw(q)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: drops one refcount owned by `handle`.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(q) = resolve_queue(handle) else {
        return false;
    };
    let Some(target_port) = q.ports.get(port as usize) else {
        return false;
    };
    if target_port.mode != DispatchMode::Manual || q.is_closed() {
        return false;
    }
    match target_port.take_next(timeout_ms, || q.is_closed()) {
        Some(item) => {
            let canceled = item.was_canceled();
            item.execute(canceled);
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (resolve_queue(handle), callback) {
        (Some(q), Some(cb)) => q.submit(port, delay_ms, WorkClosure::from_raw(context, cb)),
        _ => E_INVALIDARG,
    }
}

/// Terminates `handle`: rejects new submissions, cancels all queued/delayed work
/// belonging exclusively to this queue, and invokes `callback` after all in-flight
/// work finishes.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    should_wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(q) = resolve_queue(handle) else {
        return E_INVALIDARG;
    };
    let mut caller_hook = callback.map(|cb| TerminationHook::from_raw(context, cb));
    let lifecycle = Arc::clone(&q.lifecycle);
    {
        let mut gate = acquire(&lifecycle.gate);
        gate.closing = true;
        lifecycle.closed_fast.store(true, Ordering::Release);
        if !should_wait && let Some(hook) = caller_hook.take() {
            gate.deferred_hooks.push(hook);
        }
        lifecycle.signal.notify_all();
    }

    let canceled_work = q.extract_all_pending();
    if !should_wait {
        if !canceled_work.is_empty() {
            spawn_title_worker("xasync: async cancel", move || {
                for item in canceled_work {
                    item.execute(true);
                }
            });
        }
        lifecycle.flush_async_hooks();
        return S_OK;
    }

    for item in canceled_work {
        item.execute(true);
    }
    lifecycle.flush_async_hooks();

    let sync_hook = {
        let locked = acquire(&lifecycle.gate);
        let mut gate = lifecycle
            .signal
            .wait_while(locked, |g| {
                g.active_work > 0 || g.active_hooks > 0 || !g.deferred_hooks.is_empty()
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        caller_hook.map(|hook| {
            gate.active_hooks += 1;
            (hook, HookPermit(Arc::clone(&lifecycle)))
        })
    };
    if let Some((hook, permit)) = sync_hook {
        hook.invoke();
        drop(permit);
    }
    S_OK
}

static NEXT_MONITOR_ID: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(q), Some(cb)) = (resolve_queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_MONITOR_ID.fetch_add(1, Ordering::Relaxed);
    acquire(&q.monitors).push(MonitorRecord {
        token: id,
        ctx_addr: context as usize,
        fn_addr: cb as usize,
    });
    // SAFETY: `token` checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(q) = resolve_queue(handle) {
        acquire(&q.monitors).retain(|entry| entry.token != token);
    }
}

pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let active = current_process_queue();
    if !out.is_null() {
        // SAFETY: `out` checked non-null.
        unsafe { out.write(active.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    active.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let replacement = if handle.is_null() {
        None
    } else {
        resolve_queue(handle)
    };
    *acquire(&DEFAULT_PROCESS_QUEUE) = Some(replacement);
}

// === XAsync Block ABI & Call Lifecycle ===

/// Console `XAsyncBlock` ABI layout.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// System storage: `[reserved, atomic status HRESULT, atomic result size, reserved]`.
    pub internal: [usize; 4],
}

/// Console `XAsyncProviderData` ABI layout.
#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallPhase {
    Pending,
    Completing,
    Published(HRESULT),
}

struct AsyncCall {
    provider: Provider,
    context_addr: usize,
    identity_addr: usize,
    phase: Mutex<CallPhase>,
    ready: Condvar,
}

impl AsyncCall {
    fn invoke(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        buffer_size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let payload = ProviderData {
            block,
            buffer_size,
            buffer,
            context: self.context_addr as *mut c_void,
        };
        (self.provider)(op, &payload)
    }
}

/// Registry of active calls keyed by `AsyncBlock` address.
///
/// Lock order invariant: always lock `ACTIVE_CALLS` before `AsyncCall::phase`.
static ACTIVE_CALLS: LazyLock<Mutex<HashMap<usize, Arc<AsyncCall>>>> =
    LazyLock::new(Default::default);

fn lookup_call(block: *mut AsyncBlock) -> Option<Arc<AsyncCall>> {
    acquire(&ACTIVE_CALLS).get(&(block as usize)).cloned()
}

fn block_atomic_slots(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: `block` points to a live `AsyncBlock`; `internal[1..3]` are runtime-owned words.
    unsafe {
        let base = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*base.add(1), &*base.add(2))
    }
}

fn read_block_status(block: *mut AsyncBlock) -> HRESULT {
    block_atomic_slots(block).0.load(Ordering::Acquire) as u32 as i32
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider_fn) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    let entry = Arc::new(AsyncCall {
        provider: provider_fn,
        context_addr: context as usize,
        identity_addr: identity as usize,
        phase: Mutex::new(CallPhase::Pending),
        ready: Condvar::new(),
    });
    {
        let mut table = acquire(&ACTIVE_CALLS);
        let key = block as usize;
        if table.contains_key(&key) {
            return E_INVALIDARG;
        }
        let (status_slot, size_slot) = block_atomic_slots(block);
        status_slot.store(E_PENDING as u32 as usize, Ordering::Release);
        size_slot.store(0, Ordering::Release);
        table.insert(key, Arc::clone(&entry));
    }
    let hr = entry.invoke(OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        XAsyncComplete(block, hr, 0);
    }
    S_OK
}

pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    extern "system" fn run_provider_work(raw_block: *mut c_void, canceled: bool) {
        let blk = raw_block.cast::<AsyncBlock>();
        let Some(entry) = lookup_call(blk) else {
            return;
        };
        let hr = if canceled {
            E_ABORT
        } else {
            entry.invoke(OP_DO_WORK, blk, 0, std::ptr::null_mut())
        };
        if hr != E_PENDING {
            XAsyncComplete(blk, hr, 0);
        }
    }
    if block.is_null() || lookup_call(block).is_none() {
        return E_INVALIDARG;
    }
    // SAFETY: `block` is registered in `ACTIVE_CALLS` and live.
    let q_handle = unsafe { (*block).queue };
    match resolve_queue(q_handle) {
        Some(q) => q.submit(
            PORT_WORK,
            delay_ms,
            WorkClosure::from_raw(block.cast(), run_provider_work),
        ),
        None => E_INVALIDARG,
    }
}

pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if let Some(entry) = lookup_call(block) {
        finalize_call(entry, block, result, required_size);
    }
}

/// Completes `block` only if the active call still belongs to `expected_ctx`,
/// preventing a canceled background worker from completing a reused `AsyncBlock`.
fn complete_matching_context(
    block: *mut AsyncBlock,
    expected_ctx: usize,
    result: HRESULT,
    payload_bytes: usize,
) {
    let Some(entry) = lookup_call(block) else {
        return;
    };
    if entry.context_addr != expected_ctx {
        return;
    }
    finalize_call(entry, block, result, payload_bytes);
}

fn finalize_call(
    entry: Arc<AsyncCall>,
    block: *mut AsyncBlock,
    result: HRESULT,
    payload_bytes: usize,
) {
    extern "system" fn dispatch_completion(raw_block: *mut c_void, _canceled: bool) {
        let blk = raw_block.cast::<AsyncBlock>();
        // SAFETY: block remains alive until completion callback returns.
        if let Some(cb) = unsafe { (*blk).callback } {
            cb(blk);
        }
    }
    if result == E_PENDING {
        return;
    }
    {
        let mut phase = acquire(&entry.phase);
        if *phase != CallPhase::Pending {
            return;
        }
        *phase = CallPhase::Completing;
    }

    // Read queue handle and completion routine while status is still `E_PENDING`
    // so the title cannot reclaim `block` underneath us.
    // SAFETY: `block` stays live until terminal status is published below.
    let (q_handle, completion_cb) = unsafe { ((*block).queue, (*block).callback) };
    let (status_slot, size_slot) = block_atomic_slots(block);
    let release_immediately = result < 0 || payload_bytes == 0;
    if release_immediately {
        // Invoke `OP_CLEANUP` unlocked so re-entrant status checks/cancels never deadlock,
        // while keeping `block` in `ACTIVE_CALLS` and `E_PENDING` until cleanup completes.
        entry.invoke(OP_CLEANUP, block, 0, std::ptr::null_mut());
    }

    {
        // Hold `ACTIVE_CALLS` across entry removal and status publication so
        // concurrent `XAsyncGetStatus(wait=true)` either observes the active
        // entry and waits on `ready`, or misses it after terminal status is live.
        let mut table = acquire(&ACTIVE_CALLS);
        let mut phase = acquire(&entry.phase);
        let key = block as usize;
        if release_immediately
            && table
                .get(&key)
                .is_some_and(|current| Arc::ptr_eq(current, &entry))
        {
            table.remove(&key);
        }
        size_slot.store(payload_bytes, Ordering::Release);
        status_slot.store(result as u32 as usize, Ordering::Release);
        *phase = CallPhase::Published(result);
        entry.ready.notify_all();
    }

    if completion_cb.is_some() {
        let closure = WorkClosure::from_raw(block.cast(), dispatch_completion);
        match resolve_queue(q_handle) {
            Some(q) if q.submit(PORT_COMPLETION, 0, closure) == S_OK => {}
            _ => closure.invoke(true),
        }
    }
}

pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if wait && let Some(entry) = lookup_call(block) {
        // Wait for the call to publish, then answer from the block itself: the
        // title sees whatever its block holds once the wait is over.
        let published = entry.ready.wait_while(acquire(&entry.phase), |p| {
            !matches!(*p, CallPhase::Published(_))
        });
        drop(published);
    }
    read_block_status(block)
}

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = read_block_status(block);
    if hr >= 0 {
        // SAFETY: `out` checked non-null.
        unsafe { out.write(block_atomic_slots(block).1.load(Ordering::Acquire)) };
    }
    hr
}

pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(entry) = lookup_call(block) {
        if *acquire(&entry.phase) != CallPhase::Pending {
            return;
        }
        entry.invoke(OP_CANCEL, block, 0, std::ptr::null_mut());
        finalize_call(entry, block, E_ABORT, 0);
    }
}

pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = read_block_status(block);
    let payload_size = block_atomic_slots(block).1.load(Ordering::Acquire);
    if hr < 0 || payload_size == 0 {
        if hr >= 0 && !used.is_null() {
            // SAFETY: `used` checked non-null.
            unsafe { used.write(0) };
        }
        return hr;
    }

    // Validate and claim ownership under `ACTIVE_CALLS` so concurrent getters
    // cannot double-read or race `OP_CLEANUP`, while preserving the call on
    // retriable validation errors.
    let claimed = {
        let mut table = acquire(&ACTIVE_CALLS);
        let key = block as usize;
        let Some(entry) = table.get(&key) else {
            return E_ILLEGAL_METHOD_CALL;
        };
        if entry.identity_addr != identity as usize {
            return E_INVALIDARG;
        }
        if buffer_size < payload_size || buffer.is_null() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        match table.remove(&key) {
            Some(entry) => entry,
            None => return E_ILLEGAL_METHOD_CALL,
        }
    };

    let result_hr = claimed.invoke(OP_GET_RESULT, block, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: `used` checked non-null.
        unsafe { used.write(payload_size) };
    }
    claimed.invoke(OP_CLEANUP, block, 0, std::ptr::null_mut());
    result_hr
}

// === Convenience Helpers for HLE Async Providers ===

pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type ImmediatePayload = Result<Vec<u8>, HRESULT>;
    extern "system" fn immediate_provider(op: u32, raw_data: *const ProviderData) -> HRESULT {
        // SAFETY: runtime supplies valid `ProviderData` and boxed `ImmediatePayload`.
        let data = unsafe { &*raw_data };
        let payload_ptr = data.context.cast::<ImmediatePayload>();
        match op {
            // SAFETY: frees the box allocated in `finished_with`.
            OP_CLEANUP => drop(unsafe { Box::from_raw(payload_ptr) }),
            OP_BEGIN => {
                // SAFETY: payload remains live until `XAsyncComplete` triggers cleanup.
                let (hr, byte_len) = match unsafe { &*payload_ptr } {
                    Ok(buf) => (S_OK, buf.len()),
                    Err(err) => (*err, 0),
                };
                XAsyncComplete(data.block, hr, byte_len);
            }
            // SAFETY: caller buffer size validated in `XAsyncGetResult`.
            OP_GET_RESULT => unsafe {
                if let Ok(buf) = &*payload_ptr {
                    data.buffer.cast::<u8>().copy_from(buf.as_ptr(), buf.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let raw_ctx = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        raw_ctx.cast(),
        identity,
        std::ptr::null(),
        Some(immediate_provider),
    );
    if hr < 0 {
        // SAFETY: `XAsyncBegin` rejected registration so cleanup will not run.
        drop(unsafe { Box::from_raw(raw_ctx) });
    }
    hr
}

pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    type DeferredFn = Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>;
    enum JobSlot {
        Runnable(DeferredFn),
        Finished(Vec<u8>),
        Vacant,
    }
    struct DeferredJob {
        slot: Mutex<JobSlot>,
        disposed: AtomicBool,
    }
    extern "system" fn deferred_provider(op: u32, raw_data: *const ProviderData) -> HRESULT {
        // SAFETY: `context` holds an `Arc<DeferredJob>` reference owned until `OP_CLEANUP`.
        let data = unsafe { &*raw_data };
        let job_ptr = data.context.cast::<DeferredJob>();
        match op {
            op_code if op_code == OP_CLEANUP => {
                // SAFETY: consumes the `Arc` reference handed to `XAsyncBegin`.
                let owned = unsafe { Arc::from_raw(job_ptr.cast_const()) };
                owned.disposed.store(true, Ordering::Release);
            }
            OP_BEGIN => {
                // Clone an `Arc` before spawning so cancellation (`OP_CLEANUP`) cannot
                // free `DeferredJob` while the background worker is still executing.
                // SAFETY: `job_ptr` is alive for the duration of `OP_BEGIN`.
                let worker_job = unsafe {
                    Arc::increment_strong_count(job_ptr.cast_const());
                    Arc::from_raw(job_ptr.cast_const())
                };
                let task_fn = {
                    let mut slot_guard = acquire(&worker_job.slot);
                    match std::mem::replace(&mut *slot_guard, JobSlot::Vacant) {
                        JobSlot::Runnable(f) => Some(f),
                        other => {
                            *slot_guard = other;
                            None
                        }
                    }
                };
                let block_addr = data.block as usize;
                let expected_ctx = Arc::as_ptr(&worker_job) as usize;
                spawn_title_worker("xasync: deferred work", move || {
                    let outcome = task_fn.map_or(Err(E_ABORT), |f| f());
                    if worker_job.disposed.load(Ordering::Acquire) {
                        return;
                    }
                    let (hr, byte_len) = match outcome {
                        Ok(payload) => {
                            let len = payload.len();
                            *acquire(&worker_job.slot) = JobSlot::Finished(payload);
                            (S_OK, len)
                        }
                        Err(err) => (err, 0),
                    };
                    // Keeping `worker_job` live across completion ensures `expected_ctx`
                    // cannot be recycled for a newly allocated call on the same block.
                    let block = block_addr as *mut AsyncBlock;
                    complete_matching_context(block, expected_ctx, hr, byte_len);
                });
            }
            // SAFETY: caller buffer size validated in `XAsyncGetResult`.
            OP_GET_RESULT => unsafe {
                let guard = acquire(&(*job_ptr).slot);
                if let JobSlot::Finished(bytes) = &*guard {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }

    let job = Arc::new(DeferredJob {
        slot: Mutex::new(JobSlot::Runnable(Box::new(work))),
        disposed: AtomicBool::new(false),
    });
    let raw_job = Arc::into_raw(job);
    let hr = XAsyncBegin(
        block,
        raw_job.cast_mut().cast(),
        identity,
        std::ptr::null(),
        Some(deferred_provider),
    );
    if hr < 0 {
        // SAFETY: `XAsyncBegin` rejected registration; release our owned `Arc`.
        drop(unsafe { Arc::from_raw(raw_job) });
    }
    hr
}

pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: `T: Copy` has a valid byte representation of `size_of::<T>()` bytes.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn run_provider(op: u32, raw_data: *const ProviderData) -> HRESULT {
        // SAFETY: runtime supplies valid `ProviderData`.
        let data = unsafe { &*raw_data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: `context` carries the `Work` function pointer supplied to `XAsyncRun`.
                let func = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                func(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work_fn) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work_fn as *mut c_void,
        identity,
        std::ptr::null(),
        Some(run_provider),
    )
}

// === COM Interface Object Returned by `QueryApiImpl` ===

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;

extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0
    missing::<21> as *const (),        // 0xa8
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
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
            let sender = acquire(&self.entered).take();
            if let Some(sender) = sender {
                sender.send(()).ok();
            }
        }

        fn wait_unblock(&self) {
            let receiver = acquire(&self.unblock).take();
            if let Some(receiver) = receiver {
                receiver.recv().ok();
            }
        }

        fn signal_finished(&self) {
            let sender = acquire(&self.finished).take();
            if let Some(sender) = sender {
                sender.send(()).ok();
            }
        }

        fn record(&self, tag: &'static str) {
            acquire(&self.log).push(tag);
            *acquire(&self.recorded_on) = Some(std::thread::current().id());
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

        // Immediately recycle the exact same block address for a second pending call.
        let (go2_tx, go2_rx) = channel::<()>();
        assert_eq!(
            pending_with(&mut *blk, id_second, move || {
                let _ = go2_rx.recv();
                Ok(vec![0x77, 0x88])
            }),
            S_OK
        );

        // Release worker #1; it must exit safely without affecting call #2.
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

            // Insufficient buffer must fail without discarding the result.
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

            // Wrong identity must fail without discarding the result.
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
            // SAFETY: fixture outlives `XTaskQueueTerminate(wait=true)`.
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record(if canceled {
                "delayed_canceled"
            } else {
                "delayed_normal"
            });
        }
        extern "system" fn on_terminated(ctx: *mut c_void) {
            // SAFETY: fixture outlives `XTaskQueueTerminate(wait=true)`.
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record("hook_done");
        }

        let q = new_queue(0, 0);
        let (fx, _, _, _) = BlockingFixture::new();
        let ctx_ptr = Arc::as_ptr(&fx) as *mut c_void;

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, PORT_WORK, 5_000, ctx_ptr, Some(delayed_work)),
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
        assert_eq!(*acquire(&fx.log), vec!["delayed_canceled", "hook_done"]);
        assert!(!XTaskQueueDispatch(q, PORT_WORK, 0));
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, PORT_WORK, 0, ctx_ptr, Some(delayed_work)),
            E_ABORT
        );
        XTaskQueueCloseHandle(q);

        // A short delay and no termination callback: the callback has still run
        // canceled when `wait = true` returns, and nothing was left on the port.
        let short_q = new_queue(0, 0);
        let (short_fx, _, _, _) = BlockingFixture::new();
        let short_ptr = Arc::as_ptr(&short_fx) as *mut c_void;
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(short_q, PORT_WORK, 25, short_ptr, Some(delayed_work)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(short_q, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*acquire(&short_fx.log), vec!["delayed_canceled"]);
        assert!(
            !XTaskQueueDispatch(short_q, PORT_WORK, 0),
            "the terminated queue took the delayed callback"
        );
        XTaskQueueCloseHandle(short_q);
    }

    #[test]
    fn terminate_wait_true_drains_all_dispatch_modes_in_order() {
        extern "system" fn active_work_cb(ctx: *mut c_void, canceled: bool) {
            // SAFETY: `BlockingFixture` lives past `XTaskQueueTerminate(wait=true)`.
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            assert!(!canceled, "active task began before termination");
            fx.signal_entered();
            fx.wait_unblock();
            fx.record("in_flight_done");
        }
        extern "system" fn backlog_work_cb(ctx: *mut c_void, canceled: bool) {
            // SAFETY: `BlockingFixture` lives past `XTaskQueueTerminate(wait=true)`.
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record(if canceled {
                "queued_canceled"
            } else {
                "queued_normal"
            });
        }
        extern "system" fn hook_cb(ctx: *mut c_void) {
            // SAFETY: `BlockingFixture` lives past `XTaskQueueTerminate(wait=true)`.
            let fx = unsafe { &*ctx.cast::<BlockingFixture>() };
            fx.record("terminated");
        }

        for mode in [0u32, 1, 2, 3] {
            // Manual and immediate work ports run beside a manual completion port;
            // thread-pool and serialized queues use the mode for both ports.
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
                            PORT_WORK,
                            0,
                            ctx_va as *mut c_void,
                            Some(active_work_cb)
                        ),
                        S_OK
                    );
                    Some(std::thread::spawn(move || {
                        assert!(XTaskQueueDispatch(
                            q_va as *const Queue,
                            PORT_WORK,
                            WAIT_INFINITE
                        ));
                    }))
                }
                3 => Some(std::thread::spawn(move || {
                    assert_eq!(
                        XTaskQueueSubmitDelayedCallback(
                            q_va as *const Queue,
                            PORT_WORK,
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
                            PORT_WORK,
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

            // Queue a second item (queued on serialized, delayed on thread-pool) to verify cancellation.
            let expect_cancel = mode == 1 || mode == 2;
            if mode == 2 {
                assert_eq!(
                    XTaskQueueSubmitDelayedCallback(
                        q,
                        PORT_WORK,
                        0,
                        ctx_va as *mut c_void,
                        Some(backlog_work_cb)
                    ),
                    S_OK
                );
            } else if mode == 1 {
                // A long delay on the thread-pool completion port, canceled by terminate.
                let (backlog_ctx, wait_ms) = (ctx_va as *mut c_void, 5_000);
                let late = XTaskQueueSubmitDelayedCallback(
                    q,
                    PORT_COMPLETION,
                    wait_ms,
                    backlog_ctx,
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
                    acquire(&fx.log).is_empty(),
                    "mode={mode}: the termination callback ran while a callback was in flight"
                );
            }
            unblock_tx.send(()).unwrap();
            assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), S_OK);
            stopper.join().unwrap();
            if let Some(th) = driver {
                th.join().unwrap();
            }

            let events = acquire(&fx.log).clone();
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
            // SAFETY: context lives until channel receives.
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

        // Empty queue: hook must NOT run synchronously (would deadlock on `unblock_tx`).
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
        let hook_thread = acquire(&fx1.recorded_on).expect("the hook recorded its thread");
        assert_ne!(
            hook_thread,
            std::thread::current().id(),
            "wait=false ran the hook on the caller"
        );
        XTaskQueueCloseHandle(empty_q);

        // Busy queue closed immediately after `wait=false`: `Queue` drops immediately,
        // `QueueLifecycle` drops after work + termination hook complete.
        let (fx2, entered2, unblock2, done2) = BlockingFixture::new();
        let raw_fx2 = Arc::as_ptr(&fx2) as *mut c_void;
        let q_arc = Queue::create([
            Port::create(DispatchMode::ThreadPool),
            Port::create(DispatchMode::ThreadPool),
        ]);
        let q_weak = Arc::downgrade(&q_arc);
        let lc_weak = Arc::downgrade(&q_arc.lifecycle);
        let raw_queue = Arc::into_raw(q_arc);

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(raw_queue, PORT_WORK, 0, raw_fx2, Some(busy_work)),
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
        assert_eq!(*acquire(&fx2.log), vec!["work", "hook"]);
        wait_weak_gone(&lc_weak, Duration::from_secs(2));
    }

    #[test]
    fn composite_queue_termination_is_isolated_from_base_queue() {
        extern "system" fn tag_base(ctx: *mut c_void, canceled: bool) {
            let log = unsafe { &*ctx.cast::<Mutex<Vec<(&'static str, bool)>>>() };
            acquire(log).push(("base", canceled));
        }
        extern "system" fn tag_comp(ctx: *mut c_void, canceled: bool) {
            let log = unsafe { &*ctx.cast::<Mutex<Vec<(&'static str, bool)>>>() };
            acquire(log).push(("comp", canceled));
        }

        let primary = new_queue(0, 0);
        let mut p_work = std::ptr::null();
        let mut p_comp = std::ptr::null();
        assert_eq!(XTaskQueueGetPort(primary, PORT_WORK, &mut p_work), S_OK);
        assert_eq!(
            XTaskQueueGetPort(primary, PORT_COMPLETION, &mut p_comp),
            S_OK
        );
        let mut comp = std::ptr::null();
        assert_eq!(XTaskQueueCreateComposite(p_work, p_comp, &mut comp), S_OK);

        let log = Box::new(Mutex::new(Vec::<(&'static str, bool)>::new()));
        let raw_log = (&*log as *const Mutex<Vec<(&'static str, bool)>>)
            .cast_mut()
            .cast();

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(primary, PORT_WORK, 0, raw_log, Some(tag_base)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(comp, PORT_WORK, 0, raw_log, Some(tag_comp)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(primary, PORT_WORK, 0, raw_log, Some(tag_base)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(comp, PORT_COMPLETION, 0, raw_log, Some(tag_comp)),
            S_OK
        );

        assert_eq!(
            XTaskQueueTerminate(comp, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*acquire(&log), vec![("comp", true), ("comp", true)]);
        // The terminated composite refuses new work and has nothing to dispatch.
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(comp, PORT_WORK, 0, raw_log, Some(tag_comp)),
            E_ABORT
        );
        assert!(!XTaskQueueDispatch(comp, PORT_WORK, 0));

        assert!(XTaskQueueDispatch(primary, PORT_WORK, 0));
        assert!(XTaskQueueDispatch(primary, PORT_WORK, 0));
        assert!(!XTaskQueueDispatch(primary, PORT_WORK, 0));
        assert_eq!(
            *acquire(&log),
            vec![
                ("comp", true),
                ("comp", true),
                ("base", false),
                ("base", false)
            ]
        );
        XTaskQueueCloseHandle(comp);
        XTaskQueueCloseHandle(primary);

        // Shared serialized port: terminating composite does not wait on base's in-flight task.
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
        assert_eq!(XTaskQueueGetPort(ser_primary, PORT_WORK, &mut sw), S_OK);
        assert_eq!(
            XTaskQueueGetPort(ser_primary, PORT_COMPLETION, &mut sc),
            S_OK
        );
        assert_eq!(XTaskQueueCreateComposite(sw, sc, &mut ser_comp), S_OK);

        let (fx, entered, unblock, done) = BlockingFixture::new();
        let raw_fx = Arc::as_ptr(&fx) as *mut c_void;

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(ser_primary, PORT_WORK, 0, raw_fx, Some(ser_block)),
            S_OK
        );
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(ser_comp, PORT_WORK, 0, raw_fx, Some(ser_comp_task)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(ser_primary, PORT_WORK, 0, raw_fx, Some(ser_base_tail)),
            S_OK
        );

        assert_eq!(
            XTaskQueueTerminate(ser_comp, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(*acquire(&fx.log), vec!["comp_c"]);

        unblock.send(()).unwrap();
        done.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(*acquire(&fx.log), vec!["comp_c", "base1", "base2"]);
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

        // Manual queue drops Queue, Port, and QueueLifecycle immediately.
        let manual_q = Queue::create([
            Port::create(DispatchMode::Manual),
            Port::create(DispatchMode::Manual),
        ]);
        let manual_weak_q = Arc::downgrade(&manual_q);
        let manual_weak_port = Arc::downgrade(&manual_q.ports[PORT_WORK as usize]);
        let manual_weak_lc = Arc::downgrade(&manual_q.lifecycle);
        let raw_manual = Arc::into_raw(manual_q);

        let no_ctx = std::ptr::null_mut();
        for _ in 0..2 {
            let queued =
                XTaskQueueSubmitDelayedCallback(raw_manual, PORT_WORK, 0, no_ctx, Some(noop));
            assert_eq!(queued, S_OK);
        }
        XTaskQueueCloseHandle(raw_manual);
        assert!(manual_weak_q.upgrade().is_none());
        assert!(manual_weak_port.upgrade().is_none());
        assert!(manual_weak_lc.upgrade().is_none());

        // Serialized queue closed while busy drops Queue immediately and QueueLifecycle after draining.
        let (fx, entered, unblock, done) = BlockingFixture::new();
        let raw_fx = Arc::as_ptr(&fx) as *mut c_void;
        let ser_q = Queue::create([
            Port::create(DispatchMode::Serialized),
            Port::create(DispatchMode::Manual),
        ]);
        let ser_weak_q = Arc::downgrade(&ser_q);
        let ser_weak_lc = Arc::downgrade(&ser_q.lifecycle);
        let raw_ser = Arc::into_raw(ser_q);

        assert_eq!(
            XTaskQueueSubmitDelayedCallback(raw_ser, PORT_WORK, 0, raw_fx, Some(ser_hold)),
            S_OK
        );
        entered.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(raw_ser, PORT_WORK, 0, raw_fx, Some(ser_tail)),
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
            if op == OP_CLEANUP && !data.context.is_null() {
                let probe = unsafe { &*data.context.cast::<CleanupProbe>() };
                let observed = XAsyncGetStatus(data.block, false);
                probe
                    .polled_status
                    .store(observed as u32 as usize, Ordering::Release);
                // Re-entrant completion must be ignored without deadlock.
                let blk = data.block;
                XAsyncComplete(blk, E_INVALIDARG, 0);
                let sender = acquire(&probe.entered).take();
                if let Some(sender) = sender {
                    sender.send(()).ok();
                }
                let receiver = acquire(&probe.release).take();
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

            // Block must be immediately reusable after `wait=true` returns.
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

        // Concurrent completion vs `XAsyncGetStatus(wait=true)` stress loop.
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

    /// A monitor callback that blocks while a delayed callback is being delivered
    /// holds up that one delivery only: another queue's delayed callback still
    /// arrives on time, because every delayed callback waits on a thread of its own.
    #[test]
    fn a_stalled_delayed_delivery_leaves_other_queues_delayed_callbacks_on_time() {
        struct Stall {
            inside: Mutex<Option<Sender<()>>>,
            go_on: Mutex<Option<Receiver<()>>>,
        }
        extern "system" fn stalling_monitor(ctx: *mut c_void, _queue: *const Queue, _port: u32) {
            // SAFETY: `Stall` outlives both queues.
            let stall = unsafe { &*ctx.cast::<Stall>() };
            let inside = acquire(&stall.inside).take();
            if let Some(inside) = inside {
                inside.send(()).ok();
            }
            let go_on = acquire(&stall.go_on).take();
            if let Some(go_on) = go_on {
                go_on.recv_timeout(Duration::from_secs(5)).ok();
            }
        }
        extern "system" fn ignore(_ctx: *mut c_void, _canceled: bool) {}
        extern "system" fn report(ctx: *mut c_void, canceled: bool) {
            // SAFETY: the slot outlives the queue it was submitted to.
            let slot = unsafe { &*ctx.cast::<Mutex<Option<Sender<bool>>>>() };
            let sender = acquire(slot).take();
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
        let first = XTaskQueueSubmitDelayedCallback(stuck, PORT_WORK, 10, no_ctx, Some(ignore));
        assert_eq!(first, S_OK);
        inside_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let (ran_tx, ran_rx) = channel();
        let slot = Box::new(Mutex::new(Some(ran_tx)));
        let slot_ptr = (&*slot as *const Mutex<Option<Sender<bool>>>)
            .cast_mut()
            .cast();
        let free = new_queue(1, 1);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(free, PORT_WORK, 20, slot_ptr, Some(report)),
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

    /// Terminating a queue whose delayed callbacks are still waiting runs each of them
    /// canceled on the thread that was waiting for it, never on the terminating
    /// caller's thread; with `wait = true` they finish before the termination callback,
    /// which runs on the caller.
    #[test]
    fn delayed_callbacks_canceled_by_terminate_run_on_their_own_threads() {
        use std::thread::ThreadId;
        struct Trace {
            seen: Mutex<Vec<(&'static str, ThreadId)>>,
            hook_done: Mutex<Option<Sender<()>>>,
        }
        extern "system" fn delayed(ctx: *mut c_void, canceled: bool) {
            // SAFETY: `Trace` outlives every callback of the queue.
            let trace = unsafe { &*ctx.cast::<Trace>() };
            let tag = if canceled { "canceled" } else { "ran" };
            acquire(&trace.seen).push((tag, std::thread::current().id()));
        }
        extern "system" fn terminated(ctx: *mut c_void) {
            // SAFETY: `Trace` outlives every callback of the queue.
            let trace = unsafe { &*ctx.cast::<Trace>() };
            acquire(&trace.seen).push(("terminated", std::thread::current().id()));
            let sender = acquire(&trace.hook_done).take();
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
                XTaskQueueSubmitDelayedCallback(q, PORT_WORK, 5_000, trace_ptr, Some(delayed)),
                S_OK
            );
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, PORT_WORK, 5_000, trace_ptr, Some(delayed)),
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

            let seen = acquire(&trace.seen).clone();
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
            assert_ne!(
                seen[0].1, seen[1].1,
                "wait={wait}: two delayed callbacks shared one thread"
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

    /// `XAsyncGetStatus(wait = true)` waits for the call on the block, then reports
    /// the status word the block holds at that moment, not the result it waited for.
    #[test]
    fn get_status_wait_reports_the_blocks_status_word() {
        let q = new_queue(0, 0);
        let mut blk = empty_block(q);
        let id = 0xC001usize as *const c_void;
        assert_eq!(finished_with(&mut *blk, id, Ok(vec![5, 6, 7, 8])), S_OK);
        assert_eq!(XAsyncGetStatus(&mut *blk, true), S_OK);

        // The call keeps its result until it is taken; the block's word changes under it.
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
