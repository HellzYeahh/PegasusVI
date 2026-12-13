//! Clean-room PegasusVI Async FIFO Host Submission Pipeline.
//!
//! Offloads `ID3D12CommandQueue::Wait` / `ExecuteCommandLists` / `Signal` /
//! COM list release for prepared late graphics submissions onto a single
//! dedicated, event/condvar-parked worker thread (`pegasus-submit`), keeping
//! RAGE's submit thread free to prepare subsequent submissions, signal fences,
//! and reach `Present` without blocking on `nvwgf2umx.dll` / `D3D12Core.dll`
//! kernel submission latency (`5.5–6.9 ms/frame` measured in Pass 6 Stage 1).
//!
//! # Ordering & Multi-Hardware Invariants
//! 1. **Single-owner D3D12 queue serialization:** `ID3D12CommandQueue` requires
//!    external synchronization. While any packet is pending on `pegasus-submit`,
//!    `pegasus-submit` is the sole caller of `Wait`/`ExecuteCommandLists`/`Signal`
//!    on `MAIN`. Any direct caller (`Present`, `execute_own`, `run_own`,
//!    `tiles_send`, `settle`, `relay_card_back`, sync `execute`, compute queue
//!    interop, or D3D12 debug polling) calls [`drain()`] first.
//! 2. **Zero title-memory races:** All title-memory reads (`defer_fill`,
//!    `watch::ask_once`, `take_snapshots`, `card_before`) finish synchronously
//!    on the caller thread before [`enqueue()`] is invoked.
//! 3. **Zero spin-burn on 6C/8C/16C CPUs:** When empty, `pegasus-submit` parks
//!    immediately on `Condvar::wait` (`0.0%` idle CPU, never preempting RAGE's
//!    8 parallel command-list recording workers).
//! 4. **Bounded depth & deadlock freedom:** Backpressure caps queue depth at
//!    [`MAX_QUEUED_PACKETS`]; `pegasus-submit` NEVER acquires `Host::submitted`,
//!    so callers holding `Host::submitted` can safely call [`drain()`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandList;

use crate::host;

/// Maximum queued submission packets before the producer applies backpressure.
pub(crate) const MAX_QUEUED_PACKETS: usize = 16;

/// One fully prepared late submission packet handed to `pegasus-submit`.
pub(crate) struct SubmitPacket {
    pub(crate) queue: usize,
    pub(crate) lists: Vec<Option<ID3D12CommandList>>,
    pub(crate) deferred_closes: Vec<crate::pegasus_coalesce::DeferredClose>,
    pub(crate) ops: Vec<crate::pegasus_async::SubmitOp>,
    pub(crate) final_fence: u64,
    pub(crate) copy_wait: Option<u64>,
    pub(crate) deferred_sends: bool,
    pub(crate) flush_wc: bool,
    pub(crate) sent_slot: Option<Arc<crate::cardzones::SendingSlot>>,
}

// SAFETY: `ID3D12CommandList` COM interfaces are free-threaded and owned
// exclusively by this packet until `ExecuteCommandLists` + `Signal` complete.
unsafe impl Send for SubmitPacket {}

/// Generic bounded FIFO worker queue with lock-free idle `drain()` fast path.
///
/// Separated from D3D12 types so strict FIFO ordering, drain barrier semantics,
/// and backpressure are directly unit-testable without a GPU.
struct FifoWorker<T: Send + 'static> {
    state: Arc<FifoState<T>>,
    in_flight: Arc<AtomicUsize>,
}

struct FifoState<T> {
    lock: Mutex<FifoInner<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    drained: Condvar,
}

struct FifoInner<T> {
    queue: VecDeque<T>,
    active: bool,
    shutdown: bool,
}

impl<T: Send + 'static> FifoWorker<T> {
    fn spawn(
        name: &str,
        max_depth: usize,
        mut execute: impl FnMut(T) + Send + 'static,
    ) -> Option<Self> {
        let state = Arc::new(FifoState {
            lock: Mutex::new(FifoInner {
                queue: VecDeque::with_capacity(max_depth),
                active: false,
                shutdown: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            drained: Condvar::new(),
        });
        let in_flight = Arc::new(AtomicUsize::new(0));
        let st = state.clone();
        let inf = in_flight.clone();

        let builder = std::thread::Builder::new().name(name.into());
        let started = builder.spawn(move || {
            // Register as a frame thread with the host before taking the first packet.
            host::mark_frame_thread();
            loop {
                let item = {
                    let mut guard = st.lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(pkt) = guard.queue.pop_front() {
                            guard.active = true;
                            st.not_full.notify_one();
                            break Some(pkt);
                        }
                        if guard.shutdown {
                            break None;
                        }
                        let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                        guard = st.not_empty.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let Some(pkt) = item else {
                    break;
                };
                execute(pkt);
                let remaining = inf.fetch_sub(1, Ordering::AcqRel) - 1;
                let mut guard = st.lock.lock().unwrap_or_else(|e| e.into_inner());
                guard.active = false;
                if remaining == 0 && guard.queue.is_empty() {
                    st.drained.notify_all();
                }
            }
        });

        match started {
            Ok(_) => Some(Self { state, in_flight }),
            Err(e) => {
                tracing::warn!(error = %e, thread = name, "pegasus_submit: failed to spawn async submission worker");
                None
            }
        }
    }

    fn enqueue(&self, item: T, max_depth: usize) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        let mut guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.queue.len() >= max_depth {
            guard = self
                .state
                .not_full
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
        guard.queue.push_back(item);
        drop(guard);
        self.state.not_empty.notify_one();
    }

    #[inline]
    fn pending(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    fn drain(&self) {
        if self.in_flight.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.active || !guard.queue.is_empty() || self.in_flight.load(Ordering::Acquire) > 0
        {
            guard = self
                .state
                .drained
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    fn shutdown(self) {
        self.drain();
        let mut guard = self.state.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        drop(guard);
        self.state.not_empty.notify_all();
    }
}

static WORKER: OnceLock<Option<FifoWorker<SubmitPacket>>> = OnceLock::new();

fn worker() -> Option<&'static FifoWorker<SubmitPacket>> {
    WORKER
        .get_or_init(|| {
            FifoWorker::spawn("pegasus-submit", MAX_QUEUED_PACKETS, |packet| {
                if let Some(host) = crate::host::host() {
                    host.execute_async_packet(packet);
                }
            })
        })
        .as_ref()
}

/// Enqueues `packet` for strictly-ordered asynchronous execution on
/// `pegasus-submit`. Returns `Err(packet)` if the worker could not be started
/// so the caller can execute synchronously without losing work.
pub(crate) fn enqueue(packet: SubmitPacket) -> Result<(), SubmitPacket> {
    let Some(w) = worker() else {
        return Err(packet);
    };
    w.enqueue(packet, MAX_QUEUED_PACKETS);
    Ok(())
}

/// Waits until every packet previously passed to [`enqueue`] has completed
/// `ExecuteCommandLists` and `Signal` on the host D3D12 command queue.
///
/// Single atomic load (`Acquire`) fast path when the worker has not been
/// started or no packets are in flight.
#[inline]
pub(crate) fn drain() {
    let Some(Some(w)) = WORKER.get() else {
        return;
    };
    w.drain();
}

/// Number of submission packets currently queued or executing on `pegasus-submit`.
#[inline]
#[allow(dead_code)]
pub(crate) fn pending() -> usize {
    match WORKER.get() {
        Some(Some(w)) => w.pending(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_queue_preserves_strict_order_and_drains_cleanly() {
        let log = Arc::new(Mutex::new(Vec::<usize>::new()));
        let log_w = log.clone();
        let w = FifoWorker::spawn("test-submit-fifo", 8, move |n: usize| {
            log_w.lock().unwrap().push(n);
        })
        .expect("spawn test worker");

        // Fast-path drain when idle.
        assert_eq!(w.pending(), 0);
        w.drain();

        for packet in 0..500 {
            w.enqueue(packet, 8);
            if packet % 37 == 0 {
                w.drain();
                assert_eq!(w.pending(), 0);
                let seen = log.lock().unwrap();
                assert_eq!(seen.len(), packet + 1);
                assert_eq!(*seen.last().unwrap(), packet);
            }
        }
        w.drain();
        assert_eq!(w.pending(), 0);
        let final_log = log.lock().unwrap().clone();
        assert_eq!(final_log, (0..500).collect::<Vec<_>>());
        w.shutdown();
    }

    #[test]
    fn backpressure_bounds_in_flight_depth_without_deadlock() {
        let max_seen = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let count = Arc::new(AtomicUsize::new(0));
        let max_w = max_seen.clone();
        let act_w = active.clone();
        let cnt_w = count.clone();

        let w = FifoWorker::spawn("test-submit-bp", 4, move |_: u32| {
            let cur = act_w.fetch_add(1, Ordering::AcqRel) + 1;
            max_w.fetch_max(cur, Ordering::AcqRel);
            std::thread::sleep(std::time::Duration::from_micros(200));
            act_w.fetch_sub(1, Ordering::AcqRel);
            cnt_w.fetch_add(1, Ordering::AcqRel);
        })
        .expect("spawn bp worker");

        for i in 0..24u32 {
            w.enqueue(i, 4);
            // Bounded: at most 4 queued + 1 active = 5 in flight.
            assert!(w.pending() <= 5, "pending exceeded bound: {}", w.pending());
        }
        w.drain();
        assert_eq!(count.load(Ordering::Acquire), 24);
        assert_eq!(
            max_seen.load(Ordering::Acquire),
            1,
            "worker must serialize strictly one packet at a time"
        );
        w.shutdown();
    }
}
