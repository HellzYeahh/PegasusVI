//! PegasusVI lock-wait & frame-stall watchdog.
//!
//! Each worker thread owns a cache-line-isolated wait slot updated via relaxed
//! atomics when blocking on a lock, fence, or pipeline build. A low-frequency
//! watchdog thread ticks a coarse millisecond clock every 100 ms and logs a
//! complete wait snapshot if frame progress freezes for `PEGASUS_STALL_S`.

use std::cell::Cell;
use std::io::Write;
use std::path::Path;
use std::sync::atomic;
use std::sync::{self};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
use windows_sys::Win32::System::Threading::{
    GetCurrentThreadId, GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
};

/// Active blocking reason recorded in a thread's watchdog slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)] // packed into AtomicU32 wait slot
pub(crate) enum WaitActivity {
    Nothing = 0u32,
    Idle = 1,
    GuardsLock = 2,
    JournalLock = 3,
    ReadingWait = 4,
    ChangeWait = 5,
    Handler = 6,
    CardWait = 7,
    LineWait = 8,
    WideWait = 9,
    PipelineWait = 10,
    PipelineMake = 11,
}
pub(crate) use WaitActivity as Doing;

impl WaitActivity {
    fn decode(raw: u32) -> Self {
        match raw {
            1 => Self::Idle,
            2 => Self::GuardsLock,
            3 => Self::JournalLock,
            4 => Self::ReadingWait,
            5 => Self::ChangeWait,
            6 => Self::Handler,
            7 => Self::CardWait,
            8 => Self::LineWait,
            9 => Self::WideWait,
            10 => Self::PipelineWait,
            11 => Self::PipelineMake,
            _ => Self::Nothing,
        }
    }
}

const MAX_THREADS: usize = 256;

#[repr(align(64))]
struct ThreadSlot {
    tid: atomic::AtomicU32,
    state: atomic::AtomicU32,
    detail: atomic::AtomicU64,
    started_ms: atomic::AtomicU64,
    #[cfg(feature = "diagnostics")]
    wait_events: atomic::AtomicU64,
    #[cfg(feature = "diagnostics")]
    lock_acquires: atomic::AtomicU64,
}

impl ThreadSlot {
    const fn empty() -> Self {
        Self {
            tid: atomic::AtomicU32::new(0),
            state: atomic::AtomicU32::new(0),
            detail: atomic::AtomicU64::new(0),
            started_ms: atomic::AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            wait_events: atomic::AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            lock_acquires: atomic::AtomicU64::new(0),
        }
    }
}

static THREAD_SLOTS: [ThreadSlot; MAX_THREADS] = [const { ThreadSlot::empty() }; MAX_THREADS];
static ALLOCATED_SLOTS: atomic::AtomicU32 = atomic::AtomicU32::new(0);
static COARSE_CLOCK_MS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STACK_DUMPER: sync::OnceLock<fn()> = sync::OnceLock::new();

/// Last thread ID and coarse timestamp for `watch` locks (`[0]` guards, `[1]` journal).
pub(crate) static TAKER: [[atomic::AtomicU64; 2]; 2] =
    [const { [const { atomic::AtomicU64::new(0) }; 2] }; 2];

thread_local! {
    static THREAD_SLOT_IDX: Cell<u32> = const { Cell::new(u32::MAX) };
}

fn elapsed_process_ms() -> u64 {
    static BOOT: sync::OnceLock<Instant> = sync::OnceLock::new();
    BOOT.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn coarse_now_ms() -> u64 {
    let cached = COARSE_CLOCK_MS.load(atomic::Ordering::Relaxed);
    if cached != 0 {
        cached
    } else {
        elapsed_process_ms()
    }
}

fn current_tid() -> u32 {
    // SAFETY: Win32 thread ID query has no preconditions.
    unsafe { GetCurrentThreadId() }
}

fn current_slot() -> Option<&'static ThreadSlot> {
    let idx = THREAD_SLOT_IDX
        .try_with(|cell| {
            let mut val = cell.get();
            if val == u32::MAX {
                val = ALLOCATED_SLOTS
                    .fetch_add(1, atomic::Ordering::Relaxed)
                    .min(MAX_THREADS as u32);
                if (val as usize) < MAX_THREADS {
                    THREAD_SLOTS[val as usize]
                        .tid
                        .store(current_tid(), atomic::Ordering::Relaxed);
                }
                cell.set(val);
            }
            val
        })
        .ok()?;
    THREAD_SLOTS.get(idx as usize)
}

fn tracy_wait_zone(activity: WaitActivity) -> pegasus_tracy::Zone {
    let connected = pegasus_tracy::connected();
    if !connected || matches!(activity, WaitActivity::Nothing) {
        return pegasus_tracy::Zone::off(); // inactive zone
    }
    let loc = match activity {
        WaitActivity::Nothing => unreachable!(),
        WaitActivity::Idle => pegasus_tracy::location!("pegasus stall: idle"),
        WaitActivity::GuardsLock => pegasus_tracy::location!("pegasus stall: guards lock"),
        WaitActivity::JournalLock => pegasus_tracy::location!("pegasus stall: journal lock"),
        WaitActivity::ReadingWait => pegasus_tracy::location!("pegasus stall: reading wait"),
        WaitActivity::ChangeWait => pegasus_tracy::location!("pegasus stall: mapping change wait"),
        WaitActivity::Handler => pegasus_tracy::location!("pegasus stall: guard fault handler"),
        WaitActivity::CardWait => pegasus_tracy::location!("pegasus stall: GPU fence wait"),
        WaitActivity::LineWait => pegasus_tracy::location!("pegasus stall: flight queue wait"),
        WaitActivity::WideWait => pegasus_tracy::location!("pegasus stall: wide refresh wait"),
        WaitActivity::PipelineWait => pegasus_tracy::location!("pegasus stall: pipeline wait"),
        WaitActivity::PipelineMake => pegasus_tracy::location!("pegasus stall: pipeline build"),
    };
    pegasus_tracy::Zone::at(loc)
}

/// RAII guard restoring the calling thread's prior stall-slot state on drop.
pub(crate) struct WaitGuard {
    saved: Option<(u32, u64, u64)>,
    #[allow(dead_code)]
    tracy_zone: pegasus_tracy::Zone,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if let (Some((prev_state, prev_detail, prev_ms)), Some(slot)) = (self.saved, current_slot())
        {
            slot.state.store(prev_state, atomic::Ordering::Relaxed);
            slot.detail.store(prev_detail, atomic::Ordering::Relaxed);
            slot.started_ms.store(prev_ms, atomic::Ordering::Relaxed);
        }
    }
}

/// Marks the current thread as blocked on `activity` with context `arg`.
pub(crate) fn doing(activity: WaitActivity, arg: u64) -> WaitGuard {
    let tracy_zone = tracy_wait_zone(activity);
    let Some(slot) = current_slot() else {
        return WaitGuard {
            saved: None,
            tracy_zone,
        };
    };
    #[cfg(feature = "diagnostics")]
    {
        let prev_cnt = slot.wait_events.load(atomic::Ordering::Relaxed);
        slot.wait_events
            .store(prev_cnt + 1, atomic::Ordering::Relaxed);
    }
    let saved = (
        slot.state.load(atomic::Ordering::Relaxed),
        slot.detail.load(atomic::Ordering::Relaxed),
        slot.started_ms.load(atomic::Ordering::Relaxed),
    );
    slot.detail.store(arg, atomic::Ordering::Relaxed);
    slot.started_ms
        .store(coarse_now_ms(), atomic::Ordering::Relaxed);
    slot.state.store(activity as u32, atomic::Ordering::Relaxed);
    WaitGuard {
        saved: Some(saved),
        tracy_zone,
    }
}

/// Returns delta `[wait_events, lock_acquires]` across all thread slots since the previous call.
#[cfg(feature = "diagnostics")]
pub(crate) use drain_wait_counters as notes;

#[cfg(feature = "diagnostics")]
pub(crate) fn drain_wait_counters() -> [u64; 2] {
    static PREV_WAIT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
    static PREV_LOCK: atomic::AtomicU64 = atomic::AtomicU64::new(0);
    let active_len = (ALLOCATED_SLOTS.load(atomic::Ordering::Relaxed) as usize).min(MAX_THREADS);
    let total_waits: u64 = THREAD_SLOTS[..active_len]
        .iter()
        .map(|s| s.wait_events.load(atomic::Ordering::Relaxed))
        .sum();
    let total_locks: u64 = THREAD_SLOTS[..active_len]
        .iter()
        .map(|s| s.lock_acquires.load(atomic::Ordering::Relaxed))
        .sum();
    [
        total_waits.saturating_sub(PREV_WAIT.swap(total_waits, atomic::Ordering::Relaxed)),
        total_locks.saturating_sub(PREV_LOCK.swap(total_locks, atomic::Ordering::Relaxed)),
    ]
}

/// Records ownership of `watch` lock `idx` (`0` = guards, `1` = journal).
pub(crate) fn took(idx: usize) {
    #[cfg(feature = "diagnostics")]
    if let Some(slot) = current_slot() {
        let prev = slot.lock_acquires.load(atomic::Ordering::Relaxed);
        slot.lock_acquires
            .store(prev + 1, atomic::Ordering::Relaxed);
    }
    let tid = u64::from(current_tid());
    let ts = coarse_now_ms();
    if TAKER[idx][0].load(atomic::Ordering::Relaxed) != tid {
        TAKER[idx][0].store(tid, atomic::Ordering::Relaxed);
    }
    if TAKER[idx][1].load(atomic::Ordering::Relaxed) != ts {
        TAKER[idx][1].store(ts, atomic::Ordering::Relaxed);
    }
}

fn stall_threshold_secs() -> u64 {
    static SECS: sync::OnceLock<u64> = sync::OnceLock::new();
    *SECS.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_STALL_S")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(20)
    })
}

/// Starts the background stall-monitoring thread once if `PEGASUS_STALL_S > 0`.
pub(crate) use launch_watchdog as start;

pub(crate) fn launch_watchdog() {
    static INIT: sync::Once = sync::Once::new();
    let threshold = stall_threshold_secs();
    if threshold == 0 {
        return;
    }
    INIT.call_once(move || {
        COARSE_CLOCK_MS.store(elapsed_process_ms(), atomic::Ordering::Relaxed);
        let _ = std::thread::Builder::new()
            .name(String::from("pegasus-stall"))
            .spawn(move || monitor_loop(threshold));
    });
}

fn monitor_loop(threshold_s: u64) {
    let mut last_frame = crate::frame::frame_index();
    let mut progress_at = Instant::now();
    let mut escalation = 0u8;

    loop {
        std::thread::sleep(Duration::from_millis(100));
        COARSE_CLOCK_MS.store(elapsed_process_ms(), atomic::Ordering::Relaxed);
        let () = crate::host::tick();

        let cur_frame = crate::frame::frame_index();
        if cur_frame != last_frame {
            last_frame = cur_frame;
            progress_at = Instant::now();
            escalation = 0;
            continue;
        }

        let stalled_s = progress_at.elapsed().as_secs();
        if escalation == 0 && stalled_s >= threshold_s {
            escalation = 1;
            say(&format!(
                "no frame progress for {stalled_s}s at frame {last_frame}"
            ));
        } else if escalation == 1 && stalled_s >= threshold_s.saturating_mul(3) {
            escalation = 2;
            say(&format!(
                "extended stall ({stalled_s}s) at frame {last_frame}"
            ));
            dump_stacks_once("extended stall with zero frame progress");
        }
    }
}

/// Registers the loader's thread stack-dump callback.
pub(crate) fn stacks_with(callback: fn()) {
    let _ = STACK_DUMPER.set(callback);
}

fn dump_stacks_once(reason: &str) {
    static DUMPED: atomic::AtomicBool = atomic::AtomicBool::new(false);
    let Some(&dump_fn) = STACK_DUMPER.get() else {
        return;
    };
    if !DUMPED.swap(true, atomic::Ordering::Relaxed) {
        tracing::warn!(
            reason,
            "pegasus stall watchdog triggering one-shot stack dump"
        );
        dump_fn();
    }
}

fn query_thread_name(tid: u32) -> String {
    fn description(tid: u32) -> Option<String> {
        // SAFETY: a successful OpenThread gives us one handle. The returned
        // description is owned separately and released after decoding.
        unsafe {
            let handle =
                std::ptr::NonNull::new(OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid))?;
            let mut ptr = std::ptr::null_mut();
            let result = GetThreadDescription(handle.as_ptr(), &mut ptr);
            let text = (result >= 0 && !ptr.is_null()).then(|| {
                let len = (0..256).find(|&i| *ptr.add(i) == 0).unwrap_or(256);
                let name = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
                LocalFree(ptr.cast());
                name
            });
            CloseHandle(handle.as_ptr());
            text
        }
    }
    description(tid).unwrap_or_default()
}

/// Logs all blocked worker threads, queue holds, and watch-lock owners under `reason`.
pub(crate) fn say(reason: &str) {
    let now = elapsed_process_ms();
    let count = (ALLOCATED_SLOTS.load(atomic::Ordering::Relaxed) as usize).min(MAX_THREADS);

    let mut blocked_rows = Vec::new();
    let mut idle_count = 0usize;

    for slot in &THREAD_SLOTS[..count] {
        let activity = WaitActivity::decode(slot.state.load(atomic::Ordering::Relaxed));
        if matches!(activity, WaitActivity::Nothing) {
            continue;
        }
        if matches!(activity, WaitActivity::Idle) {
            idle_count += 1;
            continue;
        }
        let tid = slot.tid.load(atomic::Ordering::Relaxed);
        let detail = slot.detail.load(atomic::Ordering::Relaxed);
        let wait_ms = now.saturating_sub(slot.started_ms.load(atomic::Ordering::Relaxed));
        blocked_rows.push(format!(
            "tid={tid} \"{}\" state={activity:?} arg={detail:#x} duration={wait_ms}ms",
            query_thread_name(tid),
        ));
    }

    let held_queues = crate::queue::standing_report();
    let (guards_held, journal_held, extra_lock_info) = crate::watch::lock_contention();

    let describe_owner = |idx: usize| -> String {
        let owner_tid = TAKER[idx][0].load(atomic::Ordering::Relaxed);
        let when_ms = TAKER[idx][1].load(atomic::Ordering::Relaxed);
        format!(
            "tid={owner_tid} \"{}\" ({}ms ago)",
            query_thread_name(owner_tid as u32),
            now.saturating_sub(when_ms),
        )
    };

    let submit_state = crate::host::submit_phase_now();
    let banner = format!(
        "pegasus stall [{reason}]: {submit_state} | blocked={} idle={} | guards={} ({}) | journal={} ({}) | {}",
        blocked_rows.len(),
        idle_count,
        if guards_held { "HELD" } else { "free" },
        describe_owner(0),
        if journal_held { "HELD" } else { "free" },
        describe_owner(1),
        extra_lock_info,
    );

    if let Some(data_dir) = pegasus_core::env::var_os("PEGASUS_DATA_DIR") {
        let log_path = Path::new(&data_dir).join("stalls.log");
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
        {
            let _ = writeln!(file, "{banner}");
            for row in blocked_rows.iter().chain(&held_queues) {
                let _ = writeln!(file, "  {row}");
            }
        }
    }

    tracing::warn!("{banner}");
    for row in blocked_rows.iter().chain(&held_queues) {
        tracing::warn!("  {row}");
    }
}
