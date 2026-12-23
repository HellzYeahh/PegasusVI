//! Diagnostics-only (`feature = "diagnostics"`) runtime telemetry hub.
//!
//! Tracks per-frame submission copies, recording/submission CPU & thread timings,
//! tracked global heap allocations, fence event latencies, GPU wait histograms,
//! address-space residency walks, and cross-module diagnostics reports printed on
//! each periodic frame-rate boundary via [`log`].

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, GetProcessTimes, GetThreadTimes,
};

/// Monotonic diagnostic counters reset and normalized per frame on each [`log`] call.
#[allow(dead_code)]
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum CopyMetric {
    Submissions = 0,
    Copies = 1,
    CopyBytes = 2,
    Refreshes = 3,
    RefreshBytes = 4,
    Skipped = 5,
    SkippedBytes = 6,
    Runs = 7,
    RunUs = 8,
    Queries = 9,
    QueryUs = 10,
    MoveUs = 11,
    Unmapped = 12,
    Watches = 13,
    WatchUs = 14,
    Checked = 15,
    Unchanged = 16,
    Fallbacks = 17,
    GuardFaults = 18,
    Frames = 19,
    RecordCalls = 20,
    RecordNs = 21,
    PipelineWaitUs = 22,
    DynamicAsked = 23,
    DynamicRefused = 24,
    DynamicNs = 25,
    NoteNs = 26,
    GpuWrites = 27,
    SnapshotUs = 28,
    BackCompared = 29,
    SparseUs = 30,
    GuardUs = 31,
    WholeBytes = 32,
    BackSubmissions = 33,
    PaceWaits = 34,
    PaceUs = 35,
    UntilRecordUs = 36,
    UntilSubmitUs = 37,
    TailUs = 38,
    ResetNs = 39,
    BackScanUs = 40,
    BackDiffer = 41,
    BackSyncUs = 42,
    Forced = 43,
    GpuWritesLeftOut = 44,
    GpuWritesLeftOutBytes = 45,
    WaitChecks = 46,
    WaitCheckNs = 47,
    HostLists = 48,
    HostListNs = 49,
    HostListsNotRun = 50,
    HostListsOver = 51,
    PartsTogether = 52,
    WholeUs = 53,
    CardUnder2 = 54,
    Card2To8 = 55,
    Card8To32 = 56,
    CardOver32 = 57,
    CardUnder2Us = 58,
    Card2To8Us = 59,
    Card8To32Us = 60,
    CardOver32Us = 61,
    NothingBack = 62,
    NothingBackUs = 63,
    WaitsForGroups = 64,
    WaitsForBuffers = 65,
    IndirectBounded = 66,
    TimedGroups = 67,
    TimedOutsideUs = 68,
    TimedOutsideFirstUs = 69,
    UntimedCommands = 70,
}
pub(crate) use CopyMetric as C;

const COUNTER_CAPACITY: usize = 80;
static COUNTER_BANK: [AtomicU64; COUNTER_CAPACITY] =
    [const { AtomicU64::new(0) }; COUNTER_CAPACITY];

/// Increments counter `metric` by `delta`.
#[inline]
pub(crate) fn add(metric: CopyMetric, delta: u64) {
    COUNTER_BANK[metric as usize].fetch_add(delta, Ordering::Relaxed);
}

/// Reads the current value of counter `metric` without resetting it.
#[inline]
pub(crate) fn count(metric: CopyMetric) -> u64 {
    COUNTER_BANK[metric as usize].load(Ordering::Relaxed)
}

const MEM_LOCATIONS: [&str; 9] = [
    "pcw",
    "pcb",
    "mapped",
    "card",
    "up",
    "dir-pc",
    "dir-card",
    "faults-pc",
    "strides-pc",
];
const HOT_PC_LOCATIONS: [&str; 4] = ["pcw", "pcb", "dir-pc", "strides-pc"];
const TRACKED_SLOW_LIMIT: usize = 24;

#[derive(Default)]
struct CommandTelemetry {
    range_copies: HashMap<(usize, usize), (u64, u64, u64, u32)>,
    whole_ranges: HashMap<(usize, usize), (u64, u64)>,
    compare_ranges: HashMap<(usize, usize), (u64, u64)>,
    wait_buckets: HashMap<String, (u64, u64)>,
    longest_wait: (u64, String),
    timed_entries: HashMap<String, (u64, u64, u64)>,
    location_totals: [(u64, u64); 4 + MEM_LOCATIONS.len()],
    hot_keys: Vec<String>,
    hot_bindings: HashMap<String, (String, u64)>,
}

fn telemetry_lock() -> &'static Mutex<CommandTelemetry> {
    static TELEM: OnceLock<Mutex<CommandTelemetry>> = OnceLock::new();
    TELEM.get_or_init(|| Mutex::new(CommandTelemetry::default()))
}

/// Records an unwatched whole-range copy of `len` bytes at `addr` taking `micros`.
pub(crate) fn whole(addr: usize, len: usize, micros: u64) {
    add(CopyMetric::WholeUs, micros);
    let mut state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    let rec = state.whole_ranges.entry((addr, len)).or_insert((0, 0));
    rec.0 += 1;
    rec.1 += micros;
}

/// Returns the normalized command key if `note` belongs to the slowest tracked programs.
pub(crate) fn where_wanted(note: &str) -> Option<String> {
    let state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    if state.hot_keys.is_empty() {
        return None;
    }
    let key = normalize_command_key(note);
    state.hot_keys.iter().any(|k| k == &key).then_some(key)
}

/// Stores the latest binding summary for a tracked slow command key.
pub(crate) fn where_note(key: String, binding_desc: String) {
    let mut state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    let slot = state.hot_bindings.entry(key).or_insert((String::new(), 0));
    slot.0 = binding_desc;
    slot.1 += 1;
}

fn parse_mem_tags(note: &str) -> Option<Vec<&str>> {
    let marker = "{mem ";
    let pos = note.rfind(marker)?;
    let tail = &note[pos + marker.len()..];
    let body = tail.split('}').next().unwrap_or("");
    Some(body.split(',').collect())
}

/// Accumulates a timed command duration (`millis`) by normalized key and memory tags.
pub(crate) fn command_took(note: &str, millis: f64) {
    let micros = (millis * 1000.0) as u64;
    let key = normalize_command_key(note);
    let mut state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tags) = parse_mem_tags(note) {
        let has_tag = |needle: &str| tags.contains(&needle);
        let mut bump = |idx: usize| {
            state.location_totals[idx].0 += 1;
            state.location_totals[idx].1 += micros;
        };
        let host_copy_pc = has_tag("pcw") || has_tag("pcb");
        bump(usize::from(!host_copy_pc));
        let any_hot_pc = HOT_PC_LOCATIONS.iter().any(|&w| has_tag(w));
        bump(if any_hot_pc { 2 } else { 3 });
        for (offset, &word) in MEM_LOCATIONS.iter().enumerate() {
            if has_tag(word) {
                bump(4 + offset);
            }
        }
    }
    let entry = state.timed_entries.entry(key).or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 += micros;
    if micros > entry.2 {
        entry.2 = micros;
    }
}

fn normalize_command_key(note: &str) -> String {
    let head = note.split(" | ").next().unwrap_or(note);
    let verb = head.split(' ').next().unwrap_or("");
    if let Some(open) = head.find('[')
        && let Some(close) = head.find(']')
        && open < close
    {
        return format!("{verb} {}", &head[open..=close]);
    }
    let mut iter = head.split(' ');
    match (iter.next(), iter.next()) {
        (Some(a), Some(b)) => format!("{a} {b}"),
        (Some(a), None) => a.to_owned(),
        _ => String::new(),
    }
}

/// Records a GPU wait of `micros` for a submission described lazily by `describe`.
pub(crate) fn card_waited(micros: u64, describe: impl FnOnce() -> String) {
    let (count_m, time_m) = if micros < 2_000 {
        (CopyMetric::CardUnder2, CopyMetric::CardUnder2Us)
    } else if micros < 8_000 {
        (CopyMetric::Card2To8, CopyMetric::Card2To8Us)
    } else if micros < 32_000 {
        (CopyMetric::Card8To32, CopyMetric::Card8To32Us)
    } else {
        (CopyMetric::CardOver32, CopyMetric::CardOver32Us)
    };
    add(count_m, 1);
    add(time_m, micros);

    let summary = describe();
    let mut state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    let slot = state.wait_buckets.entry(summary.clone()).or_insert((0, 0));
    slot.0 += 1;
    slot.1 += micros;
    if micros > state.longest_wait.0 {
        state.longest_wait = (micros, summary);
    }
}

/// Records a post-submission write-back comparison on `[addr, addr + len)`.
pub(crate) fn compared(addr: usize, len: usize, written_back: usize) {
    crate::regions::compared(addr, len, written_back);
    let mut state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    let slot = state.compare_ranges.entry((addr, len)).or_insert((0, 0));
    slot.0 += 1;
    slot.1 += written_back as u64;
}

/// Records a submission copy of `len` bytes from `addr` taking `micros`.
pub(crate) fn range(addr: usize, len: usize, micros: u64, mem_kind: u32) {
    crate::regions::refreshed(addr, len, micros);
    let mut state = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    let slot = state
        .range_copies
        .entry((addr, len))
        .or_insert((0, 0, 0, mem_kind));
    slot.0 += 1;
    slot.1 += len as u64;
    slot.2 += micros;
}

// === Tracked diagnostics global allocator ===

static TIER_LIVE_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static TIER_LIVE_BLOCKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const BIG_ALLOC_CUTOFF: usize = 32 << 20;
const BIG_ALLOC_CAP: usize = 64;
static BIG_ALLOC_ADDR: [AtomicUsize; BIG_ALLOC_CAP] =
    [const { AtomicUsize::new(0) }; BIG_ALLOC_CAP];
static BIG_ALLOC_LEN: [AtomicU64; BIG_ALLOC_CAP] = [const { AtomicU64::new(0) }; BIG_ALLOC_CAP];

#[inline]
fn size_bucket(len: usize) -> usize {
    match len {
        0..4_096 => 0,
        4_096..65_536 => 1,
        65_536..1_048_576 => 2,
        _ => 3,
    }
}

#[inline]
fn adjust_tier_counters(len: usize, live: bool) {
    let bucket = size_bucket(len);
    if live {
        TIER_LIVE_BYTES[bucket].fetch_add(len as u64, Ordering::Relaxed);
        TIER_LIVE_BLOCKS[bucket].fetch_add(1, Ordering::Relaxed);
    } else {
        TIER_LIVE_BYTES[bucket].fetch_sub(len as u64, Ordering::Relaxed);
        TIER_LIVE_BLOCKS[bucket].fetch_sub(1, Ordering::Relaxed);
    }
}

fn update_big_registry(ptr: *mut u8, len: usize, insert: bool) {
    if len < BIG_ALLOC_CUTOFF {
        return;
    }
    let raw_va = ptr as usize;
    if insert {
        for slot in 0..BIG_ALLOC_CAP {
            if BIG_ALLOC_ADDR[slot]
                .compare_exchange(0, raw_va, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                BIG_ALLOC_LEN[slot].store(len as u64, Ordering::Relaxed);
                return;
            }
        }
    } else {
        for slot in 0..BIG_ALLOC_CAP {
            if BIG_ALLOC_ADDR[slot].load(Ordering::Relaxed) == raw_va {
                BIG_ALLOC_LEN[slot].store(0, Ordering::Relaxed);
                BIG_ALLOC_ADDR[slot].store(0, Ordering::Relaxed);
                return;
            }
        }
    }
}

fn format_big_allocs() -> String {
    let mut sizes: Vec<u64> = BIG_ALLOC_LEN
        .iter()
        .map(|slot| slot.load(Ordering::Relaxed))
        .filter(|&bytes| bytes > 0)
        .collect();
    if sizes.is_empty() {
        return String::from("none");
    }
    sizes.sort_unstable_by_key(|&b| Reverse(b));
    let parts: Vec<String> = sizes.iter().map(|&b| format!("{:.2}", to_mib(b))).collect();
    parts.join(", ")
}

struct InstrumentedAlloc<A>(A);

// SAFETY: Delegates directly to `A` while updating lock-free diagnostic counters.
unsafe impl<A: GlobalAlloc> GlobalAlloc for InstrumentedAlloc<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Forwarded from caller.
        let mem = unsafe { self.0.alloc(layout) };
        if !mem.is_null() {
            adjust_tier_counters(layout.size(), true);
            update_big_registry(mem, layout.size(), true);
        }
        mem
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Forwarded from caller.
        let mem = unsafe { self.0.alloc_zeroed(layout) };
        if !mem.is_null() {
            adjust_tier_counters(layout.size(), true);
            update_big_registry(mem, layout.size(), true);
        }
        mem
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        adjust_tier_counters(layout.size(), false);
        update_big_registry(ptr, layout.size(), false);
        // SAFETY: Forwarded from caller.
        unsafe { self.0.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Unregister prior address before realloc so concurrent address reuse never collides.
        update_big_registry(ptr, layout.size(), false);
        // SAFETY: Forwarded from caller.
        let grown = unsafe { self.0.realloc(ptr, layout, new_size) };
        if grown.is_null() {
            update_big_registry(ptr, layout.size(), true);
        } else {
            adjust_tier_counters(layout.size(), false);
            adjust_tier_counters(new_size, true);
            update_big_registry(grown, new_size, true);
        }
        grown
    }
}

#[global_allocator]
static DIAG_GLOBAL_ALLOC: InstrumentedAlloc<System> = InstrumentedAlloc(System);

// === Thread CPU timing, frame phase latencies, and title fence events ===

fn clock_us() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_micros() as u64
}

fn thread_id() -> u32 {
    // SAFETY: Win32 thread ID query has no preconditions.
    unsafe { GetCurrentThreadId() }
}

fn ft_to_micros(ft: FILETIME) -> u64 {
    ((u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)) / 10
}

fn read_thread_cpu_us() -> (u64, u64) {
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: Valid pseudo-handle for current thread and four stack output structs.
    unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    (ft_to_micros(user), ft_to_micros(kernel))
}

fn read_process_cpu_us() -> (u64, u64) {
    let mut times = [FILETIME::default(); 4];
    // SAFETY: Valid pseudo-handle for current process and four stack output structs.
    unsafe {
        let proc_handle = GetCurrentProcess();
        let (p0, p1, p2, p3) = (
            &mut times[0] as *mut FILETIME,
            &mut times[1] as *mut FILETIME,
            &mut times[2] as *mut FILETIME,
            &mut times[3] as *mut FILETIME,
        );
        GetProcessTimes(proc_handle, p0, p1, p2, p3);
    }
    (ft_to_micros(times[3]), ft_to_micros(times[2]))
}

static PRESENT_STAMP_US: AtomicU64 = AtomicU64::new(0);
static SUBMIT_STAMP_US: AtomicU64 = AtomicU64::new(0);
static FIRST_RECORD_SEEN: AtomicBool = AtomicBool::new(true);
static FIRST_SUBMIT_SEEN: AtomicBool = AtomicBool::new(true);

#[derive(Default, Clone, Copy)]
struct SubmitterRecord {
    count: u64,
    between_wall_us: u64,
    between_user_us: u64,
    between_kern_us: u64,
    between_rec_ns: u64,
    lock_us: u64,
    prep_us: u64,
    inside_user_us: u64,
    inside_kern_us: u64,
    inside_wall_us: u64,
}

struct ThreadActivity {
    submitters: HashMap<u32, SubmitterRecord>,
    recorders: HashMap<u32, (u64, u64)>,
}

fn thread_activity() -> &'static Mutex<ThreadActivity> {
    static ACTIVITY: OnceLock<Mutex<ThreadActivity>> = OnceLock::new();
    ACTIVITY.get_or_init(|| {
        Mutex::new(ThreadActivity {
            submitters: HashMap::new(),
            recorders: HashMap::new(),
        })
    })
}

thread_local! {
    static PRIOR_SUBMIT_EXIT: Cell<Option<(u64, u64, u64)>> = const { Cell::new(None) };
    static CURRENT_SUBMIT_START: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
    static GAP_RECORD_NS: Cell<u64> = const { Cell::new(0) };
    static LOCAL_REC_BATCH: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static RELAY_MARKER: Cell<bool> = const { Cell::new(false) };
}

/// Marks the calling thread as an internal relay thread for fence attribution.
pub(crate) use mark_relay_thread as own_thread;

pub(crate) fn mark_relay_thread() {
    RELAY_MARKER.set(true);
}

#[derive(Default)]
struct FenceTracker {
    waiting: HashMap<usize, (u64, u32)>,
    by_asker: HashMap<u32, (u64, u64)>,
    recent_signal: (u64, u32),
}

fn fence_tracker() -> &'static Mutex<FenceTracker> {
    static TRACKER: OnceLock<Mutex<FenceTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| Mutex::new(FenceTracker::default()))
}

static FENCE_SIGNALED: AtomicU64 = AtomicU64::new(0);
static FENCE_LATENCY_US: AtomicU64 = AtomicU64::new(0);
static FENCE_MAX_US: AtomicU64 = AtomicU64::new(0);
static FENCE_RELAY_SIGNALED: AtomicU64 = AtomicU64::new(0);
static SIGNAL_PRE_RECORD_FRAMES: AtomicU64 = AtomicU64::new(0);
static SIGNAL_TO_RECORD_US: AtomicU64 = AtomicU64::new(0);
static SIGNAL_SAME_THREAD: AtomicU64 = AtomicU64::new(0);

/// Notes that the title armed `event_handle` on an unreached fence value.
pub(crate) fn fence_asked(event_handle: usize) {
    let mut tracker = fence_tracker().lock().unwrap_or_else(|e| e.into_inner());
    tracker
        .waiting
        .insert(event_handle, (clock_us(), thread_id()));
}

/// Notes that a previously armed fence `event_handle` was signaled.
pub(crate) fn fence_set(event_handle: usize) {
    let now = clock_us();
    let mut tracker = fence_tracker().lock().unwrap_or_else(|e| e.into_inner());
    let Some((armed_at, tid)) = tracker.waiting.remove(&event_handle) else {
        return;
    };
    let waited = now.saturating_sub(armed_at);
    FENCE_SIGNALED.fetch_add(1, Ordering::Relaxed);
    FENCE_LATENCY_US.fetch_add(waited, Ordering::Relaxed);
    FENCE_MAX_US.fetch_max(waited, Ordering::Relaxed);
    if RELAY_MARKER.get() {
        FENCE_RELAY_SIGNALED.fetch_add(1, Ordering::Relaxed);
    }
    let rec = tracker.by_asker.entry(tid).or_insert((0, 0));
    rec.0 += 1;
    rec.1 += waited;
    tracker.recent_signal = (now, tid);
}

fn check_signal_before_record(call_begin_us: u64) {
    let (sig_us, asker_tid) = fence_tracker()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .recent_signal;
    if sig_us > PRESENT_STAMP_US.load(Ordering::Relaxed) && sig_us <= call_begin_us {
        SIGNAL_PRE_RECORD_FRAMES.fetch_add(1, Ordering::Relaxed);
        SIGNAL_TO_RECORD_US.fetch_add(call_begin_us - sig_us, Ordering::Relaxed);
        SIGNAL_SAME_THREAD.fetch_add(u64::from(asker_tid == thread_id()), Ordering::Relaxed);
    }
}

/// Accounts for one command-list recording call that began at `started`.
pub(crate) fn recorded(started: Instant) {
    let elapsed_ns = started.elapsed().as_nanos() as u64;
    add(CopyMetric::RecordCalls, 1);
    add(CopyMetric::RecordNs, elapsed_ns);

    if !FIRST_RECORD_SEEN.load(Ordering::Relaxed)
        && !FIRST_RECORD_SEEN.swap(true, Ordering::Relaxed)
    {
        let start_us = clock_us().saturating_sub(elapsed_ns / 1000);
        let gap = start_us.saturating_sub(PRESENT_STAMP_US.load(Ordering::Relaxed));
        add(CopyMetric::UntilRecordUs, gap);
        check_signal_before_record(start_us);
    }

    GAP_RECORD_NS.set(GAP_RECORD_NS.get() + elapsed_ns);
    let (sum_ns, sum_calls) = LOCAL_REC_BATCH.get();
    let updated_ns = sum_ns + elapsed_ns;
    let updated_calls = sum_calls + 1;
    if updated_ns < 2_000_000 {
        LOCAL_REC_BATCH.set((updated_ns, updated_calls));
        return;
    }
    LOCAL_REC_BATCH.set((0, 0));
    let tid = thread_id();
    let mut act = thread_activity().lock().unwrap_or_else(|e| e.into_inner());
    let rec = act.recorders.entry(tid).or_insert((0, 0));
    rec.0 += updated_ns;
    rec.1 += updated_calls;
}

/// Records entry into `ExecuteCommandLists` prior to acquiring the submission lock.
pub(crate) use on_submission_enter as submission_begins;

pub(crate) fn on_submission_enter() {
    let now = clock_us();
    if !FIRST_SUBMIT_SEEN.load(Ordering::Relaxed)
        && !FIRST_SUBMIT_SEEN.swap(true, Ordering::Relaxed)
    {
        let gap = now.saturating_sub(PRESENT_STAMP_US.load(Ordering::Relaxed));
        add(CopyMetric::UntilSubmitUs, gap);
    }
    let (user_us, kern_us) = read_thread_cpu_us();
    CURRENT_SUBMIT_START.set((user_us, kern_us, now));
    let rec_ns = GAP_RECORD_NS.replace(0);

    if let Some((prev_wall, prev_user, prev_kern)) = PRIOR_SUBMIT_EXIT.get() {
        let mut act = thread_activity().lock().unwrap_or_else(|e| e.into_inner());
        let st = act.submitters.entry(thread_id()).or_default();
        st.between_wall_us += now.saturating_sub(prev_wall);
        st.between_user_us += user_us.saturating_sub(prev_user);
        st.between_kern_us += kern_us.saturating_sub(prev_kern);
        st.between_rec_ns += rec_ns;
    }
}

/// Records completion of a submission along with lock-wait and pre-prepare durations.
pub(crate) fn submission_ends(lock_us: u64, prep_us: u64) {
    let now = clock_us();
    SUBMIT_STAMP_US.store(now, Ordering::Relaxed);
    let (user_us, kern_us) = read_thread_cpu_us();
    let (start_user, start_kern, start_wall) = CURRENT_SUBMIT_START.get();
    PRIOR_SUBMIT_EXIT.set(Some((now, user_us, kern_us)));
    GAP_RECORD_NS.set(0);

    let mut act = thread_activity().lock().unwrap_or_else(|e| e.into_inner());
    let st = act.submitters.entry(thread_id()).or_default();
    st.count += 1;
    st.lock_us += lock_us;
    st.prep_us += prep_us;
    st.inside_user_us += user_us.saturating_sub(start_user);
    st.inside_kern_us += kern_us.saturating_sub(start_kern);
    st.inside_wall_us += now.saturating_sub(start_wall);
}

/// Records the start of `Present` before back-buffer copy.
pub(crate) use on_present_begin as present_begins;

pub(crate) fn on_present_begin() {
    let tail = clock_us().saturating_sub(SUBMIT_STAMP_US.load(Ordering::Relaxed));
    add(CopyMetric::TailUs, tail);
}

/// Records completion of a presented frame and arms post-present latency gates.
pub(crate) use on_frame_presented as presented;

pub(crate) fn on_frame_presented() {
    add(CopyMetric::Frames, 1);
    PRESENT_STAMP_US.store(clock_us(), Ordering::Relaxed);
    FIRST_RECORD_SEEN.store(false, Ordering::Relaxed);
    FIRST_SUBMIT_SEEN.store(false, Ordering::Relaxed);
}

struct ProcessMemInfo {
    working_set: u64,
    private_bytes: u64,
    page_faults: u64,
    avail_phys: u64,
    avail_commit: u64,
}

fn sample_process_memory() -> ProcessMemInfo {
    let mut pmc = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: Plain Win32 POD struct filled by `GlobalMemoryStatusEx`.
    let mut msx: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    msx.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: Current process pseudo-handle and properly sized output buffers.
    unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
        GlobalMemoryStatusEx(&mut msx);
    }
    let (_, avail_phys) = pegasus_core::sim::clamp_physical_ram_for_process(
        msx.ullTotalPhys,
        msx.ullAvailPhys,
        crate::host::resident_private_bytes(),
    );
    let avail_commit = pegasus_core::sim::clamp_avail_pagefile_for_process(
        msx.ullAvailPageFile,
        msx.ullTotalPageFile,
        msx.ullTotalPhys,
        crate::host::commit_bytes(),
    );
    ProcessMemInfo {
        working_set: pmc.WorkingSetSize as u64,
        private_bytes: pmc.PagefileUsage as u64,
        page_faults: u64::from(pmc.PageFaultCount),
        avail_phys,
        avail_commit,
    }
}

fn join_or_none(items: &[String]) -> String {
    if items.is_empty() {
        String::from("none")
    } else {
        items.join(", ")
    }
}

#[inline]
fn to_mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

struct FrameNormalized([f64; COUNTER_CAPACITY]);

impl FrameNormalized {
    #[inline]
    fn raw(&self, metric: CopyMetric) -> f64 {
        self.0[metric as usize]
    }
    #[inline]
    fn mb_dec(&self, metric: CopyMetric) -> f64 {
        self.raw(metric) / 1e6
    }
    #[inline]
    fn us_to_ms(&self, metric: CopyMetric) -> f64 {
        self.raw(metric) / 1e3
    }
    #[inline]
    fn ns_to_ms(&self, metric: CopyMetric) -> f64 {
        self.raw(metric) / 1e6
    }
}

/// Drains and logs all accumulated diagnostic metrics normalized per presented frame.
pub(crate) fn log(fallback_frames: f64) {
    let presented_count = COUNTER_BANK[CopyMetric::Frames as usize].swap(0, Ordering::Relaxed);
    let denom = if presented_count > 0 {
        presented_count as f64
    } else {
        fallback_frames
    };

    let mem_now = sample_process_memory();
    static PREV_FAULTS: AtomicU64 = AtomicU64::new(0);
    let faults_delta = mem_now
        .page_faults
        .saturating_sub(PREV_FAULTS.swap(mem_now.page_faults, Ordering::Relaxed));

    let mut per_buf = [0.0f64; COUNTER_CAPACITY];
    for (dst, slot) in per_buf.iter_mut().zip(&COUNTER_BANK) {
        *dst = slot.swap(0, Ordering::Relaxed) as f64 / denom;
    }
    let per = FrameNormalized(per_buf);
    emit_core_counters(&per, faults_delta as f64 / denom, denom);

    let (whole, peak_wait, waits, timed, by_loc, notes, compared, ranges) = {
        let mut st = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
        let mut timed_list: Vec<(String, (u64, u64, u64))> =
            std::mem::take(&mut st.timed_entries).into_iter().collect();
        timed_list.sort_by_key(|(_, (_, us, _))| Reverse(*us));
        st.hot_keys = timed_list
            .iter()
            .take(TRACKED_SLOW_LIMIT)
            .map(|(k, _)| k.clone())
            .collect();
        (
            std::mem::take(&mut st.whole_ranges),
            std::mem::take(&mut st.longest_wait),
            std::mem::take(&mut st.wait_buckets),
            timed_list,
            std::mem::take(&mut st.location_totals),
            std::mem::take(&mut st.hot_bindings),
            std::mem::take(&mut st.compare_ranges),
            std::mem::take(&mut st.range_copies),
        )
    };

    emit_whole_copies(&per, whole, denom);
    emit_card_waits(&per, peak_wait, waits, denom);
    emit_timed_commands(&timed, &by_loc, &notes, denom);
    emit_shader_wait_summary(&per);

    // Subsystem diagnostics reports (preserved order).
    crate::draw::window_report(denom);
    crate::barriers::tallies::report(denom);
    crate::passes::report(denom);
    crate::rootsize::report(denom);
    crate::pipeline::blob_totals_report();
    crate::pipeline::kill_sites_report();
    crate::draw::input_report(denom);
    crate::shadow::kept_report(denom);
    crate::heapfeed::report(denom);
    crate::pipeline::cross_lane_report();
    crate::pipeline::lds_sync_report();
    crate::shader_replace::log_report();
    crate::writers::say_writers();
    crate::vmcalls::report(denom);
    crate::pieces::report(denom);
    crate::bvh::report(denom);
    crate::dlss::report(denom);
    crate::sharpen::report(denom);
    crate::dlssfg::report(denom);
    crate::dlssnr::report(denom);
    crate::rt::report(denom);
    crate::loopreport::emit_loop_report();
    crate::query::report(denom);
    crate::texevents::report(denom);
    crate::formatviews::report(denom);
    crate::halves::report(denom);
    crate::copyback::report(denom);

    emit_compared_ranges(compared, denom);
    emit_thread_summary(denom);
    emit_fence_summary(denom);
    emit_memory_summary();
    emit_refreshed_ranges(ranges, denom);

    crate::regions::log(denom);
    crate::finals::report(denom);
    crate::shadow::padded_report(denom);
    crate::askwhy::report(denom);
}

fn emit_core_counters(per: &FrameNormalized, faults_per_frame: f64, denom: f64) {
    tracing::debug!(
        "copies a frame: {:.1} submissions; {:.0} title copies of {:.1} MB; refreshes {:.0} of {:.1} MB, \
         skipped {:.0} of {:.1} MB; {:.0} runs taking {:.1} ms; {:.0} queries taking {:.2} ms, moving {:.2} \
         ms, {:.2} MB unmapped; {:.0} page faults; write-watch askings {:.0} taking {:.2} ms, {:.1} MB looked \
         at of which {:.1} MB unchanged; {:.1} fallbacks; {:.0} guard faults",
        per.raw(C::Submissions),
        per.raw(C::Copies),
        per.mb_dec(C::CopyBytes),
        per.raw(C::Refreshes),
        per.mb_dec(C::RefreshBytes),
        per.raw(C::Skipped),
        per.mb_dec(C::SkippedBytes),
        per.raw(C::Runs),
        per.us_to_ms(C::RunUs),
        per.raw(C::Queries),
        per.us_to_ms(C::QueryUs),
        per.us_to_ms(C::MoveUs),
        per.mb_dec(C::Unmapped),
        faults_per_frame,
        per.raw(C::Watches),
        per.us_to_ms(C::WatchUs),
        per.mb_dec(C::Checked),
        per.mb_dec(C::Unchanged),
        per.raw(C::Fallbacks),
        per.raw(C::GuardFaults),
    );
    tracing::debug!(
        "recording a frame ({denom:.0} frames): list calls {:.0} taking {:.1} ms on all recording threads; \
         {:.1} ms waiting for pipelines being made; dynamic descriptor runs {:.0} asked, {:.0} refused, {:.1} \
         ms searching; marker notes {:.1} ms; ranges shaders write: {:.0} steps in {:.1} submissions, \
         snapshots {:.1} ms, {:.1} MB compared afterwards; sparse reads {:.1} ms; guards {:.1} ms; {:.1} MB \
         copied whole (memory nobody watches); {:.1} frame waits of the title sleeping {:.1} ms (all \
         threads); ranges of shaders that cannot store to buffers left out: {:.0} steps of {:.1} MB",
        per.raw(C::RecordCalls),
        per.ns_to_ms(C::RecordNs),
        per.us_to_ms(C::PipelineWaitUs),
        per.raw(C::DynamicAsked),
        per.raw(C::DynamicRefused),
        per.ns_to_ms(C::DynamicNs),
        per.ns_to_ms(C::NoteNs),
        per.raw(C::GpuWrites),
        per.raw(C::BackSubmissions),
        per.us_to_ms(C::SnapshotUs),
        per.mb_dec(C::BackCompared),
        per.us_to_ms(C::SparseUs),
        per.us_to_ms(C::GuardUs),
        per.mb_dec(C::WholeBytes),
        per.raw(C::PaceWaits),
        per.us_to_ms(C::PaceUs),
        per.raw(C::GpuWritesLeftOut),
        per.mb_dec(C::GpuWritesLeftOutBytes),
    );
    let [guarded_views, mapped_writes, crowded_pg] = crate::watch::ALIASES
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    tracing::debug!(
        "guarded blocks seen through other views, since the start: {guarded_views} blocks guarded while \
         another view of their bytes exists, {mapped_writes} taken as written because a view of their \
         bytes was mapped, {crowded_pg} pages with more than {crowd} views guarded at one address",
        crowd = crate::watch::MANY_VIEWS,
    );

    static LAST_PROC_CPU: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let (now_u, now_k) = read_process_cpu_us();
    let (user_ms, kern_ms) = {
        let mut prev = LAST_PROC_CPU.lock().unwrap_or_else(|e| e.into_inner());
        let du = now_u.saturating_sub(prev.0);
        let dk = now_k.saturating_sub(prev.1);
        *prev = (now_u, now_k);
        (du as f64 / 1e3 / denom, dk as f64 / 1e3 / denom)
    };
    tracing::debug!(
        "a frame's account: after the present {:.1} ms to the first list call and {:.1} ms to the first \
         submission, {:.1} ms from the last submission to the present call; resetting lists {:.1} ms; the \
         whole process ran {user_ms:.0} ms user and {kern_ms:.0} ms kernel over all threads; shader \
         write-back: {:.1} ms finding {:.0} differing pieces, {:.1} ms copying them back; {:.1} held \
         submissions run at the present before their waits were met; memory-value waits: {:.0} looks taking \
         {:.1} ms; host lists: {:.0} made taking {:.1} ms, {:.0} dropped at landing as not run by their \
         submission and {:.0} as beyond the idle pool's limits; {:.0} parts of held submissions run alone \
         though the next part could have joined them",
        per.us_to_ms(C::UntilRecordUs),
        per.us_to_ms(C::UntilSubmitUs),
        per.us_to_ms(C::TailUs),
        per.ns_to_ms(C::ResetNs),
        per.us_to_ms(C::BackScanUs),
        per.raw(C::BackDiffer),
        per.us_to_ms(C::BackSyncUs),
        per.raw(C::Forced),
        per.raw(C::WaitChecks),
        per.ns_to_ms(C::WaitCheckNs),
        per.raw(C::HostLists),
        per.ns_to_ms(C::HostListNs),
        per.raw(C::HostListsNotRun),
        per.raw(C::HostListsOver),
        per.raw(C::PartsTogether),
    );
}

fn emit_whole_copies(
    per: &FrameNormalized,
    whole: HashMap<(usize, usize), (u64, u64)>,
    denom: f64,
) {
    let mut ranked: Vec<((usize, usize), (u64, u64))> = whole.into_iter().collect();
    ranked.sort_by_key(|&((_, len), (cnt, _))| Reverse(len as u64 * cnt));
    tracing::debug!(
        "  copied whole (memory nobody watches): {:.1} ms a frame over {} ranges; the largest:",
        per.us_to_ms(C::WholeUs),
        ranked.len()
    );
    for ((addr, len), (cnt, us)) in ranked.into_iter().take(6) {
        tracing::debug!(
            "  copied whole {addr:#x}+{len:#x}: {:.1} times, {:.2} MB, {:.2} ms a frame",
            cnt as f64 / denom,
            (len as u64 * cnt) as f64 / 1e6 / denom,
            us as f64 / 1e3 / denom
        );
    }
}

fn emit_card_waits(
    per: &FrameNormalized,
    peak: (u64, String),
    waits: HashMap<String, (u64, u64)>,
    denom: f64,
) {
    tracing::debug!(
        "  card waits a frame: {:.1} submissions under 2 ms ({:.1} ms), {:.1} from 2 to 8 ms ({:.1} ms), \
         {:.1} from 8 to 32 ms ({:.1} ms), {:.1} longer ({:.1} ms); {:.1} submissions give the title nothing \
         back ({:.1} ms of the waiting); the longest wait since the last report {:.1} ms, {}",
        per.raw(C::CardUnder2),
        per.us_to_ms(C::CardUnder2Us),
        per.raw(C::Card2To8),
        per.us_to_ms(C::Card2To8Us),
        per.raw(C::Card8To32),
        per.us_to_ms(C::Card8To32Us),
        per.raw(C::CardOver32),
        per.us_to_ms(C::CardOver32Us),
        per.raw(C::NothingBack),
        per.us_to_ms(C::NothingBackUs),
        peak.0 as f64 / 1e3,
        peak.1
    );
    let mut ranked: Vec<(String, (u64, u64))> = waits.into_iter().collect();
    ranked.sort_by_key(|&(_, (_, us))| Reverse(us));
    for (desc, (cnt, us)) in ranked.into_iter().take(12) {
        let clipped: String = desc.chars().take(700).collect();
        tracing::debug!(
            "  card waits by the work run: {:.1} ms a frame over {:.1} submissions a frame: {clipped}",
            us as f64 / 1e3 / denom,
            cnt as f64 / denom,
        );
    }
}

fn emit_timed_commands(
    timed: &[(String, (u64, u64, u64))],
    by_loc: &[(u64, u64)],
    notes: &HashMap<String, (String, u64)>,
    denom: f64,
) {
    let fmt_rate = |(cnt, us): (u64, u64)| {
        format!(
            "{:.1} ms over {:.0}",
            us as f64 / 1e3 / denom,
            cnt as f64 / denom
        )
    };
    if !timed.is_empty() {
        let mut verb_totals: HashMap<&str, (u64, u64)> = HashMap::new();
        for (key, (cnt, us, _)) in timed {
            let verb = key.split(' ').next().unwrap_or("");
            let slot = verb_totals.entry(verb).or_insert((0, 0));
            slot.0 += *cnt;
            slot.1 += *us;
        }
        let mut by_verb: Vec<(&str, u64, u64)> = verb_totals
            .into_iter()
            .map(|(w, (c, u))| (w, c, u))
            .collect();
        by_verb.sort_by_key(|row| Reverse(row.2));
        let sum_us: u64 = by_verb.iter().map(|r| r.2).sum();
        let verb_parts: Vec<String> = by_verb
            .iter()
            .map(|&(w, c, u)| format!("{w} {}", fmt_rate((c, u))))
            .collect();
        tracing::debug!(
            "  card time by command (timing run), {} kinds summed: {:.1} ms a frame; by first word: {}",
            timed.len(),
            sum_us as f64 / 1e3 / denom,
            verb_parts.join(", "),
        );
        crate::bvh::timing_line(timed, denom);
        let loc_parts: Vec<String> = MEM_LOCATIONS
            .iter()
            .zip(&by_loc[4..])
            .map(|(tag, &stat)| format!("{tag} {}", fmt_rate(stat)))
            .collect();
        tracing::debug!(
            "  card time by where commands' memory lives (timing run): reading host copies in the PC's memory \
             {}, the others {}; binding anything in the PC's memory read on every access (a host copy, our \
             directory of title memory or our stride table there) {}, binding none of it {}; by each place \
             read, a command counting under every one it reads: {} (pcw: windows in the PC's memory; pcb: \
             copies of title buffers there; mapped: windows mapped in the card's memory; card: copies in the \
             card's memory; up: constant buffers filled in scratch memory; dir-pc and dir-card: our directory \
             of title memory by address, read before each access by address; faults-pc: our fault notes, \
             written only when an access finds no copy; strides-pc: our element strides by heap slot, read \
             before each access through a view picked from the heap; views picked by index are not counted)",
            fmt_rate(by_loc[0]),
            fmt_rate(by_loc[1]),
            fmt_rate(by_loc[2]),
            fmt_rate(by_loc[3]),
            loc_parts.join(", ")
        );
    }
    for (idx, (key, (cnt, us, _))) in timed.iter().take(TRACKED_SLOW_LIMIT).enumerate() {
        let Some((bindings, hits)) = notes.get(key) else {
            continue;
        };
        tracing::debug!(
            "  memory of the slowest programs (timing run) #{}: {key}: {:.2} ms a frame over {:.1} commands a \
             frame ({hits} noted since the last report, the last of them): {bindings}",
            idx + 1,
            *us as f64 / 1e3 / denom,
            *cnt as f64 / denom,
        );
    }
    for (key, (cnt, us, max_us)) in timed.iter().take(40) {
        tracing::debug!(
            "  card time by command (timing run): {:.2} ms a frame over {:.1} commands a frame, longest {:.2} \
             ms: {key}",
            *us as f64 / 1e3 / denom,
            *cnt as f64 / denom,
            *max_us as f64 / 1e3
        );
    }
}

fn emit_shader_wait_summary(per: &FrameNormalized) {
    tracing::debug!(
        "  waits for all earlier shader writes a frame: {:.0} for the title's barrier groups, {:.0} for its \
         buffer barriers; {:.0} indirect commands bounded (each a dispatch of ours between two such waits)",
        per.raw(C::WaitsForGroups),
        per.raw(C::WaitsForBuffers),
        per.raw(C::IndirectBounded),
    );
    if per.raw(C::TimedGroups) > 0.0 {
        tracing::debug!(
            "  timing run, waits beyond the timed commands a frame: {:.1} lists waited for alone; {:.1} ms in \
             the first list of each submission (with the card copies' list sent before it), {:.1} ms in the \
             rest (submitting, waking, each list's start); {:.0} commands beyond a list's {} timestamps, \
             untimed",
            per.raw(C::TimedGroups),
            per.us_to_ms(C::TimedOutsideFirstUs),
            per.us_to_ms(C::TimedOutsideUs),
            per.raw(C::UntimedCommands),
            crate::host::TIMESTAMP_SLOTS,
        );
    }
}

fn emit_compared_ranges(compared: HashMap<(usize, usize), (u64, u64)>, denom: f64) {
    let mut rows: Vec<((usize, usize), (u64, u64))> = compared.into_iter().collect();
    rows.sort_by_key(|&((_, len), (cnt, _))| Reverse(len as u64 * cnt));
    tracing::debug!(
        "  compared after submissions: {} ranges; the largest:",
        rows.len()
    );
    for ((addr, len), (cnt, wb)) in rows.into_iter().take(8) {
        tracing::debug!(
            "  compared {addr:#x}+{len:#x}: {:.1} times, {:.2} MB, {:.3} MB written back a frame",
            cnt as f64 / denom,
            (len as u64 * cnt) as f64 / 1e6 / denom,
            wb as f64 / 1e6 / denom
        );
    }
}

fn emit_thread_summary(denom: f64) {
    let (submit_map, record_map) = {
        let mut act = thread_activity().lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut act.submitters),
            std::mem::take(&mut act.recorders),
        )
    };
    let mut sub_rows: Vec<(u32, SubmitterRecord)> = submit_map.into_iter().collect();
    sub_rows.sort_by_key(|(_, rec)| Reverse(rec.count));
    let to_ms = |us: u64| us as f64 / 1e3 / denom;
    for (tid, rec) in sub_rows.iter().take(4) {
        tracing::debug!(
            "  thread {tid}: {:.1} submissions a frame; between them {:.1} ms ({:.1} ms user and {:.1} ms \
             kernel running, {:.1} ms in list calls); inside them {:.1} ms ({:.1} ms user and {:.1} ms kernel \
             running, {:.1} ms waiting for the submission lock itself, {:.1} ms from holding it to the \
             preparing: settling flights in the air and the sweep)",
            rec.count as f64 / denom,
            to_ms(rec.between_wall_us),
            to_ms(rec.between_user_us),
            to_ms(rec.between_kern_us),
            rec.between_rec_ns as f64 / 1e6 / denom,
            to_ms(rec.inside_wall_us),
            to_ms(rec.inside_user_us),
            to_ms(rec.inside_kern_us),
            to_ms(rec.lock_us),
            to_ms(rec.prep_us),
        );
    }

    let mut rec_rows: Vec<(u32, (u64, u64))> = record_map.into_iter().collect();
    rec_rows.sort_by_key(|&(_, (ns, _))| Reverse(ns));
    let top_rec: Vec<String> = rec_rows
        .iter()
        .take(6)
        .map(|&(tid, (ns, calls))| {
            format!(
                "thread {tid} {:.0} ms over {:.0} calls",
                ns as f64 / 1e6 / denom,
                calls as f64 / denom
            )
        })
        .collect();
    tracing::debug!(
        "  list calls by thread, {} threads: {}",
        rec_rows.len(),
        top_rec.join(", ")
    );
}

fn emit_fence_summary(denom: f64) {
    let signaled = FENCE_SIGNALED.swap(0, Ordering::Relaxed);
    let total_us = FENCE_LATENCY_US.swap(0, Ordering::Relaxed);
    let max_us = FENCE_MAX_US.swap(0, Ordering::Relaxed);
    let relay_cnt = FENCE_RELAY_SIGNALED.swap(0, Ordering::Relaxed);
    let pre_rec = SIGNAL_PRE_RECORD_FRAMES.swap(0, Ordering::Relaxed);
    let to_rec_us = SIGNAL_TO_RECORD_US.swap(0, Ordering::Relaxed);
    let same_thr = SIGNAL_SAME_THREAD.swap(0, Ordering::Relaxed);

    let asker_map = {
        let mut tr = fence_tracker().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut tr.by_asker)
    };
    let mut ranked: Vec<(u32, (u64, u64))> = asker_map.into_iter().collect();
    ranked.sort_by_key(|&(_, (_, us))| Reverse(us));
    let parts: Vec<String> = ranked
        .iter()
        .take(6)
        .map(|&(tid, (cnt, us))| {
            format!(
                "thread {tid} {:.1} events {:.1} ms",
                cnt as f64 / denom,
                us as f64 / 1e3 / denom
            )
        })
        .collect();
    tracing::debug!(
        "  the title's fence events a frame: {:.1} asked for at a value not reached yet, set {:.1} ms after \
         the asking on average ({:.1} ms summed, the longest since the last report {:.1} ms), {:.1} of them \
         by a thread of ours landing flights (signals sent ahead wait for the flights before them); by the \
         asking thread: {}; an event was set between a present and the next first list call in {:.0}% of \
         frames, the call following it by {:.1} ms on average, on the thread that had asked in {:.0}% of \
         those",
        signaled as f64 / denom,
        total_us as f64 / 1e3 / signaled.max(1) as f64,
        total_us as f64 / 1e3 / denom,
        max_us as f64 / 1e3,
        relay_cnt as f64 / denom,
        join_or_none(&parts),
        100.0 * pre_rec as f64 / denom,
        to_rec_us as f64 / 1e3 / pre_rec.max(1) as f64,
        100.0 * same_thr as f64 / pre_rec.max(1) as f64,
    );
}

/// Formats the "memory, what holds it" breakdown line with all fields in contract order.
fn holders_text(
    lists: &[u64],
    windows: &[u64],
    elsewhere: u64,
    views: &[u64],
    own: &[u64; 8],
) -> String {
    let total_own_bytes: u64 = own[0] + own[1] + own[2] + own[3];
    let total_own_blocks: u64 = own[4] + own[5] + own[6] + own[7];
    let (l0, l1, l2, l3) = (lists[0], lists[1], to_mib(lists[2]), lists[3]);
    let (l4, l5, l6, l7) = (to_mib(lists[4]), lists[5], lists[6], to_mib(lists[7]));
    let (w0, w1, w2, w3) = (
        to_mib(windows[0]),
        windows[1],
        to_mib(windows[2]),
        windows[3],
    );
    let (w4, w5, w6) = (to_mib(windows[4]), windows[5], to_mib(windows[6]));
    let (v0, v1, v2) = (views[0], views[1], to_mib(views[2]));
    format!(
        "memory, what holds it: host lists alive {l0}; their scratch memory {l1} chunks of {l2:.0} MB, {l3} of \
         them spare with {l4:.0} MB ({l5} taken from the spare ones so far); their other upload buffers {l6} \
         alive of {l7:.0} MB; windows outside buffers: {w0:.0} MB of their pages ever copied, {w1} shown by \
         descriptor slots of {w2:.0} MB, {w3} held by lists or the heap pass of {w4:.0} MB, {w5} asked for without a \
         length of {w6:.0} MB; heap buffer views whose slot showed a copy other than the one brought up to \
         date: {elsewhere}; distinct views kept {v0} ({v1} free) of {v2:.0} MB; our own allocations {:.0} MB in \
         {total_own_blocks} blocks (under 4 KiB {:.0} MB in {}, to 64 KiB {:.0} MB in {}, to 1 MiB {:.0} MB in {}, \
         larger {:.0} MB in {})",
        to_mib(total_own_bytes),
        to_mib(own[0]),
        own[4],
        to_mib(own[1]),
        own[5],
        to_mib(own[2]),
        own[6],
        to_mib(own[3]),
        own[7],
    )
}

fn emit_memory_summary() {
    let proc_mem = sample_process_memory();
    let copies = crate::shadow::memory();
    let host_tex = crate::resource::HOST_TEXTURES
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    let made = crate::host::MADE
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    let win_stats = crate::shadow::windows();
    let census = crate::resource::texture_census();
    let counts = census.totals;
    let total_host_copies = crate::resource::HOST_COPIES_MADE.load(Ordering::Relaxed);

    let vram = match crate::host::host() {
        Some(h) => {
            h.log_video_memory("with the memory line");
            h.video_memory().unwrap_or_default()
        }
        None => [0u64; 4],
    };

    static MEM_REPORTS: AtomicU64 = AtomicU64::new(0);
    static WALK_BUSY: AtomicBool = AtomicBool::new(false);
    let tick = MEM_REPORTS.fetch_add(1, Ordering::Relaxed);
    if tick % 6 == 5 && !WALK_BUSY.swap(true, Ordering::Relaxed) {
        let launch = std::thread::Builder::new()
            .name(String::from("pegasus-memory-map"))
            .spawn(|| {
                addr_space::emit_walk();
                WALK_BUSY.store(false, Ordering::Relaxed);
            });
        if launch.is_err() {
            WALK_BUSY.store(false, Ordering::Relaxed);
        }
    }

    let kept = crate::pipeline::retained();
    tracing::debug!(
        "memory kept beside what follows: shader containers {} of {:.0} MB, translations {} of {:.0} MB",
        kept[0],
        to_mib(kept[1]),
        kept[2],
        to_mib(kept[3]),
    );
    tracing::debug!(
        "memory of textures: {} title textures without a host copy yet ({:.0} MB of title memory); host copies \
         the host renders to or writes {} alive of {:.0} MB; host copies the title fills {} alive of {:.0} MB \
         ({} of them placed); {total_host_copies} host copies made in all; the card: {:.0} MB in use of a {:.0} MB budget, \
         {:.0} MB of the PC's memory shared with it in use",
        counts[2],
        to_mib(counts[3]),
        counts[0],
        to_mib(counts[1]),
        counts[4],
        to_mib(counts[5]),
        counts[6],
        to_mib(vram[1]),
        to_mib(vram[0]),
        to_mib(vram[3]),
    );
    emit_texture_census(&census);
    crate::regions::log_pool(&census.pool_copies, &census.pool_objects);
    crate::poolheap::log_report();

    tracing::debug!(
        "memory released since the start: {} windows outside buffers of {:.0} MB; of the windows alive, {:.0} \
         MB lie between the lowest and the highest address asked for in each",
        win_stats[0],
        to_mib(win_stats[1]),
        to_mib(win_stats[2]),
    );
    tracing::debug!(
        "memory: {:.0} MB private ({:.0} MB of it resident; the PC has {:.0} MB free and {:.0} MB of commit \
         left); host copies of title memory {} alive of {:.0} MB, among them {} windows outside buffers of \
         {:.0} MB; snapshot buffers kept {} reserving {:.0} MB; host textures {} alive of {:.0} MB, {} placed \
         in title memory; made so far: upload buffers {} of {:.0} MB, shared buffers {} of {:.0} MB, card \
         buffers {} of {:.0} MB",
        to_mib(proc_mem.private_bytes),
        to_mib(proc_mem.working_set),
        to_mib(proc_mem.avail_phys),
        to_mib(proc_mem.avail_commit),
        copies[0],
        to_mib(copies[1]),
        copies[2],
        to_mib(copies[3]),
        copies[4],
        to_mib(copies[5]),
        host_tex[0],
        to_mib(host_tex[1]),
        crate::resource::placed_textures(),
        made[0],
        to_mib(made[1]),
        made[2],
        to_mib(made[3]),
        made[4],
        to_mib(made[5]),
    );
    tracing::debug!(
        "memory, placed textures: {} were asked for again with other filler words in their description (a \
         resource and a host copy each, since the filler left the key)",
        crate::resource::placed_filler_twins()
    );

    let alive_lists = crate::host::ALIVE
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    let win_use = crate::shadow::window_use_counts();
    let view_stats = crate::descriptor::views_kept();
    let mut own_arr = [0u64; 8];
    for t in 0..4 {
        own_arr[t] = TIER_LIVE_BYTES[t].load(Ordering::Relaxed);
        own_arr[4 + t] = TIER_LIVE_BLOCKS[t].load(Ordering::Relaxed);
    }
    let elsewhere = crate::draw::HEAP_VIEWS_ELSEWHERE.load(Ordering::Relaxed);
    tracing::debug!(
        "{}",
        holders_text(&alive_lists, &win_use, elsewhere, &view_stats, &own_arr)
    );

    let [lists_made, preludes_made, list_priv_delta, never_reset] = crate::host::LISTS
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    let cbv_named = view_stats[6];
    let placed_named = view_stats[7];
    let cbv_entries = view_stats[3];
    let placed_entries = view_stats[4];
    let placed_shapes = view_stats[5];
    let priv_growth_mb = list_priv_delta as i64 as f64 / (1u64 << 20) as f64;
    let color_twins_mb = to_mib(counts[7]);
    let unmapped_est_mb = to_mib(counts[8]);
    let unmapped_slot_mb = to_mib(counts[9]);
    let big_blocks = format_big_allocs();
    tracing::debug!(
        "memory, more: views named whole in their records since the start: {cbv_named} constant buffer views, \
         {placed_named} views of placed memory; of the view table's entries {cbv_entries} are constant buffer \
         views and {placed_entries} views of placed memory; shapes of placed views kept: {placed_shapes}; host \
         lists: {lists_made} made by the host, {preludes_made} preludes made for them, private bytes grew by \
         {priv_growth_mb:.0} MB while lists were made; colour twins of depth textures: {color_twins_mb:.0} MB; \
         host copies of placed textures whose title memory is no longer mapped (estimate): {unmapped_est_mb:.0} \
         MB, still shown by a descriptor slot {unmapped_slot_mb:.0} MB; our own blocks of 32 MB and more, in MB: \
         {big_blocks}"
    );
    tracing::debug!(
        "memory, windows: the {:.0} MB of windows cover {:.0} MB of title memory (the difference is memory in \
         more than one window, copied once for each); host lists never reset since made: {never_reset}",
        to_mib(copies[3]),
        to_mib(crate::shadow::window_cover()),
    );
}

fn emit_texture_census(census: &crate::resource::TextureCensus) {
    use crate::resource as res;
    let describe_bucket = |grid: &[[[u64; 2]; res::SIZES.len()]; res::KINDS.len()]| {
        let (mut sum_n, mut sum_b) = (0u64, 0u64);
        let mut kind_rows = Vec::new();
        for (kind_lbl, size_cells) in res::KINDS.iter().zip(grid) {
            let (mut k_n, mut k_b) = (0u64, 0u64);
            let mut size_parts = Vec::new();
            for (sz_lbl, cell) in res::SIZES.iter().zip(size_cells) {
                k_n += cell[0];
                k_b += cell[1];
                if cell[0] > 0 {
                    size_parts.push(format!("{sz_lbl} {} {:.1} MiB", cell[0], to_mib(cell[1])));
                }
            }
            sum_n += k_n;
            sum_b += k_b;
            if !size_parts.is_empty() {
                kind_rows.push(format!(
                    "{kind_lbl} {k_n} {:.1} MiB ({})",
                    to_mib(k_b),
                    size_parts.join(", ")
                ));
            }
        }
        format!(
            "{sum_n} {:.1} MiB: {}",
            to_mib(sum_b),
            join_or_none(&kind_rows)
        )
    };

    tracing::debug!(
        "memory of textures, host copies by place, kind and size: in the alias pool {}; outside it {}; without \
         a host copy yet: in the alias pool {} ({:.1} MiB of title memory), outside it {} ({:.1} MiB)",
        describe_bucket(&census.by_place[0]),
        describe_bucket(&census.by_place[1]),
        census.without_copy[0][0],
        to_mib(census.without_copy[0][1]),
        census.without_copy[1][0],
        to_mib(census.without_copy[1][1]),
    );

    let top_tex: Vec<&str> = census
        .biggest
        .iter()
        .map(|(_, text)| text.as_str())
        .collect();
    tracing::debug!(
        "memory of textures, largest host copies ({} listed): {}",
        top_tex.len(),
        top_tex.join("; "),
    );

    let tw = &census.twin_totals;
    tracing::debug!(
        "memory of textures, twins of depth textures: colour twins {} of {:.1} MiB, depth plane twins {} of \
         {:.1} MiB, through buffers {} of {:.1} MiB; asked for an unordered access view or a barrier since \
         made: colour twins {} of {:.1} MiB, depth plane twins {} of {:.1} MiB; depth textures none of whose \
         twins was ever asked for: {}, their twins and through buffers {:.1} MiB",
        tw[0],
        to_mib(tw[1]),
        tw[2],
        to_mib(tw[3]),
        tw[4],
        to_mib(tw[5]),
        tw[6],
        to_mib(tw[7]),
        tw[8],
        to_mib(tw[9]),
        tw[10],
        to_mib(tw[11]),
    );
}

fn emit_refreshed_ranges(ranges: HashMap<(usize, usize), (u64, u64, u64, u32)>, denom: f64) {
    let mut rows: Vec<((usize, usize), (u64, u64, u64, u32))> = ranges.into_iter().collect();
    rows.sort_by_key(|&(_, (_, _, us, _))| Reverse(us));

    let (mut total_cnt, mut total_us, mut fast_cnt, mut fast_us) = (0u64, 0u64, 0u64, 0u64);
    for &(_, (cnt, _, us, _)) in &rows {
        total_cnt += cnt;
        total_us += us;
        if us < 1000 * cnt.max(1) {
            fast_cnt += cnt;
            fast_us += us;
        }
    }
    let top10_us: u64 = rows.iter().take(10).map(|&(_, (_, _, us, _))| us).sum();
    tracing::debug!(
        "  refreshed ranges: {} distinct, {:.0} refreshes taking {:.1} ms a frame; the ten slowest {:.1} ms of \
         it; those under 1 ms a refresh: {:.1} ms over {:.0}",
        rows.len(),
        total_cnt as f64 / denom,
        total_us as f64 / 1e3 / denom,
        top10_us as f64 / 1e3 / denom,
        fast_us as f64 / 1e3 / denom,
        fast_cnt as f64 / denom,
    );
    for &((addr, len), (cnt, bytes, us, _)) in rows.iter().take(10) {
        tracing::debug!(
            "  slow refresh {addr:#x}+{len:#x}: {:.1} times, {:.2} MB asked, {:.2} ms a frame",
            cnt as f64 / denom,
            bytes as f64 / 1e6 / denom,
            us as f64 / 1e3 / denom
        );
    }

    rows.sort_by_key(|&(_, (_, bytes, _, _))| Reverse(bytes));
    for ((addr, len), (cnt, bytes, us, _)) in rows.into_iter().take(10) {
        tracing::debug!(
            "  copied {addr:#x}+{len:#x} (memory type {:#x}): {:.1} times, {:.2} MB, {:.2} ms a frame",
            query_region_mem_type(addr),
            cnt as f64 / denom,
            bytes as f64 / 1e6 / denom,
            us as f64 / 1e3 / denom
        );
    }
}

fn query_region_mem_type(addr: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: Plain Win32 POD output buffer.
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: Valid address and buffer size.
    unsafe { VirtualQuery(addr as *const _, &mut mbi, size_of_val(&mbi)) };
    mbi.Type
}

mod addr_space {
    use std::cmp::Reverse;
    use std::collections::HashMap;
    use std::time::Instant;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[derive(Clone, Copy, PartialEq, Eq)]
    #[repr(usize)]
    enum MemClass {
        TitleHeaps = 0,
        PageViews = 1,
        PagePool = 2,
        ProcHeapSeg = 3,
        TitleWindows = 4,
        WriteCombined = 5,
        BigPrivate = 6,
        SmallPrivate = 7,
        HostMappings = 8,
        Images = 9,
    }

    impl MemClass {
        const COUNT: usize = 10;
        const ALL: [Self; Self::COUNT] = [
            Self::TitleHeaps,
            Self::PageViews,
            Self::PagePool,
            Self::ProcHeapSeg,
            Self::TitleWindows,
            Self::WriteCombined,
            Self::BigPrivate,
            Self::SmallPrivate,
            Self::HostMappings,
            Self::Images,
        ];

        fn description(self) -> &'static str {
            match self {
                Self::TitleHeaps => "the title's heaps (private, console addresses)",
                Self::PageViews => "views of the title's pages (mapped, console addresses)",
                Self::PagePool => "the title's page pool (mapped, 1 GB and more)",
                Self::ProcHeapSeg => "process heap segments (private, 15.8 MB each)",
                Self::TitleWindows => "windows of title memory and other 4 MiB allocations",
                Self::WriteCombined => "write-combined (buffers shared with the card)",
                Self::BigPrivate => "other private allocations of 1 MB and more",
                Self::SmallPrivate => "other private allocations under 1 MB",
                Self::HostMappings => "files and other mappings at host addresses",
                Self::Images => "programs and libraries",
            }
        }
    }

    const CONSOLE_LIMIT: usize = 1 << 40;
    const STRIDE_BYTES: usize = 64 << 10;
    const WS_BATCH: usize = 4096;
    const HEAP_SEG_LEN: usize = 0xfd_0000;

    struct VaSpan {
        alloc_base: usize,
        base: usize,
        len: usize,
        is_committed: bool,
        mem_type: u32,
        protect: u32,
    }

    struct WorkingSetSampler {
        entries: Vec<[usize; 2]>,
        weights: Vec<(usize, u64)>,
        resident_bytes: [u64; MemClass::COUNT],
    }

    impl WorkingSetSampler {
        fn new() -> Self {
            Self {
                entries: Vec::with_capacity(WS_BATCH),
                weights: Vec::with_capacity(WS_BATCH),
                resident_bytes: [0u64; MemClass::COUNT],
            }
        }

        fn push(&mut self, page_va: usize, class_idx: usize, represents: u64) {
            self.entries.push([page_va, 0]);
            self.weights.push((class_idx, represents));
            if self.entries.len() >= WS_BATCH {
                self.drain();
            }
        }

        fn drain(&mut self) {
            if self.entries.is_empty() {
                return;
            }
            let byte_size = (self.entries.len() * std::mem::size_of::<[usize; 2]>()) as u32;
            // SAFETY: Current process pseudo-handle and properly sized 2-word entry slice.
            let ok = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    self.entries.as_mut_ptr().cast(),
                    byte_size,
                )
            } != 0;
            if ok {
                for (entry, &(cls, bytes)) in self.entries.iter().zip(&self.weights) {
                    if (entry[1] & 1) != 0 {
                        self.resident_bytes[cls] += bytes;
                    }
                }
            }
            self.entries.clear();
            self.weights.clear();
        }
    }

    fn snapshot_va_spans() -> Vec<VaSpan> {
        let mut out = Vec::new();
        let mut va = 0usize;
        loop {
            // SAFETY: Plain Win32 POD struct populated by `VirtualQuery`.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: Valid output buffer size.
            let ret = unsafe { VirtualQuery(va as *const _, &mut mbi, size_of_val(&mbi)) };
            if ret == 0 {
                break;
            }
            if mbi.State != MEM_FREE {
                out.push(VaSpan {
                    alloc_base: mbi.AllocationBase as usize,
                    base: mbi.BaseAddress as usize,
                    len: mbi.RegionSize,
                    is_committed: mbi.State == MEM_COMMIT,
                    mem_type: mbi.Type,
                    protect: mbi.Protect,
                });
            }
            let next = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
            if next <= va {
                break;
            }
            va = next;
        }
        out
    }

    fn classify_span(span: &VaSpan, whole_alloc_len: usize) -> MemClass {
        if span.mem_type == MEM_IMAGE {
            return MemClass::Images;
        }
        let in_console = span.alloc_base < CONSOLE_LIMIT;
        if span.mem_type == MEM_MAPPED {
            if !in_console {
                return MemClass::HostMappings;
            }
            return if whole_alloc_len >= (1 << 30) {
                MemClass::PagePool
            } else {
                MemClass::PageViews
            };
        }
        if in_console {
            MemClass::TitleHeaps
        } else if whole_alloc_len == HEAP_SEG_LEN {
            MemClass::ProcHeapSeg
        } else if whole_alloc_len == (4 << 20) {
            MemClass::TitleWindows
        } else if (span.protect & PAGE_WRITECOMBINE) != 0 {
            MemClass::WriteCombined
        } else if whole_alloc_len >= (1 << 20) {
            MemClass::BigPrivate
        } else {
            MemClass::SmallPrivate
        }
    }

    pub(super) fn emit_walk() {
        let walk_started = Instant::now();
        let spans = snapshot_va_spans();
        let mut whole_len: HashMap<usize, usize> = HashMap::new();
        for sp in &spans {
            *whole_len.entry(sp.alloc_base).or_default() += sp.len;
        }

        let mut committed = [0u64; MemClass::COUNT];
        let mut sampler = WorkingSetSampler::new();
        let mut wc_or_big: HashMap<usize, (MemClass, u64)> = HashMap::new();

        for sp in spans.iter().filter(|s| s.is_committed) {
            let total = whole_len.get(&sp.alloc_base).copied().unwrap_or(0);
            let cls = classify_span(sp, total);
            let cls_idx = cls as usize;
            committed[cls_idx] += sp.len as u64;
            for off in (0..sp.len).step_by(STRIDE_BYTES) {
                let chunk = STRIDE_BYTES.min(sp.len - off) as u64;
                sampler.push(sp.base + off, cls_idx, chunk);
            }
            if matches!(cls, MemClass::WriteCombined | MemClass::BigPrivate) {
                wc_or_big.entry(sp.alloc_base).or_insert((cls, 0)).1 += sp.len as u64;
            }
        }
        sampler.drain();

        let class_summary: Vec<String> = MemClass::ALL
            .iter()
            .filter_map(|&cls| {
                let idx = cls as usize;
                (committed[idx] > 0).then(|| {
                    format!(
                        "{} {} MB ({} MB resident)",
                        cls.description(),
                        committed[idx] >> 20,
                        sampler.resident_bytes[idx] >> 20
                    )
                })
            })
            .collect();
        let region_count = spans.len();
        let elapsed_ms = walk_started.elapsed().as_millis();
        tracing::debug!(
            "memory map ({region_count} regions, {elapsed_ms} ms): {}",
            class_summary.join("; ")
        );

        let mut grouped: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
        for (base, &(cls, bytes)) in &wc_or_big {
            let total = whole_len.get(base).copied().unwrap_or(0);
            let slot = grouped.entry((cls as usize, total)).or_default();
            slot.0 += 1;
            slot.1 += bytes;
        }
        let mut ranked: Vec<((usize, usize), (u64, u64))> = grouped.into_iter().collect();
        ranked.sort_by_key(|&(_, (_, bytes))| Reverse(bytes));
        let top_groups: Vec<String> = ranked
            .iter()
            .take(20)
            .map(|&((cls_idx, total), (cnt, bytes))| {
                let tag = if cls_idx == MemClass::WriteCombined as usize {
                    " write-combined"
                } else {
                    ""
                };
                format!(
                    "{cnt} of {:.2} MB{tag}: {} MB",
                    super::to_mib(total as u64),
                    bytes >> 20
                )
            })
            .collect();
        let shown_len = top_groups.len();
        let total_groups = ranked.len();
        let joined = top_groups.join("; ");
        tracing::debug!(
            "memory map, the other private allocations by size, the {shown_len} heaviest of {total_groups} groups (committed): {joined}"
        );
        let _ = total_groups;
    }
}

#[cfg(test)]
mod copystat_unit_tests {
    use std::alloc::{GlobalAlloc, Layout};
    use std::sync::atomic;

    use super::{
        BIG_ALLOC_ADDR, BIG_ALLOC_LEN, InstrumentedAlloc, MEM_LOCATIONS, command_took,
        format_big_allocs, holders_text, normalize_command_key, telemetry_lock,
    };

    const ONE_MIB: usize = 1 << 20;
    const FAKE_OLD_VA: usize = 0x7100_0000_0000;
    const FAKE_NEW_VA: usize = 0x7200_0000_0000;
    const FAKE_PAD_VA: usize = 0x7300_0000_0000;
    const FAKE_FAIL_VA: usize = 0x7600_0000_0000;

    struct ScopedBigCleanup(&'static [usize]);

    impl Drop for ScopedBigCleanup {
        fn drop(&mut self) {
            for (addr, size) in BIG_ALLOC_ADDR.iter().zip(&BIG_ALLOC_LEN) {
                if self.0.contains(&addr.load(atomic::Ordering::Relaxed)) {
                    size.store(0, atomic::Ordering::Relaxed);
                    addr.store(0, atomic::Ordering::Relaxed);
                }
            }
        }
    }

    struct StubFixedAlloc(usize);
    unsafe impl GlobalAlloc for StubFixedAlloc {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            std::ptr::without_provenance_mut(self.0)
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
    }

    struct StubFailRealloc(usize);
    unsafe impl GlobalAlloc for StubFailRealloc {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            std::ptr::without_provenance_mut(self.0)
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
        unsafe fn realloc(&self, _ptr: *mut u8, _layout: Layout, _new_len: usize) -> *mut u8 {
            std::ptr::null_mut()
        }
    }

    struct StubMoveAndReuse;
    unsafe impl GlobalAlloc for StubMoveAndReuse {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            unreachable!()
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
        unsafe fn realloc(&self, _ptr: *mut u8, _layout: Layout, _new_len: usize) -> *mut u8 {
            let reuse = Layout::from_size_align(48 * ONE_MIB, 8).unwrap();
            // SAFETY: Synthetic address never dereferenced.
            unsafe { InstrumentedAlloc(StubFixedAlloc(FAKE_OLD_VA)).alloc(reuse) };
            FAKE_NEW_VA as *mut u8
        }
    }

    fn tracked_sizes_for(va: usize) -> Vec<u64> {
        BIG_ALLOC_ADDR
            .iter()
            .zip(&BIG_ALLOC_LEN)
            .filter(|(a, _)| a.load(atomic::Ordering::Relaxed) == va)
            .map(|(_, s)| s.load(atomic::Ordering::Relaxed))
            .collect()
    }

    #[test]
    fn large_block_tracking_survives_failed_realloc_and_dealloc() {
        let _guard = ScopedBigCleanup(&[FAKE_FAIL_VA, FAKE_FAIL_VA + 0x1000]);
        let layout = Layout::from_size_align(64 << 20, 8).unwrap();
        let alloc = InstrumentedAlloc(StubFailRealloc(FAKE_FAIL_VA));
        // SAFETY: Synthetic addresses are never dereferenced.
        unsafe {
            let ptr = alloc.alloc(layout);
            assert_eq!(ptr as usize, FAKE_FAIL_VA);
            assert_eq!(tracked_sizes_for(FAKE_FAIL_VA), [(64 * ONE_MIB) as u64]);
            assert!(alloc.realloc(ptr, layout, 128 << 20).is_null());
            assert_eq!(tracked_sizes_for(FAKE_FAIL_VA), [(64 * ONE_MIB) as u64]);
            alloc.dealloc(ptr, layout);
            assert!(tracked_sizes_for(FAKE_FAIL_VA).is_empty());
        }

        let fixed = InstrumentedAlloc(StubFixedAlloc(FAKE_FAIL_VA + 0x1000));
        // SAFETY: Synthetic address never dereferenced.
        unsafe {
            let p2 = fixed.alloc(layout);
            fixed.dealloc(p2, layout);
        }
        assert!(tracked_sizes_for(FAKE_FAIL_VA + 0x1000).is_empty());
    }

    #[test]
    fn moved_block_keeps_the_entry_of_a_reused_address() {
        let _guard = ScopedBigCleanup(&[FAKE_OLD_VA, FAKE_NEW_VA, FAKE_PAD_VA]);
        let pad = Layout::from_size_align(32 * ONE_MIB, 8).unwrap();
        let orig = Layout::from_size_align(64 * ONE_MIB, 8).unwrap();
        // SAFETY: Synthetic addresses never dereferenced.
        unsafe {
            InstrumentedAlloc(StubFixedAlloc(FAKE_PAD_VA)).alloc(pad);
            let ptr = InstrumentedAlloc(StubFixedAlloc(FAKE_OLD_VA)).alloc(orig);
            InstrumentedAlloc(StubFixedAlloc(FAKE_PAD_VA)).dealloc(FAKE_PAD_VA as *mut u8, pad);
            InstrumentedAlloc(StubMoveAndReuse).realloc(ptr, orig, 128 * ONE_MIB);
        }
        assert_eq!(tracked_sizes_for(FAKE_NEW_VA), [(128 * ONE_MIB) as u64]);
        assert_eq!(tracked_sizes_for(FAKE_OLD_VA), [(48 * ONE_MIB) as u64]);
    }

    fn extract_numbers(text: &str) -> Vec<String> {
        text.split(|ch: char| !(ch.is_ascii_digit() || ch == '.'))
            .filter(|tok| !tok.is_empty() && tok.chars().any(|c| c.is_ascii_digit()))
            .map(|tok| tok.trim_end_matches('.').to_owned())
            .collect()
    }

    #[test]
    fn holders_line_keeps_every_field_in_order() {
        let lists = [3, 40, 80 << 20, 7, 14 << 20, 21, 5, 10 << 20];
        let windows = [300 << 20, 11, 22 << 20, 33, 44 << 20, 55, 66 << 20];
        let views = [900, 12, 3 << 20, 0, 0, 0, 0, 0];
        let own = [1 << 20, 2 << 20, 3 << 20, 4 << 20, 100, 200, 300, 400];
        let line = holders_text(&lists, &windows, 17, &views, &own);
        let expected: Vec<&str> = vec![
            "3", "40", "80", "7", "14", "21", "5", "10", "300", "11", "22", "33", "44", "55", "66",
            "17", "900", "12", "3", "10", "1000", "4", "1", "100", "64", "2", "200", "1", "3",
            "300", "4", "400",
        ];
        assert_eq!(extract_numbers(&line), expected, "{line}");
        assert!(line.starts_with("memory, what holds it: "));
    }

    #[test]
    fn holders_line_with_nothing_alive() {
        let line = holders_text(&[0; 8], &[0; 7], 0, &[0; 8], &[0; 8]);
        let nums = extract_numbers(&line);
        let values: Vec<&String> = nums
            .iter()
            .filter(|tok| !matches!(tok.as_str(), "4" | "64" | "1"))
            .collect();
        assert!(values.iter().all(|tok| tok.as_str() == "0"), "{line}");
        assert_eq!(values.len(), 29, "{line}");
    }

    #[test]
    fn timed_commands_count_by_place() {
        let start = telemetry_lock().lock().unwrap().location_totals;
        command_took("dispatch 8x8x1 [compute 0123] | t0 {mem pcw,dir-card}", 1.5);
        command_took("draw 3 [vertex aa, pixel bb] | {mem card,strides-pc}", 0.25);
        command_took("copy 64 bytes", 2.0);
        let end = telemetry_lock().lock().unwrap().location_totals;
        let diff: Vec<(u64, u64)> = end
            .iter()
            .zip(&start)
            .map(|(a, b)| (a.0 - b.0, a.1 - b.1))
            .collect();
        assert_eq!(diff[0], (1, 1500));
        assert_eq!(diff[1], (1, 250));
        assert_eq!(diff[2], (2, 1750));
        assert_eq!(diff[3], (0, 0));
        let by_tag = |tag: &str| diff[4 + MEM_LOCATIONS.iter().position(|&t| t == tag).unwrap()];
        assert_eq!(by_tag("pcw"), (1, 1500));
        assert_eq!(by_tag("dir-card"), (1, 1500));
        assert_eq!(by_tag("card"), (1, 250));
        assert_eq!(by_tag("strides-pc"), (1, 250));
        assert_eq!(by_tag("pcb"), (0, 0));
        assert_eq!(by_tag("up"), (0, 0));
    }

    #[test]
    fn command_keys_take_the_pipeline_or_two_words() {
        assert_eq!(
            normalize_command_key("dispatch 8x8x1 [compute 01] | x"),
            "dispatch [compute 01]"
        );
        assert_eq!(normalize_command_key("copy 64 bytes | y"), "copy 64");
        assert_eq!(normalize_command_key("draw ] odd ["), "draw ]");
    }

    #[test]
    fn large_block_list_is_largest_first() {
        const VA_A: usize = 0x7700_0000_0000;
        const VA_B: usize = 0x7800_0000_0000;
        let _guard = ScopedBigCleanup(&[VA_A, VA_B]);
        let l_small = Layout::from_size_align(40 * ONE_MIB, 8).unwrap();
        let l_large = Layout::from_size_align(96 * ONE_MIB + ONE_MIB / 2, 8).unwrap();
        // SAFETY: Synthetic addresses never dereferenced.
        unsafe {
            InstrumentedAlloc(StubFixedAlloc(VA_A)).alloc(l_small);
            InstrumentedAlloc(StubFixedAlloc(VA_B)).alloc(l_large);
        }
        let summary = format_big_allocs();
        let pos_a = summary.find("40.00").expect(&summary);
        let pos_b = summary.find("96.50").expect(&summary);
        assert!(pos_b < pos_a, "{summary}");
    }
}
