//! Diagnostics builds only: where the submission copies of title memory go,
//! what the recording and submitting threads spend, where the process's
//! memory is, and how long the card is waited for. Everything is summed
//! between two frame-rate lines and printed with the second one by [`log`].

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

/// Counters summed between two reports; [`log`] prints each divided by the
/// frames presented in between and sets it back to zero.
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
    /// Write-watch askings and their microseconds.
    Watches = 13,
    WatchUs = 14,
    /// Bytes of watched ranges checked, and the part found unchanged.
    Checked = 15,
    Unchanged = 16,
    /// Copies that met an unmapped page.
    Fallbacks = 17,
    /// Writes caught by the guard on view memory.
    GuardFaults = 18,
    /// Frames presented since the last report (the divisor).
    Frames = 19,
    /// List calls that record into a host list, and their nanoseconds,
    /// over all the title's recording threads.
    RecordCalls = 20,
    RecordNs = 21,
    /// Time spent waiting for host pipelines being made.
    PipelineWaitUs = 22,
    /// Dynamic descriptor runs asked for, refused, and the search time.
    DynamicAsked = 23,
    DynamicRefused = 24,
    DynamicNs = 25,
    /// Writing device-removed marker texts.
    NoteNs = 26,
    /// Ranges handed to shaders as written, their snapshots, and the bytes
    /// compared once the submission is done.
    GpuWrites = 27,
    SnapshotUs = 28,
    BackCompared = 29,
    /// Reading around unmapped pages after a failed bulk read.
    SparseUs = 30,
    /// Guarding view memory (inside the write-watch time).
    GuardUs = 31,
    /// Bytes copied whole: memory neither write-watched nor a view.
    WholeBytes = 32,
    /// Submissions whose shaders write ranges the title reads back.
    BackSubmissions = 33,
    /// The title's frame waits and the time slept in them (all threads).
    PaceWaits = 34,
    PaceUs = 35,
    /// From a present to the first list call, to the first submission, and
    /// from the last submission to the next present call.
    UntilRecordUs = 36,
    UntilSubmitUs = 37,
    TailUs = 38,
    /// Resetting host lists.
    ResetNs = 39,
    /// Shader write-back: finding the 64 KiB pieces that differ, how many,
    /// and copying them into title memory.
    BackScanUs = 40,
    BackDiffer = 41,
    BackSyncUs = 42,
    /// Held submissions a present ran before their waits were met.
    Forced = 43,
    /// Unordered-access ranges of shaders that cannot store to buffers,
    /// left out of the written set, and their bytes.
    GpuWritesLeftOut = 44,
    GpuWritesLeftOutBytes = 45,
    /// Memory-value waits looked at, and the nanoseconds of the looks.
    WaitChecks = 46,
    WaitCheckNs = 47,
    /// Host lists made and the nanoseconds it took.
    HostLists = 48,
    HostListNs = 49,
    /// Host lists dropped at their landing: not run by their submission,
    /// and over the idle pool's count or bytes.
    HostListsNotRun = 50,
    HostListsOver = 51,
    /// Parts of held submissions run alone though the next could have
    /// joined them.
    PartsTogether = 52,
    /// Microseconds of the copies counted in `WholeBytes`.
    WholeUs = 53,
    /// Submissions by how long the card was waited for (under 2 ms, 2-8,
    /// 8-32, longer) and the microseconds in each class.
    CardUnder2 = 54,
    Card2To8 = 55,
    Card8To32 = 56,
    CardOver32 = 57,
    CardUnder2Us = 58,
    Card2To8Us = 59,
    Card8To32Us = 60,
    CardOver32Us = 61,
    /// Submissions after which the title reads nothing back, and how long
    /// the card was waited for on their account.
    NothingBack = 62,
    NothingBackUs = 63,
    /// Waits for all earlier shader writes: for barrier groups, for
    /// barriers on buffers, and indirect commands bounded by two of them.
    WaitsForGroups = 64,
    WaitsForBuffers = 65,
    IndirectBounded = 66,
    /// Timing run: lists run and waited for alone.
    TimedGroups = 67,
    /// Timing run: wait time past the timestamped commands, in the other
    /// lists and in the first list of a submission (which also carries the
    /// card copies' list sent ahead of it).
    TimedOutsideUs = 68,
    TimedOutsideFirstUs = 69,
    /// Timing run: commands past a list's timestamps.
    UntimedCommands = 70,
}
pub(crate) use CopyMetric as C;

const METRIC_SLOTS: usize = 80;
static METRICS: [AtomicU64; METRIC_SLOTS] = [const { AtomicU64::new(0) }; METRIC_SLOTS];

/// Adds `delta` to counter `metric`.
#[inline]
pub(crate) fn add(metric: CopyMetric, delta: u64) {
    METRICS[metric as usize].fetch_add(delta, Ordering::Relaxed);
}

/// Counter `metric` as summed since the last [`log`] (read for the profiler's
/// plots; not reset).
#[inline]
pub(crate) fn count(metric: CopyMetric) -> u64 {
    METRICS[metric as usize].load(Ordering::Relaxed)
}

/// Where a timed command's bound memory lives, as the note's `{mem ...}`
/// list names it: host copies in the PC's memory (windows, buffers), windows
/// mapped in the card's memory, copies in the card's memory, constant
/// buffers in scratch memory, then the host's own tables (the directory of
/// title memory in either memory, the fault notes, the strides by slot).
const PLACE_WORDS: [&str; 9] = [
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

/// The words of [`PLACE_WORDS`] read in the PC's memory on every access a
/// program makes, not only on a miss.
const EVERY_ACCESS_PC: [&str; 4] = ["pcw", "pcb", "dir-pc", "strides-pc"];

/// How many of the slowest programs of a report have their bindings noted
/// until the next one.
const NOTED_PROGRAMS: usize = 24;

#[derive(Default)]
struct DiagTables {
    /// By source range: copies, bytes, microseconds, memory type.
    ranges: HashMap<(usize, usize), (u64, u64, u64, u32)>,
    /// By range copied whole: copies, microseconds.
    whole_copies: HashMap<(usize, usize), (u64, u64)>,
    /// By range compared after a submission: times, bytes written back.
    compared_ranges: HashMap<(usize, usize), (u64, u64)>,
    /// By what a submission ran: waits for the card, microseconds.
    gpu_waits: HashMap<String, (u64, u64)>,
    /// The longest card wait since the last report and what ran.
    peak_wait: (u64, String),
    /// Timing run, by command key: commands, microseconds, the longest.
    timed_cmds: HashMap<String, (u64, u64, u64)>,
    /// Timing run, by where bound memory lives: 0 reads a host copy in the
    /// PC's memory, 1 does not; 2 binds anything of [`EVERY_ACCESS_PC`], 3
    /// does not; then one slot per word of [`PLACE_WORDS`]. Each slot holds
    /// a command count and a microsecond sum.
    by_place: [(u64, u64); 4 + PLACE_WORDS.len()],
    /// The command keys whose bindings are noted until the next report.
    watched_keys: Vec<String>,
    /// What those commands bind: the last text, and how many noted one.
    watched_notes: HashMap<String, (String, u64)>,
}

fn tables() -> &'static Mutex<DiagTables> {
    static TABLES: OnceLock<Mutex<DiagTables>> = OnceLock::new();
    TABLES.get_or_init(|| Mutex::new(DiagTables::default()))
}

/// `len` bytes at `addr`, in memory nobody watches, were copied whole in
/// `micros`.
pub(crate) fn whole(addr: usize, len: usize, micros: u64) {
    add(CopyMetric::WholeUs, micros);
    let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
    let slot = t.whole_copies.entry((addr, len)).or_insert((0, 0));
    slot.0 += 1;
    slot.1 += micros;
}

/// Whether the command noted as `note` runs one of the slowest programs of
/// the last report; if so, its key, under which the caller notes what it
/// binds ([`where_note`]).
pub(crate) fn where_wanted(note: &str) -> Option<String> {
    let t = tables().lock().unwrap_or_else(|p| p.into_inner());
    if t.watched_keys.is_empty() {
        return None;
    }
    let key = extract_cmd_key(note);
    t.watched_keys.contains(&key).then_some(key)
}

/// What a command of one of the slowest programs binds.
pub(crate) fn where_note(key: String, binding_desc: String) {
    let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
    let entry = t.watched_notes.entry(key).or_insert((String::new(), 0));
    entry.0 = binding_desc;
    entry.1 += 1;
}

/// Splits the `{mem a,b,...}` part of a command note into its words.
fn bound_places(note: &str) -> Option<impl Iterator<Item = &str> + Clone> {
    let start = note.rfind("{mem ")?;
    let inside = note[start + "{mem ".len()..]
        .split('}')
        .next()
        .unwrap_or("");
    Some(inside.split(','))
}

/// A command took `millis` on the card (timing run). `note` gives its kind
/// and size, the pipeline in brackets, what it binds and where that lives.
pub(crate) fn command_took(note: &str, millis: f64) {
    let us = (millis * 1000.0) as u64;
    let key = extract_cmd_key(note);
    let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(words) = bound_places(note) {
        let holds = |w: &str| words.clone().any(|p| p == w);
        let mut tally = |slot: usize| {
            t.by_place[slot].0 += 1;
            t.by_place[slot].1 += us;
        };
        tally(if holds("pcw") || holds("pcb") { 0 } else { 1 });
        tally(if EVERY_ACCESS_PC.iter().any(|w| holds(w)) {
            2
        } else {
            3
        });
        for (i, w) in PLACE_WORDS.iter().enumerate() {
            if holds(w) {
                tally(4 + i);
            }
        }
    }
    let rec = t.timed_cmds.entry(key).or_insert((0, 0, 0));
    rec.0 += 1;
    rec.1 += us;
    rec.2 = rec.2.max(us);
}

/// The key a command note is summed under: the first word and the
/// bracketed pipeline, or without a pipeline the first two words.
fn extract_cmd_key(note: &str) -> String {
    let prefix = note.split(" | ").next().unwrap_or(note);
    let verb = prefix.split(' ').next().unwrap_or("");
    if let (Some(open), Some(close)) = (prefix.find('['), prefix.find(']'))
        && open < close
    {
        return format!("{verb} {}", &prefix[open..=close]);
    }
    let words: Vec<&str> = prefix.split(' ').take(2).collect();
    words.join(" ")
}

/// The card was waited for `micros` for one submission; `describe` names
/// what it ran. Every submission is named (some forty a frame), since the
/// same lists run every frame.
pub(crate) fn card_waited(micros: u64, describe: impl FnOnce() -> String) {
    let (cnt_m, us_m) = match micros {
        0..2_000 => (CopyMetric::CardUnder2, CopyMetric::CardUnder2Us),
        2_000..8_000 => (CopyMetric::Card2To8, CopyMetric::Card2To8Us),
        8_000..32_000 => (CopyMetric::Card8To32, CopyMetric::Card8To32Us),
        _ => (CopyMetric::CardOver32, CopyMetric::CardOver32Us),
    };
    add(cnt_m, 1);
    add(us_m, micros);

    let label = describe();
    let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
    let rec = t.gpu_waits.entry(label.clone()).or_insert((0, 0));
    rec.0 += 1;
    rec.1 += micros;
    if micros > t.peak_wait.0 {
        t.peak_wait = (micros, label);
    }
}

/// `len` bytes at `addr` were compared after a submission and
/// `written_back` of them put back into title memory.
pub(crate) fn compared(addr: usize, len: usize, written_back: usize) {
    crate::regions::compared(addr, len, written_back);
    let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
    let rec = t.compared_ranges.entry((addr, len)).or_insert((0, 0));
    rec.0 += 1;
    rec.1 += written_back as u64;
}

/// A copy of `len` bytes from `addr` (memory type `mem_kind`) took `micros`.
pub(crate) fn range(addr: usize, len: usize, micros: u64, mem_kind: u32) {
    crate::regions::refreshed(addr, len, micros);
    let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
    let rec = t.ranges.entry((addr, len)).or_insert((0, 0, 0, mem_kind));
    rec.0 += 1;
    rec.1 += len as u64;
    rec.2 += micros;
}

// === Our own allocations ===
//
// The process heap segments of the memory map hold small blocks of ours,
// of the graphics runtime and of the driver alike, and nothing says whose;
// these counters say which part is ours. Bigger blocks are allocations of
// their own in the map, and their sizes here tell ours apart.

/// Bytes of our blocks alive now by size class (under 4 KiB, to 64 KiB, to
/// 1 MiB, larger), and the blocks in each class.
static ALLOC_BYTES_BY_TIER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static ALLOC_BLOCKS_BY_TIER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const LARGE_BLOCK_THRESHOLD: usize = 32 << 20;
const LARGE_SLOTS: usize = 64;
/// Our blocks of [`LARGE_BLOCK_THRESHOLD`] and more alive now: address (0:
/// free slot) and bytes.
static LARGE_ADDRS: [AtomicUsize; LARGE_SLOTS] = [const { AtomicUsize::new(0) }; LARGE_SLOTS];
static LARGE_SIZES: [AtomicU64; LARGE_SLOTS] = [const { AtomicU64::new(0) }; LARGE_SLOTS];

fn tier_for_size(bytes: usize) -> usize {
    if bytes < 4096 {
        0
    } else if bytes < 65_536 {
        1
    } else if bytes < 1_048_576 {
        2
    } else {
        3
    }
}

fn note_alloc_tier(bytes: usize, adding: bool) {
    let tier = tier_for_size(bytes);
    if adding {
        ALLOC_BYTES_BY_TIER[tier].fetch_add(bytes as u64, Ordering::Relaxed);
        ALLOC_BLOCKS_BY_TIER[tier].fetch_add(1, Ordering::Relaxed);
    } else {
        ALLOC_BYTES_BY_TIER[tier].fetch_sub(bytes as u64, Ordering::Relaxed);
        ALLOC_BLOCKS_BY_TIER[tier].fetch_sub(1, Ordering::Relaxed);
    }
}

fn track_large_block(ptr: *mut u8, bytes: usize, register: bool) {
    if bytes < LARGE_BLOCK_THRESHOLD {
        return;
    }
    let addr = ptr as usize;
    for idx in 0..LARGE_SLOTS {
        if register {
            if LARGE_ADDRS[idx]
                .compare_exchange(0, addr, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                LARGE_SIZES[idx].store(bytes as u64, Ordering::Relaxed);
                return;
            }
        } else if LARGE_ADDRS[idx].load(Ordering::Relaxed) == addr {
            LARGE_SIZES[idx].store(0, Ordering::Relaxed);
            LARGE_ADDRS[idx].store(0, Ordering::Relaxed);
            return;
        }
    }
}

/// The sizes of our big blocks alive, largest first, in MB with two
/// decimals; "none" without any.
fn large_block_list() -> String {
    let mut alive: Vec<u64> = LARGE_SIZES
        .iter()
        .map(|s| s.load(Ordering::Relaxed))
        .filter(|&s| s > 0)
        .collect();
    if alive.is_empty() {
        return "none".to_owned();
    }
    alive.sort_unstable_by_key(|&s| Reverse(s));
    let shown: Vec<String> = alive.iter().map(|&s| format!("{:.2}", mib(s))).collect();
    shown.join(", ")
}

/// The allocator in front of `A` that keeps the counters above (two atomic
/// additions per allocation and per release).
struct TrackedAlloc<A>(A);

// SAFETY: forwards every allocation call to the inner allocator `A`; only
// counters are kept beside it.
unsafe impl<A: GlobalAlloc> GlobalAlloc for TrackedAlloc<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let ptr = unsafe { self.0.alloc(layout) };
        if !ptr.is_null() {
            note_alloc_tier(layout.size(), true);
            track_large_block(ptr, layout.size(), true);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let ptr = unsafe { self.0.alloc_zeroed(layout) };
        if !ptr.is_null() {
            note_alloc_tier(layout.size(), true);
            track_large_block(ptr, layout.size(), true);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note_alloc_tier(layout.size(), false);
        track_large_block(ptr, layout.size(), false);
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // Drop the old entry while `ptr` is still ours: once the block
        // moves, another thread may be handed `ptr` and record it.
        track_large_block(ptr, layout.size(), false);
        // SAFETY: the caller's contract, passed on.
        let relocated = unsafe { self.0.realloc(ptr, layout, new_size) };
        if relocated.is_null() {
            track_large_block(ptr, layout.size(), true);
        } else {
            note_alloc_tier(layout.size(), false);
            note_alloc_tier(new_size, true);
            track_large_block(relocated, new_size, true);
        }
        relocated
    }
}

#[global_allocator]
static PEGASUS_DIAG_ALLOC: TrackedAlloc<System> = TrackedAlloc(System);

// === Threads, frame phases and the title's fence events ===

fn elapsed_us() -> u64 {
    static BOOT: OnceLock<Instant> = OnceLock::new();
    BOOT.get_or_init(Instant::now).elapsed().as_micros() as u64
}

fn current_tid() -> u32 {
    // SAFETY: a plain query.
    unsafe { GetCurrentThreadId() }
}

fn filetime_to_us(ft: FILETIME) -> u64 {
    ((u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)) / 10
}

fn current_thread_cpu_us() -> (u64, u64) {
    let (mut c, mut e, mut k, mut u) = <[FILETIME; 4]>::default().into();
    // SAFETY: our own thread and four valid out pointers.
    unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    (filetime_to_us(u), filetime_to_us(k))
}

fn current_process_cpu_us() -> (u64, u64) {
    let (mut c, mut e, mut k, mut u) = <[FILETIME; 4]>::default().into();
    // SAFETY: our own process and four valid out pointers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    (filetime_to_us(u), filetime_to_us(k))
}

static LAST_PRESENT_US: AtomicU64 = AtomicU64::new(0);
static LAST_SUBMIT_US: AtomicU64 = AtomicU64::new(0);
static SAW_RECORD_AFTER_PRESENT: AtomicBool = AtomicBool::new(true);
static SAW_SUBMIT_AFTER_PRESENT: AtomicBool = AtomicBool::new(true);

/// What one submitting thread did between its submissions and inside them
/// (microseconds; list-call time in nanoseconds).
#[derive(Default, Clone, Copy)]
struct SubmitThreadStats {
    submits: u64,
    /// From a submission's return to the next call: wall time, the thread's
    /// user and kernel time, and our list calls' nanoseconds.
    gap_wall_us: u64,
    gap_user_us: u64,
    gap_kernel_us: u64,
    gap_record_ns: u64,
    /// Waiting for the submission lock; from holding it to the preparing;
    /// inside the submission: user, kernel, wall.
    lock_wait_us: u64,
    prep_wait_us: u64,
    in_user_us: u64,
    in_kernel_us: u64,
    in_wall_us: u64,
}

/// By thread: the submitting threads, and every recording thread's list-call
/// nanoseconds and calls.
type ThreadBooks = (HashMap<u32, SubmitThreadStats>, HashMap<u32, (u64, u64)>);

fn thread_tables() -> &'static Mutex<ThreadBooks> {
    static STATE: OnceLock<Mutex<ThreadBooks>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new((HashMap::new(), HashMap::new())))
}

thread_local! {
    static LAST_SUBMIT_EXIT: Cell<Option<(u64, u64, u64)>> = const { Cell::new(None) };
    static SUBMIT_ENTER_STAMP: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
    static RECORD_NS_SINCE_SUBMIT: Cell<u64> = const { Cell::new(0) };
    static BUFFERED_RECORD: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static IS_RELAY_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// Marks the calling thread as the relay's: a fence event set from it was
/// held back behind flights.
pub(crate) use mark_relay_thread as own_thread;

pub(crate) fn mark_relay_thread() {
    IS_RELAY_THREAD.set(true);
}

/// The title's fence events since the last report.
#[derive(Default)]
struct FenceEventStats {
    /// Events asked for at a value not reached yet: when, by which thread.
    pending: HashMap<usize, (u64, u32)>,
    /// By the asking thread: events set, microseconds until set.
    askers: HashMap<u32, (u64, u64)>,
    /// The last waited event set: when, and the thread that had asked.
    last_signal: (u64, u32),
}

fn fence_events() -> &'static Mutex<FenceEventStats> {
    static STATE: OnceLock<Mutex<FenceEventStats>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(FenceEventStats::default()))
}

/// Events set that had waited, their microseconds, the longest, those set by
/// a thread of ours.
static FENCE_SET_CNT: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_US: AtomicU64 = AtomicU64::new(0);
static FENCE_PEAK_US: AtomicU64 = AtomicU64::new(0);
static FENCE_BY_RELAY: AtomicU64 = AtomicU64::new(0);
/// Frames in which an event was set between the present and the first list
/// call, the microseconds from that event to the call, and of those frames
/// the ones whose call ran on the thread that had asked for the event.
static SET_BEFORE_FIRST_CALL: AtomicU64 = AtomicU64::new(0);
static SET_TO_FIRST_CALL_US: AtomicU64 = AtomicU64::new(0);
static FIRST_CALL_BY_ASKER: AtomicU64 = AtomicU64::new(0);

/// The title asked for `event_handle` at a fence value not reached yet.
pub(crate) fn fence_asked(event_handle: usize) {
    let mut fe = fence_events().lock().unwrap_or_else(|p| p.into_inner());
    fe.pending
        .insert(event_handle, (elapsed_us(), current_tid()));
}

/// The fence reached the value `event_handle` waited for.
pub(crate) fn fence_set(event_handle: usize) {
    let now = elapsed_us();
    let mut fe = fence_events().lock().unwrap_or_else(|p| p.into_inner());
    let Some((asked_at, asker_tid)) = fe.pending.remove(&event_handle) else {
        return;
    };
    let delta = now.saturating_sub(asked_at);
    FENCE_SET_CNT.fetch_add(1, Ordering::Relaxed);
    FENCE_WAIT_US.fetch_add(delta, Ordering::Relaxed);
    FENCE_PEAK_US.fetch_max(delta, Ordering::Relaxed);
    if IS_RELAY_THREAD.get() {
        FENCE_BY_RELAY.fetch_add(1, Ordering::Relaxed);
    }
    let rec = fe.askers.entry(asker_tid).or_insert((0, 0));
    rec.0 += 1;
    rec.1 += delta;
    fe.last_signal = (now, asker_tid);
}

/// The first list call after a present started at `call_start`: if a waited
/// fence event was set between that present and the call, count it.
fn note_first_call_after_present(call_start: u64) {
    let (set_at, asker) = fence_events()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .last_signal;
    if set_at > LAST_PRESENT_US.load(Ordering::Relaxed) && set_at <= call_start {
        SET_BEFORE_FIRST_CALL.fetch_add(1, Ordering::Relaxed);
        SET_TO_FIRST_CALL_US.fetch_add(call_start - set_at, Ordering::Relaxed);
        FIRST_CALL_BY_ASKER.fetch_add(u64::from(asker == current_tid()), Ordering::Relaxed);
    }
}

/// One list call on this thread, begun at `started`, has returned.
pub(crate) fn recorded(started: Instant) {
    let ns = started.elapsed().as_nanos() as u64;
    add(CopyMetric::RecordCalls, 1);
    add(CopyMetric::RecordNs, ns);
    // Only the first call after a present writes the flag; the others read.
    if !SAW_RECORD_AFTER_PRESENT.load(Ordering::Relaxed)
        && !SAW_RECORD_AFTER_PRESENT.swap(true, Ordering::Relaxed)
    {
        let start_us = elapsed_us().saturating_sub(ns / 1000);
        let since_present = start_us.saturating_sub(LAST_PRESENT_US.load(Ordering::Relaxed));
        add(CopyMetric::UntilRecordUs, since_present);
        note_first_call_after_present(start_us);
    }
    RECORD_NS_SINCE_SUBMIT.set(RECORD_NS_SINCE_SUBMIT.get() + ns);
    let (acc_ns, acc_calls) = BUFFERED_RECORD.get();
    let (next_ns, next_calls) = (acc_ns + ns, acc_calls + 1);
    // Handed to the shared table a couple of milliseconds at a time.
    if next_ns < 2_000_000 {
        BUFFERED_RECORD.set((next_ns, next_calls));
        return;
    }
    BUFFERED_RECORD.set((0, 0));
    let tid = current_tid();
    let mut guard = thread_tables().lock().unwrap_or_else(|p| p.into_inner());
    let entry = guard.1.entry(tid).or_insert((0, 0));
    entry.0 += next_ns;
    entry.1 += next_calls;
}

/// A submission is called on this thread (before the submission lock).
pub(crate) use on_submission_enter as submission_begins;

pub(crate) fn on_submission_enter() {
    let now = elapsed_us();
    if !SAW_SUBMIT_AFTER_PRESENT.load(Ordering::Relaxed)
        && !SAW_SUBMIT_AFTER_PRESENT.swap(true, Ordering::Relaxed)
    {
        let since_present = now.saturating_sub(LAST_PRESENT_US.load(Ordering::Relaxed));
        add(CopyMetric::UntilSubmitUs, since_present);
    }
    let (u_us, k_us) = current_thread_cpu_us();
    SUBMIT_ENTER_STAMP.set((u_us, k_us, now));
    let rec_ns = RECORD_NS_SINCE_SUBMIT.replace(0);
    if let Some((prev_exit, prev_u, prev_k)) = LAST_SUBMIT_EXIT.get() {
        let mut guard = thread_tables().lock().unwrap_or_else(|p| p.into_inner());
        let st = guard.0.entry(current_tid()).or_default();
        st.gap_wall_us += now.saturating_sub(prev_exit);
        st.gap_user_us += u_us.saturating_sub(prev_u);
        st.gap_kernel_us += k_us.saturating_sub(prev_k);
        st.gap_record_ns += rec_ns;
    }
}

/// The submission returns; it waited `lock_us` for the submission lock and
/// `prep_us` from holding it to the start of its preparing.
pub(crate) fn submission_ends(lock_us: u64, prep_us: u64) {
    let now = elapsed_us();
    LAST_SUBMIT_US.store(now, Ordering::Relaxed);
    let (u_us, k_us) = current_thread_cpu_us();
    let (enter_u, enter_k, enter_wall) = SUBMIT_ENTER_STAMP.get();
    LAST_SUBMIT_EXIT.set(Some((now, u_us, k_us)));
    RECORD_NS_SINCE_SUBMIT.set(0);

    let mut guard = thread_tables().lock().unwrap_or_else(|p| p.into_inner());
    let st = guard.0.entry(current_tid()).or_default();
    st.submits += 1;
    st.lock_wait_us += lock_us;
    st.prep_wait_us += prep_us;
    st.in_user_us += u_us.saturating_sub(enter_u);
    st.in_kernel_us += k_us.saturating_sub(enter_k);
    st.in_wall_us += now.saturating_sub(enter_wall);
}

/// The title calls its present (before our copy to the window).
pub(crate) use on_present_begin as present_begins;

pub(crate) fn on_present_begin() {
    let since_submit = elapsed_us().saturating_sub(LAST_SUBMIT_US.load(Ordering::Relaxed));
    add(CopyMetric::TailUs, since_submit);
}

/// A frame was presented.
pub(crate) use on_frame_presented as presented;

pub(crate) fn on_frame_presented() {
    add(CopyMetric::Frames, 1);
    LAST_PRESENT_US.store(elapsed_us(), Ordering::Relaxed);
    SAW_RECORD_AFTER_PRESENT.store(false, Ordering::Relaxed);
    SAW_SUBMIT_AFTER_PRESENT.store(false, Ordering::Relaxed);
}

/// The process's working set, private bytes and page faults so far, and the
/// PC's free physical memory and commit left.
fn query_memory_snapshot() -> (u64, u64, u64, u64, u64) {
    let mut pmc = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: plain data the call fills in.
    let mut msx: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    msx.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: properly sized structures for our own process.
    unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
        GlobalMemoryStatusEx(&mut msx);
    }
    let (_, avail_phys) = pegasus_core::sim::clamp_physical_ram(msx.ullTotalPhys, msx.ullAvailPhys);
    let avail_pf = pegasus_core::sim::clamp_avail_pagefile(
        msx.ullAvailPageFile,
        msx.ullTotalPageFile,
        msx.ullTotalPhys,
    );
    (
        pmc.WorkingSetSize as u64,
        pmc.PagefileUsage as u64,
        u64::from(pmc.PageFaultCount),
        avail_phys,
        avail_pf,
    )
}

/// `parts` joined with ", ", or "none" when there are none.
fn listed_or_none(parts: &[String]) -> String {
    match parts {
        [] => "none".to_owned(),
        _ => parts.join(", "),
    }
}

/// Bytes as binary megabytes.
fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// The counters of one report, each divided by its frames.
struct PerFrame(Vec<f64>);

impl PerFrame {
    fn of(&self, m: CopyMetric) -> f64 {
        self.0[m as usize]
    }
    /// A byte counter in (decimal) megabytes.
    fn mb(&self, m: CopyMetric) -> f64 {
        self.of(m) / 1e6
    }
    /// A microsecond counter in milliseconds.
    fn ms(&self, m: CopyMetric) -> f64 {
        self.of(m) / 1e3
    }
    /// A nanosecond counter in milliseconds.
    fn ns_ms(&self, m: CopyMetric) -> f64 {
        self.of(m) / 1e6
    }
}

/// Prints every counter and table summed since the last call, divided by
/// the frames presented in between (not by `fallback_frames`, the frames of
/// the last second: a 4 s frame after an unreported one would count two
/// frames as one), then the other modules' reports. `fallback_frames` is
/// used only when no frame was presented.
pub(crate) fn log(fallback_frames: f64) {
    let presented_cnt = METRICS[CopyMetric::Frames as usize].swap(0, Ordering::Relaxed);
    let denom = if presented_cnt > 0 {
        presented_cnt as f64
    } else {
        fallback_frames
    };

    let (_, _, pf_total, _, _) = query_memory_snapshot();
    static PREV_PF: AtomicU64 = AtomicU64::new(0);
    let pf_delta = pf_total.saturating_sub(PREV_PF.swap(pf_total, Ordering::Relaxed));

    let per = PerFrame(
        METRICS
            .iter()
            .map(|slot| slot.swap(0, Ordering::Relaxed) as f64 / denom)
            .collect(),
    );
    log_counters(&per, pf_delta as f64 / denom, denom);

    let (whole, peak_wait, waits, timed, by_place, notes, compared, ranges) = {
        let mut t = tables().lock().unwrap_or_else(|p| p.into_inner());
        let mut timed: Vec<(String, (u64, u64, u64))> =
            std::mem::take(&mut t.timed_cmds).into_iter().collect();
        timed.sort_by_key(|(_, (_, us, _))| Reverse(*us));
        t.watched_keys = timed
            .iter()
            .take(NOTED_PROGRAMS)
            .map(|(k, _)| k.clone())
            .collect();
        (
            std::mem::take(&mut t.whole_copies),
            std::mem::take(&mut t.peak_wait),
            std::mem::take(&mut t.gpu_waits),
            timed,
            std::mem::take(&mut t.by_place),
            std::mem::take(&mut t.watched_notes),
            std::mem::take(&mut t.compared_ranges),
            std::mem::take(&mut t.ranges),
        )
    };

    log_whole_copies(&per, whole, denom);
    log_card_waits(&per, peak_wait, waits, denom);
    log_timed_commands(&timed, &by_place, &notes, denom);
    log_shader_write_waits(&per);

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

    log_compared(compared, denom);
    log_thread_work(denom);
    log_fence_events(denom);
    log_memory();
    log_ranges(ranges, denom);

    crate::regions::log(denom);
    crate::finals::report(denom);
    crate::shadow::padded_report(denom);
    crate::askwhy::report(denom);
}

/// The counter lines: copies, recording, other views of guarded blocks, and
/// the frame's account.
fn log_counters(per: &PerFrame, faults_per_frame: f64, denom: f64) {
    tracing::debug!(
        "copies a frame: {:.1} submissions; {:.0} title copies of {:.1} MB; refreshes {:.0} of {:.1} MB, \
         skipped {:.0} of {:.1} MB; {:.0} runs taking {:.1} ms; {:.0} queries taking {:.2} ms, moving {:.2} \
         ms, {:.2} MB unmapped; {:.0} page faults; write-watch askings {:.0} taking {:.2} ms, {:.1} MB looked \
         at of which {:.1} MB unchanged; {:.1} fallbacks; {:.0} guard faults",
        per.of(C::Submissions),
        per.of(C::Copies),
        per.mb(C::CopyBytes),
        per.of(C::Refreshes),
        per.mb(C::RefreshBytes),
        per.of(C::Skipped),
        per.mb(C::SkippedBytes),
        per.of(C::Runs),
        per.ms(C::RunUs),
        per.of(C::Queries),
        per.ms(C::QueryUs),
        per.ms(C::MoveUs),
        per.mb(C::Unmapped),
        faults_per_frame,
        per.of(C::Watches),
        per.ms(C::WatchUs),
        per.mb(C::Checked),
        per.mb(C::Unchanged),
        per.of(C::Fallbacks),
        per.of(C::GuardFaults),
    );
    tracing::debug!(
        "recording a frame ({denom:.0} frames): list calls {:.0} taking {:.1} ms on all recording threads; \
         {:.1} ms waiting for pipelines being made; dynamic descriptor runs {:.0} asked, {:.0} refused, {:.1} \
         ms searching; marker notes {:.1} ms; ranges shaders write: {:.0} steps in {:.1} submissions, \
         snapshots {:.1} ms, {:.1} MB compared afterwards; sparse reads {:.1} ms; guards {:.1} ms; {:.1} MB \
         copied whole (memory nobody watches); {:.1} frame waits of the title sleeping {:.1} ms (all \
         threads); ranges of shaders that cannot store to buffers left out: {:.0} steps of {:.1} MB",
        per.of(C::RecordCalls),
        per.ns_ms(C::RecordNs),
        per.ms(C::PipelineWaitUs),
        per.of(C::DynamicAsked),
        per.of(C::DynamicRefused),
        per.ns_ms(C::DynamicNs),
        per.ns_ms(C::NoteNs),
        per.of(C::GpuWrites),
        per.of(C::BackSubmissions),
        per.ms(C::SnapshotUs),
        per.mb(C::BackCompared),
        per.ms(C::SparseUs),
        per.ms(C::GuardUs),
        per.mb(C::WholeBytes),
        per.of(C::PaceWaits),
        per.ms(C::PaceUs),
        per.of(C::GpuWritesLeftOut),
        per.mb(C::GpuWritesLeftOutBytes),
    );
    let [guarded_with_views, written_by_mapping, crowded_pages] = crate::watch::ALIASES
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    tracing::debug!(
        "guarded blocks seen through other views, since the start: {guarded_with_views} blocks guarded while \
         another view of their bytes exists, {written_by_mapping} taken as written because a view of their \
         bytes was mapped, {crowded_pages} pages with more than {crowd} views guarded at one address",
        crowd = crate::watch::MANY_VIEWS,
    );
    static PREV_CPU: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let (cur_u, cur_k) = current_process_cpu_us();
    let (cpu_u_ms, cpu_k_ms) = {
        let mut prev = PREV_CPU.lock().unwrap_or_else(|p| p.into_inner());
        let spent = (cur_u.saturating_sub(prev.0), cur_k.saturating_sub(prev.1));
        *prev = (cur_u, cur_k);
        (spent.0 as f64 / 1e3 / denom, spent.1 as f64 / 1e3 / denom)
    };
    tracing::debug!(
        "a frame's account: after the present {:.1} ms to the first list call and {:.1} ms to the first \
         submission, {:.1} ms from the last submission to the present call; resetting lists {:.1} ms; the \
         whole process ran {cpu_u_ms:.0} ms user and {cpu_k_ms:.0} ms kernel over all threads; shader \
         write-back: {:.1} ms finding {:.0} differing pieces, {:.1} ms copying them back; {:.1} held \
         submissions run at the present before their waits were met; memory-value waits: {:.0} looks taking \
         {:.1} ms; host lists: {:.0} made taking {:.1} ms, {:.0} dropped at landing as not run by their \
         submission and {:.0} as beyond the idle pool's limits; {:.0} parts of held submissions run alone \
         though the next part could have joined them",
        per.ms(C::UntilRecordUs),
        per.ms(C::UntilSubmitUs),
        per.ms(C::TailUs),
        per.ns_ms(C::ResetNs),
        per.ms(C::BackScanUs),
        per.of(C::BackDiffer),
        per.ms(C::BackSyncUs),
        per.of(C::Forced),
        per.of(C::WaitChecks),
        per.ns_ms(C::WaitCheckNs),
        per.of(C::HostLists),
        per.ns_ms(C::HostListNs),
        per.of(C::HostListsNotRun),
        per.of(C::HostListsOver),
        per.of(C::PartsTogether),
    );
}

/// Memory copied whole because nobody tells us about it, largest first.
fn log_whole_copies(per: &PerFrame, whole: HashMap<(usize, usize), (u64, u64)>, denom: f64) {
    let mut whole: Vec<((usize, usize), (u64, u64))> = whole.into_iter().collect();
    whole.sort_by_key(|&((_, len), (n, _))| Reverse(len as u64 * n));
    tracing::debug!(
        "  copied whole (memory nobody watches): {:.1} ms a frame over {} ranges; the largest:",
        per.ms(C::WholeUs),
        whole.len()
    );
    for ((at, len), (n, us)) in whole.into_iter().take(6) {
        tracing::debug!(
            "  copied whole {at:#x}+{len:#x}: {:.1} times, {:.2} MB, {:.2} ms a frame",
            n as f64 / denom,
            (len as u64 * n) as f64 / 1e6 / denom,
            us as f64 / 1e3 / denom
        );
    }
}

/// The waits for the card: by length class, those for submissions that hand
/// nothing back, the longest, and the twelve heaviest kinds of work.
fn log_card_waits(
    per: &PerFrame,
    peak: (u64, String),
    waits: HashMap<String, (u64, u64)>,
    denom: f64,
) {
    tracing::debug!(
        "  card waits a frame: {:.1} submissions under 2 ms ({:.1} ms), {:.1} from 2 to 8 ms ({:.1} ms), \
         {:.1} from 8 to 32 ms ({:.1} ms), {:.1} longer ({:.1} ms); {:.1} submissions give the title nothing \
         back ({:.1} ms of the waiting); the longest wait since the last report {:.1} ms, {}",
        per.of(C::CardUnder2),
        per.ms(C::CardUnder2Us),
        per.of(C::Card2To8),
        per.ms(C::Card2To8Us),
        per.of(C::Card8To32),
        per.ms(C::Card8To32Us),
        per.of(C::CardOver32),
        per.ms(C::CardOver32Us),
        per.of(C::NothingBack),
        per.ms(C::NothingBackUs),
        peak.0 as f64 / 1e3,
        peak.1
    );
    let mut waits: Vec<(String, (u64, u64))> = waits.into_iter().collect();
    waits.sort_by_key(|&(_, (_, us))| Reverse(us));
    for (work, (n, us)) in waits.into_iter().take(12) {
        let shown: String = work.chars().take(700).collect();
        tracing::debug!(
            "  card waits by the work run: {:.1} ms a frame over {:.1} submissions a frame: {shown}",
            us as f64 / 1e3 / denom,
            n as f64 / denom,
        );
    }
}

/// The timing run's commands: all kinds summed and by first word, the ray
/// tracing line, by where their memory lives, the bindings of the slowest
/// programs, and the forty heaviest kinds.
fn log_timed_commands(
    timed: &[(String, (u64, u64, u64))],
    by_place: &[(u64, u64)],
    notes: &HashMap<String, (String, u64)>,
    denom: f64,
) {
    let a_frame = |(n, us): (u64, u64)| {
        format!(
            "{:.1} ms over {:.0}",
            us as f64 / 1e3 / denom,
            n as f64 / denom
        )
    };
    if !timed.is_empty() {
        let mut by_word: Vec<(&str, u64, u64)> = Vec::new();
        for (key, (n, us, _)) in timed {
            let word = key.split(' ').next().unwrap_or("");
            if let Some(slot) = by_word.iter_mut().find(|w| w.0 == word) {
                slot.1 += n;
                slot.2 += us;
            } else {
                by_word.push((word, *n, *us));
            }
        }
        by_word.sort_by_key(|w| Reverse(w.2));
        let total_us: u64 = by_word.iter().map(|w| w.2).sum();
        let words: Vec<String> = by_word
            .iter()
            .map(|&(word, n, us)| format!("{word} {}", a_frame((n, us))))
            .collect();
        tracing::debug!(
            "  card time by command (timing run), {} kinds summed: {:.1} ms a frame; by first word: {}",
            timed.len(),
            total_us as f64 / 1e3 / denom,
            words.join(", "),
        );
        crate::bvh::timing_line(timed, denom);
        let places: Vec<String> = PLACE_WORDS
            .iter()
            .zip(&by_place[4..])
            .map(|(word, &v)| format!("{word} {}", a_frame(v)))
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
            a_frame(by_place[0]),
            a_frame(by_place[1]),
            a_frame(by_place[2]),
            a_frame(by_place[3]),
            places.join(", ")
        );
    }
    for (rank, (key, (n, us, _))) in timed.iter().take(NOTED_PROGRAMS).enumerate() {
        let Some((binds, noted)) = notes.get(key) else {
            continue;
        };
        tracing::debug!(
            "  memory of the slowest programs (timing run) #{}: {key}: {:.2} ms a frame over {:.1} commands a \
             frame ({noted} noted since the last report, the last of them): {binds}",
            rank + 1,
            *us as f64 / 1e3 / denom,
            *n as f64 / denom,
        );
    }
    for (key, (n, us, longest)) in timed.iter().take(40) {
        tracing::debug!(
            "  card time by command (timing run): {:.2} ms a frame over {:.1} commands a frame, longest {:.2} \
             ms: {key}",
            *us as f64 / 1e3 / denom,
            *n as f64 / denom,
            *longest as f64 / 1e3
        );
    }
}

/// Waits for every earlier shader write, and the timing run's time outside
/// its timestamps.
fn log_shader_write_waits(per: &PerFrame) {
    tracing::debug!(
        "  waits for all earlier shader writes a frame: {:.0} for the title's barrier groups, {:.0} for its \
         buffer barriers; {:.0} indirect commands bounded (each a dispatch of ours between two such waits)",
        per.of(C::WaitsForGroups),
        per.of(C::WaitsForBuffers),
        per.of(C::IndirectBounded),
    );
    if per.of(C::TimedGroups) > 0.0 {
        tracing::debug!(
            "  timing run, waits beyond the timed commands a frame: {:.1} lists waited for alone; {:.1} ms in \
             the first list of each submission (with the card copies' list sent before it), {:.1} ms in the \
             rest (submitting, waking, each list's start); {:.0} commands beyond a list's {} timestamps, \
             untimed",
            per.of(C::TimedGroups),
            per.ms(C::TimedOutsideFirstUs),
            per.ms(C::TimedOutsideUs),
            per.of(C::UntimedCommands),
            crate::host::TIMESTAMP_SLOTS,
        );
    }
}

/// Ranges compared after submissions, largest first, and how much of each
/// shaders had written.
fn log_compared(compared: HashMap<(usize, usize), (u64, u64)>, denom: f64) {
    let mut compared: Vec<((usize, usize), (u64, u64))> = compared.into_iter().collect();
    compared.sort_by_key(|&((_, len), (n, _))| Reverse(len as u64 * n));
    tracing::debug!(
        "  compared after submissions: {} ranges; the largest:",
        compared.len()
    );
    for ((at, len), (n, written)) in compared.into_iter().take(8) {
        tracing::debug!(
            "  compared {at:#x}+{len:#x}: {:.1} times, {:.2} MB, {:.3} MB written back a frame",
            n as f64 / denom,
            (len as u64 * n) as f64 / 1e6 / denom,
            written as f64 / 1e6 / denom
        );
    }
}

/// The four busiest submitting threads, and the list calls by thread.
fn log_thread_work(denom: f64) {
    let (submitters, recorders) = {
        let mut guard = thread_tables().lock().unwrap_or_else(|p| p.into_inner());
        (std::mem::take(&mut guard.0), std::mem::take(&mut guard.1))
    };
    let mut submitters: Vec<(u32, SubmitThreadStats)> = submitters.into_iter().collect();
    submitters.sort_by_key(|(_, s)| Reverse(s.submits));
    let ms = |us: u64| us as f64 / 1e3 / denom;
    for (tid, s) in submitters.iter().take(4) {
        tracing::debug!(
            "  thread {tid}: {:.1} submissions a frame; between them {:.1} ms ({:.1} ms user and {:.1} ms \
             kernel running, {:.1} ms in list calls); inside them {:.1} ms ({:.1} ms user and {:.1} ms kernel \
             running, {:.1} ms waiting for the submission lock itself, {:.1} ms from holding it to the \
             preparing: settling flights in the air and the sweep)",
            s.submits as f64 / denom,
            ms(s.gap_wall_us),
            ms(s.gap_user_us),
            ms(s.gap_kernel_us),
            s.gap_record_ns as f64 / 1e6 / denom,
            ms(s.in_wall_us),
            ms(s.in_user_us),
            ms(s.in_kernel_us),
            ms(s.lock_wait_us),
            ms(s.prep_wait_us),
        );
    }
    let mut recorders: Vec<(u32, (u64, u64))> = recorders.into_iter().collect();
    recorders.sort_by_key(|&(_, (ns, _))| Reverse(ns));
    let busiest: Vec<String> = recorders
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
        recorders.len(),
        busiest.join(", ")
    );
}

/// The title's fence events and the threads that asked for them.
fn log_fence_events(denom: f64) {
    let set = FENCE_SET_CNT.swap(0, Ordering::Relaxed);
    let waited_us = FENCE_WAIT_US.swap(0, Ordering::Relaxed);
    let longest_us = FENCE_PEAK_US.swap(0, Ordering::Relaxed);
    let by_relay = FENCE_BY_RELAY.swap(0, Ordering::Relaxed);
    let before_call = SET_BEFORE_FIRST_CALL.swap(0, Ordering::Relaxed);
    let to_call_us = SET_TO_FIRST_CALL_US.swap(0, Ordering::Relaxed);
    let by_asker = FIRST_CALL_BY_ASKER.swap(0, Ordering::Relaxed);
    let askers = std::mem::take(
        &mut fence_events()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .askers,
    );
    let mut askers: Vec<(u32, (u64, u64))> = askers.into_iter().collect();
    askers.sort_by_key(|&(_, (_, us))| Reverse(us));
    let shown: Vec<String> = askers
        .iter()
        .take(6)
        .map(|&(tid, (n, us))| {
            format!(
                "thread {tid} {:.1} events {:.1} ms",
                n as f64 / denom,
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
        set as f64 / denom,
        waited_us as f64 / 1e3 / set.max(1) as f64,
        waited_us as f64 / 1e3 / denom,
        longest_us as f64 / 1e3,
        by_relay as f64 / denom,
        listed_or_none(&shown),
        100.0 * before_call as f64 / denom,
        to_call_us as f64 / 1e3 / before_call.max(1) as f64,
        100.0 * by_asker as f64 / before_call.max(1) as f64,
    );
}

/// The "what holds it" line: what is alive of the buffers made so far, what
/// the windows hold and what holds them, and our own allocations.
///
/// `lists` is `host::ALIVE` (lists alive; scratch chunks and bytes; spare
/// chunks and bytes; taken from the spare ones; other upload buffers and
/// bytes), `windows` is `shadow::window_use_counts` (bytes ever copied; shown by
/// slots, held by lists or the heap pass, asked for without a length: each
/// windows and bytes), `elsewhere` the buffer views of the heap whose slot
/// showed another copy, `views` is `descriptor::views_kept` (distinct, free,
/// bytes first), `own` the four byte classes then the four block counts.
fn holders_text(
    lists: &[u64],
    windows: &[u64],
    elsewhere: u64,
    views: &[u64],
    own: &[u64; 8],
) -> String {
    let own_bytes: u64 = own[..4].iter().sum();
    let own_blocks: u64 = own[4..].iter().sum();
    format!(
        "memory, what holds it: host lists alive {}; their scratch memory {} chunks of {:.0} MB, {} of \
         them spare with {:.0} MB ({} taken from the spare ones so far); their other upload buffers {} \
         alive of {:.0} MB; windows outside buffers: {:.0} MB of their pages ever copied, {} shown by \
         descriptor slots of {:.0} MB, {} held by lists or the heap pass of {:.0} MB, {} asked for without a \
         length of {:.0} MB; heap buffer views whose slot showed a copy other than the one brought up to \
         date: {elsewhere}; distinct views kept {} ({} free) of {:.0} MB; our own allocations {:.0} MB in \
         {own_blocks} blocks (under 4 KiB {:.0} MB in {}, to 64 KiB {:.0} MB in {}, to 1 MiB {:.0} MB in {}, \
         larger {:.0} MB in {})",
        lists[0],
        lists[1],
        mib(lists[2]),
        lists[3],
        mib(lists[4]),
        lists[5],
        lists[6],
        mib(lists[7]),
        mib(windows[0]),
        windows[1],
        mib(windows[2]),
        windows[3],
        mib(windows[4]),
        windows[5],
        mib(windows[6]),
        views[0],
        views[1],
        mib(views[2]),
        mib(own_bytes),
        mib(own[0]),
        own[4],
        mib(own[1]),
        own[5],
        mib(own[2]),
        own[6],
        mib(own[3]),
        own[7],
    )
}

/// Where the memory is: the process and the PC, what this crate holds by
/// kind now, and the host buffers made since the start. Every sixth call
/// also walks the address space on a thread of its own.
fn log_memory() {
    let (working, private, _, free, commit_left) = query_memory_snapshot();
    let copies = crate::shadow::memory();
    let host_textures = crate::resource::HOST_TEXTURES
        .each_ref()
        .map(|t| t.load(Ordering::Relaxed));
    let made = crate::host::MADE
        .each_ref()
        .map(|m| m.load(Ordering::Relaxed));
    let windows = crate::shadow::windows();
    let census = crate::resource::texture_census();
    let counts = census.totals;
    let host_copies_made = crate::resource::HOST_COPIES_MADE.load(Ordering::Relaxed);
    let card = crate::host::host()
        .and_then(|h| h.video_memory())
        .unwrap_or_default();
    if let Some(h) = crate::host::host() {
        h.log_video_memory("with the memory line");
    }
    // The walk takes about 0.6 s, and a query of a region of gigabytes holds
    // up other threads' memory calls meanwhile: only every sixth report, and
    // never two at once.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static WALKING: AtomicBool = AtomicBool::new(false);
    if CALLS.fetch_add(1, Ordering::Relaxed) % 6 == 5 && !WALKING.swap(true, Ordering::Relaxed) {
        let spawned = std::thread::Builder::new()
            .name("pegasus-memory-map".to_owned())
            .spawn(|| {
                memory_map::log();
                WALKING.store(false, Ordering::Relaxed);
            });
        if spawned.is_err() {
            WALKING.store(false, Ordering::Relaxed);
        }
    }
    let kept = crate::pipeline::retained();
    tracing::debug!(
        "memory kept beside what follows: shader containers {} of {:.0} MB, translations {} of {:.0} MB",
        kept[0],
        mib(kept[1]),
        kept[2],
        mib(kept[3]),
    );
    tracing::debug!(
        "memory of textures: {} title textures without a host copy yet ({:.0} MB of title memory); host copies \
         the host renders to or writes {} alive of {:.0} MB; host copies the title fills {} alive of {:.0} MB \
         ({} of them placed); {} host copies made in all; the card: {:.0} MB in use of a {:.0} MB budget, \
         {:.0} MB of the PC's memory shared with it in use",
        counts[2],
        mib(counts[3]),
        counts[0],
        mib(counts[1]),
        counts[4],
        mib(counts[5]),
        counts[6],
        host_copies_made,
        mib(card[1]),
        mib(card[0]),
        mib(card[3]),
    );
    log_texture_kinds(&census);
    crate::regions::log_pool(&census.pool_copies, &census.pool_objects);
    crate::poolheap::log_report();
    tracing::debug!(
        "memory released since the start: {} windows outside buffers of {:.0} MB; of the windows alive, {:.0} \
         MB lie between the lowest and the highest address asked for in each",
        windows[0],
        mib(windows[1]),
        mib(windows[2]),
    );
    tracing::debug!(
        "memory: {:.0} MB private ({:.0} MB of it resident; the PC has {:.0} MB free and {:.0} MB of commit \
         left); host copies of title memory {} alive of {:.0} MB, among them {} windows outside buffers of \
         {:.0} MB; snapshot buffers kept {} reserving {:.0} MB; host textures {} alive of {:.0} MB, {} placed \
         in title memory; made so far: upload buffers {} of {:.0} MB, shared buffers {} of {:.0} MB, card \
         buffers {} of {:.0} MB",
        mib(private),
        mib(working),
        mib(free),
        mib(commit_left),
        copies[0],
        mib(copies[1]),
        copies[2],
        mib(copies[3]),
        copies[4],
        mib(copies[5]),
        host_textures[0],
        mib(host_textures[1]),
        crate::resource::placed_textures(),
        made[0],
        mib(made[1]),
        made[2],
        mib(made[3]),
        made[4],
        mib(made[5]),
    );
    tracing::debug!(
        "memory, placed textures: {} were asked for again with other filler words in their description (a \
         resource and a host copy each, since the filler left the key)",
        crate::resource::placed_filler_twins()
    );
    let lists_alive = crate::host::ALIVE
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed));
    let window_use = crate::shadow::window_use_counts();
    let views = crate::descriptor::views_kept();
    let mut own = [0u64; 8];
    for tier in 0..4 {
        own[tier] = ALLOC_BYTES_BY_TIER[tier].load(Ordering::Relaxed);
        own[4 + tier] = ALLOC_BLOCKS_BY_TIER[tier].load(Ordering::Relaxed);
    }
    let elsewhere = crate::draw::HEAP_VIEWS_ELSEWHERE.load(Ordering::Relaxed);
    tracing::debug!(
        "{}",
        holders_text(&lists_alive, &window_use, elsewhere, &views, &own)
    );
    let lists = crate::host::LISTS
        .each_ref()
        .map(|l| l.load(Ordering::Relaxed));
    tracing::debug!(
        "memory, more: views named whole in their records since the start: {} constant buffer views, {} \
         views of placed memory; of the view table's entries {} are constant buffer views and {} views of \
         placed memory; shapes of placed views kept: {}; host lists: {} made by the host, {} preludes made \
         for them, private bytes grew by {:.0} MB while lists were made; colour twins of depth textures: \
         {:.0} MB; host copies of placed textures whose title memory is no longer mapped (estimate): {:.0} \
         MB, still shown by a descriptor slot {:.0} MB; our own blocks of 32 MB and more, in MB: {}",
        views[6],
        views[7],
        views[3],
        views[4],
        views[5],
        lists[0],
        lists[1],
        lists[2] as i64 as f64 / (1u64 << 20) as f64,
        mib(counts[7]),
        mib(counts[8]),
        mib(counts[9]),
        large_block_list(),
    );
    tracing::debug!(
        "memory, windows: the {:.0} MB of windows cover {:.0} MB of title memory (the difference is memory in \
         more than one window, copied once for each); host lists never reset since made: {}",
        mib(copies[3]),
        mib(crate::shadow::window_cover()),
        lists[3],
    );
}

/// The host copies of title textures by where the title's object lies, its
/// kind and the copy's size; the largest copies; the depth textures' twins.
fn log_texture_kinds(census: &crate::resource::TextureCensus) {
    use crate::resource as res;
    let place_text = |cells: &[[[u64; 2]; res::SIZES.len()]; res::KINDS.len()]| {
        let mut total = [0u64; 2];
        let mut kinds: Vec<String> = Vec::new();
        for (kind, sizes) in res::KINDS.iter().zip(cells) {
            let mut kind_total = [0u64; 2];
            let mut parts: Vec<String> = Vec::new();
            for (size, cell) in res::SIZES.iter().zip(sizes) {
                kind_total[0] += cell[0];
                kind_total[1] += cell[1];
                if cell[0] > 0 {
                    parts.push(format!("{size} {} {:.1} MiB", cell[0], mib(cell[1])));
                }
            }
            total[0] += kind_total[0];
            total[1] += kind_total[1];
            if !parts.is_empty() {
                kinds.push(format!(
                    "{kind} {} {:.1} MiB ({})",
                    kind_total[0],
                    mib(kind_total[1]),
                    parts.join(", ")
                ));
            }
        }
        format!(
            "{} {:.1} MiB: {}",
            total[0],
            mib(total[1]),
            listed_or_none(&kinds)
        )
    };
    tracing::debug!(
        "memory of textures, host copies by place, kind and size: in the alias pool {}; outside it {}; without \
         a host copy yet: in the alias pool {} ({:.1} MiB of title memory), outside it {} ({:.1} MiB)",
        place_text(&census.by_place[0]),
        place_text(&census.by_place[1]),
        census.without_copy[0][0],
        mib(census.without_copy[0][1]),
        census.without_copy[1][0],
        mib(census.without_copy[1][1]),
    );
    let largest: Vec<&str> = census
        .biggest
        .iter()
        .map(|(_, what)| what.as_str())
        .collect();
    tracing::debug!(
        "memory of textures, largest host copies ({} listed): {}",
        largest.len(),
        largest.join("; "),
    );
    let tw = &census.twin_totals;
    tracing::debug!(
        "memory of textures, twins of depth textures: colour twins {} of {:.1} MiB, depth plane twins {} of \
         {:.1} MiB, through buffers {} of {:.1} MiB; asked for an unordered access view or a barrier since \
         made: colour twins {} of {:.1} MiB, depth plane twins {} of {:.1} MiB; depth textures none of whose \
         twins was ever asked for: {}, their twins and through buffers {:.1} MiB",
        tw[0],
        mib(tw[1]),
        tw[2],
        mib(tw[3]),
        tw[4],
        mib(tw[5]),
        tw[6],
        mib(tw[7]),
        tw[8],
        mib(tw[9]),
        tw[10],
        mib(tw[11]),
    );
}

/// The refreshed ranges: first by their time (a refresh costs mostly its
/// write-watch and guard askings, not its bytes), then by their bytes with
/// the type of memory each lies in.
fn log_ranges(ranges: HashMap<(usize, usize), (u64, u64, u64, u32)>, denom: f64) {
    let mut by_time: Vec<((usize, usize), (u64, u64, u64, u32))> = ranges.into_iter().collect();
    by_time.sort_by_key(|&(_, (_, _, us, _))| Reverse(us));
    let mut refreshes = 0u64;
    let mut all_us = 0u64;
    let mut quick_refreshes = 0u64;
    let mut quick_us = 0u64;
    for &(_, (n, _, us, _)) in &by_time {
        refreshes += n;
        all_us += us;
        // Under a millisecond a refresh on average.
        if us < 1000 * n.max(1) {
            quick_refreshes += n;
            quick_us += us;
        }
    }
    let ten_slowest_us: u64 = by_time.iter().take(10).map(|&(_, (_, _, us, _))| us).sum();
    let distinct_ranges = by_time.len();
    tracing::debug!(
        "  refreshed ranges: {} distinct, {:.0} refreshes taking {:.1} ms a frame; the ten slowest {:.1} ms of \
         it; those under 1 ms a refresh: {:.1} ms over {:.0}",
        distinct_ranges,
        refreshes as f64 / denom,
        all_us as f64 / 1e3 / denom,
        ten_slowest_us as f64 / 1e3 / denom,
        quick_us as f64 / 1e3 / denom,
        quick_refreshes as f64 / denom,
    );
    for &((at, len), (n, bytes, us, _)) in by_time.iter().take(10) {
        tracing::debug!(
            "  slow refresh {at:#x}+{len:#x}: {:.1} times, {:.2} MB asked, {:.2} ms a frame",
            n as f64 / denom,
            bytes as f64 / 1e6 / denom,
            us as f64 / 1e3 / denom
        );
    }
    let mut by_bytes = by_time;
    by_bytes.sort_by_key(|&(_, (_, bytes, _, _))| Reverse(bytes));
    for ((at, len), (n, bytes, us, _)) in by_bytes.into_iter().take(10) {
        tracing::debug!(
            "  copied {at:#x}+{len:#x} (memory type {:#x}): {:.1} times, {:.2} MB, {:.2} ms a frame",
            memory_type_at(at),
            n as f64 / denom,
            bytes as f64 / 1e6 / denom,
            us as f64 / 1e3 / denom
        );
    }
}

/// The type of the memory region holding `addr` (`MEM_PRIVATE`, `MEM_MAPPED`,
/// `MEM_IMAGE`; 0 when the query fails).
fn memory_type_at(addr: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data the query fills in.
    let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    unsafe { VirtualQuery(addr as *const _, &mut region, size_of_val(&region)) };
    region.Type
}

/// A walk of the process's address space: what is committed by kind, and
/// how much of each kind is resident (one page in every 64 KiB is asked
/// about). The title's own memory lies at console addresses below 1 TiB,
/// everything the host allocates far above.
mod memory_map {
    use std::collections::HashMap;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// The kinds the committed memory is sorted into.
    const KIND_NAMES: [&str; 10] = [
        "the title's heaps (private, console addresses)",
        "views of the title's pages (mapped, console addresses)",
        "the title's page pool (mapped, 1 GB and more)",
        "process heap segments (private, 15.8 MB each)",
        "windows of title memory and other 4 MiB allocations",
        "write-combined (buffers shared with the card)",
        "other private allocations of 1 MB and more",
        "other private allocations under 1 MB",
        "files and other mappings at host addresses",
        "programs and libraries",
    ];
    const HEAPS: usize = 0;
    const PAGE_VIEWS: usize = 1;
    const PAGE_POOL: usize = 2;
    const HEAP_SEGMENTS: usize = 3;
    const WINDOWS: usize = 4;
    const WRITE_COMBINED: usize = 5;
    const BIG_PRIVATE: usize = 6;
    const SMALL_PRIVATE: usize = 7;
    const HOST_MAPPINGS: usize = 8;
    const IMAGES: usize = 9;

    /// Console addresses lie below this.
    const CONSOLE_END: usize = 1 << 40;
    /// One page asked about stands for this many bytes.
    const SAMPLE_STEP: usize = 64 << 10;
    /// Pages asked about in one working-set query.
    const BATCH: usize = 4096;
    /// The whole size of a process heap segment.
    const HEAP_SEGMENT_BYTES: usize = 0xfd_0000;

    /// One region of the walk.
    struct Region {
        allocation: usize,
        start: usize,
        bytes: usize,
        committed: bool,
        kind_of_memory: u32,
        protection: u32,
    }

    /// Residency of sampled pages, summed by kind.
    struct ResidencyProbe {
        pages: Vec<[usize; 2]>,
        stands_for: Vec<(usize, u64)>,
        resident: [u64; KIND_NAMES.len()],
    }

    impl ResidencyProbe {
        fn ask(&mut self, page: usize, kind: usize, bytes: u64) {
            self.pages.push([page, 0]);
            self.stands_for.push((kind, bytes));
            if self.pages.len() == BATCH {
                self.flush();
            }
        }

        fn flush(&mut self) {
            if self.pages.is_empty() {
                return;
            }
            // SAFETY: our own process; `pages` holds as many two-word
            // entries as the length says, which the call fills in.
            let answered = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    self.pages.as_mut_ptr().cast(),
                    (self.pages.len() * 16) as u32,
                )
            } != 0;
            if answered {
                for (page, &(kind, bytes)) in self.pages.iter().zip(&self.stands_for) {
                    // Bit 0 of the answer: the page is in the working set.
                    if page[1] & 1 != 0 {
                        self.resident[kind] += bytes;
                    }
                }
            }
            self.pages.clear();
            self.stands_for.clear();
        }
    }

    fn walk() -> Vec<Region> {
        let mut spans = Vec::new();
        let mut cursor = 0usize;
        loop {
            // SAFETY: plain data the query fills in.
            let mut found: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let filled =
                unsafe { VirtualQuery(cursor as *const _, &mut found, size_of_val(&found)) };
            if filled == 0 {
                break;
            }
            if found.State != MEM_FREE {
                spans.push(Region {
                    allocation: found.AllocationBase as usize,
                    start: found.BaseAddress as usize,
                    bytes: found.RegionSize,
                    committed: found.State == MEM_COMMIT,
                    kind_of_memory: found.Type,
                    protection: found.Protect,
                });
            }
            let after = (found.BaseAddress as usize).saturating_add(found.RegionSize);
            if after <= cursor {
                break;
            }
            cursor = after;
        }
        spans
    }

    /// Logs the committed memory by kind, then the private allocations left
    /// as "other" (and the write-combined ones) grouped by their size, which
    /// names their owners.
    pub(super) fn log() {
        let started = std::time::Instant::now();
        let regions = walk();
        // Each allocation's whole size, its reserved parts included.
        let mut allocation_bytes: HashMap<usize, usize> = HashMap::new();
        for r in &regions {
            *allocation_bytes.entry(r.allocation).or_default() += r.bytes;
        }
        let kind_of = |r: &Region| -> usize {
            let whole = allocation_bytes.get(&r.allocation).copied().unwrap_or(0);
            let at_console = r.allocation < CONSOLE_END;
            if r.kind_of_memory == MEM_IMAGE {
                return IMAGES;
            }
            if r.kind_of_memory == MEM_MAPPED {
                return match (at_console, whole >= 1 << 30) {
                    (false, _) => HOST_MAPPINGS,
                    (true, true) => PAGE_POOL,
                    (true, false) => PAGE_VIEWS,
                };
            }
            if at_console {
                HEAPS
            } else if whole == HEAP_SEGMENT_BYTES {
                HEAP_SEGMENTS
            } else if whole == 4 << 20 {
                WINDOWS
            } else if r.protection & PAGE_WRITECOMBINE != 0 {
                WRITE_COMBINED
            } else if whole >= 1 << 20 {
                BIG_PRIVATE
            } else {
                SMALL_PRIVATE
            }
        };
        let mut committed = [0u64; KIND_NAMES.len()];
        let mut sampler = ResidencyProbe {
            pages: Vec::with_capacity(BATCH),
            stands_for: Vec::with_capacity(BATCH),
            resident: [0; KIND_NAMES.len()],
        };
        for r in regions.iter().filter(|r| r.committed) {
            let kind = kind_of(r);
            committed[kind] += r.bytes as u64;
            for offset in (0..r.bytes).step_by(SAMPLE_STEP) {
                sampler.ask(
                    r.start + offset,
                    kind,
                    SAMPLE_STEP.min(r.bytes - offset) as u64,
                );
            }
        }
        sampler.flush();
        let kinds: Vec<String> = KIND_NAMES
            .iter()
            .enumerate()
            .filter(|&(k, _)| committed[k] > 0)
            .map(|(k, name)| {
                format!(
                    "{name} {} MB ({} MB resident)",
                    committed[k] >> 20,
                    sampler.resident[k] >> 20
                )
            })
            .collect();
        tracing::debug!(
            "memory map ({} regions, {} ms): {}",
            regions.len(),
            started.elapsed().as_millis(),
            kinds.join("; ")
        );
        // Committed bytes by allocation, then allocations by kind and size.
        let mut per_allocation: HashMap<usize, (usize, u64)> = HashMap::new();
        for r in regions.iter().filter(|r| r.committed) {
            let kind = kind_of(r);
            if kind == WRITE_COMBINED || kind == BIG_PRIVATE {
                per_allocation.entry(r.allocation).or_insert((kind, 0)).1 += r.bytes as u64;
            }
        }
        let mut by_size: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
        for (base, &(kind, bytes)) in &per_allocation {
            let whole = allocation_bytes.get(base).copied().unwrap_or(0);
            let group = by_size.entry((kind, whole)).or_default();
            group.0 += 1;
            group.1 += bytes;
        }
        let mut groups: Vec<((usize, usize), (u64, u64))> = by_size.into_iter().collect();
        groups.sort_by_key(|&(_, (_, bytes))| std::cmp::Reverse(bytes));
        let heaviest: Vec<String> = groups
            .iter()
            .take(20)
            .map(|&((kind, whole), (n, bytes))| {
                let marked = if kind == WRITE_COMBINED {
                    " write-combined"
                } else {
                    ""
                };
                format!(
                    "{n} of {:.2} MB{marked}: {} MB",
                    super::mib(whole as u64),
                    bytes >> 20
                )
            })
            .collect();
        tracing::debug!(
            "memory map, the other private allocations by size, the {} heaviest of {} groups (committed): {}",
            heaviest.len(),
            groups.len(),
            heaviest.join("; ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    /// Addresses the fake allocators hand out; never dereferenced. Each
    /// test has its own so they can run side by side.
    const MOVED_FROM: usize = 0x7100_0000_0000;
    const MOVED_TO: usize = 0x7200_0000_0000;
    const SPACER: usize = 0x7300_0000_0000;

    const FAIL_AT: usize = 0x7600_0000_0000;

    /// Empties, on drop, every big-block entry at the given addresses.
    struct ClearOnDrop(&'static [usize]);

    impl Drop for ClearOnDrop {
        fn drop(&mut self) {
            for (addr, size) in LARGE_ADDRS.iter().zip(&LARGE_SIZES) {
                if self.0.contains(&addr.load(Ordering::Relaxed)) {
                    size.store(0, Ordering::Relaxed);
                    addr.store(0, Ordering::Relaxed);
                }
            }
        }
    }

    struct FixedPtrAlloc(usize);
    unsafe impl GlobalAlloc for FixedPtrAlloc {
        unsafe fn alloc(&self, _asked: Layout) -> *mut u8 {
            std::ptr::without_provenance_mut(self.0)
        }
        unsafe fn dealloc(&self, _p: *mut u8, _l: Layout) {}
    }

    struct FailingRealloc(usize);
    unsafe impl GlobalAlloc for FailingRealloc {
        unsafe fn alloc(&self, _asked: Layout) -> *mut u8 {
            std::ptr::without_provenance_mut(self.0)
        }
        unsafe fn dealloc(&self, _p: *mut u8, _l: Layout) {}
        unsafe fn realloc(&self, _block: *mut u8, _asked: Layout, _grown: usize) -> *mut u8 {
            std::ptr::null_mut()
        }
    }

    /// Moves every block to [`MOVED_TO`]; before returning, lets another
    /// allocation (as another thread's would) take the freed address with a
    /// 48 MiB block.
    struct MoveThenReuse;
    unsafe impl GlobalAlloc for MoveThenReuse {
        unsafe fn alloc(&self, _asked: Layout) -> *mut u8 {
            unreachable!()
        }
        unsafe fn dealloc(&self, _block: *mut u8, _asked: Layout) {}
        unsafe fn realloc(&self, _block: *mut u8, _asked: Layout, _grown: usize) -> *mut u8 {
            let reuse = Layout::from_size_align(48 * MIB, 8).unwrap();
            // SAFETY: the address is made up and never read or written.
            unsafe { TrackedAlloc(FixedPtrAlloc(MOVED_FROM)).alloc(reuse) };
            MOVED_TO as *mut u8
        }
    }

    fn sizes_at(addr: usize) -> Vec<u64> {
        LARGE_ADDRS
            .iter()
            .zip(&LARGE_SIZES)
            .filter(|(a, _)| a.load(Ordering::Relaxed) == addr)
            .map(|(_, s)| s.load(Ordering::Relaxed))
            .collect()
    }

    /// A failed realloc leaves the block, and its entry, where it was; the
    /// release then removes it, and nothing is recorded anywhere new.
    #[test]
    fn large_block_tracking_survives_failed_realloc_and_dealloc() {
        let _clear = ClearOnDrop(&[FAIL_AT, FAIL_AT + 0x1000]);
        let layout = Layout::from_size_align(64 << 20, 8).unwrap();
        let tracked = TrackedAlloc(FailingRealloc(FAIL_AT));
        // SAFETY: the fake allocator never dereferences its address.
        unsafe {
            let p = tracked.alloc(layout);
            assert_eq!(p as usize, FAIL_AT);
            assert_eq!(sizes_at(FAIL_AT), [(64 * MIB) as u64]);
            let moved = tracked.realloc(p, layout, 128 << 20);
            assert!(moved.is_null());
            assert_eq!(sizes_at(FAIL_AT), [(64 * MIB) as u64]);
            tracked.dealloc(p, layout);
            assert!(sizes_at(FAIL_AT).is_empty());
        }

        let fixed = TrackedAlloc(FixedPtrAlloc(FAIL_AT + 0x1000));
        // SAFETY: as above.
        unsafe {
            let p2 = fixed.alloc(layout);
            fixed.dealloc(p2, layout);
        }
        assert!(sizes_at(FAIL_AT + 0x1000).is_empty());
    }

    /// A realloc that moves a big block keeps the entry of a block another
    /// allocation made at the old address meanwhile, wherever in the table
    /// that entry lands.
    #[test]
    fn moved_block_keeps_the_entry_of_a_reused_address() {
        let _clear = ClearOnDrop(&[MOVED_FROM, MOVED_TO, SPACER]);
        let spacer = Layout::from_size_align(32 * MIB, 8).unwrap();
        let original = Layout::from_size_align(64 * MIB, 8).unwrap();
        // SAFETY: the addresses are made up and never read or written.
        unsafe {
            // A free slot ahead of the moved block's, for the reuse to take.
            TrackedAlloc(FixedPtrAlloc(SPACER)).alloc(spacer);
            let at = TrackedAlloc(FixedPtrAlloc(MOVED_FROM)).alloc(original);
            TrackedAlloc(FixedPtrAlloc(SPACER)).dealloc(SPACER as *mut u8, spacer);
            TrackedAlloc(MoveThenReuse).realloc(at, original, 128 * MIB);
        }
        assert_eq!(sizes_at(MOVED_TO), [(128 * MIB) as u64]);
        assert_eq!(sizes_at(MOVED_FROM), [(48 * MIB) as u64]);
    }

    /// The numbers of a line, in order (hex addresses and words dropped).
    fn numbers(text: &str) -> Vec<String> {
        text.split(|c: char| !(c.is_ascii_digit() || c == '.'))
            .filter(|t| !t.is_empty() && t.chars().any(|c| c.is_ascii_digit()))
            .map(|t| t.trim_end_matches('.').to_owned())
            .collect()
    }

    /// The "what holds it" line prints every field the report had, in the
    /// report's order: lists alive, scratch chunks and MIB, spare chunks and
    /// MIB, taken from spare, other upload buffers and MIB, window bytes
    /// copied, the three window holders (count, MIB), the heap views shown
    /// elsewhere, distinct views (count, free, MIB), our own allocations in
    /// all and by class.
    #[test]
    fn holders_line_keeps_every_field_in_order() {
        let lists = [3, 40, 80 << 20, 7, 14 << 20, 21, 5, 10 << 20];
        let windows = [300 << 20, 11, 22 << 20, 33, 44 << 20, 55, 66 << 20];
        let views = [900, 12, 3 << 20, 0, 0, 0, 0, 0];
        let own = [1 << 20, 2 << 20, 3 << 20, 4 << 20, 100, 200, 300, 400];
        let text = holders_text(&lists, &windows, 17, &views, &own);
        // "4 KiB", "64 KiB" and "1 MiB" are the class names between the
        // fields: the expected list holds them where they fall.
        let expected: Vec<&str> = vec![
            "3", "40", "80", "7", "14", "21", "5", "10", "300", "11", "22", "33", "44", "55", "66",
            "17", "900", "12", "3", "10", "1000", "4", "1", "100", "64", "2", "200", "1", "3",
            "300", "4", "400",
        ];
        assert_eq!(numbers(&text), expected, "{text}");
        assert!(text.starts_with("memory, what holds it: "));
    }

    /// All zero: the line still prints, every value as 0.
    #[test]
    fn holders_line_with_nothing_alive() {
        let text = holders_text(&[0; 8], &[0; 7], 0, &[0; 8], &[0; 8]);
        let got = numbers(&text);
        let non_class: Vec<&String> = got
            .iter()
            .filter(|n| !matches!(n.as_str(), "4" | "64" | "1"))
            .collect();
        assert!(non_class.iter().all(|n| n.as_str() == "0"), "{text}");
        assert_eq!(non_class.len(), 29, "{text}");
    }

    /// Timed commands are summed by where their bound memory lives, as the
    /// report had it: a host copy in the PC's memory or not, anything read
    /// on every access in the PC's memory or not, and each place word.
    #[test]
    fn timed_commands_count_by_place() {
        let before = tables().lock().unwrap().by_place;
        command_took("dispatch 8x8x1 [compute 0123] | t0 {mem pcw,dir-card}", 1.5);
        command_took("draw 3 [vertex aa, pixel bb] | {mem card,strides-pc}", 0.25);
        command_took("copy 64 bytes", 2.0);
        let after = tables().lock().unwrap().by_place;
        let delta: Vec<(u64, u64)> = after
            .iter()
            .zip(&before)
            .map(|(a, b)| (a.0 - b.0, a.1 - b.1))
            .collect();
        // pcw: host copy in the PC's memory; card+strides-pc: not, but reads
        // the strides there on every access; the copy names no places.
        assert_eq!(delta[0], (1, 1500));
        assert_eq!(delta[1], (1, 250));
        assert_eq!(delta[2], (2, 1750));
        assert_eq!(delta[3], (0, 0));
        let word = |w: &str| delta[4 + PLACE_WORDS.iter().position(|p| *p == w).unwrap()];
        assert_eq!(word("pcw"), (1, 1500));
        assert_eq!(word("dir-card"), (1, 1500));
        assert_eq!(word("card"), (1, 250));
        assert_eq!(word("strides-pc"), (1, 250));
        assert_eq!(word("pcb"), (0, 0));
        assert_eq!(word("up"), (0, 0));
    }

    #[test]
    fn command_keys_take_the_pipeline_or_two_words() {
        assert_eq!(
            extract_cmd_key("dispatch 8x8x1 [compute 01] | x"),
            "dispatch [compute 01]"
        );
        assert_eq!(extract_cmd_key("copy 64 bytes | y"), "copy 64");
        assert_eq!(extract_cmd_key("draw ] odd ["), "draw ]");
    }

    #[test]
    fn large_block_list_is_largest_first() {
        const A: usize = 0x7700_0000_0000;
        const B: usize = 0x7800_0000_0000;
        let _clear = ClearOnDrop(&[A, B]);
        let small = Layout::from_size_align(40 * MIB, 8).unwrap();
        let big = Layout::from_size_align(96 * MIB + MIB / 2, 8).unwrap();
        // SAFETY: the addresses are made up and never read or written.
        unsafe {
            TrackedAlloc(FixedPtrAlloc(A)).alloc(small);
            TrackedAlloc(FixedPtrAlloc(B)).alloc(big);
        }
        let listed = large_block_list();
        let a = listed.find("40.00").expect(&listed);
        let b = listed.find("96.50").expect(&listed);
        assert!(b < a, "{listed}");
    }
}
