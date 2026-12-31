//! What is said when the host device is lost.
//!
//! A device the driver removes "internally" names no command, and the pass
//! that notices first names only the view it was at: in three such losses,
//! in three runs, each came within 5 ms of a pipeline creation that no line
//! of the log tied to them. So the layer keeps a short trail of what it did
//! to the host's objects, and what the submitting thread is doing, and says
//! both once at the loss ([`log_removal_context`]).
//!
//! With device-removed data on (`PEGASUS_D3D12_DRED`) the runtime also
//! keeps each list's commands by kind and how far the card came in them;
//! [`removal_data`] reads that, and the faulting address with the objects
//! it lies in.

use std::collections::VecDeque;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError, TryLockError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_AUTO_BREADCRUMB_NODE, D3D12_AUTO_BREADCRUMB_OP, D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER,
    D3D12_AUTO_BREADCRUMB_OP_SETMARKER, D3D12_DRED_ALLOCATION_NODE1, ID3D12Device,
    ID3D12DeviceRemovedExtendedData1,
};
use windows::core::Interface;

use super::{FINISHED, HostList, LINE, RETIREMENTS, STARTED, flights_of, say_flights};

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static ORIGIN: OnceLock<std::time::Instant> = OnceLock::new();
    let origin = ORIGIN.get_or_init(std::time::Instant::now);
    origin.elapsed().as_micros() as u64
}

/// The calling thread's system id, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: asks only for the calling thread's id.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// One thing the layer did to the host's objects: when ([`now_us`]), on
/// which thread, and what.
struct TrailStep {
    at_us: u64,
    thread: u32,
    deed: String,
}

/// How many steps the trail holds; the oldest goes first.
const TRAIL_LENGTH: usize = 96;

/// The trail: sweeps that let host copies go, pipeline creations, trims.
static STEPS: Mutex<VecDeque<TrailStep>> = Mutex::new(VecDeque::new());

/// Adds a step to the trail. `what` is asked before the trail is locked,
/// so it may take locks of its own.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    let step = TrailStep {
        at_us: now_us(),
        thread: thread_id(),
        deed: what(),
    };
    let mut steps = STEPS.lock().unwrap_or_else(|e| e.into_inner());
    if steps.len() >= TRAIL_LENGTH {
        steps.pop_front();
    }
    steps.push_back(step);
}

/// What the submitting thread is doing: a phase (0 between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
struct Submitter {
    phase: AtomicU64,
    lists: AtomicU64,
    since_us: AtomicU64,
}

static SUBMITTER: Submitter = Submitter {
    phase: AtomicU64::new(0),
    lists: AtomicU64::new(0),
    since_us: AtomicU64::new(0),
};

/// The submitting thread enters `phase` for a submission of `lists`. The
/// phase is written last, so a reader that sees it new sees the rest new.
pub(super) fn note_submit_phase(phase: u64, lists: usize) {
    SUBMITTER.lists.store(lists as u64, Ordering::Relaxed);
    SUBMITTER.since_us.store(now_us(), Ordering::Relaxed);
    SUBMITTER.phase.store(phase, Ordering::Relaxed);
}

/// The phases in words, by number; any number past the last reads as the
/// last.
const PHASE_WORDS: [&str; 4] = [
    "between submissions",
    "preparing a submission",
    "waiting for the card to run a submission",
    "copying back what a submission wrote",
];

fn phase_words(phase: u64) -> &'static str {
    PHASE_WORDS[phase.min(PHASE_WORDS.len() as u64 - 1) as usize]
}

fn ms_since(now_us: u64, then_us: u64) -> f64 {
    now_us.saturating_sub(then_us) as f64 / 1000.0
}

/// What the submitting thread is doing now and for how long (for the stall
/// watcher's report, `crate::stall::say`).
pub(crate) fn submit_phase_now() -> String {
    let words = phase_words(SUBMITTER.phase.load(Ordering::Relaxed));
    let lists = SUBMITTER.lists.load(Ordering::Relaxed);
    let since = SUBMITTER.since_us.load(Ordering::Relaxed);
    format!(
        "the submitting thread is {words} (of {lists} lists) for {:.1} ms",
        ms_since(now_us(), since)
    )
}

/// What was going on when the host device went: the submitting thread and
/// whether anything of ours was on the card, the pipeline creations under
/// way, the objects let go, and the trail, newest last.
pub(crate) fn removal_context() -> String {
    let now = now_us();
    let phase = SUBMITTER.phase.load(Ordering::Relaxed);
    let started = STARTED.load(Ordering::Relaxed);
    // Submissions sent ahead (`late`) run on the card whatever phase the
    // submitting thread is in; while it waits for one, that says enough.
    let unfinished = started.saturating_sub(FINISHED.load(Ordering::Relaxed));
    let on_card = if phase == 2 {
        String::new()
    } else if unfinished == 0 {
        " (nothing of ours was running on the card)".to_owned()
    } else {
        format!(" ({unfinished} submissions started and not finished)")
    };
    let lists = SUBMITTER.lists.load(Ordering::Relaxed);
    let in_phase_ms = ms_since(now, SUBMITTER.since_us.load(Ordering::Relaxed));
    let pipelines_running = crate::pipeline::removal_note();
    let mut out = String::new();
    let _ = write!(
        out,
        "the submitting thread was {}{on_card}, of {lists} lists, for {in_phase_ms:.1} ms; {pipelines_running}",
        phase_words(phase),
    );
    let _ = write!(
        out,
        "; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let steps = STEPS.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(out, "; the last {} things done, newest last:", steps.len());
    for step in steps.iter() {
        let _ = write!(
            out,
            "\n  {:.1} ms before, thread {}: {}",
            ms_since(now, step.at_us),
            step.thread,
            step.deed
        );
    }
    out
}

/// Says [`removal_context`] in the log, once, whoever finds the host device
/// removed first; then the flights still in the line with their lists'
/// pipelines (the relay says those it took out to land where it finds the
/// removal, `Host::relay_land`). If another thread holds the line its
/// flights are left unsaid rather than waited for.
pub(crate) fn log_removal_context() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    crate::sentinel::flush_crash_blackbox("D3D12 device removal");
    let _ = crate::hyperion_pieces::flush_recorded_pieces();
    pegasus_core::inquisitor::flush_reports();
    pegasus_core::inquisitor::shutdown();
    let context = removal_context();
    tracing::error!("device removal: {context}");
    let queued = match LINE.try_lock() {
        Ok(line_now) => line_now,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => {
            tracing::error!(
                "device removal: another thread held the line of flights sent ahead; its flights are not said"
            );
            return;
        }
    };
    let pending = flights_of(&queued);
    if pending.is_empty() {
        return;
    }
    say_flights(&pending, "in the line at the removal", 0, true);
}

/// Whether device-removed data is on (`PEGASUS_D3D12_DRED`, any build).
/// The runtime then keeps each list's commands by kind and how far the card
/// came, and names what a faulting address lies in. A diagnostics build
/// marks every command for it (`HostList::note_op`); other builds mark the
/// program of each of the title's draws and dispatches
/// (`HostList::note_program`), so either report names the programs the card
/// stood in.
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| pegasus_core::env::var_os("PEGASUS_D3D12_DRED").is_some())
}

/// The runtime's breadcrumb nodes from `head` on.
///
/// # Safety
/// `head` and every `pNext` after it are null or point at nodes that live
/// as long as `'a`.
unsafe fn crumb_nodes<'a>(
    head: *const D3D12_AUTO_BREADCRUMB_NODE,
) -> impl Iterator<Item = &'a D3D12_AUTO_BREADCRUMB_NODE> {
    // SAFETY: as the caller promises.
    std::iter::successors(unsafe { head.as_ref() }, |node| unsafe {
        node.pNext.as_ref()
    })
}

/// The breadcrumbs a node's list reached: how many of its commands the
/// card finished, of how many.
fn crumbs_done(node: &D3D12_AUTO_BREADCRUMB_NODE) -> (u32, u32) {
    // SAFETY: the runtime's pointer, null or valid with the node.
    let done = unsafe { node.pLastBreadcrumbValue.as_ref() }
        .copied()
        .unwrap_or(0);
    (done, node.BreadcrumbCount)
}

/// Which of `runs` a node's list is.
fn run_of<'r>(
    node: &D3D12_AUTO_BREADCRUMB_NODE,
    runs: &[&'r HostList],
) -> Option<(usize, &'r HostList)> {
    let raw = node.pCommandList.as_ref().map(|list| list.as_raw())?;
    runs.iter()
        .enumerate()
        .find(|(_, run)| run.list.as_raw() == raw)
        .map(|(i, run)| (i, *run))
}

/// How many allocations are named per kind.
const ALLOCATIONS_SHOWN: usize = 8;

/// The names of up to [`ALLOCATIONS_SHOWN`] allocations from `head` on.
///
/// # Safety
/// As for [`crumb_nodes`], for allocation nodes and their names.
unsafe fn allocation_names(head: *const D3D12_DRED_ALLOCATION_NODE1) -> Vec<String> {
    // SAFETY: as the caller promises.
    let nodes = std::iter::successors(unsafe { head.as_ref() }, |node| unsafe {
        node.pNext.as_ref()
    });
    nodes
        .take(ALLOCATIONS_SHOWN)
        .map(|node| {
            let name = match node.ObjectNameW.is_null() {
                true => "unnamed".to_owned(),
                // SAFETY: a null-terminated name the runtime keeps.
                false => unsafe { node.ObjectNameW.to_string() }.unwrap_or_default(),
            };
            format!("{name} (type {})", node.AllocationType.0)
        })
        .collect()
}

/// With `PEGASUS_D3D12_DRED`: the faulting address and the allocations it
/// lies in (by the names we give them) or the title memory copy just below
/// it; for each list that did not finish, the command it stopped at and what
/// the draws and dispatches in flight there run (the whole command in a
/// diagnostics build, the program in one without; or, for a list that never
/// started, the pipelines it binds).
pub(super) fn removal_data(device: &ID3D12Device, runs: &[&HostList]) -> String {
    let Ok(dred) = device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
        // vkd3d-proton has the settings only, as stubs, and no data.
        return match dred_on() {
            true => "; no device-removed data from this D3D12".to_owned(),
            false => String::new(),
        };
    };
    let mut out = String::new();
    // SAFETY: the runtime's outputs stay valid while the device lives; the
    // node lists are walked as linked, histories by their counts.
    let fault = unsafe { dred.GetPageFaultAllocationOutput1() }
        .ok()
        .map(|output| {
            (
                output.PageFaultVA,
                output.pHeadExistingAllocationNode,
                output.pHeadRecentFreedAllocationNode,
            )
        });
    let fault_va = match fault {
        Some((va, existing, freed)) if va != 0 => {
            let _ = write!(out, "; page fault at {va:#x}");
            for (kind, head) in [("inside", existing), ("inside freed", freed)] {
                // SAFETY: as above.
                let names = unsafe { allocation_names(head) };
                if !names.is_empty() {
                    let _ = write!(out, "; {kind} {names:?}");
                }
            }
            out.push_str(&crate::shadow::near(va));
            out.push_str(&crate::descriptor::host::near_heaps(va));
            Some(va)
        }
        _ => None,
    };
    // The plain output: the extended one, with the marker texts, came back
    // without the stopped lists on this host.
    // SAFETY: as above.
    let crumbs = match unsafe { dred.GetAutoBreadcrumbsOutput() } {
        Ok(crumbs) => crumbs,
        Err(e) => {
            let _ = write!(out, "; no breadcrumbs ({e})");
            return out;
        }
    };
    let head = crumbs.pHeadAutoBreadcrumbNode;
    // Every list's progress, in the runtime's order.
    // SAFETY: as above.
    let progress: Vec<String> = unsafe { crumb_nodes(head) }
        .map(|node| {
            let (done, count) = crumbs_done(node);
            format!("{done}/{count} {:?}", run_of(node, runs).map(|(i, _)| i))
        })
        .collect();
    let _ = write!(out, "; breadcrumbs (done/count, list) {progress:?}");
    // SAFETY: as above.
    for node in unsafe { crumb_nodes(head) } {
        let (done, count) = crumbs_done(node);
        if done >= count || node.pCommandHistory.is_null() {
            continue;
        }
        // SAFETY: the history holds `count` commands.
        let history = unsafe { std::slice::from_raw_parts(node.pCommandHistory, count as usize) };
        let _ = write!(
            out,
            "; a list stopped at command {done} of {count} (op {})",
            history[done as usize].0
        );
        let run = run_of(node, runs).map(|(_, run)| run);
        // Read whether or not the list started, as the notes lock always was.
        let markers = run
            .map(|run| marker_texts(run, history, fault_va))
            .unwrap_or_default();
        if done > 0 {
            out.push_str(&in_flight(history, &markers, done as usize));
        } else if let Some(run) = run {
            let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            let _ = write!(out, ", its pipelines {pipelines:?}");
        }
    }
    out
}

/// The texts of a list's markers by the place of their marker command in
/// `history` (the k-th marker command set the k-th note), each with where
/// the fault lies against the range its command reads.
fn marker_texts(
    run: &HostList,
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    fault_va: Option<u64>,
) -> Vec<(u32, String)> {
    let noted = run.notes.lock().unwrap_or_else(PoisonError::into_inner);
    let marker_places = history
        .iter()
        .enumerate()
        .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
        .map(|(at, _)| at);
    marker_places
        .zip(noted.iter())
        .map(|(at, (text, range))| {
            let place = match (fault_va, range) {
                (Some(va), Some(range)) => fault_in(va, *range),
                _ => String::new(),
            };
            (at as u32, format!("{text}{place}"))
        })
        .collect()
}

/// For adapters without device-removed data (the software one): the last
/// six commands each list of the failed submission noted (with
/// `PEGASUS_D3D12_DRED`).
pub(super) fn last_notes(runs: &[&HostList]) -> String {
    let mut out = String::new();
    let total = runs.len();
    for (i, run) in runs.iter().enumerate() {
        let noted = run.notes.lock().unwrap_or_else(PoisonError::into_inner);
        let tail = &noted[noted.len().saturating_sub(6)..];
        for (text, _) in tail {
            let _ = write!(out, "; list {i} of {total}, of its {}: {text}", noted.len());
        }
    }
    out
}

/// Where the faulting address `va` lies against `(start, bytes)`, the range
/// a command reads.
pub(super) fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va >= end {
        format!(" (fault {:#x} past its source's end)", va - end)
    } else if va >= start {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} below its source)", start - va)
    }
}

/// The commands that may have been running where a list stopped at command
/// `done`: those between the barriers around it (work between two barriers
/// overlaps on the card), by kind, each with what the marker just before it
/// says (`HostList::note_op`, `HostList::note_program`).
pub(super) fn in_flight(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    markers: &[(u32, String)],
    done: usize,
) -> String {
    let is_barrier =
        |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let first = history[..done]
        .iter()
        .rposition(is_barrier)
        .map_or(0, |b| b + 1);
    // The span holds the stopped command even when it is the barrier.
    let end = match history[done..].iter().position(is_barrier) {
        Some(ahead) => done + ahead.max(1),
        None => history.len(),
    };
    let mut out = format!(", commands {first}..{end} between its barriers:");
    // Shown from a little before the stop: the first twelve after the
    // barrier named draws long done when a list of 79 mesh draws stopped at
    // its 45th.
    let shown = (first.max(done.saturating_sub(4))..end)
        .filter(|&i| history[i] != D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
        .take(12);
    for i in shown {
        let marker = match i.checked_sub(1) {
            Some(before) if history[before] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER => markers
                .iter()
                .find(|(at, _)| *at as usize == before)
                .map(|(_, text)| text.as_str()),
            _ => None,
        };
        let _ = write!(
            out,
            "; command {i} (op {}): {}",
            history[i].0,
            marker.unwrap_or("no marker")
        );
    }
    out
}
