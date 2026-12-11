//! Diagnostics: the pass recorder (`PEGASUS_RECORD=<hash>[,...]`, built
//! with `feature = "diagnostics"` only).
//!
//! For each execution of a watched program the recorder keeps what it reads
//! and writes: copies of its textures taken on the card just before and
//! just after it, its constant views as the title held them when they were
//! bound and when the list was submitted and as the card reads them, and
//! its place among the run's submissions. The title's clears are recorded
//! as lines among the executions ([`clear`]).
//!
//! Records are kept in one of two ways:
//! - The ring, always: copies go into one buffer on the card and the
//!   records of the last frames stay in memory; nothing is read back until
//!   a trigger fires (a flash in the shown picture, with
//!   `PEGASUS_RECORD_FLASH=1`). The ring is then read back and saved in a
//!   folder named after the frame and the save's number.
//! - Continuous recording, switched with F8: copies go into read-back chunks
//!   of a pool, and a writer thread saves each chunk once the card has run
//!   its lists, into `record-toggle-<first frame>/`.
//!
//! A texture copy holds the texture's placed footprint, row by row, as a
//! `PRB1` file does after its header. Continuous recording writes a chunk as
//! one `pack-<n>.bin` and a frame's constants as one `f<n>-consts.bin`, and
//! `packs.txt` says where each named copy lies in them. A copy never leaves
//! a texture in another layout for the title: it moves the texture from the
//! layout the list's last use needs to the copy source's and back.

mod device;
mod flash;
mod index;
mod records;
mod save;
mod settings;
mod space;
mod tally;
#[cfg(test)]
mod tests;
mod writer;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::View;
use crate::host::HostList;
use crate::pipeline::host::HostPipeline;

pub(crate) use flash::{rows, rows_sent};

use records::{Exec, Fate, Frames};
use settings::Settings;
use space::Space;
use tally::{Report, Tallies, Tally};

/// The settings, read at the first use.
fn settings() -> Option<&'static Settings> {
    static READ: OnceLock<Option<Settings>> = OnceLock::new();
    READ.get_or_init(|| Settings::read(|name| pegasus_core::env::var(name).ok()))
        .as_ref()
}

/// Whether the recorder is on (`PEGASUS_RECORD` names a program).
pub fn is_recording() -> bool {
    settings().is_some()
}

static TALLY: Tallies = Tallies::new();
/// Set while F8's continuous recording runs.
static CONTINUOUS: AtomicBool = AtomicBool::new(false);
/// F8 was pressed: the next present starts or stops continuous recording.
static F8_PRESSED: AtomicBool = AtomicBool::new(false);
/// The frames of records.
static FRAMES: Mutex<Frames> = Mutex::new(Frames::new());
/// Executions recorded on lists not sent yet, by list id.
static UNSENT: Mutex<Option<HashMap<u64, Vec<Exec>>>> = Mutex::new(None);
/// The next execution's id.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
/// Per watched entry: the frame counted, and its executions so far.
static FULL_SO_FAR: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
/// The submission whose lists are being stepped, and how many so far.
static SUBMISSION_LISTS: Mutex<(u64, u32)> = Mutex::new((0, 0));
/// `crate::host::started_through` when the title's present began (the host's own
/// work for it comes after).
static TITLE_PRESENT: AtomicU64 = AtomicU64::new(0);
/// The ring, the pool and the per-frame caps.
static SPACE: Mutex<Option<Space<ID3D12Resource>>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn with_space<R>(work: impl FnOnce(&mut Space<ID3D12Resource>) -> R) -> R {
    let mut held = lock(&SPACE);
    work(held.get_or_insert_with(|| Space::new(crate::queue::presented)))
}

/// A view a table of the bound pipeline names: the stage, the root
/// parameter, the entry in the table and the title's view.
pub(crate) struct TableView {
    pub(crate) stage: &'static str,
    pub(crate) root_param: u8,
    pub(crate) table_index: u32,
    pub(crate) title_view: View,
}

/// Handed from [`before_run`] to [`after`]: which execution, and the textures
/// it writes.
pub(crate) struct Ticket {
    list_id: u64,
    exec_id: u64,
    recorded_at: u64,
    writes: Vec<device::Seen>,
}

/// `stage:hash` of each stage of `program`, joined by commas.
fn program_name(program: &HostPipeline) -> String {
    let named: Vec<String> = program
        .stages
        .iter()
        .map(|stage| format!("{}:{}", stage.shader.stage, stage.shader.hash))
        .collect();
    named.join(",")
}

/// Keeps `exec` with its list's executions until the list is submitted.
fn park(mut exec: Exec) {
    let mut unsent = lock(&UNSENT);
    let by_list = unsent.get_or_insert_with(HashMap::new);
    let on_list = by_list.entry(exec.list_id).or_insert_with(Vec::new);
    exec.nth = on_list.len() as u32;
    on_list.push(exec);
}

/// Before an execution of `program` on `recording` (`describe` gives the command
/// as recorded) with the views its tables name (`gather`), its render
/// targets and its depth target (and whether it writes it): records what
/// the execution reads. [`after`] records what it wrote.
pub(crate) fn before_run(
    recording: &HostList,
    program: &HostPipeline,
    describe: impl FnOnce() -> String,
    gather: impl FnOnce() -> Vec<TableView>,
    colour_targets: &[usize],
    depth_target: Option<(usize, bool)>,
) -> Option<Ticket> {
    let s = settings()?;
    let (entry, want_textures) = s.watching(program)?;
    TALLY.bump(Tally::Watched);
    let recorded_at = crate::queue::presented() + 1;
    let full = records::in_full(
        &mut lock(&FULL_SO_FAR),
        s.programs.len(),
        entry,
        recorded_at,
        s.full_per_frame,
    );
    let id = NEXT_ID.fetch_add(1, Relaxed);
    let name = program_name(program);
    let continuous = CONTINUOUS.load(Relaxed);
    let mut exec = Exec::new(id, name, describe(), recording.id(), recorded_at);
    exec.continuous = continuous;
    exec.whole = full;
    let mut writes = Vec::new();
    if full {
        TALLY.bump(Tally::Full);
        let bound = gather();
        writes = device::reads(
            recording,
            s,
            &mut exec,
            &bound,
            want_textures,
            colour_targets,
            depth_target,
        );
    } else {
        TALLY.bump(Tally::Counted);
    }
    let handed = Ticket {
        list_id: exec.list_id,
        exec_id: id,
        recorded_at,
        writes,
    };
    park(exec);
    Some(handed)
}

/// The title's clear of `cleared` on `own` (`describe` gives its value and
/// rectangles): a line among the list's executions, with no copy and no
/// constants. A texture a watched execution reads may have been written by
/// none of them; a clear between them is the write the copies cannot show.
pub(crate) fn clear(own: &HostList, cleared: usize, describe: impl FnOnce() -> String) {
    if settings().is_none() {
        return;
    }
    let id = NEXT_ID.fetch_add(1, Relaxed);
    let recorded_at = crate::queue::presented() + 1;
    let name = format!("clear:{cleared:#x}");
    let mut exec = Exec::new(id, name, describe(), own.id(), recorded_at);
    exec.continuous = CONTINUOUS.load(Relaxed);
    park(exec);
}

/// After the execution [`before_run`] gave `handed` for: copies of what it
/// wrote, added to its record.
pub(crate) fn after(own: &HostList, handed: Option<Ticket>) {
    let Some(handed) = handed else {
        return;
    };
    let Some(s) = settings() else {
        return;
    };
    if handed.writes.is_empty() {
        return;
    }
    let made = device::writes(own, s, &handed.writes, handed.exec_id, handed.recorded_at);
    let mut unsent = lock(&UNSENT);
    let on_list = unsent
        .as_mut()
        .and_then(|by_list| by_list.get_mut(&handed.list_id));
    let mut newest_first = on_list.into_iter().flat_map(|execs| execs.iter_mut().rev());
    if let Some(exec) = newest_first.find(|e| e.id == handed.exec_id) {
        exec.textures.extend(made);
    }
}

/// The executions recorded on list `id`, taken at its submission.
fn take_unsent(id: u64) -> Option<Vec<Exec>> {
    let mut unsent = lock(&UNSENT);
    unsent.as_mut()?.remove(&id)
}

/// At the submission of `stepped` (its steps, `crate::host`): its recorded
/// executions learn their submission and frame, and their constants'
/// bytes as the title holds them now.
pub(crate) fn submitted(stepped: &HostList) {
    if !is_recording() {
        return;
    }
    let sent_as = crate::host::started_through();
    let place_in_it = records::in_submission(&mut lock(&SUBMISSION_LISTS), sent_as);
    let Some(mut taken) = take_unsent(stepped.id()) else {
        return;
    };
    let frame = crate::queue::presented() + 1;
    let session_dir = writer::session_folder();
    for run in &mut taken {
        (run.sent_as, run.list_no, run.frame) = (sent_as, place_in_it, frame);
        for c in &mut run.constants {
            let mut now = vec![0u8; c.kept as usize];
            c.at_submit = crate::host::read_title(c.address as *const u8, &mut now).then_some(now);
        }
        // Recorded for continuous recording that has ended: the ring's.
        run.continuous = run.continuous && session_dir.is_some();
    }
    if let Some(dir) = &session_dir {
        with_space(|sp| {
            for run in &taken {
                let copied = run.textures.iter().filter_map(|t| match t.fate {
                    Fate::Copied(spot) => Some(spot),
                    _ => None,
                });
                let cards = run.constants.iter().filter_map(|c| c.card.ok());
                for spot in copied.chain(cards) {
                    sp.submitted(spot, sent_as, |tail| dir.join(format!("f{frame}-{tail}")));
                }
            }
        });
    }
    lock(&FRAMES).file(taken, frame, sent_as);
}

/// The title's frame heaps flipped (`crate::heapfeed`).
pub(crate) fn note_flip() {
    if !is_recording() {
        return;
    }
    let sent_as = crate::host::started_through();
    let frame = crate::queue::presented() + 1;
    let mut book = lock(&FRAMES);
    let side = book.side(CONTINUOUS.load(Relaxed));
    records::frame_slot(side, frame).flips.push(sent_as);
}

/// The title's present starts; nothing of it has been sent.
pub(crate) fn present_begins() {
    if is_recording() {
        TITLE_PRESENT.store(crate::host::started_through(), Relaxed);
    }
}

/// The recorder's key (F8, from `pegasus_hle`'s input): starts or stops
/// continuous recording at the next present.
pub fn on_key() {
    F8_PRESSED.store(true, Relaxed);
}

/// Once the title's present of `shown` and the host's have been sent: the
/// frame's ordinals, executions on lists never submitted given up, the
/// key, the flash detector, and continuous recording's frames.
pub(crate) fn presented(shown: u64) {
    let Some(s) = settings() else {
        return;
    };
    let after_host = crate::host::started_through();
    let continuous = CONTINUOUS.load(Relaxed);
    let title_at = TITLE_PRESENT.load(Relaxed);
    lock(&FRAMES).presented(continuous, shown, title_at, after_host);
    let given_up = match lock(&UNSENT).as_mut() {
        Some(by_list) => records::give_up(by_list, shown),
        None => 0,
    };
    TALLY.add(Tally::NeverSubmitted, given_up);
    if F8_PRESSED.swap(false, Relaxed) {
        match CONTINUOUS.load(Relaxed) {
            true => writer::toggle_off(shown, "F8"),
            false => writer::toggle_on(s, shown),
        }
    }
    if s.flash
        && let Some((flashed, blocks, score)) = flash::poll()
    {
        TALLY.flashes.fetch_add(1, Relaxed);
        let why = format!(
            "a flash in frame {flashed} ({blocks} blocks, score {score:.3}), found at the present of frame {shown}"
        );
        save::trigger(&s.programs, shown, why, flashed);
    }
    if CONTINUOUS.load(Relaxed) {
        writer::close_session_frames(shown);
        if TALLY.session_written.load(Relaxed) > s.session_cap {
            writer::toggle_off(
                shown,
                "the session's bytes on disk reached PEGASUS_RECORD_TOGGLE_GB",
            );
        }
    }
}

/// The report's line, per frame over `frames` frames; the counters start
/// again.
pub(crate) fn line(frames: f64) {
    let Some(s) = settings() else {
        return;
    };
    let per_kind = TALLY.take();
    let waiting = with_space(|sp| sp.waiting());
    let report = Report {
        per_kind,
        frames,
        best: TALLY.take_best(),
        triggers: [&TALLY.flashes, &TALLY.unsaved, &TALLY.saves].map(|t| t.load(Relaxed)),
        continuous: CONTINUOUS.load(Relaxed),
        backlog: TALLY.queued.load(Relaxed) + waiting,
        ring_mib: s.ring >> 20,
    };
    tracing::debug!("{report}");
}
