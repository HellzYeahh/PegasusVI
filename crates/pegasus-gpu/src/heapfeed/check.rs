//! The heap check of diagnostics builds (`PEGASUS_HEAP_CHECK=1`).
//!
//! The feed keeps a model in PC memory of every byte it sent up, the first
//! fill's included. Two comparisons use it:
//!
//! - At each flip ([`at_flip`]), title memory over the heap's range, the
//!   transient pool left out (pages of contexts still recording differ
//!   there for good reason), against the model. A difference is a CPU write
//!   no announcement carried; one in the card's own ranges is a CPU write
//!   where the design has the CPU write nothing.
//! - At each list's submission ([`ChasedReads`]), title memory against the model
//!   over the ranges the list's binds read, the transient pool included. A
//!   difference is bytes the list reads that had not gone up as they are:
//!   announced after the list, or written again after their announcement.
//!
//! A difference at a submission can be bytes the title wrote for the list's
//! frame and announced only later (the card is stale for that list), bytes
//! inside a wide view that no shader of the list reads, or bytes the title
//! already wrote for a later frame or for a list submitted late (a part a
//! queue held behind a wait). The submission alone cannot tell them apart,
//! so each differing range is logged with the list's host queue, whether it
//! was a released part, how many flips passed between recording its binds
//! and submitting it, the program whose bind asked, and where the differing
//! runs lie; and it is chased ([`Trail`]) to the announcements that cover
//! its runs afterwards: which one, whether before the list's flight landed
//! or by which flip, and whether it carried the bytes the list was sent
//! beside, or none within [`CHASE_FLIPS`] flips.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock, PoisonError, atomic::AtomicU64, atomic::Ordering::Relaxed};
use std::thread::LocalKey;

use super::differ::{FULL_PER_PART, OUTCOMES, RUN_GAP, Runs, Said, Stated, outcome, runs_of};
use super::feed::{FeedState, feed};
use super::few::outside;
use super::{FeedEvent, HeapRegion, TRANSIENT};
use crate::{askwhy::Ask, askwhy::Who, host::ClearKeepingRoom};

/// Each [`FeedEvent`] in words, for the check's lines, by its slot.
const EVENT_WORDS: [&str; super::EVENTS] = [
    "a cache write-back",
    "the frame heaps' flip",
    "a transient release",
    "a transient kick",
    "a retired transient page at an enqueue",
    "the material constants",
    "the record pool",
    "a view's instance lists",
    "a write of ours",
];

/// Set from the environment the first time the check is asked about.
static HEAP_CHECK: OnceLock<bool> = OnceLock::new();

fn env_asks_for_check() -> bool {
    pegasus_core::env::var_os("PEGASUS_HEAP_CHECK").is_some_and(|value| value == "1")
}

/// Whether the check runs: `PEGASUS_HEAP_CHECK=1`, read once.
pub(crate) fn checking_feed() -> bool {
    *HEAP_CHECK.get_or_init(env_asks_for_check)
}

/// The check's state, kept in the feed under its lock.
pub(crate) struct CheckState {
    /// The heap's named parts, for reporting differences by part.
    named_ranges: Vec<HeapRegion>,
    /// With the check on: the heap's bytes as sent up, from its start.
    pub(super) sent_bytes: Option<Vec<u8>>,
    /// Differing ranges of lists' reads, being chased.
    trail: Trail,
}

impl CheckState {
    pub(super) const fn new() -> CheckState {
        CheckState {
            named_ranges: Vec::new(),
            sent_bytes: None,
            trail: Trail::empty(),
        }
    }

    /// An announcement `kind` queued `[lo, hi)` of the heap that starts at
    /// `base`; its bytes are in the model now. Chased runs whose first
    /// byte it covers are answered by it.
    pub(super) fn announced(&mut self, lo: usize, hi: usize, kind: FeedEvent, base: usize) {
        if let Some(mirror) = self.sent_bytes.as_deref() {
            self.trail.announced(lo, hi, kind, mirror, base);
        }
    }
}

/// The hooks named the heap's parts (with the check on): taken when
/// anything but the names changed.
pub(super) fn name_parts(given: &[HeapRegion]) {
    let mut state = feed();
    let parts = &state.check.named_ranges;
    let unchanged = parts.len() == given.len()
        && parts
            .iter()
            .zip(given)
            .all(|(old, new)| (old.start, old.end) == (new.start, new.end));
    if !unchanged {
        state.check.named_ranges = given.to_vec();
    }
}

/// Frame-heap flips since the check began: the clock lists and
/// announcements are measured by. The title records frame k's lists
/// between the flip that begins k and the next, and declares frame k's
/// frame-heap bytes final at its write-back job (after the first flip) and
/// in the next flip's ranges.
static FLIP_CLOCK: AtomicU64 = AtomicU64::new(0);

fn clock() -> u64 {
    FLIP_CLOCK.load(Relaxed)
}

/// A flip with the check on: the flip comparison, the clock moved on, and
/// the chased ranges that are due settled, their lines logged once the
/// feed's lock is let go.
pub(super) fn at_flip() {
    compare_at_flip();
    let tick = FLIP_CLOCK.fetch_add(1, Relaxed) + 1;
    let settled_lines = feed().check.trail.settle(tick);
    settled_lines
        .iter()
        .for_each(|text| tracing::debug!("{text}"));
}

/// Totals since the last report: flips compared, differing bytes, the
/// 4 KiB pages they lay in, and of the bytes those in the card's own
/// ranges.
static FLIP_TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// What one flip comparison found.
struct FlipFindings {
    bytes: u64,
    pages: u64,
    in_own: u64,
    unread: u64,
    last_page: usize,
    /// Differing bytes per named part; the last slot is for bytes in none.
    by_part: Vec<u64>,
    /// The first differing bytes: address, the byte sent up, the byte now.
    first: Vec<(usize, u8, u8)>,
}

/// At a flip: title memory over the heap's range, the transient pool left
/// out, against the model, under the feed's lock so no announcement moves
/// either. One line when anything differs: the bytes, the pages they lie
/// in, those in the card's own ranges, and the first sixteen differing
/// bytes with what went up and what is there now.
fn compare_at_flip() {
    const CHUNK: usize = 1 << 20;
    let state = feed();
    let FeedState {
        fed,
        card_only,
        check,
        ..
    } = &*state;
    let (Some(fed), Some(mirror)) = (fed.as_ref(), check.sent_bytes.as_ref()) else {
        return;
    };
    let pool = (
        TRANSIENT[0].load(Relaxed) as usize,
        TRANSIENT[1].load(Relaxed) as usize,
    );
    // Until the transient pool is known its pages would be compared too.
    if pool.0 >= pool.1 {
        return;
    }
    let card_writes = |address: usize| {
        let after = card_only.partition_point(|&(_, end)| end <= address);
        card_only
            .get(after)
            .is_some_and(|&(begin, _)| begin <= address)
    };
    let mut found = FlipFindings {
        bytes: 0,
        pages: 0,
        in_own: 0,
        unread: 0,
        last_page: usize::MAX,
        by_part: vec![0; check.named_ranges.len() + 1],
        first: Vec::new(),
    };
    let mut window = vec![0u8; CHUNK];
    for (lo, hi) in outside(fed.start, fed.end, &[pool]).into_values() {
        for chunk_at in (lo..hi).step_by(CHUNK) {
            let n = (hi - chunk_at).min(CHUNK);
            let current = &mut window[..n];
            let read = crate::safecopy::copy_known(chunk_at as *const u8, current.as_mut_ptr(), n)
                || crate::host::read_title(chunk_at as *const u8, current);
            if !read {
                found.unread += n as u64;
                continue;
            }
            let sent_up = &mirror[chunk_at - fed.start..][..n];
            if *current == *sent_up {
                continue;
            }
            for (i, (&is, &went)) in current.iter().zip(sent_up).enumerate() {
                if is == went {
                    continue;
                }
                let address = chunk_at + i;
                found.bytes += 1;
                if address >> 12 != found.last_page {
                    found.last_page = address >> 12;
                    found.pages += 1;
                }
                found.in_own += u64::from(card_writes(address));
                let part = check
                    .named_ranges
                    .iter()
                    .position(|r| (r.start..r.end).contains(&address));
                found.by_part[part.unwrap_or(check.named_ranges.len())] += 1;
                if found.first.len() < 16 {
                    found.first.push((address, went, is));
                }
            }
        }
    }
    let mut by_part_text = String::new();
    for (i, &count) in found
        .by_part
        .iter()
        .enumerate()
        .filter(|entry| *entry.1 > 0)
    {
        if !by_part_text.is_empty() {
            by_part_text.push_str(", ");
        }
        let name = check
            .named_ranges
            .get(i)
            .map_or("elsewhere in the heap", |r| r.name);
        by_part_text.push_str(&format!("{name} {count}"));
    }
    drop(state);
    let FlipFindings {
        bytes,
        pages,
        in_own,
        unread,
        first,
        ..
    } = found;
    for (total, add) in FLIP_TOTALS.iter().zip([1, bytes, pages, in_own]) {
        total.fetch_add(add, Relaxed);
    }
    if bytes == 0 && unread == 0 {
        return;
    }
    let first_text = first
        .iter()
        .map(|(at, went, is)| format!("{at:#x} {went:02x}>{is:02x}"))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::debug!(
        "fed heap check at flip: {bytes} bytes now differ from the uploaded copy across {pages} 4 KiB \
         pages ({in_own} bytes inside card-only ranges); per part: {}; first mismatches as address \
         uploaded>current: {}; unreadable bytes: {unread}",
        by_part_text,
        first_text
    );
}

/// The program whose bind asked for a range: its stage, and the first 8
/// bytes of its hash, as other lines print programs.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program(&'static str, u64);

fn describe_program(who: Option<Program>) -> String {
    match who {
        Some(Program(stage_name, hash_head)) => format!("{} {:016x}", stage_name, hash_head),
        None => String::from("no program (a bind outside a stage's roots and tables)"),
    }
}

thread_local! {
    /// The program whose stage this thread is binding ([`Binding`]).
    static BINDING: Cell<Option<Program>> = const { Cell::new(None) };
    /// The host queue of the submission this thread prepares
    /// ([`Submitting`]); `usize::MAX` when none.
    static SUBMIT_QUEUE: Cell<usize> = const { Cell::new(usize::MAX) };
    /// Whether that submission's lists are a part a queue held behind a
    /// wait and now releases ([`Released`]).
    static SUBMIT_HELD: Cell<bool> = const { Cell::new(false) };
}

/// A thread-local value swapped in, and put back when this is dropped.
struct PutBack<T: Copy + 'static> {
    cell: &'static LocalKey<Cell<T>>,
    old: T,
}

impl<T: Copy + 'static> PutBack<T> {
    /// With the check on, the value `make` gives goes into `cell` for as
    /// long as the result lives; without it nothing happens.
    fn swap_in(cell: &'static LocalKey<Cell<T>>, make: impl FnOnce() -> T) -> Option<PutBack<T>> {
        checking_feed().then(|| PutBack {
            cell,
            old: cell.replace(make()),
        })
    }
}

impl<T: Copy + 'static> Drop for PutBack<T> {
    fn drop(&mut self) {
        self.cell.set(self.old);
    }
}

/// With the check on, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the fed-heap asks this thread makes
/// meanwhile belong to that stage's program. Inert without the check.
#[must_use = "the program is only bound while this lives"]
pub(crate) struct Binding {
    _put_back: Option<PutBack<Option<Program>>>,
}

impl Binding {
    /// Stage `stage_name` of the program whose hash is `hash_text` (as
    /// logged).
    pub(crate) fn stage(stage_name: &'static str, hash_text: &str) -> Binding {
        let program = || {
            let head = hash_text
                .get(..16)
                .and_then(|digits| u64::from_str_radix(digits, 16).ok());
            Some(Program(stage_name, head.unwrap_or(0)))
        };
        Binding {
            _put_back: PutBack::swap_in(&BINDING, program),
        }
    }
}

/// With the check on, while `Host::submit` prepares a submission on this
/// thread: which host queue (`crate::queues`) its lists are sent to.
#[must_use = "the queue is only noted while this lives"]
pub(crate) struct Submitting {
    _put_back: Option<PutBack<usize>>,
}

impl Submitting {
    pub(crate) fn to(host_queue: usize) -> Submitting {
        Submitting {
            _put_back: PutBack::swap_in(&SUBMIT_QUEUE, || host_queue),
        }
    }
}

/// With the check on, while a part a queue held behind a wait goes out
/// (`crate::queue::release_held`): the lists submitted are such a part.
#[must_use = "the part is only noted while this lives"]
pub(crate) struct Released {
    _put_back: Option<PutBack<bool>>,
}

impl Released {
    pub(crate) fn part() -> Self {
        Released {
            _put_back: PutBack::swap_in(&SUBMIT_HELD, || true),
        }
    }
}

/// Who asked for a range: the kind of bind (`crate::askwhy`) and the
/// program it was for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asker {
    kind: &'static str,
    program: Option<Program>,
}

/// Slots of [`READ_TOTALS`].
mod slot {
    /// Ranges compared, and their bytes.
    pub(super) const COMPARED_RANGES: usize = 0;
    pub(super) const COMPARED_BYTES: usize = 1;
    /// Ranges that differed, their differing bytes, and those of them in
    /// the transient pool.
    pub(super) const DIFFERED: usize = 2;
    pub(super) const DIFFERED_BYTES: usize = 3;
    pub(super) const DIFFERED_IN_POOL: usize = 4;
    /// Asks left out: no declared size; a kind that reads what the card
    /// writes or a whole copy.
    pub(super) const UNSIZED: usize = 5;
    pub(super) const CARD_KIND: usize = 6;
    /// Ranges cut for the card's own memory, and ranges not readable.
    pub(super) const CUT_OWN: usize = 7;
    pub(super) const UNREADABLE: usize = 8;
    /// Asks left out for being wider than [`WIDEST_ASK`].
    pub(super) const TOO_WIDE: usize = 9;
    pub(super) const COUNT: usize = 10;
    /// The widest ask compared, in bytes.
    pub(super) const WIDEST_ASK: u64 = 1 << 20;
    /// The readers a report names, most differing ranges first.
    pub(super) const READERS_NAMED: usize = 16;
}

/// What lists' reads came to since the last report ([`slot`]).
static READ_TOTALS: [AtomicU64; slot::COUNT] = [const { AtomicU64::new(0) }; slot::COUNT];

fn count_read(at: usize, n: u64) {
    READ_TOTALS[at].fetch_add(n, Relaxed);
}

/// A range a list's bind asked for: first address, bytes, and who asked.
#[derive(Clone, Copy)]
struct AskedRange {
    at: u64,
    bytes: u64,
    by: Asker,
}

/// With the check on: the ranges of the fed heap a list's binds read (each
/// ask of the fed copy, `Shadow::refresh`), each once, compared with the
/// model at the list's submission ([`ChasedReads::compare_model`]). Asks are left out,
/// and counted, when they declare no size, when they are of what the card
/// writes (unordered views, a copy's destination) or span a whole copy,
/// and when they are wider than [`slot::WIDEST_ASK`] (a view of a pool, a
/// frame heap or the whole heap that its stage indexes into: mostly other
/// lists' memory, some of it still being written). A range asked twice in a
/// list belongs to its first asker.
#[derive(Default)]
pub(crate) struct ChasedReads {
    asked: Vec<AskedRange>,
    known: HashSet<(u64, u64)>,
    /// The [`FLIP_CLOCK`] reading at the first range noted, which dates
    /// the recording of the list's binds.
    recorded_at_flip: u64,
}

impl ChasedReads {
    /// A bind asks, by `why`, for `bytes` bytes at title address `at` of
    /// the fed heap (cut to the heap's end), for the program this thread
    /// is binding ([`Binding`]).
    pub(crate) fn note(&mut self, at: u64, bytes: u64, why: Ask) {
        let card_writes = matches!(
            why.who(),
            Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole
        );
        if card_writes {
            return count_read(slot::CARD_KIND, 1);
        }
        let Some(limit) = why.declared_size() else {
            return count_read(slot::UNSIZED, 1);
        };
        let reach = bytes.min(limit);
        if reach > slot::WIDEST_ASK {
            return count_read(slot::TOO_WIDE, 1);
        }
        if reach == 0 || !self.known.insert((at, reach)) {
            return;
        }
        if self.asked.is_empty() {
            self.recorded_at_flip = clock();
        }
        let by = Asker {
            kind: why.asker_name(),
            program: BINDING.get(),
        };
        self.asked.push(AskedRange {
            at,
            bytes: reach,
            by,
        });
    }

    /// At the list's submission, before the queued copies go: each range in
    /// title memory against the model, for the submission this thread
    /// prepares ([`Submitting`], [`Released`]).
    pub(crate) fn compare_model(&mut self) {
        if let [_, ..] = self.asked.as_slice() {
            let list = Sent {
                host_queue: SUBMIT_QUEUE.get(),
                released: SUBMIT_HELD.get(),
                number: crate::host::started_through(),
                recorded_at_flip: self.recorded_at_flip,
            };
            compare_reads(&self.asked, list);
        }
        self.asked.clear();
        self.known.clear();
    }

    /// When the list is reset: keeps the memory, drops the contents.
    pub(crate) fn clear_for_reuse(&mut self) {
        self.asked.clear_keeping_room();
        self.known.clear_keeping_room();
    }
}

/// The list being submitted: its host queue (`usize::MAX` when unknown),
/// whether it is a released part, its submission number
/// (`crate::host::started_through`), and the [`FLIP_CLOCK`] reading of its binds'
/// recording.
#[derive(Clone, Copy)]
struct Sent {
    host_queue: usize,
    released: bool,
    number: u64,
    recorded_at_flip: u64,
}

/// A reader of differing ranges, as the report groups them.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Reader {
    by: Asker,
    heap_part: &'static str,
    host_queue: usize,
    released: bool,
    /// Submitted after a flip that followed the recording of its binds.
    late: bool,
}

/// Per reader since the last report: the differing ranges, and the
/// differing bytes in them.
static BY_READER: Mutex<Vec<(Reader, [u64; 2])>> = Mutex::new(Vec::new());

/// The differing ranges logged in full.
static LOGGED: Mutex<Said> = Mutex::new(Said::new());

/// How many flips past a submission its differing ranges are chased: at
/// most as many as a frame heap has buffers, so that a frame-heap range is
/// never chased into its buffer's next frame.
const CHASE_FLIPS: u64 = 3;
/// At most this many differing ranges are chased at once; more are only
/// counted.
const CHASE_MOST: usize = 4096;
/// Bytes of title memory kept from a run's start at the submission, which
/// a later announcement's bytes are held against.
const SAMPLE_BYTES: usize = 16;

/// A run of differing bytes in a chased range: title memory `[from, to)`,
/// the first `kept` (at most [`SAMPLE_BYTES`]) bytes from `from` as they
/// were at the submission, and the first announcement that covered `from`.
struct Run {
    from: usize,
    to: usize,
    sample: [u8; SAMPLE_BYTES],
    kept: u8,
    answer: Option<Stated>,
}

/// How a differing range was met: where it lies, who read it, and the list.
#[derive(Clone, Copy)]
struct Sighting {
    region: &'static str,
    by: Asker,
    list: Sent,
}

/// A differing range of a list's reads, chased from the submission until
/// each of its runs is answered or [`CHASE_FLIPS`] flips have passed.
struct Chase {
    /// The number the lines give it.
    number: u64,
    /// Logged in full when found: its settling is logged too.
    logged: bool,
    /// Title memory `[start, start + bytes)`.
    start: usize,
    bytes: usize,
    tag: Sighting,
    /// [`FLIP_CLOCK`] when its list was submitted.
    flip_at_submit: u64,
    tracked: Vec<Run>,
    /// Runs past those tracked.
    untracked: u32,
}

impl Chase {
    fn open(&self) -> bool {
        self.tracked.iter().any(|run| run.answer.is_none())
    }

    /// The line logged when a range logged in full is settled.
    fn settled_line(&self) -> String {
        let stated = self
            .tracked
            .iter()
            .filter(|run| run.answer.is_some())
            .count();
        let mut run_text = String::new();
        for run in &self.tracked {
            if !run_text.is_empty() {
                run_text.push_str(", ");
            }
            run_text.push_str(&self.run_words(run));
        }
        let all_runs = self.tracked.len() + self.untracked as usize;
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) \
             followed to the title's statements: {stated} of its first {} runs of differing bytes (of {}) \
             stated by the flip {CHASE_FLIPS} after the submission: {}",
            self.number,
            self.bytes,
            self.start,
            self.tag.region,
            self.tag.by.kind,
            describe_program(self.tag.by.program),
            self.tag.list.number,
            self.tracked.len(),
            all_runs,
            run_text,
        )
    }

    fn run_words(&self, run: &Run) -> String {
        let place = format!(
            "+{:#x} ({} bytes)",
            run.from - self.start,
            run.to - run.from
        );
        let Some(answer) = run.answer else {
            return format!("{place}: not stated");
        };
        let when = if answer.landed {
            "after its flight landed,"
        } else {
            "before its flight landed,"
        };
        let bytes = if answer.same { "the same" } else { "other" };
        let what = EVENT_WORDS[super::slot(answer.event)];
        format!(
            "{place}: {what} {when} {} flips after the submission, {bytes} bytes",
            answer.flips
        )
    }
}

/// How the report groups settled ranges: by the heap's part, by whether a
/// flip came between the list's recording and its submission, and by
/// whether it was a released part.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SettleGroup {
    heap_part: &'static str,
    late: bool,
    released: bool,
}

/// Settled ranges since the last report, by group and [`outcome`].
static SETTLED_BY: Mutex<Vec<(SettleGroup, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
/// Differing ranges not chased because [`CHASE_MOST`] were.
static NOT_CHASED: AtomicU64 = AtomicU64::new(0);

/// The entry for `key` in a small keyed list, added as `fresh` if missing.
fn entry_for<K: PartialEq, V>(list: &mut Vec<(K, V)>, key: K, fresh: impl FnOnce() -> V) -> &mut V {
    let index = list
        .iter()
        .position(|entry| entry.0 == key)
        .unwrap_or_else(|| {
            list.push((key, fresh()));
            list.len() - 1
        });
    &mut list[index].1
}

/// The differing ranges being chased, under the feed's lock. A range joins
/// at its list's submission ([`compare_reads`]); each announcement queued
/// answers the runs whose first byte it covers ([`Trail::announced`]); at
/// each flip the ranges with every run answered, or past [`CHASE_FLIPS`],
/// are settled ([`Trail::settle`]).
struct Trail {
    chases: Vec<Chase>,
    /// Each tracked run's first byte, with its chase's index and its index
    /// among that chase's runs; sorted by first byte when `in_order`.
    starts: Vec<(usize, u32, u8)>,
    in_order: bool,
    next_number: u64,
}

impl Trail {
    const fn empty() -> Trail {
        Trail {
            chases: Vec::new(),
            starts: Vec::new(),
            in_order: true,
            next_number: 0,
        }
    }

    /// Starts chasing a differing range at `start`, `now` being title memory
    /// over it at the submission and `found` its runs (offsets from
    /// `start`). Its number, or None when [`CHASE_MOST`] are chased already.
    fn begin(
        &mut self,
        start: usize,
        now: &[u8],
        tag: Sighting,
        found: &Runs,
        logged: bool,
    ) -> Option<u64> {
        if self.chases.len() >= CHASE_MOST {
            NOT_CHASED.fetch_add(1, Relaxed);
            return None;
        }
        let number = self.next_number;
        self.next_number += 1;
        let index = self.chases.len() as u32;
        let mut tracked = Vec::with_capacity(found.kept.len());
        for (k, &(from, to)) in found.kept.iter().enumerate() {
            let tail = &now[from..];
            let kept = tail.len().min(SAMPLE_BYTES);
            let mut sample = [0u8; SAMPLE_BYTES];
            sample[..kept].copy_from_slice(&tail[..kept]);
            self.starts.push((start + from, index, k as u8));
            tracked.push(Run {
                from: start + from,
                to: start + to,
                sample,
                kept: kept as u8,
                answer: None,
            });
        }
        self.in_order = false;
        let flip_at_submit = clock();
        let untracked = found.more;
        self.chases.push(Chase {
            number,
            logged,
            start,
            bytes: now.len(),
            tag,
            flip_at_submit,
            tracked,
            untracked,
        });
        Some(number)
    }

    /// Announcement `kind` was queued over `[lo, hi)`, its bytes now in
    /// `mirror` (the heap's, from `base`): every tracked run whose first
    /// byte it covers and that has no answer yet gets this one.
    fn announced(&mut self, lo: usize, hi: usize, kind: FeedEvent, mirror: &[u8], base: usize) {
        if self.starts.is_empty() {
            return;
        }
        if !self.in_order {
            self.starts.sort_unstable_by_key(|entry| entry.0);
            self.in_order = true;
        }
        let tick = clock();
        let landed_up_to = crate::host::finished_through();
        let begin = self.starts.partition_point(|entry| entry.0 < lo);
        for &(first, index, k) in self.starts[begin..].iter().take_while(|entry| entry.0 < hi) {
            let chase = &mut self.chases[index as usize];
            let (list, flip_at_submit) = (chase.tag.list, chase.flip_at_submit);
            let run = &mut chase.tracked[usize::from(k)];
            if run.answer.is_some() {
                continue;
            }
            let compared = usize::from(run.kept).min(hi - first);
            let carried = &mirror[first - base..][..compared];
            run.answer = Some(Stated {
                event: kind,
                landed: landed_up_to >= list.number,
                flips: tick.saturating_sub(flip_at_submit),
                same: *carried == run.sample[..compared],
            });
        }
    }

    /// Flip `tick` ([`FLIP_CLOCK`]): chases with every run answered, or
    /// whose [`CHASE_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those logged in full come back.
    fn settle(&mut self, tick: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let chased_before = self.chases.len();
        let mut groups = SETTLED_BY.lock().unwrap_or_else(PoisonError::into_inner);
        self.chases.retain(|chase| {
            let settles = tick >= chase.flip_at_submit + CHASE_FLIPS || !chase.open();
            if settles {
                let group = SettleGroup {
                    heap_part: chase.tag.region,
                    late: chase.flip_at_submit > chase.tag.list.recorded_at_flip,
                    released: chase.tag.list.released,
                };
                let first_answer = chase.tracked.first().and_then(|run| run.answer);
                entry_for(&mut groups, group, || [0; OUTCOMES])[outcome(first_answer)] += 1;
                if chase.logged {
                    lines.push(chase.settled_line());
                }
            }
            !settles
        });
        drop(groups);
        if self.chases.len() != chased_before {
            self.starts.clear();
            for (index, chase) in self.chases.iter().enumerate() {
                let firsts = chase
                    .tracked
                    .iter()
                    .enumerate()
                    .map(|(k, run)| (run.from, index as u32, k as u8));
                self.starts.extend(firsts);
            }
            self.in_order = false;
        }
        lines
    }
}

/// The heap's part a differing range at `at` lies in.
fn region_of(parts: &[HeapRegion], at: usize, in_pool: bool) -> &'static str {
    if in_pool {
        return "the transient pool";
    }
    let named = parts.iter().find(|r| r.start <= at && at < r.end);
    named.map_or("elsewhere in the heap", |r| r.name)
}

/// The ranges `asks` a list being submitted reads in the fed heap, outside
/// the card's own: title memory now against the model, under the feed's
/// lock (every announcement so far is in the model, and its copy goes
/// ahead of this submission). A differing range is counted by its
/// [`Reader`] and chased ([`Trail`]); per part, the first
/// [`FULL_PER_PART`] not logged before since the last report are logged
/// with the list's submission, the runs of differing bytes, and sixteen
/// bytes of both from the first that differs.
fn compare_reads(asks: &[AskedRange], list: Sent) {
    let mut state = feed();
    let FeedState {
        fed,
        card_only,
        check,
        ..
    } = &mut *state;
    let CheckState {
        named_ranges: parts,
        sent_bytes: model,
        trail,
    } = check;
    let (Some(fed), Some(mirror)) = (fed.as_ref(), model.as_ref()) else {
        return;
    };
    let pool = (
        TRANSIENT[0].load(Relaxed) as usize,
        TRANSIENT[1].load(Relaxed) as usize,
    );
    let late = clock().saturating_sub(list.recorded_at_flip);
    let mut current: Vec<u8> = Vec::new();
    for asked in asks {
        let (address, len, by) = (asked.at, asked.bytes, asked.by);
        let from = (address as usize).max(fed.start);
        let to = (address.saturating_add(len) as usize).min(fed.end);
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, card_only);
        if pieces.iter().map(|piece| piece.1 - piece.0).sum::<usize>() < to - from {
            count_read(slot::CUT_OWN, 1);
        }
        for (lo, hi) in pieces.into_values() {
            current.resize(hi - lo, 0);
            let read = crate::safecopy::copy_known(lo as *const u8, current.as_mut_ptr(), hi - lo)
                || crate::host::read_title(lo as *const u8, &mut current);
            if !read {
                count_read(slot::UNREADABLE, 1);
                continue;
            }
            count_read(slot::COMPARED_RANGES, 1);
            count_read(slot::COMPARED_BYTES, (hi - lo) as u64);
            let went = &mirror[lo - fed.start..hi - fed.start];
            if *current == *went {
                continue;
            }
            let found = runs_of(&current, went);
            let differing = found.differing;
            let first = found.kept.first().map_or(0, |run| run.0);
            let in_pool = (pool.0..pool.1).contains(&lo);
            let part = region_of(parts, lo, in_pool);
            count_read(slot::DIFFERED, 1);
            count_read(slot::DIFFERED_BYTES, differing);
            count_read(slot::DIFFERED_IN_POOL, u64::from(in_pool));
            let reader = Reader {
                by,
                heap_part: part,
                host_queue: list.host_queue,
                released: list.released,
                late: late > 0,
            };
            tally_reader(reader, differing);
            let logged = LOGGED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .admit(lo, hi, part);
            let tag = Sighting {
                region: part,
                by,
                list,
            };
            let number = trail.begin(lo, &current, tag, &found, logged);
            if logged {
                warn_differing(
                    &current,
                    went,
                    (lo, hi),
                    &found,
                    first,
                    (address, len),
                    tag,
                    late,
                    number,
                );
            }
        }
    }
}

/// The full line of a differing range at a list's submission.
#[allow(clippy::too_many_arguments)]
fn warn_differing(
    current: &[u8],
    went: &[u8],
    (lo, hi): (usize, usize),
    found: &Runs,
    first: usize,
    (address, len): (u64, u64),
    tag: Sighting,
    late: u64,
    number: Option<u64>,
) {
    let from_first = |bytes: &[u8]| -> String {
        let end = bytes.len().min(first + 16);
        bytes[first..end]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let run_places: Vec<String> = found
        .kept
        .iter()
        .map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x))
        .collect();
    let chased = number.map_or_else(
        || format!("not followed ({CHASE_MOST} are)"),
        |n| format!("followed as range {n}"),
    );
    let differing = found.differing;
    let part = tag.region;
    tracing::warn!(
        "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} \
         flips after its binds were recorded): the {:#x} bytes at {lo:#x} in {part} that a {} of {} reads \
         differ from what went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one \
         run), the first {}; at +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at \
         {address:#x}; {}",
        crate::frame::frame_index(),
        tag.list.number,
        queue_name(tag.list.host_queue),
        ["", ", a part held behind a wait and released"][usize::from(tag.list.released)],
        hi - lo,
        tag.by.kind,
        describe_program(tag.by.program),
        found.kept.len() + found.more as usize,
        run_places.join(", "),
        from_first(went),
        from_first(current),
        chased,
    );
}

/// Adds a differing range of `differing` bytes to its reader's totals.
fn tally_reader(reader: Reader, differing: u64) {
    let mut by_reader = BY_READER.lock().unwrap_or_else(PoisonError::into_inner);
    let totals = entry_for(&mut by_reader, reader, || [0, 0]);
    totals[0] += 1;
    totals[1] += differing;
}

/// A host queue's name, for the check's lines.
fn queue_name(index: usize) -> &'static str {
    match index {
        usize::MAX => "unknown",
        known => crate::queues::name(known),
    }
}

/// The check's lines of the diagnostics report, per frame: the flip
/// comparisons, lists' reads, and settled chases.
pub(crate) fn report(frame_count: f64) {
    checking_feed().then(|| report_lines(frame_count));
}

fn report_lines(frames: f64) {
    let [flips, bytes, pages, own] = FLIP_TOTALS
        .each_ref()
        .map(|total| total.swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "fed heap check, averaged per frame: {flips:.2} flips compared; {bytes:.0} bytes no longer matching \
         the uploaded copy, spread over {pages:.1} pages of 4 KiB; {own:.0} of those bytes inside card-only \
         ranges"
    );
    let t = READ_TOTALS
        .each_ref()
        .map(|total| total.swap(0, Relaxed) as f64 / frames);
    let mut readers =
        std::mem::take(&mut *BY_READER.lock().unwrap_or_else(PoisonError::into_inner));
    readers.sort_unstable_by(|x, y| y.1[0].cmp(&x.1[0]));
    let shown = readers.len().min(slot::READERS_NAMED);
    let mut reader_text: Vec<String> = readers[..shown]
        .iter()
        .map(|&(reader, totals)| reader_words(reader, totals))
        .collect();
    let others = &readers[shown..];
    if let [_, ..] = others {
        let ranges: u64 = others.iter().map(|entry| entry.1[0]).sum();
        let bytes: u64 = others.iter().map(|entry| entry.1[1]).sum();
        reader_text.push(format!(
            "{} other readers: {ranges} ({bytes} bytes)",
            others.len()
        ));
    }
    let reader_list = reader_text.join(", ");
    tracing::debug!(
        "fed heap check of bound ranges at list submission, per frame: {:.1} ranges ({:.2} MB) compared \
         against the uploaded copy; {:.2} mismatched ({:.1} bytes), {:.2} of those in the transient pool. \
         Skipped: {:.1} unsized asks, {:.1} card-written or whole-copy ranges, {:.1} ranges over {} bytes, \
         {:.2} trimmed for card-only memory, {:.2} unreadable. Mismatches by reader since the previous \
         report (range counts, not per frame): [{}]. Ranges logged in full so far: {} (no more than {} \
         distinct ones per part between reports)",
        t[slot::COMPARED_RANGES],
        t[slot::COMPARED_BYTES] / 1e6,
        t[slot::DIFFERED],
        t[slot::DIFFERED_BYTES],
        t[slot::DIFFERED_IN_POOL],
        t[slot::UNSIZED],
        t[slot::CARD_KIND],
        t[slot::TOO_WIDE],
        slot::WIDEST_ASK,
        t[slot::CUT_OWN],
        t[slot::UNREADABLE],
        reader_list,
        // Read inside the line's arguments: only when the line is emitted.
        LOGGED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ranges
            .len(),
        FULL_PER_PART,
    );
    LOGGED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .per_part
        .clear();
    let groups = std::mem::take(&mut *SETTLED_BY.lock().unwrap_or_else(PoisonError::into_inner));
    let settled_text = groups
        .iter()
        .map(|&(group, n)| settled_words(group, n))
        .collect::<Vec<_>>()
        .join("; ");
    tracing::debug!(
        "fed heap mismatches resolved since the previous report (range counts, not per frame), grouped by \
         when an announcement after the submission first covered the start of the mismatch, counted as \
         matching/not matching what title memory held at submission: [{}]; {} mismatched ranges were \
         not tracked",
        settled_text,
        // Reset only when the line is emitted, as the count is meant to
        // run on between lines nobody prints.
        NOT_CHASED.swap(0, Relaxed),
    );
}

/// One reader in the report's reads line.
fn reader_words(reader: Reader, [ranges, bytes]: [u64; 2]) -> String {
    let Reader {
        by: Asker { kind: who, program },
        heap_part: part,
        host_queue,
        released,
        late,
    } = reader;
    format!(
        "{who} for {} in {part} on the {} queue{}{}: {ranges} ranges, {bytes} bytes",
        describe_program(program),
        queue_name(host_queue),
        ["", ", released parts"][usize::from(released)],
        ["", ", submitted after a flip since their recording"][usize::from(late)],
    )
}

/// One group's settled outcomes in the report's settled line.
fn settled_words(group: SettleGroup, n: [u64; OUTCOMES]) -> String {
    let [
        before_same,
        before_other,
        landed_same,
        landed_other,
        later_same,
        later_other,
        never,
    ] = n;
    let when = [
        "in the frame they were recorded in",
        "after a flip since their recording",
    ][usize::from(group.late)];
    format!(
        "{}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, \
         by flip {CHASE_FLIPS} {}/{}, not stated {}",
        group.heap_part,
        when,
        ["", ", released parts"][usize::from(group.released)],
        before_same,
        before_other,
        landed_same,
        landed_other,
        later_same,
        later_other,
        never,
    )
}
