//! The line of flights: submissions sent to the card and not waited for.
//!
//! Without it, each submission was prepared, sent, waited for and copied
//! back before the next was looked at, so the card idled while the CPU
//! prepared and the CPU idled while the card ran. One measured frame of
//! 446 ms was 134 ms of preparing, 194 ms of waiting and 78 ms of copying
//! back, all in sequence on the submitting thread.
//!
//! Now a submission is sent and appended to [`LINE`] as a [`SentAhead`], and
//! the submitting thread moves on. A thread of its own (the relay) lands
//! flights once the card has run them, strictly in line order and without
//! the submission lock: it fetches and merges what the flight's shaders
//! wrote to copies in the card's memory, compares and merges the other
//! copies, releases the flight's declared ranges, then performs its
//! read-backs, its bottom-of-pipe writes and the fence signals queued
//! behind it.
//!
//! The submitting side waits for the relay (a settle) only where the
//! title or our own preparing could observe what is still in the air:
//!
//! 1. one of our own synchronous submissions (`Host::execute`): a texture
//!    read-back or map, a clear or upload that runs at once;
//! 2. the next submission reads title memory a flight's shaders may write:
//!    a title buffer copy, a fill of upload memory, texture memory, any
//!    step of ours run on title memory (`late_blocked`). A read that runs
//!    none of our code waits only for the flights that declared that
//!    memory, not for everything in the air: with that, the first room's
//!    walls were drawn in every run, without it in under half;
//! 3. the next submission refreshes a range of a host copy a flight's
//!    shaders may write, the title wrote a page of it since the last copy,
//!    and its changed bytes cannot be merged beside the flight's writes
//!    (`stale_under_flights`);
//! 4. a queue waits for a memory value no flight's bottom-of-pipe write is
//!    known to satisfy, at an address a flight may write (`late_met`);
//! 5. the title blocks on a fence without an event;
//! 6. the flights hold [`LATE_MOST`] host lists: the wait is for fewer,
//!    not for none.
//!
//! What the title is told (bottom-of-pipe writes, fence values) is told
//! once the card has really run the work: later than before, never
//! earlier. A fence signalled on a queue while flights are in the air is
//! set behind them. A wait for a memory value that some flight's
//! bottom-of-pipe write satisfies counts as met: the waiting work goes to
//! the card behind the signal that follows the list ending at that write
//! (or the flight's own signal, for a write nothing waited on when it was
//! recorded), which is the order the wait asks for.
//!
//! When every settle ran on the thread holding the submission lock (wait
//! for all, copy back with the card idle, then go on) the frame stayed a
//! relay race: about 242 ms of card work and 220 ms of one thread
//! preparing, waiting and copying back. Landing on another thread is safe
//! for reasons given in `crate::shadow`'s notes on the relay (ranges
//! counted per flight, merges that never store where the card may be
//! writing, numbered sends to card copies) and these: one thread lands in
//! line order, so a later flight's results never reach title memory
//! before an earlier one's; the compare on the card stores the hash it
//! made, so each flight's compare flags exactly what changed since the
//! previous one however late the pieces are fetched; and fetches go to the
//! queue under [`QUEUE_ORDER`], which records which sends of title bytes
//! the card had received when the fetch ran.
//!
//! A page the title wrote inside a range a flight's shaders may write is
//! not a reason to settle: the bytes the title changed are found (page now
//! against the copy's bytes when the flight was prepared) and merged into
//! the copy, leaving what the shaders write beside them alone
//! (`Shadow::merge_under_writes`). The flights are settled for it only
//! where that cannot work: memory that is not write-watched, or a copy in
//! the card's memory with more changed runs than a submission should send
//! one by one. Settling there instead settled five times in a frame of
//! twelve submissions in one run, each with card work still to wait for:
//! 172 ms of 200 ms a frame were waiting. The difference from settling
//! first: a byte written by both the title and a flight's shader is the
//! title's if the shader wrote first and the shader's if it wrote after;
//! settled first, it was always the shader's. The title writing a byte its
//! own shader writes is a race on the console as well.
//!
//! The present does not settle either. The copy to the back buffer goes as
//! a flight of its own (`Host::execute_own`, a list per present in the
//! air) and the swap chain presents behind it: the call returns and the
//! card finishes the frame while the title records the next. Left out with
//! it: the diagnostic check for a black frame, which reads the frame back
//! at once. A frame that is saved or listed is presented the old way.
//! Every [`SWEEP_SETTLE_MS`](super::upkeep::SWEEP_SETTLE_MS) a submission settles all the same, so the
//! sweep that frees idle host objects finds nothing in the air.
//!
//! What this assumes beyond today: memory the title rewrites between two
//! of its submissions, without waiting for the first, may be seen by the
//! first's shaders. That holds on the console, where the card reads title
//! memory when it runs, not when the list is submitted.

use std::sync::atomic::AtomicU64;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

use super::{CardPlan, HostList, LazyTouch, QueueReach, touches};
use crate::queue::Written;
use crate::shadow::Shadow;

/// Whether submissions go to the card without each being waited for. On,
/// except in the timing run (`PEGASUS_GPU_TIMING`), which waits for every
/// list on its own. See the module notes.
pub(crate) fn sending_ahead() -> bool {
    static SENT_AHEAD: OnceLock<bool> = OnceLock::new();
    *SENT_AHEAD.get_or_init(|| {
        let timing = pegasus_core::env::var_os("PEGASUS_GPU_TIMING");
        timing.is_none()
    })
}

/// Woken when something joins [`LINE`], for the relay. [`LINE_MOVED`]
/// stays the signal for the helper that watches what queues hold.
pub(super) static RELAY_MOVED: Condvar = Condvar::new();

/// Woken when flights have landed: whoever waits for that looks again,
/// and the lander takes their host lists.
pub(super) static LINE_LANDED: Condvar = Condvar::new();

/// Woken when a flight joins [`LINE`] or the line is poked.
pub(super) static LINE_MOVED: Condvar = Condvar::new();

/// The order of what goes on the queues: how many sends of changed ranges
/// to copies in the card's memory there have been (`Host::card_before`).
/// Held from taking those ranges until their list is on the queue, and
/// while a fetch of pieces is put on the queue, so a fetch sent at count N
/// ran behind sends 1..=N and ahead of every later one.
pub(super) static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Where the relay's newest fetch of card copies' pieces stands on the
/// graphics queue (`Host::relay_card_back`): the fence signalled behind
/// it, that value, and the value the compute queue already waits for
/// (`Host::queue_behind_fetch`). Read and written only under [`QUEUE_ORDER`].
pub(super) struct RelayMark {
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    pub(super) told: u64,
}

// SAFETY: it holds only a D3D12 fence, which is free-threaded.
unsafe impl Send for RelayMark {}

pub(super) static RELAY_FETCH: Mutex<Option<RelayMark>> = Mutex::new(None);

/// Counters since the last frame-rate line.
type Counters<const N: usize> = [AtomicU64; N];

/// The relay since the last frame-rate line: landings; flights landed;
/// microseconds waiting for the card with nothing to land; microseconds
/// waiting for fetches of card copies' pieces; microseconds landing.
pub(super) static RELAY_STATS: Counters<5> = [const { AtomicU64::new(0) }; 5];

/// The fetch inside flights (`inflight_fetch`) since the last frame-rate
/// line: pieces merged from their slots; their bytes; landings that fell
/// back to the ordinary fetch because a plan overflowed the slots; all
/// landings that fetched the ordinary way, overflow included.
pub(super) static INFLIGHT_STATS: Counters<4> = [const { AtomicU64::new(0) }; 4];

/// How many items at the front of the line can land once the card has
/// reached `completed` on each host queue's fence. `line` gives, per item,
/// the queue and fence value of a flight, or `None` for a write or signal
/// queued behind one. Landing stops at the first flight the card has not
/// finished, whichever queue it ran on: a later flight never lands before
/// an earlier one, and nothing queued behind a flight lands before it.
#[cfg(test)]
pub(super) fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    let finished = |item: &&Option<(usize, u64)>| match **item {
        Some((queue, value)) => value <= completed[queue],
        None => true,
    };
    line.iter().take_while(finished).count()
}

/// The pieces to fetch for one plan of copies in the card's memory. Each
/// entry of `flags` is a piece of a range of the plan: its copy, its
/// number in that copy, and whether the compare flagged it (or did not
/// run). A piece is fetched if any range flagged it: two ranges may share
/// a 64 KiB piece, and since the compare stores the hash it made for the
/// first, the second may find nothing new.
pub(super) fn flagged_pieces(
    pieces: &[(usize, u32, bool)],
) -> std::collections::HashSet<(usize, u32)> {
    let flagged = pieces.iter().filter(|piece| piece.2);
    flagged.map(|&(copy, number, _)| (copy, number)).collect()
}

/// The most host lists the flights may hold before the submitting thread
/// waits for fewer. Their dynamic descriptor slots, upload memory and
/// scratch chunks stay held until they land, and holding a whole frame's
/// lists at once used to run the slots out. 128 stopped the submitting
/// thread twice a frame for 92-103 ms in all while the card idled
/// 64-113 ms a frame (three runs); 32 settled three times a frame and 64
/// still 1.3-1.7 times (12,919 tables asked, none refused). Watch the
/// "tables asked, N refused" line when changing it.
pub(super) const LATE_MOST: usize = 256;

/// One host copy and the title ranges (address, end) a submission's
/// shaders may write in it, as declared.
pub(super) type Declared = (Arc<Shadow>, Vec<(usize, usize)>);

/// One host copy, title ranges (address, end) a submission's card copies
/// wrote into it from another host copy (`refreshes_on_card`), and that other
/// copy. The ranges stay closed to the first copy's refreshes until the
/// submission lands, and nothing is put back into title memory from them
/// (the other copy's own flight puts the same bytes there). Until then
/// they count as the other copy's writes in the air.
pub(super) type Closed = (Arc<Shadow>, Vec<(usize, usize)>, Arc<Shadow>);

/// The writes in the air that [`Closed`] ranges stand for: (owner,
/// address, end), the owner being the copy the bytes came from.
pub(super) fn closed_in_line(
    closed: &[Closed],
) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed.iter().flat_map(|(_, spans, source)| {
        let owner = Arc::as_ptr(source) as usize;
        spans.iter().map(move |&(start, end)| (owner, start, end))
    })
}

/// Releases a landed flight's declared ranges: one
/// [`Shadow::copy_back_done`] per copy, with each range once, whether the
/// flight's shaders write it, its card copies close it, or both.
///
/// A submission counts once in a copy's flight counts per range however
/// often and however it declared it. Releasing the shader writes and then
/// each closed group separately once released a range that was in both
/// (a title buffer copy done on the card whose destination is also a
/// piece of a refresh done on the card) twice. With another flight
/// holding the same range, that flight's hold went too: the range opened
/// to refreshes under its shaders' writes, its bytes were taken again for
/// a later snapshot, and the snapshot could be given back while that
/// flight still had to be compared against it.
///
/// Copies for the shader writes come first, in declared order, then those
/// only closed. A range found twice is counted (`crate::shadow::race` 1).
/// With diagnostics, each released range that a flight still in the air
/// declared is reported too (race 0).
///
/// Pages that a flight's card copies wrote from another copy keep that
/// copy's bytes, and stay noted current, until the title writes them:
/// where those bytes were not the title's, nothing takes the title's again.
pub(super) fn release(flight: &SentAhead) {
    let mut per_copy: Vec<Declared> = flight.back.clone();
    for (copy, spans, _) in &flight.closed {
        let known = per_copy.iter().position(|(c, _)| Arc::ptr_eq(c, copy));
        let Some(at) = known else {
            per_copy.push((Arc::clone(copy), spans.clone()));
            continue;
        };
        for span in spans {
            let listed = &mut per_copy[at].1;
            if !listed.contains(span) {
                listed.push(*span);
                continue;
            }
            let which = flight.number;
            crate::shadow::race(1, || {
                format!(
                    "flight {which}: {span:x?} released twice (written and closed, or closed twice)"
                )
            });
        }
    }
    for (copy, spans) in &per_copy {
        copy.copy_back_done(spans);
    }
    #[cfg(feature = "diagnostics")]
    say_released_in_use(flight, &per_copy);
}

/// Diagnostics for [`release`]: every range no longer held by its copy
/// though a flight still in the line declared it.
#[cfg(feature = "diagnostics")]
fn say_released_in_use(flight: &SentAhead, released: &[Declared]) {
    let mut gone: Vec<(&Arc<Shadow>, (usize, usize))> = Vec::new();
    for (copy, spans) in released {
        for &span in spans {
            if !copy.holds(span) {
                gone.push((copy, span));
            }
        }
    }
    if gone.is_empty() {
        return;
    }
    let line = line();
    for (copy, span) in gone {
        let declares = |other: &SentAhead| {
            let written = other
                .back
                .iter()
                .any(|(c, r)| Arc::ptr_eq(c, copy) && r.contains(&span));
            written
                || other
                    .closed
                    .iter()
                    .any(|(c, r, _)| Arc::ptr_eq(c, copy) && r.contains(&span))
        };
        let holder = line.line.iter().find_map(|item| match item {
            Late::Run(other) if declares(other) => Some(other.number),
            _ => None,
        });
        if let Some(later) = holder {
            let which = flight.number;
            crate::shadow::race(0, || {
                format!(
                    "flight {which} released {span:x?} that flight {later}, still in the air, declared"
                )
            });
        }
    }
}

/// What `Host::submit` hands back for a submission it sent and did not
/// wait for.
pub(super) struct Sent {
    /// Its number among all submissions started.
    pub(super) number: u64,
    /// Its host queue (`crate::queues`) and the value of that queue's fence
    /// signalled behind its lists.
    pub(super) queue: usize,
    pub(super) fence: u64,
    /// Highest host-side async-RT compute fence launched up to this submission
    /// (0 when none); landing waits for both `fence` and `async_rt_fence`.
    pub(super) async_rt_fence: u64,
    pub(super) card: Option<CardPlan>,
    pub(super) back: Vec<Declared>,
    /// What its card copies wrote from other copies.
    pub(super) closed: Vec<Closed>,
    /// Title memory its texture read-backs write when it lands.
    pub(super) backs: Vec<(usize, usize)>,
    /// The writes it makes at the bottom of the pipe: address, what, bytes,
    /// and the value of its queue's fence signalled behind the list holding
    /// the write. That
    /// is at most `fence`, since a list ending at a write a queue may wait
    /// for ends a group of the submission's lists (`Host::submit`).
    pub(super) writes: Vec<(usize, Written, usize, u64)>,
    /// What its lists touch, for work the other queue sends meanwhile.
    pub(super) touch: Option<LazyTouch>,
    /// Marks of the layer's own lists (`crate::cardzones`).
    pub(super) layers: Vec<crate::cardzones::Layer>,
    /// The way its lists went to the queue (`crate::cardzones::sent_at`).
    pub(super) sent_at: crate::cardzones::Sending,
    /// Filled in by `pegasus-submit` when it sends asynchronously with
    /// card times on.
    pub(super) sent_slot: Option<Arc<crate::cardzones::SendingSlot>>,
}

/// A submission on the card not yet waited for: its host lists, detached
/// from the title's (which may reset them meanwhile), and what to do once
/// the card has run them. Fields as in [`Sent`].
pub(super) struct SentAhead {
    pub(super) number: u64,
    pub(super) queue: usize,
    pub(super) fence: u64,
    pub(super) async_rt_fence: u64,
    pub(super) lists: Vec<crate::list::Detached>,
    /// The order its lists ran in, as indices into `lists`.
    pub(super) order: Vec<usize>,
    pub(super) card: Option<CardPlan>,
    pub(super) back: Vec<Declared>,
    pub(super) closed: Vec<Closed>,
    pub(super) backs: Vec<(usize, usize)>,
    pub(super) touch: Option<LazyTouch>,
    /// Landed together with its lists.
    pub(super) layers: Vec<crate::cardzones::Layer>,
    pub(super) sent_at: crate::cardzones::Sending,
    pub(super) sent_slot: Option<Arc<crate::cardzones::SendingSlot>>,
}

impl SentAhead {
    /// Its summary for the order between the queues, built on first ask.
    pub(super) fn touch_ref(&self) -> Option<&QueueReach> {
        let lazy = self.touch.as_ref()?;
        Some(lazy.get_or_build(|notes, last_signal| {
            let ran: Vec<&HostList> = self.order.iter().map(|&at| self.lists[at].host()).collect();
            QueueReach::of(&ran, self.card.as_ref(), notes, last_signal)
        }))
    }
}

/// An item of the line, in order. A few dozen at most are in it, so a
/// flight is not boxed.
#[allow(
    clippy::large_enum_variant,
    reason = "the line is short; flights stay inline"
)]
pub(super) enum Late {
    Run(SentAhead),
    /// A write at the bottom of the pipe of the flight ahead: address,
    /// what, bytes, and the value of that flight's queue fence by which the
    /// card has run everything before the write (as [`Sent`]'s `writes`).
    Write(usize, Written, usize, u64),
    /// A fence (its address) set to a value behind the flights before it.
    Signal(usize, u64),
}

/// What waits for the card, shared by the submitting thread, the relay,
/// the lander and the helper, under [`LINE`]'s lock.
pub(super) struct Line {
    pub(super) line: Vec<Late>,
    /// Title memory the flights' shaders and read-backs may write
    /// (address, end), sorted and joined.
    pub(super) written: Vec<(usize, usize)>,
    /// The same by owner (address of the `Shadow`, or 0 for read-backs):
    /// (owner, address, end), joined per owner, so a refresh of one copy
    /// sees what other copies over the same bytes write.
    pub(super) written_by_owner: Vec<(usize, usize, usize)>,
    /// Host lists the flights hold.
    pub(super) lists: usize,
    /// A settle has taken the line and is not finished: a signal still
    /// goes behind it.
    pub(super) settling: bool,
    /// Something was settled outside a queue's own calls: the helper
    /// thread should look at what the queues hold.
    pub(super) poke: bool,
    /// Host lists of landed flights with the time they landed, for the
    /// lander to reset and give back on a thread nothing waits for. Only
    /// the relay adds to it, once the card has run them.
    pub(super) landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`sending_ahead`]: bottom-of-pipe writes of flights being landed (out
    /// of `line`, not yet done), for `late_met`.
    pub(super) in_hand: Vec<(usize, Written, usize)>,
}

// Bottom-of-pipe writes in the air or being landed (labels, fence values:
// `Late::Write`) do not hold back a submission whose CPU reads touch them.
// 18-34 are in the air each frame; one inside a range refreshed by every
// submission (the frame heap, say) would make nearly every submission
// wait. Where they lie has not been measured in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into any more, only touched with the lock held.
unsafe impl Send for Line {}

pub(super) static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    written_by_owner: Vec::new(),
    lists: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
});

/// The line, locked; a poisoned lock is taken over as it is.
pub(super) fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Why flights were settled: places in [`LATE_STATS`] and [`LATE_WAITED`]
/// (3, 9 and 11 of [`LATE_STATS`] are unused).
pub(super) const WHY_SYNC: usize = 2;
pub(super) const WHY_VALUE: usize = 4;
pub(super) const WHY_STALE: usize = 5;
pub(super) const WHY_READ: usize = 6;
pub(super) const WHY_RUN: usize = 7;
pub(super) const WHY_MOST: usize = 8;
pub(super) const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: 0 submissions sent without a wait;
/// 1 settles; 2.. settles by reason (the `WHY_` places); microseconds the
/// settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights. Then the
/// settles for title memory read, by what read it (a buffer copy, a fill
/// of upload memory, another host copy).
pub(super) static LATE_STATS: Counters<18> = [const { AtomicU64::new(0) }; 18];

/// Microseconds the settles waited for the card since the last frame-rate
/// line, by reason (the `WHY_` places).
pub(super) static LATE_WAITED: Counters<11> = [const { AtomicU64::new(0) }; 11];

/// Diagnostics since the last frame-rate line, for settles for title
/// memory read: 0 settles; 1 flights in the air when each began; 2 still
/// in the air when each ended; 3 microseconds waited; 4 microseconds of
/// the relay's fetch waits that ended meanwhile; 5 settles that left
/// nothing in the air (the card had nothing of ours queued when the
/// submission went on). 6 and 7: settles for the sweep
/// ([`SWEEP_SETTLE_MS`](super::upkeep::SWEEP_SETTLE_MS)) and their microseconds. 8: steps of the settling
/// submissions before the first the flights block (they could have run
/// during the wait); 9: all their steps.
#[cfg(feature = "diagnostics")]
pub(super) static READ_SETTLES: Counters<10> = [const { AtomicU64::new(0) }; 10];

/// Diagnostics since the last frame-rate line: the first step of a
/// settling submission the flights block, by kind. 0 a fill of upload
/// memory only one host copy's shaders write (a card copy behind the
/// flights would read what the fill reads after the settle); 1 another
/// fill; 2 a title buffer copy; 3 a read of ours; 4 a refresh of a copy
/// over bytes another copy's shaders write; 5 a step of ours that may
/// write title memory. 6: the bytes that step reads; 7: the bytes of
/// declared shader writes it meets.
#[cfg(feature = "diagnostics")]
pub(super) static FIRST_BLOCKED: Counters<8> = [const { AtomicU64::new(0) }; 8];

/// Adds `by` to counter `at` of a diagnostics row.
#[cfg(feature = "diagnostics")]
fn bump(row: &[AtomicU64], at: usize, by: u64) {
    row[at].fetch_add(by, Ordering::Relaxed);
}

/// Diagnostics: files `step`, the first one the flights block, under
/// [`FIRST_BLOCKED`]. `in_air` and `owners` are the line's `written` and
/// `written_by_owner`.
#[cfg(feature = "diagnostics")]
fn count_first_blocked(
    step: &super::Step,
    in_air: &[(usize, usize)],
    owners: &[(usize, usize, usize)],
) {
    use super::Step;
    let (kind, read) = match *step {
        Step::UploadFill(_, source, len, _) => {
            let end = source + len;
            let single = crate::shadow::find(source as u64, len as u64).is_some_and(|copy| {
                let owner = Arc::as_ptr(&copy) as usize;
                !owners
                    .iter()
                    .any(|&(o, a, b)| a < end && source < b && o != owner)
            });
            (if single { 0 } else { 1 }, Some((source, end)))
        }
        Step::TitleCopy(_, source, len, _) => (2, Some((source, source + len))),
        Step::HostRead(source, len, _) => (3, Some((source, source + len))),
        Step::Refresh(_, at, len, _) | Step::Exact(_, at, len, _) => (4, Some((at, at + len))),
        _ => (5, None),
    };
    let (start, end) = read.unwrap_or((0, 0));
    let overlap: usize = in_air
        .iter()
        .filter(|&&(a, b)| a < end && start < b)
        .map(|&(a, b)| b - a)
        .sum();
    bump(&FIRST_BLOCKED, kind, 1);
    bump(&FIRST_BLOCKED, 6, (end - start) as u64);
    bump(&FIRST_BLOCKED, 7, overlap as u64);
}

/// Diagnostics: a settle for title memory read, from its start
/// ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
pub(super) struct ReadWait {
    since: std::time::Instant,
    fetch_us: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadWait {
    fn flights_in_air() -> u64 {
        let held = line();
        let flights = held.line.iter().filter(|item| matches!(item, Late::Run(_)));
        flights.count() as u64
    }

    pub(super) fn begin(runs: &[&HostList]) -> Self {
        bump(&READ_SETTLES, 1, Self::flights_in_air());
        let (spans, owners) = {
            let held = line();
            (held.written.clone(), held.written_by_owner.clone())
        };
        let mut steps = 0u64;
        let mut free: Option<u64> = None;
        for list in runs {
            for step in &list.deferred().copies {
                let meets =
                    || super::blocked_by_steps(&spans, &owners, std::iter::once(step)).is_some();
                if free.is_none() && meets() {
                    free = Some(steps);
                    count_first_blocked(step, &spans, &owners);
                }
                steps += 1;
            }
        }
        bump(&READ_SETTLES, 8, free.unwrap_or(steps));
        bump(&READ_SETTLES, 9, steps);
        let since = std::time::Instant::now();
        ReadWait {
            since,
            fetch_us: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    pub(super) fn end(self) {
        let left = Self::flights_in_air();
        bump(&READ_SETTLES, 0, 1);
        bump(&READ_SETTLES, 2, left);
        bump(&READ_SETTLES, 3, self.since.elapsed().as_micros() as u64);
        let fetched = RELAY_STATS[3]
            .load(Ordering::Relaxed)
            .saturating_sub(self.fetch_us);
        bump(&READ_SETTLES, 4, fetched);
        bump(&READ_SETTLES, 5, u64::from(left == 0));
    }
}

// The least time between two settles made for the sweep, `SWEEP_SETTLE_MS`,
// is part A's constant in `host/upkeep.rs` (same value, 5,000 ms); the line
// and its report read that one.

/// The line's `written` and `written_by_owner` as last changed, copied out under
/// the line's lock ([`in_air_changed`]). Recording threads ask at every
/// constant view, and must not wait for the line or for each other.
#[allow(clippy::type_complexity)]
static IN_AIR: RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    RwLock::new((Vec::new(), Vec::new()));

/// Publishes the line's new `written` and `by_copy`, reusing the copies'
/// memory. Called with the line locked.
pub(super) fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let mut seen = IN_AIR
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (spans, owned) = &mut *seen;
    spans.clear();
    spans.extend_from_slice(written);
    owned.clear();
    owned.extend_from_slice(by_copy);
}

/// Whether flights in the air may write title memory `[from, to)`.
pub(crate) fn flights_write(start: usize, end: usize) -> bool {
    let seen = IN_AIR
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    touches(&seen.0, start, end)
}

/// Whether everything flights in the air may write of title memory
/// `[from, to)` is written through host copy `copy` (its shaders write
/// that copy's buffer). A texture read-back, or another copy over the
/// same bytes, lands in title memory only, so `copy`'s card side would
/// not hold it. True when nothing there is written at all.
pub(crate) fn flights_write_only(copy: &Shadow, start: usize, end: usize) -> bool {
    let me = copy as *const Shadow as usize;
    let seen = IN_AIR
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let foreign = seen
        .1
        .iter()
        .find(|&&(owner, a, b)| a < end && start < b && owner != me);
    foreign.is_none()
}

/// With the relay on: whether a `Step::UploadFill` (bytes for a table's or a
/// root constant buffer view, written into the list's scratch memory)
/// reading bytes that a flight's shaders write is copied on the card
/// instead of settling.
///
/// When the submission is planned (`plan_card_side`) and only one host
/// copy's shaders write those bytes, no bottom-of-pipe write lands in
/// them, the list's scratch is in a GPU upload heap, and no earlier list
/// of the submission declares a write there: at its turn the copy's range
/// is refreshed (around what the shaders write), and in the list's
/// prelude the card copies the bytes from the copy's buffer into the
/// scratch, behind the flights (same queue by its order, the other by a
/// wait, `meet`), as `HostList::card_constants` does for what it sees
/// while recording. A fill that cannot go that way, or whose copy the
/// title wrote under the flights' writes (found after the submission's
/// write-watch asking, `recheck_plan`), runs on the CPU at its turn as
/// before, the flights it meets waited for just before its list's steps:
/// the lists before it are prepared meanwhile, and by then those flights
/// have often landed. (The first version waited at the fill itself with
/// its list's steps held, which a landing needing those steps could not
/// get past.)
///
/// In two runs such a fill started 2.0 and 1.0 settles for title memory
/// read per frame. A third, with that first version: the fill settles were
/// gone and the fills' counter showed none met at their turn, which can
/// only mean the flights they met at the start of the submission had
/// landed by then, so the fills ran on the CPU after the landing with the
/// right bytes. The counter now also shows the fills that met flights'
/// writes when their submission began.
pub(crate) fn fills_on_card() -> bool {
    sending_ahead()
}

/// With [`fills_on_card`], since the last frame-rate line: 0 fills done on the
/// card; 1 waits before a list for its fills' flights; 2 their
/// microseconds; 3 fills that met a flight's writes when their submission
/// began; 4 bytes the card copied; 5 preludes that copied.
pub(super) static FILL_LATE: Counters<6> = [const { AtomicU64::new(0) }; 6];

/// Whether a title buffer copy (`Step::TitleCopy`) whose source a flight's
/// shaders write is done on the card in queue order rather than settling
/// (with the relay).
///
/// At submission: if the flights' writes the source meets are all one host
/// copy's (the source's own), the destination is a host copy too, no
/// flight writes the destination, and no other step of the submission
/// reads or writes the destination's bytes in title memory or through
/// another copy, then the source copy's range is brought up to date
/// (around the flights' writes, as any refresh), the destination copy's
/// range too, and that range is declared written by this submission like
/// a shader write. The list's prelude then copies the bytes on the card
/// from source copy to destination copy, behind the flights (same queue
/// by its order, the other by a wait, `meet`). Title memory at the
/// destination is not written now: the landing puts the bytes there, as
/// for any shader write, before anything tells the title its work is done.
///
/// Readers of the destination's stale title bytes in the meantime are:
/// refreshes of that copy (they leave declared ranges alone); refreshes of
/// other copies over those bytes and other steps reading them (they meet this
/// flight's declared write and wait, as for any shader write); the title's
/// CPU (the copy is GPU work, so only after the fence, which waits for the
/// landing). Anything else goes the old way: the submission settles first.
///
/// In one run such copies started 1.0 settle per frame (0.34 MB read on
/// average), each draining every flight in the air.
pub(crate) fn copies_on_card() -> bool {
    sending_ahead()
}

/// With the relay on: whether a `Step::Refresh` of one host copy over
/// bytes that a different copy's shaders write in a flight goes ahead
/// without a settle.
///
/// Those bytes are closed to this copy's refreshes ([`Closed`]: declared as
/// this submission's, nothing put back from them on landing), the refresh
/// goes around them, and ahead of the submission's lists the card copies
/// them from the other copy into this one, behind the flights (same queue
/// by its order, the other by a wait, `meet`). On the card this copy then
/// holds what the flight wrote, as after a settle. This is done where each
/// such byte is written by exactly one other copy's flights and by none of
/// this copy's (in the air or in this submission), for any host copy
/// except one that is title memory itself: a copy in the card's memory
/// (its CPU side keeps what it had) or a window the card reads where the
/// CPU writes it (in the PC's memory or mapped from the card's; in one run
/// every such refresh was of a 4 MiB window over 8-64-byte writes of other
/// copies).
///
/// The result is exact: the copy's bytes there are the writing flight's,
/// as after a settle. Until this submission lands they stay closed, so no
/// refresh puts older title bytes over them while its lists may read
/// them, and later submissions see them as the other copy's writes in the
/// air (a refresh of this copy over them is planned the same way again,
/// or settles; title memory read there waits for this flight). Nothing is
/// put back into title memory from them: the other copy's flight landed
/// first and put the same bytes there, and a CPU write of the title's
/// after that flight's fence is not overwritten. When this flight lands
/// the bytes open again (title memory changed there since the copy took
/// it) and the next refresh takes them.
///
/// Not chosen: refreshing around those bytes with no card copy and letting
/// the landing bring them. This submission's lists would read the copy's
/// old bytes there instead of the flight's.
///
/// One run: 0.8 settles a frame began at such a refresh; another 1.2, none
/// taken to the card while only copies in the card's memory qualified.
pub(crate) fn refreshes_on_card() -> bool {
    sending_ahead()
}
