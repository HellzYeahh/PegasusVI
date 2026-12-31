//! One submission of host lists ([`Host::submit`]), from taking the
//! submission lock to the end of its lists on the card; or, for one sent
//! ahead, to the point where its lists are on their queue and the relay
//! takes it over.
//!
//! The work goes in stages, a method each. The guards a submission holds
//! (its profiler zones, the phase note, the submission lock, and the
//! queue order lock `card_before` may hand back) stay locals of `submit`
//! or are handed to the stage that lets them go, so that each is released
//! exactly where the submission always released it.

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::ops::Range;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{Arc, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandList;
#[cfg(not(feature = "diagnostics"))]
use windows::Win32::System::Threading::INFINITE;
use windows::Win32::System::Threading::WaitForSingleObject;
use windows::core::Interface;

use super::blocking::{blocked_by, flying, late_blocked, stale_under_flights, touches};
use super::card_order::{CARD_ORDER, CARD_PLAN, Planned, plan_card_side, recheck_plan};
use super::card_plan::CardPlan;
use super::crossing::{LazyTouch, PreludeTally, QueueReach};
use super::line::{
    Closed, Declared, FILL_LATE, Line, QUEUE_ORDER, Sent, WHY_MOST, WHY_READ, WHY_STALE, WHY_SYNC,
    line,
};
use super::relay::relay_wait;
use super::steps::{Batch, Step};
use super::submit_rules::{
    Crossing, Cuts, Fate, back_span, crossing, fate, graphics_only, mark_of, note_closed, widen,
};
use super::write_back::{declared_writes, hand_back, read_backs};
use super::{
    COPY_BACK, ClearKeepingRoom, FINISHED, FastMap, FastSet, Host, HostList, SUBMISSION_US, bury,
    end_on_gpu_failure, enter_submit_guard, last_notes, note_submit_phase, submitter_stood,
    submitter_working,
};
use crate::cardzones::{Sending, SendingSlot};
use crate::perf_flags::opt_copy_batch;
use crate::queues::{self, COMPUTE, MAIN};
use crate::shadow::{self, Shadow};
use crate::submitzones::{self as zones, Place};
use crate::vmcalls::{self, SubmitPhase};
use crate::{allocators, bufobj, cardzones, heapfeed, slotfree, sparse};

#[cfg(feature = "diagnostics")]
use super::card_wait::wait_long;
#[cfg(feature = "diagnostics")]
use super::line::ReadWait;
#[cfg(feature = "diagnostics")]
use super::submit_rules::run_calls;
#[cfg(feature = "diagnostics")]
use super::{TIMESTAMP_SLOTS, timing};

type Lists = Vec<Option<ID3D12CommandList>>;

/// The runs of one submission, in the order the title submitted them.
type Runs<'r> = &'r [&'r HostList];

/// Visit plain refreshes for watch planning. Return whether any plain or
/// exact refresh exists, even if the visitor needs no kernel coverage.
fn scan_watch_steps(steps: &[Step], mut visit: impl FnMut(&Arc<Shadow>, usize, usize)) -> bool {
    let mut has_refresh = false;
    for step in steps {
        match step {
            Step::Refresh(copy, at, len, _) => {
                has_refresh = true;
                visit(copy, *at, at.saturating_add(*len));
            }
            Step::Exact(..) => has_refresh = true,
            _ => {}
        }
    }
    has_refresh
}

#[test]
fn d47_watch_flight_scan_includes_exact_and_unwatched_refreshes() {
    use super::StepSource;
    use super::fake_resource::key_copy;
    use crate::askwhy::{Ask, Who};

    let copy = key_copy(0x50_0000, 0x1_0000);
    let ask = Ask::sizeless(Who::Fill);
    let steps = [
        Step::UploadFill(0, 0, 8, StepSource::RootFill),
        Step::Exact(copy.clone(), 0x50_0010, 8, ask),
        Step::Refresh(copy.clone(), 0x50_0020, 16, ask),
        Step::TitleCopy(0, 0, 8, StepSource::RootFill),
    ];
    assert!(!scan_watch_steps(&steps[..1], |_, _, _| unreachable!()));
    assert!(scan_watch_steps(&steps[..2], |_, _, _| unreachable!()));
    assert!(copy.unwatched());
    let mut plain = Vec::new();
    assert!(scan_watch_steps(&steps[2..], |owner, start, end| {
        assert!(Arc::ptr_eq(owner, &copy));
        plain.push((start, end));
    }));
    assert_eq!(plain, [(0x50_0020, 0x50_0030)]);
}

/// What sending a submission ahead gives: the fence value behind each
/// group, the value behind the whole, the highest async-RT compute fence
/// launched up to this submission, and when it was sent (or the slot the
/// submit thread notes that in).
type Signals = (Vec<u64>, u64, u64, Sending, Option<Arc<SendingSlot>>);

/// A lock's value whether or not a holder panicked.
fn poisoned_too<T>(poison: PoisonError<T>) -> T {
    poison.into_inner()
}

thread_local! {
    /// The step batch of the submitting thread, kept between submissions
    /// for the room it has grown.
    static KEPT_BATCH: RefCell<Batch> = RefCell::new(Batch::default());
    /// Scratch of the write-watch asking: per host copy (by pointer) the
    /// span asked for, copies with in-flight shader writes (where live `finals`
    /// must remain journaled for `stale_why`), and the clipped spans for the watch.
    static ASKING: RefCell<(FastMap<usize, (usize, usize)>, FastSet<usize>, Vec<(usize, usize)>)> =
        RefCell::new((FastMap::default(), FastSet::default(), Vec::new()));
}

/// The command lists of one submission and how its calls are cut.
struct Bundle {
    /// In send order: per run its sync list, its prelude and its own list
    /// (each only if it has one), then the list of copies behind the runs
    /// and the compare of copies in the card's memory.
    lists: Lists,
    /// Parallel `1:1` raw `ID3D12CommandAllocator` COM pointer for every entry in `lists`
    /// (`0` if unknown), maintaining `list_allocators.len() == lists.len()`.
    list_allocators: Vec<usize>,
    /// The index in `lists` where each run's lists begin.
    starts: Vec<usize>,
    /// The layer's lists made for this submission that ride in its first
    /// call instead of going to the queue on their own.
    ahead: super::send_lists::AheadLists,
    cuts: Cuts,
    /// Ordered host-side async-RT launch & wait events attached to `lists` positions.
    rt_events: Vec<crate::pegasus_async::RtEvent>,
    /// Optional async-RT fence wait required before `ahead` (e.g., `card_before`
    /// or readback upload targeting a `Shadow` read by an earlier async-RT batch).
    pre_wait_rt: Option<u64>,
    /// Count of resource-write hazard waits added for telemetry.
    hazard_waits: u64,
    /// Deferred `Barrier()` + `finish_close()` jobs produced by `Host::gather`,
    /// finalized on `pegasus-submit` (async late graphics path) or synchronously
    /// before queue submission.
    deferred_closes: Vec<crate::pegasus_coalesce::DeferredClose>,
}

impl Bundle {
    fn for_runs(lists: usize) -> Bundle {
        Bundle {
            lists: Vec::with_capacity(lists * 2),
            list_allocators: Vec::with_capacity(lists * 2),
            starts: Vec::with_capacity(lists),
            ahead: super::send_lists::AheadLists::default(),
            cuts: Cuts::for_runs(lists),
            rt_events: Vec::new(),
            pre_wait_rt: None,
            hazard_waits: 0,
            deferred_closes: Vec::new(),
        }
    }

    #[inline]
    fn push_list(&mut self, list: Option<ID3D12CommandList>, allocator_raw: usize) {
        self.lists.push(list);
        self.list_allocators.push(allocator_raw);
    }

    /// Where a maker of layer lists puts them: here when they ride along,
    /// otherwise nowhere (the maker sends them itself).
    fn ahead_if(&mut self, ride: bool) -> super::send_lists::Ahead<'_> {
        if ride { Some(&mut self.ahead) } else { None }
    }

    /// Puts the lists that ride along in front of the submission's own,
    /// and moves the cuts and async-RT event positions to match.
    fn join_ahead(&mut self) {
        if self.ahead.is_empty() {
            debug_assert_eq!(self.lists.len(), self.list_allocators.len());
            return;
        }
        let front = self.ahead.len();
        let mut ahead = std::mem::take(&mut self.ahead);
        ahead.lists.append(&mut self.lists);
        self.lists = ahead.lists;
        ahead.allocators.append(&mut self.list_allocators);
        self.list_allocators = ahead.allocators;
        debug_assert_eq!(self.lists.len(), self.list_allocators.len());
        self.cuts.put_ahead(front);
        for ev in &mut self.rt_events {
            ev.shift(front);
        }
        for close in &mut self.deferred_closes {
            close.shift_index(front);
        }
    }
}

/// What a submission notes at its start for its end.
struct Opened {
    number: u64,
    host_queue: usize,
    ours: bool,
    /// Whether the submitting thread counted as working before.
    was_working: bool,
    /// When the preparing began and ended.
    prep_from: Instant,
    ready: Instant,
    /// Time inside the preparing spent waiting for flights to land.
    paused: Duration,
    /// Diagnostics: the wait for the submission lock and what came before
    /// the preparing, in microseconds.
    #[cfg(feature = "diagnostics")]
    before: (u64, u64),
}

/// Whether no flight on `line` may write what `runs` read.
fn reads_free<'r>(runs: &'r [&HostList]) -> impl Fn(&Line) -> bool + 'r {
    move |line| blocked_by(&line.written, &line.written_by_owner, runs, false).is_none()
}

/// The CPU fills of run `index` that wait for flights writing their bytes
/// ([`super::fills_on_card`]): if one is still in the air, the relay is waited
/// for until none is. Returns the time waited.
fn fills_landed(index: usize) -> Duration {
    let fill_spans: Vec<(usize, usize)> = CARD_PLAN.with(|planned| {
        let planned = planned.borrow();
        planned
            .values()
            .filter_map(|step| match *step {
                Planned::AfterLanding(run, start, end) if run == index => Some((start, end)),
                _ => None,
            })
            .collect()
    });
    if fill_spans.is_empty() {
        return Duration::ZERO;
    }
    let in_air = |now: &Line| {
        fill_spans
            .iter()
            .any(|&(start, end)| touches(&now.written, start, end))
    };
    if !in_air(&line()) {
        return Duration::ZERO;
    }
    let from = Instant::now();
    {
        let _relay = vmcalls::enter(SubmitPhase::RelayWaiting);
        relay_wait(WHY_READ, |now| !in_air(now));
    }
    let took = from.elapsed();
    FILL_LATE[1].fetch_add(1, Relaxed);
    FILL_LATE[2].fetch_add(took.as_micros() as u64, Relaxed);
    took
}

/// The names of the pipelines the runs used, once each.
fn pipeline_names(runs: Runs<'_>) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for run in runs {
        let used = run.pipelines.lock().unwrap_or_else(poisoned_too);
        names.extend(used.iter().map(|name| name.to_string()));
    }
    names
}

/// Phase 3B opt-in (`PEGASUS_FG_AUTO_ASYNC=1`): checks whether `runs[index]` (an eligible
/// pure-compute, non-opaque `CmdStream`) has at least one provably disjoint subsequent
/// graphics/direct list in `runs[index + 1..]` to overlap against on `AsyncRtEngine::queue`,
/// respects the `<= 2` cross-queue sync wave budget per frame, and records it onto a pooled
/// compute list slot.
fn try_offload_auto_async(
    run: &HostList,
    runs: Runs<'_>,
    index: usize,
) -> Option<(crate::pegasus_async::AsyncRtRecording, usize)> {
    if !crate::pegasus_async::auto_async_available() || index + 1 >= runs.len() {
        return None;
    }
    let fp = run.auto_async_footprint()?;
    let mut wait_at = index + 1;
    let mut overlapped_lists = 0usize;
    for (k, &next) in runs.iter().enumerate().skip(index + 1) {
        let next_rep = next.repeat();
        if std::ptr::eq(next, run)
            || next.is_compute()
            || next_rep.waits_first
            || next_rep.resubmitted
            || next.closes_at_write()
            || next.reads_rt()
            || next.async_rt.has_recording()
            || next.conflicts_with_async_footprint(&fp)
        {
            break;
        }
        if !next.given_back() && !next.is_gpu_empty() && !next.is_pure_barrier_only() {
            overlapped_lists += 1;
        }
        wait_at = k + 1;
    }
    if overlapped_lists == 0 {
        return None;
    }
    let frame_idx = crate::queue::presented();
    if !crate::pegasus_async::try_reserve_auto_async_slot(frame_idx) {
        return None;
    }
    match crate::pegasus_async::record_auto_async_stream(run, &fp) {
        Some(rec) => Some((rec, wait_at)),
        None => {
            crate::pegasus_async::refund_auto_async_slot(frame_idx);
            None
        }
    }
}

impl Host {
    /// Serves [`Host::execute`] and, with `sent_ahead`, the first half of
    /// [`Host::execute_late`]: prepares the lists and sends them to host
    /// queue `host_queue` (the graphics queue unless sent ahead), behind the
    /// flights `after` names. A submission sent ahead comes back with the
    /// submission lock still held and what is to be done once it has run;
    /// any other is run, waited for and finished here.
    pub(super) fn submit<'a>(
        &'a self,
        runs: Runs<'_>,
        sent_ahead: bool,
        ours: bool,
        host_queue: usize,
        title_after: [u64; 2],
    ) -> Option<(
        MutexGuard<'a, [u64; 2]>,
        pegasus_core::inquisitor::LockHoldGuard,
        Sent,
    )> {
        crate::inquisitor_bridge::ensure_thread_registered(
            pegasus_core::inquisitor::ThreadRole::MainRender,
        );
        let entry = enter_submit_guard();
        // Diagnostics: the fed heap's check names this host queue in its
        // lines (`crate::heapfeed::Reads::check`).
        #[cfg(feature = "diagnostics")]
        let _feeding = crate::heapfeed::Submitting::to(host_queue);
        let _stages = zones::submission();
        #[cfg(feature = "diagnostics")]
        let called_at = Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        let _begun = vmcalls::enter(SubmitPhase::Start);
        // One submission at a time from preparing to copy-back: the
        // snapshots and the ranges shaders write are kept per host copy.
        let mut held = {
            let _lock_stall =
                crate::stall_prof::scope(crate::stall_prof::StallBucket::QueueSubmitLock);
            let _wait_span = pegasus_core::inquisitor::span(
                pegasus_core::inquisitor::SpanKind::QueueLockWait,
                "HOST_SUBMIT_LOCK",
                runs.len() as u64,
            );
            let _lock_wait = pegasus_core::inquisitor::lock_wait_begin("HOST_SUBMIT_LOCK");
            self.submitted.lock().unwrap_or_else(poisoned_too)
        };
        let submit_lock_hold = pegasus_core::inquisitor::lock_acquired("HOST_SUBMIT_LOCK");
        let _inq_submit = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::QueueSubmit,
            "Host::submit",
            runs.len() as u64,
        );
        #[cfg(feature = "diagnostics")]
        let got_lock = Instant::now();
        zones::to(Place::Plan);
        let was_working = submitter_working(true);
        note_submit_phase(1, runs.len());
        self.clear_the_way(&mut held, runs, sent_ahead);
        zones::to(Place::Begin);
        let under_flights = sent_ahead && flying();
        // Slots that waited for a texture's host copy are made before the
        // lists that may read them run, O(ended) invalidated staged views are
        // reclaimed immediately, and the title's freed view slots whose lists
        // are done go back to its pool.
        crate::descriptor::make_waiting();
        crate::descriptor::stage::sweep_ended();
        slotfree::on_submission();
        let number = entry.advance_started();
        let (title_floor, setup) = self.take_place(&held, runs, host_queue, title_after);
        // The layer's lists made for this submission join its first call
        // when it is sent ahead on the graphics queue alone.
        let ride = sent_ahead
            && graphics_only(
                ours,
                host_queue,
                || self.signalled[COMPUTE].load(Acquire),
                crate::perf_flags::opt_coalesce_ecl,
            );
        let mut bundle = Bundle::for_runs(runs.len());
        // What the title's events upload into its texture objects
        // (`crate::texevents`, the video planes) goes first of all.
        self.object_send(number, bundle.ahead_if(ride));
        // The ranges shaders write are counted for this submission.
        crate::shadow::preparing(number);
        let prep_from = Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = (
            (got_lock - called_at).as_micros() as u64,
            (prep_from - got_lock).as_micros() as u64,
        );
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut steps = KEPT_BATCH.with(|kept| std::mem::take(&mut *kept.borrow_mut()));
        zones::to(Place::AskOnce);
        vmcalls::set(SubmitPhase::Prefetch);
        let mut paused = self.ask_watch(&mut held, runs, sent_ahead, under_flights);
        vmcalls::set(SubmitPhase::Refreshing);
        let mut notes = PreludeTally::default();
        paused += self.gather(
            runs,
            number,
            sent_ahead,
            ours,
            host_queue,
            &mut steps,
            &mut bundle,
            &mut notes,
        );
        // Textures the title reads at their raw address are copied out
        // (`crate::copyback`) once the lists that drew them have run.
        if !ours
            && let Some(copies) =
                crate::copyback::copy_list_behind(self, runs, number, &mut notes.moves)
        {
            let behind_alloc = runs
                .last()
                .map_or(0, |r| r.allocator_raw(super::BEHIND_SLOT));
            bundle.push_list(Some(copies), behind_alloc);
        }
        zones::to(Place::Flush);
        steps.flush();
        steps.recycle();
        KEPT_BATCH.with(|kept| *kept.borrow_mut() = steps);
        zones::to(Place::Snapshots);
        crate::watch::ask_once_end();
        vmcalls::set(SubmitPhase::Snapshotting);
        // The snapshots of what shaders may write, taken now that the
        // refreshes are done and before the lists reach the card.
        #[cfg(feature = "diagnostics")]
        let snapping = Instant::now();
        crate::shadow::take_snapshots();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::SnapshotUs,
            snapping.elapsed().as_micros() as u64,
        );
        vmcalls::set(SubmitPhase::BeforeCard);
        if sent_ahead && self.card_results_low() {
            let from = Instant::now();
            self.settle(&mut held, WHY_MOST);
            paused += from.elapsed();
        }
        self.uploads_ahead(
            runs,
            number,
            ride,
            &mut bundle.ahead,
            &mut bundle.pre_wait_rt,
        );
        zones::to(Place::CardBefore);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write runs behind them in the same call.
        let back = declared_writes(runs);
        let (card, queue_order) = self.card_before(
            runs,
            &back,
            sent_ahead,
            host_queue,
            if ride { Some(&mut bundle.ahead) } else { None },
            if ride {
                Some(&mut bundle.pre_wait_rt)
            } else {
                None
            },
        );
        if let Some(plan) = card.as_ref()
            && let Some(compare) = plan.compare_list.clone()
        {
            bundle.push_list(Some(compare), plan.compare_allocator());
        }
        let sends_later = self.sends_signal(&mut held, ride, bundle.ahead.len(), &bundle.rt_events);
        if !sent_ahead && host_queue == COMPUTE {
            let sends = self.sends_at.load(Acquire);
            if sends > 0 {
                self.order(host_queue, sends, queues::WHY_SEND);
            }
        }
        let opened = Opened {
            number,
            host_queue,
            ours,
            was_working,
            prep_from,
            ready: Instant::now(),
            paused,
            #[cfg(feature = "diagnostics")]
            before,
        };
        if sent_ahead {
            let crossing_notes = self.crossing_touch(
                &held,
                runs,
                card.as_ref(),
                notes,
                &opened,
                title_after,
                title_floor,
                setup,
            );
            let (held_out, sent) = self.send_ahead(
                held,
                runs,
                opened,
                bundle,
                card,
                back,
                queue_order,
                sends_later,
                crossing_notes,
            );
            return Some((held_out, submit_lock_hold, sent));
        }
        self.run_and_wait(held, runs, opened, bundle, card, back, queue_order, notes);
        drop(submit_lock_hold);
        None
    }

    /// What must land before anything of the submission is prepared. A
    /// submission that is waited for settles every flight; one sent ahead
    /// only the flights it cannot run beside, and if it only reads what
    /// they write, only until those have landed. Then the sweep.
    fn clear_the_way(&self, held: &mut [u64; 2], runs: Runs<'_>, sent_ahead: bool) {
        let _ctw_stall =
            crate::stall_prof::scope(crate::stall_prof::StallBucket::SubmitClearTheWay);
        // The card-side steps of a submission sent ahead are planned
        // against the flights in the air; any other has none.
        if sent_ahead {
            plan_card_side(runs);
        } else {
            CARD_PLAN.with(|planned| planned.borrow_mut().clear());
        }
        zones::to(Place::Blocked);
        let reason = if sent_ahead {
            late_blocked(runs)
        } else {
            Some(WHY_SYNC)
        };
        match reason {
            Some(WHY_READ) if sent_ahead => {
                #[cfg(feature = "diagnostics")]
                let reading = ReadWait::begin(runs);
                // Their copy-back's end is enough, not the card's other work.
                relay_wait(WHY_READ, reads_free(runs));
                #[cfg(feature = "diagnostics")]
                reading.end();
            }
            Some(reason) => self.settle(held, reason),
            None => {}
        }
        zones::to(Place::Sweep);
        self.sweep(held, sent_ahead);
    }

    /// The submission's place on its host queue against the other queue
    /// and the title's waits. Graphics work goes behind the compute flight
    /// the title asked for; work with setup lists goes behind everything
    /// submitted to either queue (on the compute queue that is done at
    /// [`Host::compute_waits`]). Returns the title's floor and whether a
    /// run has setup lists.
    fn take_place(
        &self,
        held: &[u64; 2],
        runs: Runs<'_>,
        host_queue: usize,
        title_after: [u64; 2],
    ) -> (u64, bool) {
        if host_queue == MAIN {
            self.order(MAIN, title_after[COMPUTE], queues::WAIT_FOR_TITLE);
        }
        let title_floor = self.title_ordered(host_queue, title_after);
        queues::submitted(host_queue);
        let setup = runs.iter().any(|run| run.repeat().waits_first);
        for run in runs {
            let rerun = run.repeat();
            if rerun.resubmitted {
                queues::repeated(host_queue, rerun.waits_first, rerun.did_work);
            }
        }
        if setup && host_queue == MAIN {
            if queues::narrow_untold_waits_enabled() && held[COMPUTE] <= title_after[COMPUTE] {
                queues::note_narrowed_wait();
            } else {
                self.order(MAIN, held[COMPUTE], queues::WHY_SETUP);
            }
        }
        (title_floor, setup)
    }

    /// One write-watch asking for everything the submission refreshes
    /// (`crate::watch::ask_once`): per host copy the span of the ranges its
    /// steps and its card-side steps read. When the asking shows that a
    /// card-side step must come off the plan, or the submission refreshes
    /// memory that flights may also write, flights land and the watch is
    /// asked again (their landing wrote title memory). Returns the time
    /// spent waiting for them.
    fn ask_watch(
        &self,
        held: &mut [u64; 2],
        runs: Runs<'_>,
        sent_ahead: bool,
        under_flights: bool,
    ) -> Duration {
        let key = |copy: &Arc<Shadow>| Arc::as_ptr(copy) as usize;
        ASKING.with(|scratch| {
            let (per_copy, pending_writes, asked_spans) = &mut *scratch.borrow_mut();
            per_copy.clear_keeping_room();
            pending_writes.clear_keeping_room();
            asked_spans.clear_keeping_room();
            let mut has_refresh = false;
            for run in runs {
                has_refresh |= scan_watch_steps(&run.deferred().copies, |copy, at, end| {
                    if copy.unwatched() || copy.clwb_covered() {
                        return;
                    }
                    if crate::direct_native::watch_exempt(at, end) {
                        crate::direct_native::note_watch_query_elided();
                        crate::native_book::note_watch_bypassed();
                        return;
                    }
                    let copy_key = key(copy);
                    if copy.writes_pending() {
                        pending_writes.insert(copy_key);
                    } else if copy.skip_partial_prefetch(at, end) {
                        return;
                    }
                    widen(per_copy, copy_key, at, end);
                });
            }
            CARD_PLAN.with(|planned| {
                let mut cover = |copy: &Arc<Shadow>, start: usize, end: usize| {
                    if !copy.unwatched() && !copy.clwb_covered() {
                        let copy_key = key(copy);
                        pending_writes.insert(copy_key);
                        widen(per_copy, copy_key, start, end);
                    }
                };
                for step in planned.borrow().values() {
                    match step {
                        Planned::Copy(from, _, at, len, _) => cover(from, *at, *at + *len),
                        Planned::Refresh(parts) => {
                            for (copy, start, end) in parts {
                                cover(copy, *start, *end);
                            }
                        }
                        Planned::Fill(copy, _, _, _, _, start, end) => cover(copy, *start, *end),
                        Planned::AfterLanding(..) => {}
                    }
                }
            });
            for (&copy_key, &(lo, hi)) in per_copy.iter() {
                let clip_finals = !pending_writes.contains(&copy_key);
                crate::direct_native::clip_watch_ask_span(lo, hi, clip_finals, asked_spans);
            }
            crate::watch::ask_once(asked_spans);
            let mut paused = Duration::ZERO;
            // A card-side step whose source the title wrote under the
            // flights' writes is off the plan; if that blocks the
            // submission now, it gets the wait it would have had.
            if sent_ahead && recheck_plan() && late_blocked(runs) == Some(WHY_READ) {
                let from = Instant::now();
                {
                    let _relay = vmcalls::enter(SubmitPhase::RelayWaiting);
                    relay_wait(WHY_READ, reads_free(runs));
                }
                let took = from.elapsed();
                CARD_ORDER[7].fetch_add(took.as_micros() as u64, Relaxed);
                paused += took;
                crate::watch::ask_once(asked_spans);
            }
            // The title wrote memory a flight's shaders may write too, and
            // this submission refreshes it: the flights land first, and
            // their copy-back is seen by the other copies.
            if under_flights && has_refresh && stale_under_flights(runs) {
                let from = Instant::now();
                self.settle(held, WHY_STALE);
                paused += from.elapsed();
                crate::watch::ask_once(asked_spans);
            }
            paused
        })
    }

    /// Each run's steps, then its lists into `bundle`; per run the group
    /// cut is placed. Returns the time spent waiting for flights.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &self,
        runs: Runs<'_>,
        number: u64,
        sent_ahead: bool,
        ours: bool,
        host_queue: usize,
        steps: &mut Batch,
        bundle: &mut Bundle,
        notes: &mut PreludeTally,
    ) -> Duration {
        let mut paused = Duration::ZERO;
        let fills_wait = CARD_PLAN.with(|planned| {
            planned
                .borrow()
                .values()
                .any(|step| matches!(step, Planned::AfterLanding(..)))
        });
        let coalesce_on = crate::perf_flags::opt_coalesce_lists()
            && sent_ahead
            && !ours
            && !crate::pix::capturing()
            && !crate::diag_snapshot::is_recording();
        let coalesce_v2 = coalesce_on && crate::perf_flags::opt_coalesce_v2();
        let auto_async_on =
            coalesce_v2 && host_queue == MAIN && pegasus_framegraph::auto_async_enabled();
        struct OpenPending<'a> {
            list: Option<&'a HostList>,
            native_prefix: bool,
            segments: Vec<crate::pegasus_coalesce::ReplaySegment>,
            barriers: crate::pegasus_coalesce::BarrierBatch,
            merged_cmds: usize,
            merged_streams: usize,
        }
        impl<'a> OpenPending<'a> {
            fn flush(&mut self, bundle: &mut Bundle) {
                if let Some(open) = self.list.take() {
                    open.coalesce.set_deferred_close(false);
                    let segments = std::mem::take(&mut self.segments);
                    let barriers = std::mem::take(&mut self.barriers);
                    let list_index = bundle.lists.len();
                    bundle
                        .deferred_closes
                        .push(crate::pegasus_coalesce::DeferredClose::new(
                            open,
                            list_index,
                            self.native_prefix,
                            segments,
                            barriers,
                        ));
                    bundle.push_list(open.list.cast().ok(), open.allocator_raw(super::LIST_SLOT));
                    crate::pegasus_coalesce::note_submitted_title_list();
                } else {
                    self.segments.clear();
                    self.barriers.clear();
                }
                self.native_prefix = false;
                self.merged_cmds = 0;
                self.merged_streams = 0;
            }
        }
        impl Drop for OpenPending<'_> {
            fn drop(&mut self) {
                if let Some(open) = self.list.take() {
                    crate::pegasus_coalesce::DeferredClose::new(
                        open,
                        0,
                        self.native_prefix,
                        std::mem::take(&mut self.segments),
                        std::mem::take(&mut self.barriers),
                    )
                    .finish();
                }
            }
        }
        let mut pending_open = OpenPending {
            list: None,
            native_prefix: false,
            segments: Vec::new(),
            barriers: crate::pegasus_coalesce::BarrierBatch::default(),
            merged_cmds: 0,
            merged_streams: 0,
        };
        let prelude_split_armed = sent_ahead
            && !ours
            && host_queue == MAIN
            && self.signalled[COMPUTE].load(Acquire) > 0
            && queues::graphics_prelude_split_enabled();
        let mut prelude_split_done = false;
        let mut in_submit_rt_reads: Vec<crate::pegasus_async::ResourceRange> = Vec::new();
        let mut pending_auto_async_wait_at: Option<usize> = None;
        for (index, run) in runs.iter().enumerate() {
            let (run_draws, run_dispatches) = run.take_recorded_counts();
            crate::draw::record_submitted_counts(run_draws, run_dispatches);
            zones::to(Place::Steps);
            if fills_wait {
                paused += fills_landed(index);
            }
            let (had_deferred, has_gpu_deferred) = run.run_deferred_classified(steps);
            zones::to(Place::Preludes);
            bundle.starts.push(bundle.lists.len());
            let rerun = run.repeat();
            if pending_auto_async_wait_at.is_some_and(|at| {
                index >= at || rerun.waits_first || run.closes_at_write() || run.reads_rt()
            }) {
                pending_open.flush(bundle);
                bundle.rt_events.push(crate::pegasus_async::RtEvent::Wait {
                    pos: bundle.lists.len(),
                    target: crate::pegasus_async::RtWaitTarget::AllPending,
                });
                pending_auto_async_wait_at = None;
            }
            let async_rec = if !rerun.resubmitted {
                run.async_rt.take_ready()
            } else {
                None
            };
            let had_async_rec = async_rec.is_some();
            if rerun.resubmitted
                && rerun.waits_first
                && let Some((sync, sync_alloc)) = self.sync_list(number, host_queue == COMPUTE)
            {
                pending_open.flush(bundle);
                bundle.push_list(Some(sync), sync_alloc);
            }
            if let Some(prelude) = run.prelude(notes) {
                pending_open.flush(bundle);
                bundle.push_list(Some(prelude), run.allocator_raw(super::PRELUDE_SLOT));
            }
            // Capture the end of any leading sync/prelude prefix on run 0 so we can split
            // it into its own initial group before main graphics drawlists execute.
            let leading_prelude_end = if index == 0 && prelude_split_armed && !prelude_split_done {
                bundle.lists.len()
            } else {
                0
            };
            if let Some(rec) = async_rec {
                pending_open.flush(bundle);
                for &(res, start, end) in &rec.read_ranges {
                    crate::pegasus_async::push_merged_range(
                        &mut in_submit_rt_reads,
                        res,
                        start,
                        end,
                    );
                }
                bundle
                    .rt_events
                    .push(crate::pegasus_async::RtEvent::Launch {
                        pos: bundle.lists.len(),
                        rec,
                    });
            }
            let reads_rt = run.reads_rt();
            if reads_rt {
                // Attach Frame N's live TLAS dependencies in strict submission order
                // (protects both async-RT and non-async-RT hardware when LPT or parallel
                // workers finish recording lighting/water before phase_78 publishes TLAS N).
                crate::rt::attach_live_top_keeps(run);
            }
            if !rerun.resubmitted && had_async_rec {
                for addr in run.tlas_builds() {
                    crate::rt::note_gpu_built_tlas(addr);
                }
            }
            if crate::pegasus_async::is_active() {
                let waits_first = rerun.waits_first;
                let written_ranges = if !reads_rt && !waits_first {
                    run.async_rt.written_ranges()
                } else {
                    Vec::new()
                };
                let intra_hazard = !written_ranges.is_empty()
                    && crate::pegasus_async::find_range_overlap(
                        &in_submit_rt_reads,
                        &written_ranges,
                    )
                    .is_some();
                if reads_rt || waits_first || intra_hazard {
                    pending_open.flush(bundle);
                    let pos = bundle.lists.len();
                    bundle.rt_events.push(crate::pegasus_async::RtEvent::Wait {
                        pos,
                        target: crate::pegasus_async::RtWaitTarget::AllPending,
                    });
                    if intra_hazard && !reads_rt && !waits_first {
                        bundle.hazard_waits += 1;
                    }
                } else if let Some(hazard) =
                    crate::pegasus_async::hazard_fence_for_ranges(&written_ranges)
                {
                    pending_open.flush(bundle);
                    let pos = bundle.lists.len();
                    bundle.rt_events.push(crate::pegasus_async::RtEvent::Wait {
                        pos,
                        target: crate::pegasus_async::RtWaitTarget::Fence(hazard),
                    });
                    bundle.hazard_waits += 1;
                }
            }
            cardzones::layers_before(index, host_queue);
            let closes_at_write = run.closes_at_write();
            let async_only_shell = had_async_rec
                && !ours
                && !closes_at_write
                && !rerun.resubmitted
                && !crate::pix::capturing()
                && run.records_for_title()
                && run.is_direct_gpu_empty();
            let effective_steps = if async_only_shell {
                false
            } else if coalesce_on && !closes_at_write {
                has_gpu_deferred
            } else {
                had_deferred
            };
            let destiny = if async_only_shell && !run.given_back() {
                Fate::LeftOut
            } else {
                fate(
                    run.given_back(),
                    ours,
                    effective_steps,
                    crate::perf_flags::opt_skip_untouched_lists,
                    crate::pix::capturing,
                    || run.records_for_title(),
                    || run.skippable_after_steps(),
                )
            };
            match destiny {
                // Given back with nothing recorded since: its allocator
                // may have been reset, so it is not run.
                Fate::GivenBack => allocators::count_empty_skip(),
                // An empty (or zero-GPU CPU-write-only under coalescing) title
                // list stays out of the call; the run still lands its CPU writes
                // and has its allocator reset as usual.
                Fate::LeftOut => {
                    if had_deferred {
                        crate::pegasus_coalesce::note_skipped_write_only();
                    }
                    #[cfg(feature = "diagnostics")]
                    allocators::count_untouched_skip();
                    run.finish_close_discard();
                    crate::hudless::submitted(run.hudless_taken());
                }
                Fate::Runs => {
                    if reads_rt
                        && let Some((init_list, init_alloc)) =
                            self.init_pending_tlases_list(number, host_queue == COMPUTE, run)
                    {
                        pending_open.flush(bundle);
                        bundle.push_list(Some(init_list), init_alloc);
                    }
                    if !rerun.resubmitted {
                        for addr in run.tlas_builds() {
                            crate::rt::note_gpu_built_tlas(addr);
                        }
                    }
                    if coalesce_on
                        && run.records_for_title()
                        && !has_gpu_deferred
                        && !rerun.resubmitted
                        && !closes_at_write
                        && let Some(open) = pending_open.list
                        && open.is_compute() == run.is_compute()
                        && run.is_pure_barrier_only()
                    {
                        // Fold this `BARRIER_ONLY` title list directly onto the tail of
                        // the preceding lazy-open command list, eliminating a D3D12 list
                        // submission while keeping exact texture layout order and lifetimes.
                        run.layouts_submitted();
                        run.coalesce.fold_into_segments(
                            &mut pending_open.barriers,
                            &mut pending_open.segments,
                        );
                        run.finish_close_discard();
                        crate::pegasus_coalesce::note_folded_barrier_list();
                        crate::hudless::submitted(run.hudless_taken());
                    } else if auto_async_on
                        && pending_auto_async_wait_at.is_none()
                        && run.records_for_title()
                        && !has_gpu_deferred
                        && !rerun.resubmitted
                        && !closes_at_write
                        && !had_async_rec
                        && !run.is_compute()
                        && !run.reads_rt()
                        && run.hudless_copy() == 0
                        && run.coalesce.is_stream_capturing()
                        && run.coalesce.is_deferred_open()
                        && run.coalesce.is_auto_async_compute_eligible()
                        && let Some((rec, wait_at)) = try_offload_auto_async(run, runs, index)
                    {
                        // Phase 3B opt-in (`PEGASUS_FG_AUTO_ASYNC=1`): offload eligible pure-compute
                        // wave onto `AsyncRtEngine::queue` (never `Host::queues[COMPUTE]`, keeping
                        // `signalled[COMPUTE] == 0`) overlapped against disjoint `MAIN` graphics work.
                        pending_open.flush(bundle);
                        in_submit_rt_reads.extend_from_slice(&rec.read_ranges);
                        bundle
                            .rt_events
                            .push(crate::pegasus_async::RtEvent::Launch {
                                pos: bundle.lists.len(),
                                rec,
                            });
                        pending_auto_async_wait_at = Some(wait_at);
                        run.layouts_submitted();
                        run.finish_close_discard();
                        crate::hudless::submitted(run.hudless_taken());
                    } else if coalesce_v2
                        && run.records_for_title()
                        && !rerun.resubmitted
                        && !closes_at_write
                        && run.coalesce.is_stream_capturing()
                        && run.coalesce.is_deferred_open()
                        && let Some(open) = pending_open.list
                        && open.is_compute() == run.is_compute()
                        && crate::pegasus_coalesce::can_merge_stream_effective(
                            pending_open.merged_cmds,
                            run.coalesce.stream_cmd_count(),
                            pending_open.merged_streams,
                        )
                    {
                        // Coalesce 2.0: merge this micro-stream title list onto the preceding
                        // open host list, flushing any accumulated tail barriers as an ordered
                        // `ReplaySegment::Barriers` first so barrier order stays 100% exact.
                        if !pending_open.barriers.is_empty() {
                            let flushed = std::mem::take(&mut pending_open.barriers);
                            pending_open
                                .segments
                                .push(crate::pegasus_coalesce::ReplaySegment::Barriers(flushed));
                        }
                        run.layouts_submitted();
                        crate::hudless::submitted(run.hudless_taken());
                        pending_open.segments.push(
                            crate::pegasus_coalesce::ReplaySegment::Stream {
                                source: std::ptr::from_ref(run),
                                merged: true,
                            },
                        );
                        pending_open.merged_cmds += run.coalesce.stream_cmd_count();
                        pending_open.merged_streams += 1;
                        run.finish_close_discard();
                        crate::pegasus_coalesce::note_merged_stream_list();
                        if crate::direct_native::enabled() {
                            crate::direct_native::note_merged_micro_list();
                        }
                    } else {
                        pending_open.flush(bundle);
                        if bundle.deferred_closes.iter().any(|c| c.matches(run)) {
                            crate::pegasus_coalesce::DeferredClose::finish_all(std::mem::take(
                                &mut bundle.deferred_closes,
                            ));
                        }
                        // Its title barriers are counted as run: the texture
                        // layouts they leave hold from here.
                        run.layouts_submitted();
                        // Frame generation takes the colour without the
                        // interface this list copied (`crate::hudless`).
                        crate::hudless::submitted(run.hudless_taken());
                        let deferred =
                            coalesce_on && run.coalesce.is_deferred_open() && !closes_at_write;
                        if run.direct_submission(deferred) {
                            crate::direct_native::RecordingEvent::Submitted.note();
                        }
                        if deferred {
                            let is_stream = run.coalesce.is_stream_capturing();
                            pending_open.list = Some(run);
                            pending_open.native_prefix = !is_stream;
                            if is_stream {
                                pending_open.segments.push(
                                    crate::pegasus_coalesce::ReplaySegment::Stream {
                                        source: std::ptr::from_ref(run),
                                        merged: false,
                                    },
                                );
                                pending_open.merged_cmds = run.coalesce.stream_cmd_count();
                                pending_open.merged_streams = 1;
                            } else {
                                let direct_cmds = run.effective_materialized_cmds();
                                pending_open.merged_cmds = direct_cmds;
                                pending_open.merged_streams = usize::from(direct_cmds > 0);
                            }
                        } else {
                            if run.coalesce.is_stream_capturing() {
                                run.materialize_stream();
                            }
                            run.finish_close();
                            bundle.push_list(
                                run.list.cast().ok(),
                                run.allocator_raw(super::LIST_SLOT),
                            );
                            if run.records_for_title() {
                                crate::pegasus_coalesce::note_submitted_title_list();
                            }
                        }
                    }
                }
            }
            // Graphics prelude split: when async compute is active and run 0 emitted
            // leading sync/prelude list(s) ahead of its own main graphics drawlist,
            // close group 0 right after the prelude prefix BEFORE `bundle.cuts.placed`
            // assigns run 0's group (so run 0's bottom-of-pipe writes stay on the
            // post-drawlist signal while waiting compute overlaps earlier).
            if should_split_graphics_prelude(
                prelude_split_armed && !prelude_split_done,
                leading_prelude_end,
                bundle.lists.len() + usize::from(pending_open.list.is_some()),
                !bundle.cuts.ends.is_empty(),
                !bundle.rt_events.is_empty(),
            ) {
                bundle.cuts.ends.push(leading_prelude_end);
                prelude_split_done = true;
                queues::note_prelude_split();
            }
            // A list ending at a bottom-of-pipe write a queue may wait for
            // closes a group: the fence is signalled right behind it.
            let closes_group = sent_ahead && closes_at_write;
            if closes_group {
                pending_open.flush(bundle);
            }
            bundle.cuts.placed(bundle.lists.len(), closes_group);
        }
        pending_open.flush(bundle);
        if pending_auto_async_wait_at.take().is_some() {
            bundle.rt_events.push(crate::pegasus_async::RtEvent::Wait {
                pos: bundle.lists.len(),
                target: crate::pegasus_async::RtWaitTarget::AllPending,
            });
        }
        paused
    }

    /// The uploads that go ahead of the submission's lists: the pieces,
    /// the buffer objects used under an open write lock, the small and fed
    /// heap copies (signalled on the copy queue at once), the title's
    /// texture events, and the tile mappings of reserved buffers.
    fn uploads_ahead(
        &self,
        runs: Runs<'_>,
        number: u64,
        ride: bool,
        ahead: &mut super::send_lists::AheadLists,
        pre_wait_rt: &mut Option<u64>,
    ) {
        // Without copy batching the pieces go on their own here; with it
        // they go with the small sends.
        if !opt_copy_batch() {
            zones::to(Place::PiecesSend);
            self.pieces_send_with_rt(
                number,
                if ride { Some(&mut *ahead) } else { None },
                if ride { Some(&mut *pre_wait_rt) } else { None },
            );
        }
        // A buffer object some list used while the title still held a
        // write lock on it: its present bytes are uploaded before this
        // submission, matching what the console's GPU would read.
        for run in runs {
            #[cfg(feature = "diagnostics")]
            crate::barriers::submitted(run);
            let opened = run.take_open_uses();
            for object in opened.iter() {
                if !object.still_in_class() {
                    continue;
                }
                bufobj::lock_event(object);
                let written = crate::shadow::object_written(object);
                if let bufobj::LockClose::SentUp = written {
                    bufobj::sent_at_submission(object.bytes as u64);
                }
            }
            #[cfg(feature = "diagnostics")]
            if !opened.is_empty() {
                bufobj::submitting(opened);
            }
        }
        #[cfg(feature = "diagnostics")]
        bufobj::check::rehash_unlocked();
        zones::to(Place::SmallSend);
        if opt_copy_batch() {
            self.small_and_heap_send_with_rt(
                number,
                if ride { Some(&mut *ahead) } else { None },
                if ride { Some(pre_wait_rt) } else { None },
            );
        } else {
            if shadow::owned_uploads_pending() {
                self.small_send(number);
            }
            // The fed heap's copies (`crate::heapfeed`), from any thread;
            // the lists go behind them ([`Host::behind_copies`]).
            if heapfeed::copies_waiting() {
                heapfeed::send(self, number);
            }
        }
        self.signal_copy_work();
        zones::to(Place::TextureSend);
        self.texture_send(number, if ride { Some(&mut *ahead) } else { None });
        sparse::send(self);
    }

    /// What the lists of a submission sent ahead touch, kept with its
    /// flight for the other queue's work, and the waits that order them
    /// behind the other queue's flights they need. Worked out now when it
    /// is needed now ([`crossing`]), otherwise later from `notes`.
    #[allow(clippy::too_many_arguments)]
    fn crossing_touch(
        &self,
        held: &[u64; 2],
        runs: Runs<'_>,
        card: Option<&CardPlan>,
        notes: PreludeTally,
        opened: &Opened,
        title_after: [u64; 2],
        title_floor: u64,
        setup: bool,
    ) -> LazyTouch {
        // Every signal of a host queue is made under the submission lock,
        // so the next value on this queue is this submission's first.
        let first = held[opened.host_queue];
        let graphics = opened.host_queue == MAIN;
        let other = if graphics { COMPUTE } else { MAIN };
        let way = crossing(opened.ours, graphics, || {
            if other == COMPUTE && self.signalled[COMPUTE].load(Acquire) == 0 {
                return false;
            }
            self.has_flights(other, title_floor)
        });
        if !way.built_now() {
            if way == Crossing::ComputeBlind {
                self.compute_waits(None, title_after[MAIN], title_floor, setup);
            }
            return LazyTouch::later(notes, first);
        }
        let crossing_notes = Box::new(QueueReach::of(runs, card, &notes, first));
        if way == Crossing::Graphics {
            self.graphics_lists(&crossing_notes, title_floor);
        } else {
            self.compute_waits(Some(&crossing_notes), title_after[MAIN], title_floor, setup);
        }
        LazyTouch::Built(crossing_notes)
    }

    /// Sends a submission ahead: its lists go to the queue (on the submit
    /// thread when the graphics queue works alone), and what the relay
    /// needs when it lands comes back with the submission lock.
    #[allow(clippy::too_many_arguments)]
    fn send_ahead<'a>(
        &self,
        mut held: MutexGuard<'a, [u64; 2]>,
        runs: Runs<'_>,
        opened: Opened,
        mut bundle: Bundle,
        card: Option<CardPlan>,
        back: Vec<Declared>,
        queue_order: Option<MutexGuard<'static, u64>>,
        sends_later: bool,
        crossing_notes: LazyTouch,
    ) -> (MutexGuard<'a, [u64; 2]>, Sent) {
        let host_queue = opened.host_queue;
        zones::to(Place::Execute);
        bundle.join_ahead();
        let handed_on = graphics_only(
            opened.ours,
            host_queue,
            || self.signalled[COMPUTE].load(Acquire),
            crate::perf_flags::opt_async_submit,
        );
        let (marks, fence, async_rt_fence, sent_when, sent_slot) = if handed_on {
            self.hand_on(&mut held, host_queue, &mut bundle, sends_later, queue_order)
        } else {
            self.send_from_here(&mut held, host_queue, &mut bundle, sends_later, queue_order)
        };
        zones::to(Place::After);
        let mut closures: Vec<Closed> = Vec::new();
        let mut read_spans: Vec<(usize, usize)> = Vec::new();
        let mut end_writes = Vec::new();
        for (run, &group) in runs.iter().zip(bundle.cuts.groups()) {
            {
                let shut = run.card_closed.lock().unwrap_or_else(poisoned_too);
                for (copy, at, len, from) in shut.iter() {
                    note_closed(&mut closures, copy, (*at, *at + *len), from);
                }
            }
            // Each write counts from the signal behind its run's group.
            let signal = mark_of(&marks, group, fence);
            let deferred = run.deferred();
            for &(_, at, shape) in &deferred.backs {
                read_spans.extend(back_span(at, shape));
            }
            for &(addr, value, size) in &deferred.writes {
                end_writes.push((addr, value, size, signal));
            }
        }
        let preparing = (opened.ready - opened.prep_from).saturating_sub(opened.paused);
        SUBMISSION_US[0].fetch_add(preparing.as_micros() as u64, Relaxed);
        note_submit_phase(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(opened.before.0, opened.before.1);
        let sent = Sent {
            number: opened.number,
            queue: host_queue,
            fence,
            async_rt_fence,
            card,
            back,
            closed: closures,
            backs: read_spans,
            writes: end_writes,
            touch: Some(crossing_notes),
            layers: cardzones::layers_sent(runs.len(), host_queue),
            sent_at: sent_when,
            sent_slot,
        };
        submitter_working(opened.was_working);
        (held, sent)
    }

    /// A submission sent ahead handed to the `pegasus-submit` thread: its
    /// fence values and `SubmitOp` stream are planned here, the queue's
    /// signalled value set, and the packet queued (sent from here if the
    /// thread will not take it).
    fn hand_on(
        &self,
        held: &mut [u64; 2],
        host_queue: usize,
        bundle: &mut Bundle,
        sends_later: bool,
        queue_order: Option<MutexGuard<'static, u64>>,
    ) -> Signals {
        bundle.cuts.within(bundle.lists.len());
        let ends = std::mem::take(&mut bundle.cuts.ends);
        let copy_wait = self.take_copy_wait(host_queue);
        let (mut ops, marks, whole, max_rt_fence) = crate::pegasus_async::plan_submission(
            bundle.lists.len(),
            &ends,
            bundle.pre_wait_rt.take(),
            std::mem::take(&mut bundle.rt_events),
            copy_wait,
            &mut held[host_queue],
            bundle.hazard_waits,
        );
        // Group-ahead coalescing (`PEGASUS_GROUP_AHEAD=1`, default ON): non-blockingly peek
        // ahead across adjacent micro-groups in this graphics-only submission and fuse them
        // into one `ExecuteCommandLists` whenever no cross-queue fence/RT barrier lies between.
        if group_ahead_enabled() {
            let coalesced;
            (ops, coalesced) = coalesce_group_ahead_submit_ops(ops, true);
            if coalesced > 0 {
                STAT_GROUP_AHEAD_COALESCED.fetch_add(coalesced as u64, Relaxed);
            }
        }
        // This core's write-combined stores are flushed before the thread
        // takes over.
        let flush_wc = crate::bar_memory::direct_feed().is_active();
        if flush_wc {
            crate::bar_memory::flush_wc();
        }
        let slot = cardzones::times().then(|| Arc::new(cardzones::SendingSlot::new()));
        debug_assert_eq!(bundle.lists.len(), bundle.list_allocators.len());
        let mut all_lists = std::mem::take(&mut bundle.lists);
        let mut all_allocs = std::mem::take(&mut bundle.list_allocators);
        let mut all_closes = std::mem::take(&mut bundle.deferred_closes);

        // Early-submit (`PEGASUS_EARLY_SUBMIT=1`, default ON): flush finished independent
        // command-list groups immediately from render hand-on instead of holding earlier
        // groups behind later ones, strictly preserving fence/signal and DeferredClose order.
        let min_first_split_list = if all_closes.is_empty() {
            0
        } else {
            // Find the lowest `list_end` covering all `deferred_closes` (which carry 0-based
            // indices relative to packet 0's `lists` slice).
            let mut end = 0;
            while end < all_lists.len()
                && crate::pegasus_coalesce::DeferredClose::slice_end_before(&all_closes, 0, end)
                    < all_closes.len()
            {
                end += 1;
            }
            end
        };
        let group_splits = if early_submit_enabled() {
            plan_early_submit_splits(&ops, all_lists.len(), min_first_split_list)
        } else {
            Vec::new()
        };

        if group_splits.len() <= 1 {
            self.signalled[host_queue].store(whole, Release);
            if sends_later {
                self.sends_at.store(whole, Release);
            }
            let packet = crate::pegasus_submit::SubmitPacket {
                queue: host_queue,
                lists: all_lists,
                list_allocators: all_allocs,
                deferred_closes: all_closes,
                ops,
                final_fence: whole,
                copy_wait,
                deferred_sends: sends_later,
                flush_wc,
                sent_slot: slot.clone(),
            };
            if let Err(refused) = crate::pegasus_submit::enqueue(packet) {
                self.execute_async_packet(refused, false);
            }
        } else {
            let num_packets = group_splits.len();
            STAT_EARLY_SUBMIT_FLUSHES.fetch_add((num_packets - 1) as u64, Relaxed);
            let mut ops_iter = ops.into_iter();
            let mut list_cursor = 0usize;
            for (pkt_idx, split) in group_splits.into_iter().enumerate() {
                let is_first = pkt_idx == 0;
                let is_last = pkt_idx + 1 == num_packets;
                let take_lists = split.list_end.saturating_sub(list_cursor);
                let pkt_lists: Vec<_> = all_lists.drain(..take_lists).collect();
                let pkt_allocs: Vec<_> = all_allocs.drain(..take_lists).collect();
                let pkt_closes = if is_first {
                    std::mem::take(&mut all_closes)
                } else {
                    Vec::new()
                };
                let mut pkt_ops = Vec::with_capacity(split.op_count);
                for _ in 0..split.op_count {
                    if let Some(mut op) = ops_iter.next() {
                        if let crate::pegasus_async::SubmitOp::MainExec(ref mut r) = op {
                            r.start -= list_cursor;
                            r.end -= list_cursor;
                        }
                        pkt_ops.push(op);
                    }
                }
                list_cursor = split.list_end;
                let pkt_fence = if is_last { whole } else { split.final_fence };
                self.signalled[host_queue].store(pkt_fence, Release);
                if is_last && sends_later {
                    self.sends_at.store(whole, Release);
                }
                let packet = crate::pegasus_submit::SubmitPacket {
                    queue: host_queue,
                    lists: pkt_lists,
                    list_allocators: pkt_allocs,
                    deferred_closes: pkt_closes,
                    ops: pkt_ops,
                    final_fence: pkt_fence,
                    copy_wait: if is_first { copy_wait } else { None },
                    deferred_sends: is_last && sends_later,
                    flush_wc: is_first && flush_wc,
                    sent_slot: if is_first { slot.clone() } else { None },
                };
                if let Err(refused) = crate::pegasus_submit::enqueue(packet) {
                    self.execute_async_packet(refused, false);
                }
            }
        }
        drop(queue_order);
        (
            marks,
            whole,
            max_rt_fence,
            cardzones::Sending::default(),
            slot,
        )
    }

    /// A submission sent ahead sent to its queue from this thread, in its
    /// planned `SubmitOp` groups, each followed by its signal.
    fn send_from_here(
        &self,
        held: &mut [u64; 2],
        host_queue: usize,
        bundle: &mut Bundle,
        sends_later: bool,
        queue_order: Option<MutexGuard<'static, u64>>,
    ) -> Signals {
        let signalled = zones::host(|| -> windows::core::Result<(Vec<u64>, u64, u64)> {
            // One sender at a time between this and the compute lists or
            // the relay's fetch ([`Host::queue_behind_fetch`]).
            let _turn = self.compute_turn(host_queue);
            // A group that would end with the last list is the call itself.
            bundle.cuts.within(bundle.lists.len());
            // Behind every copy sent to the copy queue so far, from any
            // thread: the lists may read what any of them copies.
            if crate::bar_memory::direct_feed().is_active() {
                crate::bar_memory::flush_wc();
            }
            let copy_wait = self.take_copy_wait(host_queue);
            if let Some(copies) = copy_wait {
                // SAFETY: reads the fence's completed value.
                if unsafe { self.copy_fence.GetCompletedValue() } < copies {
                    crate::pegasus_submit::drain();
                    // SAFETY: our queue and copy fence.
                    unsafe { self.queues[host_queue].Wait(&self.copy_fence, copies) }?;
                    super::COPY_WAITS[1].fetch_add(1, Relaxed);
                    cardzones::behind(host_queue, cardzones::WAIT_COPY);
                }
            }
            let (mut ops, marks, whole, max_rt_fence) = crate::pegasus_async::plan_submission(
                bundle.lists.len(),
                &bundle.cuts.ends,
                bundle.pre_wait_rt.take(),
                std::mem::take(&mut bundle.rt_events),
                copy_wait,
                &mut held[host_queue],
                bundle.hazard_waits,
            );
            if group_ahead_enabled() {
                let no_cross_compute =
                    host_queue == MAIN && self.signalled[COMPUTE].load(Acquire) == 0;
                let coalesced;
                (ops, coalesced) = coalesce_group_ahead_submit_ops(ops, no_cross_compute);
                if coalesced > 0 {
                    STAT_GROUP_AHEAD_COALESCED.fetch_add(coalesced as u64, Relaxed);
                }
            }
            if !bundle.deferred_closes.is_empty() {
                crate::pegasus_coalesce::DeferredClose::finish_all(std::mem::take(
                    &mut bundle.deferred_closes,
                ));
            }
            self.execute_ops_sync(host_queue, &bundle.lists, ops)?;
            Ok((marks, whole, max_rt_fence))
        });
        drop(queue_order);
        self.card_sent(host_queue);
        if self.messages.is_some() {
            self.log_messages();
        }
        let (marks, whole, max_rt_fence) = signalled.unwrap_or_else(|why| {
            end_on_gpu_failure(format_args!(
                "a submission sent ahead could not be followed by a signal ({why})"
            ))
        });
        if sends_later {
            self.sends_at.store(whole, Release);
        }
        (marks, whole, max_rt_fence, cardzones::sent_at(), None)
    }

    /// A submission that is waited for: its lists run (each run on its own
    /// with diagnostics timing), the card is waited for, a removed device
    /// fails the layer, and what the shaders wrote and the bottom-of-pipe
    /// writes go back to the title before the submission lock is let go.
    #[allow(clippy::too_many_arguments)]
    fn run_and_wait(
        &self,
        mut held: MutexGuard<'_, [u64; 2]>,
        runs: Runs<'_>,
        opened: Opened,
        mut bundle: Bundle,
        card: Option<CardPlan>,
        back: Vec<Declared>,
        queue_order: Option<MutexGuard<'static, u64>>,
        notes: PreludeTally,
    ) {
        let (number, host_queue) = (opened.number, opened.host_queue);
        zones::to(Place::Sync);
        note_submit_phase(2, runs.len());
        vmcalls::set(SubmitPhase::CardRun);
        // Behind every copy the copy queue was sent so far.
        self.behind_copies(host_queue);
        if !bundle.deferred_closes.is_empty() {
            crate::pegasus_coalesce::DeferredClose::finish_all(std::mem::take(
                &mut bundle.deferred_closes,
            ));
        }
        if !bundle.rt_events.is_empty() {
            bundle.join_ahead();
            let (ops, _, whole, _) = crate::pegasus_async::plan_submission(
                bundle.lists.len(),
                &[],
                bundle.pre_wait_rt.take(),
                std::mem::take(&mut bundle.rt_events),
                // A launch at zero can precede the first main signal after
                // behind_copies. RT needs its own already-signalled producer.
                Some(self.copy_sent.load(Acquire)),
                &mut held[host_queue],
                bundle.hazard_waits,
            );
            let armed = self
                .execute_ops_sync(host_queue, &bundle.lists, ops)
                .and_then(|()| {
                    self.card_sent(host_queue);
                    // SAFETY: our fence and event.
                    unsafe { self.fences[host_queue].SetEventOnCompletion(whole, self.event) }
                });
            if let Err(why) = armed {
                end_on_gpu_failure(format_args!(
                    "a synchronous submission with async RT could not be sent ({why})"
                ));
            }
            submitter_working(false);
            let from = Instant::now();
            {
                let _landing = zones::within(zones::Kind::Landings);
                // SAFETY: our own event.
                unsafe {
                    WaitForSingleObject(self.event, windows::Win32::System::Threading::INFINITE);
                }
            }
            crate::pegasus_async::wait_idle();
            submitter_stood(from);
            submitter_working(true);
        } else {
            // Diagnostics with `PEGASUS_GPU_TIMING`: one call per run.
            #[cfg(feature = "diagnostics")]
            let calls: Vec<&[Option<ID3D12CommandList>]> = if timing() {
                run_calls(&bundle.starts, bundle.lists.len())
                    .into_iter()
                    .map(|range| &bundle.lists[range])
                    .collect()
            } else {
                vec![&bundle.lists[..]]
            };
            #[cfg(not(feature = "diagnostics"))]
            let calls = [&bundle.lists[..]];
            for (index, call) in calls.iter().enumerate() {
                self.run_call(&mut held, runs, index, call, number, host_queue);
            }
        }
        if crate::diag_snapshot::is_recording() || runs.iter().any(|r| r.card_zones.has_marks()) {
            let mut layers = cardzones::layers_sent(runs.len(), host_queue);
            for (index, run) in runs.iter().enumerate() {
                cardzones::layers_landed(&mut layers, index, cardzones::Sending::default());
                cardzones::landed(host_queue, run, cardzones::Sending::default());
            }
            cardzones::layers_landed(&mut layers, runs.len(), cardzones::Sending::default());
        }
        cardzones::layers_unread();
        FINISHED.store(number, SeqCst);
        let on_card = opened.ready.elapsed();
        let preparing_us = (opened.ready - opened.prep_from).as_micros() as u64;
        SUBMISSION_US[0].fetch_add(preparing_us, Relaxed);
        SUBMISSION_US[1].fetch_add(on_card.as_micros() as u64, Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(on_card.as_micros() as u64, || {
            let said = format!("{} lists, pipelines {:?}", runs.len(), pipeline_names(runs));
            said.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs about 2 s.
        if on_card > Duration::from_millis(250) {
            let pipelines = pipeline_names(runs);
            tracing::warn!(
                ms = on_card.as_millis(),
                lists = runs.len(),
                ?pipelines,
                "host submission: slow, over 250 ms"
            );
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            self.fail_removed(runs);
        }
        note_submit_phase(3, runs.len());
        vmcalls::set(SubmitPhase::CardBack);
        // What shaders wrote goes back before the bottom-of-pipe writes
        // that tell the title the GPU is done; each range once.
        let copying = Instant::now();
        // For copies in the card's memory the compare ran there: the
        // pieces that differ are fetched and merged.
        if let Some(plan) = &card {
            self.card_back(plan, &mut held, &mut Default::default());
        }
        hand_back(&back);
        if let Some(compared) = card {
            self.card_done(compared);
        }
        #[cfg(feature = "diagnostics")]
        self.count_back(runs, &back, on_card);
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Relaxed);
        for run in runs {
            // Read-backs first: a value written at the bottom of the pipe
            // may be what tells the title they are there.
            read_backs(run);
            for &(at, what, bytes) in &run.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        note_submit_phase(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(opened.before.0, opened.before.1);
        // With the relay nothing is in the air now, so no fetch still to
        // merge is older than the sends to card copies so far.
        if super::sending_ahead() {
            // The order lock stays held until the note is made.
            shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(poisoned_too));
        }
        // Objects retired behind this submission are freed after the lock
        // is released and before the caller learns the submission ended.
        drop(held);
        bury(number);
        self.tick_native_book_fences();
        submitter_working(opened.was_working);
        drop(queue_order);
        drop(back);
        drop(notes);
        drop(bundle);
    }

    /// One call of a submission that is waited for: sent, then the card is
    /// waited for. A failure to send or to arm the wait fails the layer:
    /// what follows would count the submission finished and free what it
    /// retired under lists that may run.
    fn run_call(
        &self,
        held: &mut [u64; 2],
        runs: Runs<'_>,
        index: usize,
        call: &[Option<ID3D12CommandList>],
        number: u64,
        host_queue: usize,
    ) {
        let _traced = pegasus_tracy::zone!("synchronous submission: run and wait");
        let from = Instant::now();
        // SAFETY: closed lists; the fence and the event are ours.
        let armed = unsafe {
            self.send_lists(held, host_queue, call).and_then(|value| {
                self.card_sent(host_queue);
                self.fences[host_queue].SetEventOnCompletion(value, self.event)
            })
        };
        if let Err(why) = armed {
            end_on_gpu_failure(format_args!(
                "a synchronous submission could not be sent and waited for ({why})"
            ));
        }
        submitter_working(false);
        // The landings zone covers the wait; with diagnostics also the
        // submitter's notes after it.
        #[cfg(feature = "diagnostics")]
        {
            let _landing = zones::within(zones::Kind::Landings);
            self.wait_or_name(runs, index, number, from);
            submitter_stood(from);
            submitter_working(true);
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            {
                let _landing = zones::within(zones::Kind::Landings);
                // SAFETY: our own event.
                unsafe {
                    WaitForSingleObject(self.event, INFINITE);
                }
            }
            submitter_stood(from);
            submitter_working(true);
        }
        #[cfg(feature = "diagnostics")]
        self.time_call(runs, index, host_queue, from);
        #[cfg(not(feature = "diagnostics"))]
        let _ = (runs, index, number);
    }

    /// Diagnostics: the wait for one call. One the card has not finished
    /// in 5 s is named with the lists it holds (a title waiting on it gives
    /// up after about 30 s, and nothing said which lists were on the card),
    /// then waited for as before.
    #[cfg(feature = "diagnostics")]
    fn wait_or_name(&self, runs: Runs<'_>, index: usize, number: u64, from: Instant) {
        // SAFETY: our own event.
        let early = unsafe { WaitForSingleObject(self.event, 5000) };
        if early != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        let named = if timing() { &runs[index..=index] } else { runs };
        tracing::warn!(
            lists = named.len(),
            submission = number,
            "host submission: not finished after 5 s; its lists follow"
        );
        for (n, run) in named.iter().enumerate() {
            let pipelines = run.pipelines.lock().unwrap_or_else(poisoned_too).clone();
            let commands = run.notes.lock().unwrap_or_else(poisoned_too);
            tracing::warn!(
                "  unfinished list {n}: {} commands, pipelines {pipelines:?}",
                commands.len()
            );
            // Every command: the card may have stopped in the list's
            // first, as vkd3d-proton's breadcrumbs showed.
            for command in commands.iter().take(400) {
                let text: String = command.0.chars().take(6000).collect();
                tracing::warn!("  unfinished list {n} command: {text}");
            }
        }
        wait_long(self.event, "one submission of host lists");
        tracing::warn!(
            ms = from.elapsed().as_millis(),
            submission = number,
            "host submission: finished after all"
        );
    }

    /// Diagnostics with timing on: each call is one run (the compare of
    /// copies in the card's memory goes with the last), and each command's
    /// time on the card goes to the sums by pipeline; a slow call is
    /// logged with its slowest commands, whatever the number of lists in
    /// it (single-list calls such as the gameplay frame's two 50 ms lists
    /// used to go unreported).
    #[cfg(feature = "diagnostics")]
    fn time_call(&self, runs: Runs<'_>, index: usize, host_queue: usize, from: Instant) {
        use crate::copystat::{C, add};
        if !timing() {
            return;
        }
        // SAFETY: a plain query.
        let frequency = unsafe { self.queues[host_queue].GetTimestampFrequency() }.unwrap_or(1);
        let run = runs[index];
        let mut card_ms = 0.0;
        for (ms, op) in run.slowest(frequency, usize::MAX) {
            card_ms += ms;
            crate::copystat::command_took(&op, ms);
        }
        // What the wait took beyond the timed commands.
        let beyond = (from.elapsed().as_secs_f64() * 1e3 - card_ms).max(0.0);
        add(C::TimedGroups, 1);
        let place = if index == 0 {
            C::TimedOutsideFirstUs
        } else {
            C::TimedOutsideUs
        };
        add(place, (beyond * 1e3) as u64);
        let commands = run.notes.lock().unwrap_or_else(poisoned_too).len();
        let untimed = commands.saturating_sub(TIMESTAMP_SLOTS as usize - 1) as u64;
        add(C::UntimedCommands, untimed);
        if from.elapsed() > Duration::from_millis(50) {
            // SAFETY: a plain query.
            let frequency = unsafe { self.queues[host_queue].GetTimestampFrequency() }.unwrap_or(1);
            let commands = run.notes.lock().unwrap_or_else(poisoned_too).len();
            tracing::debug!(
                ms = from.elapsed().as_millis(),
                commands,
                "host lists: a slow one (timing run)"
            );
            for (took, command) in run.slowest(frequency, 6) {
                tracing::debug!("  slow list command, {took:.1} ms: {command}");
            }
        }
    }

    /// Diagnostics: submissions that sent shader writes back, and those
    /// with nothing for the title at all (no range of shader writes, no
    /// value written at the end), whose wait was only for order.
    #[cfg(feature = "diagnostics")]
    fn count_back(&self, runs: Runs<'_>, back: &[Declared], on_card: Duration) {
        use crate::copystat::{C, add};
        if !back.is_empty() {
            add(C::BackSubmissions, 1);
        }
        if back.is_empty() && runs.iter().all(|run| run.deferred().writes.is_empty()) {
            add(C::NothingBack, 1);
            add(C::NothingBackUs, on_card.as_micros() as u64);
        }
    }

    /// The device was removed during a submission that was waited for.
    /// Flights sent ahead had landed before it was sent, so the card stood
    /// in one of its lists: each is named with its pipelines, then the
    /// layer fails with the removal data.
    fn fail_removed(&self, runs: Runs<'_>) -> ! {
        let lists = runs.len();
        for (at, run) in runs.iter().enumerate() {
            let pipelines: Vec<String> = {
                let used = run.pipelines.lock().unwrap_or_else(poisoned_too);
                used.iter().map(|name| name.to_string()).collect()
            };
            tracing::error!(
                "the submission at the removal, list {at} of {lists}: pipelines {pipelines:?}"
            );
        }
        end_on_gpu_failure(format_args!(
            "host GPU device removed after a submission of {lists} lists{}{}",
            self.removal_data(runs),
            last_notes(runs)
        ))
    }
}

/// Maximum combined command-list count for coalescing adjacent micro-groups into
/// a single `ExecuteCommandLists` call (`PEGASUS_GROUP_AHEAD=1`).
const GROUP_AHEAD_MAX_LISTS: usize = 6;

static STAT_EARLY_SUBMIT_FLUSHES: AtomicU64 = AtomicU64::new(0);
static STAT_GROUP_AHEAD_COALESCED: AtomicU64 = AtomicU64::new(0);

fn parse_submit_toggle_env(raw: Option<&str>) -> bool {
    let Some(token) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(token == "0"
        || token.eq_ignore_ascii_case("off")
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no"))
}

/// Whether immediate per-group flush from render hand-on is enabled
/// (`PEGASUS_EARLY_SUBMIT=1` default ON, `=0` opt-out).
#[inline]
pub(crate) fn early_submit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_EARLY_SUBMIT");
        let active = parse_submit_toggle_env(raw.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            active,
            "submit: immediate per-group hand-on flush (PEGASUS_EARLY_SUBMIT)"
        );
        active
    })
}

/// Whether non-blocking lookahead coalescing of adjacent micro-groups into a
/// single `ExecuteCommandLists` call is enabled (`PEGASUS_GROUP_AHEAD=1` default ON, `=0` opt-out).
#[inline]
pub(crate) fn group_ahead_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_GROUP_AHEAD");
        let active = parse_submit_toggle_env(raw.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            active,
            max_lists = GROUP_AHEAD_MAX_LISTS,
            "submit: non-blocking group-ahead micro-group coalescing (PEGASUS_GROUP_AHEAD)"
        );
        active
    })
}

/// Generic operation kind for pure-Rust `group-ahead` coalescing and `early-submit`
/// packet-split planning (instantiated with `SubmitOp` in production and lightweight
/// tokens in unit tests).
#[derive(Debug, Clone, PartialEq, Eq)]
enum GroupOp<Rt> {
    MainExec(Range<usize>),
    MainSignal { value: u64, is_cut: bool },
    MainWaitRt(u64),
    LaunchRt(Rt),
}

/// Non-blocking lookahead coalescer over a ready queue of submission operations.
///
/// Peeks non-blockingly at subsequent ready micro-groups and fuses contiguous
/// `MainExec` ranges (`<= GROUP_AHEAD_MAX_LISTS`) into a single `ExecuteCommandLists`
/// call whenever no conflicting cross-queue barrier (`LaunchRt`, `MainWaitRt`, or
/// active cross-queue compute sync) lies between them. Strictly preserves monotonic
/// D3D12 fence signalling (`max(signal_a, signal_b)` and ORed `is_cut`).
fn coalesce_group_ahead_generic<Rt>(
    ops: Vec<GroupOp<Rt>>,
    allow_coalesce_across_same_queue_signal: bool,
) -> (Vec<GroupOp<Rt>>, usize) {
    let mut queue = VecDeque::from(ops);
    let mut out = Vec::with_capacity(queue.len());
    let mut coalesced = 0usize;

    while let Some(op) = queue.pop_front() {
        match op {
            GroupOp::MainExec(mut range) => {
                let mut deferred_signal: Option<(u64, bool)> = None;
                while range.len() < GROUP_AHEAD_MAX_LISTS {
                    match queue.front() {
                        Some(GroupOp::MainExec(next_r))
                            if next_r.start == range.end
                                && range.len() + next_r.len() <= GROUP_AHEAD_MAX_LISTS =>
                        {
                            let Some(GroupOp::MainExec(next_r)) = queue.pop_front() else {
                                break;
                            };
                            range.end = next_r.end;
                            coalesced += 1;
                        }
                        Some(GroupOp::MainSignal { .. })
                            if allow_coalesce_across_same_queue_signal =>
                        {
                            // Peek one past the same-queue signal: only coalesce if the very
                            // next op is a contiguous `MainExec` (NOT `LaunchRt` / `MainWaitRt`).
                            let can_bridge = matches!(
                                queue.get(1),
                                Some(GroupOp::MainExec(next_r))
                                    if next_r.start == range.end
                                        && range.len() + next_r.len() <= GROUP_AHEAD_MAX_LISTS
                            );
                            if !can_bridge {
                                break;
                            }
                            let Some(GroupOp::MainSignal { value, is_cut }) = queue.pop_front()
                            else {
                                break;
                            };
                            let Some(GroupOp::MainExec(next_r)) = queue.pop_front() else {
                                break;
                            };
                            range.end = next_r.end;
                            deferred_signal = Some(match deferred_signal {
                                Some((prev_v, prev_cut)) => (prev_v.max(value), prev_cut || is_cut),
                                None => (value, is_cut),
                            });
                            coalesced += 1;
                        }
                        _ => break,
                    }
                }
                out.push(GroupOp::MainExec(range));
                if let Some((mut sig_val, mut sig_cut)) = deferred_signal {
                    // Collapse any immediately trailing same-queue `MainSignal` (monotonic >=)
                    // into one single fence signal covering all coalesced micro-groups.
                    while let Some(&GroupOp::MainSignal { value, is_cut }) = queue.front() {
                        if value < sig_val {
                            break;
                        }
                        let _ = queue.pop_front();
                        sig_val = value;
                        sig_cut |= is_cut;
                    }
                    out.push(GroupOp::MainSignal {
                        value: sig_val,
                        is_cut: sig_cut,
                    });
                }
            }
            other => out.push(other),
        }
    }

    (out, coalesced)
}

fn coalesce_group_ahead_submit_ops(
    ops: Vec<crate::pegasus_async::SubmitOp>,
    allow_coalesce_across_same_queue_signal: bool,
) -> (Vec<crate::pegasus_async::SubmitOp>, usize) {
    use crate::pegasus_async::SubmitOp;
    let generic: Vec<GroupOp<crate::pegasus_async::AsyncRtBatch>> = ops
        .into_iter()
        .map(|op| match op {
            SubmitOp::MainExec(r) => GroupOp::MainExec(r),
            SubmitOp::MainSignal { value, is_cut } => GroupOp::MainSignal { value, is_cut },
            SubmitOp::MainWaitRt(v) => GroupOp::MainWaitRt(v),
            SubmitOp::LaunchRt(b) => GroupOp::LaunchRt(b),
        })
        .collect();
    let (coalesced_ops, count) =
        coalesce_group_ahead_generic(generic, allow_coalesce_across_same_queue_signal);
    let rebuilt = coalesced_ops
        .into_iter()
        .map(|op| match op {
            GroupOp::MainExec(r) => SubmitOp::MainExec(r),
            GroupOp::MainSignal { value, is_cut } => SubmitOp::MainSignal { value, is_cut },
            GroupOp::MainWaitRt(v) => SubmitOp::MainWaitRt(v),
            GroupOp::LaunchRt(b) => SubmitOp::LaunchRt(b),
        })
        .collect();
    (rebuilt, count)
}

/// Planned independent packet boundary for immediate `early-submit` flushing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EarlySubmitSplit {
    op_count: usize,
    list_end: usize,
    final_fence: u64,
}

/// Partitions a planned `SubmitOp` stream into independent group packets at
/// `MainSignal` (plus any immediately coupled `LaunchRt`) boundaries so finished
/// groups flush immediately to `pegasus-submit` while keeping exact `list_end`
/// monotonicity, `final_fence` progression, and 0-based `DeferredClose` validity
/// (`list_end >= min_first_split_list` on packet 0).
fn plan_early_submit_splits_generic<Rt>(
    ops: &[GroupOp<Rt>],
    total_lists: usize,
    min_first_split_list: usize,
) -> Vec<EarlySubmitSplit> {
    if ops.is_empty() {
        return Vec::new();
    }
    let mut splits = Vec::new();
    let mut cur_ops = 0usize;
    let mut cur_list_end = 0usize;
    let mut last_signal = 0u64;
    let mut i = 0usize;

    while i < ops.len() {
        cur_ops += 1;
        match &ops[i] {
            GroupOp::MainExec(r) => {
                cur_list_end = cur_list_end.max(r.end);
                i += 1;
            }
            GroupOp::MainSignal { value, .. } => {
                last_signal = *value;
                i += 1;
                // Keep any immediately following `LaunchRt` coupled to this producer signal
                // so async RT launches in the same early packet instead of waiting behind
                // subsequent graphics groups.
                while i < ops.len() && matches!(ops[i], GroupOp::LaunchRt(_)) {
                    cur_ops += 1;
                    i += 1;
                }
                let past_deferred_closes =
                    !splits.is_empty() || cur_list_end >= min_first_split_list;
                if i < ops.len() && past_deferred_closes {
                    splits.push(EarlySubmitSplit {
                        op_count: cur_ops,
                        list_end: cur_list_end,
                        final_fence: last_signal,
                    });
                    cur_ops = 0;
                }
            }
            GroupOp::MainWaitRt(_) | GroupOp::LaunchRt(_) => {
                i += 1;
            }
        }
    }

    if cur_ops > 0 {
        splits.push(EarlySubmitSplit {
            op_count: cur_ops,
            list_end: total_lists.max(cur_list_end),
            final_fence: last_signal,
        });
    }
    splits
}

fn plan_early_submit_splits(
    ops: &[crate::pegasus_async::SubmitOp],
    total_lists: usize,
    min_first_split_list: usize,
) -> Vec<EarlySubmitSplit> {
    use crate::pegasus_async::SubmitOp;
    let shadow: Vec<GroupOp<()>> = ops
        .iter()
        .map(|op| match op {
            SubmitOp::MainExec(r) => GroupOp::MainExec(r.clone()),
            SubmitOp::MainSignal { value, is_cut } => GroupOp::MainSignal {
                value: *value,
                is_cut: *is_cut,
            },
            SubmitOp::MainWaitRt(v) => GroupOp::MainWaitRt(*v),
            SubmitOp::LaunchRt(_) => GroupOp::LaunchRt(()),
        })
        .collect();
    plan_early_submit_splits_generic(&shadow, total_lists, min_first_split_list)
}

/// Non-blocking ready-group coalescer for submit-side micro-group fusion.
///
/// Models peeking non-blockingly at ready groups already waiting in the submit
/// queue and coalescing adjacent micro-groups into a single `ExecuteCommandLists`
/// batch whenever no conflicting cross-queue barrier (`has_cross_queue_barrier`,
/// `copy_wait`) sits between them and total list count stays within
/// [`GROUP_AHEAD_MAX_LISTS`]. Never blocks when no next group is ready.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReadySubmitGroup {
    lists: Range<usize>,
    signal_fence: u64,
    is_cut: bool,
    has_cross_queue_barrier_before: bool,
    has_cross_queue_barrier_after: bool,
    has_copy_wait: bool,
}

#[cfg(test)]
fn pop_coalesced_nonblocking(queue: &mut VecDeque<ReadySubmitGroup>) -> Option<ReadySubmitGroup> {
    let mut head = queue.pop_front()?;
    while !head.has_cross_queue_barrier_after && head.lists.len() < GROUP_AHEAD_MAX_LISTS {
        let can_coalesce = queue.front().is_some_and(|next| {
            !next.has_cross_queue_barrier_before
                && !next.has_copy_wait
                && next.lists.start == head.lists.end
                && next.signal_fence >= head.signal_fence
                && head.lists.len() + next.lists.len() <= GROUP_AHEAD_MAX_LISTS
        });
        if !can_coalesce {
            break;
        }
        let next = queue.pop_front()?;
        head.lists.end = next.lists.end;
        head.signal_fence = next.signal_fence;
        head.is_cut |= next.is_cut;
        head.has_cross_queue_barrier_after = next.has_cross_queue_barrier_after;
    }
    Some(head)
}

/// Pure decision predicate for splitting a leading graphics prelude/sync prefix
/// into its own initial submission group when async compute is active.
#[inline]
fn should_split_graphics_prelude(
    armed: bool,
    prelude_end: usize,
    total_lists_after_run: usize,
    has_existing_cuts: bool,
    has_rt_events: bool,
) -> bool {
    armed
        && prelude_end > 0
        && total_lists_after_run > prelude_end
        && !has_existing_cuts
        && !has_rt_events
}

#[cfg(test)]
mod prelude_split_tests {
    use super::*;

    #[test]
    fn graphics_prelude_split_preserves_run_group_write_signals() {
        // Armed with 1 prelude list + 1 main drawlist -> splits cleanly at 1.
        assert!(should_split_graphics_prelude(true, 1, 2, false, false));
        // Prelude-only (no drawlist after) -> no split.
        assert!(!should_split_graphics_prelude(true, 1, 1, false, false));
        // Zero prelude lists -> no split.
        assert!(!should_split_graphics_prelude(true, 0, 3, false, false));
        // Disabled, existing cuts, or async-RT events -> no split.
        assert!(!should_split_graphics_prelude(false, 1, 2, false, false));
        assert!(!should_split_graphics_prelude(true, 1, 2, true, false));
        assert!(!should_split_graphics_prelude(true, 1, 2, false, true));

        // Verify Cuts group indexing when prelude cut is inserted before run 0's `placed`:
        // Run 0 has prelude at [0] and main drawlist at [1] (closing at write), Run 1 has [2].
        let mut cuts = Cuts::for_runs(2);
        cuts.ends.push(1); // prelude cut before run 0's drawlist
        cuts.placed(2, true); // run 0 closes at 2 -> group 1
        cuts.placed(3, false); // run 1 ends at 3 -> group 2
        cuts.within(3);
        assert_eq!(cuts.ends, vec![1, 2]);
        assert_eq!(cuts.groups(), &[1, 2]);
        // Marks: m0 = after prelude (10), m1 = after run 0 drawlist (11), whole = after run 1 (12).
        let marks = [10u64, 11u64];
        assert_eq!(mark_of(&marks, cuts.groups()[0], 12), 11);
        assert_eq!(mark_of(&marks, cuts.groups()[1], 12), 12);
    }

    #[test]
    fn early_submit_and_group_ahead_env_toggles_default_on_and_honor_opt_out() {
        for on in [None, Some(""), Some("1"), Some("true"), Some("ON")] {
            assert!(parse_submit_toggle_env(on), "{on:?} should default ON");
        }
        for off in [Some("0"), Some("off"), Some("FALSE"), Some(" no ")] {
            assert!(!parse_submit_toggle_env(off), "{off:?} should opt out");
        }
    }

    #[test]
    fn group_ahead_coalesces_adjacent_micro_groups_and_preserves_monotonic_signals() {
        let ops: Vec<GroupOp<u32>> = vec![
            GroupOp::MainExec(0..2),
            GroupOp::MainSignal {
                value: 10,
                is_cut: true,
            },
            GroupOp::MainExec(2..3),
            GroupOp::MainSignal {
                value: 11,
                is_cut: true,
            },
            GroupOp::MainExec(3..5),
            GroupOp::MainSignal {
                value: 12,
                is_cut: false,
            },
        ];

        // With no cross-queue barriers and total 5 <= GROUP_AHEAD_MAX_LISTS (6),
        // all three micro-groups coalesce into ONE ExecuteCommandLists + ONE monotonic Signal(12, is_cut=true).
        let (out, coalesced) = coalesce_group_ahead_generic(ops.clone(), true);
        assert_eq!(coalesced, 2);
        assert_eq!(
            out,
            vec![
                GroupOp::MainExec(0..5),
                GroupOp::MainSignal {
                    value: 12,
                    is_cut: true,
                },
            ]
        );

        // When cross-queue compute sync is active (`allow_coalesce_across_same_queue_signal = false`),
        // micro-groups separated by signals are NEVER fused across signal boundaries.
        let (out_cross, coalesced_cross) = coalesce_group_ahead_generic(ops, false);
        assert_eq!(coalesced_cross, 0);
        assert_eq!(out_cross.len(), 6);
    }

    #[test]
    fn group_ahead_never_coalesces_across_rt_barriers_or_past_max_list_cap() {
        let ops: Vec<GroupOp<u32>> = vec![
            GroupOp::MainExec(0..1),
            GroupOp::MainSignal {
                value: 10,
                is_cut: false,
            },
            GroupOp::LaunchRt(1),
            GroupOp::MainExec(1..2),
            GroupOp::MainWaitRt(1),
            GroupOp::MainExec(2..4),
            GroupOp::MainSignal {
                value: 11,
                is_cut: true,
            },
            GroupOp::MainExec(4..9), // 2 + 5 = 7 > GROUP_AHEAD_MAX_LISTS (6): must NOT fuse!
            GroupOp::MainSignal {
                value: 12,
                is_cut: false,
            },
        ];

        let (out, coalesced) = coalesce_group_ahead_generic(ops.clone(), true);
        assert_eq!(coalesced, 0);
        assert_eq!(out, ops);
    }

    #[test]
    fn early_submit_splits_independent_groups_and_respects_deferred_close_floor() {
        let ops: Vec<GroupOp<u32>> = vec![
            GroupOp::MainExec(0..3),
            GroupOp::MainSignal {
                value: 20,
                is_cut: false,
            },
            GroupOp::LaunchRt(1),
            GroupOp::MainWaitRt(1),
            GroupOp::MainExec(3..7),
            GroupOp::MainSignal {
                value: 21,
                is_cut: true,
            },
            GroupOp::MainExec(7..10),
            GroupOp::MainSignal {
                value: 22,
                is_cut: false,
            },
        ];

        // Zero DeferredCloses -> splits into 3 independent packets, coupling LaunchRt with Group 0!
        let splits = plan_early_submit_splits_generic(&ops, 10, 0);
        assert_eq!(
            splits,
            vec![
                EarlySubmitSplit {
                    op_count: 3, // MainExec(0..3), MainSignal(20), LaunchRt(1)
                    list_end: 3,
                    final_fence: 20,
                },
                EarlySubmitSplit {
                    op_count: 3, // MainWaitRt(1), MainExec(3..7), MainSignal(21)
                    list_end: 7,
                    final_fence: 21,
                },
                EarlySubmitSplit {
                    op_count: 2, // MainExec(7..10), MainSignal(22)
                    list_end: 10,
                    final_fence: 22,
                },
            ]
        );

        // If a DeferredClose resides at list index 5 (min_first_split_list = 6), packet 0
        // absorbs groups 0 and 1 (list_end = 7 >= 6) so DeferredClose 0-based indices stay exact,
        // while group 2 (7..10) still flushes cleanly as packet 1!
        let splits_with_dc = plan_early_submit_splits_generic(&ops, 10, 6);
        assert_eq!(
            splits_with_dc,
            vec![
                EarlySubmitSplit {
                    op_count: 6,
                    list_end: 7,
                    final_fence: 21,
                },
                EarlySubmitSplit {
                    op_count: 2,
                    list_end: 10,
                    final_fence: 22,
                },
            ]
        );
    }

    #[test]
    fn nonblocking_ready_group_peek_coalesces_safe_neighbors_and_stops_on_barriers() {
        let mut q = VecDeque::from([
            ReadySubmitGroup {
                lists: 0..2,
                signal_fence: 100,
                is_cut: true,
                has_cross_queue_barrier_before: false,
                has_cross_queue_barrier_after: false,
                has_copy_wait: true,
            },
            ReadySubmitGroup {
                lists: 2..4,
                signal_fence: 101,
                is_cut: false,
                has_cross_queue_barrier_before: false,
                has_cross_queue_barrier_after: true, // e.g. LaunchRt after this group
                has_copy_wait: false,
            },
            ReadySubmitGroup {
                lists: 4..6,
                signal_fence: 102,
                is_cut: false,
                has_cross_queue_barrier_before: true, // e.g. MainWaitRt before this group
                has_cross_queue_barrier_after: false,
                has_copy_wait: false,
            },
        ]);

        // Group 0 + Group 1 coalesce non-blockingly into 0..4 (signal 101, cut=true),
        // stopping strictly at Group 1's trailing cross-queue barrier!
        let first = pop_coalesced_nonblocking(&mut q).unwrap();
        assert_eq!(first.lists, 0..4);
        assert_eq!(first.signal_fence, 101);
        assert!(first.is_cut);
        assert!(first.has_copy_wait);
        assert!(first.has_cross_queue_barrier_after);

        // Group 2 remains intact as its own batch, and empty queue returns None immediately (non-blocking).
        let second = pop_coalesced_nonblocking(&mut q).unwrap();
        assert_eq!(second.lists, 4..6);
        assert_eq!(second.signal_fence, 102);
        assert_eq!(pop_coalesced_nonblocking(&mut q), None);
    }
}
