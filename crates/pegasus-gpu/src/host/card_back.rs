//! What shaders wrote to copies in the card's memory, brought back into
//! title memory once the card has run the submission: at once for a
//! submission that is waited for ([`Host::card_back`]), on the landing
//! thread for flights ([`Host::relay_land`] and the relay's two ways of
//! taking pieces). Also the landing of flights itself, and the read-back
//! of texture levels for `crate::mips` ([`Host::read_level_back`]).

use std::collections::HashSet;
use std::sync::atomic::Ordering::{Acquire, Relaxed, SeqCst};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RANGE,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    ID3D12CommandList, ID3D12Fence, ID3D12Resource,
};
use windows::Win32::System::Threading::CreateEventW;
use windows::core::{Interface, Result};

use super::card_back_rules::{
    RelayPiece, add_in_air, back_pieces, gather_back, inflight_pieces, relay_pieces,
};
use super::{
    CARD_WORK, COPY_BACK, CardPlan, FINISHED, Host, HostList, INFINITE, INFLIGHT_STATS, LAND_STATS,
    LINE_LANDED, LINE_MOVED, Late, Line, Prelude, QUEUE_ORDER, RELAY_FETCH, RELAY_STATS,
    RelayFetch, RelayMark, SentAhead, WaitForSingleObject, bury, closed_in_line,
    end_on_gpu_failure, fallback_fetched_mark, in_air_changed, inflight_fetch,
    inflight_tickets_landed, last_notes, line, merge_copy_spans, merge_spans, note_presents_landed,
    read_backs, relay_hand_back, release, say_flights, submitter_stood, submitter_working,
    wait_card,
};
use crate::hostmem;
use crate::queues::{self, COMPUTE, MAIN};
use crate::shadow::CARD_STATS;

/// Bytes a fetch buffer grows by: it is made in steps of 16 MiB.
const FETCH_STEP: u64 = 16 << 20;

/// The layer's own list, fence and event for reading texture levels back
/// ([`Host::read_level_back`]), with the fence value of the last read.
struct LevelReader {
    pair: Prelude,
    fence: ID3D12Fence,
    done: HANDLE,
    served: u64,
}

// SAFETY: free-threaded D3D12 objects and an event handle, only touched
// with `LEVEL_READER` locked.
unsafe impl Send for LevelReader {}

/// One read of texture levels at a time.
static LEVEL_READER: Mutex<Option<LevelReader>> = Mutex::new(None);

/// Puts the `pieces` a fetch brought (at `base`, their place within it)
/// back into title memory: first the pieces' guards opened together, copy
/// by copy, then each piece merged by `merge` (copy index or copy, `lo`,
/// the fetched bytes). The bytes put back, by `merge`'s count.
///
/// # Safety
/// The fetch has run and `base` maps every piece's bytes.
unsafe fn put_back<P>(
    pieces: &[P],
    base: usize,
    parts: impl Fn(&P) -> (usize, usize, u64),
    same_copy: impl Fn(&P, &P) -> bool,
    open: impl Fn(&[P]),
    mut merge: impl FnMut(&P, usize, &[u8]),
) {
    for run in pieces.chunk_by(|a, b| same_copy(a, b)) {
        open(run);
    }
    for piece in pieces {
        let (lo, hi, at) = parts(piece);
        // SAFETY: promised by the caller.
        let fetched =
            unsafe { std::slice::from_raw_parts((base + at as usize) as *const u8, hi - lo) };
        merge(piece, lo, fetched);
    }
}

impl Host {
    /// The bytes of some subresources of `texture`, which is in a state a
    /// copy may read and is not being moved: each `(index, footprint)` of
    /// `footprints` is copied into a read-back buffer of `total` bytes at
    /// its footprint, on the graphics queue behind all sent there so far,
    /// and the calling thread waits until the card has done it. Reads take
    /// turns, each with the reader's own list, fence and event; nothing of
    /// the layer's fences or submission numbers changes, and the card's
    /// clock counts the list like any of ours. Used by
    /// `crate::mips::level_image`.
    pub(crate) fn read_level_back(
        &self,
        texture: &ID3D12Resource,
        footprints: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
        total: u64,
    ) -> Option<Vec<u8>> {
        let _zone = pegasus_tracy::zone!("mips: a level read back");
        let mut held = LEVEL_READER.lock().unwrap_or_else(PoisonError::into_inner);
        if held.is_none() {
            let pair = self.own_pair()?;
            // SAFETY: plain creations of our own.
            *held = unsafe {
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let done = CreateEventW(None, false, false, None).ok()?;
                Some(LevelReader {
                    pair,
                    fence,
                    done,
                    served: 0,
                })
            };
        }
        let reader = held.as_mut()?;
        let target = self.read_back_buffer(hostmem::HostPool::ReadBack, total)?;
        reader.served += 1;
        let (memory, list) = &reader.pair;
        let mark = reader.served;
        // SAFETY: the pair's last read was waited for under the lock; the
        // texture and buffer live; the footprints lie in the buffer and name
        // subresources of the texture; the fence and event are ours.
        let outcome = unsafe {
            (|| -> Result<()> {
                memory.Reset()?;
                list.Reset(memory, None)?;
                for (index, footprint) in footprints {
                    let into = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&target),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: *footprint,
                        },
                    };
                    let out_of = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: *index,
                        },
                    };
                    list.CopyTextureRegion(&into, 0, 0, 0, &out_of, None);
                }
                list.Close()?;
                crate::pegasus_submit::drain();
                let queue = &self.queues[MAIN];
                let closed: ID3D12CommandList = list.cast()?;
                queue.ExecuteCommandLists(&[Some(closed)]);
                queue.Signal(&reader.fence, mark)?;
                self.card_sent(MAIN);
                reader.fence.SetEventOnCompletion(mark, reader.done)?;
                let _wait = pegasus_tracy::zone!("wait: the card (a level read back)");
                WaitForSingleObject(reader.done, INFINITE);
                Ok(())
            })()
        };
        if let Err(why) = outcome {
            tracing::warn!(error = %why, "mips: a level could not be read back from the card");
            return None;
        }
        let length = total as usize;
        let mut mapped = std::ptr::null_mut();
        let readable = D3D12_RANGE {
            Begin: 0,
            End: length,
        };
        let untouched = D3D12_RANGE::default();
        // SAFETY: the card wrote these `total` bytes and has finished; the
        // buffer is mapped to be read, copied from, and unmapped telling
        // the runtime the CPU wrote none of it.
        unsafe {
            target
                .Map(0, Some(&raw const readable), Some(&mut mapped))
                .ok()?;
            let level = std::slice::from_raw_parts(mapped.cast::<u8>(), length).to_vec();
            target.Unmap(0, Some(&raw const untouched));
            Some(level)
        }
    }

    /// With [`sending_ahead`](super::sending_ahead), on the thread that lands flights: the
    /// pieces the compares of `plans` (the card has run them) flagged come
    /// back into title memory (`Shadow::card_merge_relay`). As
    /// [`Host::card_back`], but with no submission lock and a list, fence
    /// and wait of this thread's own (`fetch`); a piece flagged under one
    /// range of a plan is fetched under all; the fetch runs behind whatever
    /// was sent meanwhile, so it may bring a later flight's bytes, which
    /// that flight's landing then finds merged already; nothing goes back
    /// up.
    ///
    /// With [`inflight_fetch`] the pieces are taken first from where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches.
    pub(super) fn relay_card_back(&self, plans: &[&CardPlan], fetch: &mut Option<RelayFetch>) {
        let _zone = pegasus_tracy::zone!("relay: card copies back");
        if inflight_fetch() {
            let all_taken = self.relay_card_inflight(plans);
            inflight_tickets_landed(plans);
            if all_taken {
                return;
            }
        }
        let results = CARD_WORK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|area| (area.differs.1, (area.differs.2 / 4) as usize));
        let (pieces, total): (Vec<RelayPiece>, u64) = match results {
            Some((mapping, dwords)) => {
                // SAFETY: the mapping of the results. These plans' compares
                // have run, and their dwords go to no other plan before
                // these are done with (`card_done`).
                let differs = unsafe { std::slice::from_raw_parts(mapping as *const u32, dwords) };
                relay_pieces(plans, differs)
            }
            None => (Vec::new(), 0),
        };
        let newest_landed = || plans.iter().map(|plan| plan.sent_as).max();
        if pieces.is_empty() {
            if inflight_fetch() {
                // A flight still in the air may merge next, with its bytes
                // as they were when it ran: of the sends, only those up to
                // these plans' are surely behind it.
                if let Some(newest) = newest_landed() {
                    crate::shadow::relay_fetched(newest);
                }
                return;
            }
            // Nothing to fetch: every send so far is older than the next
            // fetch. Told with the queue order held.
            let order = QUEUE_ORDER.lock().unwrap_or_else(PoisonError::into_inner);
            crate::shadow::relay_fetched(*order);
            drop(order);
            return;
        }
        if inflight_fetch() {
            INFLIGHT_STATS[3].fetch_add(1, Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(own) = fetch.as_mut() else {
            end_on_gpu_failure(format_args!(
                "no list, fence or event to fetch what shaders wrote to the card's memory"
            ));
        };
        let big_enough = own
            .buffer
            .as_ref()
            .is_some_and(|(_, _, bytes)| *bytes >= total);
        if !big_enough {
            let bytes = total.next_multiple_of(FETCH_STEP);
            own.buffer = self
                .shared_buffer(hostmem::HostPool::ReadBack, bytes)
                .map(|(buffer, mapped)| (buffer, mapped as usize, bytes));
        }
        let Some((into, base, _)) = own.buffer.clone() else {
            end_on_gpu_failure(format_args!(
                "no memory to fetch what shaders wrote to the card's memory ({total} bytes)"
            ));
        };
        own.sent += 1;
        let ((memory, list), signal, done, mark) =
            (own.list.clone(), own.fence.clone(), own.event, own.sent);
        let started = Instant::now();
        // SAFETY: the pair's last run was waited for by this thread; the
        // buffers live (the plans hold the copies); the fence and event are
        // this thread's.
        let outcome = unsafe {
            (|| -> Result<u64> {
                memory.Reset()?;
                list.Reset(&memory, None)?;
                for (copy, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&into, *at, &copy.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let closed = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the graphics queue's order, where every send goes:
                // the sends of title bytes so far run ahead of this fetch,
                // every later one behind it. Behind the compute queue's work
                // so far too (the copies it reads may be written there);
                // the compute queue's later lists go behind it in turn
                // (`Host::queue_behind_fetch`), so it never reads a piece a later
                // flight is writing.
                let order = QUEUE_ORDER.lock().unwrap_or_else(PoisonError::into_inner);
                // Every graphics packet queued so far is handed to the card
                // first, so this fetch follows sends 1..=order. The submit
                // thread never takes the queue order lock.
                crate::pegasus_submit::drain();
                let queue = &self.queues[MAIN];
                let compute_sent = self.signalled[COMPUTE].load(Acquire);
                self.order(MAIN, compute_sent, queues::WHY_SEND);
                queue.ExecuteCommandLists(&closed);
                queue.Signal(&signal, mark)?;
                {
                    let mut noted = RELAY_FETCH.lock().unwrap_or_else(PoisonError::into_inner);
                    let earlier = noted.as_ref().map_or(0, |before| before.told);
                    *noted = Some(RelayMark {
                        fence: signal.clone(),
                        value: mark,
                        told: earlier,
                    });
                }
                let numbered = *order;
                drop(order);
                self.card_sent(MAIN);
                signal.SetEventOnCompletion(mark, done)?;
                let wait = pegasus_tracy::zone!("wait: the card (card copies fetched)");
                WaitForSingleObject(done, INFINITE);
                drop(wait);
                Ok(numbered)
            })()
        };
        let after = outcome.unwrap_or_else(|why| {
            end_on_gpu_failure(format_args!(
                "what shaders wrote to the card's memory could not be fetched ({why})"
            ))
        });
        // This fetch may bring bytes of flights in the air now, newer than
        // their own slots (`relay_card_inflight`). Sends up to `after` are
        // numbered; the one numbered `after` may not have its lists on the
        // queue yet, every earlier one has (the submission lock).
        if inflight_fetch()
            && after > 1
            && let Some(ring) = CARD_WORK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_mut()
                .and_then(|area| area.inflight.as_mut())
        {
            let older_than = after - 1;
            let fetched_now = pieces
                .iter()
                .map(|(copy, lo, hi, _)| (Arc::clone(copy), *lo, *hi, older_than));
            ring.brought.extend(fetched_now);
        }
        let us = started.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Relaxed);
        CARD_STATS[3].fetch_add(pieces.len() as u64, Relaxed);
        CARD_STATS[4].fetch_add(total, Relaxed);
        CARD_STATS[5].fetch_add(1, Relaxed);
        CARD_STATS[6].fetch_add(us, Relaxed);
        let mut title = Vec::new();
        let mut put = 0;
        // SAFETY: the fetch ran, into the mapping at `base`.
        unsafe {
            put_back(
                &pieces,
                base,
                |&(_, lo, hi, at)| (lo, hi, at),
                |a, b| Arc::ptr_eq(&a.0, &b.0),
                |run| {
                    run[0]
                        .0
                        .opening(run.iter().map(|&(_, lo, hi, _)| (lo, hi - lo)))
                },
                |(copy, ..), lo, fetched| {
                    put += copy.card_merge_relay(lo, fetched, after, &mut title)
                },
            );
        }
        COPY_BACK[1].fetch_add(put as u64, Relaxed);
        // Later merges need no send up to `after`; with the fetch inside
        // flights only those up to these plans' (`fallback_fetched_mark`).
        crate::shadow::relay_fetched(fallback_fetched_mark(
            inflight_fetch(),
            after,
            newest_landed(),
        ));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to (`CARD_FETCH`) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false`, with nothing
    /// merged, if any plan cannot land so; the caller then lands them all
    /// the ordinary way.
    ///
    /// A piece's merge counts as fetched right after the plan's own send
    /// (`sent_as`): `QUEUE_ORDER` rises only in `Host::card_before`, under
    /// the submission lock, which is held until the submission's lists and
    /// its compare's list are on the queue behind its send-up. So when the
    /// compare's list ran, the card had the sends 1..=`sent_as` of title
    /// bytes and no later one.
    ///
    /// When a landing goes the ordinary way, all of it does: that fetch
    /// brings the card's bytes as they are then, newer than the slots of
    /// plans in the air, and merging an older slot over it would put a
    /// flight's bytes back over a later one's. For the same reason the bytes
    /// such a fetch brought (`CardInflight::brought`) are left out of the
    /// slots of flights queued ahead of it; the rest of those slots is
    /// merged. (Leaving such flights out whole kept every landing on the
    /// ordinary way while flights were in the air, after one overflow.)
    ///
    /// Shortcut: all or nothing per landing, and a plan whose pieces
    /// overflow the slots lands the ordinary way for all its pieces.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        let _zone = pegasus_tracy::zone!("relay: card copies fetched in flight");
        let from_slots = {
            let guard = CARD_WORK.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(area) = guard.as_ref() else {
                return false;
            };
            let Some(ring) = &area.inflight else {
                return false;
            };
            let dwords = (area.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and of the tickets (after
            // their counter). These plans' compares and fetches have run,
            // and their dwords go to no other plan before these are done
            // with (`card_done`).
            let (differs, tickets) = unsafe {
                (
                    std::slice::from_raw_parts(area.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((ring.table.1 as *const u32).add(1), dwords),
                )
            };
            let found = inflight_pieces(
                plans,
                differs,
                tickets,
                ring.fetched.2,
                ring.fetched.1,
                &ring.brought,
            );
            let Some(found) = found else {
                return false;
            };
            found
        };
        // With the lock let go: no slot of these plans is written over
        // before their tickets are landed (`inflight_tickets_landed`, after
        // this).
        let mut title = Vec::new();
        let mut put = 0;
        let mut merged_bytes = 0u64;
        for (copy, lo, hi, at, after) in &from_slots {
            // SAFETY: inside the slots' mapping (checked when the pieces
            // were taken); the copy into it ran in the plan's flight, which
            // the card has run.
            let fetched = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
            put += copy.card_merge_relay(*lo, fetched, *after, &mut title);
            merged_bytes += (hi - lo) as u64;
        }
        for range in plans.iter().flat_map(|plan| &plan.ranges) {
            CARD_STATS[2].fetch_add(u64::from(range.span.pieces), Relaxed);
        }
        COPY_BACK[1].fetch_add(put as u64, Relaxed);
        INFLIGHT_STATS[0].fetch_add(from_slots.len() as u64, Relaxed);
        INFLIGHT_STATS[1].fetch_add(merged_bytes, Relaxed);
        // The next merge is of a later plan, or of an ordinary fetch sent
        // from now on.
        if let Some(newest) = plans.iter().map(|plan| plan.sent_as).max() {
            crate::shadow::relay_fetched(newest);
        }
        true
    }

    /// With [`sending_ahead`](super::sending_ahead), on the thread that lands flights:
    /// `items` are the first things of the line, flights the card has run
    /// and what follows them. What their shaders wrote goes into title
    /// memory (copies in the card's memory first, then the others, each
    /// byte once whichever flights declared it); then every flight's ranges
    /// are done with; then, in the line's order, each flight's read-backs,
    /// its bottom-of-pipe writes and the fence signals behind it. Title
    /// memory is complete before the title is told anything.
    pub(super) fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let _zone = pegasus_tracy::zone!("relay: land flights");
        let landing = Instant::now();
        let _phase_note = crate::vmcalls::enter(crate::vmcalls::SubmitPhase::RelayLanding);
        let flights: Vec<&SentAhead> = items
            .iter()
            .filter_map(|entry| match entry {
                Late::Run(flight) => Some(flight),
                _ => None,
            })
            .collect();
        if !flights.is_empty() {
            // SAFETY: a plain query.
            let removed = unsafe { self.device.GetDeviceRemovedReason() }.is_err();
            if removed {
                // On a removed device every fence reads as reached
                // (vkd3d-proton without its fault report and breadcrumbs), so these are
                // all the flights the line held, those the card finished
                // before the fault among them; which one it stood in is not
                // known here, so all are named. (With the fault report on,
                // fences stay blocked and the wait for the first unfinished
                // flight names it, `wait_card`.)
                say_flights(&flights, "in the air when the device was lost", 3, true);
                let runs: Vec<&HostList> = flights
                    .iter()
                    .flat_map(|flight| flight.order.iter().map(|&at| flight.lists[at].host()))
                    .collect();
                end_on_gpu_failure(format_args!(
                    "host GPU device lost with {} submissions sent ahead, {} lists in them{}{}",
                    flights.len(),
                    runs.len(),
                    self.removal_data(&runs),
                    last_notes(&runs)
                ));
            }
            let plans: Vec<&CardPlan> = flights
                .iter()
                .filter_map(|flight| flight.card.as_ref())
                .collect();
            self.relay_card_back(&plans, fetch);
            let declared = gather_back(flights.iter().map(|flight| flight.back.as_slice()));
            relay_hand_back(&declared);
            // Only now, and flight by flight: a range another flight in
            // the air declared too stays closed to refreshes.
            for landed_flight in &flights {
                release(landed_flight);
            }
            COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Relaxed);
            RELAY_STATS[0].fetch_add(1, Relaxed);
            RELAY_STATS[1].fetch_add(flights.len() as u64, Relaxed);
        }
        drop(flights);
        // In the order given: what tells the title the card is done.
        let mut newest = 0;
        let mut done_lists = Vec::new();
        for item in items {
            match item {
                Late::Run(mut flight) => {
                    newest = flight.number;
                    let sent_at = match flight.sent_slot.as_ref() {
                        Some(slot) => slot.load(),
                        None => flight.sent_at,
                    };
                    for (run, &at) in flight.order.iter().enumerate() {
                        crate::cardzones::layers_landed(&mut flight.layers, run, sent_at);
                        let host_list = flight.lists[at].host();
                        read_backs(host_list);
                        crate::cardzones::landed(flight.queue, host_list, sent_at);
                    }
                    crate::cardzones::layers_landed(&mut flight.layers, usize::MAX, sent_at);
                    if let Some(plan) = flight.card {
                        self.card_done(plan);
                    }
                    done_lists.push((flight.lists, flight.order));
                }
                Late::Write(address, value, width, _) => value.write(address as *mut u8, width),
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value)
                }
            }
        }
        if newest > 0 {
            FINISHED.store(newest, SeqCst);
            note_presents_landed(newest);
        }
        self.log_messages();
        self.rest_in_air(done_lists);
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        // Dropped last, with no lock held and every waiter woken: dropping
        // them takes neither the line's lock nor the submission lock, and
        // no waiter needs them gone when it wakes (settles wait for title
        // memory, a fence, a value or the count of lists in the air, all
        // done above; the card's budget figures are only read).
        if newest > 0 {
            bury(newest);
        }
        crate::pegasus_async::reclaim_completed();
        self.tick_native_book_fences();
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Relaxed);
    }

    /// The end of a landing, under the line's lock: the landed lists are
    /// kept for the lander to reset (it is woken by the landing's notice;
    /// not here, where every settle waits for the landing to end), and what
    /// is still in the air is worked out again from the flights that are.
    fn rest_in_air(&self, done_lists: Vec<(Vec<crate::list::Detached>, Vec<usize>)>) {
        let mut held = line();
        let Line {
            line: queued,
            written,
            written_by_owner: per_copy,
            lists,
            settling,
            poke,
            landed: kept,
            in_hand,
            ..
        } = &mut *held;
        if !done_lists.is_empty() {
            let now = Instant::now();
            kept.extend(
                done_lists
                    .into_iter()
                    .map(|(flight_lists, order)| (now, flight_lists, order)),
            );
            let waiting: usize = kept
                .iter()
                .map(|(_, flight_lists, _)| flight_lists.len())
                .sum();
            LAND_STATS[0].fetch_max(waiting as u64, Relaxed);
        }
        in_hand.clear();
        written.clear();
        per_copy.clear();
        *lists = 0;
        let mut ranges = Vec::new();
        let mut owned_spans = Vec::new();
        for item in queued.iter() {
            let Late::Run(flight) = item else {
                continue;
            };
            *lists += flight.order.len().max(1);
            add_in_air(
                &flight.back,
                &flight.backs,
                closed_in_line(&flight.closed),
                &mut ranges,
                &mut owned_spans,
            );
        }
        merge_spans(written, ranges);
        merge_copy_spans(per_copy, owned_spans);
        in_air_changed(written, per_copy);
        *settling = false;
        // The helper thread looks at what the queues hold (it takes
        // locks a waiter may hold).
        *poke = true;
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of its declared ranges the compare found changed (all of a range it
    /// did not compare) are fetched, with one more wait for the card, and
    /// what shaders wrote in them goes into title memory. `last_signals` holds
    /// the last values signalled on the queues' fences (the fetch goes to
    /// the graphics queue). `seen` holds the pieces fetched since the card
    /// was last waited for (submissions settled together name the same
    /// ones).
    pub(super) fn card_back(
        &self,
        plan: &CardPlan,
        last_signals: &mut [u64; 2],
        seen: &mut HashSet<(usize, usize, usize)>,
    ) {
        let _zone = pegasus_tracy::zone!("card copies back");
        if plan.ranges.is_empty() {
            return;
        }
        let mut guard = CARD_WORK.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(area) = guard.as_mut() else {
            return;
        };
        let dwords = (area.differs.2 / 4) as usize;
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(area.differs.1 as *const u32, dwords) };
        let (pieces, total) = back_pieces(plan, differs, seen);
        let mut put = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            let big_enough = area
                .fetched
                .as_ref()
                .is_some_and(|(_, _, bytes)| *bytes >= total);
            if !big_enough {
                let bytes = total.next_multiple_of(FETCH_STEP);
                area.fetched = self
                    .shared_buffer(hostmem::HostPool::ReadBack, bytes)
                    .map(|(buffer, mapped)| (buffer, mapped as usize, bytes));
            }
            let Some((into, base, _)) = &area.fetched else {
                end_on_gpu_failure(format_args!(
                    "no memory to fetch what shaders wrote to the card's memory ({total} bytes)"
                ));
            };
            let started = Instant::now();
            let (memory, list) = &area.fetch;
            // SAFETY: the pair's last run was waited for; the buffers live;
            // the fence and event are ours, under the submission lock.
            let outcome = unsafe {
                (|| -> Result<()> {
                    memory.Reset()?;
                    list.Reset(memory, None)?;
                    for &(index, lo, hi, at) in &pieces {
                        let copy = &plan.ranges[index].shadow;
                        list.CopyBufferRegion(into, at, &copy.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    crate::pegasus_submit::drain();
                    let closed: ID3D12CommandList = list.cast()?;
                    self.queues[MAIN].ExecuteCommandLists(&[Some(closed)]);
                    self.card_sent(MAIN);
                    let value = self.signal(last_signals, MAIN)?;
                    self.fences[MAIN].SetEventOnCompletion(value, self.event)?;
                    let was_working = submitter_working(false);
                    wait_card(
                        self.event,
                        "a submission waited for straight after it was sent",
                    );
                    submitter_stood(started);
                    submitter_working(was_working);
                    Ok(())
                })()
            };
            if let Err(why) = outcome {
                end_on_gpu_failure(format_args!(
                    "what shaders wrote to the card's memory could not be fetched ({why})"
                ));
            }
            CARD_STATS[3].fetch_add(pieces.len() as u64, Relaxed);
            CARD_STATS[4].fetch_add(total, Relaxed);
            CARD_STATS[5].fetch_add(1, Relaxed);
            CARD_STATS[6].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            let mut title = Vec::new();
            // SAFETY: the fetch ran, into the mapping at `base`.
            unsafe {
                put_back(
                    &pieces,
                    *base,
                    |&(_, lo, hi, at)| (lo, hi, at),
                    |a, b| a.0 == b.0,
                    |run| {
                        plan.ranges[run[0].0]
                            .shadow
                            .opening(run.iter().map(|&(_, lo, hi, _)| (lo, hi - lo)))
                    },
                    |&(index, ..), lo, fetched| {
                        put[index] += plan.ranges[index]
                            .shadow
                            .card_merge(lo, fetched, &mut title)
                    },
                );
            }
        }
        for (range, bytes) in plan.ranges.iter().zip(put) {
            COPY_BACK[1].fetch_add(bytes as u64, Relaxed);
            let (from, to) = range.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, bytes);
            let _ = (from, to);
        }
    }
}
