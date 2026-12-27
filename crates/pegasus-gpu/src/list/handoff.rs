//! Submissions taking the host side of title lists, and host lists given
//! back once they have run.
//!
//! A submission takes the host lists a title list recorded, because a queue
//! that waits for a fence runs them later and the title may reset its list
//! in the meantime. The title list is left a closed spare host list for its
//! next reset. Spares come from a pool of host lists that have run: making
//! them new and throwing them away after one run cost about a hundred a
//! frame in gameplay, each two command allocators and two lists and for
//! four in ten a budget and an argument buffer (one run: "104 host lists
//! made 21.2 ms" a frame, plus the graphics kernel's time to free them).

use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, Once};

use super::split::Part;
use super::{TitleList, ValueWait};
use crate::draw::State as DrawState;
use crate::host::{HostList, ResubmitMarks};
use crate::object::This;

/// The host side of a submitted list, taken from it, with the upload
/// memory and the draw state (its dynamic descriptor slots) its commands
/// name, all kept until it has run. Fields drop in the order written.
pub(crate) struct Detached {
    host: HostList,
    blocks: Vec<Vec<u8>>,
    /// None for an earlier part of a cut list: the state goes with the
    /// list's last part.
    draw: Option<DrawState>,
}

impl Detached {
    pub(crate) fn host(&self) -> &HostList {
        &self.host
    }
}

/// Lists given to a queue for a submission whose lists were cut at waits:
/// per entry, the waits the queue stands at, the host lists it then runs,
/// and the order it runs them in.
pub(crate) type Staged = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// The most host lists kept idle between them. The count is above what a
/// frame's flights hold at once rather than a budget: a list dropped here is
/// made again at the next need, with its prelude's list and its budget and
/// argument buffers, and on Microsoft's runtime each of those is a graphics
/// kernel allocation mapped into the card's address space and unmapped
/// again (one run on Windows at 128: 45 host lists made a frame, 250
/// allocations a second, the card running packets 8% of the time; under
/// vkd3d-proton they are pieces of larger allocations, and 7 lists a frame
/// were made). Also the most cleared draw states kept.
const MOST_IDLE: usize = 1024;

/// The most scratch memory the idle host lists may keep between them (a
/// list keeps no scratch chunks over a reset).
const MOST_IDLE_BYTES: u64 = 256 << 20;

/// An idle host list and the scratch bytes it keeps.
struct Parked {
    host: HostList,
    kept: u64,
}

// SAFETY: D3D12 objects are free-threaded, and nobody touches a parked
// list until it is taken out again.
unsafe impl Send for Parked {}

/// Host lists that have run and were given back (`HostList::give_back`:
/// closed, holding no allocator), per host queue: graphics, then compute.
struct Pool {
    lists: [Vec<Parked>; 2],
    kept: u64,
}

impl Pool {
    const fn new() -> Self {
        Self {
            lists: [Vec::new(), Vec::new()],
            kept: 0,
        }
    }

    fn len(&self) -> usize {
        self.lists.iter().map(Vec::len).sum()
    }

    fn take(&mut self, compute: bool) -> Option<HostList> {
        let parked = self.lists[usize::from(compute)].pop()?;
        self.kept -= parked.kept;
        Some(parked.host)
    }

    fn take_many(&mut self, compute: bool, count: usize) -> Vec<HostList> {
        let bucket = &mut self.lists[usize::from(compute)];
        let n = count.min(bucket.len());
        if n == 0 {
            return Vec::new();
        }
        let start = bucket.len() - n;
        let mut out = Vec::with_capacity(n);
        for parked in bucket.drain(start..) {
            self.kept -= parked.kept;
            out.push(parked.host);
        }
        out
    }

    /// Parks `host` if the pool has room for it; otherwise gives it back.
    fn admit(&mut self, queue: usize, host: HostList, kept: u64) -> Option<HostList> {
        if self.len() >= MOST_IDLE || self.kept + kept > MOST_IDLE_BYTES {
            return Some(host);
        }
        self.lists[queue].push(Parked { host, kept });
        self.kept += kept;
        None
    }
}

static IDLE: Mutex<Pool> = Mutex::new(Pool::new());

/// Cleared draw states (`State::wipe`) of lists that have run. A
/// submission hands one to each list it takes the state from; a new state
/// would grow its vectors and maps again in every recording.
static CLEARED_STATES: Mutex<Vec<DrawState>> = Mutex::new(Vec::new());

fn idle() -> MutexGuard<'static, Pool> {
    IDLE.lock().unwrap_or_else(|e| e.into_inner())
}

fn cleared_states() -> MutexGuard<'static, Vec<DrawState>> {
    CLEARED_STATES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Spares and cleared draw states popped once per global pool upfront for a
/// submission's [`detach`] or [`detach_parts`] call. Any unconsumed entries
/// (for instance if a fallback list creation fails) are returned on drop.
struct DetachBatch {
    spares: [Vec<HostList>; 2],
    states: Vec<DrawState>,
}

impl DetachBatch {
    fn pop(gfx_need: usize, compute_need: usize) -> Self {
        let total_need = gfx_need + compute_need;
        if total_need == 0 {
            return Self {
                spares: [Vec::new(), Vec::new()],
                states: Vec::new(),
            };
        }
        let spares = {
            let mut pool = idle();
            [
                pool.take_many(false, gfx_need),
                pool.take_many(true, compute_need),
            ]
        };
        let states = {
            let mut keep = cleared_states();
            let n = total_need.min(keep.len());
            if n > 0 {
                let start = keep.len() - n;
                keep.split_off(start)
            } else {
                Vec::new()
            }
        };
        Self { spares, states }
    }

    /// A closed spare host list for a submitted title list: from the local
    /// batch first, otherwise newly created outside all pool locks.
    fn take_spare(&mut self, compute: bool) -> Option<HostList> {
        if let Some(parked) = self.spares[usize::from(compute)].pop() {
            return Some(parked);
        }
        let made = crate::host::host()?.new_closed_list_for(compute).ok();
        made.map(|mut host| {
            host.mark_for_title();
            host
        })
    }

    /// A cleared draw state from the local batch, or a fresh default outside
    /// all pool locks.
    fn take_state(&mut self) -> DrawState {
        self.states.pop().unwrap_or_default()
    }
}

impl Drop for DetachBatch {
    fn drop(&mut self) {
        if !self.spares[0].is_empty() || !self.spares[1].is_empty() {
            let mut pool = idle();
            for (queue, spares) in self.spares.iter_mut().enumerate() {
                for host in spares.drain(..) {
                    let kept = host.scratch_kept();
                    let _ = pool.admit(queue, host, kept);
                }
            }
        }
        if !self.states.is_empty() {
            let mut keep = cleared_states();
            for state in self.states.drain(..) {
                if keep.len() >= MOST_IDLE {
                    break;
                }
                keep.push(state);
            }
        }
    }
}

/// Counts unique non-null lists with a host list needing graphics vs compute spares.
fn count_detach_needs(lists: &[This]) -> (usize, usize) {
    let mut gfx = 0usize;
    let mut compute = 0usize;
    for (i, &this) in lists.iter().enumerate() {
        if this.is_null() || lists[..i].contains(&this) {
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records into it.
        let list = unsafe { TitleList::at(this) };
        if list.host.is_none() {
            continue;
        }
        if list.on_compute() {
            compute += 1;
        } else {
            gfx += 1;
        }
    }
    (gfx, compute)
}

/// A host list open for recording on one of this thread's allocators, for
/// the part after a cut: an idle one, or a new one.
pub(super) fn fresh_list(compute: bool) -> Option<HostList> {
    let parked = idle().take(compute);
    if let Some(host) = parked {
        host.reopen();
        return Some(host);
    }
    let made = crate::host::host()?.new_list_for(compute).ok();
    made.map(|mut host| {
        host.mark_for_title();
        host
    })
}

/// Gives title list `list` a spare host list from `batch` and returns the one
/// it recorded into; none if there is no spare (the list keeps its own) or
/// the list had no host list.
fn swap_host(list: &mut TitleList, batch: &mut DetachBatch) -> Option<HostList> {
    let hl = list.host.as_ref()?;
    hl.coalesce.finish_or_cancel_early_replay(hl);
    let spare = batch.take_spare(list.on_compute())?;
    list.host.replace(spare)
}

/// A submission takes `first`, the first host list of title list `list`:
/// it is told what the title list holds that the host lists do not show
/// ([`ResubmitMarks`]). A list submitted again with no reset in between (the
/// title's setup lists, recorded once) has by then a host side that was
/// given back and holds nothing, so it does not run: what the first
/// submission ran is not run again, but its pipeline syncs are (see the
/// host's submission).
fn taking(list: &TitleList, first: &HostList) {
    use std::sync::atomic::Ordering::Relaxed;
    let seen = &list.submitted;
    let repeat = seen.once.swap(true, Relaxed);
    if !repeat {
        seen.worked.store(!first.untouched(), Relaxed);
    }
    first.mark(ResubmitMarks {
        waits_first: seen.syncs.load(Relaxed) > 0,
        resubmitted: repeat,
        did_work: repeat && seen.worked.load(Relaxed),
    });
}

/// What a submission takes from a title list besides its last host list.
struct Stripped {
    parts: Vec<Part>,
    gate: Vec<ValueWait>,
    blocks: Vec<Vec<u8>>,
    draw: DrawState,
}

/// Takes the earlier parts, the waits in front of the current host list
/// (if `with_gate`), the upload memory and the draw state from `list`,
/// which is left a cleared state from `batch`.
fn strip(list: &mut TitleList, with_gate: bool, batch: &mut DetachBatch) -> Stripped {
    let parts = std::mem::take(&mut list.split.closed);
    let gate = if with_gate {
        std::mem::take(&mut list.split.gate)
    } else {
        Vec::new()
    };
    let blocks = if list.has_blocks.swap(false, Ordering::AcqRel) {
        std::mem::take(&mut *list.blocks.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        Vec::new()
    };
    let cleared = batch.take_state();
    let draw = list.draw.replace_on_submit(cleared);
    Stripped {
        parts,
        gate,
        blocks,
        draw,
    }
}

/// Takes the host sides of submitted lists that have no waits for memory
/// values, each once however often the submission names it, and leaves
/// each list a closed spare for its next reset. Returns what was taken and
/// the order the submission runs it in. A list cut at its bottom-of-pipe
/// writes (`split::end_at_write`) gives its parts in order, its upload
/// memory and draw state going with the last.
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let (gfx_need, compute_need) = count_detach_needs(lists);
    let unique_need = gfx_need + compute_need;
    if unique_need == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut batch = DetachBatch::pop(gfx_need, compute_need);
    let mut out: Vec<Detached> = Vec::with_capacity(lists.len());
    let mut order: Vec<usize> = Vec::with_capacity(lists.len());
    // Lists taken so far, with their `order[start..end]` slice.
    let mut done_lists: Vec<(This, usize, usize)> = Vec::with_capacity(unique_need);
    for &this in lists.iter().filter(|this| !this.is_null()) {
        if let Some(&(_, start, end)) = done_lists.iter().find(|(other, _, _)| *other == this) {
            order.extend_from_within(start..end);
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { TitleList::at_mut(this) };
        let Some(last) = swap_host(list, &mut batch) else {
            continue;
        };
        taking(
            list,
            list.split.closed.first().map_or(&last, |part| &part.host),
        );
        let Stripped {
            parts,
            blocks,
            draw,
            ..
        } = strip(list, false, &mut batch);
        let start = order.len();
        for part in parts {
            order.push(out.len());
            out.push(Detached {
                host: part.host,
                blocks: Vec::new(),
                draw: None,
            });
        }
        order.push(out.len());
        out.push(Detached {
            host: last,
            blocks,
            draw: Some(draw),
        });
        done_lists.push((this, start, order.len()));
    }
    (out, order)
}

/// Takes the host sides of submitted lists that were cut at their waits,
/// part by part, and leaves each list a closed spare as [`detach`] does.
/// The entries come in the order the queue runs them: every part with
/// waits starts a new one, and host lists without waits join the entry
/// before them. A list's upload memory and draw state go with its last
/// part, which runs last.
///
/// shortcut: when the submission names a list again, it runs again only if
/// the list has no wait and its host lists sit in the entry being filled;
/// if not, the repeat is dropped (said once).
pub(crate) fn detach_parts(lists: &[This]) -> Staged {
    let (gfx_need, compute_need) = count_detach_needs(lists);
    let unique_need = gfx_need + compute_need;
    if unique_need == 0 {
        return Vec::new();
    }
    let mut batch = DetachBatch::pop(gfx_need, compute_need);
    let mut entries: Staged = vec![(Vec::new(), Vec::new(), Vec::new())];
    // Lists taken so far: for one without waits, its entry index and the
    // `entries[entry].2[start..end]` slice of its host lists there.
    let mut done_lists: Vec<(This, Option<(usize, usize, usize)>)> =
        Vec::with_capacity(unique_need);
    for &this in lists.iter().filter(|this| !this.is_null()) {
        if let Some(&(_, taken)) = done_lists.iter().find(|(other, _)| *other == this) {
            match taken {
                Some((entry, start, end)) if entry + 1 == entries.len() => {
                    entries[entry].2.extend_from_within(start..end);
                }
                _ => {
                    static WARNED: Once = Once::new();
                    WARNED.call_once(|| {
                        tracing::warn!(
                            "command lists: a submission that waits for memory values names a \
                             list twice; it runs once (said once)"
                        )
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { TitleList::at_mut(this) };
        let Some(last) = swap_host(list, &mut batch) else {
            continue;
        };
        taking(
            list,
            list.split.closed.first().map_or(&last, |part| &part.host),
        );
        let Stripped {
            parts,
            gate,
            blocks,
            draw,
        } = strip(list, true, &mut batch);
        let waitless = gate.is_empty() && parts.iter().all(|part| part.waits.is_empty());
        let earlier = parts.into_iter().map(|part| {
            let detached = Detached {
                host: part.host,
                blocks: Vec::new(),
                draw: None,
            };
            (part.waits, detached)
        });
        let final_part = Detached {
            host: last,
            blocks,
            draw: Some(draw),
        };
        let entry_idx = entries.len() - 1;
        let start = entries[entry_idx].2.len();
        for (waits, detached) in earlier.chain(std::iter::once((gate, final_part))) {
            if !waits.is_empty() {
                entries.push((waits, Vec::new(), Vec::new()));
            }
            let Some((_, hosts, runs)) = entries.last_mut() else {
                unreachable!("the entries start with one")
            };
            runs.push(hosts.len());
            hosts.push(detached);
        }
        let end = entries[entry_idx].2.len();
        done_lists.push((this, waitless.then_some((entry_idx, start, end))));
    }
    // The first entry is empty when the first list starts with a wait.
    entries.retain(|(_, hosts, _)| !hosts.is_empty());
    entries
}

/// A submission of `lists` has run: each list without waits gives its
/// descriptor tables' slots back (`State::tables_done`). A list cut at
/// waits keeps them; its state went with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists.iter().filter(|this| !this.is_null()) {
        // SAFETY: the title passes our lists.
        let list = unsafe { TitleList::at(this) };
        if !list.split.has_waits() {
            list.draw.with_closed_mut(DrawState::tables_done);
        }
    }
}

/// Host sides whose submission has run (submissions are waited for; `ran`
/// names the ones it ran, by their place in `lists`). What they held is
/// let go, their draw states are cleared and kept, and the host lists that
/// ran are given back with their allocators and parked for
/// [`fresh_list`] and [`spare_list`].
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    let batched = crate::perf_flags::opt_list_reuse();
    if batched {
        recycle_batched(lists, ran);
    } else {
        recycle_each(lists, ran);
    }
}

#[cfg(feature = "diagnostics")]
fn count(what: crate::copystat::C) {
    crate::copystat::add(what, 1);
}

/// [`recycle`] taking each pool's lock once for the whole batch.
fn recycle_batched(lists: Vec<Detached>, ran: &[usize]) {
    let mut cleared = Vec::with_capacity(lists.len());
    let mut parking = Vec::with_capacity(lists.len());
    let mut room_used = idle().len();
    for (
        index,
        Detached {
            host: done,
            blocks,
            draw,
        },
    ) in lists.into_iter().enumerate()
    {
        if let Some(mut draw) = draw {
            draw.wipe();
            cleared.push(draw);
        }
        drop(blocks);
        if !ran.contains(&index) {
            #[cfg(feature = "diagnostics")]
            count(crate::copystat::C::HostListsNotRun);
            continue;
        }
        if room_used >= MOST_IDLE {
            #[cfg(feature = "diagnostics")]
            count(crate::copystat::C::HostListsOver);
            continue;
        }
        let queue = usize::from(done.is_compute());
        done.give_back();
        let kept = done.scratch_kept();
        parking.push((queue, done, kept));
        room_used += 1;
    }
    if !cleared.is_empty() {
        let mut keep = cleared_states();
        for draw in cleared {
            if keep.len() >= MOST_IDLE {
                break;
            }
            keep.push(draw);
        }
    }
    if !parking.is_empty() {
        let mut pool = idle();
        for (queue, host, kept) in parking {
            if pool.admit(queue, host, kept).is_some() {
                #[cfg(feature = "diagnostics")]
                count(crate::copystat::C::HostListsOver);
            }
        }
    }
}

/// [`recycle`] taking the pools' locks list by list.
fn recycle_each(lists: Vec<Detached>, ran: &[usize]) {
    for (
        index,
        Detached {
            host: done,
            blocks,
            draw,
        },
    ) in lists.into_iter().enumerate()
    {
        // The descriptor slots its commands named: the state is cleared as
        // dropping it would, and kept for another list.
        if let Some(mut draw) = draw {
            draw.wipe();
            let mut keep = cleared_states();
            if keep.len() < MOST_IDLE {
                keep.push(draw);
            }
        }
        drop(blocks);
        if !ran.contains(&index) {
            #[cfg(feature = "diagnostics")]
            count(crate::copystat::C::HostListsNotRun);
            continue;
        }
        let parked_now = idle().len();
        if parked_now >= MOST_IDLE {
            #[cfg(feature = "diagnostics")]
            count(crate::copystat::C::HostListsOver);
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, and so do its allocators' leases.
        let queue = usize::from(done.is_compute());
        done.give_back();
        let kept = done.scratch_kept();
        let refused = idle().admit(queue, done, kept);
        if refused.is_some() {
            #[cfg(feature = "diagnostics")]
            count(crate::copystat::C::HostListsOver);
        }
    }
}

#[cfg(test)]
pub(super) mod pool_access {
    //! What the pins need of the pools.
    use super::*;

    pub(in super::super) fn idle_count() -> usize {
        idle().len()
    }

    pub(in super::super) fn park(hosts: Vec<HostList>) {
        let mut pool = idle();
        for host in hosts {
            pool.lists[0].push(Parked { host, kept: 0 });
        }
    }

    pub(in super::super) fn park_compute(hosts: Vec<HostList>) {
        let mut pool = idle();
        for host in hosts {
            pool.lists[1].push(Parked { host, kept: 0 });
        }
    }

    pub(in super::super) fn empty() {
        let mut pool = idle();
        pool.lists[0].clear();
        pool.lists[1].clear();
        pool.kept = 0;
    }

    pub(in super::super) fn cleared_count() -> usize {
        cleared_states().len()
    }

    pub(in super::super) fn seed_cleared(count: usize) {
        let mut keep = cleared_states();
        for _ in 0..count {
            if keep.len() >= MOST_IDLE {
                break;
            }
            keep.push(DrawState::default());
        }
    }

    pub(in super::super) fn carries_state(taken: &Detached) -> bool {
        taken.draw.is_some()
    }

    pub(in super::super) fn carried_blocks(taken: &Detached) -> usize {
        taken.blocks.len()
    }
}
