//! The buffer bytes the host sends ahead of a submission.
//!
//! Shared geometry uploads follow their mappings on MAIN. Dedicated pieces,
//! buffer objects, taken buffers and the fed heap use COPY. Readback objects
//! keep their own graphics path. Every list keeps its inputs and destinations
//! alive through the submission.
//!
//! On the copy queue the copies go in the order their bytes were taken.
//! `copy_stream::choose_runs` cuts them into runs whose copies write disjoint
//! bytes; a byte two runs write is written by the later run last. With
//! copy batching on (`PEGASUS_OPT_COPY_BATCH`) several runs share one list,
//! a copy-to-copy barrier between each two; otherwise, or where the list
//! cannot record that barrier, each run is a list and a call of its own.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, Release};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0,
    D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_TYPE_GLOBAL, D3D12_GLOBAL_BARRIER,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, ID3D12CommandList, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface as _;

use super::copy_stream::{self, CopyFacts};
use super::send_lists::Ahead;
use super::{
    COPIES_UNSIGNALLED, COPY_CLASSES, COPY_COUNTS, COPY_LIST_COUNT, COPY_WORK_SEQ, Host, SendKind,
    Small, UploadCopy, UploadCopyRef, copy_runs, end_on_gpu_failure, keep_copy, keep_small, retire,
    retire_for_reaper,
};
use crate::agility12::CommandList12;
use crate::queues::{MAIN, SEND_COPIES, SEND_READ_BACK_COPIES};
use crate::shadow::{self, QueuedUpload, Shadow};
use crate::{cardzones, heapfeed, pieces};

/// `copy` lent out without touching its references.
fn lend(copy: &UploadCopy) -> UploadCopyRef<'_> {
    UploadCopyRef {
        class: copy.class,
        dest: &copy.dest,
        source: &copy.source,
        offset: copy.offset,
        dest_at: copy.dest_at,
        bytes: copy.bytes,
    }
}

fn facts(copy: &UploadCopyRef<'_>) -> CopyFacts {
    (
        copy.dest.as_raw() as usize,
        copy.source.as_raw() as usize,
        copy.dest_at,
        copy.offset,
        copy.bytes,
        copy.class as usize,
    )
}

/// What an owned send's bytes count as: a buffer object's, or a taken
/// buffer's.
fn class_of(owned: &QueuedUpload) -> SendKind {
    if owned.shadow.uploaded() {
        SendKind::Object
    } else {
        SendKind::TakenBuffer
    }
}

/// An owned send lent out as a copy into the start of its buffer.
fn lend_send(owned: &QueuedUpload) -> UploadCopyRef<'_> {
    let start_of_copy = 0;
    UploadCopyRef {
        class: class_of(owned),
        dest: &owned.shadow.buffer,
        source: &owned.source,
        offset: owned.offset,
        dest_at: start_of_copy,
        bytes: owned.bytes,
    }
}

/// Whether an owned send's copy is a readback object's.
fn is_readback(item: &QueuedUpload) -> bool {
    item.shadow.readback().is_some()
}

/// The copies and bytes of each class one copy queue list carries, added to
/// `COPY_COUNTS` once the list is sent.
struct Tally([u64; 2 * COPY_CLASSES]);

impl Tally {
    fn add(&mut self, class: SendKind, len: u64) {
        let first = 2 * class as usize;
        self.0[first] += 1;
        self.0[first + 1] += len;
    }

    /// One list sent: its counts, the list, and a signal the copy queue's
    /// fence now owes.
    fn book(self) {
        for (slot, value) in self
            .0
            .into_iter()
            .enumerate()
            .filter(|&(_, value)| value != 0)
        {
            COPY_COUNTS[slot].fetch_add(value, Relaxed);
        }
        COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Relaxed);
        COPY_WORK_SEQ.fetch_add(1, Release);
        COPIES_UNSIGNALLED.store(true, Release);
    }
}

/// The copy queue barrier between two runs in one list: copy writes before
/// it finish before copy writes after it start.
const RUN_AFTER_RUN: D3D12_GLOBAL_BARRIER = {
    let (stage, write) = (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
    D3D12_GLOBAL_BARRIER {
        SyncBefore: stage,
        SyncAfter: stage,
        AccessBefore: write,
        AccessAfter: write,
    }
};

/// One copy queue list's worth of runs: the copies, how they were cut, and
/// how they are described to `copy_stream`.
/// The fatal text where the copy queue has no list.
const NO_COPY_LIST: &str = "no list for the copy queue";

struct CopyRuns<'c, 'r, F> {
    copies: &'c [UploadCopyRef<'r>],
    cuts: copy_stream::CopyRuns,
    describe: F,
    batched: bool,
}

impl<F: Fn(usize) -> CopyFacts + Copy> CopyRuns<'_, '_, F> {
    /// Records run `run` into `list`: through the Agility SDK's batched
    /// buffer copies where the list takes them (`fast`), else copy by copy.
    fn record(
        &mut self,
        run: usize,
        list: &ID3D12GraphicsCommandList,
        fast: Option<&CommandList12>,
        mut recorded: impl FnMut(usize, u64),
    ) {
        let copies = self.copies;
        match fast {
            Some(fast) => crate::agility12::with_buffer_batch(|batch| {
                self.cuts
                    .record_run(run, self.describe, self.batched, |index, len| {
                        let copy = &copies[index];
                        batch.push(copy.dest, copy.dest_at, copy.source, copy.offset, len);
                        recorded(index, len);
                    });
                // SAFETY: the list is open; a run's destination ranges are
                // disjoint (`copy_stream::choose_runs`); the caller keeps every
                // buffer alive until the submission has finished.
                unsafe { batch.flush(fast) };
            }),
            None => self
                .cuts
                .record_run(run, self.describe, self.batched, |index, len| {
                    let copy = &copies[index];
                    // SAFETY: the list is open and the caller keeps both
                    // buffers alive; only contiguous ranges of one pair of
                    // buffers are joined.
                    unsafe {
                        list.CopyBufferRegion(
                            copy.dest,
                            copy.dest_at,
                            copy.source,
                            copy.offset,
                            len,
                        )
                    };
                    recorded(index, len);
                }),
        }
    }
}

impl Host {
    /// Records `runs` into the open copy list `small`, the barrier
    /// `between` ahead of every run but the first, sends it on the copy
    /// queue and keeps it until submission `kept_for` has finished.
    fn send_copy_runs<F: Fn(usize) -> CopyFacts + Copy>(
        &self,
        kept_for: u64,
        small: Small,
        plan: &mut CopyRuns<'_, '_, F>,
        runs: std::ops::Range<usize>,
        between: Option<&ID3D12GraphicsCommandList7>,
    ) {
        let list = &small.1;
        let fast = CommandList12::from_list(list);
        let mut tally = Tally([0; 2 * COPY_CLASSES]);
        let one_global = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: &RUN_AFTER_RUN,
            },
        };
        let first = runs.start;
        let sent = crate::submitzones::host(|| -> windows::core::Result<()> {
            for run in runs {
                if let Some(barriers) = between.filter(|_| run > first) {
                    // SAFETY: an open list; the barrier names no resource.
                    unsafe { barriers.Barrier(&[one_global]) };
                }
                let copies = plan.copies;
                plan.record(run, list, fast.as_ref(), |i, len| {
                    tally.add(copies[i].class, len)
                });
            }
            drop(fast);
            crate::bar_memory::flush_wc();
            // SAFETY: our open list, sent on the queue of its type; the
            // caller keeps what it reads and writes until `submission` has
            // finished.
            unsafe {
                list.Close()?;
                let whole: ID3D12CommandList = list.cast()?;
                self.copy_queue.ExecuteCommandLists(&[Some(whole)]);
            }
            Ok(())
        });
        if let Err(error) = sent {
            end_on_gpu_failure(format_args!(
                "copies could not be sent on the copy queue ({error})"
            ));
        }
        keep_copy(kept_for, small);
        tally.book();
    }

    /// Sends `ups` on the copy queue ahead of submission `submission`'s
    /// lists, in the order given; called under the submission lock. The
    /// queue's fence gets its signal where the next host submission is put
    /// behind the copies (`Host::behind_copies`): one signal covers all of
    /// one submission's sends. The lists come back into use once that
    /// submission has finished; until then the caller keeps the buffers.
    pub(crate) fn copy_send(&self, submission: u64, ups: &[UploadCopy]) {
        if ups.is_empty() {
            return;
        }
        let lent: Vec<UploadCopyRef<'_>> = ups.iter().map(lend).collect();
        self.copy_send_refs(submission, &lent);
    }

    /// [`Host::copy_send`] for borrowed copies, which costs no reference
    /// counting per copy. A copy all of whose bytes later ones write is
    /// left out.
    pub(crate) fn copy_send_refs(&self, submission: u64, lent: &[UploadCopyRef<'_>]) {
        let _span = pegasus_tracy::zone!("copy_send");
        if lent.is_empty() {
            return;
        }
        if crate::pegasus_async::has_tracked_reads() {
            let mut dests: Vec<usize> = Vec::with_capacity(lent.len().min(32));
            let mut seen = super::FastSet::default();
            let mut last_raw = 0usize;
            for copy in lent {
                let raw = copy.dest.as_raw() as usize;
                if raw != last_raw {
                    last_raw = raw;
                    if seen.insert(raw) {
                        dests.push(raw);
                    }
                }
            }
            crate::pegasus_async::copy_wait_for_writes(&self.copy_queue, &dests);
        }
        let batched = crate::perf_flags::opt_copy_batch();
        let shape = |index: usize| facts(&lent[index]);
        let runs = copy_stream::choose_runs(lent.len(), shape, || copy_runs(lent));
        let run_count = runs.run_count();
        if run_count == 0 {
            return;
        }
        let mut plan = CopyRuns {
            copies: lent,
            cuts: runs,
            describe: shape,
            batched,
        };
        let mut open_first: Option<Small> = None;
        if batched && run_count > 1 {
            let Some(small) = self.copy_list() else {
                end_on_gpu_failure(format_args!("{NO_COPY_LIST}"));
            };
            match small.1.cast::<ID3D12GraphicsCommandList7>() {
                Ok(barriers) => {
                    self.send_copy_runs(
                        submission,
                        small,
                        &mut plan,
                        0..run_count,
                        Some(&barriers),
                    );
                    return;
                }
                // No enhanced barriers: a list per run, this one first.
                Err(_) => open_first = Some(small),
            }
        }
        for run in 0..run_count {
            let Some(small) = open_first.take().or_else(|| self.copy_list()) else {
                end_on_gpu_failure(format_args!("{NO_COPY_LIST}"));
            };
            self.send_copy_runs(submission, small, &mut plan, run..run + 1, None);
        }
    }

    /// Take a batch once. Only dedicated buffers can leave here for COPY.
    /// Every shared store uses MAIN for its entire lifetime, including
    /// committed fallback and uploads with no tile changes.
    fn route_pieces(
        &self,
        submission: u64,
        batch: pieces::Uploads,
        mut ahead: Ahead<'_>,
        pre_wait_rt: Option<&mut Option<u64>>,
    ) -> Vec<UploadCopy> {
        // Consume verified worker results or the original snapshot immediately.
        // Ordinary upload retirement keeps each selected source alive.
        let pieces::Uploads {
            mut shared,
            mut dedicated,
            shared_seqs,
            dedicated_seqs,
            mut direct_dma,
        } = batch;
        if shared.is_empty() && dedicated.is_empty() && direct_dma.is_empty() {
            return dedicated;
        }
        crate::sparse::send(self);

        if !direct_dma.is_empty() {
            let mut extra_shared: Vec<(u64, UploadCopy)> = Vec::new();
            let mut extra_dedicated: Vec<(u64, UploadCopy)> = Vec::new();
            for item in &mut direct_dma {
                let (source, offset) = item.source();
                let copy = UploadCopy {
                    dest: item.dest.clone(),
                    dest_at: item.dest_offset,
                    source,
                    offset,
                    bytes: u64::from(item.raw_size),
                    class: SendKind::Pieces,
                };
                if item.is_shared {
                    extra_shared.push((item.seq, copy));
                } else {
                    extra_dedicated.push((item.seq, copy));
                }
            }

            if !extra_shared.is_empty() {
                shared = pieces::merge_ordered_uploads(shared, &shared_seqs, extra_shared);
            }
            if !extra_dedicated.is_empty() {
                dedicated =
                    pieces::merge_ordered_uploads(dedicated, &dedicated_seqs, extra_dedicated);
            }
            pieces::dma_routed(&direct_dma, submission);
        }

        if !dedicated.is_empty() {
            self.copies_wait_for_tiles();
        }
        if shared.is_empty() {
            return dedicated;
        }

        self.graphics_send(SEND_COPIES, |_| false);
        let lent: Vec<_> = shared.iter().map(lend).collect();
        if crate::pegasus_async::has_tracked_reads() {
            let mut targets = Vec::with_capacity(lent.len().min(32));
            let mut seen = super::FastSet::default();
            let mut last_key = 0usize;
            for item in &lent {
                let key = item.dest.as_raw() as usize;
                if key != last_key {
                    last_key = key;
                    if seen.insert(key) {
                        targets.push(key);
                    }
                }
            }
            if let Some(hazard) = crate::pegasus_async::hazard_fence_for(&targets) {
                if ahead.is_some()
                    && let Some(slot) = pre_wait_rt
                {
                    *slot = Some(slot.map_or(hazard, |old| old.max(hazard)));
                } else {
                    crate::pegasus_submit::drain();
                    crate::pegasus_async::direct_wait(&self.queues[MAIN], MAIN, hazard);
                }
            }
        }
        let small = self.send_list(
            ahead.is_some(),
            "layer: shared geometry uploads",
            "no host list for shared geometry",
        );
        record_shared(&small.1, &lent);
        drop(lent);
        if self.send_off(
            &small.1,
            small.0.allocator_raw(),
            &mut ahead,
            "shared geometry upload failed",
        ) {
            self.card_sent(MAIN);
        }
        keep_small(submission, small, Vec::new());
        pieces::sent(&shared);
        let bytes = shared.iter().fold(0usize, |sum, piece| {
            sum.saturating_add(piece.bytes as usize)
        });
        retire_for_reaper(bytes, shared);
        dedicated
    }

    #[cfg(test)]
    pub(super) fn pieces_send(&self, submission: u64) {
        self.pieces_send_with_rt(submission, None, None);
    }

    /// Without batching, only dedicated uploads need their own copy list.
    pub(super) fn pieces_send_with_rt(
        &self,
        submission: u64,
        ahead: Ahead<'_>,
        pre_wait_rt: Option<&mut Option<u64>>,
    ) {
        let _span = pegasus_tracy::zone!("pieces_send");
        let queued_pieces = self.route_pieces(submission, pieces::take(), ahead, pre_wait_rt);
        if queued_pieces.is_empty() {
            return;
        }
        self.copy_send(submission, &queued_pieces);
        pieces::sent(&queued_pieces);
        // Kept until this submission has finished, whose queue runs behind
        // the copies: the upload memory and the buffer written (a piece's
        // own buffer can be let go before its copy has run).
        let whole_vec = crate::perf_flags::opt_copy_batch();
        if whole_vec {
            retire(queued_pieces);
        } else {
            for piece in queued_pieces {
                retire(piece.source);
                retire(piece.dest);
            }
        }
    }

    /// Ahead of submission `submission`'s lists, and of the card's other copies
    /// (`Host::card_before`), with copy batching on: dedicated pieces, the owned
    /// sends that are not readback objects' and the fed heap's queued
    /// copies, in one [`Host::copy_send_refs`] with no reference counting
    /// per copy and one retirement; then the readback objects' bytes on
    /// the graphics queue, riding in the submission's call where `gathered`
    /// gathers its lists.
    ///
    /// Each owned send was taken at the title's event for its bytes into a
    /// buffer of its own in the card's memory. On the console a CPU write
    /// there is seen by all GPU work that has not run, so the title itself
    /// keeps lists still to run from depending on those bytes as they were;
    /// nothing the layer's own work does reads or writes these copies.
    #[cfg(test)]
    pub(super) fn small_and_heap_send(&self, submission: u64, gathered: Ahead<'_>) {
        self.small_and_heap_send_with_rt(submission, gathered, None);
    }

    pub(super) fn small_and_heap_send_with_rt(
        &self,
        submission: u64,
        mut gathered: Ahead<'_>,
        mut pre_wait_rt: Option<&mut Option<u64>>,
    ) {
        let _span = pegasus_tracy::zone!("small_and_heap_send");
        let chunks = self.route_pieces(
            submission,
            pieces::take(),
            gathered.as_deref_mut(),
            pre_wait_rt.as_deref_mut(),
        );
        let waiting_sends = if shadow::owned_uploads_pending() {
            shadow::owned_sends(submission)
        } else {
            Vec::new()
        };
        let (readbacks, bound): (Vec<_>, Vec<_>) = waiting_sends.into_iter().partition(is_readback);
        let fed = if heapfeed::copies_waiting() {
            heapfeed::take_for_send(submission)
        } else {
            None
        };
        let heap_len = fed.as_ref().map_or(0, |(queued, ..)| queued.len());
        let pending_copies = chunks.len() + bound.len() + heap_len;
        if pending_copies != 0 {
            let mut lent: Vec<UploadCopyRef<'_>> = Vec::with_capacity(pending_copies);
            lent.extend(chunks.iter().map(lend));
            lent.extend(bound.iter().map(lend_send));
            if let Some((queued, arenas, target)) = &fed {
                let fed_class = SendKind::HeapFeed;
                lent.extend(queued.iter().map(|feed| UploadCopyRef {
                    class: fed_class,
                    dest: target,
                    source: feed.source(arenas),
                    offset: feed.offset,
                    dest_at: feed.title_at,
                    bytes: feed.bytes,
                }));
            }
            self.copy_send_refs(submission, &lent);
            drop(lent);
            if !chunks.is_empty() {
                pieces::sent(&chunks);
            }
            // Kept until this submission has finished: the pieces, the
            // upload buffers of their own, the copies written.
            let mut bytes = chunks.iter().fold(0usize, |sum, piece| {
                sum.saturating_add(piece.bytes as usize)
            });
            let mut uploads: Vec<ID3D12Resource> = Vec::new();
            let mut written: Vec<Arc<Shadow>> = Vec::with_capacity(bound.len());
            for item in bound {
                if item.source_owned() {
                    bytes = bytes.saturating_add(item.bytes as usize);
                    uploads.push(item.source);
                }
                written.push(item.shadow);
            }
            if let Some((queued, _arenas, _target)) = fed {
                for own in queued
                    .into_iter()
                    .filter_map(|feed| feed.own_buffer.map(|buffer| (buffer, feed.bytes)))
                {
                    bytes = bytes.saturating_add(own.1 as usize);
                    uploads.push(own.0);
                }
            }
            if !(chunks.is_empty() && uploads.is_empty() && written.is_empty()) {
                retire_for_reaper(bytes, (chunks, uploads, written));
            }
        }
        if readbacks.is_empty() {
            return;
        }
        if crate::pegasus_async::is_active() {
            let dests: Vec<usize> = readbacks
                .iter()
                .map(|item| item.shadow.buffer.as_raw() as usize)
                .collect();
            if let Some(hazard) = crate::pegasus_async::hazard_fence_for(&dests) {
                if gathered.is_some()
                    && let Some(slot) = pre_wait_rt
                {
                    *slot = Some(slot.map_or(hazard, |cur| cur.max(hazard)));
                } else {
                    crate::pegasus_submit::drain();
                    crate::pegasus_async::direct_wait(&self.queues[MAIN], MAIN, hazard);
                }
            }
        }
        self.graphics_send(SEND_READ_BACK_COPIES, |touch| {
            readbacks
                .iter()
                .any(|item| touch.names(Arc::as_ptr(&item.shadow) as usize))
        });
        let small = self.send_list(
            gathered.is_some(),
            "layer: readback objects' bytes up",
            "no host list to send readback objects' bytes up",
        );
        record_readbacks(&small.1, &readbacks);
        if self.send_off(
            &small.1,
            small.0.allocator_raw(),
            &mut gathered,
            "readback objects' bytes could not be sent up",
        ) {
            self.card_sent(MAIN);
        }
        let mut copies: Vec<Arc<Shadow>> = Vec::with_capacity(readbacks.len());
        let mut uploads: Vec<ID3D12Resource> = Vec::new();
        let mut released = 0usize;
        for item in readbacks {
            if item.source_owned() {
                released = released.saturating_add(item.bytes as usize);
                uploads.push(item.source);
            }
            copies.push(item.shadow);
        }
        if !uploads.is_empty() {
            retire_for_reaper(released, uploads);
        }
        keep_small(submission, small, copies);
    }

    /// [`Host::small_and_heap_send`] with copy batching off: the owned
    /// sends' bytes only, the readback objects' on the graphics queue in a
    /// call of their own, the others on the copy queue ([`Host::copy_send`]).
    pub(super) fn small_send(&self, submission: u64) {
        let _span = pegasus_tracy::zone!("small_send");
        let waiting_sends = if shadow::owned_uploads_pending() {
            shadow::owned_sends(submission)
        } else {
            Vec::new()
        };
        if waiting_sends.is_empty() {
            return;
        }
        let (readbacks, bound): (Vec<_>, Vec<_>) = waiting_sends.into_iter().partition(is_readback);
        if !bound.is_empty() {
            let held: Vec<UploadCopy> = bound
                .iter()
                .map(|item| {
                    let lent = lend_send(item);
                    UploadCopy {
                        class: lent.class,
                        dest: lent.dest.clone(),
                        source: lent.source.clone(),
                        offset: lent.offset,
                        dest_at: lent.dest_at,
                        bytes: lent.bytes,
                    }
                })
                .collect();
            self.copy_send(submission, &held);
            // Kept until this submission has finished, whose queue runs
            // behind the copies: the copies written and the upload buffers
            // of their own (an arena keeps its pieces until then).
            for item in bound {
                if item.source_owned() {
                    retire(item.source);
                }
                retire(item.shadow);
            }
        }
        if readbacks.is_empty() {
            return;
        }
        if crate::pegasus_async::is_active() {
            let dests: Vec<usize> = readbacks
                .iter()
                .map(|item| item.shadow.buffer.as_raw() as usize)
                .collect();
            if let Some(hazard) = crate::pegasus_async::hazard_fence_for(&dests) {
                crate::pegasus_submit::drain();
                crate::pegasus_async::direct_wait(&self.queues[MAIN], MAIN, hazard);
            }
        }
        self.graphics_send(SEND_READ_BACK_COPIES, |touch| {
            readbacks
                .iter()
                .any(|item| touch.names(Arc::as_ptr(&item.shadow) as usize))
        });
        let small = self.send_list(
            false,
            "layer: readback objects' bytes up",
            "no host list to send readback objects' bytes up",
        );
        let list = &small.1;
        record_readbacks(list, &readbacks);
        cardzones::layer_close(list);
        let sent = crate::submitzones::host(|| -> windows::core::Result<()> {
            // SAFETY: our open list, recorded above; the buffers it names
            // are held with it until this submission has finished.
            unsafe {
                list.Close()?;
                crate::pegasus_submit::drain();
                self.queues[MAIN].ExecuteCommandLists(&[Some(list.cast()?)]);
            }
            Ok(())
        });
        if let Err(error) = sent {
            end_on_gpu_failure(format_args!(
                "readback objects' bytes could not be sent up ({error})"
            ));
        }
        self.card_sent(MAIN);
        let mut copies: Vec<Arc<Shadow>> = Vec::new();
        for item in readbacks {
            // An arena keeps its pieces until this submission has finished.
            if item.source_owned() {
                retire(item.source);
            }
            copies.push(item.shadow);
        }
        keep_small(submission, small, copies);
    }
}

/// Reuse the copy planner and Agility batching. Each run is disjoint.
/// Return only its written buffers to COMMON before another run or the
/// title's lists, which may be part of the same ExecuteCommandLists.
fn record_shared(list: &ID3D12GraphicsCommandList, lent: &[UploadCopyRef<'_>]) {
    let shape = |index: usize| facts(&lent[index]);
    let mut plan = CopyRuns {
        copies: lent,
        cuts: copy_stream::choose_runs(lent.len(), shape, || copy_runs(lent)),
        describe: shape,
        batched: crate::perf_flags::opt_copy_batch(),
    };
    let fast = CommandList12::from_list(list);
    let mut seen_targets = super::FastSet::default();
    let mut barriers = Vec::new();
    for run in 0..plan.cuts.run_count() {
        let mut last_raw = 0usize;
        plan.record(run, list, fast.as_ref(), |i, _| {
            let dest = lent[i].dest;
            let raw = dest.as_raw() as usize;
            if raw != last_raw {
                last_raw = raw;
                if seen_targets.insert(raw) {
                    barriers.push(super::transition(
                        dest,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COMMON,
                    ));
                }
            }
        });
        if !barriers.is_empty() {
            // SAFETY: the copies promoted these buffers from COMMON to
            // COPY_DEST. The submission holds every borrowed resource.
            unsafe { list.ResourceBarrier(&barriers) };
            barriers.clear();
            seen_targets.clear();
        }
    }
    crate::bar_memory::flush_wc();
}

#[test]
#[ignore = "run alone with PEGASUS_D3D12_DEBUG=1 and tiled resources tier 2"]
fn shared_uploads_ride_main_with_overlaps_and_no_remap() {
    use crate::hostmem::HostPool;
    use crate::sparse::{Purpose, Reserved};

    let host = super::host().expect("D3D12 host");
    assert!(host.messages.is_some());
    let mut held = host.submitted.lock().unwrap();
    const TILE: u64 = 65536;
    let store = Reserved::make(TILE, TILE, D3D12_RESOURCE_STATE_COMMON, Purpose::Geometry)
        .expect("reserved geometry");
    let _span = store.span(0, TILE).unwrap();
    let dst = store.buffer();
    let own = host.uav_buffer(HostPool::Geometry, 4096).unwrap();
    let (src, data) = host.upload_buffer(HostPool::Upload, 4096).unwrap();
    let out = host.read_back_buffer(HostPool::ReadBack, 384).unwrap();
    // SAFETY: both regions are within the live mapped upload.
    unsafe {
        data.add(128).write_bytes(0x31, 256);
        data.add(1024).write_bytes(0x72, 256);
    }
    let upload = |dest: &ID3D12Resource, offset, dest_at| UploadCopy {
        class: SendKind::Pieces,
        source: src.clone(),
        offset,
        dest: dest.clone(),
        dest_at,
        bytes: 256,
    };
    let count = COPY_COUNTS[COPY_LIST_COUNT].load(Relaxed);
    // Repeat with no new mapping, then read in the very same MAIN call.
    for (first, last, a, b) in [(128, 1024, 0x31, 0x72), (1024, 128, 0x72, 0x31)] {
        let mut ahead = super::send_lists::AheadLists::default();
        let batch = pieces::Uploads {
            shared: vec![upload(dst, first, 512), upload(dst, last, 640)],
            dedicated: vec![upload(&own, 128, 0)],
            ..Default::default()
        };
        let left = host.route_pieces(u64::MAX, batch, Some(&mut ahead), None);
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].dest.as_raw(), own.as_raw());
        assert_eq!(ahead.len(), 1);
        assert_eq!(COPY_COUNTS[COPY_LIST_COUNT].load(Relaxed), count);
        let read = host.small_list().unwrap();
        // SAFETY: the source span, destination, upload and lists are held
        // until the fence following both lists has completed.
        unsafe {
            read.1.CopyBufferRegion(&out, 0, dst, 512, 384);
            read.1.Close().unwrap();
        }
        read.0.list_closed();
        ahead.push(Some(read.1.cast().unwrap()), read.0.allocator_raw());
        let fence = host.send_lists(&mut held, MAIN, &ahead.lists).unwrap();
        let started = std::time::Instant::now();
        // SAFETY: the fence belongs to MAIN and Map follows completion.
        let bytes = unsafe {
            while host.fences[MAIN].GetCompletedValue() < fence {
                assert!(started.elapsed().as_secs() < 10);
                std::thread::yield_now();
            }
            host.device.GetDeviceRemovedReason().unwrap();
            let mut ptr = std::ptr::null_mut();
            out.Map(0, None, Some(&mut ptr)).unwrap();
            let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), 384).to_vec();
            out.Unmap(0, None);
            bytes
        };
        assert_eq!(&bytes[..128], &[a; 128]);
        assert_eq!(&bytes[128..], &[b; 256]);
        assert_eq!(host.log_messages(), None);
    }
}

/// Into `list`: a barrier behind every shader write of submissions before,
/// then each readback object's bytes into its copy, oldest first (a later
/// send holds later bytes).
fn record_readbacks(list: &ID3D12GraphicsCommandList, sends: &[QueuedUpload]) {
    crate::bar_memory::flush_wc();
    let behind_writes = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: the list's last submission has finished; the buffers are
    // live and held with the list until this one has.
    unsafe {
        list.ResourceBarrier(&[behind_writes]);
        for item in sends {
            list.CopyBufferRegion(
                &item.shadow.buffer,
                0,
                &item.source,
                item.offset,
                item.bytes,
            );
        }
    }
}
