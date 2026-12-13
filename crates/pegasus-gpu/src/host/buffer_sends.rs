//! The buffer bytes the host sends ahead of a submission.
//!
//! Most go up on the copy queue, which neither host queue is ordered
//! against: pieces' bytes (`crate::pieces`), the bytes of buffer objects
//! and taken buffers queued_pieces for their copies (`shadow::owned_sends`)
//! and the fed graphics heap's (`crate::heapfeed`). Every host submission
//! from this one on goes behind them (`Host::behind_copies`). A readback
//! object's bytes instead go up on the graphics queue, behind every compute
//! flight the card may still run, since the layer copies it back behind
//! its writers and nothing the title does orders a CPU write into it
//! against that.
//!
//! On the copy queue the copies go in the order their bytes were taken.
//! `copy_stream::choose_runs` cuts them into runs whose copies write disjoint
//! bytes; a byte two runs write is written by the later run last. With
//! copy batching on (`PEGASUS_OPT_COPY_BATCH`) several runs share one list,
//! a copy-to-copy barrier between each two; otherwise, or where the list
//! cannot record that barrier, each run is a list and a call of its own.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0,
    D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_TYPE_GLOBAL, D3D12_GLOBAL_BARRIER,
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_UAV, ID3D12CommandList,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface as _;

use super::copy_stream::{self, CopyFacts};
use super::send_lists::Ahead;
use super::{
    COPIES_UNSIGNALLED, COPY_CLASSES, COPY_COUNTS, COPY_LIST_COUNT, Host, SendKind, Small,
    UploadCopy, UploadCopyRef, copy_runs, end_on_gpu_failure, keep_copy, keep_small, retire,
    retire_for_reaper,
};
use crate::agility12::CommandList12;
use crate::queues::{MAIN, SEND_READ_BACK_COPIES};
use crate::shadow::{self, QueuedUpload, Shadow};
use crate::{cardzones, heapfeed, pieces, sparse};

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
        COPIES_UNSIGNALLED.store(true, Relaxed);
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
        tally: &mut Tally,
    ) {
        let copies = self.copies;
        match fast {
            Some(fast) => crate::agility12::with_buffer_batch(|batch| {
                self.cuts
                    .record_run(run, self.describe, self.batched, |index, len| {
                        let copy = &copies[index];
                        batch.push(copy.dest, copy.dest_at, copy.source, copy.offset, len);
                        tally.add(copy.class, len);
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
                    tally.add(copy.class, len);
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
                plan.record(run, list, fast.as_ref(), &mut tally);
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
        if crate::pegasus_async::is_active() {
            let mut dests: Vec<usize> = Vec::with_capacity(lent.len().min(16));
            for copy in lent {
                let raw = copy.dest.as_raw() as usize;
                if !dests.contains(&raw) {
                    dests.push(raw);
                }
            }
            crate::pegasus_async::copy_wait_for_writes(&self.copy_queue, &dests);
        }
        let batched = crate::perf_flags::opt_copy_batch();
        let shape = |index: usize| {
            let copy = &lent[index];
            let (to, from) = (copy.dest.as_raw() as usize, copy.source.as_raw() as usize);
            (
                to,
                from,
                copy.dest_at,
                copy.offset,
                copy.bytes,
                copy.class as usize,
            )
        };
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

    /// First of everything ahead of submission `submission`: the bytes queued
    /// for pieces (`crate::pieces`) go up on the copy queue, the way the
    /// title's pager uses a copy queue of its own that nothing orders
    /// against its other queues. A piece's memory is a chunk
    /// of a reserved buffer mapped on the graphics queue (`crate::sparse`):
    /// the mappings taken so far go out first, and the copy queue waits
    /// for them (`Host::copies_wait_for_tiles`).
    pub(super) fn pieces_send(&self, submission: u64) {
        let _span = pegasus_tracy::zone!("pieces_send");
        let queued_pieces = pieces::take();
        if queued_pieces.is_empty() {
            return;
        }
        sparse::send(self);
        self.copies_wait_for_tiles();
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
    /// (`Host::card_before`), with copy batching on: pieces, the owned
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
        let chunks = pieces::take();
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
            if !chunks.is_empty() {
                sparse::send(self);
                self.copies_wait_for_tiles();
            }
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
                    && let Some(slot) = pre_wait_rt.as_deref_mut()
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
