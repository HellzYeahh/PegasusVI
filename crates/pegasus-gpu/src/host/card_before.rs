//! The card's work ahead of a submission for host copies kept in its own
//! memory (`crate::shadow::cards`), and the compare that follows the
//! submission's lists ([`Host::card_before`]).
//!
//! Ahead of the lists, in up to two lists of the layer's own: the CPU
//! bytes that changed since the last submission go up to each copy's card
//! side (and the pieces they fall in are hashed again), then the copies
//! between host copies the submission planned. Each list is sent on the
//! graphics queue at once, in a call of its own, or handed to the caller
//! to ride in front of the submission's first call. Behind the lists, a
//! compare list hashes what the submission's shaders may have written and
//! flags the pieces that changed (and, for a flight, fetches them).

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_UAV_BARRIER, ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::core::{Interface, Result};

use super::card_before_rules::{
    air_named, air_touches, allot, compare_constants, fetch_constants, hash_constants, hash_runs,
    join_declared,
};
use super::card_order::CardCopy;
use super::card_plan::{CardRange, CardWork};
use super::{
    CARD_COPIES, CARD_PASSES, CARD_WORK, CardPlan, Declared, Host, HostList, Prelude, QUEUE_ORDER,
    end_on_gpu_failure, name, sending_ahead, transition,
};
use crate::queues::{self, COMPUTE, MAIN};
use crate::shadow::{CARD_STATS, Shadow};
use crate::{cardzones, hostmem};

/// A copy in the card's memory with the ranges of it to send up.
type Changed = (Arc<Shadow>, Vec<(usize, usize)>);

/// A scoped UAV barrier borrowing `resource` without incrementing its COM refcount.
fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    // SAFETY: borrowed COM pointer stored in `ManuallyDrop`; never released by the barrier.
    let target: std::mem::ManuallyDrop<Option<ID3D12Resource>> =
        unsafe { std::mem::transmute_copy(resource) };
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: target }),
        },
    }
}

/// Records the copies of the `changed` ranges from each copy's CPU side
/// into its card side through `put` (destination, its offset, source, its
/// offset, bytes), counts them, and gathers a barrier for each copy whose
/// card side the hash pass then reads.
fn send_changes(
    changed: &[Changed],
    barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
    mut put: impl FnMut(&ID3D12Resource, u64, &ID3D12Resource, u64, u64),
) {
    for (copy, ranges) in changed {
        let Some((cpu_side, hashes, _)) = copy.card_sides() else {
            continue;
        };
        if let Some(cpu_side) = cpu_side {
            for &(lo, hi) in ranges {
                let bytes = (hi - lo) as u64;
                put(&copy.buffer, lo as u64, cpu_side, lo as u64, bytes);
                CARD_STATS[0].fetch_add(bytes, Relaxed);
            }
            CARD_STATS[1].fetch_add(ranges.len() as u64, Relaxed);
            if hashes.is_some() && !ranges.is_empty() {
                let to_hashing = transition(
                    &copy.buffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                barriers.push(to_hashing);
            }
        }
    }
}

impl Host {
    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side, the copies between
    /// host copies go after it, and the ranges this submission's shaders
    /// may write get a compare to run after its lists (the planned's
    /// `compare_list`). `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`sending_ahead`]; its compare
    /// then stores the hashes it makes, and fetches what it flags when
    /// that is on. With `pre_lists`, the lists made here go there (to ride
    /// in front of the submission's first call) instead of being sent; the
    /// queue order lock is then handed back held, as the caller still has
    /// to put them on the queue.
    pub(super) fn card_before(
        &self,
        _runs: &[&HostList],
        back: &[Declared],
        flown: bool,
        host_queue: usize,
        mut pre_lists: Option<&mut Vec<Option<ID3D12CommandList>>>,
        mut pre_wait_rt: Option<&mut Option<u64>>,
    ) -> (Option<CardPlan>, Option<MutexGuard<'static, u64>>) {
        let _zone = pegasus_tracy::zone!("card_before: copies in the card's memory up");
        let carded: Vec<Declared> = back
            .iter()
            .filter(|(copy, _)| copy.carded())
            .cloned()
            .collect();
        // The compute flights the sends below go behind. Asked first: the
        // line's lock is never taken while the queue order is held.
        let air = self.flights(COMPUTE, 0, air_named).flatten();
        // With the relay, the queue's order is held from here until what
        // is sent is on the queue, and this send gets the next number.
        let mut order_guard =
            sending_ahead().then(|| QUEUE_ORDER.lock().unwrap_or_else(PoisonError::into_inner));
        let sent_as = match order_guard.as_deref_mut() {
            Some(count) => {
                *count += 1;
                *count
            }
            None => 0,
        };
        let mut changed = crate::shadow::card_dirty(sent_as);
        let between: Vec<CardCopy> = CARD_COPIES.with(|planned| planned.take());
        if carded.is_empty() && changed.is_empty() && between.is_empty() {
            return (None, None);
        }
        let mut work_guard = CARD_WORK.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(area) = work_guard.as_mut() else {
            return (None, None);
        };
        let fresh = self.first_hashes(&carded, &mut changed);
        let sending = !changed.is_empty() || !between.is_empty();
        if sending {
            self.sends_made.store(true, Relaxed);
        }
        if sending && let Some((newest, named)) = &air {
            let touched = air_touches(named, &changed, &between);
            let why = if touched {
                queues::WHY_SEND
            } else {
                queues::WHY_UNTOLD
            };
            if self.order(MAIN, *newest, why) && !touched {
                queues::untold_send(queues::SEND_COPIES);
            }
        }
        // The copies between host copies may meet bytes the copy queue
        // was sent; the graphics queue goes behind those first. Riding in
        // front of the submission, `submit` does that before its call.
        if !between.is_empty() && pre_lists.is_none() {
            self.behind_copies(MAIN);
        }
        if sending && crate::pegasus_async::is_active() {
            let mut written: Vec<usize> = Vec::with_capacity(changed.len() + between.len());
            for (copy, _) in &changed {
                let raw = copy.buffer.as_raw() as usize;
                if !written.contains(&raw) {
                    written.push(raw);
                }
            }
            for step in &between {
                let raw = step.dst.buffer.as_raw() as usize;
                if !written.contains(&raw) {
                    written.push(raw);
                }
            }
            if let Some(hazard) = crate::pegasus_async::hazard_fence_for(&written) {
                if pre_lists.is_some()
                    && let Some(slot) = pre_wait_rt.as_deref_mut()
                {
                    *slot = Some(slot.map_or(hazard, |cur| cur.max(hazard)));
                } else {
                    crate::pegasus_submit::drain();
                    crate::pegasus_async::direct_wait(&self.queues[MAIN], MAIN, hazard);
                }
            }
        }
        let mut borrowed: Vec<(bool, Prelude)> = Vec::new();
        let mut riding = false;
        if !changed.is_empty() {
            let Some(pair) = area.sync.pop().or_else(|| self.own_pair()) else {
                end_on_gpu_failure(format_args!(
                    "no host list to bring host copies in the card's memory up to date"
                ));
            };
            let sent = self.ahead_list(
                &pair,
                "layer: card copies brought up to date",
                pre_lists.is_some(),
                |list| {
                    // SAFETY: as `ahead_list` asks; the ranges lie in the
                    // copies, their buffers live.
                    unsafe { record_send_up(list, area, &changed, &fresh) };
                },
            );
            match sent {
                Ok(Some(made)) => {
                    if let Some(out) = pre_lists.as_deref_mut() {
                        out.push(Some(made));
                        riding = true;
                    }
                }
                Ok(None) => self.card_sent(MAIN),
                Err(why) => end_on_gpu_failure(format_args!(
                    "host copies in the card's memory could not be brought up to date ({why})"
                )),
            }
            borrowed.push((false, pair));
        }
        // In a list of their own, behind the send-up: every buffer starts
        // it in the common state and is in one state in it (a copy's
        // source or its destination).
        if !between.is_empty() {
            let Some(pair) = area.sync.pop().or_else(|| self.own_pair()) else {
                end_on_gpu_failure(format_args!(
                    "no host list for copies between host copies on the card"
                ));
            };
            let sent = self.ahead_list(
                &pair,
                "layer: copies between card copies",
                pre_lists.is_some(),
                |list| {
                    for step in &between {
                        // SAFETY: the ranges were checked against both
                        // buffers when the copy was planned.
                        unsafe {
                            list.CopyBufferRegion(
                                &step.dst.buffer,
                                step.to,
                                &step.src.buffer,
                                step.from,
                                step.len,
                            )
                        };
                    }
                },
            );
            match sent {
                Ok(Some(made)) => {
                    if let Some(out) = pre_lists.as_deref_mut() {
                        out.push(Some(made));
                        riding = true;
                    }
                }
                Ok(None) => self.card_sent(MAIN),
                Err(why) => end_on_gpu_failure(format_args!(
                    "copies between host copies on the card could not be sent ({why})"
                )),
            }
            borrowed.push((false, pair));
        }
        // The buffers of the copies between host copies live until the
        // flight lands.
        let kept: Vec<Arc<Shadow>> = between
            .into_iter()
            .flat_map(|step| [step.src, step.dst])
            .collect();
        // Nothing rides with the submission: the order of the queue is let
        // go now.
        let order_kept = if riding {
            order_guard
        } else {
            drop(order_guard);
            None
        };
        let mut planned = CardPlan {
            queue: host_queue,
            ranges: Vec::new(),
            compare_list: None,
            _synced: changed
                .into_iter()
                .map(|(copy, _)| copy)
                .chain(kept)
                .collect(),
            lists: borrowed,
            sent_as,
            fetches_itself: false,
            landed_mark: 0,
        };
        // Every byte once; the results go behind those of plans still out.
        let mut next = area.taken;
        for (copy, declared) in &carded {
            let joined = join_declared(declared);
            let twin = copy
                .card_sides()
                .is_some_and(|(_, hashes, _)| hashes.is_some());
            for (lo, hi) in joined {
                let Some(span) = copy.card_span(lo, hi) else {
                    continue;
                };
                let (at, compared) = allot(&mut next, twin, &span, area.differs.2);
                planned.ranges.push(CardRange {
                    shadow: Arc::clone(copy),
                    declared: (lo, hi),
                    span,
                    at,
                    compared,
                });
            }
        }
        area.taken = next;
        if planned.ranges.iter().any(|range| range.compared) {
            self.record_compare(area, &mut planned, flown);
        }
        area.out += 1;
        (Some(planned), order_kept)
    }

    /// For each copy whose shader writes are declared for the first time:
    /// a buffer for the hashes of its pieces, made and named under the
    /// copy's lock. Such a copy is sent up whole (its hashes start from
    /// all of it), so it is added to `changed` if not there. The copies
    /// given hashes now, in order.
    fn first_hashes(&self, carded: &[Declared], changed: &mut Vec<Changed>) -> Vec<Arc<Shadow>> {
        let mut fresh = Vec::new();
        for (copy, _) in carded {
            let made = copy.card_make_before(|copy_bytes| {
                let hashes = self.uav_buffer(
                    hostmem::HostPool::Copies,
                    crate::shadow::card_hash_bytes(copy_bytes),
                )?;
                name(&hashes, || {
                    "title buffer on the card, hashes of its pieces".into()
                });
                Some(hashes)
            });
            if !made {
                continue;
            }
            fresh.push(Arc::clone(copy));
            if !changed.iter().any(|(listed, _)| Arc::ptr_eq(listed, copy)) {
                changed.push((Arc::clone(copy), Vec::new()));
            }
        }
        fresh
    }

    /// One of the lists ahead of a submission, on `pair`: reset, opened
    /// with its `label`, filled by `record`, closed. Then sent on the
    /// graphics queue in a call of its own (`Ok(None)`), or handed back
    /// to ride in front of the submission when `riding` (`Ok(Some)`).
    ///
    /// The pair's last run has finished: it ran ahead of a submission that
    /// was waited for, and came back after that.
    fn ahead_list(
        &self,
        pair: &Prelude,
        layer_name: &'static str,
        riding: bool,
        fill: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Result<Option<ID3D12CommandList>> {
        let (memory, list) = pair;
        // SAFETY: the pair is idle (above); the list is sent at most once,
        // after it is closed.
        unsafe {
            crate::submitzones::host(|| -> Result<()> {
                memory.Reset()?;
                list.Reset(memory, None)
            })?;
            if riding {
                cardzones::layer_coalesced_ahead(list, layer_name);
            } else {
                cardzones::layer(list, true, layer_name);
            }
            fill(list);
            cardzones::layer_close(list);
            crate::submitzones::host(|| -> Result<Option<ID3D12CommandList>> {
                list.Close()?;
                let closed: ID3D12CommandList = list.cast()?;
                if riding {
                    return Ok(Some(closed));
                }
                crate::pegasus_submit::drain();
                self.queues[MAIN].ExecuteCommandLists(&[Some(closed)]);
                Ok(None)
            })
        }
    }

    /// The compare list behind the submission's lists, for the compared
    /// ranges of `planned`, on a list of the planned's queue's pool; with
    /// `flown` and the fetch inside flights, the fetch of what it flags
    /// follows in the same list.
    fn record_compare(&self, area: &mut CardWork, planned: &mut CardPlan, flown: bool) {
        let kind = match planned.queue {
            COMPUTE => queues::compute_type(),
            _ => D3D12_COMMAND_LIST_TYPE_DIRECT,
        };
        let Some(pair) = area.check[planned.queue]
            .pop()
            .or_else(|| self.own_pair_for(kind))
        else {
            end_on_gpu_failure(format_args!(
                "no host list for the compare of host copies in the card's memory"
            ));
        };
        let (memory, list) = &pair;
        // SAFETY: the pair's last run finished (its submission was waited
        // for, and it came back after that); the buffers live; the
        // compare's own root signature takes these views and constants.
        let recorded = unsafe {
            (|| -> Result<ID3D12CommandList> {
                memory.Reset()?;
                list.Reset(memory, None)?;
                cardzones::layer(list, false, "layer: compare of card copies");
                // Behind what the submission's shaders wrote to the compared shadow buffers.
                let mut seen_src: Vec<*mut std::ffi::c_void> = Vec::new();
                let mut pre_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                for range in planned.ranges.iter().filter(|range| range.compared) {
                    let raw = range.shadow.buffer.as_raw();
                    if !seen_src.contains(&raw) {
                        seen_src.push(raw);
                        pre_barriers.push(uav_barrier_for(&range.shadow.buffer));
                    }
                }
                if !pre_barriers.is_empty() {
                    list.ResourceBarrier(&pre_barriers);
                }
                list.SetComputeRootSignature(&area.root);
                list.SetPipelineState(&area.pso);
                list.SetComputeRootUnorderedAccessView(3, area.differs.0.GetGPUVirtualAddress());
                for range in planned.ranges.iter().filter(|range| range.compared) {
                    let Some((_, Some(hashes), copy_bytes)) = range.shadow.card_sides() else {
                        continue;
                    };
                    let words = compare_constants(&range.span, copy_bytes, range.at, flown);
                    list.SetComputeRoot32BitConstants(0, 6, words.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(
                        1,
                        range.shadow.buffer.GetGPUVirtualAddress(),
                    );
                    list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
                    list.Dispatch(range.span.pieces, 1, 1);
                    CARD_PASSES[2].fetch_add(1, Relaxed);
                }
                if flown && let Some(ring) = &area.inflight {
                    // Behind every compare of the list: scope strictly to `area.differs` and
                    // the hash buffers written by the compare pass.
                    let mut seen_cmp: Vec<*mut std::ffi::c_void> = vec![area.differs.0.as_raw()];
                    let mut keep_hashes: Vec<ID3D12Resource> = Vec::new();
                    let mut mid_barriers: Vec<D3D12_RESOURCE_BARRIER> =
                        vec![uav_barrier_for(&area.differs.0)];
                    for range in planned.ranges.iter().filter(|range| range.compared) {
                        if let Some((_, Some(hashes), _)) = range.shadow.card_sides() {
                            let raw = hashes.as_raw();
                            if !seen_cmp.contains(&raw) {
                                seen_cmp.push(raw);
                                mid_barriers.push(uav_barrier_for(&hashes));
                                keep_hashes.push(hashes);
                            }
                        }
                    }
                    list.ResourceBarrier(&mid_barriers);
                    drop(keep_hashes);
                    list.SetComputeRootSignature(&ring.root);
                    list.SetPipelineState(&ring.pso);
                    list.SetComputeRootUnorderedAccessView(
                        2,
                        area.differs.0.GetGPUVirtualAddress(),
                    );
                    list.SetComputeRootUnorderedAccessView(3, ring.table.0.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(
                        4,
                        ring.fetched.0.GetGPUVirtualAddress(),
                    );
                    let mut all_fetched = true;
                    for range in planned.ranges.iter().filter(|range| range.compared) {
                        let Some((_, Some(_), copy_bytes)) = range.shadow.card_sides() else {
                            all_fetched = false;
                            continue;
                        };
                        let words = fetch_constants(
                            &range.span,
                            copy_bytes,
                            range.at,
                            ring.landed,
                            ring.fetched.2,
                        );
                        list.SetComputeRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(
                            1,
                            range.shadow.buffer.GetGPUVirtualAddress(),
                        );
                        list.Dispatch(words[7], 1, 1);
                    }
                    planned.fetches_itself = all_fetched;
                    planned.landed_mark = ring.landed;
                }
                cardzones::layer_close(list);
                list.Close()?;
                list.cast()
            })()
        };
        match recorded {
            Ok(closed) => planned.compare_list = Some(closed),
            Err(why) => end_on_gpu_failure(format_args!(
                "the compare of host copies in the card's memory could not be recorded ({why})"
            )),
        }
        planned.lists.push((true, pair));
    }
}

/// The send-up's list body: the changed ranges copied up (in one batch
/// where the list takes one), one barrier for the copies the hash pass
/// reads, then a hash pass per run of pieces to hash again.
///
/// # Safety
/// `list` is open; the ranges lie in the copies; the buffers live.
unsafe fn record_send_up(
    list: &ID3D12GraphicsCommandList,
    area: &CardWork,
    changed: &[Changed],
    fresh: &[Arc<Shadow>],
) {
    let mut barriers = Vec::new();
    // SAFETY: promised by the caller.
    unsafe {
        if let Some(wide) = crate::agility12::CommandList12::from_list(list) {
            crate::agility12::with_buffer_batch(|batch| {
                send_changes(changed, &mut barriers, |dst, at, src, from, bytes| {
                    batch.push(dst, at, src, from, bytes)
                });
                batch.flush(&wide);
            });
        } else {
            send_changes(changed, &mut barriers, |dst, at, src, from, bytes| {
                list.CopyBufferRegion(dst, at, src, from, bytes)
            });
        }
        if !barriers.is_empty() {
            list.ResourceBarrier(&barriers);
        }
        // The card keeps no second copy of the bytes (that cost the copy's
        // size again, 399 MB in one run) but a 128-bit hash of each 64 KiB
        // piece; the pieces just sent up are hashed again (all of them the
        // first time), and the compare after the lists flags those whose
        // hash then differs.
        for (copy, ranges) in changed {
            let Some((_, Some(hashes), copy_bytes)) = copy.card_sides() else {
                continue;
            };
            list.SetComputeRootSignature(&area.root);
            list.SetPipelineState(&area.pso);
            list.SetComputeRootShaderResourceView(1, copy.buffer.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, area.differs.0.GetGPUVirtualAddress());
            let runs = hash_runs(copy, ranges, fresh);
            CARD_PASSES[0].fetch_add(runs.len() as u64, Relaxed);
            let pieces: u64 = runs.iter().map(|run| u64::from(run.pieces)).sum();
            CARD_PASSES[1].fetch_add(pieces, Relaxed);
            for run in &runs {
                let words = hash_constants(run, copy_bytes);
                list.SetComputeRoot32BitConstants(0, 6, words.as_ptr().cast(), 0);
                let groups = run.pieces;
                list.Dispatch(groups, 1, 1);
            }
        }
    }
}
