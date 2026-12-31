//! From a slot the title wrote, or one others ask about, to the host heap
//! behind its heap.

use super::heap_registry::{Heap, VISIBLE};
use super::host::{HostHeap, MirrorCause};
use super::{shader_slot, structure_address, view};

/// The host heap behind `heap` once it is made (none before, or when it
/// could not be made).
fn made_host(heap: &Heap) -> Option<&HostHeap> {
    heap.host.get()?.as_ref()
}

/// Makes the host descriptor for what the title wrote at `at`, when it
/// lies in a shader-visible heap.
pub(super) fn mirror(at: u64, by: MirrorCause) {
    let Some((heap, slot)) = shader_slot(at) else {
        return;
    };
    // Once the host heap is there (published once, after the writes that
    // waited were made, [`Heap::host`]) nothing waits, and the lock over the
    // waiting writes is not taken.
    if let Some(made) = heap.host.get() {
        if let Some(mirror_heap) = made {
            mirror_heap.mirror_by(slot, at, by);
        }
        return;
    }
    let mut waiting = heap
        .pending
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(made) = heap.host.get() else {
        waiting.push(slot);
        return;
    };
    drop(waiting);
    if let Some(mirror_heap) = made {
        mirror_heap.mirror_by(slot, at, by);
    }
}

/// Lock-free invalidation of one shader-visible title slot in `native_desc`.
#[inline]
pub(super) fn invalidate_native_slot(at: u64) {
    if !crate::native_desc::enabled() || at == 0 {
        return;
    }
    if let Some((heap, slot)) = shader_slot(at)
        && let Some(mirror_heap) = made_host(heap)
    {
        mirror_heap.invalidate_native_slot(slot);
    }
}

/// Pre-resolved destination target for per-slot `native_desc` invalidation inside
/// [`super::methods::copy_simple`] while each slot's seqlock (`writing`) is held.
#[derive(Clone, Copy)]
pub(super) enum NativeCopyTarget {
    /// Destination does not touch a shader-visible heap (or `native_desc` is disabled).
    None,
    /// Entire `[dst .. dst + count * step)` lies inside one initialized shader-visible heap.
    SingleHeap(
        &'static HostHeap,
        &'static crate::native_desc::NativeHeapMapping,
        u32,
    ),
    /// Host heap not yet initialized or copy spans a heap boundary; check per slot.
    PerSlot,
}

/// Resolves the destination shader-visible [`NativeHeapMapping`] once before
/// [`super::methods::copy_simple`]'s slot loop so each slot can invalidate its
/// bitmap & block epoch inside the `writing(...)` seqlock critical section without
/// per-slot heap-registry lookups on the hot path.
#[inline]
pub(super) fn native_copy_target(dst: u64, count: u32, step: u64) -> NativeCopyTarget {
    if !crate::native_desc::enabled() || dst == 0 || count == 0 || step == 0 {
        return NativeCopyTarget::None;
    }
    if let Some((heap, first)) = shader_slot(dst) {
        if let Some(mirror_heap) = made_host(heap)
            && let Some(map) = mirror_heap.native_map()
            && u64::from(map.title_stride()) == step
            && first
                .checked_add(count)
                .is_some_and(|end| end <= map.desc().title_count)
        {
            return NativeCopyTarget::SingleHeap(mirror_heap, map, first);
        }
        return NativeCopyTarget::PerSlot;
    }
    if shader_slot(dst + u64::from(count - 1) * step).is_none() {
        return NativeCopyTarget::None;
    }
    NativeCopyTarget::PerSlot
}

/// Lock-free range invalidation of `count` contiguous shader-visible title slots
/// starting at `first_va` (called on `tablefill::filled` transient table fills).
#[inline]
pub(crate) fn invalidate_native_range(first_va: u64, count: u32) {
    if !crate::native_desc::enabled() || first_va == 0 || count == 0 {
        return;
    }
    if let Some((heap, first_slot)) = shader_slot(first_va)
        && let Some(mirror_heap) = made_host(heap)
    {
        mirror_heap.invalidate_native_range(first_slot, count);
    }
}

/// Batch-mirrors `count` contiguous destination slots starting at `dst`
/// (`step` bytes apart) after `CopyDescriptorsSimple`, accelerating eligible
/// shader-visible-to-shader-visible subranges via hardware `CopyDescriptorsSimple`
/// (from CPU-only shadow backing heaps, strictly parameterized by `host_inc`) and
/// delegating any remaining slots to `HostHeap::mirror_copy_batch`.
pub(super) fn mirror_copy_range_from(
    dst: u64,
    src: u64,
    count: u32,
    step: u64,
    target: NativeCopyTarget,
) {
    if count == 0 {
        return;
    }
    if step == 0 {
        for k in 0..count {
            mirror(dst + u64::from(k) * step, MirrorCause::Write);
        }
        return;
    }
    // Only a single pre-resolved mapping proves that every destination
    // slot was invalidated under its title seqlock. Late host creation and
    // boundary cases still go through the normal lookup and range barrier.
    if let NativeCopyTarget::SingleHeap(host, _, first) = target {
        mirror_into_host(host, first, dst, src, count, step);
        return;
    }
    let Some((dst_heap, dst_first)) = shader_slot(dst) else {
        // Non-shader-visible CPU heap destination: verify last slot isn't in another heap.
        if shader_slot(dst + u64::from(count - 1) * step).is_none() {
            return;
        }
        for k in 0..count {
            mirror(dst + u64::from(k) * step, MirrorCause::Write);
        }
        return;
    };
    let dispatch_to_host = |dst_host: &HostHeap| {
        dst_host.invalidate_native_range(dst_first, count);
        mirror_into_host(dst_host, dst_first, dst, src, count, step);
    };
    if let Some(made) = dst_heap.host.get() {
        if let Some(mirror_heap) = made {
            dispatch_to_host(mirror_heap);
        }
        return;
    }
    let mut waiting = dst_heap
        .pending
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(made) = dst_heap.host.get() else {
        waiting.extend(dst_first..dst_first + count);
        return;
    };
    drop(waiting);
    if let Some(mirror_heap) = made {
        dispatch_to_host(mirror_heap);
    }
}

fn mirror_into_host(
    dst_host: &HostHeap,
    dst_first: u32,
    dst: u64,
    src: u64,
    count: u32,
    step: u64,
) {
    if crate::native_desc::enabled()
        && src != 0
        && dst_host.has_shadow_heap()
        && dst_host.native_map().is_some()
        && let Some((src_heap, src_first)) = shader_slot(src)
        && let Some(src_host) = made_host(src_heap)
        && src_host.sampler == dst_host.sampler
        && src_host.has_shadow_heap()
        && let Some(src_map) = src_host.native_map()
    {
        let same_heap = std::ptr::eq(src_host, dst_host);
        let runs = crate::native_desc::plan_copy_runs(
            src_map,
            src_first,
            dst_host.count(),
            dst_first,
            count,
            same_heap,
        );
        for run in runs {
            let dst_sub = dst_first + run.offset;
            let dst_rec = dst + u64::from(run.offset) * step;
            match run.kind {
                crate::native_desc::CopyRunKind::Direct => {
                    dst_host.copy_direct_from(
                        src_host,
                        src_first + run.offset,
                        dst_sub,
                        dst_rec,
                        run.len,
                        step,
                    );
                }
                crate::native_desc::CopyRunKind::Fallback => {
                    crate::native_desc::note_direct_copy_fallback(run.len);
                    dst_host.mirror_copy_batch(dst_sub, dst_rec, run.len, step);
                }
            }
        }
        return;
    }
    if count == 1 {
        dst_host.mirror_by(dst_first, dst, MirrorCause::Write);
    } else {
        dst_host.mirror_copy_batch(dst_first, dst, count, step);
    }
}

/// Builds the host slot for the record at `at` right away. Two callers:
/// a submission's drain (`crate::texevents`), once the copy behind what the
/// slot shows has been submitted, or a hold on the slot has ended; and the
/// thread on which `crate::slotfree` returns a freed slot to the title's
/// pool (`crate::texevents::slot_returning`), where the record names no
/// view and the slot is nulled.
pub(crate) fn mirror_now(at: u64) {
    mirror(at, MirrorCause::Drain);
}

/// Called just before the title returns the view slot at `at` to its
/// single-view pool (`desc_view_pool_free`). Whatever registry texture the
/// slot was showing stops counting (`crate::texevents` `slot_freed`). This
/// has to happen before the free, since the pool may give the slot to the
/// next view any thread creates.
pub fn view_slot_freeing(at: u64) {
    invalidate_native_slot(at);
    crate::texevents::slot_freed(at);
}

/// Called after the title returned the view slot at `at` to its single-view
/// pool (`desc_view_pool_free`) without any device call. The record's first
/// word, which holds our tag, has been cleared (`crate::slotfree` keeps the
/// slot out of the pool for now and lets the title's code write the free
/// list link there later), so from now on the record names no view
/// ([`super::view`]). The only follow-up is to tell the bookkeeping of
/// buffer view slots (used by `crate::draw`'s pass over buffer views that
/// shaders index) that this slot changed.
pub fn view_slot_freed(at: u64) {
    if let Some((heap, slot)) = shader_slot(at)
        && let Some(mirror_heap) = made_host(heap)
    {
        mirror_heap.invalidate_native_slot(slot);
        mirror_heap.buffer_slot_freed(slot);
    }
}

/// Called as `crate::slotfree` is about to return the view slot at `at` to
/// the title's pool. If the host slot still keeps a resource alive, it is
/// rebuilt from its record, which names no view, so it becomes null and
/// drops the resource. By now every list that could index the slot has
/// run (the only reason to keep the resource), and nothing is written
/// there until the pool reissues the slot. Slots that showed a registry
/// texture were already handled (`crate::texevents::slot_returning`); this
/// covers the rest. Without it, a slot showing a texture object would pin
/// it until reuse, and since the title frees all render-size targets on a
/// settings change and creates the new ones while the old slots are still
/// parked here, the old targets' memory was never released.
pub(crate) fn view_slot_returning(at: u64) {
    if let Some((heap, slot)) = shader_slot(at)
        && let Some(mirror_heap) = made_host(heap)
    {
        mirror_heap.invalidate_native_slot(slot);
        if mirror_heap.keeps(slot) {
            mirror_now(at);
        }
    }
}

/// Rebuilds the host slot for the record at `at` regardless of what it was
/// last built from, on behalf of `by`. Used by `crate::rt` when a structure
/// view's top level has been rebuilt, and by a submission's drain for a
/// slot showing a loaded handle whose levels it just sent.
pub(crate) fn remake(at: u64, by: MirrorCause) {
    if let Some((heap, slot)) = shader_slot(at)
        && let Some(mirror_heap) = made_host(heap)
    {
        mirror_heap.remake(slot, at, by);
    }
}

/// The title address of the top level the structure view at `at`
/// names, when a shader-visible heap holds one there.
pub(crate) fn structure_view_at(at: u64) -> Option<u64> {
    shader_slot(at)?;
    structure_address(&view(at)?)
}

/// Nulls the host slot behind `at` if it shows `texture`, whose memory the
/// title has released, once the slot's linger has run out
/// (`crate::texevents::lingers_expired`) and is confirmed still over under the
/// slot's lock (`host::HostHeap::unmake_shown`). Returns whether it did.
pub(crate) fn unmake_shown(
    at: u64,
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> bool {
    let Some((heap, slot)) = shader_slot(at) else {
        return false;
    };
    made_host(heap).is_some_and(|mirror_heap| mirror_heap.unmake_shown(slot, at, texture))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let spans = VISIBLE
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !spans.iter().any(|span| span.heap == heap) {
        return;
    }
    // SAFETY: a listed heap is live (it leaves the list when dropped), and
    // the list's lock is held.
    let title_heap = unsafe { &*(heap as *const Heap) };
    if let Some(mirror_heap) = made_host(title_heap) {
        mirror_heap.release(first, n);
    }
}

/// Gives back a whole batch of `(heap, first, n)` dynamic descriptor runs while holding
/// `VISIBLE.read()` once instead of per run.
pub(crate) fn release_dynamic_batch(runs: &[(usize, u32, u32)]) {
    if runs.is_empty() {
        return;
    }
    let spans = VISIBLE
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut last_heap = 0usize;
    let mut last_mirror: Option<&HostHeap> = None;
    for &(heap, first, n) in runs {
        if heap != last_heap {
            last_heap = heap;
            last_mirror = if spans.iter().any(|span| span.heap == heap) {
                // SAFETY: a listed heap is live while `VISIBLE` read lock is held.
                let title_heap = unsafe { &*(heap as *const Heap) };
                made_host(title_heap)
            } else {
                None
            };
        }
        if let Some(mirror_heap) = last_mirror {
            mirror_heap.release(first, n);
        }
    }
}

/// Runs `write`, which stores to the record at `at`, so that no build of
/// that slot's host slot runs at the same time. Once the host heap exists
/// that means its per-slot record lock (`host::HostHeap::apart`); before
/// that, the lock under which the host heap's creation replays the slots
/// written so far ([`Heap::host`]). `write` may take the texture registry's
/// lock (after these, as every build does) but no lock of this module.
pub(super) fn apart_from_makings<R>(at: u64, write: impl FnOnce() -> R) -> R {
    let Some((heap, slot)) = shader_slot(at) else {
        return write();
    };
    if let Some(made) = heap.host.get() {
        return match made.as_ref() {
            Some(mirror_heap) => mirror_heap.apart(slot, write),
            None => write(),
        };
    }
    let waiting = heap
        .pending
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(Some(mirror_heap)) = heap.host.get() {
        drop(waiting);
        return mirror_heap.apart(slot, write);
    }
    // The pending lock is still held, so the host heap's creation waits for
    // this write to finish before it replays the slots.
    let result = write();
    drop(waiting);
    result
}

#[cfg(test)]
#[test]
fn d47_copy_simple_mirrors_each_slot_across_direct_fallback_direct_runs() {
    use super::heap_registry::{SAMPLERS, SHADER_VISIBLE};
    use super::{copy_simple, create_heap, create_sampler, heap, read_record};
    use crate::native_desc::{CopyRunKind, ViewClass, plan_copy_runs};
    use crate::object::{S_OK, This, release_boxed};
    use std::ptr::null;

    if !crate::native_desc::enabled() || crate::host::host().is_none() {
        eprintln!("skipping mixed descriptor copy: native D3D12 host unavailable");
        return;
    }

    struct ReleaseHeap(This);
    impl Drop for ReleaseHeap {
        fn drop(&mut self) {
            release_boxed::<Heap>(self.0);
        }
    }

    // Title HeapDesc followed by a zero placement. Use disjoint ranges of
    // one real shader-visible sampler heap, including its CPU shadow.
    let desc = [SAMPLERS, 8, SHADER_VISIBLE, 0, 0, 0, 0, 0];
    let mut raw = null();
    assert_eq!(
        create_heap(
            null(),
            desc.as_ptr().cast(),
            &crate::resource::PAGEABLE_IIDS[0],
            &mut raw,
        ),
        S_OK
    );
    let _release = ReleaseHeap(raw);
    let heap = heap(raw);
    let host = heap.host().expect("sampler heap");
    let map = host.native_map().expect("native sampler mapping");
    let at = |slot| heap.handle(slot).unwrap();
    for k in 0..3 {
        // Point filtering, distinct addressing modes and comparison NEVER.
        let sampler = [0, k + 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0];
        create_sampler(null(), &sampler, at(k));
        assert!(!map.is_slot_valid(4 + k));
    }
    // Keep the middle title record intact so fallback must rebuild it.
    map.invalidate_slot(1);
    let runs = plan_copy_runs(map, 0, host.count(), 4, 3, true);
    assert_eq!(
        runs.iter().map(|run| run.kind).collect::<Vec<_>>(),
        [
            CopyRunKind::Direct,
            CopyRunKind::Fallback,
            CopyRunKind::Direct
        ]
    );

    copy_simple(null(), 3, at(4), at(0), SAMPLERS);
    for k in 0..3 {
        let dst = 4 + k;
        assert_eq!(read_record::<3>(at(dst)), read_record::<3>(at(k)));
        assert!(map.is_slot_valid(dst), "host slot {dst} was skipped");
        assert_eq!(map.view_class(dst), ViewClass::Sampler);
        assert!(map.is_slot_direct_copyable(dst));
    }
    assert!(!map.is_slot_valid(7));
}
