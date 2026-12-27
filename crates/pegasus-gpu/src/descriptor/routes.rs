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

/// Batch-mirrors `count` contiguous destination slots starting at `dst`
/// (`step` bytes apart) after `CopyDescriptorsSimple`, resolving `shader_slot`
/// once instead of `count` times and delegating to `HostHeap::mirror_copy_batch`.
pub(super) fn mirror_copy_range(dst: u64, count: u32, step: u64) {
    if count == 0 {
        return;
    }
    if count == 1 || step == 0 {
        for k in 0..count {
            mirror(dst + u64::from(k) * step, MirrorCause::Write);
        }
        return;
    }
    let Some((heap, first_slot)) = shader_slot(dst) else {
        // Non-shader-visible CPU heap destination: verify last slot isn't in another heap.
        if shader_slot(dst + u64::from(count - 1) * step).is_none() {
            return;
        }
        for k in 0..count {
            mirror(dst + u64::from(k) * step, MirrorCause::Write);
        }
        return;
    };
    if let Some(made) = heap.host.get() {
        if let Some(mirror_heap) = made {
            mirror_heap.mirror_copy_batch(first_slot, dst, count, step);
        }
        return;
    }
    let mut waiting = heap
        .pending
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(made) = heap.host.get() else {
        waiting.extend(first_slot..first_slot + count);
        return;
    };
    drop(waiting);
    if let Some(mirror_heap) = made {
        mirror_heap.mirror_copy_batch(first_slot, dst, count, step);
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
        && mirror_heap.keeps(slot)
    {
        mirror_now(at);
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
