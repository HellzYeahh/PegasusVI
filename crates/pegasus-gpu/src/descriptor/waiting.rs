//! Slots whose view is of a texture with no host copy yet.
//!
//! A title texture gets its host copy at its first use (`resource.rs`
//! `Hosted`), and the title writes each texture's views into its view heap
//! when it creates the texture: making those host slots then would make
//! every host copy at once. So a slot written with a view of a texture
//! that has no copy waits, by texture, and is made when the texture is:
//! translated shaders index the heap directly, so a slot is not always made
//! again by the draw that reads it. A texture the title fills gets its copy
//! for them when it has both a statement of the title's and a slot here,
//! whichever comes second: at the view's write if the statement stands
//! (`host::HostHeap::mirror_by`), at the statement if slots wait
//! (`crate::texevents` `feed`). With no statement its slots stay null,
//! which read the zeros its copy would hold.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::{View, shader_slot, view};
use crate::object::This;

/// The waiting slots (their handles), by texture.
static WAITING: Mutex<BTreeMap<usize, Vec<u64>>> = Mutex::new(BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
static MADE_LATE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Textures the title fills and has stated written, found with no host copy
/// by a slot made inside a submission's drain ([`stated_late`]): the next
/// submission makes their copies.
static STATED_LATE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn locked<T>(list: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    list.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Queues `texture` for the next submission. Two cases end up here. One:
/// a slot built during a submission's drain shows `texture`, which the
/// title fills itself and has declared written, but it has no host copy
/// yet. Creating the copy now would send its fill (`crate::texevents`
/// `object_made`) with the following submission, after this one's lists
/// had already read the slot. Instead the slot waits ([`wait_for`]) and the
/// next submission creates the copy, then the slot, then sends the fill
/// ([`make_waiting`], `Host::object_send`). Two: a slot whose write saw no
/// declaration for a texture that was in fact declared before the slot
/// started waiting, so the declaration found no slot to serve
/// (see `host::HostHeap::mirror_by`).
pub(crate) fn stated_late(texture: usize) {
    locked(&STATED_LATE).push(texture);
}

/// True when any slot is waiting for `texture`'s host copy.
pub(crate) fn waits(texture: usize) -> bool {
    locked(&WAITING)
        .get(&texture)
        .is_some_and(|slots| !slots.is_empty())
}

/// The title released `resource`: no slot waits for it any more.
pub(super) fn forget_waiting(resource: usize) {
    locked(&WAITING).remove(&resource);
}

/// Diagnostics, since the start: what the title's statements made. Slots
/// made at the write of a shader view the title placed over an object's
/// memory, and those of them the host made no view for; host copies of
/// textures the title fills made at a view's write because the title had
/// stated them written, and such views found by a slot made inside a drain
/// (left to the next submission); host copies made at a statement because
/// slots waited for them.
#[cfg(feature = "diagnostics")]
pub(crate) static STATEMENT_MAKINGS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_WRITTEN: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_WRITTEN_NULL: usize = PLACED_WRITTEN + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_WRITE: usize = PLACED_WRITTEN_NULL + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_LEFT_BY_DRAIN: usize = COPY_AT_WRITE + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_FOR_WAITING_SLOTS: usize = COPY_LEFT_BY_DRAIN + 1;

/// Diagnostics: the report's line of [`STATEMENT_MAKINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn makings_report() {
    let [placed, null, write, drain, statement] = STATEMENT_MAKINGS
        .each_ref()
        .map(|count| count.load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "texture views made at the title's statements, since the start: {placed} slots made at the write of a view \
         placed over an object's memory ({null} of them null, the host making no view); host copies of textures the \
         title fills made because it had stated them written: {write} at a view's write ({drain} more found by a slot \
         made in a drain and left to the next submission), {statement} at the statement for slots that waited"
    );
}

/// Title texture `resource` was given its host copy (under that texture's
/// own lock: nothing else is locked here).
pub(crate) fn texture_made(resource: usize) {
    locked(&MADE_LATE).push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
pub(super) fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we know
    /// (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let crowded = {
        let mut waiting = locked(&WAITING);
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    let texture = resource as This;
    if crowded {
        // Making it notes it made.
        let _ = crate::resource::host_copy(texture);
    } else if !crate::resource::host_waits(texture) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, on
/// the submitting thread: a slot is read when a list runs.
pub(crate) fn make_waiting() {
    // First the copies a drain deferred to this submission ([`stated_late`]);
    // creating each one records its texture as made, which the waiting
    // slots handled below rely on.
    let stated = std::mem::take(&mut *locked(&STATED_LATE));
    for texture in stated {
        crate::resource::host_copy_stated(texture as This);
    }
    let made = std::mem::take(&mut *locked(&MADE_LATE));
    for resource in made {
        let handles = locked(&WAITING).remove(&resource).unwrap_or_default();
        for handle in handles {
            // Only while the slot still holds a view of that texture: the
            // title may have written it since (and a view of another texture
            // with no host copy goes on waiting). Looked up first: the
            // handle is read only while its heap is there.
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let of_it = matches!(view(handle), Some(View::Shader(object, _) | View::Unordered(object, ..)) if object == resource);
            if of_it && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}
