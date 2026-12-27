//! Staged views: host views made once per title view record and kept in a
//! reserved region of the first shader-visible view heap, so that a draw's
//! table lists (`crate::draw`) can name an existing slot instead of making a
//! view for every bind.
//!
//! # What is staged
//!
//! The title writes a 32-byte record per view when it creates the resource
//! and copies that record into tables at draw time. Making the host view does
//! not depend on the draw, so each record's view is made once, into a slot of
//! the region set up by [`set_up_region`], and lists name that slot. A staged
//! slot keeps its host resource alive.
//!
//! Three families of records are kept differently:
//!
//! - **Views of table entries** (`super::Views`): indexed by the entry
//!   number in [`entries`]; one atomic word gives the generation the view was
//!   made for and its slot, so [`quick`] needs a single load.
//! - **Views of placed memory whose end is announced** (placed textures, mip
//!   handles, pieces of streamed buffers): when the title writes such a view
//!   it is given an entry in a second table and the record carries that
//!   entry's number and generation ([`carry`]). The entry ends when what lies
//!   at its address goes away ([`left`]); a record whose entry ended falls back
//!   to the shared maps below.
//! - **Other placed views that outlive a frame**: kept in sharded maps by the
//!   record's words, indexed by range so changes can find them, and dropped
//!   after [`IDLE_FRAMES`] frames without use ([`sweep`]).
//!
//! Views of **per-frame memory** (placed buffer views in the title's graphics
//! heap) are not kept across frames: the thread that writes or binds one
//! makes it in a slot of its own per-frame set ([`frames`]), and the record
//! may carry that slot directly. Views of **fed-heap bytes**
//! (`crate::heapfeed`) are never made: the record carries their address and
//! length and the list names them by position ([`fed_bytes_of`]).
//!
//! A view the title made of no resource (its null views) is staged as the
//! host null view of its kind. A view whose making is refused, or one made
//! when no staging slot is free, is made by the list at a slot of its own.
//!
//! # When a staged view stops answering
//!
//! - the title releases the resource of a table entry ([`forgot`]);
//! - the host copy a buffer view resolves to changes ([`changed`]): a title
//!   buffer registered or unregistered over it, a copy let go, a window made;
//! - with `crate::texevents` or `crate::formatviews`, the texture behind a
//!   placed texture view changes (also told through [`changed`]).
//!
//! Each is told when it happens and the affected views stop answering at
//! once; nothing is checked at a use. The next bind makes the view again in a
//! new slot.
//!
//! # Reusing slots safely
//!
//! A draw state that names staged slots is *live* ([`ListLife`]) from its first
//! bind until its submission has run or it is reset. Live states get a serial
//! from a growing counter. Whatever ends (a replaced or idle kept view, a
//! per-frame set) is first made unreachable and only then stamped with the
//! current counter and queued ([`lists`]); its slots and resources are given
//! back once no live state has a serial at or below the stamp. The serial is
//! handed out and the stamp read under one lock, so a state made live later
//! cannot see the ended view, and every state that could have seen it holds
//! it back. That is why a list may read the views it found through plain
//! pointers, without locks or reference counts, for as long as it is live.

use std::sync::{Mutex, MutexGuard, PoisonError};

mod bind;
mod changes;
mod codec;
mod entries;
mod frames;
mod hash;
mod lists;
mod ranges;
mod region;
mod report;
mod sweep;

pub(crate) use bind::{
    FoundBy, ListEntry, TakenSlot, carry, carry_owned, find, forgot, of_nothing, quick,
    quick_resolve, take,
};
pub(crate) use changes::{changed, changes_in, changes_told, move_count};
// Only `crate::draw`'s diagnostics compare against the log from outside.
#[cfg(feature = "diagnostics")]
pub(crate) use changes::met_since;
pub(crate) use codec::fed_bytes_of;
#[cfg(feature = "diagnostics")]
pub(crate) use codec::waits_after_set;
pub(crate) use entries::entries_left;
pub(crate) use hash::WordHasher;
pub(crate) use lists::ListLife;
pub(crate) use region::{numbered, region_in, set_up_region};
pub(crate) use report::carry_ways;
#[cfg(feature = "diagnostics")]
pub(crate) use report::line;
pub(crate) use sweep::{sweep_ended, sweep_idle};

/// A kept view that no list used for this many frames is let go.
const IDLE_FRAMES: u64 = 4;
/// The sweep runs at most once per this many frames.
const SWEEP_EVERY: u64 = 4;
/// `resource[0]` of a placed view's description when it views a buffer.
const BUFFER: u32 = 1;

/// Locks `m`, carrying on with the data if a holder panicked.
#[inline]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A record's identity as one word: its generation in the high half and its
/// index in the low half.
#[inline(always)]
fn record_key(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(index)
}

/// The frame number uses are stamped with (never 0, so 0 can mean unused).
fn use_frame() -> u64 {
    crate::frame::frame_index() + 1
}

/// Notes a use at `frame` in `last_use`, writing only when the frame moved
/// on so the line is dirtied at most once a frame.
#[inline(always)]
fn note_use(last_use: &std::sync::atomic::AtomicU64, frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if last_use.load(Relaxed) != frame {
        last_use.store(frame, Relaxed);
    }
}

#[cfg(test)]
mod pins;
