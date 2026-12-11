//! The hasher of the per-list maps and sets, and how a list's containers
//! are emptied for its next recording.

use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;

use crate::descriptor::stage::WordHasher;

/// How much capacity, in bytes, one of a list's containers ([`Deferred`]'s,
/// `crate::draw::State`'s) may hold on to from one recording to the next.
/// Keeping it spares each recording the growth of its vectors and maps
/// again (that growth was a good part of the 6% of the recording threads'
/// time one profile found in heap allocation). Bounding it stops one large
/// recording from pinning its memory for the rest of the run on a host list
/// that later records little (host lists pass between the title's lists
/// through `crate::list`'s idle ones, and one run had 887 alive), and
/// bounds what clearing a map costs, since that walks its whole capacity.
/// How large lists' containers grow has not been measured.
///
/// [`Deferred`]: super::Deferred
pub(crate) const KEEP_BYTES: usize = 256 * 1024;

/// The per-list maps' and sets' hasher. Their keys are pointers, addresses
/// and small numbers of the layer's own, each mixed once by
/// `crate::descriptor::stage::WordHasher`, where SipHash would be slow.
pub(crate) type FastHash = BuildHasherDefault<WordHasher>;
pub(crate) type FastMap<K, V> = HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = HashSet<K, FastHash>;

/// Empties a container for its next use. It keeps its capacity while that
/// holds no more than [`KEEP_BYTES`] of elements, and gives it up past
/// that. The elements are dropped in the same order either way.
pub(crate) trait ClearKeepingRoom {
    fn clear_keeping_room(&mut self);
}

/// Whether `capacity` elements of `each` bytes are more than a list keeps.
fn oversized(capacity: usize, each: usize) -> bool {
    capacity.saturating_mul(each) > KEEP_BYTES
}

impl<Item> ClearKeepingRoom for Vec<Item> {
    fn clear_keeping_room(&mut self) {
        match oversized(self.capacity(), size_of::<Item>()) {
            true => *self = Vec::new(),
            false => self.clear(),
        }
    }
}

impl<K, V, S: Default> ClearKeepingRoom for HashMap<K, V, S> {
    fn clear_keeping_room(&mut self) {
        match oversized(self.capacity(), size_of::<(K, V)>()) {
            true => *self = HashMap::default(),
            false => self.clear(),
        }
    }
}

impl<K, S: Default> ClearKeepingRoom for HashSet<K, S> {
    fn clear_keeping_room(&mut self) {
        match oversized(self.capacity(), size_of::<K>()) {
            true => *self = HashSet::default(),
            false => self.clear(),
        }
    }
}
