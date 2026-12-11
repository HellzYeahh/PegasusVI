//! The layer's own short lists, kept for reuse once their submission ran.
//!
//! Two kinds: lists for the graphics or compute queue that are sent ahead of
//! a submission (bytes copied into readback objects, texture event uploads,
//! a title list's waits recorded again), and lists for the copy queue
//! ([`super::Host::copy_send`]). Each is kept closed with the number of the
//! submission it went ahead of and the lease of the allocator it was
//! recorded from (`crate::allocators`); a graphics or compute list also
//! holds the copies of title memory it names. Once that submission has
//! finished ([`super::FINISHED`]) the lease goes back and the list is
//! opened again.

use std::sync::{Arc, Mutex, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList as List;

use crate::allocators::AllocatorLease;
use crate::shadow::Shadow;

/// An open list of ours and the lease of the allocator it records from.
pub(super) type Small = (AllocatorLease, List);

/// A kept graphics or compute list: (submission, lease, list, the copies
/// it names).
pub(super) type SmallList = (u64, Option<AllocatorLease>, List, Vec<Arc<Shadow>>);

/// Kept graphics lists, then kept compute lists.
pub(super) static SMALL_LISTS: Mutex<[Vec<SmallList>; 2]> = Mutex::new([Vec::new(), Vec::new()]);

/// A kept copy queue list: (submission, lease, list). Its queue ran behind
/// the list's copies before that submission finished.
pub(super) type CopyList = (u64, Option<AllocatorLease>, List);

pub(super) static COPY_LISTS: Mutex<Vec<CopyList>> = Mutex::new(Vec::new());

/// Keeps `sent`, closed and sent ahead of submission `number`, among the
/// compute lists when `compute` is set and else among the graphics ones,
/// with the copies `held` it names.
pub(super) fn keep_small_for(compute: bool, number: u64, sent: Small, held: Vec<Arc<Shadow>>) {
    sent.0.list_closed();
    let (lease, list) = sent;
    let mut kept = SMALL_LISTS.lock().unwrap_or_else(PoisonError::into_inner);
    kept[usize::from(compute)].push((number, Some(lease), list, held));
}

/// [`keep_small_for`] a graphics list.
pub(super) fn keep_small(number: u64, sent: Small, held: Vec<Arc<Shadow>>) {
    keep_small_for(false, number, sent, held);
}

/// Keeps `sent`, closed and sent to the copy queue ahead of submission
/// `number`.
pub(super) fn keep_copy(number: u64, sent: Small) {
    sent.0.list_closed();
    let (lease, list) = sent;
    let mut kept = COPY_LISTS.lock().unwrap_or_else(PoisonError::into_inner);
    kept.push((number, Some(lease), list));
}
