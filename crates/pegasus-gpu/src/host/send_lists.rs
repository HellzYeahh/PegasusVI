//! The short lists the host sends ahead of a submission, and the two steps
//! every graphics one of them goes through.
//!
//! A short list is taken out of its pool (`SMALL_LISTS` for the graphics
//! and compute queues, `COPY_LISTS` for the copy queue) once the
//! submission it last went ahead of has finished, or made anew, and opened
//! on one of this thread's allocators. When a list is taken, every kept
//! list whose submission has finished gives its allocator lease back: for
//! the graphics and compute pools while the pool is locked, for the copy
//! pool after the lock is let go.
//!
//! A graphics send's list is marked for the card's times either as riding
//! in the submission's own `ExecuteCommandLists` call (`gathered`) or as a
//! call of its own; once recorded it is closed and either handed to the
//! submission or sent at once on the graphics queue.

use std::sync::Arc;
use std::sync::PoisonError;
use std::sync::atomic::Ordering::Acquire;

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12GraphicsCommandList as GraphicsList,
};
use windows::core::Interface as _;

use super::{COPY_LISTS, FINISHED, Host, SMALL_LISTS, Small, end_on_gpu_failure};
use crate::allocators::{AllocatorLease, COMPUTE, COPY, DIRECT};
use crate::cardzones;
use crate::shadow::Shadow;

/// Lists gathered to ride in front of a submission, paired 1:1 with their backing
/// `ID3D12CommandAllocator` raw pointers so `pegasus-submit` can verify allocator
/// disjointness before prefetching subsequent chunks.
#[derive(Default)]
pub(super) struct AheadLists {
    pub(super) lists: Vec<Option<ID3D12CommandList>>,
    pub(super) allocators: Vec<usize>,
}

impl AheadLists {
    #[inline]
    pub(super) fn push(&mut self, list: Option<ID3D12CommandList>, allocator_raw: usize) {
        self.lists.push(list);
        self.allocators.push(allocator_raw);
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.lists.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }
}

/// Where a graphics send's closed list goes: into the submission's own
/// call (`Some`, the lists gathered for it), or alone, now.
pub(super) type Ahead<'a> = Option<&'a mut AheadLists>;

/// An entry of a short-list pool: the submission it went ahead of, the
/// allocator lease it still holds, and the list.
trait Kept {
    fn submission(&self) -> u64;
    fn lease_slot(&mut self) -> &mut Option<AllocatorLease>;
    fn into_list(self) -> GraphicsList;
}

/// A graphics or compute pool's entry, with the copies it names.
impl Kept for (u64, Option<AllocatorLease>, GraphicsList, Vec<Arc<Shadow>>) {
    fn submission(&self) -> u64 {
        self.0
    }
    fn lease_slot(&mut self) -> &mut Option<AllocatorLease> {
        &mut self.1
    }
    fn into_list(self) -> GraphicsList {
        self.2
    }
}

/// A copy pool's entry.
impl Kept for (u64, Option<AllocatorLease>, GraphicsList) {
    fn submission(&self) -> u64 {
        self.0
    }
    fn lease_slot(&mut self) -> &mut Option<AllocatorLease> {
        &mut self.1
    }
    fn into_list(self) -> GraphicsList {
        self.2
    }
}

/// Every entry of `pool` whose submission is at or before `done_up_to` hands
/// its lease to `give_back`, in pool order; then the first such entry
/// leaves the pool (the last entry takes its place) and its list is
/// returned.
fn reclaim<K: Kept>(
    pool: &mut Vec<K>,
    done_up_to: u64,
    mut give_back: impl FnMut(AllocatorLease),
) -> Option<GraphicsList> {
    let done = |entry: &K| entry.submission() <= done_up_to;
    for entry in pool.iter_mut().filter(|entry| done(entry)) {
        if let Some(lease) = entry.lease_slot().take() {
            give_back(lease);
        }
    }
    let first = pool.iter().position(done)?;
    Some(pool.swap_remove(first).into_list())
}

/// Opens `list`, closed, of allocator kind `kind`, on one of this thread's
/// allocators.
fn reopen(kind: usize, list: GraphicsList) -> windows::core::Result<Small> {
    let lease = crate::submitzones::host(|| crate::allocators::open(kind, &list))?;
    Ok((lease, list))
}

impl Host {
    /// A graphics short list ([`Host::small_list_for`]).
    pub(super) fn small_list(&self) -> Option<Small> {
        self.small_list_for(false)
    }

    /// A short list for the compute queue (`compute`) or the graphics
    /// queue, open: one kept whose submission has finished, or a new one.
    /// `keep_small_for` keeps it once it is closed and sent. `None`, with a
    /// warning where it did not open, if no list could be had.
    pub(super) fn small_list_for(&self, compute: bool) -> Option<Small> {
        let finished = FINISHED.load(Acquire);
        let kind = if compute { COMPUTE } else { DIRECT };
        let reused = {
            let mut pools = SMALL_LISTS.lock().unwrap_or_else(PoisonError::into_inner);
            reclaim(&mut pools[usize::from(compute)], finished, drop)
        };
        let closed = match reused {
            Some(kept) => kept,
            None => self.closed_list(kind)?,
        };
        reopen(kind, closed)
            .inspect_err(|failure| {
                tracing::warn!(
                    error = %failure,
                    compute,
                    "submissions: a list sent ahead of one did not open"
                );
            })
            .ok()
    }

    /// A copy queue list for [`Host::copy_send`], open: one kept whose
    /// submission has finished, or a new one. `keep_copy` keeps it once it
    /// is closed and sent. The leases of finished lists are given back
    /// after the pool's lock is let go, so that an allocator reset never
    /// runs under it.
    pub(super) fn copy_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Acquire);
        let mut returned: Vec<AllocatorLease> = Vec::new();
        let reused = {
            let mut pool = COPY_LISTS.lock().unwrap_or_else(PoisonError::into_inner);
            reclaim(&mut pool, finished, |lease| returned.push(lease))
        };
        drop(returned);
        let closed = match reused {
            Some(kept) => kept,
            None => self.closed_list(COPY)?,
        };
        reopen(COPY, closed)
            .inspect_err(|failure| tracing::warn!(error = %failure, "copy queue: no list"))
            .ok()
    }

    /// A graphics short list for a send, marked for the card's times with
    /// `zone` as riding ahead of the submission (`gathered`) or going alone.
    /// Fatal, with `missing`, where no list could be had.
    pub(super) fn send_list(&self, gathered: bool, zone: &'static str, missing: &str) -> Small {
        let Some(small) = self.small_list() else {
            end_on_gpu_failure(format_args!("{missing}"));
        };
        if gathered {
            cardzones::layer_coalesced_ahead(&small.1, zone);
        } else {
            cardzones::layer(&small.1, true, zone);
        }
        small
    }

    /// Ends a graphics send's recording: its zone closes, the list closes,
    /// and it is handed to `gathered` or, with none, sent at once on the
    /// graphics queue behind the submission thread's queued work. Whether
    /// it went alone. Fatal, with `failed` and the error, where it could
    /// not be closed or sent.
    pub(super) fn send_off(
        &self,
        list: &GraphicsList,
        allocator_raw: usize,
        gathered: &mut Ahead<'_>,
        failed: &str,
    ) -> bool {
        cardzones::layer_close(list);
        let closed =
            crate::submitzones::host(|| -> windows::core::Result<Option<ID3D12CommandList>> {
                // SAFETY: an open list of ours, recorded by the caller.
                unsafe { list.Close() }?;
                let whole: ID3D12CommandList = list.cast()?;
                if gathered.is_some() {
                    return Ok(Some(whole));
                }
                crate::pegasus_submit::drain();
                // SAFETY: a closed list on the queue of its type; what it
                // names is kept by the caller until its submission finishes.
                unsafe { self.queues[crate::queues::MAIN].ExecuteCommandLists(&[Some(whole)]) };
                Ok(None)
            });
        match closed {
            Ok(Some(whole)) => {
                if let Some(gathered) = gathered.as_deref_mut() {
                    gathered.push(Some(whole), allocator_raw);
                }
                false
            }
            Ok(None) => true,
            Err(error) => end_on_gpu_failure(format_args!("{failed} ({error})")),
        }
    }
}
