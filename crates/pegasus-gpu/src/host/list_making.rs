//! Where the host's command lists come from.
//!
//! Three sources, each for its own users:
//! - host lists ([`HostList`]) for the title's lists and the layer's own
//!   setup work, recorded on an allocator the recording thread leases from
//!   `crate::allocators`, or made closed on none for the caller to open
//!   later; each one made is counted in `LISTS[0]`;
//! - bare closed lists of one allocator kind, for lists of ours opened on
//!   the recording thread's allocators (preludes and lists behind, counted
//!   in `LISTS[1]`, and the short lists sent ahead of a submission);
//! - an allocator with a closed list of its own, for the card copies' work,
//!   which is sent and waited for on threads of its own and so never
//!   shares an allocator.
//!
//! And one list built here on top of those: the title's wait for earlier
//! work, recorded again for a title list submitted a second time with no
//! reset in between ([`Host::sync_list`]).

use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12CommandAllocator,
    ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
};
use windows::core::Interface as _;

use super::{CardClock, Host, HostList, LISTS, Prelude, keep_small_for};
use crate::allocators::{COMPUTE, COPY, DIRECT, closed_list as bare_list, create as leased_list};
use crate::made;

/// The allocator kind a list for the compute queue (`compute`) or the
/// direct queue records on.
fn allocator_kind(compute: bool) -> usize {
    if compute { COMPUTE } else { DIRECT }
}

/// The name `crate::made` gives a bare list of allocator kind `kind`.
fn bare_label(kind: usize) -> &'static str {
    match kind {
        COMPUTE => "compute list",
        COPY => "copy list",
        _ => "list",
    }
}

/// What making one host list took, for the diagnostics build: the time,
/// and the growth of the process's private bytes (which another thread can
/// shrink meanwhile; the counter adds the difference as it comes).
#[cfg(feature = "diagnostics")]
struct MakingCost {
    since: std::time::Instant,
    private: u64,
}

#[cfg(feature = "diagnostics")]
impl MakingCost {
    fn begin() -> Self {
        let since = std::time::Instant::now();
        Self {
            since,
            private: super::commit_bytes(),
        }
    }

    fn book(self) {
        use crate::copystat::{C, add};
        let grown = super::commit_bytes().wrapping_sub(self.private);
        LISTS[2].fetch_add(grown, Relaxed);
        add(C::HostLists, 1);
        add(C::HostListNs, self.since.elapsed().as_nanos() as u64);
    }
}

impl Host {
    /// A host list for the direct queue, open on one of this thread's
    /// allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.new_list_for(false)
    }

    /// A host list open on one of this thread's allocators: a compute one
    /// with `compute`, else a direct one.
    #[track_caller]
    pub(crate) fn new_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        self.counted_list(true, compute)
    }

    /// [`Host::make_list`] (`open_now` for an open list), counted in
    /// `LISTS[0]` whether or not it was made (and timed in the diagnostics
    /// build).
    #[track_caller]
    pub(super) fn counted_list(
        &self,
        open_now: bool,
        compute: bool,
    ) -> windows::core::Result<HostList> {
        made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let cost = MakingCost::begin();
        let fresh_list = self.make_list(open_now, compute);
        LISTS[0].fetch_add(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        cost.book();
        fresh_list
    }

    /// A host list on allocator kind `compute` picks: `open_now` leases one of
    /// this thread's allocators and records on it; otherwise the list is
    /// closed on no allocator, for `HostList::reset` to open.
    fn make_list(&self, open_now: bool, compute: bool) -> windows::core::Result<HostList> {
        let _span = pegasus_tracy::zone!("host list made");
        let kind = allocator_kind(compute);
        let (lease, fresh) = if open_now {
            leased_list(kind, &self.device).map(|(lease, list)| (Some(lease), list))?
        } else {
            (None, bare_list(kind, &self.device)?)
        };
        #[cfg(feature = "diagnostics")]
        crate::passes::watch(&fresh);
        let barriers = fresh.cast::<ID3D12GraphicsCommandList7>()?;
        Ok(HostList::assemble(fresh, barriers, compute, lease))
    }

    /// A direct allocator with a closed list of its own
    /// ([`Host::own_pair_for`]).
    #[track_caller]
    pub(super) fn own_pair(&self) -> Option<Prelude> {
        self.own_pair_for(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }

    /// An allocator of type `kind` and a closed list of its own on it, for
    /// the card copies' lists (`CardWork`, `RelayFetch`): they run on
    /// threads of their own and keep their allocators. `None`, with a
    /// warning, where either could not be made.
    #[track_caller]
    pub(super) fn own_pair_for(&self, kind: D3D12_COMMAND_LIST_TYPE) -> Option<Prelude> {
        made::at("allocator and list", 0);
        self.allocator_with_list(kind)
            .inspect_err(|failure| {
                tracing::warn!(error = %failure, "copies in the card's memory: no allocator and list");
            })
            .ok()
    }

    fn allocator_with_list(&self, kind: D3D12_COMMAND_LIST_TYPE) -> windows::core::Result<Prelude> {
        // SAFETY: plain object creation; the list is closed on the
        // allocator it was made on, which it keeps.
        unsafe {
            let pool: ID3D12CommandAllocator = self.device.CreateCommandAllocator(kind)?;
            let made: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, kind, &pool, None)?;
            made.Close()?;
            Ok((pool, made))
        }
    }

    /// A list of allocator kind `kind` (`crate::allocators`), closed on no
    /// allocator, for a list of ours that the recording thread opens on its
    /// own allocators. `None`, with a warning, where it could not be made.
    #[track_caller]
    pub(super) fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        made::at(bare_label(kind), 0);
        bare_list(kind, &self.device)
            .inspect_err(
                |failure| tracing::warn!(error = %failure, "host lists: no list of our own"),
            )
            .ok()
    }

    /// A closed list for a host list's prelude or list behind, counted in
    /// `LISTS[1]` before it is made.
    #[track_caller]
    pub(super) fn prelude_list_for(&self, compute: bool) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Relaxed);
        self.closed_list(allocator_kind(compute))
    }

    /// The card's clock (`card_clock`); the first ask makes it.
    pub(super) fn card_clock(&self) -> Option<&'static CardClock> {
        CardClock::get(&self.device, &self.fences)
    }

    /// For a title list submitted again with no reset since (`ResubmitMarks`): a
    /// list of ours holding the title's wait for earlier work, as
    /// `crate::barriers::sync_on` records it. It is one of the short lists
    /// (`Host::small_list_for`) and is kept, closed, until submission
    /// `number` has finished, so it is never sent again while the card may
    /// still run it. `None` where no list could be had, or where the wait
    /// was not recorded or the list did not close.
    pub(super) fn sync_list(
        &self,
        number: u64,
        compute: bool,
    ) -> Option<(ID3D12CommandList, usize)> {
        let small = self.small_list_for(compute)?;
        let alloc_raw = small.0.allocator_raw();
        let recorder = &small.1;
        crate::cardzones::layer(
            recorder,
            false,
            "layer: title's waits for earlier work, recorded again",
        );
        let true_compute = compute && crate::queues::compute_is_true_compute();
        let waits = crate::barriers::sync_on(recorder, true_compute).is_ok();
        // The card's times are read for lists that are sent only.
        if waits {
            crate::cardzones::layer_close(recorder);
        }
        // SAFETY: an open list of ours. It is closed whatever was recorded,
        // as every list kept is.
        let shut = unsafe { recorder.Close() }.is_ok();
        let sendable = if waits && shut {
            recorder.cast::<ID3D12CommandList>().ok()
        } else {
            None
        };
        keep_small_for(compute, number, small, Vec::new());
        sendable.map(|cmd| (cmd, alloc_raw))
    }

    /// Builds a short init list ahead of `run` whenever `run` reads a live title TLAS block
    /// that has not yet had ANY GPU build submitted in strict submission order.
    ///
    /// Returns `None` in the common case where every referenced TLAS was already built by an
    /// earlier submitted list (so `run` traces the real populated TLAS directly).
    pub(super) fn init_pending_tlases_list(
        &self,
        number: u64,
        compute: bool,
        run: &HostList,
    ) -> Option<(ID3D12CommandList, usize)> {
        let pending = run.pending_tlas_reads();
        if pending.is_empty() {
            return None;
        }
        if pending
            .iter()
            .all(|(addr, _, _)| crate::rt::is_gpu_built_tlas(*addr))
        {
            return None;
        }
        let small = self.small_list_for(compute)?;
        let alloc_raw = small.0.allocator_raw();
        let recorder = &small.1;
        let initialized = crate::rt::record_unbuilt_tlas_inits(recorder, &pending);
        // SAFETY: an open list of ours; always close before keeping.
        let shut = unsafe { recorder.Close() }.is_ok();
        let sendable = if initialized > 0 && shut {
            recorder.cast::<ID3D12CommandList>().ok()
        } else {
            None
        };
        // `run` already pins every pending TLAS backing buffer and sparse hold through
        // this same submission `number`.
        keep_small_for(compute, number, small, Vec::new());
        sendable.map(|cmd| (cmd, alloc_raw))
    }
}
