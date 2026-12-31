//! Putting a [`HostList`] together around a command list: every piece of
//! its bookkeeping starts empty. One place for it, so that lists made on
//! the device and the fake list of the unit tests start out the same.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7};

use super::{Counted, HELD_LATELY, HostList, next_unique_id};

impl HostList {
    /// A host list over `list` (and the same list as `newer`), for the
    /// compute queue or not. With `lease`, the list was made open on that
    /// allocator lease and counts as having something to submit.
    pub(super) fn assemble(
        list: ID3D12GraphicsCommandList,
        newer: ID3D12GraphicsCommandList7,
        compute: bool,
        lease: Option<crate::allocators::AllocatorLease>,
    ) -> HostList {
        let open = lease.is_some();
        let list_alloc_raw = lease
            .as_ref()
            .map_or(0, crate::allocators::AllocatorLease::allocator_raw);
        let leases = [lease, None, None];
        HostList {
            list,
            list_v7: newer,
            list_v9: OnceLock::new(),
            compute,
            for_title: bool::default(),
            recorded_into: AtomicBool::new(open),
            dirty_mask: AtomicU16::new(0),
            list_open: AtomicBool::new(open),
            leases: Mutex::new(leases),
            allocator_raws: [
                AtomicUsize::new(list_alloc_raw),
                AtomicUsize::new(0),
                AtomicUsize::new(0),
            ],
            id: AtomicU64::new(next_unique_id()),
            _alive: Counted::new(),
            prelude: OnceLock::default(),
            behind: OnceLock::default(),
            budget: OnceLock::default(),
            card_budget: OnceLock::default(),
            held_lately: [const { AtomicUsize::new(0) }; HELD_LATELY],
            kept_lately: [const { AtomicUsize::new(0) }; HELD_LATELY],
            any_moved: AtomicBool::default(),
            has_barrier: AtomicBool::default(),
            native_barriers_active: AtomicBool::new(false),
            native_barrier_batcher: Mutex::new(crate::barriers::ZeroWorkBarrierBatcher::new()),
            direct_state_active: AtomicBool::new(false),
            direct_state: Mutex::new(crate::direct_native::DirectStateTracker::new_unknown()),
            direct_cmds_avoided: AtomicU64::new(0),
            direct_state_elided_local: AtomicU64::new(0),
            plane_pass_left: AtomicBool::default(),
            use_changes: AtomicU64::default(),
            writes_begun: AtomicU64::default(),
            refresh_epoch: AtomicU64::default(),
            hudless_copy: AtomicU64::default(),
            repeat_bits: AtomicU8::default(),
            open_events: AtomicU32::default(),
            coalesce: crate::pegasus_coalesce::ListCoalesce::new(!open),
            has_pending_indirect: AtomicBool::new(false),
            has_pending_blas: AtomicBool::new(false),
            indirect_fence_epoch: AtomicU64::new(0),
            recorded_draws: AtomicU64::new(0),
            recorded_dispatches: AtomicU64::new(0),
            async_rt: Default::default(),
            tlas_builds: Default::default(),
            pending_tlas_reads: Default::default(),
            deferred: Default::default(),
            scratch: Default::default(),
            const_epoch_last: AtomicU64::new(0),
            const_epochs: Mutex::new(Vec::new()),
            named: Default::default(),
            barrier_buffers: Default::default(),
            barrier_held_lately: [const { AtomicUsize::new(0) }; HELD_LATELY],
            entries: Mutex::new(Default::default()),
            away: Default::default(),
            twins: Default::default(),
            pipelines: Default::default(),
            indirect_args: Default::default(),
            card_constants: Default::default(),
            card_reads: Default::default(),
            card_fills: Default::default(),
            card_declared: Default::default(),
            card_closed: Default::default(),
            notes: Default::default(),
            occlusion: Default::default(),
            card_zones: Default::default(),
            #[cfg(feature = "diagnostics")]
            stamps: OnceLock::new(),
            #[cfg(feature = "diagnostics")]
            barrier_marks: Default::default(),
        }
    }
}
