//! What a host list is made of: the command list itself and everything it
//! gathers while recorded, for its submission, for after it has run, and
//! for reports. Its methods live in the `list_*` modules beside this one;
//! the fields are open to the `host` module and its children.

use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "diagnostics")]
use windows::Win32::Graphics::Direct3D12::ID3D12QueryHeap;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12GraphicsCommandList9, ID3D12Resource,
};

use super::steps::Deferred;
use super::{Counted, FastMap, Scratch};
use crate::resource::{HostTexture, Twin};
use crate::shadow::Shadow;

/// Dirty bits for [`HostList::dirty_mask`], tracking which optional `Mutex`
/// fields have been written since the last [`HostList::forget_recording`].
pub(super) const DIRTY_NAMED: u16 = 1 << 0;
pub(super) const DIRTY_BARRIER_BUFFERS: u16 = 1 << 1;
pub(super) const DIRTY_ENTRIES: u16 = 1 << 2;
pub(super) const DIRTY_AWAY: u16 = 1 << 3;
pub(super) const DIRTY_TLAS_BUILDS: u16 = 1 << 4;
pub(super) const DIRTY_PENDING_TLAS_READS: u16 = 1 << 5;
pub(super) const DIRTY_TWINS: u16 = 1 << 6;
pub(super) const DIRTY_PIPELINES: u16 = 1 << 7;
pub(super) const DIRTY_CARD_READS: u16 = 1 << 8;
pub(super) const DIRTY_CARD_FILLS: u16 = 1 << 9;
pub(super) const DIRTY_CARD_CONSTANTS: u16 = 1 << 10;
pub(super) const DIRTY_NOTES: u16 = 1 << 11;
pub(super) const DIRTY_SCRATCH: u16 = 1 << 12;
pub(super) const DIRTY_CONST_EPOCHS: u16 = 1 << 13;

/// How many places `HostList::held_lately` has.
pub(super) const HELD_LATELY: usize = 64;

/// Where in `HostList::leases` the lease of the list itself, of its
/// prelude and of its list behind are kept.
pub(crate) const LIST_SLOT: usize = 0;
pub(super) const PRELUDE_SLOT: usize = 1;
pub(super) const BEHIND_SLOT: usize = 2;

/// With diagnostics, the timestamps a list has room for; commands after
/// the last are not timed.
#[cfg(feature = "diagnostics")]
pub(crate) const TIMESTAMP_SLOTS: u32 = 4096;

/// A closed command list with an allocator of its own (the lists of the
/// card copies, `Host::own_pair`).
pub(super) type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// A marker's text, with the host GPU range (address, bytes) the marked
/// command reads when it is a copy.
pub(super) type Note = (String, Option<(u64, u64)>);

/// A fill done on the card in a list's prelude: the scratch chunk and the
/// offset there, the host copy read and the offset in its buffer, bytes.
type CardFill = (ID3D12Resource, u64, Arc<Shadow>, u64, u64);

/// A host command list. Whichever thread opens it records it from one of
/// that thread's allocators (`crate::allocators`).
pub(crate) struct HostList {
    pub(super) list: ID3D12GraphicsCommandList,
    /// `list` cast once, when it is made, to the interface that records
    /// enhanced barriers (`Barrier`, `crate::barriers`).
    pub(super) list_v7: ID3D12GraphicsCommandList7,
    /// `list` lazily cast on first use to `ID3D12GraphicsCommandList9` for
    /// `RSSetDepthBias` (`D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`).
    /// Lazily populated so unit-test mock command lists never receive unexpected
    /// `QueryInterface` calls during `HostList::assemble`.
    pub(super) list_v9: OnceLock<Option<ID3D12GraphicsCommandList9>>,
    /// Recorded from `allocators::COMPUTE` for host queue `queues::COMPUTE`
    /// (else the direct ones).
    pub(super) compute: bool,
    /// What the submission and the time after the run have to do, in the
    /// order recorded.
    pub(super) deferred: Mutex<Deferred>,
    /// A direct-mapped cache of the host copies held in
    /// `Deferred::copies_held`, by address (0 for an empty place), so that
    /// holding one again takes no lock. Written and emptied only with
    /// `deferred` locked: a copy found here is held.
    pub(super) held_lately: [AtomicUsize; HELD_LATELY],
    /// Direct-mapped lock-free cache of COM object raw pointers already kept in
    /// `Deferred::kept_ids` / `Deferred::objects` since the last reset (0 = empty).
    /// Written and cleared strictly under `deferred` lock so hits guarantee liveness
    /// with zero mutex contention on repeat `ExecuteIndirect` / bind calls.
    pub(super) kept_lately: [AtomicUsize; HELD_LATELY],
    /// Chunks of upload memory the list's draws fill (expanded vertices and
    /// the like), kept for the next recording.
    pub(super) scratch: Mutex<Scratch>,
    /// Last `native_book::CachedConstHeap` epoch pinned by this recording (`0` = none),
    /// enabling a lock-free fast path on repeat constant allocations within the same frame.
    pub(super) const_epoch_last: AtomicU64,
    /// All distinct `CachedConstHeap` epochs pinned by this recording, unpinned once the
    /// list's GPU work completes and `forget_recording()` / `Drop` runs.
    pub(super) const_epochs: Mutex<Vec<u64>>,
    /// By host copy, the title textures the list names: through a command
    /// of the title's (`HostList::uses`) or a barrier of the title's
    /// (`HostList::stated`). The list moves none of them itself
    /// (`crate::barriers`); what it reads and writes orders the host queues
    /// (`QueueReach`). Holding the copies keeps every named texture alive until
    /// the reset, even when the title releases the resource first.
    pub(super) named: Mutex<FastMap<usize, TextureUse>>,
    /// Host `ID3D12Resource`s kept alive strictly for scoped `D3D12_BUFFER_BARRIER`
    /// records until the list resets, without polluting `Deferred::objects` (so
    /// pure-barrier lists remain foldable under Coalesce 1.0/2.0).
    pub(super) barrier_buffers: Mutex<FastMap<usize, ID3D12Resource>>,
    /// Direct-mapped lock-free cache of raw resource pointers already inserted
    /// into [`HostList::barrier_buffers`] since the last reset (0 = empty).
    pub(super) barrier_held_lately: [AtomicUsize; HELD_LATELY],
    /// In recorded order, the layouts the title's barriers in the list
    /// leave textures in: host copy, subresource range, host layout; given
    /// to the textures at the submission (`HostList::layouts_submitted`).
    pub(super) entries: Mutex<Vec<(Arc<HostTexture>, [u32; 6], u32)>>,
    /// The layer's own textures the list holds away from their resting
    /// state, with the state each is in now (`HostList::move_own`); sent
    /// back before the close.
    pub(super) away: Mutex<Vec<(Arc<HostTexture>, u32)>>,
    /// Set when `away` may hold anything, so that a list that never moved
    /// a texture of the layer's does not lock it at the close.
    pub(super) any_moved: AtomicBool,
    /// Set once a barrier of a buffer, or a global one, is recorded: the
    /// submission must not leave such a list out
    /// (`HostList::skippable_after_steps`).
    pub(super) has_barrier: AtomicBool,
    /// Fast lock-free indicator that `native_barrier_batcher` holds either pending deferred
    /// zero-work barriers or active global subsumption state (`PEGASUS_PRUNE_REDUNDANT_BARRIERS=1`).
    /// Checked in 1 atomic load by `d3d_list()`, `d3d_list_v7()`, `record_budget_zeroing()`,
    /// `materialize_into()`, `finish_close()`, and `forget_recording()`.
    pub(super) native_barriers_active: AtomicBool,
    /// Multi-group zero-work Enhanced Barrier batcher for natively recorded / materialized
    /// command lists (collapses PostFX 6-9 consecutive zero-work texture/global `Barrier()`
    /// calls into ONE parallel call while upholding `#1328`/`#1331`/`#1334`/aliasing legality).
    pub(super) native_barrier_batcher: Mutex<crate::barriers::ZeroWorkBarrierBatcher>,
    /// Stage `43C`: lock-free indicator that `direct_state` currently holds tracked hardware
    /// state on the open `ID3D12GraphicsCommandList7` (lets `d3d_list()` / `d3d_list_v7()`
    /// layer-injection invalidation finish in 1 Acquire load when already invalid).
    pub(super) direct_state_active: AtomicBool,
    /// Stage `43C`: inline hardware-bound D3D12 state cache eliding redundant direct-mode
    /// `SetDescriptorHeaps`/`Set*RootSignature`/`SetPipelineState`/`IASetPrimitiveTopology`/
    /// `OMSetStencilRef`/`OMSetBlendFactor`/`RSSetViewports`/`RSSetScissorRects`/`IASetIndexBuffer`.
    pub(super) direct_state: Mutex<crate::direct_native::DirectStateTracker>,
    /// Stage `43C`: per-list count of commands recorded straight onto `ID3D12GraphicsCommandList7`
    /// without pushing into `CmdStream` (flushed to global telemetry on close/reset).
    pub(super) direct_cmds_avoided: AtomicU64,
    /// Stage `43C`: per-list count of redundant direct-mode COM state calls elided inline
    /// (flushed to global telemetry on close/reset).
    pub(super) direct_state_elided_local: AtomicU64,
    /// The list belongs to a title command list (`crate::list`). The
    /// layer's own lists (`present`, `rt`, `capture`, `passrec`) record
    /// straight into the command list, with nothing deferred.
    pub(super) for_title: bool,
    /// Set from the opening of a recording until `forget_recording`, so that a reset
    /// does not clear again a list its release already cleared.
    pub(super) recorded_into: AtomicBool,
    /// By twin, the twins of depth textures the list's commands name
    /// (`HostList::keep_twin`).
    pub(super) twins: Mutex<FastMap<usize, Arc<Twin>>>,
    /// Set when the pass drawing a depth plane's twin into the plane was
    /// recorded, leaving its own heap, graphics root signature, pipeline,
    /// target, viewport, scissor and topology bound on the list, as
    /// `HostList::has_plane_pass_state_left` / `take_plane_pass_state_left` report.
    pub(super) plane_pass_left: AtomicBool,
    /// Counts for reports: how often the last use of a named texture
    /// changed (`HostList::texture_use_key`), and how often to a writing one
    /// (`HostList::texture_write_turns`).
    pub(super) use_changes: AtomicU64,
    pub(super) writes_begun: AtomicU64,
    /// The list run right before this one for the fills done on the card
    /// (`fills_on_card`), made only when the list first has such fills.
    pub(super) prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The list `crate::copyback` has run right after the submission this
    /// list ends, copying out the textures it wrote that are read through
    /// readback buffers; made when first needed.
    pub(super) behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// Bitmask of `DIRTY_*` flags recording which optional `Mutex` fields were
    /// written since the last [`HostList::forget_recording`]. Enables lock-free
    /// empty/monotonic checks and skips untouched mutexes on reset.
    pub(super) dirty_mask: AtomicU16,
    /// Lock-free mirror of `self.leases[LIST_SLOT].is_some()`, updated strictly
    /// under `self.leases` lock so [`HostList::given_back`] takes zero locks
    /// while remaining exact even under mock/test leases.
    pub(super) list_open: AtomicBool,
    /// The allocator leases the last recordings of the list, its prelude
    /// and its list behind were made from (`LIST_SLOT`, `PRELUDE_SLOT`,
    /// `BEHIND_SLOT`), each held until that recording is done with: opened
    /// again, given back (`HostList::release`) or dropped. `None` in the
    /// list's own place once it was given back: nothing in it may run.
    pub(super) leases: Mutex<[Option<crate::allocators::AllocatorLease>; 3]>,
    /// Lock-free mirror of the raw `ID3D12CommandAllocator` COM pointer for each
    /// lease slot (`LIST_SLOT`, `PRELUDE_SLOT`, `BEHIND_SLOT`), `0` when absent.
    pub(super) allocator_raws: [AtomicUsize; 3],
    /// The names of the pipelines the list binds, which a slow
    /// submission's report lists.
    pub(super) pipelines: Mutex<Vec<Arc<str>>>,
    /// The indirect work the list's executions may still do
    /// (`crate::indirect`), in memory the CPU maps: a word shaders charge,
    /// zeroed at each submission, then the clamp's notes on mesh records.
    /// The buffer and its CPU address.
    pub(super) budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in device-local memory (`HostList::budget`), used by
    /// the clamp when the list can zero them itself; copied out to
    /// `budget` at the close.
    pub(super) card_budget: OnceLock<Option<ID3D12Resource>>,
    /// The device-local buffer clamped indirect arguments are written to
    /// (`crate::indirect`), with its size; grown to the most one recording
    /// needs.
    pub(super) indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// The device-local buffer of constants the list copies on the card
    /// (`HostList::card_constants`): the buffer, the bytes handed out, and
    /// whether it is in its read state (it decays to common once a
    /// submission has run).
    pub(super) card_constants: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// What those copies read, for the order of the host queues (`QueueReach`):
    /// the host copy's address and the title range (start, end).
    pub(super) card_reads: Mutex<Vec<(usize, usize, usize)>>,
    /// The `ResubmitMarks` marks the submission that took the list set
    /// (`HostList::mark`), packed.
    pub(super) repeat_bits: AtomicU8,
    /// The hudless copy recorded into the list (`crate::hudless`), 0 for
    /// none; taken at the submission.
    pub(super) hudless_copy: AtomicU64,
    /// With `fills_on_card`: this submission's fills done on the card, in its
    /// prelude.
    pub(super) card_fills: Mutex<Vec<CardFill>>,
    /// With `copies_on_card`: what this submission's card copies write of host
    /// copies (copy, address, bytes), declared as a shader's writes are
    /// (`Step::GpuWrite`) so that the landing of the flight puts it into
    /// title memory. Made anew at each submission.
    pub(super) card_declared: Mutex<Vec<(Arc<Shadow>, usize, usize)>>,
    /// With `refreshes_on_card`: what this submission's card copies write of
    /// host copies from another copy (copy, address, bytes, the other
    /// copy), closed until the flight lands (`Closed`). Each submission
    /// fills it anew.
    pub(super) card_closed: Mutex<Vec<(Arc<Shadow>, usize, usize, Arc<Shadow>)>>,
    /// The list's number (`next_unique_id`), new at every reset: equal numbers
    /// mean the same list with no reset between.
    pub(super) id: AtomicU64,
    /// Moved each time `Deferred::refreshed` is emptied during a recording;
    /// with the number, `HostList::refresh_epoch_key`.
    pub(super) refresh_epoch: AtomicU64,
    /// Keeps the list counted in `ALIVE` while it lives.
    pub(super) _alive: Counted,
    /// The title's occlusion queries recorded into the list (`crate::query`).
    pub(super) occlusion: crate::query::ListQueryState,
    /// The list's readings of the card's clock that the profiler's zones
    /// are drawn from (`crate::cardzones`).
    pub(crate) card_zones: crate::cardzones::OnList,
    /// The texts of the markers set for device-removed data, in order
    /// (`HostList::note_op`, `HostList::note_program`, the title's PIX
    /// markers).
    pub(super) notes: Mutex<Vec<Note>>,
    /// How many of the title's PIX events are open on the list; the close
    /// ends them.
    pub(super) open_events: AtomicU32,
    /// Clean-room Strike 7A lazy-close, micro-stream replay, and enhanced-barrier coalescing state.
    pub(crate) coalesce: crate::pegasus_coalesce::ListCoalesce,
    /// Lock-free indicator that `TitleList::draw` currently holds an un-flushed
    /// coalesced `ExecuteIndirect` batch on this host list (`PEGASUS_OPT_INDIRECT_COALESCE`).
    pub(crate) has_pending_indirect: AtomicBool,
    /// Lock-free indicator that `crate::rt::superbatch` holds un-flushed bottom-level RT
    /// BLAS builds queued for this title command list (`PEGASUS_FG_RT_SUPERBATCH`).
    pub(crate) has_pending_blas: AtomicBool,
    /// Monotonic counter bumped whenever a non-draw command (`host_list` / barrier / copy /
    /// clear / query / RT hook) executes on this list, invalidating speculative `LastIndirectMeta`.
    pub(crate) indirect_fence_epoch: AtomicU64,
    /// Draws and compute dispatches recorded into this host list, transferred at `TitleList::close`
    /// or split and consumed once in frame order during `Host::gather()` so async worker
    /// pre-recording of Frame N+1 never skews Frame N's per-frame draw count.
    pub(super) recorded_draws: AtomicU64,
    pub(super) recorded_dispatches: AtomicU64,
    /// Clean-room Strike 7B hardware async-compute RT recording and hazard tracking.
    pub(crate) async_rt: crate::pegasus_async::ListAsyncRt,
    /// Live title TLAS GPU addresses built on this list (inline or via `async_rt`),
    /// committed into `crate::rt::note_gpu_built_tlas` in strict GPU submission order.
    pub(super) tlas_builds: Mutex<Vec<u64>>,
    /// Live title TLAS GPU addresses read by this list that were not yet marked GPU-built
    /// at record time: `(gpu_addr, backing_block_buffer, optional_sparse_hold)`.
    #[allow(clippy::type_complexity)]
    pub(super) pending_tlas_reads:
        Mutex<Vec<(u64, ID3D12Resource, Option<Arc<crate::sparse::ChunkHold>>)>>,
    /// With `PEGASUS_GPU_TIMING`: a timestamp before each noted command
    /// and one at the end, and the buffer they are resolved into.
    #[cfg(feature = "diagnostics")]
    pub(super) stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// The marks `crate::barriers` leaves of the list's draws and of its
    /// barrier calls.
    #[cfg(feature = "diagnostics")]
    pub(super) barrier_marks: Mutex<crate::barriers::BarrierMarks>,
}

impl HostList {
    /// Marks one or more `DIRTY_*` bits as written during this recording.
    /// Avoids a cache-line RMW when the bit is already set.
    #[inline]
    pub(super) fn mark_dirty(&self, bit: u16) {
        if (self.dirty_mask.load(Ordering::Relaxed) & bit) == 0 {
            self.dirty_mask.fetch_or(bit, Ordering::Release);
        }
    }

    /// Whether any bit in `bits` has been marked dirty since the last reset.
    #[inline]
    pub(super) fn is_dirty(&self, bits: u16) -> bool {
        (self.dirty_mask.load(Ordering::Acquire) & bits) != 0
    }

    /// Pins `epoch` on `heap` once per `(HostList, epoch)` so concurrent frame seals
    /// cannot reclaim constant-heap slices before this list completes on the GPU.
    #[inline]
    pub(crate) fn ensure_const_epoch_pinned(
        &self,
        heap: &crate::native_book::CachedConstHeap,
        epoch: u64,
    ) {
        if self.const_epoch_last.load(Ordering::Relaxed) == epoch {
            return;
        }
        let mut pinned = self.const_epochs.lock().unwrap_or_else(|e| e.into_inner());
        if !pinned.contains(&epoch) {
            heap.pin_epoch(epoch);
            pinned.push(epoch);
            self.mark_dirty(DIRTY_CONST_EPOCHS);
        }
        self.const_epoch_last.store(epoch, Ordering::Relaxed);
    }
}

/// What a submitted title list holds that its host list does not show;
/// `crate::list` works it out as it takes the list.
#[derive(Clone, Copy, Default)]
pub(crate) struct ResubmitMarks {
    /// The title recorded a wait for earlier work into it (pipeline sync
    /// 0x420), as its setup lists do before a list that reuses a transient
    /// page that another queue, or this one earlier in the frame, let go.
    /// The submission goes behind all that was submitted before it on
    /// both host queues.
    pub(crate) waits_first: bool,
    /// It is submitted again with no reset since: its host list was given
    /// back and is not run, and the wait is recorded anew.
    pub(crate) resubmitted: bool,
    /// Its first submission did work besides the waits, which is not run
    /// again.
    pub(crate) did_work: bool,
}

/// A title texture a list names (`HostList::named`).
pub(super) struct TextureUse {
    /// The host copy, held until the reset.
    pub(super) _copy: Arc<HostTexture>,
    /// The list's last use of the texture (`HostList::uses`): the legacy
    /// state of a writing use, `TEXTURE_READ` for any reading one, 0
    /// before the first; and all states used since it last changed.
    pub(super) last: u32,
    pub(super) seen: u32,
    /// A command of the list writes the texture, or a barrier of the
    /// title's in it moves the texture to a layout the title writes in.
    pub(super) write: bool,
}

impl TextureUse {
    /// A texture first named by the list: no use recorded yet.
    pub(super) fn of(copy: &Arc<HostTexture>) -> TextureUse {
        TextureUse {
            _copy: Arc::clone(copy),
            seen: 0,
            last: 0,
            write: false,
        }
    }
}
