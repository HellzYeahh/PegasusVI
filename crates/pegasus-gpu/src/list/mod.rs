//! The title's command allocators and command lists.
//!
//! A console list carries a write pointer and four limits that the title's
//! inlined packet builders compare against before writing into the list
//! themselves. Ours keep all five at zero, so the inline path never fits
//! and every command arrives here as a method call.
//!
//! Each method records straight onto a host D3D12 list (decision 0007).
//! The draw state the title sets is kept in `crate::draw`. The pieces:
//!
//! - this file: the object the title sees, its creation, close and reset,
//!   and the method tables;
//! - [`split`]: a recording cut into parts at waits for memory values and
//!   at the value writes such waits look for;
//! - [`handoff`]: a submission taking the host side, and host lists given
//!   back after their run;
//! - [`copies`]: barriers, copies, resolves and clears;
//! - [`draws`]: draw state, draws, dispatches and indirect execution;
//! - [`values`]: waits for memory values, bottom-of-pipe writes, queries;
//! - [`markers`]: PIX events and markers.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod copies;
mod depth_copy;
mod draws;
mod handoff;
mod indirect_mesh;
mod markers;
mod split;
mod values;
mod wide_clear;

use std::cell::UnsafeCell;
use std::mem::offset_of;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed,
};

use crate::draw::State as DrawState;
use crate::host::HostList;
use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, S_OK, Table, This};
use crate::resource::PAGEABLE_IIDS;

pub(crate) use copies::{copy_to_block, uses};
#[cfg(feature = "diagnostics")]
pub(crate) use draws::{dispatch_x_line, note_dispatch_x};
pub(crate) use draws::{
    note_dispatch_direct, note_draw_direct, note_dropped_indirect_direct, take_counts,
    take_indirect,
};
pub(crate) use handoff::{Detached, detach, detach_parts, recycle, tables_done};
pub(crate) use split::split_before_async_rt;
pub(crate) use values::ValueWait;

use markers::Scopes;
use split::Split;

/// An interface id from its registry text, `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
const fn iid(text: &str) -> Iid {
    const fn nibble(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("not a hex digit in an interface id"),
        }
    }
    let text = text.as_bytes();
    assert!(text.len() == 36, "an interface id is 36 characters");
    // The 32 digits, dashes skipped, as 16 bytes in text order.
    let mut digits = [0u8; 16];
    let (mut at, mut n) = (0, 0);
    while at < text.len() {
        if text[at] != b'-' {
            digits[n / 2] = (digits[n / 2] << 4) | nibble(text[at]);
            n += 1;
        }
        at += 1;
    }
    // In memory the first three groups are little-endian.
    let mut out = digits;
    let mut k = 0;
    while k < 4 {
        out[k] = digits[3 - k];
        k += 1;
    }
    out[4] = digits[5];
    out[5] = digits[4];
    out[6] = digits[7];
    out[7] = digits[6];
    out
}

/// `ID3D12CommandAllocator`, then what every pageable object answers to.
const ALLOCATOR_IIDS: [Iid; 4] = [
    iid("6102dee4-af59-4b09-b999-b44d73f09b24"),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Every interface the list's table covers, up to List6: the six that
/// share their ids with PC, the console's own List5 and List6 (the title
/// asks for List6), then device child and object.
const LIST_IIDS: [Iid; 10] = [
    iid("7116d91c-e7e4-47ce-b8c6-ec8168f437e5"),
    iid("5b160d0f-ac1b-4185-8ba8-b3ae42a5a455"),
    iid("553103fb-1fe7-4557-bb38-946d7d0e7ca7"),
    iid("38c3e585-ff17-412c-9150-4fc6f9d72a28"),
    iid("6fda83a7-b84c-4e38-9ac8-c7bd22016b3d"),
    iid("8754318e-d3a9-4541-98cf-645b50dc4874"),
    iid("55050859-4024-474c-98cf-645b51dc4874"),
    iid("c3827890-4024-474c-98cf-645b51dc4874"),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// A command allocator. Recording goes straight to host lists, which hold
/// their own allocators, so this one only remembers its type.
#[repr(C)]
struct Allocator {
    base: Object,
    kind: u32,
}

/// The part of a console list the title's inlined code reads and writes.
#[repr(C)]
struct Console {
    /// Write pointer, then the plain, draw, API and unbiased API limits.
    /// All zero: every inline size check fails.
    limits: [u64; 5],
    spare: [u32; 64],
    /// Root argument headers and a pipeline copy the inline packet
    /// builders keep; we never read them.
    graphics_roots: [u32; 128],
    compute_roots: [u32; 128],
    pipeline: [u32; 8],
    /// Room past the older layout. Newer titles' state flush (title+0x32786)
    /// copies 32 bytes of a pipeline to +0x544..+0x564 and tests +0x548, so
    /// their lists run past 0x560 by an amount we do not know; this keeps
    /// the fields below well clear of it.
    beyond: [u32; 256],
}

impl Console {
    const fn zeroed() -> Self {
        Self {
            limits: [0; 5],
            spare: [0; 64],
            graphics_roots: [0; 128],
            compute_roots: [0; 128],
            pipeline: [0; 8],
            beyond: [0; 256],
        }
    }
}

/// What a submission notes about a list between two of the title's resets
/// (`handoff::taking`).
struct Submitted {
    /// A submission has taken the host side since the reset.
    once: AtomicBool,
    /// What the first submission took did work besides pipeline syncs
    /// (`HostList::untouched`).
    worked: AtomicBool,
    /// Waits for earlier work (pipeline sync 0x420) recorded since the
    /// reset ([`draws::sync_wait`]).
    syncs: AtomicU32,
}

impl Submitted {
    const fn new() -> Self {
        Self {
            once: AtomicBool::new(false),
            worked: AtomicBool::new(false),
            syncs: AtomicU32::new(0),
        }
    }

    fn forget(&self) {
        self.once.store(false, Relaxed);
        self.worked.store(false, Relaxed);
        self.syncs.store(0, Relaxed);
    }
}

/// Monotonic non-zero per-thread tag used by [`SingleWriterDrawState`] in
/// debug and test builds to verify strict single-writer ownership with zero OS syscalls.
#[cfg(any(debug_assertions, test))]
#[inline]
fn current_thread_tag() -> u64 {
    static NEXT_TAG: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static TAG: u64 = NEXT_TAG.fetch_add(1, Ordering::Relaxed);
    }
    TAG.with(|&tag| tag)
}

/// Pass 29C-1 single-writer `DrawState` cell eliminating ~200k+ uncontended
/// `Mutex<DrawState>` atomic lock/unlock pairs per frame on command lists.
///
/// D3D12 command lists are strictly single-writer between `Reset` and `Close`,
/// and submission/handoff only accesses `DrawState` after `Close` and before
/// the next `Reset`. In debug and test builds (`#[cfg(any(debug_assertions, test))]`),
/// two atomics enforce both non-reentrant mutual exclusion (`active_borrower`)
/// and single-owner-thread recording (`recording_owner`) so any cross-thread
/// race or reentrant `&mut DrawState` alias panics immediately.
struct SingleWriterDrawState {
    state: UnsafeCell<DrawState>,
    #[cfg(any(debug_assertions, test))]
    active_borrower: AtomicU64,
    #[cfg(any(debug_assertions, test))]
    recording_owner: AtomicU64,
}

// SAFETY: `DrawState` is `Send`, and access is strictly serialized by D3D12
// command-list lifecycle (single recording thread between `Reset` and `Close`;
// submission/handoff only after `Close`). Verified atomically in debug/test builds.
unsafe impl Sync for SingleWriterDrawState {}

struct DrawStateGuard<'a> {
    state: &'a mut DrawState,
    #[cfg(any(debug_assertions, test))]
    active_borrower: &'a AtomicU64,
}

impl Deref for DrawStateGuard<'_> {
    type Target = DrawState;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.state
    }
}

impl DerefMut for DrawStateGuard<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.state
    }
}

#[cfg(any(debug_assertions, test))]
impl Drop for DrawStateGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.active_borrower.store(0, Ordering::Release);
    }
}

impl SingleWriterDrawState {
    fn new(state: DrawState) -> Self {
        Self {
            state: UnsafeCell::new(state),
            #[cfg(any(debug_assertions, test))]
            active_borrower: AtomicU64::new(0),
            #[cfg(any(debug_assertions, test))]
            recording_owner: AtomicU64::new(0),
        }
    }

    /// Acquires exclusive mutable access for the current recording thread.
    /// Zero runtime atomics in release builds; verifies non-reentrant
    /// single-owner-thread invariants in debug and test builds.
    #[inline(always)]
    fn borrow_mut(&self) -> DrawStateGuard<'_> {
        #[cfg(any(debug_assertions, test))]
        {
            let me = current_thread_tag();
            if let Err(holder) =
                self.active_borrower
                    .compare_exchange(0, me, Ordering::Acquire, Ordering::Relaxed)
            {
                panic!(
                    "TitleList::draw concurrent or reentrant mutable borrow (caller_tid={me}, holder_tid={holder})"
                );
            }
            let owner = self.recording_owner.load(Ordering::Acquire);
            if owner == 0 {
                if let Err(actual) = self.recording_owner.compare_exchange(
                    0,
                    me,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    self.active_borrower.store(0, Ordering::Release);
                    panic!(
                        "TitleList::draw raced claiming open recording owner (caller_tid={me}, owner_tid={actual})"
                    );
                }
            } else if owner != me {
                self.active_borrower.store(0, Ordering::Release);
                panic!(
                    "TitleList::draw accessed across threads while list is open (caller_tid={me}, owner_tid={owner})"
                );
            }
        }
        // SAFETY: Command list recording is strictly single-writer between
        // `Reset` and `Close`; debug/test builds enforce this atomically above.
        let state = unsafe { &mut *self.state.get() };
        DrawStateGuard {
            state,
            #[cfg(any(debug_assertions, test))]
            active_borrower: &self.active_borrower,
        }
    }

    /// Releases recording-thread ownership when the list closes so a submit
    /// thread or another pooled worker thread on `Reset` may legally take over.
    #[inline]
    fn release_recording_owner(&self) {
        #[cfg(any(debug_assertions, test))]
        {
            debug_assert_eq!(
                self.active_borrower.load(Ordering::Acquire),
                0,
                "TitleList::draw closed while still mutably borrowed"
            );
            self.recording_owner.store(0, Ordering::Release);
        }
    }

    /// Claims ownership for the thread calling `Reset` on an exclusive `&mut TitleList`.
    #[inline]
    fn reset_owner(&mut self) {
        #[cfg(any(debug_assertions, test))]
        {
            assert_eq!(
                *self.active_borrower.get_mut(),
                0,
                "TitleList::draw reset while still mutably borrowed"
            );
            *self.recording_owner.get_mut() = current_thread_tag();
        }
    }

    /// Swaps out `DrawState` during submission handoff (`detach` / `detach_parts`)
    /// and clears recording ownership so any worker may `Reset` the list next.
    #[inline]
    pub(super) fn replace_on_submit(&mut self, replacement: DrawState) -> DrawState {
        #[cfg(any(debug_assertions, test))]
        {
            assert_eq!(
                *self.active_borrower.get_mut(),
                0,
                "TitleList::draw detached while still mutably borrowed"
            );
            *self.recording_owner.get_mut() = 0;
        }
        std::mem::replace(self.state.get_mut(), replacement)
    }

    /// Runs `f` on a closed list's `DrawState` after submission completion
    /// (`handoff::tables_done`) without binding the submit thread as recording owner.
    #[inline]
    pub(super) fn with_closed_mut<R>(&self, f: impl FnOnce(&mut DrawState) -> R) -> R {
        #[cfg(any(debug_assertions, test))]
        {
            let me = current_thread_tag();
            if let Err(holder) =
                self.active_borrower
                    .compare_exchange(0, me, Ordering::Acquire, Ordering::Relaxed)
            {
                panic!(
                    "TitleList::draw tables_done concurrent borrow (caller_tid={me}, holder_tid={holder})"
                );
            }
            self.recording_owner.store(0, Ordering::Release);
        }
        // SAFETY: Submission completed and list is closed; no recording thread holds it.
        let guard = DrawStateGuard {
            state: unsafe { &mut *self.state.get() },
            #[cfg(any(debug_assertions, test))]
            active_borrower: &self.active_borrower,
        };
        let mut guard = guard;
        f(&mut guard)
    }
}

/// Lock-free lightweight shadow of bound list state used by Phase 4A
/// `wide-clear` and `depth-copy` interceptions without mutating `DrawState`.
struct ListDietTrack {
    pipeline: AtomicUsize,
    compute_table0: AtomicU64,
    rtv_count: AtomicU8,
    rtv_targets: [AtomicUsize; 8],
}

impl ListDietTrack {
    const fn new() -> Self {
        Self {
            pipeline: AtomicUsize::new(0),
            compute_table0: AtomicU64::new(0),
            rtv_count: AtomicU8::new(0),
            rtv_targets: [const { AtomicUsize::new(0) }; 8],
        }
    }

    #[inline]
    fn reset(&self, pipeline: This) {
        self.pipeline.store(pipeline as usize, Relaxed);
        self.compute_table0.store(0, Relaxed);
        self.rtv_count.store(0, Relaxed);
    }

    #[inline]
    fn set_pipeline(&self, pipeline: This) {
        self.pipeline.store(pipeline as usize, Relaxed);
    }

    #[inline]
    fn set_compute_table0(&self, handle: u64) {
        self.compute_table0.store(handle, Relaxed);
    }

    #[inline]
    fn set_rtvs(&self, rtv_resources: &[usize]) {
        let n = rtv_resources.len().min(8);
        for (dst, &res) in self.rtv_targets.iter().zip(rtv_resources.iter().take(n)) {
            dst.store(res, Relaxed);
        }
        self.rtv_count.store(n as u8, Relaxed);
    }

    #[inline]
    fn bound_rtvs(&self) -> ([usize; 8], usize) {
        let n = usize::from(self.rtv_count.load(Relaxed)).min(8);
        let mut out = [0usize; 8];
        for (dst, src) in out.iter_mut().zip(self.rtv_targets.iter()).take(n) {
            *dst = src.load(Relaxed);
        }
        (out, n)
    }

    #[inline]
    fn bound_pipeline(&self) -> This {
        self.pipeline.load(Relaxed) as This
    }

    #[inline]
    fn bound_compute_table0(&self) -> u64 {
        self.compute_table0.load(Relaxed)
    }
}

/// A title command list: the console layout, then ours. The fields after
/// [`Console`] drop in the order written.
#[repr(C)]
struct TitleList {
    base: Object,
    kind: u32,
    console: Console,
    /// Blocks handed out by [`draws::allocate_upload`], kept until reset.
    blocks: Mutex<Vec<Vec<u8>>>,
    /// Lock-free dirty flag set when `blocks` becomes non-empty so `strip`
    /// and `reset` skip locking `blocks` when no upload blocks were allocated.
    has_blocks: AtomicBool,
    /// Unkeyed heavy graphics recordings. Host lists can be swapped
    /// out at detach, so this hint belongs to the logical title list.
    hot_graphics: AtomicU8,
    /// The host list the calls record into now; none without a host GPU.
    host: Option<HostList>,
    /// The draw state the title has set (Pass 29C-1 lockless single-writer cell).
    draw: SingleWriterDrawState,
    /// The parts recorded before `host`, and the waits in front of it.
    split: Split,
    submitted: Submitted,
    /// PIX events open on this list ([`markers`]).
    scopes: Mutex<Scopes>,
    /// Lightweight Phase 4A state shadow (`wide-clear`, `depth-copy`).
    diet: ListDietTrack,
}

const _: () = assert!(offset_of!(TitleList, kind) == 0x10);
const _: () = assert!(offset_of!(TitleList, console) + offset_of!(Console, limits) == 0x18);
const _: () = assert!(offset_of!(TitleList, console) + offset_of!(Console, beyond) == 0x560);

impl TitleList {
    /// One of our lists, from the title's pointer to it.
    ///
    /// # Safety
    /// `this` is a live list of ours.
    unsafe fn at<'a>(this: This) -> &'a TitleList {
        // SAFETY: the caller's.
        unsafe { &*this.cast::<TitleList>() }
    }

    /// As [`TitleList::at`], to change. Only one thread records a list at a
    /// time, and nobody records a list while it is submitted.
    ///
    /// # Safety
    /// `this` is a live list of ours, and nothing else uses it now.
    unsafe fn at_mut<'a>(this: This) -> &'a mut TitleList {
        // SAFETY: the caller's.
        unsafe { &mut *this.cast_mut().cast::<TitleList>() }
    }

    #[inline(always)]
    fn draw_state(&self) -> DrawStateGuard<'_> {
        self.draw.borrow_mut()
    }

    /// Consume once. A second reset without Close abandons the hint.
    fn take_hot_graphics(&self) -> u8 {
        self.hot_graphics.swap(0, Relaxed)
    }

    /// None for an unsplit recording, otherwise whether the split contains draws.
    fn split_draws(&self) -> Option<bool> {
        (!self.split.closed.is_empty() || !self.split.gate.is_empty())
            .then(|| self.recorded().any(|part| part.coalesce.has_draws()))
    }

    /// The host queue the list's submissions go to is the compute one.
    fn on_compute(&self) -> bool {
        compute_queue(self.kind)
    }

    /// The host lists recorded so far, in order: the earlier parts, then
    /// the current one.
    fn recorded(&self) -> impl Iterator<Item = &HostList> {
        self.split.hosts().chain(self.host.as_ref())
    }
}

impl Drop for TitleList {
    fn drop(&mut self) {
        if let Some(hl) = self.host.as_ref() {
            hl.coalesce.finish_or_cancel_early_replay(hl);
            if hl.has_pending_blas() {
                crate::rt::discard_pending_blas(std::ptr::from_ref(self) as usize);
            }
        }
    }
}

/// Whether lists of the title's type `list_type` are submitted to the
/// compute host queue.
fn compute_queue(list_type: u32) -> bool {
    crate::queues::for_kind(list_type) == crate::queues::COMPUTE
}

/// The host list behind a title list, if there is a host GPU, without flushing
/// pending coalesced indirect draws (used internally by `with_state` where `DrawState`
/// is already about to be locked).
pub(super) fn host_list_raw<'a>(this: This) -> Option<&'a HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { TitleList::at(this) }.host.as_ref()
}

/// Lock-free check for whether title command list `this` currently has queued
/// Phase 3D RT BLAS super-batch work pending (`crate::rt::superbatch`).
#[inline]
pub(crate) fn has_pending_blas(this: This) -> bool {
    if !is_our_list(this) {
        return false;
    }
    // SAFETY: verified to be one of our `TitleList` instances.
    unsafe { TitleList::at(this) }
        .host
        .as_ref()
        .is_some_and(HostList::has_pending_blas)
}

/// Sets the lock-free pending-BLAS flag on title list `this`'s `HostList`.
/// Returns `true` iff `this` is one of our lists with an active host list.
#[inline]
pub(crate) fn set_pending_blas(this: This, pending: bool) -> bool {
    if !is_our_list(this) {
        return false;
    }
    // SAFETY: verified to be one of our `TitleList` instances.
    let Some(hl) = unsafe { TitleList::at(this) }.host.as_ref() else {
        return false;
    };
    hl.set_pending_blas(pending);
    true
}

/// Fast-path flush of any pending Phase 3D RT BLAS super-batch on `this`.
/// Must be called with `TitleList::draw` NOT locked.
#[inline]
pub(super) fn flush_pending_blas_if_any(this: This, reason: crate::rt::SuperBatchFlushReason) {
    if host_list_raw(this).is_some_and(HostList::has_pending_blas) {
        crate::rt::flush_pending_blas(this as usize, reason);
    }
}

/// The host list behind a title list, if there is a host GPU.
/// Auto-flushes any pending Phase 3D RT BLAS super-batch and any pending
/// coalesced `ExecuteIndirect` batch via 1-ns lock-free atomic checks so
/// barriers, copies, clears, queries, and foreign recorders never reorder
/// ahead of buffered work.
pub(crate) fn host_list<'a>(this: This) -> Option<&'a HostList> {
    host_list_for(this, crate::rt::SuperBatchFlushReason::CopyOrOther)
}

pub(super) fn host_list_for<'a>(
    this: This,
    blas_reason: crate::rt::SuperBatchFlushReason,
) -> Option<&'a HostList> {
    if this.is_null() {
        return None;
    }
    flush_pending_blas_if_any(this, blas_reason);
    // SAFETY: the title passes one of our lists.
    let list = unsafe { TitleList::at(this) };
    let hl = list.host.as_ref()?;
    if hl.has_pending_indirect() {
        list.draw_state().flush_pending_indirect(hl);
    }
    hl.bump_indirect_fence_epoch();
    Some(hl)
}

/// Calls `f` with the host list and the draw state of title list `this`
/// (nothing without a host GPU), flushing any pending RT BLAS super-batch first
/// (used by external GPU recorders such as DLSS/FSR/XeSS).
pub(crate) fn with_state(this: This, f: impl FnOnce(&HostList, &mut DrawState)) {
    flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::CopyOrOther);
    with_state_no_blas_flush(this, f);
}

/// As [`with_state`], attributing any pending RT BLAS super-batch flush to a draw/dispatch.
pub(super) fn with_state_for_draw(this: This, f: impl FnOnce(&HostList, &mut DrawState)) {
    flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::DrawOrDispatch);
    with_state_no_blas_flush(this, f);
}

/// As [`with_state`], without flushing pending RT BLAS super-batches (for pure state
/// setters that do not emit GPU work or disturb RT build inputs/outputs).
pub(super) fn with_state_no_blas_flush(this: This, f: impl FnOnce(&HostList, &mut DrawState)) {
    let Some(host) = host_list_raw(this) else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    let since = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let list = unsafe { TitleList::at(this) };
    f(host, &mut list.draw_state());
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(since);
}

/// Whether `this` is a non-null title command list owned by our layer.
pub(crate) fn is_our_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: any command list begins with its function table.
    let functions = unsafe { this.cast::<*const ()>().read() };
    let ours = [LIST_FUNCTIONS.0.as_ptr(), NEWER_LIST_FUNCTIONS.0.as_ptr()];
    ours.contains(&functions.cast())
}

/// Direct RAGE fast-path helper: runs `f` under ONE `DrawState` lock without COM
/// dispatch or RT BLAS super-batch flush. Returns `false` if `this` has no host list.
pub(crate) fn direct_with_state_no_blas_flush(
    this: This,
    f: impl FnOnce(&HostList, &mut DrawState),
) -> bool {
    if !is_our_list(this) {
        return false;
    }
    let Some(host) = host_list_raw(this) else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    let since = std::time::Instant::now();
    // SAFETY: verified live `TitleList` above.
    let list = unsafe { TitleList::at(this) };
    f(host, &mut list.draw_state());
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(since);
    true
}

/// Direct RAGE fast-path helper for draw/dispatch emission: flushes any pending
/// RT BLAS super-batch first and invokes `f` directly against `HostList` + `DrawState`.
pub(crate) fn direct_with_state_for_draw(
    this: This,
    f: impl FnOnce(&HostList, &mut DrawState),
) -> bool {
    if !is_our_list(this) {
        return false;
    }
    flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::DrawOrDispatch);
    direct_with_state_no_blas_flush(this, f)
}

/// Direct RAGE fast-path enhanced barrier submission straight into `AegisDAG 2.0`
/// / `HostList::coalesce`, bypassing the D3D12.X COM vtable at `+0x490`.
pub(crate) fn direct_barrier_groups(this: This, count: u32, groups: *const u8) -> bool {
    if !is_our_list(this) {
        return false;
    }
    copies::barrier_groups(this, count, groups);
    true
}

/// As [`with_state`], for the layer's own work that one of the title's
/// hooked calls records in the middle of a list (`crate::rt`). `this` may be
/// a command list that is not ours; then, or without a host list, `f` is not
/// called.
pub(crate) fn with_recording<T>(
    this: This,
    f: impl FnOnce(&HostList, &mut DrawState) -> T,
) -> Option<T> {
    if !is_our_list(this) {
        return None;
    }
    // SAFETY: the table says it is one of ours.
    let list = unsafe { TitleList::at(this) };
    let recording = list.host.as_ref()?;
    recording.coalesce.finish_or_cancel_early_replay(recording);
    let mut draw = list.draw_state();
    draw.flush_pending_indirect(recording);
    recording.bump_indirect_fence_epoch();
    Some(f(recording, &mut draw))
}

/// Every host list a closed title list was recorded into, in order, for a
/// submission that sends them together (one without waits).
pub(crate) fn host_lists_of<'a>(this: This) -> Vec<&'a HostList> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: one of our lists, closed: nothing records into it.
    let list = unsafe { TitleList::at(this) };
    if let Some(hl) = list.host.as_ref() {
        hl.coalesce.finish_or_cancel_early_replay(hl);
    }
    list.recorded().collect()
}

/// As [`host_lists_of`], as the addresses the host knows the lists by.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(title_list: This) -> Vec<usize> {
    use windows::core::Interface;
    if title_list.is_null() {
        return Vec::new();
    }
    // SAFETY: one of our lists, closed: nothing records into it.
    let list = unsafe { TitleList::at(title_list) };
    list.recorded()
        .map(|host| host.raw_d3d_list().as_raw() as usize)
        .collect()
}

/// Whether list `this` recorded a wait for a memory value, so that its
/// submission hands it to the queue part by part.
pub(crate) fn cut_list(this: This) -> bool {
    // SAFETY: one of our lists, closed and submitted.
    !this.is_null() && unsafe { TitleList::at(this) }.split.has_waits()
}

// ---- creation ----

pub(crate) extern "system" fn create_allocator(
    _device: This,
    list_type: u32,
    asked: *const Iid,
    made: *mut This,
) -> HRESULT {
    let fresh = Box::new(Allocator {
        base: Object::new(&ALLOCATOR_FUNCTIONS),
        kind: list_type,
    });
    object::hand_out(object::ALLOCATOR, fresh, asked, &ALLOCATOR_IIDS, made)
}

/// `CreateCommandList`. Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _device: This,
    _node_mask: u32,
    list_type: u32,
    allocator: This,
    first_pipeline: This,
    asked: *const Iid,
    made: *mut This,
) -> HRESULT {
    make_list(list_type, allocator, first_pipeline, asked, made)
}

/// The console's creation call takes a description: type, flags, node
/// mask, barrier batch size.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    list_type: u32,
    flags: u32,
    node_mask: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _device: This,
    desc: *const ListDesc,
    allocator: This,
    first_pipeline: This,
    asked: *const Iid,
    made: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description or null.
    match unsafe { desc.as_ref() } {
        None => E_INVALIDARG,
        Some(desc) => {
            tracing::debug!(?desc, "command lists: the console's create call");
            make_list(desc.list_type, allocator, first_pipeline, asked, made)
        }
    }
}

/// A new list of `list_type`, open, with `first_pipeline` bound (null:
/// none) as after a reset.
fn make_list(
    list_type: u32,
    allocator: This,
    first_pipeline: This,
    asked: *const Iid,
    made: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(list_type, "command lists: new list");
    let functions: &'static Table<160> = match crate::device::newer() {
        true => &NEWER_LIST_FUNCTIONS,
        false => &LIST_FUNCTIONS,
    };
    let base = Object::new(functions);
    let host =
        crate::host::host().and_then(|gpu| match gpu.new_list_for(compute_queue(list_type)) {
            Ok(mut recording) => {
                recording.mark_for_title();
                if !recording.is_compute() {
                    recording.coalesce.arm_title_phase();
                }
                Some(recording)
            }
            Err(error) => {
                tracing::warn!(%error, list_type, "command lists: the host gave no command list");
                None
            }
        });
    let mut draw = DrawState::default();
    draw.set_pipeline(first_pipeline);
    let fresh = Box::new(TitleList {
        base,
        kind: list_type,
        console: Console::zeroed(),
        blocks: Mutex::new(Vec::new()),
        has_blocks: AtomicBool::new(false),
        hot_graphics: AtomicU8::new(0),
        host,
        draw: SingleWriterDrawState::new(draw),
        split: Split::uncut(),
        submitted: Submitted::new(),
        scopes: Mutex::new(Scopes::default()),
        diet: {
            let d = ListDietTrack::new();
            d.reset(first_pipeline);
            d
        },
    });
    object::hand_out(object::LIST, fresh, asked, &LIST_IIDS, made)
}

// ---- the allocator's methods ----

extern "system" fn allocator_query(this: This, asked: *const Iid, out: *mut This) -> HRESULT {
    let known = object::is(asked, &ALLOCATOR_IIDS);
    object::answer(object::ALLOCATOR, asked, known.then_some(this), out)
}

extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}

/// The allocator holds no commands, so a reset frees nothing.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

// ---- the list's own methods ----

extern "system" fn list_query(this: This, asked: *const Iid, out: *mut This) -> HRESULT {
    let known = object::is(asked, &LIST_IIDS);
    object::answer(object::LIST, asked, known.then_some(this), out)
}

extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<TitleList>(this)
}

extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: one of our lists.
    unsafe { TitleList::at(this) }.kind
}

extern "system" fn close(this: This) -> HRESULT {
    let _span = pegasus_tracy::zone!("list: close");
    flush_pending_blas_if_any(this, crate::rt::SuperBatchFlushReason::Close);
    // With the direct feed on, this recording thread's write-combining
    // buffers are drained once per list, before another thread submits it.
    if crate::bar_memory::direct_feed().is_active() {
        crate::bar_memory::flush_wc();
    }
    with_state_no_blas_flush(this, |host, draw| {
        draw.flush_pending_with(host, crate::omnissiah_mega_indirect::FlushReason::ListClose);
        draw.transfer_counts_to_host(host);
        // SAFETY: the recording callback runs on this live title list.
        let list = unsafe { TitleList::at(this) };
        if !host.is_compute() {
            // Only the first host owns the native-start prediction.
            let first = list.split.closed.first().map_or(host, |part| &part.host);
            let hot = first.coalesce.finish_title_recording(list.split_draws());
            list.hot_graphics.store(hot, Relaxed);
        }
        host.close();
    });
    if let Some(host) = host_list_raw(this) {
        host.coalesce.maybe_schedule_early_replay(host);
    }
    if !this.is_null() {
        // SAFETY: one of our lists, now closed and transferable to submit/pool threads.
        unsafe { TitleList::at(this) }
            .draw
            .release_recording_owner();
    }
    S_OK
}

/// What a recording thread is called in a profile.
const RECORDING_THREAD: &str = "title: records lists";

/// What a lock holds, whether or not a thread panicked holding it.
fn unpoisoned<T>(locked: std::sync::LockResult<T>) -> T {
    locked.unwrap_or_else(std::sync::PoisonError::into_inner)
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    pegasus_tracy::title_thread_name(RECORDING_THREAD);
    let _span = pegasus_tracy::zone!("list: reset");
    if let Some(hl) = host_list_raw(this) {
        hl.coalesce.finish_or_cancel_early_replay(hl);
        if hl.has_pending_blas() {
            crate::rt::discard_pending_blas(this as usize);
        }
    }
    // Submissions are waited for, so every one of this list's has run.
    // SAFETY: one of our lists, which the title neither records nor
    // submits while it resets it.
    let list = unsafe { TitleList::at_mut(this) };
    if list.has_blocks.swap(false, Ordering::AcqRel) {
        unpoisoned(list.blocks.lock()).clear();
    }
    // Parts of a recording that was cut and never submitted go too (a
    // submission takes the parts it runs).
    crate::dlssfg::forget_recording(this);
    list.split.clear();
    list.submitted.forget();
    list.diet.reset(pipeline);
    list.draw.reset_owner();
    unpoisoned(list.scopes.get_mut()).clear();
    let prior_hot = list.take_hot_graphics();
    with_state_no_blas_flush(this, |recording, draw| {
        recording.reset();
        if !recording.is_compute() {
            recording.coalesce.arm_after_reset(prior_hot);
        }
        crate::cardzones::own(recording, crate::cardzones::LIST_OPEN_ZONE);
        draw.reset(pipeline);
    });
    S_OK
}

/// `ResetX(allocator, pipeline, flags)`: the flags only tune the console's
/// command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

// ---- method tables ----

/// The allocator: IUnknown 3, object 4, device child 1, allocator 2 slots.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut slots = object::d3d12_object(object::missing_table::<{ object::ALLOCATOR }, 24>());
    slots[0] = allocator_query as *const ();
    slots[2] = allocator_release as *const ();
    slots[7] = object::parent_device as *const ();
    slots[8] = allocator_reset as *const ();
    // The allocation callback setter.
    slots[9] = object::ignore as *const ();
    Table(slots)
};

type Method = Option<*const ()>;

const fn m(method: *const ()) -> Method {
    Some(method)
}

/// The methods as runs of consecutive slots of the older (2020-era) list
/// layout, each from the slot given; `None` keeps the base table's entry.
/// That layout has IUnknown 3, object 4, device child 1, list 1 and
/// graphics list 96 slots (59 as on PC, then the console's), then
/// versions 1 to 6: 140 in all.
const RUNS: [(usize, &[Method]); 10] = [
    (
        0,
        &[
            m(list_query as *const ()),
            None,
            m(list_release as *const ()),
        ],
    ),
    (
        7,
        &[
            m(object::parent_device as *const ()),
            m(list_type as *const ()),
            m(close as *const ()),
            m(reset as *const ()),
            None,
            m(draws::draw as *const ()),
            m(draws::draw_indexed as *const ()),
            m(draws::dispatch as *const ()),
            m(copies::copy_buffer_region as *const ()),
            m(copies::copy_texture_region as *const ()),
            m(copies::copy_resource as *const ()),
            None,
            m(copies::resolve as *const ()),
            m(draws::topology as *const ()),
            m(draws::viewports as *const ()),
            m(draws::scissors as *const ()),
            m(draws::blend_factor as *const ()),
            m(draws::stencil_ref as *const ()),
            m(draws::set_pipeline as *const ()),
            m(copies::barrier as *const ()),
            None,
            m(values::begin_query as *const ()),
            m(values::end_query as *const ()),
            m(values::resolve_queries as *const ()),
            None,
            m(draws::heaps as *const ()),
            // Root signatures: ours come with the pipeline.
            m(draws::ignored as *const ()),
            m(draws::ignored as *const ()),
            m(draws::compute_table as *const ()),
            m(draws::graphics_table as *const ()),
            m(draws::compute_constant as *const ()),
            m(draws::graphics_constant as *const ()),
            m(draws::compute_constants as *const ()),
            m(draws::graphics_constants as *const ()),
            m(draws::compute_cbv as *const ()),
            m(draws::graphics_cbv as *const ()),
            m(draws::compute_srv as *const ()),
            m(draws::graphics_srv as *const ()),
            m(draws::compute_uav as *const ()),
            m(draws::graphics_uav as *const ()),
            m(draws::index_buffer as *const ()),
            m(draws::vertex_buffers as *const ()),
            None,
            m(draws::targets as *const ()),
            m(copies::clear_dsv as *const ()),
            m(copies::clear_rtv as *const ()),
            m(copies::clear_uav_uint as *const ()),
            m(copies::clear_uav_float as *const ()),
        ],
    ),
    (
        56,
        &[
            m(markers::set_marker as *const ()),
            m(markers::begin_event as *const ()),
            m(markers::end_event as *const ()),
            m(draws::execute_indirect as *const ()),
            m(copies::copy_memory as *const ()),
        ],
    ),
    (
        68,
        &[
            m(draws::depth_bounds as *const ()),
            m(values::write32 as *const ()),
            m(values::write64 as *const ()),
            m(values::wait32 as *const ()),
            m(values::wait64 as *const ()),
            // The pixel shader's depth order hint.
            m(draws::ignored as *const ()),
        ],
    ),
    (78, &[m(draws::dispatch_x as *const ())]),
    (
        83,
        &[
            m(copies::copy_texture_region_x as *const ()),
            m(copies::copy_resource_x as *const ()),
        ],
    ),
    (
        98,
        &[
            m(draws::dispatch_mesh_x as *const ()),
            m(draws::driver_hint as *const ()),
        ],
    ),
    // The shading rate.
    (124, &[m(draws::ignored as *const ())]),
    (
        127,
        &[
            m(draws::dispatch_mesh as *const ()),
            None,
            // The pipeline syncs: a cache action, a wait for earlier work.
            m(draws::sync_cache as *const ()),
            m(draws::sync_wait as *const ()),
        ],
    ),
    (137, &[m(reset_x as *const ())]),
];

/// Newer titles' lists (and their DMA lists) have two more methods after
/// the PIX event ones, `InsertGpuMarker` and `InsertTimingMarker`, so every
/// slot from 59 (`ExecuteIndirect` in the older layout) on sits two
/// further. That agrees with the call sites in the title: `ExecuteIndirect`
/// at 0x1e8, value writes at 0x238/0x240, waits at 0x248/0x250, depth
/// bounds at 0x230, shading rate at 0x3f0/0x400, syncs at 0x418/0x420 and
/// `ResetX` at 0x458.
const fn in_newer(older: usize) -> usize {
    if older < 59 { older } else { older + 2 }
}

/// Slots only newer lists have, at their place there:
/// - 59 and 60, the two marker methods above;
/// - 142 (0x470), the quad sample mask `(u64)`: sixteen sample-enable bits
///   per pixel of a 2 x 2 quad, used instead of the pipeline's sample mask
///   until the next pipeline is set. The title sends it from its state
///   flush before draws to fade entities and blend levels of detail; the
///   draw state keeps it and draws with a pipeline variant that discards
///   the pixels it leaves out;
/// - 146 (0x490), the enhanced barriers `(group count, groups)`: 16-byte
///   groups `(type, count, barriers)` of 40-byte buffer barriers, built at
///   title+0x95e0;
/// - 148 (0x4a0), upload memory the list owns.
const NEWER_ONLY: [(usize, *const ()); 5] = [
    (59, markers::insert_gpu_marker as *const ()),
    (60, markers::insert_timing_marker as *const ()),
    (142, draws::quad_mask as *const ()),
    (146, copies::barrier_groups as *const ()),
    (148, draws::allocate_upload as *const ()),
];

/// The list table for older or newer titles. Every slot exists; those
/// without a method log their first call, for what newer titles add.
const fn list_methods(newer: bool) -> [*const (); 160] {
    let mut slots = object::d3d12_object(object::missing_table::<{ object::LIST }, 160>());
    let mut run = 0;
    while run < RUNS.len() {
        let (start, methods) = RUNS[run];
        let mut k = 0;
        while k < methods.len() {
            if let Some(method) = methods[k] {
                let older = start + k;
                slots[if newer { in_newer(older) } else { older }] = method;
            }
            k += 1;
        }
        run += 1;
    }
    if newer {
        let mut k = 0;
        while k < NEWER_ONLY.len() {
            slots[NEWER_ONLY[k].0] = NEWER_ONLY[k].1;
            k += 1;
        }
    }
    slots
}

static LIST_FUNCTIONS: Table<160> = Table(list_methods(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_methods(true));

/// A title list on the newer table recording into `host`, for tests.
#[cfg(test)]
fn test_list(list_type: u32, host: Option<HostList>) -> Box<TitleList> {
    Box::new(TitleList {
        base: Object::new(&NEWER_LIST_FUNCTIONS),
        kind: list_type,
        console: Console::zeroed(),
        blocks: Mutex::new(Vec::new()),
        has_blocks: AtomicBool::new(false),
        hot_graphics: AtomicU8::new(0),
        host,
        draw: SingleWriterDrawState::new(DrawState::default()),
        split: Split::uncut(),
        submitted: Submitted::new(),
        scopes: Mutex::new(Scopes::default()),
        diet: ListDietTrack::new(),
    })
}

#[cfg(test)]
mod single_writer_draw_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn d47_split_draws_include_the_tail_and_closed_middle_parts() {
        use crate::host::fake_resource::stand_in;
        use crate::host::pix_test_support::mock_host_list;

        let (copy, copy_log) = mock_host_list();
        copy.coalesce.mark_opened(true);
        assert!(copy.coalesce.push_copy_buffer_region(
            &copy,
            &stand_in(0x1000),
            0,
            &stand_in(0x2000),
            0,
            16,
        ));
        copy.close_immediate();
        let (draw, draw_log) = mock_host_list();
        draw.coalesce.mark_opened(true);
        let mut title = test_list(0, Some(draw));
        assert_eq!(title.split_draws(), None);
        title.split.closed.push(split::Part {
            waits: vec![],
            host: copy,
        });
        title.split.gate.push(ValueWait::pinned(0x3000, 3, 0, None));
        assert_eq!(title.split_draws(), Some(false));
        let draw = title.host.as_ref().unwrap();
        assert!(draw.coalesce.push_draw_instanced(draw, 3, 1, 0, 0));
        assert_eq!(title.split_draws(), Some(true));

        draw.close_immediate();
        let (tail, _) = mock_host_list();
        title.split.closed.push(split::Part {
            waits: std::mem::take(&mut title.split.gate),
            host: title.host.replace(tail).unwrap(),
        });
        assert_eq!(title.split_draws(), Some(true));
        title.hot_graphics.store(2, Relaxed);
        assert_eq!(close(std::ptr::from_ref(&*title).cast()), S_OK);
        assert_eq!(title.take_hot_graphics(), 0);
        copy_log.assert_clean();
        draw_log.assert_clean();
    }

    #[test]
    fn d47_native_title_close_carries_history_across_host_swap_once() {
        use crate::host::pix_test_support::mock_host_list;

        let mut title = test_list(0, None);
        for pass in 0..2 {
            let (mut host, journal) = mock_host_list();
            host.mark_for_title();
            host.coalesce.mark_opened(true);
            title.host = Some(host);
            let host = title.host.as_ref().unwrap();
            host.coalesce.arm_after_reset(title.take_hot_graphics());
            for _ in 0..crate::pegasus_coalesce::early_replay_min_cmds() {
                assert!(host.coalesce.push_draw_instanced(host, 3, 1, 0, 0));
            }
            // Drain explicitly to exercise a spill without starting workers.
            host.materialize_stream();
            assert_eq!(close(std::ptr::from_ref(&*title).cast()), S_OK);
            assert_eq!(title.hot_graphics.load(Relaxed), pass + 1);
            journal.assert_clean();
        }
        assert_eq!(title.take_hot_graphics(), 2);
        assert_eq!(title.take_hot_graphics(), 0);
    }

    #[test]
    fn single_writer_draw_allows_clean_close_and_cross_thread_handoff() {
        let cell = Arc::new(SingleWriterDrawState::new(DrawState::default()));
        {
            let mut g = cell.borrow_mut();
            g.set_quad_mask(0x55AA);
        }
        cell.release_recording_owner();

        let other = Arc::clone(&cell);
        std::thread::spawn(move || {
            {
                let mut g = other.borrow_mut();
                g.set_quad_mask(0xAA55);
            }
            other.release_recording_owner();
        })
        .join()
        .expect("clean handoff across threads after close");

        // Post-submit `with_closed_mut` runs cleanly without locking out future workers.
        cell.with_closed_mut(DrawState::tables_done);
        let other2 = Arc::clone(&cell);
        std::thread::spawn(move || {
            let _g = other2.borrow_mut();
        })
        .join()
        .expect("future worker claims unowned list after tables_done");
    }

    #[test]
    fn single_writer_draw_catches_cross_thread_open_recording_violation() {
        let cell = Arc::new(SingleWriterDrawState::new(DrawState::default()));
        {
            let _g = cell.borrow_mut();
            // Intentionally NOT releasing owner (list remains open on this thread).
        }
        let intruder = Arc::clone(&cell);
        let outcome = std::thread::spawn(move || {
            let _bad = intruder.borrow_mut();
        })
        .join();
        assert!(
            outcome.is_err(),
            "cross-thread access to an open TitleList::draw must panic in debug/test builds"
        );
    }

    #[test]
    fn single_writer_draw_catches_reentrant_mutable_borrow() {
        let cell = SingleWriterDrawState::new(DrawState::default());
        let _first = cell.borrow_mut();
        let reentrant = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _second = cell.borrow_mut();
        }));
        assert!(
            reentrant.is_err(),
            "reentrant mutable borrow on TitleList::draw must panic in debug/test builds"
        );
    }
}

#[cfg(test)]
mod pins;
#[cfg(test)]
mod wait_tests;
