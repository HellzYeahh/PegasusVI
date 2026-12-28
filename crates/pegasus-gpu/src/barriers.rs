//! Barriers on host lists: the title's own, and the layer's.
//!
//! The title orders its work with enhanced barriers only: `Barrier` calls
//! of buffer and texture groups, in PC values (`crate::list`
//! `barrier_groups`). Each call becomes one host `Barrier` call
//! ([`title_groups`]): buffer entries as global barriers, texture entries
//! as texture barriers on the host textures. The layer adds barriers of
//! its own in three places: waits around its own work inside a title list
//! ([`OwnWait`], [`wait`]); brackets that take a title texture to a layout
//! its own list needs at a submission and back ([`bracket`]); and the
//! barriers of the textures only it owns ([`around`], [`depth_written`]).
//!
//! # Title textures
//!
//! A title texture's host texture is, subresource by subresource, in the
//! layout the title's own barriers state at each point of the submission
//! order. The title keeps that true by itself: the host texture is made in
//! the layout the title creates it in (`crate::resource` `hosted`, at its
//! first use or the first barrier naming it), every use that needs another
//! layout has a barrier of the title's before it, and a list's first use of
//! a texture is stated in a list the title submits ahead of it. So the
//! layer changes no layout for a command it mirrors (a draw's targets, a
//! table's views, a copy, a clear, a resolve).
//!
//! The specification lets one texture see both legacy and enhanced
//! barriers only through the common state, so a title texture sees
//! enhanced ones alone: a legacy transition of the title's is recorded as
//! the texture barrier it stands for ([`title_transition`]), and its other
//! legacy barriers on a texture name no resource (`crate::list`
//! `host_barrier`). The layer's own textures (depth twins, objects at
//! loaded handles, `crate::resource::HostTexture::resting_state`) keep legacy
//! states, and a title entry naming one is not passed on.
//!
//! Each entry is translated alone ([`tables::side`]), so nothing is kept
//! between entries: a shader read also allows the layer's copies to read;
//! the displayed back buffer is in the common layout; a depth texture in
//! unordered access is in the common layout too, its colour twin
//! (`crate::resource::Twin`) is written by the shaders, and the two are
//! copied into each other where an entry takes the depth texture into or
//! out of that layout. Everything else, the range and the flags, is the
//! title's.
//!
//! # Indirect arguments
//!
//! An indirect record is ordered before its fetch by the title's own
//! barriers, passed through on the one host queue, and by its waits for
//! memory values, which need none: the write waited for ends its
//! `ExecuteCommandLists` call (`crate::host::Host::send_groups`), the
//! waiting list goes after it, and D3D12 finishes and flushes a call's work
//! when it completes. The layer orders only what it writes itself, the
//! clamp's scratch ([`OwnWait::AfterClamp`]).
//!
//! With diagnostics each call and each wait of the layer's is a line in the
//! frame dump's ops file, and the report counts them (`diag`).

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER,
    D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::{host::HostList, resource::HostTexture};

#[cfg(feature = "diagnostics")]
mod diag;
mod named;
mod tables;
mod title;

#[cfg(feature = "diagnostics")]
pub(crate) use diag::{
    BarrierMarks, IndirectOrder, drawn, epochs, execution, other_barrier, recorded, submitted,
    sync_seen, tallies, title_ordered_indirect, unordered, used,
};
pub(crate) use named::named_by_debug_layer;
pub(crate) use tables::{made_in, state_layout};
pub(crate) use title::{title_groups, title_transition};

use tables::{access, layout, sync};

/// The syncs, accesses and layouts other modules name.
pub(crate) const SYNC_ALL_SHADING: u32 = sync::ALL_SHADING;
pub(crate) const SYNC_COPY: u32 = sync::COPY;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = access::UNORDERED_ACCESS;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = access::SHADER_RESOURCE;
pub(crate) const ACCESS_COPY_DEST: u32 = access::COPY_DEST;
pub(crate) const ACCESS_COPY_SOURCE: u32 = access::COPY_SOURCE;
pub(crate) const LAYOUT_UNDEFINED: u32 = layout::UNDEFINED;
pub(crate) const LAYOUT_COMMON: u32 = layout::COMMON;
pub(crate) const LAYOUT_GENERIC_READ: u32 = layout::GENERIC_READ;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = layout::UNORDERED_ACCESS;

/// A texture barrier's range naming every subresource: the first index
/// `u32::MAX` with no mip count.
pub(crate) const WHOLE: [u32; 6] = [u32::MAX, 0, 0, 0, 0, 0];

/// A global barrier, laid out as `D3D12_GLOBAL_BARRIER`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) struct GlobalBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

/// All work before, all work after, any access: what stands in for a group
/// or a value that cannot be read.
pub(crate) const FULL: GlobalBarrier = GlobalBarrier {
    sync_before: sync::ALL,
    sync_after: sync::ALL,
    access_before: access::COMMON,
    access_after: access::COMMON,
};

impl GlobalBarrier {
    /// The global barrier of syncs and accesses, each `[before, after]`.
    fn between(stages: [u32; 2], accesses: [u32; 2]) -> Self {
        let ([sync_before, sync_after], [access_before, access_after]) = (stages, accesses);
        GlobalBarrier {
            sync_before,
            sync_after,
            access_before,
            access_after,
        }
    }

    /// Crate-internal constructor from explicit `[before, after]` sync and access masks.
    #[inline]
    pub(crate) const fn from_parts(stages: [u32; 2], accesses: [u32; 2]) -> Self {
        Self {
            sync_before: stages[0],
            sync_after: stages[1],
            access_before: accesses[0],
            access_after: accesses[1],
        }
    }

    /// Raw `[sync_before, sync_after]` and `[access_before, access_after]` payload.
    #[inline]
    pub(crate) const fn parts(self) -> ([u32; 2], [u32; 2]) {
        (
            [self.sync_before, self.sync_after],
            [self.access_before, self.access_after],
        )
    }

    /// Whether an indirect argument fetch behind it is ordered by it: its
    /// sync after takes in execute-indirect and its access after is any
    /// access or indirect arguments. (vkd3d-proton decides the same way
    /// when it maps a barrier.)
    pub(crate) fn feeds_indirect(&self) -> bool {
        let stage = self.sync_after & (sync::ALL | sync::EXECUTE_INDIRECT) != 0;
        let reads = self.access_after == access::COMMON
            || self.access_after & access::INDIRECT_ARGUMENT != 0;
        stage && reads
    }

    /// Whether the D3D12 runtime accepts this access pair in a global
    /// barrier. Such a barrier changes no layout, so it may not stand for a change that
    /// needs one (D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's message 1331, and the list fails to close): the texture
    /// accesses before and after together must fit one layout
    /// ([`tables::LAYOUT_ACCESSES`]; read from the runtime's refusals of
    /// depth write to shader resource and its rule for COMMON). Any access
    /// before goes only with any access after; NO_ACCESS is never a global
    /// barrier's.
    pub(crate) fn d3d12_takes(&self) -> bool {
        let (before, after) = (self.access_before, self.access_after);
        if after == access::COMMON {
            return before != access::NO_ACCESS;
        }
        match before {
            access::COMMON | access::NO_ACCESS => false,
            _ if after == access::NO_ACCESS => false,
            _ => {
                let on_textures = (before | after) & tables::TEXTURE_ACCESSES;
                tables::LAYOUT_ACCESSES
                    .iter()
                    .any(|&fits| on_textures & !fits == 0)
            }
        }
    }

    /// Whether every value is one the title's mappings make.
    fn is_titles(&self) -> bool {
        let stages = |s: u32| s & !tables::TITLE_SYNCS == 0;
        let accesses = |a: u32| a == access::NO_ACCESS || a & !tables::TITLE_ACCESSES == 0;
        stages(self.sync_before)
            && stages(self.sync_after)
            && accesses(self.access_before)
            && accesses(self.access_after)
    }

    /// The barrier as a hardware compute list may state it.
    pub(crate) fn for_compute(self) -> Self {
        let before = tables::compute_sync(self.sync_before, self.access_before);
        let after = tables::compute_sync(self.sync_after, self.access_after);
        GlobalBarrier {
            sync_before: before,
            sync_after: after,
            access_before: tables::compute_access(before, self.access_before, false),
            access_after: tables::compute_access(after, self.access_after, false),
        }
    }

    /// Takes `next` into this barrier, an earlier one of the same call, if
    /// one barrier can say both: `next` repeats it, or has its syncs and
    /// the joined accesses are a pair D3D12 takes (neither side names
    /// NO_ACCESS; any access joined with anything is any access).
    pub(crate) fn absorb(&mut self, next: GlobalBarrier) -> bool {
        if *self == next {
            return true;
        }
        let same_scope = (self.sync_before, self.sync_after) == (next.sync_before, next.sync_after);
        let sides = [
            self.access_before,
            self.access_after,
            next.access_before,
            next.access_after,
        ];
        if !same_scope || sides.contains(&access::NO_ACCESS) {
            return false;
        }
        let join = |a: u32, b: u32| {
            if a == access::COMMON || b == access::COMMON {
                access::COMMON
            } else {
                a | b
            }
        };
        let joined = GlobalBarrier {
            access_before: join(self.access_before, next.access_before),
            access_after: join(self.access_after, next.access_after),
            ..*self
        };
        joined.d3d12_takes() && {
            *self = joined;
            true
        }
    }

    /// Whether this global barrier is strictly a same-domain, covered-stage Read-After-Read
    /// no-op (non-`NONE`, non-`SPLIT` syncs, `sync_before` covers `sync_after`, and both
    /// accesses are non-empty subsets of pure read-only bits with `access_after ⊆ access_before`).
    #[inline]
    pub(crate) const fn is_pure_rar_noop(self) -> bool {
        pegasus_framegraph::hazard::is_redundant_same_domain_rar(
            self.sync_before,
            self.sync_after,
            self.access_before,
            self.access_after,
        )
    }

    /// Whether this global barrier is an ordinary, non-split, non-`NONE`, non-`NO_ACCESS`
    /// barrier eligible for zero-work consecutive subsumption and unioning.
    #[inline]
    pub(crate) const fn is_eligible_for_zero_work_merge(self) -> bool {
        self.sync_before != sync::NONE
            && self.sync_after != sync::NONE
            && ((self.sync_before | self.sync_after) & sync::SPLIT) == 0
            && (self.access_before & access::NO_ACCESS) == 0
            && (self.access_after & access::NO_ACCESS) == 0
    }

    #[inline]
    const fn sync_covers(outer: u32, inner: u32) -> bool {
        pegasus_framegraph::hazard::sync_covers(outer, inner)
    }

    #[inline]
    const fn access_covers(outer: u32, inner: u32) -> bool {
        if (outer & access::NO_ACCESS) != 0 || (inner & access::NO_ACCESS) != 0 {
            return false;
        }
        if outer == access::COMMON {
            return true;
        }
        if inner == access::COMMON {
            return false;
        }
        (inner & !outer) == 0
    }

    /// Returns `true` iff `self`, when emitted with ZERO intervening GPU work before `other`,
    /// mathematically subsumes `other` on every sync and access side.
    #[inline]
    pub(crate) const fn strictly_subsumes(self, other: Self) -> bool {
        self.is_eligible_for_zero_work_merge()
            && other.is_eligible_for_zero_work_merge()
            && Self::sync_covers(self.sync_before, other.sync_before)
            && Self::sync_covers(self.sync_after, other.sync_after)
            && Self::access_covers(self.access_before, other.access_before)
            && Self::access_covers(self.access_after, other.access_after)
    }

    /// Unions two consecutive zero-work global barriers into ONE single D3D12-legal
    /// `GlobalBarrier` (`SyncBefore |=`, `SyncAfter |=`, `AccessBefore |=`, `AccessAfter |=`,
    /// upholding `SYNC_ALL` exclusivity `#1328`, `ACCESS_COMMON == 0` absorption, and
    /// `#1331` texture-layout compatibility via [`Self::d3d12_takes`]).
    ///
    /// Returns `None` if either barrier uses `SYNC_NONE`, `SYNC_SPLIT`, or `ACCESS_NO_ACCESS`,
    /// or if the unioned access pair would fail D3D12 validation (`#1331`).
    #[inline]
    pub(crate) fn try_union_zero_work(self, other: Self) -> Option<Self> {
        if !self.is_eligible_for_zero_work_merge() || !other.is_eligible_for_zero_work_merge() {
            return None;
        }
        if self.strictly_subsumes(other) {
            return Some(self);
        }
        if other.strictly_subsumes(self) {
            return Some(other);
        }
        let join_sync = |a: u32, b: u32| {
            if a == sync::ALL || b == sync::ALL {
                sync::ALL
            } else {
                a | b
            }
        };
        let join_access = |a: u32, b: u32| {
            if a == access::COMMON || b == access::COMMON {
                access::COMMON
            } else {
                a | b
            }
        };
        let mut sync_before = join_sync(self.sync_before, other.sync_before);
        let mut sync_after = join_sync(self.sync_after, other.sync_after);
        let access_before = join_access(self.access_before, other.access_before);
        let access_after = join_access(self.access_after, other.access_after);
        // D3D12 Debug Layer `#1331`: `CLEAR_UNORDERED_ACCESS_VIEW` is incompatible with
        // `ACCESS_COMMON`; widen to `SYNC_ALL` so unioned barriers stay strictly legal.
        if access_before == access::COMMON && (sync_before & sync::CLEAR_UAV) != 0 {
            sync_before = sync::ALL;
        }
        if access_after == access::COMMON && (sync_after & sync::CLEAR_UAV) != 0 {
            sync_after = sync::ALL;
        }
        let joined = GlobalBarrier {
            sync_before,
            sync_after,
            access_before,
            access_after,
        };
        joined.d3d12_takes().then_some(joined)
    }
}

/// Zero-allocation coalescer and subsumption tracker for consecutive zero-work global
/// barriers (`PEGASUS_PRUNE_REDUNDANT_BARRIERS=1`).
///
/// Safety invariant:
/// - `pending` holds consecutive pure-global barriers accumulated with ZERO intervening GPU
///   work since the last emitted command.
/// - `emitted` holds eligible global barriers already emitted onto the D3D12 list with ZERO
///   intervening GPU work since emission.
/// - `on_gpu_work` MUST be called strictly BEFORE any Draw, Dispatch, DispatchMesh,
///   ExecuteIndirect, Copy, Clear, Resolve, RT build, or Discard: it flushes `pending` first,
///   then immediately clears `emitted` so real RAW/WAW/WAR barriers are never dropped.
/// - `flush_pending` MUST be called before closing or exiting a replayed list so trailing
///   inter-list barriers are always preserved.
pub(crate) struct ZeroWorkGlobalCoalescer {
    pending: [GlobalBarrier; 8],
    pending_len: u8,
    emitted: [GlobalBarrier; 8],
    emitted_len: u8,
}

impl Default for ZeroWorkGlobalCoalescer {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ZeroWorkGlobalCoalescer {
    pub(crate) const fn new() -> Self {
        Self {
            pending: [FULL; 8],
            pending_len: 0,
            emitted: [FULL; 8],
            emitted_len: 0,
        }
    }

    #[inline]
    fn compact_pending(&mut self) -> u64 {
        let len = usize::from(self.pending_len);
        if len < 2 {
            return 0;
        }
        let mut pruned = 0u64;
        let mut out_len = 0usize;
        for i in 0..len {
            let g = self.pending[i];
            let mut merged = false;
            for j in 0..out_len {
                if let Some(u) = self.pending[j].try_union_zero_work(g) {
                    self.pending[j] = u;
                    pruned += 1;
                    merged = true;
                    break;
                }
            }
            if !merged {
                self.pending[out_len] = g;
                out_len += 1;
            }
        }
        self.pending_len = out_len as u8;
        pruned
    }

    #[inline]
    fn remember_emitted(&mut self, gs: &[GlobalBarrier]) {
        for &g in gs {
            if !g.is_eligible_for_zero_work_merge() {
                continue;
            }
            let len = usize::from(self.emitted_len);
            if self.emitted[..len].iter().any(|e| e.strictly_subsumes(g)) {
                continue;
            }
            let mut replaced = false;
            for slot in &mut self.emitted[..len] {
                if g.strictly_subsumes(*slot) {
                    *slot = g;
                    replaced = true;
                    break;
                }
            }
            if !replaced && len < self.emitted.len() {
                self.emitted[len] = g;
                self.emitted_len += 1;
            }
        }
    }

    /// Folds `incoming` zero-work global barriers into `self.pending`, dropping any entry
    /// already strictly subsumed by `self.emitted` and unioning compatible consecutive globals.
    /// Spills via `emit_spill` only if >8 mutually-incompatible barriers accumulate at once.
    /// Returns the number of redundant global barriers pruned/merged.
    pub(crate) fn push_globals(
        &mut self,
        incoming: &[GlobalBarrier],
        mut emit_spill: impl FnMut(&[GlobalBarrier]),
    ) -> u64 {
        let mut pruned = 0u64;
        for &g in incoming {
            if g.is_eligible_for_zero_work_merge() {
                let em_len = usize::from(self.emitted_len);
                if self.emitted[..em_len]
                    .iter()
                    .any(|e| e.strictly_subsumes(g))
                {
                    pruned += 1;
                    continue;
                }
                let p_len = usize::from(self.pending_len);
                let mut merged = false;
                for i in 0..p_len {
                    if let Some(unioned) = self.pending[i].try_union_zero_work(g) {
                        self.pending[i] = unioned;
                        pruned += 1;
                        merged = true;
                        break;
                    }
                }
                if merged {
                    pruned += self.compact_pending();
                    continue;
                }
            }
            if usize::from(self.pending_len) == self.pending.len() {
                let n = usize::from(self.pending_len);
                let snapshot = self.pending;
                self.pending_len = 0;
                emit_spill(&snapshot[..n]);
                self.remember_emitted(&snapshot[..n]);
            }
            let idx = usize::from(self.pending_len);
            self.pending[idx] = g;
            self.pending_len += 1;
        }
        pruned
    }

    /// Emits all accumulated `pending` global barriers (preserving `emitted` because no GPU
    /// work has run yet).
    #[inline]
    pub(crate) fn flush_pending(&mut self, mut emit: impl FnMut(&[GlobalBarrier])) {
        if self.pending_len == 0 {
            return;
        }
        let n = usize::from(self.pending_len);
        let snapshot = self.pending;
        self.pending_len = 0;
        emit(&snapshot[..n]);
        self.remember_emitted(&snapshot[..n]);
    }

    /// Folds `incoming_globals` into any pending globals and hands the combined slice to
    /// `emit_combined` (used when emitting a mixed `Barrier(globals, buffers, textures)` call).
    /// Clears `emitted` immediately if `has_discard` is true.
    #[cfg(test)]
    pub(crate) fn flush_with_combined(
        &mut self,
        incoming_globals: &[GlobalBarrier],
        has_discard: bool,
        mut emit_combined: impl FnMut(&[GlobalBarrier]),
    ) -> u64 {
        let mut pruned = 0u64;
        if !incoming_globals.is_empty() {
            pruned += self.push_globals(incoming_globals, |spill| emit_combined(spill));
        }
        let n = usize::from(self.pending_len);
        let snapshot = self.pending;
        self.pending_len = 0;
        emit_combined(&snapshot[..n]);
        if has_discard {
            self.emitted_len = 0;
        } else if n > 0 {
            self.remember_emitted(&snapshot[..n]);
        }
        pruned
    }

    /// Flushes any pending barriers strictly BEFORE a GPU operation executes, then
    /// IMMEDIATELY resets the zero-work subsumption tracker (`emitted_len = 0`) so all
    /// subsequent RAW/WAW/WAR barriers are 100% preserved.
    #[cfg(test)]
    #[inline]
    pub(crate) fn on_gpu_work(&mut self, emit: impl FnMut(&[GlobalBarrier])) {
        if self.pending_len != 0 {
            self.flush_pending(emit);
        }
        self.emitted_len = 0;
    }

    #[inline]
    pub(crate) const fn has_pending(&self) -> bool {
        self.pending_len != 0
    }

    #[inline]
    pub(crate) const fn has_emitted(&self) -> bool {
        self.emitted_len != 0
    }

    #[inline]
    pub(crate) fn clear_emitted(&mut self) {
        self.emitted_len = 0;
    }

    #[inline]
    pub(crate) fn clear_all(&mut self) {
        self.pending_len = 0;
        self.emitted_len = 0;
    }
}

/// Multi-group zero-work Enhanced Barrier batcher (globals + scoped buffers + textures)
/// used across both `CmdStream` replay (`ReplayTracker`) and native materialized command-list
/// recording (`HostList::record_native_barriers`).
///
/// Batches consecutive zero-work `ID3D12GraphicsCommandList7::Barrier()` calls (such as
/// PostFX's 6-9 back-to-back texture/global transitions) into ONE single parallel `Barrier()`
/// call while strictly enforcing every D3D12 Debug Layer invariant:
/// - `#1328` / `#1331`: Global unions validated via [`GlobalBarrier::try_union_zero_work`].
/// - `#1334`: At most one buffer or texture barrier per `ID3D12Resource*` per call (merges
///   compatible duplicate buffer barriers; flushes before any colliding resource pointer).
/// - Aliasing & discard safety: Never merges a texture release (`layout_after == UNDEFINED`
///   or `access_after == NO_ACCESS`) with a subsequent texture acquire (`layout_before ==
///   UNDEFINED`, `access_before == NO_ACCESS`, or `flags != 0`) into the same call, and
///   flushes + resets global subsumption immediately across discard flags.
/// - Pure-RAR / strict-noop pruning: Drops provably zero-effect barriers before emission.
///
/// # Safety
/// Raw `ID3D12Resource*` pointers stored inside `buffers` and `textures` strictly borrow
/// host resources kept alive by `HostList::named` / `HostList::barrier_buffers` for the
/// lifetime of the recording/flight, and are flushed or cleared before `Close()` / reset.
pub(crate) struct ZeroWorkBarrierBatcher {
    globals: ZeroWorkGlobalCoalescer,
    buffers: Vec<BufferBarrier>,
    textures: Vec<TextureBarrier>,
    has_tex_release: bool,
    pending_calls: u32,
}

// SAFETY: Borrowed COM resource pointers are immutable handles kept alive by the owning
// `HostList` for the entire recording and submission flight.
unsafe impl Send for ZeroWorkBarrierBatcher {}

impl Default for ZeroWorkBarrierBatcher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ZeroWorkBarrierBatcher {
    pub(crate) const fn new() -> Self {
        Self {
            globals: ZeroWorkGlobalCoalescer::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            has_tex_release: false,
            pending_calls: 0,
        }
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.globals.has_pending() || !self.buffers.is_empty() || !self.textures.is_empty()
    }

    #[inline]
    pub(crate) fn has_active_state(&self) -> bool {
        self.has_pending() || self.globals.has_emitted()
    }

    /// Returns the widest active zero-work global barrier `(sync_before, sync_after,
    /// access_before, access_after)` accumulated with zero intervening GPU work, used by
    /// AegisDAG 2.0 to seed cross-segment pre-region barrier dominance across merged streams.
    #[inline]
    pub(crate) fn active_global_dom(&self) -> Option<(u32, u32, u32, u32)> {
        let mut best: Option<GlobalBarrier> = None;
        let mut consider = |g: GlobalBarrier| {
            if !g.is_eligible_for_zero_work_merge() {
                return;
            }
            best = match best {
                None => Some(g),
                Some(prev) => prev.try_union_zero_work(g).or(Some(prev)),
            };
        };
        for &g in &self.globals.emitted[..usize::from(self.globals.emitted_len)] {
            consider(g);
        }
        for &g in &self.globals.pending[..usize::from(self.globals.pending_len)] {
            consider(g);
        }
        best.map(|g| (g.sync_before, g.sync_after, g.access_before, g.access_after))
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.globals.clear_all();
        self.buffers.clear();
        self.textures.clear();
        self.has_tex_release = false;
        self.pending_calls = 0;
    }

    /// Accumulates `(incoming_globals, incoming_buffers, incoming_textures)` into the
    /// pending zero-work batch, flushing via `emit` only on `#1334` resource collision,
    /// placed-resource release->acquire ordering, discard flags, or global-table spill.
    /// Returns `(pruned_globals, pruned_noop_resource_barriers)`.
    pub(crate) fn push_all(
        &mut self,
        incoming_globals: &[GlobalBarrier],
        incoming_buffers: &[BufferBarrier],
        incoming_textures: &[TextureBarrier],
        compute: bool,
        mut emit: impl FnMut(&[GlobalBarrier], &[BufferBarrier], &[TextureBarrier]),
    ) -> (u64, u64) {
        let mut pruned_g = 0u64;
        let mut pruned_r = 0u64;
        let mut contributed = false;

        // 1. Check for texture aliasing-acquire, discard, placed-heap release ordering, or
        //    `#1334` resource-pointer conflict against an already-pending batch before adding
        //    any entries from this call.
        let mut incoming_needs_preflush = false;
        if self.has_tex_release && (!incoming_globals.is_empty() || !incoming_buffers.is_empty()) {
            incoming_needs_preflush = true;
        }
        if !incoming_needs_preflush && !incoming_textures.is_empty() && self.has_pending() {
            for &t in incoming_textures {
                if t.is_strict_noop() || t.is_pure_rar_noop() {
                    continue;
                }
                if t.has_discard() || t.is_aliasing_acquire() {
                    incoming_needs_preflush = true;
                    break;
                }
                // `#1334` guarantees at most one pending barrier per texture pointer.
                let ptr = t.resource_ptr();
                if let Some(prev) = self.textures.iter().find(|p| p.resource_ptr() == ptr)
                    && !prev.same_state_duplicate(&t)
                {
                    incoming_needs_preflush = true;
                    break;
                }
            }
        }
        if incoming_needs_preflush {
            self.flush_pending(&mut emit);
        }

        // 2. Fold incoming buffer barriers (enforcing `#1334`: at most one per resource).
        for &b in incoming_buffers {
            if b.is_strict_noop() || b.is_pure_rar_noop() {
                pruned_r += 1;
                continue;
            }
            let ptr = b.resource_ptr();
            if let Some(pos) = self.buffers.iter().position(|p| p.resource_ptr() == ptr) {
                if self.buffers[pos].same_state_duplicate(&b) {
                    pruned_r += 1;
                    continue;
                }
                let mut merged = self.buffers[pos].desc();
                if pegasus_framegraph::hazard::merge_same_resource_barrier(
                    &mut merged,
                    b.desc(),
                    compute,
                    false,
                ) {
                    self.buffers[pos].set_desc(merged);
                    pruned_r += 1;
                    continue;
                }
                // Non-mergeable same-resource pair: flush prior batch strictly first.
                self.flush_pending(&mut emit);
            }
            self.buffers.push(b);
            contributed = true;
        }

        // 3. Fold incoming texture barriers (enforcing `#1334`, aliasing order, and discard).
        let mut incoming_has_aliasing_or_discard = false;
        for &t in incoming_textures {
            if t.is_strict_noop() || t.is_pure_rar_noop() {
                pruned_r += 1;
                continue;
            }
            if t.has_discard() || t.is_aliasing_acquire() {
                incoming_has_aliasing_or_discard = true;
            }
            // `#1334` guarantees at most one pending barrier per texture pointer.
            let ptr = t.resource_ptr();
            if let Some(prev) = self.textures.iter().find(|p| p.resource_ptr() == ptr) {
                if prev.same_state_duplicate(&t) {
                    pruned_r += 1;
                    continue;
                }
                self.flush_pending(&mut emit);
            } else if self.has_tex_release && t.is_aliasing_acquire() {
                self.flush_pending(&mut emit);
            }
            if t.is_aliasing_release() {
                self.has_tex_release = true;
            }
            self.textures.push(t);
            contributed = true;
        }

        // 4. Fold incoming global barriers (dropping pure-RAR no-ops and unioning compatible).
        if !incoming_globals.is_empty() {
            let mut filtered = [FULL; 8];
            let mut filtered_len = 0usize;
            for &g in incoming_globals {
                if g.is_pure_rar_noop() {
                    pruned_g += 1;
                    continue;
                }
                if filtered_len == filtered.len() {
                    let prev_pending_g = self.globals.pending_len;
                    let b_empty = self.buffers.is_empty();
                    let t_empty = self.textures.is_empty();
                    let _ = (b_empty, t_empty);
                    let chunk = &filtered[..filtered_len];
                    let p = self.push_globals_preserving_order(chunk, &mut emit);
                    pruned_g += p;
                    if self.globals.pending_len != prev_pending_g || p > 0 {
                        contributed = true;
                    }
                    filtered_len = 0;
                }
                filtered[filtered_len] = g;
                filtered_len += 1;
            }
            if filtered_len > 0 {
                let p = self.push_globals_preserving_order(&filtered[..filtered_len], &mut emit);
                pruned_g += p;
                contributed = true;
            }
        }

        if contributed && self.has_pending() {
            self.pending_calls = self.pending_calls.saturating_add(1);
        }

        // 5. Discard / aliasing-acquire transitions act as a write-side boundary: flush and
        //    reset global subsumption now so subsequent globals are never falsely subsumed.
        if incoming_has_aliasing_or_discard {
            self.flush_pending(&mut emit);
            self.globals.clear_emitted();
        }

        (pruned_g, pruned_r)
    }

    fn push_globals_preserving_order(
        &mut self,
        gs: &[GlobalBarrier],
        emit: &mut impl FnMut(&[GlobalBarrier], &[BufferBarrier], &[TextureBarrier]),
    ) -> u64 {
        let buffers = &mut self.buffers;
        let textures = &mut self.textures;
        let has_tex_release = &mut self.has_tex_release;
        let pending_calls = &mut self.pending_calls;
        self.globals.push_globals(gs, |spill| {
            if *pending_calls >= 2 {
                record_merged_barrier_calls(u64::from(*pending_calls - 1));
            }
            *pending_calls = 0;
            emit(spill, buffers, textures);
            buffers.clear();
            textures.clear();
            *has_tex_release = false;
        })
    }

    /// Flushes all pending globals, buffers, and textures in ONE single `Barrier()` call
    /// while preserving `emitted` global subsumption (because zero GPU work has executed).
    #[inline]
    pub(crate) fn flush_pending(
        &mut self,
        mut emit: impl FnMut(&[GlobalBarrier], &[BufferBarrier], &[TextureBarrier]),
    ) {
        if !self.has_pending() {
            return;
        }
        let _inq_bar = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::BarrierFlush,
            "BarrierCombiner::flush_pending",
            u64::from(self.pending_calls),
        );
        crate::inquisitor_bridge::note_barrier_flush();
        if self.pending_calls >= 2 {
            record_merged_barrier_calls(u64::from(self.pending_calls - 1));
        }
        self.pending_calls = 0;
        let buffers = &mut self.buffers;
        let textures = &mut self.textures;
        if self.globals.has_pending() {
            self.globals.flush_pending(|gs| {
                emit(gs, buffers, textures);
            });
        } else {
            emit(&[], buffers, textures);
        }
        buffers.clear();
        textures.clear();
        self.has_tex_release = false;
    }

    /// Flushes pending barriers strictly BEFORE a GPU work command, then immediately resets
    /// zero-work global subsumption so subsequent RAW/WAW/WAR barriers are 100% preserved.
    #[inline]
    pub(crate) fn on_gpu_work(
        &mut self,
        emit: impl FnMut(&[GlobalBarrier], &[BufferBarrier], &[TextureBarrier]),
    ) {
        if self.has_pending() {
            self.flush_pending(emit);
        }
        self.globals.clear_emitted();
    }
}

static PRUNED_REDUNDANT_GLOBALS: AtomicU64 = AtomicU64::new(0);
static PRUNED_NOOP_RESOURCE_BARRIERS: AtomicU64 = AtomicU64::new(0);
static MERGED_ZERO_WORK_BARRIER_CALLS: AtomicU64 = AtomicU64::new(0);
static CUM_PRUNED_GLOBALS: AtomicU64 = AtomicU64::new(0);
static CUM_PRUNED_NOOP: AtomicU64 = AtomicU64::new(0);
static CUM_MERGED_CALLS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn record_pruned_globals(n: u64) {
    if n != 0 {
        PRUNED_REDUNDANT_GLOBALS.fetch_add(n, Ordering::Relaxed);
        CUM_PRUNED_GLOBALS.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_pruned_noop_resource_barriers(n: u64) {
    if n != 0 {
        PRUNED_NOOP_RESOURCE_BARRIERS.fetch_add(n, Ordering::Relaxed);
        CUM_PRUNED_NOOP.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_merged_barrier_calls(n: u64) {
    if n != 0 {
        MERGED_ZERO_WORK_BARRIER_CALLS.fetch_add(n, Ordering::Relaxed);
        CUM_MERGED_CALLS.fetch_add(n, Ordering::Relaxed);
    }
}

/// Cumulative `(pruned_globals, pruned_noop_resource, merged_calls)` counters for
/// `ZeroWorkBarrierBatcher` telemetry in Augur Sentinel and F10 `state.json`.
pub(crate) fn zero_work_counters() -> (u64, u64, u64) {
    (
        CUM_PRUNED_GLOBALS.load(Ordering::Relaxed),
        CUM_PRUNED_NOOP.load(Ordering::Relaxed),
        CUM_MERGED_CALLS.load(Ordering::Relaxed),
    )
}

/// Filters `buffers` in place, dropping provably zero-effect `SYNC_NONE -> SYNC_NONE`
/// buffer barriers, strictly pure Read-After-Read no-ops, and exact zero-work duplicates
/// within the same barrier batch.
#[cfg(test)]
pub(crate) fn prune_redundant_buffers(buffers: &mut Vec<BufferBarrier>) -> u64 {
    if buffers.is_empty() {
        return 0;
    }
    let before = buffers.len();
    let mut out_len = 0usize;
    for i in 0..buffers.len() {
        let b = buffers[i];
        if b.is_strict_noop() || b.is_pure_rar_noop() {
            continue;
        }
        if buffers[..out_len]
            .iter()
            .any(|prev| prev.same_state_duplicate(&b))
        {
            continue;
        }
        buffers[out_len] = b;
        out_len += 1;
    }
    buffers.truncate(out_len);
    (before - out_len) as u64
}

/// Filters `textures` in place, dropping provably zero-effect `SYNC_NONE -> SYNC_NONE`
/// same-layout non-discard barriers, same-layout non-discard strictly pure Read-After-Read
/// no-ops, and exact same-layout non-discard duplicates within the same barrier batch.
/// Never drops layout transitions, discards, aliasing endpoints, or real sync barriers.
pub(crate) fn prune_redundant_textures(textures: &mut Vec<TextureBarrier>) -> u64 {
    if textures.is_empty() {
        return 0;
    }
    let before = textures.len();
    let mut out_len = 0usize;
    for i in 0..textures.len() {
        let t = textures[i];
        if t.is_strict_noop() || t.is_pure_rar_noop() {
            continue;
        }
        if textures[..out_len]
            .iter()
            .any(|prev| prev.same_state_duplicate(&t))
        {
            continue;
        }
        textures[out_len] = t;
        out_len += 1;
    }
    textures.truncate(out_len);
    (before - out_len) as u64
}

/// A buffer barrier on one host buffer, laid out as `D3D12_BUFFER_BARRIER`.
/// D3D12 Enhanced Barriers specify whole-buffer barriers via `offset = 0`, `size = u64::MAX`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BufferBarrier {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
    resource: *mut std::ffi::c_void,
    offset: u64,
    size: u64,
}

impl BufferBarrier {
    /// Whole-buffer enhanced barrier on `resource` with `[before, after]` syncs and accesses,
    /// sanitized for hardware compute command lists when `compute` is true.
    pub(crate) fn whole(
        resource: &ID3D12Resource,
        stages: [u32; 2],
        accesses: [u32; 2],
        compute: bool,
    ) -> Self {
        let mut g = GlobalBarrier::between(stages, accesses);
        if compute {
            g = g.for_compute();
        }
        // D3D12 Debug Layer `#1331`: `CLEAR_UNORDERED_ACCESS_VIEW` is incompatible with
        // `ACCESS_COMMON` on buffer barriers; widen to `SYNC_ALL` if ever paired.
        if g.access_before == access::COMMON && (g.sync_before & sync::CLEAR_UAV) != 0 {
            g.sync_before = sync::ALL;
        }
        if g.access_after == access::COMMON && (g.sync_after & sync::CLEAR_UAV) != 0 {
            g.sync_after = sync::ALL;
        }
        Self {
            sync_before: g.sync_before,
            sync_after: g.sync_after,
            access_before: g.access_before,
            access_after: g.access_after,
            resource: resource.as_raw(),
            offset: 0,
            size: u64::MAX,
        }
    }

    /// Constructs a whole-buffer `D3D12_BUFFER_BARRIER` from an already-validated
    /// [`pegasus_framegraph::hazard::BufferBarrierDesc`].
    #[inline]
    pub(crate) fn from_desc(
        resource: &ID3D12Resource,
        desc: pegasus_framegraph::hazard::BufferBarrierDesc,
    ) -> Self {
        Self {
            sync_before: desc.sync_before,
            sync_after: desc.sync_after,
            access_before: desc.access_before,
            access_after: desc.access_after,
            resource: resource.as_raw(),
            offset: 0,
            size: u64::MAX,
        }
    }

    /// Raw borrowed `ID3D12Resource` pointer identity for deduplication/merging.
    #[inline]
    pub(crate) fn resource_ptr(&self) -> usize {
        self.resource as usize
    }

    /// Resource-agnostic sync/access payload.
    #[inline]
    pub(crate) fn desc(&self) -> pegasus_framegraph::hazard::BufferBarrierDesc {
        pegasus_framegraph::hazard::BufferBarrierDesc::new(
            self.sync_before,
            self.sync_after,
            self.access_before,
            self.access_after,
        )
    }

    /// Replaces this barrier's sync/access fields with a validated descriptor.
    #[inline]
    pub(crate) fn set_desc(&mut self, desc: pegasus_framegraph::hazard::BufferBarrierDesc) {
        self.sync_before = desc.sync_before;
        self.sync_after = desc.sync_after;
        self.access_before = desc.access_before;
        self.access_after = desc.access_after;
    }

    /// Whether an indirect argument fetch behind this buffer barrier is ordered by it.
    #[inline]
    pub(crate) fn feeds_indirect(&self) -> bool {
        self.desc().feeds_indirect()
    }

    /// Equivalent `GlobalBarrier` (used only for defensive fail-closed demotion).
    #[inline]
    pub(crate) fn as_global(&self) -> GlobalBarrier {
        GlobalBarrier::between(
            [self.sync_before, self.sync_after],
            [self.access_before, self.access_after],
        )
    }

    /// True iff this buffer barrier synchronizes no stage before or after (`SYNC_NONE -> SYNC_NONE`).
    #[inline]
    pub(crate) const fn is_strict_noop(&self) -> bool {
        self.sync_before == sync::NONE && self.sync_after == sync::NONE
    }

    /// True iff this buffer barrier is strictly a same-domain, covered-stage Read-After-Read
    /// no-op (non-`NONE`, non-`SPLIT` syncs, `sync_before` covers `sync_after`, and both
    /// accesses are non-empty subsets of pure read-only bits with `access_after ⊆ access_before`).
    #[inline]
    pub(crate) const fn is_pure_rar_noop(&self) -> bool {
        pegasus_framegraph::hazard::is_redundant_same_domain_rar(
            self.sync_before,
            self.sync_after,
            self.access_before,
            self.access_after,
        )
    }

    /// True iff `other` is an exact zero-work duplicate buffer barrier on the same resource.
    #[inline]
    pub(crate) fn same_state_duplicate(&self, other: &Self) -> bool {
        self.resource == other.resource
            && self.offset == other.offset
            && self.size == other.size
            && self.sync_before == other.sync_before
            && self.sync_after == other.sync_after
            && self.access_before == other.access_before
            && self.access_after == other.access_after
    }
}

/// A texture barrier on a host texture, laid out as
/// `D3D12_TEXTURE_BARRIER`. The texture is borrowed: whoever records the
/// barrier holds it. The range is the barrier's subresource range (an
/// index with no mip count, or first mip, mips, first slice, slices, first
/// plane, planes); flag 1 discards.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TextureBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    texture: *mut std::ffi::c_void,
    range: [u32; 6],
    flags: u32,
}

// The barriers go to D3D12 as they are.
const _ABI: () = {
    use std::mem::{align_of, size_of};
    assert!(size_of::<GlobalBarrier>() == size_of::<D3D12_GLOBAL_BARRIER>());
    assert!(align_of::<GlobalBarrier>() == align_of::<D3D12_GLOBAL_BARRIER>());
    assert!(size_of::<BufferBarrier>() == size_of::<D3D12_BUFFER_BARRIER>());
    assert!(align_of::<BufferBarrier>() == align_of::<D3D12_BUFFER_BARRIER>());
    assert!(size_of::<TextureBarrier>() == size_of::<D3D12_TEXTURE_BARRIER>());
    assert!(align_of::<TextureBarrier>() == align_of::<D3D12_TEXTURE_BARRIER>());
};

/// Returns `true` iff D3D12 barrier layout `l` is strictly legal on a hardware
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue (zero `DIRECT_QUEUE_*` or graphics-only layouts).
#[inline]
pub(crate) const fn is_compute_legal_layout(l: u32) -> bool {
    matches!(
        l,
        layout::COMMON
            | layout::GENERIC_READ
            | layout::UNORDERED_ACCESS
            | layout::SHADER_RESOURCE
            | layout::COPY_SOURCE
            | layout::COPY_DEST
            | layout::COMPUTE_COMMON
            | layout::COMPUTE_READ
            | layout::COMPUTE_UNORDERED
            | layout::COMPUTE_SHADER
            | layout::COMPUTE_COPY_SOURCE
            | layout::COMPUTE_COPY_DEST
    )
}

impl TextureBarrier {
    /// Raw borrowed `ID3D12Resource` pointer identity for overlap checks.
    #[inline]
    pub(crate) fn resource_ptr(&self) -> usize {
        self.texture as usize
    }

    /// Returns `true` if both layouts, syncs, and accesses are strictly legal on a hardware
    /// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list without altering layout semantics.
    #[inline]
    pub(crate) const fn is_compute_queue_legal(&self) -> bool {
        if ((self.sync_before | self.sync_after) & sync::SPLIT) != 0 {
            return false;
        }
        is_compute_legal_layout(self.layout_before) && is_compute_legal_layout(self.layout_after)
    }

    /// True iff this texture barrier performs no sync, no layout change, and no discard.
    #[inline]
    pub(crate) const fn is_strict_noop(&self) -> bool {
        self.sync_before == sync::NONE
            && self.sync_after == sync::NONE
            && self.layout_before == self.layout_after
            && self.flags == 0
    }

    /// True iff this texture barrier keeps the exact same non-`UNDEFINED` layout with zero
    /// discard flags and is a same-domain, covered-stage Read-After-Read no-op.
    #[inline]
    pub(crate) const fn is_pure_rar_noop(&self) -> bool {
        self.flags == 0
            && self.layout_before == self.layout_after
            && self.layout_before != layout::UNDEFINED
            && pegasus_framegraph::hazard::is_redundant_same_domain_rar(
                self.sync_before,
                self.sync_after,
                self.access_before,
                self.access_after,
            )
    }

    /// True iff this texture barrier releases an aliasing/transient texture (`UNDEFINED`
    /// target layout or `NO_ACCESS` after).
    #[inline]
    pub(crate) const fn is_aliasing_release(&self) -> bool {
        self.layout_after == layout::UNDEFINED || self.access_after == access::NO_ACCESS
    }

    /// True iff this texture barrier acquires an aliasing/transient texture (`UNDEFINED`
    /// source layout, `NO_ACCESS` before, or `DISCARD` flag).
    #[inline]
    pub(crate) const fn is_aliasing_acquire(&self) -> bool {
        self.flags != 0
            || self.layout_before == layout::UNDEFINED
            || self.access_before == access::NO_ACCESS
    }

    /// True iff this texture barrier carries a discard or non-zero flag.
    #[inline]
    pub(crate) const fn has_discard(&self) -> bool {
        self.flags != 0
    }

    /// True iff `self` and `other` are exact byte-identical same-layout non-discard texture
    /// barriers on the same resource and subresource range.
    #[inline]
    pub(crate) fn same_state_duplicate(&self, other: &Self) -> bool {
        self.flags == 0
            && other.flags == 0
            && self.layout_before == self.layout_after
            && self.layout_before == other.layout_before
            && self.layout_after == other.layout_after
            && self.texture == other.texture
            && self.range == other.range
            && self.sync_before == other.sync_before
            && self.sync_after == other.sync_after
            && self.access_before == other.access_before
            && self.access_after == other.access_after
    }

    /// Promotes `D3D12_BARRIER_SYNC_NONE` on `sync_before` / `sync_after` to
    /// `D3D12_BARRIER_SYNC_ALL` when a barrier is folded into a merged command list
    /// alongside prior or subsequent work, preventing intra-list `#1417` errors.
    #[inline]
    pub(crate) fn sanitize_for_merge(&mut self, has_prior_work: bool, has_following_work: bool) {
        if has_prior_work && self.sync_before == sync::NONE {
            self.sync_before = sync::ALL;
        }
        if has_following_work && self.sync_after == sync::NONE {
            self.sync_after = sync::ALL;
        }
    }

    /// A barrier of `texture`'s subresources `range` with syncs, accesses
    /// and layouts each `[before, after]`, and no flag.
    fn new(
        texture: &ID3D12Resource,
        stages: [u32; 2],
        accesses: [u32; 2],
        layouts: [u32; 2],
        subresources: [u32; 6],
    ) -> TextureBarrier {
        Self {
            sync_before: stages[0],
            sync_after: stages[1],
            access_before: accesses[0],
            access_after: accesses[1],
            layout_before: layouts[0],
            layout_after: layouts[1],
            texture: texture.as_raw(),
            range: subresources,
            flags: 0,
        }
    }

    /// The barrier that undoes this one.
    fn reversed(self) -> TextureBarrier {
        Self {
            sync_before: self.sync_after,
            sync_after: self.sync_before,
            access_before: self.access_after,
            access_after: self.access_before,
            layout_before: self.layout_after,
            layout_after: self.layout_before,
            ..self
        }
    }

    /// The barrier as a hardware compute list may state it: compute
    /// layouts (a layout after of UNDEFINED becomes COMMON), then per side
    /// compute syncs and texture accesses, cut to what the layout allows.
    pub(crate) fn for_compute(self) -> Self {
        let before = tables::compute_layout(self.layout_before);
        let after = match tables::compute_layout(self.layout_after) {
            layout::UNDEFINED => layout::COMMON,
            other => other,
        };
        let side = |host: u32, stages: u32, accesses: u32| {
            let stages = tables::compute_sync(stages, accesses);
            tables::fit_to_layout(host, stages, tables::compute_access(stages, accesses, true))
        };
        let (sync_before, access_before) = side(before, self.sync_before, self.access_before);
        let (sync_after, access_after) = side(after, self.sync_after, self.access_after);
        Self {
            sync_before,
            sync_after,
            access_before,
            access_after,
            layout_before: before,
            layout_after: after,
            ..self
        }
    }
}

/// The barriers that take title texture `texture`'s host texture, at a
/// submission, from the layouts the lists submitted so far left it in to
/// one where a list of the layer's may use it with `wanted`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`], or
/// [`ACCESS_SHADER_RESOURCE`] for a shader of the layer's), and those that
/// take it back. None for a subresource whose layout already allows the
/// use; one left UNDEFINED by the title goes from and back to UNDEFINED
/// with no access.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bracket(
    texture: &HostTexture,
    wanted: u32,
) -> (Vec<TextureBarrier>, Vec<TextureBarrier>) {
    bracket_for(texture, wanted, false)
}

/// Explicit copy-destination bracket for every subresource range of `texture`
/// on a direct list, **including** ranges currently in `LAYOUT_COMMON` (or any
/// other layout where `tables::holds(at, ACCESS_COPY_DEST)` is true).
///
/// Even when a layout permits copy writes without a layout transition, a
/// pre-submission upload riding in the same `ExecuteCommandLists` batch as a
/// subsequent shader read still requires an explicit `SYNC_COPY / ACCESS_COPY_DEST`
/// -> `SYNC_ALL / ACCESS_COMMON` execution and cache-flush barrier.
pub(crate) fn bracket_copy_dest(
    texture: &HostTexture,
) -> (Vec<TextureBarrier>, Vec<TextureBarrier>) {
    let (to_use, to_rest): (Vec<TextureBarrier>, Vec<TextureBarrier>) = texture
        .barrier_ranges()
        .into_iter()
        .map(|(range, at)| {
            let [into, out] = around_for(&texture.texture, range, at, access::COPY_DEST, false);
            (into, out)
        })
        .unzip();
    #[cfg(feature = "diagnostics")]
    tallies::add(tallies::BRACKETS, to_use.len() as u64);
    (to_use, to_rest)
}

/// [`bracket`] for a direct list, or a hardware compute list (`compute`).
pub(crate) fn bracket_for(
    texture: &HostTexture,
    wanted: u32,
    compute: bool,
) -> (Vec<TextureBarrier>, Vec<TextureBarrier>) {
    let pairs = texture
        .barrier_ranges()
        .into_iter()
        .filter(|&(_, at)| !tables::holds(at, wanted));
    let (to_use, to_rest): (Vec<TextureBarrier>, Vec<TextureBarrier>) = pairs
        .map(|(range, at)| {
            let [into, out] = around_for(&texture.texture, range, at, wanted, compute);
            (into, out)
        })
        .unzip();
    #[cfg(feature = "diagnostics")]
    tallies::add(tallies::BRACKETS, to_use.len() as u64);
    (to_use, to_rest)
}

/// The two barriers that take subresources `range` of `texture` from
/// layout `now` to the layout of use `wanted` (copy source or destination,
/// shader read or unordered access) and back, for a direct list.
pub(crate) fn around(
    texture: &ID3D12Resource,
    subresources: [u32; 6],
    now: u32,
    wanted: u32,
) -> [TextureBarrier; 2] {
    around_for(texture, subresources, now, wanted, false)
}

/// [`around`] for a direct list or a hardware compute list (`compute`),
/// whose shaders are compute and ray tracing ones.
pub(crate) fn around_for(
    texture: &ID3D12Resource,
    subresources: [u32; 6],
    now: u32,
    wanted: u32,
    compute: bool,
) -> [TextureBarrier; 2] {
    around_raw(texture.as_raw(), subresources, now, wanted, compute)
}

/// Single-texture UAV-to-UAV execution and cache-flush barrier in `LAYOUT_UNORDERED_ACCESS`,
/// sanitized for hardware compute command lists when `compute` is true.
pub(crate) fn uav_texture_barrier(
    texture: &ID3D12Resource,
    subresources: [u32; 6],
    compute: bool,
) -> TextureBarrier {
    let stages = if compute {
        [
            sync::COMPUTE_SHADING,
            sync::COMPUTE_SHADING | sync::RAYTRACING,
        ]
    } else {
        [sync::COMPUTE_SHADING, sync::ALL_SHADING]
    };
    let barrier = TextureBarrier::new(
        texture,
        stages,
        [access::UNORDERED_ACCESS, access::UNORDERED_ACCESS],
        [layout::UNORDERED_ACCESS, layout::UNORDERED_ACCESS],
        subresources,
    );
    if compute {
        barrier.for_compute()
    } else {
        barrier
    }
}

fn around_raw(
    texture: *mut std::ffi::c_void,
    subresources: [u32; 6],
    now: u32,
    wanted: u32,
    compute: bool,
) -> [TextureBarrier; 2] {
    let shading = if compute {
        sync::COMPUTE_SHADING | sync::RAYTRACING
    } else {
        sync::ALL_SHADING
    };
    let (target, stages) = match wanted {
        access::COPY_DEST => (layout::COPY_DEST, sync::COPY),
        access::SHADER_RESOURCE => (layout::SHADER_RESOURCE, shading),
        access::UNORDERED_ACCESS => (layout::UNORDERED_ACCESS, shading),
        w if (w & access::SHADER_RESOURCE) != 0 && (w & access::COPY_SOURCE) != 0 => {
            (layout::GENERIC_READ, shading | sync::COPY)
        }
        _ => (layout::COPY_SOURCE, sync::COPY),
    };
    // UNDEFINED holds no access and is left and entered with no sync.
    let (rest_stages, rest_access) = if now == layout::UNDEFINED {
        (sync::NONE, access::NO_ACCESS)
    } else {
        (sync::ALL, access::COMMON)
    };
    let there = TextureBarrier {
        sync_before: rest_stages,
        sync_after: stages,
        access_before: rest_access,
        access_after: wanted,
        layout_before: now,
        layout_after: target,
        texture,
        range: subresources,
        flags: 0,
    };
    let pair = [there, there.reversed()];
    if compute {
        pair.map(TextureBarrier::for_compute)
    } else {
        pair
    }
}

#[cfg(test)]
pub(super) fn bracket_copy_dest_ranges(
    ranges: &[([u32; 6], u32)],
) -> (Vec<TextureBarrier>, Vec<TextureBarrier>) {
    ranges
        .iter()
        .map(|&(range, at)| {
            let [into, out] = around_raw(std::ptr::null_mut(), range, at, access::COPY_DEST, false);
            (into, out)
        })
        .unzip()
}

/// For the pass recorder's and the capture's copies inside a title list
/// (diagnostics only): the barriers around a copy out of the first subresource of
/// title texture `texture`, which a command of the title's in the list
/// just used in legacy state `last` (`crate::host::HostList::last_use`).
/// Only where that use's layout does not allow the copy's read: a render
/// target, unordered access to a colour texture (a depth texture's is its
/// twin's), a written depth plane. (A depth view that writes the stencil
/// plane only, and one that writes no plane and is not sampled, are not
/// told apart.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(
    source: &ID3D12Resource,
    last_state: u32,
    is_depth: bool,
) -> Option<[TextureBarrier; 2]> {
    copy_read_layout(last_state, is_depth)
        .map(|layout| around(source, [0; 6], layout, access::COPY_SOURCE))
}

#[cfg(feature = "diagnostics")]
fn copy_read_layout(state: u32, depth: bool) -> Option<u32> {
    // Check the exact legacy state before conversion. Mixed states and the
    // UAV of a depth twin do not describe a write to this texture.
    let written = matches!(state, 0x4 | 0x10) || (state == 0x8 && !depth);
    written.then(|| state_layout(state))
}

#[cfg(feature = "diagnostics")]
#[test]
fn first_read_requires_an_exact_texture_write() {
    for depth in [false, true] {
        assert_eq!(copy_read_layout(0x4, depth), Some(layout::RENDER_TARGET));
        assert_eq!(copy_read_layout(0x10, depth), Some(layout::DEPTH_WRITE));
        assert_eq!(
            copy_read_layout(0x8, depth),
            (!depth).then_some(layout::UNORDERED_ACCESS)
        );
        for state in [0, 1, 0xc, 0x14, 0x20, u32::MAX] {
            assert_eq!(copy_read_layout(state, depth), None);
        }
    }
}

/// The barriers that take a whole depth texture from the common layout to
/// depth write and back: around the pass that draws a depth plane's twin
/// into the plane (`crate::host::HostList::twin_out`), at an entry that
/// takes the texture out of unordered access.
pub(crate) fn depth_written(texture: &HostTexture) -> [TextureBarrier; 2] {
    let into = TextureBarrier::new(
        &texture.texture,
        [sync::ALL, sync::DEPTH_STENCIL],
        [access::COMMON, access::DEPTH_WRITE],
        [layout::COMMON, layout::DEPTH_WRITE],
        WHOLE,
    );
    [into, into.reversed()]
}

/// Texture barriers `textures` as one `Barrier` call on `into` (`ID3D12GraphicsCommandList7`),
/// avoiding any COM `QueryInterface` overhead; nothing for none.
#[inline]
pub(crate) fn record_textures_v7(into: &ID3D12GraphicsCommandList7, textures: &[TextureBarrier]) {
    if !textures.is_empty() {
        record(into, &[], textures);
    }
}

/// Texture barriers `barriers` as one `Barrier` call on `list`, a list of
/// the layer's own; nothing for none.
pub(crate) fn record_textures(own: &ID3D12GraphicsCommandList, textures: &[TextureBarrier]) {
    if textures.is_empty() {
        return;
    }
    let Ok(enhanced) = own.cast::<ID3D12GraphicsCommandList7>().inspect_err(|why| {
        crate::host::end_on_gpu_failure(format_args!(
            "a host list lacks ID3D12GraphicsCommandList7, so it takes no enhanced barrier ({why})"
        ))
    }) else {
        return;
    };
    record_textures_v7(&enhanced, textures);
}

/// One D3D12 barrier group of `len` barriers at `first`.
fn group(
    kind: D3D12_BARRIER_TYPE,
    len: usize,
    first: D3D12_BARRIER_GROUP_0,
) -> D3D12_BARRIER_GROUP {
    D3D12_BARRIER_GROUP {
        Type: kind,
        NumBarriers: len as u32,
        Anonymous: first,
    }
}

/// Public crate-internal entry for `pegasus_coalesce` to emit `[globals, buffers, textures]`
/// in one `ID3D12GraphicsCommandList7::Barrier` call.
pub(crate) fn record_all_raw(
    into: &ID3D12GraphicsCommandList7,
    globals: &[GlobalBarrier],
    buffers: &[BufferBarrier],
    textures: &[TextureBarrier],
) {
    if !(globals.is_empty() && buffers.is_empty() && textures.is_empty()) {
        record_all(into, globals, buffers, textures);
    }
}

/// Public crate-internal entry for `pegasus_coalesce` to emit scoped buffer barriers.
pub(crate) fn record_buffers_raw(into: &ID3D12GraphicsCommandList7, buffers: &[BufferBarrier]) {
    if !buffers.is_empty() {
        record_all(into, &[], buffers, &[]);
    }
}

/// One `Barrier` call on `list` of globals `globals` and texture barriers
/// `textures` (not both none): one group per kind present, the global
/// group ahead of the texture group.
fn record(
    into: &ID3D12GraphicsCommandList7,
    globals: &[GlobalBarrier],
    textures: &[TextureBarrier],
) {
    record_all(into, globals, &[], textures);
}

fn record_all(
    into: &ID3D12GraphicsCommandList7,
    globals: &[GlobalBarrier],
    buffers: &[BufferBarrier],
    textures: &[TextureBarrier],
) {
    let global_group = (!globals.is_empty()).then(|| {
        let at = D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: globals.as_ptr().cast(),
        };
        group(D3D12_BARRIER_TYPE_GLOBAL, globals.len(), at)
    });
    let buffer_group = (!buffers.is_empty()).then(|| {
        let at = D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: buffers.as_ptr().cast(),
        };
        group(D3D12_BARRIER_TYPE_BUFFER, buffers.len(), at)
    });
    let texture_group = (!textures.is_empty()).then(|| {
        if named::is_following() {
            let list_id = into.as_raw() as usize;
            for barrier in textures {
                named::note("recorded", barrier, None, list_id);
            }
        }
        let at = D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: textures.as_ptr().cast(),
        };
        group(D3D12_BARRIER_TYPE_TEXTURE, textures.len(), at)
    });
    let mut call: [D3D12_BARRIER_GROUP; 3] = Default::default();
    let mut filled = 0;
    for made in [global_group, buffer_group, texture_group]
        .into_iter()
        .flatten()
    {
        call[filled] = made;
        filled += 1;
    }
    // SAFETY: the list is open; `GlobalBarrier`, `BufferBarrier` and `TextureBarrier`
    // match D3D12 layouts, outlive the call, and the caller holds every named resource.
    unsafe { into.Barrier(&call[..filled]) };
}

/// A wait of the layer's own inside a title list: what comes after it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnWait {
    /// Between the clamp's dispatch and the executions that read what it
    /// wrote (`crate::indirect`).
    AfterClamp,
    /// Before a copy on the card (`crate::list` `copy_owned`: copies of
    /// memory the GPU owns).
    AheadOfCopy,
    /// Between `copy_owned`'s two copies through a list buffer.
    BetweenCopies,
    /// Behind a copy on the card.
    BehindCopy,
    /// Ahead of the copies of the byte dump (`PEGASUS_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    AheadOfDump,
}

impl OwnWait {
    /// The global barrier of the wait, from what may have written what
    /// comes after to what comes after:
    /// - after the clamp, its compute writes to the fetch of arguments;
    /// - before a copy, everything earlier (copies and uploads recorded
    ///   elsewhere too) to the copy;
    /// - between the copies through a list buffer, the first one's read of
    ///   a range to the second one's write of it;
    /// - after a copy, its reads and writes to everything;
    /// - before the dump's copies, everything to the copies.
    ///
    /// D3D12 takes any access before only with any access after (the list
    /// fails to close otherwise), so such a wait names what follows by its
    /// sync alone.
    fn barrier(self) -> GlobalBarrier {
        let (stages, accesses) = match self {
            OwnWait::AfterClamp => (
                [sync::COMPUTE_SHADING, sync::EXECUTE_INDIRECT],
                [access::UNORDERED_ACCESS, access::INDIRECT_ARGUMENT],
            ),
            OwnWait::AheadOfCopy => ([sync::ALL, sync::COPY], [access::COMMON; 2]),
            OwnWait::BetweenCopies => (
                [sync::COPY, sync::COPY],
                [access::COPY_SOURCE, access::COPY_DEST],
            ),
            OwnWait::BehindCopy => (
                [sync::COPY, sync::ALL],
                [access::COPY_SOURCE | access::COPY_DEST, access::COMMON],
            ),
            #[cfg(feature = "diagnostics")]
            OwnWait::AheadOfDump => ([sync::ALL, sync::COPY], [access::COMMON; 2]),
        };
        GlobalBarrier::between(stages, accesses)
    }

    /// [`OwnWait::barrier`] as a direct or a hardware compute list states it.
    fn global_for(self, compute: bool) -> GlobalBarrier {
        if compute {
            self.barrier().for_compute()
        } else {
            self.barrier()
        }
    }
}

/// Wait `wait` of the layer's own, recorded into `list` as its global
/// barrier.
pub(crate) fn wait(list: &HostList, kind: OwnWait) {
    let barrier = kind.global_for(list.is_compute_type());
    list.barrier_recorded();
    list.mark_non_pure_barrier();
    #[cfg(feature = "diagnostics")]
    {
        diag::waited(list, kind, &barrier);
        crate::passes::by(kind.site());
    }
    if list.coalesce.push_enhanced_barrier(list, &[barrier], &[]) {
        return;
    }
    list.record_native_barriers(&[barrier], &[], &[]);
}

/// Stack-inline capacity for scoped copy buffer barriers (covers typical 1–8 buffer copies
/// with zero heap allocations; spills cleanly to `Vec` when larger).
const INLINE_SCOPED_BARRIERS: usize = 8;

#[inline]
fn merge_barrier_masks(
    prev_s: &mut [u32; 2],
    prev_a: &mut [u32; 2],
    stages: [u32; 2],
    accesses: [u32; 2],
) {
    prev_s[0] = if prev_s[0] == sync::ALL || stages[0] == sync::ALL {
        sync::ALL
    } else {
        prev_s[0] | stages[0]
    };
    prev_s[1] = if prev_s[1] == sync::ALL || stages[1] == sync::ALL {
        sync::ALL
    } else {
        prev_s[1] | stages[1]
    };
    prev_a[0] = if prev_a[0] == access::COMMON || accesses[0] == access::COMMON {
        access::COMMON
    } else {
        prev_a[0] | accesses[0]
    };
    prev_a[1] = if prev_a[1] == access::COMMON || accesses[1] == access::COMMON {
        access::COMMON
    } else {
        prev_a[1] | accesses[1]
    };
}

/// Deduplicates `(resource, stages, accesses)` entries into `out` in-place while merging masks
/// for duplicate raw pointers, then sanitizes each entry for `compute`. Returns the deduped count.
fn dedup_and_sanitize_inline<'a>(
    entries: &[(&'a ID3D12Resource, [u32; 2], [u32; 2])],
    out: &mut [(&'a ID3D12Resource, [u32; 2], [u32; 2])],
    compute: bool,
) -> usize {
    let mut len = 0usize;
    for &(res, stages, accesses) in entries {
        let raw = res.as_raw();
        if let Some(existing) = out[..len].iter_mut().find(|e| e.0.as_raw() == raw) {
            merge_barrier_masks(&mut existing.1, &mut existing.2, stages, accesses);
        } else {
            out[len] = (res, stages, accesses);
            len += 1;
        }
    }
    for entry in &mut out[..len] {
        let b = BufferBarrier::whole(entry.0, entry.1, entry.2, compute);
        entry.1 = [b.sync_before, b.sync_after];
        entry.2 = [b.access_before, b.access_after];
    }
    len
}

/// Emits scoped whole-buffer enhanced barriers (`D3D12_BARRIER_TYPE_BUFFER`) for one or
/// more exact host buffers, avoiding a GPU-wide global barrier stall across unrelated
/// render targets and textures. Deduplicates identical `ID3D12Resource` pointers with zero
/// heap allocations for `<= 8` buffers.
fn emit_scoped_buffers(
    list: &HostList,
    kind: OwnWait,
    entries: &[(&ID3D12Resource, [u32; 2], [u32; 2])],
) {
    if entries.is_empty() {
        return;
    }
    let compute = list.is_compute_type();
    list.barrier_recorded();
    list.mark_non_pure_barrier();
    #[cfg(feature = "diagnostics")]
    {
        let g = kind.global_for(compute);
        diag::waited(list, kind, &g);
        crate::passes::by(kind.site());
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = kind;

    if entries.len() <= INLINE_SCOPED_BARRIERS {
        let mut sanitized = [entries[0]; INLINE_SCOPED_BARRIERS];
        let dedup_len = dedup_and_sanitize_inline(entries, &mut sanitized, compute);
        let slice = &sanitized[..dedup_len];
        if list.coalesce.push_buffer_barriers(list, slice) {
            return;
        }
        let first = BufferBarrier::whole(slice[0].0, slice[0].1, slice[0].2, false);
        let mut raw_barriers = [first; INLINE_SCOPED_BARRIERS];
        for (dst, &(res, stages, accesses)) in
            raw_barriers[1..dedup_len].iter_mut().zip(&slice[1..])
        {
            *dst = BufferBarrier::whole(res, stages, accesses, false);
        }
        record_all(list.d3d_list_v7(), &[], &raw_barriers[..dedup_len], &[]);
        return;
    }

    // Spillover path for unusually wide (>8 buffer) copy barrier batches.
    let mut sanitized: Vec<(&ID3D12Resource, [u32; 2], [u32; 2])> =
        Vec::with_capacity(entries.len());
    for &(res, stages, accesses) in entries {
        let raw = res.as_raw();
        if let Some(existing) = sanitized.iter_mut().find(|e| e.0.as_raw() == raw) {
            merge_barrier_masks(&mut existing.1, &mut existing.2, stages, accesses);
        } else {
            sanitized.push((res, stages, accesses));
        }
    }
    for entry in &mut sanitized {
        let b = BufferBarrier::whole(entry.0, entry.1, entry.2, compute);
        entry.1 = [b.sync_before, b.sync_after];
        entry.2 = [b.access_before, b.access_after];
    }
    if list.coalesce.push_buffer_barriers(list, &sanitized) {
        return;
    }
    let raw_barriers: Vec<BufferBarrier> = sanitized
        .iter()
        .map(|&(res, stages, accesses)| BufferBarrier::whole(res, stages, accesses, false))
        .collect();
    record_all(list.d3d_list_v7(), &[], &raw_barriers, &[]);
}

/// All D3D12 pipeline stages capable of reading or writing plain host buffers —
/// intentionally excluding texture-only raster/ROP stages (`RENDER_TARGET`,
/// `DEPTH_STENCIL`, `RESOLVE`) so scoped buffer copies never force an unnecessary
/// full-3D ROP/depth pipeline drain (`SYNC_ALL`). Covers `[layer: host ray-tracing builds]`
/// (`RTAS_BUILD`, `RTAS_COPY`, and `RTAS_POSTBUILD` compaction/info writes) and is
/// automatically sanitized to compute-legal stages by [`BufferBarrier::whole`] on hardware
/// compute lists.
const BUFFER_COPY_SYNC_ALL_STAGES: u32 = sync::ALL_SHADING
    | sync::COPY
    | sync::CLEAR_UAV
    | sync::INDEX_INPUT
    | sync::EXECUTE_INDIRECT
    | sync::RTAS_BUILD
    | sync::RTAS_COPY
    | sync::RTAS_POSTBUILD;

/// All non-RTAS, non-stream-output plain host buffer accesses corresponding to
/// [`BUFFER_COPY_SYNC_ALL_STAGES`]. Using concrete access bits rather than
/// `ACCESS_COMMON` satisfies D3D12 Debug Layer `#1331` with `SYNC_CLEAR_UAV`
/// and avoids unnecessary all-write cache flushes. Note: `RTAS_READ` and
/// `RTAS_WRITE` are strictly forbidden by D3D12 `#1331` on plain buffers created
/// without `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE` — geometry,
/// instance, scratch, and postbuild buffers feeding `RTAS_BUILD`/`RTAS_COPY`/
/// `RTAS_POSTBUILD` legally use `SHADER_RESOURCE`, `UNORDERED_ACCESS`,
/// `CONSTANT_BUFFER`, `COPY_SOURCE`, and `COPY_DEST` (all included here).
const BUFFER_COPY_ALL_ACCESS: u32 = access::VERTEX_BUFFER
    | access::CONSTANT_BUFFER
    | access::INDEX_BUFFER
    | access::UNORDERED_ACCESS
    | access::SHADER_RESOURCE
    | access::INDIRECT_ARGUMENT
    | access::COPY_DEST
    | access::COPY_SOURCE;

/// D3D12 pipeline stages capable of overwriting a plain host buffer (used for
/// WAR-only post-copy protection on read-only `COPY_SOURCE` buffers so subsequent
/// shader/indirect/vertex reads never stall on a prior copy read, while subsequent
/// `RTAS_BUILD` scratch UAV writes, `RTAS_COPY` serialize/deserialize `COPY_DEST`
/// writes, and `RTAS_POSTBUILD` info UAV writes are strictly ordered after the copy).
const BUFFER_COPY_WRITE_STAGES: u32 = sync::ALL_SHADING
    | sync::COPY
    | sync::CLEAR_UAV
    | sync::RTAS_BUILD
    | sync::RTAS_COPY
    | sync::RTAS_POSTBUILD;

/// Returns whether `res` was created with `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`
/// (allowing `access::RTAS_READ | access::RTAS_WRITE` under D3D12 `#1331`).
#[allow(dead_code)]
#[inline]
fn is_rtas_flagged_buffer(res: &ID3D12Resource) -> bool {
    // SAFETY: live D3D12 buffer resource.
    let desc = unsafe { res.GetDesc() };
    desc.Flags.contains(
        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
    )
}

/// Computes legal `([sync_before, sync_after], [access_before, access_after])` for a
/// pre-copy (`before`) or post-copy (`after_dst` / `after_src`) scoped buffer barrier,
/// keeping plain buffers strictly `#1331`-compliant (no `RTAS_READ`/`RTAS_WRITE`) while
/// adding `RTAS_READ | RTAS_WRITE` only when `is_rtas` is true.
#[inline]
const fn buffer_copy_before_pair(is_rtas: bool) -> ([u32; 2], [u32; 2]) {
    let before_access = if is_rtas {
        BUFFER_COPY_ALL_ACCESS | access::RTAS_READ | access::RTAS_WRITE
    } else {
        BUFFER_COPY_ALL_ACCESS
    };
    (
        [BUFFER_COPY_SYNC_ALL_STAGES, sync::COPY],
        [before_access, access::COPY_SOURCE | access::COPY_DEST],
    )
}

#[inline]
const fn buffer_copy_after_dst_pair(is_rtas: bool) -> ([u32; 2], [u32; 2]) {
    let after_access = if is_rtas {
        BUFFER_COPY_ALL_ACCESS | access::RTAS_READ | access::RTAS_WRITE
    } else {
        BUFFER_COPY_ALL_ACCESS
    };
    (
        [sync::COPY, BUFFER_COPY_SYNC_ALL_STAGES],
        [access::COPY_DEST, after_access],
    )
}

#[inline]
const fn buffer_copy_after_src_pair(is_rtas: bool) -> ([u32; 2], [u32; 2]) {
    let after_access = if is_rtas {
        access::UNORDERED_ACCESS | access::COPY_DEST | access::RTAS_WRITE
    } else {
        access::UNORDERED_ACCESS | access::COPY_DEST
    };
    (
        [sync::COPY, BUFFER_COPY_WRITE_STAGES],
        [access::COPY_SOURCE, after_access],
    )
}

#[inline]
fn copy_buffers_before_with(
    list: &HostList,
    buffers: &[&ID3D12Resource],
    mut is_rtas_fn: impl FnMut(&ID3D12Resource) -> bool,
) {
    if buffers.is_empty() {
        return;
    }
    if buffers.len() <= INLINE_SCOPED_BARRIERS {
        let first_pair = buffer_copy_before_pair(is_rtas_fn(buffers[0]));
        let mut entries = [(buffers[0], first_pair.0, first_pair.1); INLINE_SCOPED_BARRIERS];
        for (idx, &res) in buffers.iter().enumerate().skip(1) {
            let (stages, accesses) = buffer_copy_before_pair(is_rtas_fn(res));
            entries[idx] = (res, stages, accesses);
        }
        emit_scoped_buffers(list, OwnWait::AheadOfCopy, &entries[..buffers.len()]);
        return;
    }
    let entries: Vec<(&ID3D12Resource, [u32; 2], [u32; 2])> = buffers
        .iter()
        .map(|&res| {
            let (stages, accesses) = buffer_copy_before_pair(is_rtas_fn(res));
            (res, stages, accesses)
        })
        .collect();
    emit_scoped_buffers(list, OwnWait::AheadOfCopy, &entries);
}

/// Scoped enhanced buffer barrier before a card-side copy touching provably plain
/// (non-`D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`) host buffers,
/// avoiding per-copy `ID3D12Resource::GetDesc()` COM virtual calls.
pub(crate) fn copy_plain_buffers_before(list: &HostList, buffers: &[&ID3D12Resource]) {
    copy_buffers_before_with(list, buffers, |_| false);
}

/// Scoped enhanced buffer barrier before a card-side copy touching `buffers` whose
/// RTAS resource flag is not statically known (queries `GetDesc()` per buffer).
#[allow(dead_code)]
pub(crate) fn copy_buffers_before(list: &HostList, buffers: &[&ID3D12Resource]) {
    copy_buffers_before_with(list, buffers, is_rtas_flagged_buffer);
}

/// Scoped enhanced buffer barrier between two card-side copies on the same `buffer`.
pub(crate) fn copy_buffer_between(list: &HostList, buffer: &ID3D12Resource) {
    emit_scoped_buffers(
        list,
        OwnWait::BetweenCopies,
        &[(
            buffer,
            [sync::COPY, sync::COPY],
            [access::COPY_SOURCE, access::COPY_DEST],
        )],
    );
}

#[inline]
fn copy_buffers_after_with(
    list: &HostList,
    dst_buffers: &[&ID3D12Resource],
    src_buffers: &[&ID3D12Resource],
    mut is_rtas_fn: impl FnMut(&ID3D12Resource) -> bool,
) {
    let total = dst_buffers.len() + src_buffers.len();
    if total == 0 {
        return;
    }
    if total <= INLINE_SCOPED_BARRIERS {
        let first = dst_buffers
            .first()
            .or_else(|| src_buffers.first())
            .copied()
            .unwrap();
        let placeholder = buffer_copy_after_dst_pair(false);
        let mut entries = [(first, placeholder.0, placeholder.1); INLINE_SCOPED_BARRIERS];
        let mut idx = 0usize;
        for &dst in dst_buffers {
            let (stages, accesses) = buffer_copy_after_dst_pair(is_rtas_fn(dst));
            entries[idx] = (dst, stages, accesses);
            idx += 1;
        }
        for &src in src_buffers {
            let (stages, accesses) = buffer_copy_after_src_pair(is_rtas_fn(src));
            entries[idx] = (src, stages, accesses);
            idx += 1;
        }
        emit_scoped_buffers(list, OwnWait::BehindCopy, &entries[..total]);
        return;
    }
    let mut entries = Vec::with_capacity(total);
    for &dst in dst_buffers {
        let (stages, accesses) = buffer_copy_after_dst_pair(is_rtas_fn(dst));
        entries.push((dst, stages, accesses));
    }
    for &src in src_buffers {
        let (stages, accesses) = buffer_copy_after_src_pair(is_rtas_fn(src));
        entries.push((src, stages, accesses));
    }
    emit_scoped_buffers(list, OwnWait::BehindCopy, &entries);
}

/// Scoped enhanced buffer barrier after a card-side copy touching provably plain
/// (non-`D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`) host buffers,
/// avoiding per-copy `ID3D12Resource::GetDesc()` COM virtual calls.
pub(crate) fn copy_plain_buffers_after(
    list: &HostList,
    dst_buffers: &[&ID3D12Resource],
    src_buffers: &[&ID3D12Resource],
) {
    copy_buffers_after_with(list, dst_buffers, src_buffers, |_| false);
}

/// Scoped enhanced buffer barrier after a card-side copy: synchronizes `dst_buffers`
/// (`COPY_DEST -> BUFFER_COPY_SYNC_ALL_STAGES`, ensuring shader SRV/UAV/indirect/
/// 4-byte counter reads and cross-queue RT snapshot promotions see the copy without
/// stalling ROP/Depth/Resolve stages) and `src_buffers` (strict WAR-only `COPY_SOURCE ->
/// UNORDERED_ACCESS | COPY_DEST` across shader, copy, clear-UAV, and RTAS write stages
/// so subsequent read-only consumers never stall).
#[allow(dead_code)]
pub(crate) fn copy_buffers_after(
    list: &HostList,
    dst_buffers: &[&ID3D12Resource],
    src_buffers: &[&ID3D12Resource],
) {
    copy_buffers_after_with(list, dst_buffers, src_buffers, is_rtas_flagged_buffer);
}

/// Global enhanced barrier inserted before Fast-path B scattered `ExecuteIndirect`
/// `CopyBufferRegion` gather so any prior shader/copy writes to the source indirect
/// argument buffers are visible to `SYNC_COPY / ACCESS_COPY_SOURCE`.
pub(crate) fn record_indirect_gather_pre(list: &HostList) {
    let raw = GlobalBarrier::between(
        [sync::ALL, sync::COPY],
        [
            access::UNORDERED_ACCESS | access::COPY_DEST,
            access::COPY_SOURCE,
        ],
    );
    let barrier = if list.is_compute_type() {
        raw.for_compute()
    } else {
        raw
    };
    list.barrier_recorded();
    list.mark_non_pure_barrier();
    if list.coalesce.push_enhanced_barrier(list, &[barrier], &[]) {
        return;
    }
    list.record_native_barriers(&[barrier], &[], &[]);
}

/// Global enhanced barrier inserted after Fast-path B `CopyBufferRegion` gather so the
/// compacted indirect argument slice is visible to `ExecuteIndirect`.
pub(crate) fn record_indirect_gather_post(list: &HostList) {
    let raw = GlobalBarrier::between(
        [sync::COPY, sync::EXECUTE_INDIRECT],
        [access::COPY_DEST, access::INDIRECT_ARGUMENT],
    );
    let barrier = if list.is_compute_type() {
        raw.for_compute()
    } else {
        raw
    };
    list.barrier_recorded();
    list.mark_non_pure_barrier();
    if list.coalesce.push_enhanced_barrier(list, &[barrier], &[]) {
        return;
    }
    list.record_native_barriers(&[barrier], &[], &[]);
}

/// The title's wait for all earlier work (pipeline sync 0x420) on `list`:
/// a full global barrier.
pub(crate) fn sync_wait(title_list: &HostList) {
    title_list.barrier_recorded();
    title_list.mark_non_pure_barrier();
    #[cfg(feature = "diagnostics")]
    crate::passes::by(tallies::SITE_PIPELINE_SYNC);
    let everything = if title_list.is_compute_type() {
        FULL.for_compute()
    } else {
        FULL
    };
    if title_list
        .coalesce
        .push_enhanced_barrier(title_list, &[everything], &[])
    {
        return;
    }
    title_list.record_native_barriers(&[everything], &[], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(title_list, tallies::SITE_PIPELINE_SYNC);
}

/// [`sync_wait`]'s barrier on `list`, a list of the layer's own (a
/// hardware compute one if `compute`). Fails only if the list has no
/// `ID3D12GraphicsCommandList7` (the host device's lists all have it,
/// `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(
    list: &ID3D12GraphicsCommandList,
    compute: bool,
) -> windows::core::Result<()> {
    let barrier = if compute { FULL.for_compute() } else { FULL };
    record(&list.cast()?, &[barrier], &[]);
    Ok(())
}

/// Emits periodic Frame Graph Phase 1 and Phase 3 telemetry lines when active.
pub(crate) fn report_framegraph_line(frame_count: f64) {
    if !pegasus_framegraph::framegraph_enabled() || frame_count <= 0.0 {
        return;
    }
    let s = pegasus_framegraph::snapshot_and_reset();
    let total_buf_entries = s.global_barriers_killed + s.global_barriers_kept;
    if total_buf_entries > 0 || s.scoped_buf_barriers > 0 {
        let killed_pct = if total_buf_entries > 0 {
            (s.global_barriers_killed as f64 * 100.0) / total_buf_entries as f64
        } else {
            0.0
        };
        tracing::info!(
            "framegraph: phase1: scoped={:.1}/f, globals_killed={:.1}/f ({:.1}%), globals_kept={:.1}/f, coalesced={:.1}/f [shadow={:.1} heapfeed={:.1} pieces={:.1} miss={:.1}]",
            s.scoped_buf_barriers as f64 / frame_count,
            s.global_barriers_killed as f64 / frame_count,
            killed_pct,
            s.global_barriers_kept as f64 / frame_count,
            s.buf_barriers_coalesced as f64 / frame_count,
            s.buf_resolve_shadow as f64 / frame_count,
            s.buf_resolve_heapfeed as f64 / frame_count,
            s.buf_resolve_pieces as f64 / frame_count,
            s.buf_resolve_miss as f64 / frame_count,
        );
    }
    if s.dag_nodes_compiled > 0
        || s.dag_waves_packed > 0
        || s.dag_barriers_pruned > 0
        || s.dag_compute_nodes_tracked > 0
        || s.dag_buffer_globals_pruned > 0
        || s.parallel_replay_batches > 0
        || s.async_waves_offloaded > 0
    {
        tracing::info!(
            "framegraph: phase3: dag_nodes={:.1}/f, dag_waves={:.1}/f, barriers_pruned={:.1}/f, opaque_fences={:.1}/f, tracked_cs={:.1}/f, buf_globals_pruned={:.1}/f, parallel_batches={:.1}/f, parallel_lists={:.1}/f, async_waves={:.1}/f",
            s.dag_nodes_compiled as f64 / frame_count,
            s.dag_waves_packed as f64 / frame_count,
            s.dag_barriers_pruned as f64 / frame_count,
            s.dag_opaque_fences as f64 / frame_count,
            s.dag_compute_nodes_tracked as f64 / frame_count,
            s.dag_buffer_globals_pruned as f64 / frame_count,
            s.parallel_replay_batches as f64 / frame_count,
            s.parallel_replay_lists as f64 / frame_count,
            s.async_waves_offloaded as f64 / frame_count,
        );
    }
    let pruned_globals = PRUNED_REDUNDANT_GLOBALS.swap(0, Ordering::Relaxed);
    let pruned_noop_res = PRUNED_NOOP_RESOURCE_BARRIERS.swap(0, Ordering::Relaxed);
    let merged_calls = MERGED_ZERO_WORK_BARRIER_CALLS.swap(0, Ordering::Relaxed);
    if pruned_globals > 0 || pruned_noop_res > 0 || merged_calls > 0 {
        tracing::info!(
            "barriers: pass26A zero-work pruned: globals={:.1}/f, noop_resource={:.1}/f, merged_calls={:.1}/f",
            pruned_globals as f64 / frame_count,
            pruned_noop_res as f64 / frame_count,
            merged_calls as f64 / frame_count,
        );
    }
    crate::draw::report_space2_raw_srv_line(frame_count);
    crate::omnissiah_rt_plugins::report_periodic_line(frame_count);
}

#[cfg(test)]
pub(crate) fn test_global_barrier(stages: [u32; 2], accesses: [u32; 2]) -> GlobalBarrier {
    GlobalBarrier::between(stages, accesses)
}

#[cfg(test)]
pub(crate) fn test_texture_barrier(
    resource: *mut std::ffi::c_void,
    range: [u32; 6],
) -> TextureBarrier {
    TextureBarrier {
        sync_before: sync::ALL,
        sync_after: sync::ALL,
        access_before: access::COMMON,
        access_after: access::COMMON,
        layout_before: layout::COMMON,
        layout_after: layout::COMMON,
        texture: resource,
        range,
        flags: 0,
    }
}

#[cfg(test)]
mod pins;

#[cfg(test)]
mod cases;

#[cfg(test)]
#[test]
fn merge_barrier_masks_unions_specific_bits_and_preserves_all_or_common() {
    let mut s = [sync::COPY, sync::COMPUTE_SHADING];
    let mut a = [access::COPY_DEST, access::SHADER_RESOURCE];
    merge_barrier_masks(
        &mut s,
        &mut a,
        [sync::ALL_SHADING, sync::DRAW],
        [access::UNORDERED_ACCESS, access::CONSTANT_BUFFER],
    );
    assert_eq!(
        s,
        [
            sync::COPY | sync::ALL_SHADING,
            sync::COMPUTE_SHADING | sync::DRAW
        ]
    );
    assert_eq!(
        a,
        [
            access::COPY_DEST | access::UNORDERED_ACCESS,
            access::SHADER_RESOURCE | access::CONSTANT_BUFFER,
        ]
    );

    merge_barrier_masks(
        &mut s,
        &mut a,
        [sync::ALL, sync::COPY],
        [access::COPY_SOURCE, access::COMMON],
    );
    assert_eq!(s[0], sync::ALL);
    assert_eq!(a[1], access::COMMON);
}

#[cfg(test)]
mod pass22c_tests {
    use super::*;

    #[test]
    fn zero_work_consecutive_globals_union_cleanly_and_uphold_d3d12_rules() {
        // 1. Disjoint/overlapping sync + compatible accesses merge into ONE unioned barrier.
        let g1 = GlobalBarrier::from_parts(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        let g2 = GlobalBarrier::from_parts(
            [sync::COPY, sync::EXECUTE_INDIRECT | sync::COMPUTE_SHADING],
            [access::COPY_DEST, access::INDIRECT_ARGUMENT],
        );
        let u = g1
            .try_union_zero_work(g2)
            .expect("compatible zero-work globals must union");
        assert_eq!(
            u,
            GlobalBarrier::from_parts(
                [
                    sync::COMPUTE_SHADING | sync::COPY,
                    sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT,
                ],
                [
                    access::UNORDERED_ACCESS | access::COPY_DEST,
                    access::SHADER_RESOURCE | access::INDIRECT_ARGUMENT,
                ],
            )
        );
        assert!(u.d3d12_takes());

        // 2. SYNC_ALL exclusivity (#1328): ALL | X collapses strictly to ALL, never ALL | X.
        let with_all = GlobalBarrier::from_parts(
            [sync::ALL, sync::COPY],
            [access::UNORDERED_ACCESS, access::COPY_SOURCE],
        );
        let u_all = with_all
            .try_union_zero_work(g1)
            .expect("ALL sync must collapse cleanly");
        assert_eq!(u_all.sync_before, sync::ALL);
        assert_eq!(u_all.sync_after, sync::COPY | sync::COMPUTE_SHADING);

        // 3. FULL subsumes any ordinary barrier regardless of order.
        assert!(FULL.strictly_subsumes(g1));
        assert_eq!(FULL.try_union_zero_work(g1), Some(FULL));
        assert_eq!(g1.try_union_zero_work(FULL), Some(FULL));

        // 4. Composite sync subsumption (ALL_SHADING covers COMPUTE_SHADING, DRAW covers PIXEL).
        let all_sh = GlobalBarrier::from_parts(
            [sync::ALL_SHADING, sync::ALL_SHADING],
            [
                access::UNORDERED_ACCESS,
                access::SHADER_RESOURCE | access::UNORDERED_ACCESS,
            ],
        );
        assert!(all_sh.strictly_subsumes(g1));
        assert!(!g1.strictly_subsumes(all_sh));

        // 5. D3D12 #1331 refusal: (COMMON before, non-COMMON after) and incompatible texture
        //    layout accesses (DEPTH_WRITE + SHADER_RESOURCE) MUST NOT merge!
        let common_both =
            GlobalBarrier::from_parts([sync::ALL, sync::COPY], [access::COMMON, access::COMMON]);
        let depth_w = GlobalBarrier::from_parts(
            [sync::DEPTH_STENCIL, sync::DEPTH_STENCIL],
            [access::DEPTH_WRITE, access::DEPTH_WRITE],
        );
        // Joining COMMON before with non-COMMON after -> COMMON before + non-COMMON after -> illegal!
        // Note: common_both has COMMON on BOTH sides so join produces (COMMON, COMMON) which IS legal.
        let u_common = common_both.try_union_zero_work(g1).unwrap();
        assert_eq!(u_common.access_before, access::COMMON);
        assert_eq!(u_common.access_after, access::COMMON);
        assert!(u_common.d3d12_takes());

        // Incompatible texture accesses: DEPTH_WRITE + SHADER_RESOURCE cannot share one layout (#1331).
        assert!(
            depth_w.try_union_zero_work(g1).is_none(),
            "DEPTH_WRITE + SHADER_RESOURCE must fail #1331 and stay separate"
        );

        // 6. Special barriers (NONE, SPLIT, NO_ACCESS) are NEVER merged or dropped.
        let none_b = GlobalBarrier::from_parts(
            [sync::NONE, sync::COMPUTE_SHADING],
            [access::NO_ACCESS, access::SHADER_RESOURCE],
        );
        let split_b = GlobalBarrier::from_parts(
            [sync::SPLIT, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        assert!(!none_b.is_eligible_for_zero_work_merge());
        assert!(!split_b.is_eligible_for_zero_work_merge());
        assert!(!FULL.strictly_subsumes(none_b));
        assert!(!FULL.strictly_subsumes(split_b));
        assert!(FULL.try_union_zero_work(none_b).is_none());
        assert!(FULL.try_union_zero_work(split_b).is_none());
    }

    #[test]
    fn coalescer_merges_zero_work_barriers_and_resets_immediately_on_every_gpu_op() {
        let g_uav_srv = GlobalBarrier::from_parts(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        let g_uav_ind = GlobalBarrier::from_parts(
            [sync::COMPUTE_SHADING, sync::EXECUTE_INDIRECT],
            [access::UNORDERED_ACCESS, access::INDIRECT_ARGUMENT],
        );
        let g_uav_uav = GlobalBarrier::from_parts(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::UNORDERED_ACCESS],
        );

        // Consecutive zero-work barriers union into ONE single emitted barrier before Draw.
        let mut c = ZeroWorkGlobalCoalescer::new();
        let mut emitted: Vec<Vec<GlobalBarrier>> = Vec::new();
        let p1 = c.push_globals(&[g_uav_srv], |gs| emitted.push(gs.to_vec()));
        let p2 = c.push_globals(&[g_uav_ind], |gs| emitted.push(gs.to_vec()));
        let p3 = c.push_globals(&[g_uav_srv], |gs| emitted.push(gs.to_vec()));
        assert_eq!(p1, 0);
        assert_eq!(p2, 1);
        assert_eq!(p3, 1);
        assert!(
            emitted.is_empty(),
            "zero-work pure globals defer until work or flush"
        );

        // GPU work #1 flushes the ONE unioned barrier and resets subsumption immediately.
        c.on_gpu_work(|gs| emitted.push(gs.to_vec()));
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].len(), 1);
        assert_eq!(
            emitted[0][0],
            GlobalBarrier::from_parts(
                [
                    sync::COMPUTE_SHADING,
                    sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT
                ],
                [
                    access::UNORDERED_ACCESS,
                    access::SHADER_RESOURCE | access::INDIRECT_ARGUMENT
                ],
            )
        );

        // Verify EVERY intervening GPU operation class resets the tracker so real RAW/WAW/WAR
        // barriers between GPU ops are NEVER dropped!
        let gpu_ops = [
            "DrawInstanced",
            "DrawIndexedInstanced",
            "Dispatch",
            "DispatchMesh",
            "ExecuteIndirect",
            "CopyBufferRegion",
            "CopyResource",
            "BuildRaytracingAccelerationStructure",
            "ClearRenderTargetView",
            "ClearDepthStencilView",
            "ResolveSubresource",
            "DiscardTexture",
        ];
        for op_name in gpu_ops {
            let mut local = ZeroWorkGlobalCoalescer::new();
            let mut calls: Vec<Vec<GlobalBarrier>> = Vec::new();
            // Emit first FULL barrier (e.g. flushed before timestamp or mixed barrier).
            local.push_globals(&[FULL], |gs| calls.push(gs.to_vec()));
            local.flush_pending(|gs| calls.push(gs.to_vec()));
            assert_eq!(calls.len(), 1, "{op_name}: initial barrier emitted");

            // With ZERO intervening work, subsumed barrier IS elided.
            let pruned = local.push_globals(&[g_uav_uav], |gs| calls.push(gs.to_vec()));
            assert_eq!(pruned, 1, "{op_name}: zero-work subset must be pruned");
            local.flush_pending(|gs| calls.push(gs.to_vec()));
            assert_eq!(calls.len(), 1, "{op_name}: no second call without work");

            // Intervening GPU op executes -> tracker MUST reset immediately!
            if op_name == "DiscardTexture" {
                local.flush_with_combined(&[], true, |_| {});
            } else {
                local.on_gpu_work(|gs| calls.push(gs.to_vec()));
            }

            // Now the EXACT same UAV barrier AFTER the GPU op MUST be preserved!
            let pruned_after = local.push_globals(&[g_uav_uav], |gs| calls.push(gs.to_vec()));
            assert_eq!(
                pruned_after, 0,
                "{op_name}: RAW/WAW/WAR barrier after GPU op must NEVER be pruned"
            );
            local.flush_pending(|gs| calls.push(gs.to_vec()));
            assert_eq!(
                calls.len(),
                2,
                "{op_name}: trailing barrier after GPU op must emit before Close"
            );
            assert_eq!(calls[1], vec![g_uav_uav]);
        }
    }

    #[test]
    fn noop_and_duplicate_same_state_resource_barriers_are_pruned_while_real_barriers_survive() {
        let tex_a = 0x1000usize as *mut std::ffi::c_void;
        let tex_b = 0x2000usize as *mut std::ffi::c_void;

        // 1. Strict no-op texture barrier (NONE -> NONE, same layout, flags=0) is pruned.
        let noop_tex = TextureBarrier {
            sync_before: sync::NONE,
            sync_after: sync::NONE,
            access_before: access::NO_ACCESS,
            access_after: access::NO_ACCESS,
            layout_before: layout::COMMON,
            layout_after: layout::COMMON,
            texture: tex_a,
            range: WHOLE,
            flags: 0,
        };
        assert!(noop_tex.is_strict_noop());

        // 2. Real layout transition with SYNC_NONE is NOT a no-op and MUST survive!
        let real_transition = TextureBarrier {
            layout_before: layout::UNDEFINED,
            layout_after: layout::COMMON,
            ..noop_tex
        };
        assert!(!real_transition.is_strict_noop());

        // 3. Discard flag with same layout is NOT a no-op and MUST survive (even if repeated)!
        let discard_tex = TextureBarrier {
            flags: 1,
            ..noop_tex
        };
        assert!(!discard_tex.is_strict_noop());
        assert!(discard_tex.has_discard());
        assert!(!discard_tex.same_state_duplicate(&discard_tex));

        // 4. Real same-layout UAV barrier survives once; exact zero-work duplicate is pruned.
        let uav_tex = TextureBarrier {
            sync_before: sync::COMPUTE_SHADING,
            sync_after: sync::COMPUTE_SHADING,
            access_before: access::UNORDERED_ACCESS,
            access_after: access::UNORDERED_ACCESS,
            layout_before: layout::UNORDERED_ACCESS,
            layout_after: layout::UNORDERED_ACCESS,
            texture: tex_b,
            range: WHOLE,
            flags: 0,
        };
        assert!(!uav_tex.is_strict_noop());
        assert!(uav_tex.same_state_duplicate(&uav_tex));

        let mut tex_list = vec![noop_tex, real_transition, uav_tex, uav_tex, discard_tex];
        let dropped = prune_redundant_textures(&mut tex_list);
        assert_eq!(
            dropped, 2,
            "must drop 1 strict noop + 1 exact same-state duplicate"
        );
        assert_eq!(tex_list.len(), 3);
        assert_eq!(tex_list[0].layout_before, layout::UNDEFINED);
        assert_eq!(tex_list[1].texture, tex_b);
        assert_eq!(tex_list[2].flags, 1);

        // 5. Strict no-op buffer barrier (NONE -> NONE) and exact duplicate buffer barriers are pruned.
        let buf_noop = BufferBarrier {
            sync_before: sync::NONE,
            sync_after: sync::NONE,
            access_before: access::NO_ACCESS,
            access_after: access::NO_ACCESS,
            resource: tex_a,
            offset: 0,
            size: u64::MAX,
        };
        let buf_real = BufferBarrier {
            sync_before: sync::COMPUTE_SHADING,
            sync_after: sync::COMPUTE_SHADING,
            access_before: access::UNORDERED_ACCESS,
            access_after: access::SHADER_RESOURCE,
            resource: tex_b,
            offset: 0,
            size: u64::MAX,
        };
        assert!(buf_noop.is_strict_noop());
        assert!(!buf_real.is_strict_noop());
        let mut buf_list = vec![buf_noop, buf_real, buf_real];
        let dropped_b = prune_redundant_buffers(&mut buf_list);
        assert_eq!(dropped_b, 2);
        assert_eq!(buf_list.len(), 1);
        assert_eq!(buf_list[0].resource_ptr(), tex_b as usize);
    }

    #[test]
    fn title_translation_prune_zero_work_barriers_unions_different_sync_globals() {
        let g1 = GlobalBarrier::between(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        let g2 = GlobalBarrier::between(
            [sync::COPY, sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT],
            [access::COPY_DEST, access::INDIRECT_ARGUMENT],
        );
        let mut call = title::Translation {
            globals: vec![g1, g2],
            ..Default::default()
        };
        call.coalesce();
        assert_eq!(
            call.globals.len(),
            2,
            "legacy coalesce keeps different syncs separate"
        );
        call.prune_zero_work_barriers();
        assert_eq!(
            call.globals.len(),
            1,
            "Pass 22C unions compatible zero-work globals"
        );
        assert_eq!(
            call.globals[0],
            GlobalBarrier::between(
                [
                    sync::COMPUTE_SHADING | sync::COPY,
                    sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT,
                ],
                [
                    access::UNORDERED_ACCESS | access::COPY_DEST,
                    access::SHADER_RESOURCE | access::INDIRECT_ARGUMENT,
                ],
            )
        );
    }

    #[test]
    fn zero_work_barrier_batcher_coalesces_disjoint_textures_and_preserves_aliasing_and_1334() {
        let tex_a = 0x1000usize as *mut std::ffi::c_void;
        let tex_b = 0x2000usize as *mut std::ffi::c_void;
        let tex_c = 0x3000usize as *mut std::ffi::c_void;
        let buf_a = 0x4000usize as *mut std::ffi::c_void;
        let buf_b = 0x5000usize as *mut std::ffi::c_void;

        let make_tex = |ptr, l0, l1, a0, a1, flags| TextureBarrier {
            sync_before: sync::ALL_SHADING,
            sync_after: sync::ALL_SHADING,
            access_before: a0,
            access_after: a1,
            layout_before: l0,
            layout_after: l1,
            texture: ptr,
            range: WHOLE,
            flags,
        };
        let t_a1 = make_tex(
            tex_a,
            layout::RENDER_TARGET,
            layout::GENERIC_READ,
            access::RENDER_TARGET,
            access::SHADER_RESOURCE,
            0,
        );
        let t_b1 = make_tex(
            tex_b,
            layout::UNORDERED_ACCESS,
            layout::GENERIC_READ,
            access::UNORDERED_ACCESS,
            access::SHADER_RESOURCE,
            0,
        );
        let t_c_rar_noop = make_tex(
            tex_c,
            layout::GENERIC_READ,
            layout::GENERIC_READ,
            access::SHADER_RESOURCE | access::COPY_SOURCE,
            access::SHADER_RESOURCE,
            0,
        );
        let g_uav_srv = GlobalBarrier::from_parts(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        let g_rar_noop = GlobalBarrier::from_parts(
            [sync::ALL_SHADING, sync::COMPUTE_SHADING],
            [
                access::SHADER_RESOURCE | access::CONSTANT_BUFFER,
                access::SHADER_RESOURCE,
            ],
        );
        let b_a1 = BufferBarrier {
            sync_before: sync::COMPUTE_SHADING,
            sync_after: sync::COMPUTE_SHADING,
            access_before: access::UNORDERED_ACCESS,
            access_after: access::SHADER_RESOURCE,
            resource: buf_a,
            offset: 0,
            size: u64::MAX,
        };
        let b_a2 = BufferBarrier {
            sync_before: sync::COPY,
            sync_after: sync::EXECUTE_INDIRECT,
            access_before: access::COPY_DEST,
            access_after: access::INDIRECT_ARGUMENT,
            resource: buf_a,
            offset: 0,
            size: u64::MAX,
        };
        let b_rar = BufferBarrier {
            sync_before: sync::ALL_SHADING | sync::COPY,
            sync_after: sync::COPY,
            access_before: access::SHADER_RESOURCE | access::COPY_SOURCE,
            access_after: access::COPY_SOURCE,
            resource: buf_b,
            offset: 0,
            size: u64::MAX,
        };

        // 1. Consecutive zero-work calls touching disjoint textures, same-resource mergeable
        //    buffers, pure-RAR no-ops, and compatible globals fuse into ONE single Barrier() call!
        let mut batcher = ZeroWorkBarrierBatcher::new();
        let mut emitted: Vec<(usize, usize, usize)> = Vec::new();
        let (pg1, pr1) =
            batcher.push_all(&[g_rar_noop], &[b_a1, b_rar], &[t_a1], false, |g, b, t| {
                emitted.push((g.len(), b.len(), t.len()));
            });
        assert_eq!(pg1, 1, "pure-RAR global must be pruned");
        assert_eq!(pr1, 1, "pure-RAR buffer must be pruned");
        let (pg2, pr2) = batcher.push_all(
            &[g_uav_srv],
            &[b_a2],
            &[t_b1, t_c_rar_noop],
            false,
            |g, b, t| {
                emitted.push((g.len(), b.len(), t.len()));
            },
        );
        assert_eq!(pg2, 0);
        assert_eq!(
            pr2, 2,
            "merged same-resource buffer + pure-RAR texture must be pruned"
        );
        assert!(
            emitted.is_empty(),
            "zero-work disjoint calls must defer until work or conflict"
        );
        batcher.on_gpu_work(|g, b, t| emitted.push((g.len(), b.len(), t.len())));
        assert_eq!(
            emitted,
            vec![(1, 1, 2)],
            "two zero-work calls must collapse into ONE single Barrier(1 global, 1 merged buf, 2 tex)"
        );

        // 2. Same-texture layout chain (tex_a: RT->READ then READ->UAV) MUST split strictly
        //    into TWO ordered Barrier() calls to uphold D3D12 #1334!
        let t_a2 = make_tex(
            tex_a,
            layout::GENERIC_READ,
            layout::UNORDERED_ACCESS,
            access::SHADER_RESOURCE,
            access::UNORDERED_ACCESS,
            0,
        );
        emitted.clear();
        batcher.push_all(&[], &[], &[t_a1], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        batcher.push_all(&[], &[], &[t_a2], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        assert_eq!(
            emitted,
            vec![(0, 0, 1)],
            "same-texture chain must flush first call"
        );
        batcher.flush_pending(|g, b, t| emitted.push((g.len(), b.len(), t.len())));
        assert_eq!(emitted, vec![(0, 0, 1), (0, 0, 1)]);

        // 3. Placed-resource aliasing release (tex_a -> UNDEFINED) followed by acquire on a
        //    DIFFERENT pointer (tex_b: UNDEFINED -> RT) MUST NEVER merge into one Barrier()!
        let t_rel = make_tex(
            tex_a,
            layout::RENDER_TARGET,
            layout::UNDEFINED,
            access::RENDER_TARGET,
            access::NO_ACCESS,
            0,
        );
        let t_acq = make_tex(
            tex_b,
            layout::UNDEFINED,
            layout::RENDER_TARGET,
            access::NO_ACCESS,
            access::RENDER_TARGET,
            0,
        );
        emitted.clear();
        batcher.push_all(&[], &[], &[t_rel], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        batcher.push_all(&[], &[], &[t_acq], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        assert_eq!(
            emitted,
            vec![(0, 0, 1), (0, 0, 1)],
            "aliasing release->acquire across distinct pointers must flush strictly between them and immediately after acquire"
        );
        batcher.flush_pending(|g, b, t| emitted.push((g.len(), b.len(), t.len())));
        assert_eq!(emitted, vec![(0, 0, 1), (0, 0, 1)]);

        // 3b. Pending global barrier (e.g., draining an aliased placed buffer) followed by an
        //     aliasing texture acquire (UNDEFINED -> RT) MUST NOT merge into one Barrier(),
        //     and the aliasing acquire itself flushes + resets global subsumption!
        batcher.clear();
        emitted.clear();
        batcher.push_all(&[g_uav_srv], &[], &[], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        batcher.push_all(&[], &[], &[t_acq], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        assert_eq!(
            emitted,
            vec![(1, 0, 0), (0, 0, 1)],
            "pending global must flush strictly before aliasing texture acquire, and acquire flushes immediately"
        );

        // 3c. Pending aliasing texture release followed by a global barrier MUST flush first!
        emitted.clear();
        batcher.push_all(&[], &[], &[t_rel], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        batcher.push_all(&[g_uav_srv], &[], &[], false, |g, b, t| {
            emitted.push((g.len(), b.len(), t.len()));
        });
        assert_eq!(
            emitted,
            vec![(0, 0, 1)],
            "pending aliasing texture release must flush strictly before incoming global"
        );
        batcher.flush_pending(|g, b, t| emitted.push((g.len(), b.len(), t.len())));
        assert_eq!(emitted, vec![(0, 0, 1), (1, 0, 0)]);

        // 4. Scoped copy buffer masks pass D3D12 buffer validation on BOTH direct and compute
        //    queues while excluding texture-only ROP/Depth/Resolve stages.
        let before_desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
            BUFFER_COPY_SYNC_ALL_STAGES,
            sync::COPY,
            BUFFER_COPY_ALL_ACCESS,
            access::COPY_SOURCE | access::COPY_DEST,
        );
        let dst_after_desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
            sync::COPY,
            BUFFER_COPY_SYNC_ALL_STAGES,
            access::COPY_DEST,
            BUFFER_COPY_ALL_ACCESS,
        );
        let src_after_desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
            sync::COPY,
            BUFFER_COPY_WRITE_STAGES,
            access::COPY_SOURCE,
            access::UNORDERED_ACCESS | access::COPY_DEST,
        );
        for desc in [before_desc, dst_after_desc, src_after_desc] {
            assert!(pegasus_framegraph::hazard::is_valid_buffer_barrier(
                desc, false, false
            ));
            let cmp = GlobalBarrier::from_parts(
                [desc.sync_before, desc.sync_after],
                [desc.access_before, desc.access_after],
            )
            .for_compute();
            let cmp_desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                cmp.sync_before,
                cmp.sync_after,
                cmp.access_before,
                cmp.access_after,
            );
            assert!(pegasus_framegraph::hazard::is_valid_buffer_barrier(
                cmp_desc, true, false
            ));
        }
        assert_eq!(
            BUFFER_COPY_SYNC_ALL_STAGES
                & (sync::RENDER_TARGET | sync::DEPTH_STENCIL | sync::RESOLVE),
            0
        );
        // RTAS build/copy/postbuild stages must be covered for both full-access and WAR write paths.
        assert_ne!(BUFFER_COPY_SYNC_ALL_STAGES & sync::RTAS_BUILD, 0);
        assert_ne!(BUFFER_COPY_SYNC_ALL_STAGES & sync::RTAS_COPY, 0);
        assert_ne!(BUFFER_COPY_SYNC_ALL_STAGES & sync::RTAS_POSTBUILD, 0);
        assert_ne!(BUFFER_COPY_WRITE_STAGES & sync::RTAS_BUILD, 0);
        assert_ne!(BUFFER_COPY_WRITE_STAGES & sync::RTAS_COPY, 0);
        assert_ne!(BUFFER_COPY_WRITE_STAGES & sync::RTAS_POSTBUILD, 0);
        // Plain buffers must NEVER carry RTAS_READ/RTAS_WRITE (D3D12 #1331), while RTAS-flagged
        // buffers legally receive RTAS_READ/RTAS_WRITE on both DIRECT and COMPUTE queues.
        assert_eq!(
            BUFFER_COPY_ALL_ACCESS & (access::RTAS_READ | access::RTAS_WRITE),
            0
        );
        for is_rtas in [false, true] {
            for (stages, accesses) in [
                buffer_copy_before_pair(is_rtas),
                buffer_copy_after_dst_pair(is_rtas),
                buffer_copy_after_src_pair(is_rtas),
            ] {
                let desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                    stages[0],
                    stages[1],
                    accesses[0],
                    accesses[1],
                );
                assert!(
                    pegasus_framegraph::hazard::is_valid_buffer_barrier(desc, false, is_rtas),
                    "DIRECT barrier legality failed (is_rtas={is_rtas}): {desc:?}"
                );
                if !is_rtas {
                    assert_eq!(
                        (accesses[0] | accesses[1]) & (access::RTAS_READ | access::RTAS_WRITE),
                        0
                    );
                } else {
                    assert_ne!(
                        (accesses[0] | accesses[1]) & (access::RTAS_READ | access::RTAS_WRITE),
                        0
                    );
                }
                let cmp = GlobalBarrier::from_parts(stages, accesses).for_compute();
                let cmp_desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                    cmp.sync_before,
                    cmp.sync_after,
                    cmp.access_before,
                    cmp.access_after,
                );
                assert!(
                    pegasus_framegraph::hazard::is_valid_buffer_barrier(cmp_desc, true, is_rtas),
                    "COMPUTE barrier legality failed (is_rtas={is_rtas}): {cmp_desc:?}"
                );
            }
        }
    }

    #[test]
    fn title_translation_prunes_pure_rar_globals_buffers_and_same_layout_textures_safely() {
        let res_a = crate::host::fake_resource::stand_in(0x10_0000);
        let res_b = crate::host::fake_resource::stand_in(0x20_0000);
        let res_c = crate::host::fake_resource::stand_in(0x25_0000);
        let tex_a = 0x30_0000usize as *mut std::ffi::c_void;
        let tex_b = 0x40_0000usize as *mut std::ffi::c_void;
        let tex_c = 0x50_0000usize as *mut std::ffi::c_void;

        // Same-domain, covered-stage RAR barriers are provably zero-effect and pruned.
        let g_rar_same = GlobalBarrier::between(
            [sync::ALL_SHADING, sync::COMPUTE_SHADING],
            [
                access::SHADER_RESOURCE | access::CONSTANT_BUFFER,
                access::SHADER_RESOURCE,
            ],
        );
        // Cross-cache / cross-stage RAR (SRV -> COPY_SOURCE, ALL_SHADING -> COPY) MUST survive!
        let g_rar_cross = GlobalBarrier::between(
            [sync::ALL_SHADING, sync::COPY],
            [access::SHADER_RESOURCE, access::COPY_SOURCE],
        );
        let g_raw = GlobalBarrier::between(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        let b_rar_same = BufferBarrier::whole(
            &res_a,
            [sync::ALL_SHADING, sync::COMPUTE_SHADING],
            [access::SHADER_RESOURCE, access::SHADER_RESOURCE],
            false,
        );
        // Cross-cache RAR (CBV -> SRV) MUST survive!
        let b_rar_cross = BufferBarrier::whole(
            &res_c,
            [sync::ALL_SHADING, sync::COMPUTE_SHADING],
            [access::CONSTANT_BUFFER, access::SHADER_RESOURCE],
            false,
        );
        let b_war = BufferBarrier::whole(
            &res_b,
            [sync::ALL_SHADING, sync::COPY],
            [access::SHADER_RESOURCE, access::COPY_DEST],
            false,
        );
        let t_rar_same = TextureBarrier {
            sync_before: sync::ALL_SHADING | sync::COPY,
            sync_after: sync::PIXEL_SHADING | sync::COPY,
            access_before: access::SHADER_RESOURCE | access::COPY_SOURCE,
            access_after: access::SHADER_RESOURCE | access::COPY_SOURCE,
            layout_before: layout::GENERIC_READ,
            layout_after: layout::GENERIC_READ,
            texture: tex_a,
            range: WHOLE,
            flags: 0,
        };
        // Cross-stage RAR (PIXEL_SHADING -> COMPUTE_SHADING) MUST survive!
        let t_rar_cross_stage = TextureBarrier {
            sync_before: sync::PIXEL_SHADING | sync::COPY,
            sync_after: sync::COMPUTE_SHADING | sync::COPY,
            access_before: access::SHADER_RESOURCE | access::COPY_SOURCE,
            access_after: access::SHADER_RESOURCE | access::COPY_SOURCE,
            layout_before: layout::GENERIC_READ,
            layout_after: layout::GENERIC_READ,
            texture: tex_c,
            range: WHOLE,
            flags: 0,
        };
        let t_rar_transition = TextureBarrier {
            layout_before: layout::SHADER_RESOURCE,
            layout_after: layout::COPY_SOURCE,
            texture: tex_b,
            ..t_rar_same
        };

        let mut call = title::Translation {
            globals: vec![g_rar_same, g_rar_cross, g_raw],
            buffers: vec![b_rar_same, b_rar_cross, b_war],
            buffer_hosts: vec![res_a.clone(), res_c.clone(), res_b.clone()],
            textures: vec![t_rar_same, t_rar_cross_stage, t_rar_transition],
            tells: vec![(0, false), (1, false), (2, true)],
            ..Default::default()
        };
        call.prune_zero_work_barriers();
        assert_eq!(
            call.globals.len(),
            1,
            "same-domain RAR pruned; cross-cache RAR and RAW survive and union cleanly"
        );
        assert_eq!(
            call.globals[0],
            GlobalBarrier::between(
                [
                    sync::ALL_SHADING | sync::COMPUTE_SHADING,
                    sync::COMPUTE_SHADING | sync::COPY,
                ],
                [
                    access::UNORDERED_ACCESS | access::SHADER_RESOURCE,
                    access::SHADER_RESOURCE | access::COPY_SOURCE,
                ],
            )
        );
        assert_eq!(
            call.buffers.len(),
            2,
            "same-domain RAR buffer pruned; cross-cache RAR and WAR kept"
        );
        assert_eq!(call.buffer_hosts.len(), 2, "buffer_hosts stayed aligned");
        assert_eq!(call.buffers[0].resource_ptr(), res_c.as_raw() as usize);
        assert_eq!(call.buffer_hosts[0].as_raw(), res_c.as_raw());
        assert_eq!(call.buffers[1].resource_ptr(), res_b.as_raw() as usize);
        assert_eq!(call.buffer_hosts[1].as_raw(), res_b.as_raw());
        assert_eq!(
            call.textures.len(),
            2,
            "same-domain same-layout RAR texture pruned; cross-stage RAR and layout transition kept"
        );
        assert_eq!(
            call.tells,
            vec![(1, false), (2, true)],
            "tells MUST stay strictly 1:1 aligned with surviving textures"
        );
        assert_eq!(call.textures[0].resource_ptr(), tex_c as usize);
        assert_eq!(call.textures[1].resource_ptr(), tex_b as usize);
    }

    #[test]
    #[ignore = "run alone with PEGASUS_D3D12_DEBUG=1"]
    fn d3d12_debug_probe_buffer_copy_and_common_syncs() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        let host = crate::host::host().expect("D3D12 host");
        let iq: ID3D12InfoQueue = host.device.cast().expect("run with PEGASUS_D3D12_DEBUG=1");
        let buf = host
            .uav_buffer(crate::hostmem::HostPool::Geometry, 4096)
            .expect("uav_buffer");

        let probe_buf = |label: &str,
                         list_type: D3D12_COMMAND_LIST_TYPE,
                         sb: u32,
                         sa: u32,
                         ab: u32,
                         aa: u32| {
            unsafe { iq.ClearStoredMessages() };
            let alloc: ID3D12CommandAllocator =
                unsafe { host.device.CreateCommandAllocator(list_type).unwrap() };
            let list: ID3D12GraphicsCommandList = unsafe {
                host.device
                    .CreateCommandList(0, list_type, &alloc, None)
                    .unwrap()
            };
            let list7: ID3D12GraphicsCommandList7 = list.cast().unwrap();
            let b = BufferBarrier::whole(
                &buf,
                [sb, sa],
                [ab, aa],
                list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE,
            );
            record_all_raw(&list7, &[], &[b], &[]);
            let res = unsafe { list.Close() };
            let n = unsafe { iq.GetNumStoredMessages() };
            eprintln!("PROBE [{label}] close={:?} msgs={n}", res);
            for i in 0..n {
                let mut len = 0usize;
                let _ = unsafe { iq.GetMessage(i, None, &mut len) };
                let mut raw = vec![0u8; len];
                if unsafe { iq.GetMessage(i, Some(raw.as_mut_ptr().cast()), &mut len) }.is_ok() {
                    let msg = unsafe { &*(raw.as_ptr().cast::<D3D12_MESSAGE>()) };
                    let text = unsafe {
                        std::ffi::CStr::from_ptr(msg.pDescription.cast()).to_string_lossy()
                    };
                    eprintln!("  msg[{i}] sev={} id={}: {text}", msg.Severity.0, msg.ID.0);
                }
            }
            res.is_ok()
        };

        let syncs: [(&str, u32); 14] = [
            ("ALL", sync::ALL),
            ("DRAW", sync::DRAW),
            ("INDEX_INPUT", sync::INDEX_INPUT),
            ("VERTEX_SHADING", sync::VERTEX_SHADING),
            ("PIXEL_SHADING", sync::PIXEL_SHADING),
            ("COMPUTE_SHADING", sync::COMPUTE_SHADING),
            ("RAYTRACING", sync::RAYTRACING),
            ("COPY", sync::COPY),
            ("EXECUTE_INDIRECT", sync::EXECUTE_INDIRECT),
            ("ALL_SHADING", sync::ALL_SHADING),
            ("NON_PIXEL_SHADING", sync::NON_PIXEL_SHADING),
            ("RTAS_POSTBUILD", sync::RTAS_POSTBUILD),
            ("CLEAR_UAV", sync::CLEAR_UAV),
            ("RTAS_BUILD", sync::RTAS_BUILD),
        ];
        for (name, s) in syncs {
            assert!(
                probe_buf(
                    &format!("COMMON+{name}"),
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    s,
                    sync::COPY,
                    access::COMMON,
                    access::COPY_DEST,
                ),
                "BufferBarrier::whole must sanitize COMMON+{name} cleanly"
            );
        }
        assert!(probe_buf(
            "COMMON+RTAS_COPY",
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            sync::RTAS_COPY,
            sync::COPY,
            access::COMMON,
            access::COPY_DEST,
        ));

        let all_plain_access = BUFFER_COPY_ALL_ACCESS;
        assert!(probe_buf(
            "DIRECT copy_before concrete",
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            BUFFER_COPY_SYNC_ALL_STAGES,
            sync::COPY,
            all_plain_access,
            access::COPY_SOURCE | access::COPY_DEST,
        ));
        assert!(probe_buf(
            "DIRECT copy_after_dst concrete",
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            sync::COPY,
            BUFFER_COPY_SYNC_ALL_STAGES,
            access::COPY_DEST,
            all_plain_access,
        ));
        assert!(probe_buf(
            "DIRECT copy_after_src concrete",
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            sync::COPY,
            BUFFER_COPY_WRITE_STAGES,
            access::COPY_SOURCE,
            access::UNORDERED_ACCESS | access::COPY_DEST,
        ));
        assert!(probe_buf(
            "COMPUTE copy_before concrete",
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            BUFFER_COPY_SYNC_ALL_STAGES,
            sync::COPY,
            all_plain_access,
            access::COPY_SOURCE | access::COPY_DEST,
        ));
        assert!(probe_buf(
            "COMPUTE copy_after_dst concrete",
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            sync::COPY,
            BUFFER_COPY_SYNC_ALL_STAGES,
            access::COPY_DEST,
            all_plain_access,
        ));
        assert!(probe_buf(
            "COMPUTE copy_after_src concrete",
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            sync::COPY,
            BUFFER_COPY_WRITE_STAGES,
            access::COPY_SOURCE,
            access::UNORDERED_ACCESS | access::COPY_DEST,
        ));
    }

    #[test]
    fn around_raw_shader_resource_and_generic_read_layouts_are_valid() {
        let [into, back] = around_raw(
            std::ptr::null_mut(),
            [0; 6],
            layout::UNORDERED_ACCESS,
            access::SHADER_RESOURCE,
            false,
        );
        assert_eq!(into.layout_before, layout::UNORDERED_ACCESS);
        assert_eq!(into.layout_after, layout::SHADER_RESOURCE);
        assert_eq!(into.access_after, access::SHADER_RESOURCE);
        assert_eq!(back.layout_before, layout::SHADER_RESOURCE);
        assert_eq!(back.layout_after, layout::UNORDERED_ACCESS);
        assert_eq!(back.access_before, access::SHADER_RESOURCE);

        let [g_into, g_back] = around_raw(
            std::ptr::null_mut(),
            [0; 6],
            layout::UNORDERED_ACCESS,
            access::COPY_SOURCE | access::SHADER_RESOURCE,
            false,
        );
        assert_eq!(g_into.layout_after, layout::GENERIC_READ);
        assert_eq!(g_back.layout_before, layout::GENERIC_READ);
    }

    #[test]
    fn title_prune_zero_work_handles_full_split_unmergeable_and_transitive_unions() {
        let g_uav_srv = GlobalBarrier::between(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );
        let g_copy_ind = GlobalBarrier::between(
            [sync::COPY, sync::EXECUTE_INDIRECT],
            [access::COPY_DEST, access::INDIRECT_ARGUMENT],
        );
        let g_depth = GlobalBarrier::between(
            [sync::DEPTH_STENCIL, sync::DEPTH_STENCIL],
            [access::DEPTH_WRITE, access::DEPTH_WRITE],
        );
        let g_common = GlobalBarrier::between(
            [sync::COMPUTE_SHADING, sync::COPY],
            [access::COMMON, access::COMMON],
        );
        let g_split = GlobalBarrier::between(
            [sync::SPLIT, sync::COMPUTE_SHADING],
            [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
        );

        // 1. All-eligible globals containing FULL collapse directly to [FULL] in O(G).
        let mut full_only = title::Translation {
            globals: vec![g_uav_srv, FULL, g_copy_ind, g_depth],
            ..Default::default()
        };
        full_only.prune_zero_work_barriers();
        assert_eq!(full_only.globals, vec![FULL]);

        // 2. FULL alongside SYNC_SPLIT MUST preserve the SYNC_SPLIT barrier (never drop blindly).
        let mut full_with_split = title::Translation {
            globals: vec![g_uav_srv, FULL, g_split, g_copy_ind],
            ..Default::default()
        };
        full_with_split.prune_zero_work_barriers();
        assert_eq!(full_with_split.globals, vec![FULL, g_split]);

        // 3. Mutually incompatible pair (DEPTH_WRITE + UAV/SRV): pass 1 does 0 merges and
        //    pass 2 is skipped cleanly while preserving both barriers verbatim.
        let mut unmergeable = title::Translation {
            globals: vec![g_depth, g_uav_srv],
            ..Default::default()
        };
        unmergeable.prune_zero_work_barriers();
        assert_eq!(unmergeable.globals, vec![g_depth, g_uav_srv]);

        // 4. Transitive 2-pass union: [DEPTH_WRITE, UAV->SRV, COMMON->COMMON] cannot merge
        //    (0, 1) on pass 1, merges (0, 2) -> COMMON on pass 1 (`any_merged = true`), then
        //    pass 2 merges (COMMON, UAV->SRV) into ONE single barrier!
        let mut transitive = title::Translation {
            globals: vec![g_depth, g_uav_srv, g_common],
            ..Default::default()
        };
        transitive.prune_zero_work_barriers();
        assert_eq!(transitive.globals.len(), 1);
        assert_eq!(
            transitive.globals[0],
            GlobalBarrier::between(
                [
                    sync::DEPTH_STENCIL | sync::COMPUTE_SHADING,
                    sync::DEPTH_STENCIL | sync::COMPUTE_SHADING | sync::COPY,
                ],
                [access::COMMON, access::COMMON],
            )
        );
    }

    #[test]
    fn zero_work_barrier_batcher_single_pass_texture_dedup_and_collision() {
        let tex_a = 0x1100usize as *mut std::ffi::c_void;
        let tex_b = 0x2200usize as *mut std::ffi::c_void;
        let tex_c = 0x3300usize as *mut std::ffi::c_void;

        let make_tex = |ptr, l0, l1, a0, a1| TextureBarrier {
            sync_before: sync::COMPUTE_SHADING,
            sync_after: sync::COMPUTE_SHADING,
            access_before: a0,
            access_after: a1,
            layout_before: l0,
            layout_after: l1,
            texture: ptr,
            range: WHOLE,
            flags: 0,
        };
        let t_a_uav = make_tex(
            tex_a,
            layout::UNORDERED_ACCESS,
            layout::UNORDERED_ACCESS,
            access::UNORDERED_ACCESS,
            access::UNORDERED_ACCESS,
        );
        let t_b_uav = make_tex(
            tex_b,
            layout::UNORDERED_ACCESS,
            layout::UNORDERED_ACCESS,
            access::UNORDERED_ACCESS,
            access::UNORDERED_ACCESS,
        );
        let t_c_uav = make_tex(
            tex_c,
            layout::UNORDERED_ACCESS,
            layout::UNORDERED_ACCESS,
            access::UNORDERED_ACCESS,
            access::UNORDERED_ACCESS,
        );
        let t_a_to_srv = make_tex(
            tex_a,
            layout::UNORDERED_ACCESS,
            layout::SHADER_RESOURCE,
            access::UNORDERED_ACCESS,
            access::SHADER_RESOURCE,
        );

        let mut batcher = ZeroWorkBarrierBatcher::new();
        let mut batches: Vec<Vec<usize>> = Vec::new();

        // Batch 1: [tex_a, tex_b] pending.
        let (_, pr1) = batcher.push_all(&[], &[], &[t_a_uav, t_b_uav], false, |_, _, ts| {
            batches.push(ts.iter().map(TextureBarrier::resource_ptr).collect());
        });
        assert_eq!(pr1, 0);
        assert!(batches.is_empty());

        // Batch 2: exact duplicate `tex_a` + disjoint `tex_c` MUST NOT preflush; `tex_a` is
        // pruned and `tex_c` joins the same single pending batch `[tex_a, tex_b, tex_c]`.
        let (_, pr2) = batcher.push_all(&[], &[], &[t_a_uav, t_c_uav], false, |_, _, ts| {
            batches.push(ts.iter().map(TextureBarrier::resource_ptr).collect());
        });
        assert_eq!(pr2, 1);
        assert!(
            batches.is_empty(),
            "duplicate texture must not trigger preflush"
        );

        // Batch 3: conflicting transition on `tex_a` MUST preflush `[tex_a, tex_b, tex_c]`
        // strictly before queuing `t_a_to_srv`.
        let (_, pr3) = batcher.push_all(&[], &[], &[t_a_to_srv], false, |_, _, ts| {
            batches.push(ts.iter().map(TextureBarrier::resource_ptr).collect());
        });
        assert_eq!(pr3, 0);
        assert_eq!(
            batches,
            vec![vec![tex_a as usize, tex_b as usize, tex_c as usize]]
        );

        batcher.flush_pending(|_, _, ts| {
            batches.push(ts.iter().map(TextureBarrier::resource_ptr).collect());
        });
        assert_eq!(
            batches,
            vec![
                vec![tex_a as usize, tex_b as usize, tex_c as usize],
                vec![tex_a as usize],
            ]
        );
    }

    #[test]
    fn copy_plain_buffers_skips_get_desc_com_calls_on_inline_and_spill_paths() {
        // `fake_resource::stand_in` panics if `GetDesc()` is ever invoked, proving at test
        // runtime that `copy_plain_buffers_before` / `copy_plain_buffers_after` issue ZERO
        // `ID3D12Resource::GetDesc()` COM virtual calls on both inline (<=8) and spill (>8) paths.
        let (mock, _log) = crate::host::pix_test_support::mock_host_list();
        mock.coalesce.mark_opened(true);

        let bufs: Vec<ID3D12Resource> = (0..10)
            .map(|i| crate::host::fake_resource::stand_in(0x50_0000 + i as u64 * 0x100))
            .collect();
        let refs_inline: Vec<&ID3D12Resource> = vec![&bufs[0], &bufs[1], &bufs[0]];
        let refs_spill: Vec<&ID3D12Resource> = bufs.iter().collect();

        copy_plain_buffers_before(&mock, &refs_inline);
        copy_plain_buffers_after(&mock, &[&bufs[0]], &[&bufs[1]]);
        copy_plain_buffers_before(&mock, &refs_spill);
        copy_plain_buffers_after(&mock, &refs_spill[..5], &refs_spill[5..]);

        // Dynamic helper also preserves mixed plain + RTAS barrier flags cleanly.
        let rtas_ptr = bufs[1].as_raw();
        copy_buffers_before_with(&mock, &[&bufs[0], &bufs[1]], |r| r.as_raw() == rtas_ptr);
        copy_buffers_after_with(&mock, &[&bufs[1]], &[&bufs[0]], |r| r.as_raw() == rtas_ptr);
        // Empty slices stay no-op with zero COM calls.
        copy_buffers_before(&mock, &[]);
        copy_buffers_after(&mock, &[], &[]);

        assert_eq!(mock.coalesce.stream_cmd_count(), 6);
        assert!(mock.coalesce.has_stream_gpu_cmds());

        // Prevent Drop from calling Close() on mock COM list.
        let _ = mock.coalesce.claim_close();
    }

    #[test]
    #[ignore = "run alone with PEGASUS_D3D12_DEBUG=1"]
    fn d3d12_debug_probe_aegisdag_v2_disjoint_uav_wavepack() {
        use pegasus_framegraph::dag::{FgGraph, FgNodeKind, FgPlanOp, FgResAccess};
        use pegasus_framegraph::hazard::{access as fg_a, sync as fg_s};
        use pegasus_framegraph::tags::FgPassTag;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;

        let host = crate::host::host().expect("D3D12 host");
        let iq: ID3D12InfoQueue = host.device.cast().expect("run with PEGASUS_D3D12_DEBUG=1");
        let buf_a = host
            .uav_buffer(crate::hostmem::HostPool::Geometry, 4096)
            .expect("uav_buffer A");
        let buf_b = host
            .uav_buffer(crate::hostmem::HostPool::Geometry, 4096)
            .expect("uav_buffer B");
        let buf_c = host
            .uav_buffer(crate::hostmem::HostPool::Geometry, 4096)
            .expect("uav_buffer C");
        let id_a = buf_a.as_raw() as u64;
        let id_b = buf_b.as_raw() as u64;
        let id_c = buf_c.as_raw() as u64;

        let mut g = FgGraph::new();
        g.push_barrier(
            true,
            fg_s::ALL,
            fg_s::ALL,
            fg_a::COMMON,
            fg_a::COMMON,
            false,
            0,
            1,
            &[],
        );
        g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            1,
            1,
            &[FgResAccess::buffer(
                id_a,
                true,
                fg_s::COMPUTE_SHADING,
                fg_a::UNORDERED_ACCESS,
            )],
        );
        g.push_barrier(
            true,
            fg_s::COMPUTE_SHADING,
            fg_s::COMPUTE_SHADING,
            fg_a::UNORDERED_ACCESS,
            fg_a::UNORDERED_ACCESS | fg_a::SHADER_RESOURCE,
            false,
            2,
            1,
            &[],
        );
        g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            3,
            1,
            &[FgResAccess::buffer(
                id_b,
                true,
                fg_s::COMPUTE_SHADING,
                fg_a::UNORDERED_ACCESS,
            )],
        );
        g.push_barrier(
            true,
            fg_s::COMPUTE_SHADING,
            fg_s::COMPUTE_SHADING,
            fg_a::UNORDERED_ACCESS,
            fg_a::UNORDERED_ACCESS | fg_a::SHADER_RESOURCE,
            false,
            4,
            1,
            &[],
        );
        g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            5,
            1,
            &[
                FgResAccess::buffer(id_a, false, fg_s::COMPUTE_SHADING, fg_a::SHADER_RESOURCE),
                FgResAccess::buffer(id_b, false, fg_s::COMPUTE_SHADING, fg_a::SHADER_RESOURCE),
                FgResAccess::buffer(id_c, true, fg_s::COMPUTE_SHADING, fg_a::UNORDERED_ACCESS),
            ],
        );

        for (label, list_type, compute, prefer_global) in [
            ("DIRECT global", D3D12_COMMAND_LIST_TYPE_DIRECT, false, true),
            (
                "DIRECT scoped",
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                false,
                false,
            ),
            (
                "COMPUTE global",
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                true,
                true,
            ),
            (
                "COMPUTE scoped",
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                true,
                false,
            ),
        ] {
            let plan = g.compile_in_order_aegis_v2(compute, true, prefer_global, None);
            assert_eq!(
                plan.stats.waves_packed, 2,
                "{label}: D1+D2 wave 0, D3 wave 1"
            );
            assert_eq!(
                plan.stats.uav_barriers_elided, 1,
                "{label}: 1 UAV drain elided"
            );

            unsafe { iq.ClearStoredMessages() };
            let alloc: ID3D12CommandAllocator =
                unsafe { host.device.CreateCommandAllocator(list_type).unwrap() };
            let list: ID3D12GraphicsCommandList = unsafe {
                host.device
                    .CreateCommandList(0, list_type, &alloc, None)
                    .unwrap()
            };
            let list7: ID3D12GraphicsCommandList7 = list.cast().unwrap();
            for op in plan.ops {
                match *op {
                    FgPlanOp::Node(ni) => {
                        let node = plan.nodes[ni as usize];
                        if node.kind == FgNodeKind::BarrierOnly {
                            let gb = GlobalBarrier::from_parts(
                                [node.barrier_sync_before, node.barrier_sync_after],
                                [node.barrier_access_before, node.barrier_access_after],
                            );
                            let gb = if compute { gb.for_compute() } else { gb };
                            record_all_raw(&list7, &[gb], &[], &[]);
                        }
                    }
                    FgPlanOp::WaveBarrier { start, len } => {
                        let mut globals = Vec::new();
                        let mut bufs = Vec::new();
                        for eb in &plan.barriers[start as usize..(start + len) as usize] {
                            if eb.res_id == 0 {
                                let gb = GlobalBarrier::from_parts(
                                    [eb.sync_before, eb.sync_after],
                                    [eb.access_before, eb.access_after],
                                );
                                globals.push(if compute { gb.for_compute() } else { gb });
                            } else {
                                let res = if eb.res_id == id_a {
                                    &buf_a
                                } else if eb.res_id == id_b {
                                    &buf_b
                                } else {
                                    &buf_c
                                };
                                bufs.push(BufferBarrier::whole(
                                    res,
                                    [eb.sync_before, eb.sync_after],
                                    [eb.access_before, eb.access_after],
                                    compute,
                                ));
                            }
                        }
                        record_all_raw(&list7, &globals, &bufs, &[]);
                    }
                    FgPlanOp::CustomDispatch(_) => {}
                }
            }
            let close_res = unsafe { list.Close() };
            let n_msgs = unsafe { iq.GetNumStoredMessages() };
            eprintln!(
                "PROBE [AegisDAG2 {label}] waves={} uav_elided={} close={close_res:?} msgs={n_msgs}",
                plan.stats.waves_packed, plan.stats.uav_barriers_elided
            );
            assert!(close_res.is_ok(), "{label}: Close() failed: {close_res:?}");
            assert_eq!(
                n_msgs, 0,
                "{label}: expected 0 D3D12 Debug Layer messages, got {n_msgs}"
            );
        }
    }
}
