//! The title's `Barrier` calls: reading its groups and recording them on a
//! host list as one `Barrier` call.
//!
//! A buffer entry becomes a global barrier with the entry's four values:
//! a title buffer's bytes live in whichever host buffer holds their address
//! (its host copy, `crate::shadow`; the heap's one buffer,
//! `crate::heapfeed`; a piece's buffer, `crate::pieces`), so no one host
//! resource could be named. A texture entry becomes a texture barrier on
//! the texture's host texture, its values translated side by side
//! ([`super::tables::side`]).

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::tables::{access, layout, sync};
use super::{BufferBarrier, FULL, GlobalBarrier, TextureBarrier};
use crate::host::HostList;
use crate::resource::{HostTexture, Twin};

/// The most groups one title call holds (its batch has room for 256), and
/// the most entries of one group (1,024).
pub(super) const MOST_GROUPS: u32 = 256;
pub(super) const MOST_ENTRIES: u32 = 1024;

/// `D3D12_BARRIER_TYPE` of a texture group and of a buffer group.
pub(super) const TEXTURE_GROUP: u32 = 1;
pub(super) const BUFFER_GROUP: u32 = 2;

/// A `D3D12_BARRIER_GROUP` as the title hands it over.
#[repr(C)]
pub(super) struct Group {
    pub(super) kind: u32,
    pub(super) len: u32,
    pub(super) entries: *const u8,
}

/// A title `D3D12_BUFFER_BARRIER`.
#[repr(C)]
pub(super) struct BufferEntry {
    pub(super) stages: [u32; 2],
    pub(super) accesses: [u32; 2],
    pub(super) object: usize,
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

/// A title `D3D12_TEXTURE_BARRIER`, its subresource range as (first mip,
/// mips, first slice, slices, first plane, planes).
#[repr(C)]
pub(super) struct TextureEntry {
    pub(super) stages: [u32; 2],
    pub(super) accesses: [u32; 2],
    pub(super) layouts: [u32; 2],
    pub(super) object: usize,
    pub(super) range: [u32; 6],
    pub(super) flags: u32,
    pub(super) tail: u32,
}

// The sizes of the title's structures, which are D3D12's.
const _ABI: () = {
    use std::mem::size_of;
    assert!(size_of::<Group>() == 16 && size_of::<BufferEntry>() == 40);
    assert!(size_of::<TextureEntry>() == 64 && size_of::<TextureBarrier>() == 64);
};

impl BufferEntry {
    pub(super) fn global(&self) -> GlobalBarrier {
        GlobalBarrier::between(self.stages, self.accesses)
    }
}

impl TextureEntry {
    /// The entry's syncs and accesses as a global barrier's.
    pub(super) fn global(&self) -> GlobalBarrier {
        GlobalBarrier::between(self.stages, self.accesses)
    }

    /// Whether the range is every subresource of the texture.
    #[cfg(feature = "diagnostics")]
    pub(super) fn whole(&self) -> bool {
        self.range[0] == super::WHOLE[0] && self.range[1] == 0
    }
}

/// What one group of a call holds.
pub(super) enum Entries<'a> {
    Buffers(&'a [BufferEntry]),
    Textures(&'a [TextureEntry]),
    /// No entries, too many, or none to read.
    Broken,
    /// A group type the title does not make.
    Unknown,
}

impl Group {
    pub(super) fn entries(&self) -> Entries<'_> {
        if self.entries.is_null() || self.len == 0 || self.len > MOST_ENTRIES {
            return Entries::Broken;
        }
        let len = self.len as usize;
        match self.kind {
            // SAFETY: a buffer group's pointer is to `len` buffer barriers.
            BUFFER_GROUP => {
                Entries::Buffers(unsafe { std::slice::from_raw_parts(self.entries.cast(), len) })
            }
            // SAFETY: as above, texture barriers.
            TEXTURE_GROUP => {
                Entries::Textures(unsafe { std::slice::from_raw_parts(self.entries.cast(), len) })
            }
            _ => Entries::Unknown,
        }
    }
}

/// The groups of a title call, unless the pointer is null or the count
/// is past what the title makes.
pub(super) fn groups<'a>(count: u32, at: *const u8) -> Option<&'a [Group]> {
    if at.is_null() || count > MOST_GROUPS {
        return None;
    }
    // SAFETY: the title passes `count` groups at `at`.
    Some(unsafe { std::slice::from_raw_parts(at.cast(), count as usize) })
}

/// A copy between a depth texture and its colour twin, at an entry that
/// takes the depth texture into or out of unordered access.
pub(super) struct TwinCopy {
    /// Into unordered access: the twin gets the depth texture's contents
    /// behind the barrier. Out of it: the depth texture gets the twin's,
    /// ahead of it.
    pub(super) entering: bool,
    /// The depth texture's place in [`Translation::hosts`].
    pub(super) host: usize,
    pub(super) twin: Arc<Twin>,
    pub(super) range: [u32; 6],
}

/// One title call as the host will get it. One per thread, kept between
/// calls so that its vectors keep their room.
#[derive(Default)]
pub(crate) struct Translation {
    /// The global barriers, in the title's order.
    pub(super) globals: Vec<GlobalBarrier>,
    /// Scoped whole-buffer barriers emitted for resolved title buffer entries,
    /// paired 1:1 with owned host COM references in `buffer_hosts`.
    pub(super) buffers: Vec<BufferBarrier>,
    pub(super) buffer_hosts: Vec<ID3D12Resource>,
    /// Entries left out: with SyncBefore NONE, and with SyncAfter NONE
    /// (SyncBefore not).
    pub(super) skipped: [u32; 2],
    /// A global barrier orders execute-indirect behind it
    /// ([`GlobalBarrier::feeds_indirect`]).
    pub(super) orders_indirect: bool,
    /// Globals given the clamp's read ([`Translation::widen`]), and given
    /// any access ([`Translation::fit_globals`]).
    pub(super) widened: u32,
    pub(super) any_access: u32,
    /// The texture barriers, in the title's order, and the host textures
    /// they point into (held until the list takes them).
    pub(super) textures: Vec<TextureBarrier>,
    pub(super) hosts: Vec<Arc<HostTexture>>,
    /// For each texture barrier: its texture's place in `hosts`, and
    /// whether it ends in a layout the title writes in.
    pub(super) tells: Vec<(usize, bool)>,
    pub(super) twin_copies: Vec<TwinCopy>,
    /// Texture entries whose texture the host has no copy of: left out.
    pub(super) refused: u32,
    /// Diagnostics: per texture the call names whole, the layout its last
    /// entry leaves it in, in the title's order; the textures it names by
    /// a range.
    #[cfg(feature = "diagnostics")]
    pub(super) whole_named: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    pub(super) range_named: Vec<usize>,
    /// Phase 3C: `true` while every emitted entry in this call came strictly from
    /// valid title `BufferEntry`s whose host backing buffers resolved completely
    /// into `buffer_global_targets` (zero textures, twin copies, scoped buffer
    /// emissions, broken/unknown groups, or `FULL` fallbacks).
    pub(super) pure_buffer_global: bool,
    pub(super) buffer_global_targets: Vec<crate::shadow::BarrierTargetId>,
}

/// Maximum distinct resolved buffer targets carried on one Phase 3C pure-buffer
/// global barrier before failing closed to an untagged hard wall.
const MAX_BUFFER_GLOBAL_TARGETS: usize = 16;

impl Translation {
    fn reset(&mut self, track_buffer_global_ids: bool) {
        self.globals.clear();
        self.buffers.clear();
        self.buffer_hosts.clear();
        self.skipped = [0, 0];
        self.orders_indirect = false;
        self.widened = 0;
        self.any_access = 0;
        self.textures.clear();
        self.hosts.clear();
        self.tells.clear();
        self.twin_copies.clear();
        self.refused = 0;
        self.pure_buffer_global = track_buffer_global_ids;
        self.buffer_global_targets.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.whole_named.clear();
            self.range_named.clear();
        }
    }

    fn record_buffer_global_target(&mut self, target: crate::shadow::BarrierTargetId) {
        if !self.pure_buffer_global || target.res_id == 0 {
            self.pure_buffer_global = false;
            return;
        }
        let cur_len = self.buffer_global_targets.len();
        for existing in &mut self.buffer_global_targets {
            if existing.res_id == target.res_id {
                if existing.size == 0 || target.size == 0 {
                    existing.offset = 0;
                    existing.size = 0;
                    return;
                }
                if existing.offset == target.offset && existing.size == target.size {
                    return;
                }
                // Keep distinct sub-ranges inside a shared heap (e.g. `heapfeed`) while room
                // remains; otherwise widen conservatively to the whole resource.
                if cur_len >= MAX_BUFFER_GLOBAL_TARGETS {
                    existing.offset = 0;
                    existing.size = 0;
                    return;
                }
            }
        }
        if cur_len >= MAX_BUFFER_GLOBAL_TARGETS {
            self.pure_buffer_global = false;
            return;
        }
        self.buffer_global_targets.push(target);
    }

    /// A global barrier made by the layer (for a group it cannot read):
    /// kept as it is.
    fn push(&mut self, global: GlobalBarrier, compute: bool) {
        self.pure_buffer_global = false;
        let global = if compute {
            global.for_compute()
        } else {
            global
        };
        self.orders_indirect |= global.feeds_indirect();
        self.globals.push(global);
    }

    /// One buffer entry, or the syncs and accesses of a texture entry: a
    /// value outside the title's mappings orders everything; one that
    /// waits for nothing, or that nothing waits for, is left out.
    fn entry(&mut self, global: GlobalBarrier, compute: bool) {
        self.pure_buffer_global = false;
        let global = if global.is_titles() {
            global
        } else {
            #[cfg(feature = "diagnostics")]
            super::diag::tallies::add(super::diag::tallies::UNKNOWN_VALUES, 1);
            FULL
        };
        let global = if compute {
            global.for_compute()
        } else {
            global
        };
        if global.sync_before == sync::NONE {
            self.skipped[0] += 1;
        } else if global.sync_after == sync::NONE {
            self.skipped[1] += 1;
        } else {
            self.orders_indirect |= global.feeds_indirect();
            self.globals.push(global);
        }
    }

    /// One title buffer entry: attempts exact scoped `D3D12_BUFFER_BARRIER`
    /// extinction when `PEGASUS_FG_SCOPED_BARRIERS` is enabled and the backing
    /// host `ID3D12Resource` set is provably complete and D3D12-legal; fails
    /// closed to [`GlobalBarrier`] otherwise.
    fn buffer_entry(&mut self, entry: &BufferEntry, compute: bool) {
        let raw_global = entry.global();
        let is_title_values = raw_global.is_titles();
        let checked = if is_title_values {
            raw_global
        } else {
            #[cfg(feature = "diagnostics")]
            super::diag::tallies::add(super::diag::tallies::UNKNOWN_VALUES, 1);
            FULL
        };
        let effective = if compute {
            checked.for_compute()
        } else {
            checked
        };
        if effective.sync_before == sync::NONE {
            self.skipped[0] += 1;
            return;
        }
        if effective.sync_after == sync::NONE {
            self.skipped[1] += 1;
            return;
        }

        if is_title_values && pegasus_framegraph::scoped_barriers_enabled() {
            let raw_desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                entry.stages[0],
                entry.stages[1],
                entry.accesses[0],
                entry.accesses[1],
            );
            if let Some(sanitized) =
                pegasus_framegraph::hazard::sanitize_buffer_barrier(raw_desc, compute, false)
            {
                let resolved =
                    crate::shadow::resolve_barrier_buffers(entry.object, entry.offset, entry.bytes);
                let host_buffers = match resolved {
                    crate::shadow::BarrierResolution::Shadow(res) => {
                        pegasus_framegraph::record_resolve_shadow();
                        Some(res)
                    }
                    crate::shadow::BarrierResolution::HeapFeed(res) => {
                        pegasus_framegraph::record_resolve_heapfeed();
                        Some(res)
                    }
                    crate::shadow::BarrierResolution::Pieces(res) => {
                        pegasus_framegraph::record_resolve_pieces();
                        Some(res)
                    }
                    crate::shadow::BarrierResolution::Miss => {
                        pegasus_framegraph::record_resolve_miss();
                        None
                    }
                };
                if let Some(resources) = host_buffers {
                    self.pure_buffer_global = false;
                    let count = resources.len() as u64;
                    for res in resources.into_iter_owned() {
                        let barrier = BufferBarrier::from_desc(&res, sanitized);
                        self.orders_indirect |= barrier.feeds_indirect();
                        self.buffers.push(barrier);
                        self.buffer_hosts.push(res);
                    }
                    pegasus_framegraph::record_scoped_buffer_emit(count);
                    return;
                }
            } else {
                pegasus_framegraph::record_resolve_miss();
            }
        }

        if self.pure_buffer_global {
            if !is_title_values {
                self.pure_buffer_global = false;
            } else if let Some(ids) =
                crate::shadow::resolve_barrier_res_ids(entry.object, entry.offset, entry.bytes)
            {
                for &id in ids.as_slice() {
                    self.record_buffer_global_target(id);
                }
            } else {
                self.pure_buffer_global = false;
            }
        }

        pegasus_framegraph::record_global_kept(1);
        self.orders_indirect |= effective.feeds_indirect();
        self.globals.push(effective);
    }

    /// A texture entry as a barrier on the texture's host texture (made
    /// now if there is none yet), with what it tells the list and the
    /// texture's twin.
    fn texture(&mut self, entry: &TextureEntry, compute: bool) {
        self.pure_buffer_global = false;
        let object = entry.object as crate::object::This;
        let found = if object.is_null() {
            None
        } else {
            crate::resource::host_side(object)
        };
        let Some((host, twin)) = found else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle):
        // the uses that move it record their own barriers.
        if host.resting_state().is_some() {
            return;
        }
        let depth_unordered = crate::resource::uses_depth_twin(object);
        let [before, after] = [0, 1].map(|i| {
            super::tables::side(
                entry.layouts[i],
                entry.accesses[i],
                entry.stages[i],
                depth_unordered,
            )
        });
        let place = match self
            .hosts
            .iter()
            .position(|known| Arc::ptr_eq(known, &host))
        {
            Some(place) => place,
            None => {
                self.hosts.push(host.clone());
                self.hosts.len() - 1
            }
        };
        if let Some(twin) = twin {
            // The shaders' unordered access is the twin's, which the entry
            // does not name: its syncs and accesses also go as a global
            // barrier, which orders the twin as the entry orders the
            // depth texture.
            self.entry(entry.global(), compute);
            let [from, to] = entry.layouts;
            let neither = |l: u32| l != layout::UNORDERED_ACCESS && l != layout::UNDEFINED;
            let entering = to == layout::UNORDERED_ACCESS && neither(from);
            if entering || (from == layout::UNORDERED_ACCESS && neither(to)) {
                self.twin_copies.push(TwinCopy {
                    entering,
                    host: place,
                    twin,
                    range: entry.range,
                });
            }
        }
        let mut barrier = TextureBarrier::new(
            &host.texture,
            [before.2, after.2],
            [before.1, after.1],
            [before.0, after.0],
            entry.range,
        );
        barrier.flags = entry.flags;
        if compute {
            barrier = barrier.for_compute();
        }
        super::named::note("title", &barrier, Some(entry), 0);
        self.tells
            .push((place, super::tables::written_layout(barrier.layout_after)));
        self.textures.push(barrier);
    }

    /// The globals that order execute-indirect behind them also order the
    /// clamp's read of the record (`crate::indirect`), a compute shader
    /// that runs between them and the fetch: SyncAfter EXECUTE_INDIRECT
    /// gains COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gains
    /// SHADER_RESOURCE. (D3D12 does not promise that the first covers the
    /// second, though vkd3d-proton maps them so.)
    pub(super) fn widen(&mut self) {
        for global in &mut self.globals {
            let was = *global;
            if global.sync_after & sync::EXECUTE_INDIRECT != 0 {
                global.sync_after |= sync::COMPUTE_SHADING;
            }
            if global.access_after & access::INDIRECT_ARGUMENT != 0 {
                global.access_after |= access::SHADER_RESOURCE;
            }
            if *global != was {
                self.widened += 1;
            }
        }
        for buffer in &mut self.buffers {
            let was = buffer.desc();
            let mut next = was;
            if next.sync_after & sync::EXECUTE_INDIRECT != 0 {
                next.sync_after |= sync::COMPUTE_SHADING;
            }
            if next.access_after & access::INDIRECT_ARGUMENT != 0 {
                next.access_after |= access::SHADER_RESOURCE;
            }
            if next != was {
                buffer.set_desc(next);
                self.orders_indirect |= buffer.feeds_indirect();
                self.widened += 1;
            }
        }
    }

    /// Deduplicates and merges scoped buffer barriers targeting the same host
    /// `ID3D12Resource` within one `Barrier()` call, enforcing D3D12 Debug Layer
    /// rule `#1334` (at most one `D3D12_BUFFER_BARRIER` per `pResource` per call).
    pub(super) fn dedup_buffers(&mut self, compute: bool) {
        if self.buffers.len() < 2 {
            return;
        }
        let mut out_len = 0usize;
        let mut coalesced = 0u64;
        for i in 0..self.buffers.len() {
            let next = self.buffers[i];
            let next_ptr = next.resource_ptr();
            if let Some(pos) = self.buffers[..out_len]
                .iter()
                .position(|prev| prev.resource_ptr() == next_ptr)
            {
                let mut merged_desc = self.buffers[pos].desc();
                if pegasus_framegraph::hazard::merge_same_resource_barrier(
                    &mut merged_desc,
                    next.desc(),
                    compute,
                    false,
                ) {
                    self.buffers[pos].set_desc(merged_desc);
                    self.orders_indirect |= self.buffers[pos].feeds_indirect();
                    coalesced += 1;
                } else {
                    let prev_global = self.buffers[pos].as_global();
                    let next_global = next.as_global();
                    self.push(prev_global, compute);
                    self.push(next_global, compute);
                    out_len -= 1;
                    if pos < out_len {
                        self.buffers[pos] = self.buffers[out_len];
                        if self.buffer_hosts.len() > out_len {
                            self.buffer_hosts.swap(pos, out_len);
                        }
                    }
                    pegasus_framegraph::record_global_kept(2);
                }
            } else {
                if out_len != i {
                    self.buffers[out_len] = next;
                    if self.buffer_hosts.len() > i {
                        self.buffer_hosts.swap(out_len, i);
                    }
                }
                out_len += 1;
            }
        }
        self.buffers.truncate(out_len);
        if self.buffer_hosts.len() > out_len {
            self.buffer_hosts.truncate(out_len);
        }
        if coalesced > 0 {
            pegasus_framegraph::record_buf_barriers_coalesced(coalesced);
        }
    }

    /// A global whose access pair D3D12 refuses in a global barrier
    /// ([`GlobalBarrier::d3d12_takes`]; the title states such pairs of a
    /// buffer) keeps its syncs and names any access on both sides.
    pub(super) fn fit_globals(&mut self) {
        let refused = self.globals.iter_mut().filter(|g| !g.d3d12_takes());
        let fitted: u32 = refused
            .map(|global| {
                global.access_before = access::COMMON;
                global.access_after = access::COMMON;
                1
            })
            .sum();
        self.any_access += fitted;
        #[cfg(feature = "diagnostics")]
        super::diag::tallies::add(super::diag::tallies::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Fewer globals for the same ordering (`PEGASUS_OPT_BARRIER_DIET`): a
    /// FULL among them stands for all; an exact repeat goes; a global with
    /// the syncs of an earlier one joins it when the joined accesses are
    /// still a pair D3D12 takes.
    pub(super) fn coalesce(&mut self) {
        let list = &mut self.globals;
        if list.len() < 2 {
            return;
        }
        if list.contains(&FULL) {
            list.clear();
            list.push(FULL);
            return;
        }
        let mut distinct = 0;
        for i in 0..list.len() {
            let next = list[i];
            if !list[..distinct]
                .iter_mut()
                .any(|earlier| earlier.absorb(next))
            {
                list[distinct] = next;
                distinct += 1;
            }
        }
        list.truncate(distinct);
    }

    /// Pass 22C / Pass 26A (`PEGASUS_PRUNE_REDUNDANT_BARRIERS=1`): drops provably
    /// zero-effect same-domain Read-After-Read (`is_pure_rar_noop`) and `SYNC_NONE -> SYNC_NONE`
    /// barriers across globals, buffers, and textures (compacting `self.tells` and
    /// `self.buffer_hosts` in strict 1:1 lockstep), collapses consecutive zero-work
    /// globals across differing sync masks into ONE D3D12-legal unioned barrier, and
    /// drops exact same-state duplicates within a single title `Barrier()` call.
    pub(super) fn prune_zero_work_barriers(&mut self) {
        if !self.textures.is_empty() {
            debug_assert!(
                self.tells.is_empty() || self.tells.len() == self.textures.len(),
                "textures and tells must stay 1:1 aligned before pruning"
            );
            let before_t = self.textures.len();
            let mut out_t = 0usize;
            for i in 0..self.textures.len() {
                let t = self.textures[i];
                if t.is_strict_noop() || t.is_pure_rar_noop() {
                    continue;
                }
                if self.textures[..out_t]
                    .iter()
                    .any(|prev| prev.same_state_duplicate(&t))
                {
                    continue;
                }
                if out_t != i {
                    self.textures[out_t] = t;
                    if self.tells.len() > i {
                        self.tells.swap(out_t, i);
                    }
                }
                out_t += 1;
            }
            if out_t < before_t {
                self.textures.truncate(out_t);
                if self.tells.len() > out_t {
                    self.tells.truncate(out_t);
                }
                super::record_pruned_noop_resource_barriers((before_t - out_t) as u64);
            }
        }
        if !self.buffers.is_empty() {
            let before_b = self.buffers.len();
            let mut out_b = 0usize;
            for i in 0..self.buffers.len() {
                let b = self.buffers[i];
                if b.is_strict_noop() || b.is_pure_rar_noop() {
                    continue;
                }
                if self.buffers[..out_b]
                    .iter()
                    .any(|prev| prev.same_state_duplicate(&b))
                {
                    continue;
                }
                if out_b != i {
                    self.buffers[out_b] = b;
                    if self.buffer_hosts.len() > i {
                        self.buffer_hosts.swap(out_b, i);
                    }
                }
                out_b += 1;
            }
            if out_b < before_b {
                self.buffers.truncate(out_b);
                if self.buffer_hosts.len() > out_b {
                    self.buffer_hosts.truncate(out_b);
                }
                super::record_pruned_noop_resource_barriers((before_b - out_b) as u64);
            }
        }
        let list = &mut self.globals;
        if list.is_empty() {
            return;
        }
        let before = list.len();
        list.retain(|g| !g.is_pure_rar_noop());
        let after_rar = list.len();
        if after_rar < before {
            super::record_pruned_globals((before - after_rar) as u64);
        }
        if after_rar < 2 {
            return;
        }
        // Fast O(G) FULL collapse when every remaining global is eligible for zero-work
        // merging (preserving any SYNC_NONE / SYNC_SPLIT / NO_ACCESS barriers intact).
        if list.contains(&FULL) && list.iter().all(|g| g.is_eligible_for_zero_work_merge()) {
            list.clear();
            list.push(FULL);
            super::record_pruned_globals((after_rar - 1) as u64);
            return;
        }
        let mut distinct = 0usize;
        let mut any_merged = false;
        for i in 0..list.len() {
            let next = list[i];
            let mut merged = false;
            for earlier in &mut list[..distinct] {
                if let Some(unioned) = earlier.try_union_zero_work(next) {
                    *earlier = unioned;
                    merged = true;
                    break;
                }
            }
            if merged {
                any_merged = true;
            } else {
                list[distinct] = next;
                distinct += 1;
            }
        }
        // Pass 2 can only find new transitive unions if pass 1 merged at least one barrier.
        if any_merged && distinct >= 2 {
            let mut compacted = 0usize;
            for i in 0..distinct {
                let g = list[i];
                let mut merged = false;
                for earlier in &mut list[..compacted] {
                    if let Some(unioned) = earlier.try_union_zero_work(g) {
                        *earlier = unioned;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    list[compacted] = g;
                    compacted += 1;
                }
            }
            distinct = compacted;
        }
        list.truncate(distinct);
        if after_rar > distinct {
            super::record_pruned_globals((after_rar - distinct) as u64);
        }
    }
}

/// Reads title call `(count, at)` into `into`, emptied first. A call that
/// cannot be read, a group that cannot be read or of an unknown type, and
/// an entry outside the title's mappings, each order everything ([`FULL`],
/// counted). `compute`: the list is a hardware compute list, whose
/// barriers name only what its queue knows.
#[cfg(test)]
pub(super) fn read(count: u32, at: *const u8, into: &mut Translation, compute: bool) {
    read_with(count, at, into, compute, false);
}

fn read_with(
    count: u32,
    at: *const u8,
    into: &mut Translation,
    compute: bool,
    track_buffer_global_ids: bool,
) {
    into.reset(track_buffer_global_ids);
    #[cfg(feature = "diagnostics")]
    use super::diag::tallies;
    let Some(call_groups) = groups(count, at) else {
        #[cfg(feature = "diagnostics")]
        tallies::group_unread();
        into.push(FULL, compute);
        #[cfg(feature = "diagnostics")]
        tallies::call_read(into);
        return;
    };
    #[cfg(feature = "diagnostics")]
    let mut tally = tallies::Tally::lock();
    for group in call_groups {
        match group.entries() {
            Entries::Buffers(entries) => {
                #[cfg(feature = "diagnostics")]
                tallies::add(tallies::BUFFER_ENTRIES, entries.len() as u64);
                for buffer in entries {
                    #[cfg(feature = "diagnostics")]
                    tally.buffer(buffer);
                    into.buffer_entry(buffer, compute);
                }
            }
            Entries::Textures(entries) => {
                #[cfg(feature = "diagnostics")]
                tallies::add(tallies::TEXTURE_ENTRIES, entries.len() as u64);
                for texture in entries {
                    #[cfg(feature = "diagnostics")]
                    {
                        tally.texture(texture);
                        if texture.whole() {
                            let left_in = texture.layouts[1];
                            match into.whole_named.iter_mut().find(|n| n.0 == texture.object) {
                                Some(named) => named.1 = left_in,
                                None => into.whole_named.push((texture.object, left_in)),
                            }
                        } else {
                            into.range_named.push(texture.object);
                        }
                    }
                    into.texture(texture, compute);
                }
            }
            Entries::Broken | Entries::Unknown => {
                #[cfg(feature = "diagnostics")]
                tallies::group_unread();
                into.push(FULL, compute);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        drop(tally);
        tallies::call_read(into);
    }
}

/// A title list can have neighbors in one ExecuteCommandLists call even
/// when it is closed natively. NONE promises an endpoint of that entire
/// scope (#1417), which recording cannot guarantee. Use the same per-texture
/// sync as merged replay for NO_ACCESS endpoints only. Leave split barriers,
/// layouts, discard flags, subresources and actual access masks untouched.
pub(super) fn prepare_for_batch(barrier: &mut TextureBarrier) {
    if (barrier.sync_before | barrier.sync_after) & sync::SPLIT != 0 {
        return;
    }
    barrier.sanitize_for_merge(
        barrier.access_before == access::NO_ACCESS,
        barrier.access_after == access::NO_ACCESS,
    );
}

/// Title call `(count, at)` on `list`: read, its execute-indirect orders
/// widened for the clamp, its globals fitted (and coalesced when asked),
/// then recorded as one `Barrier` call of the globals and the texture
/// barriers (none when nothing is left), with the copies of depth twins
/// ahead of and behind it. The list is told what each entry says of its
/// texture. Returns whether a global orders execute-indirect behind it.
pub(crate) fn title_groups(list: &HostList, count: u32, at: *const u8) -> bool {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Translation> = Default::default();
    }
    let compute = list.is_compute_type();
    let track_buffer_global_ids = !pegasus_framegraph::scoped_barriers_enabled()
        && pegasus_framegraph::dag_wave_pack_enabled()
        && list.coalesce.is_stream_capturing();
    SCRATCH.with_borrow_mut(|call| {
        read_with(count, at, call, compute, track_buffer_global_ids);
        call.widen();
        call.dedup_buffers(compute);
        call.fit_globals();
        let prune = crate::perf_flags::opt_prune_redundant_barriers();
        // `prune_zero_work_barriers` strictly subsumes `coalesce` on all eligible title globals;
        // only run legacy `coalesce` when `opt_barrier_diet` is enabled without pruning.
        if crate::perf_flags::opt_barrier_diet() && !prune {
            call.coalesce();
        }
        // Record every title-named texture in `list.named` / `list.entries` strictly BEFORE
        // pruning so no texture is ever dropped from cross-queue ordering (`QueueReach`),
        // host layout tracking (`HostTexture::stated`), or lifetime retention, and `textures`
        // and `tells` are guaranteed 1:1 aligned.
        debug_assert_eq!(call.textures.len(), call.tells.len());
        for (barrier, &(place, writes)) in call.textures.iter().zip(&call.tells) {
            list.stated(
                &call.hosts[place],
                barrier.range,
                barrier.layout_after,
                writes,
            );
        }
        if prune {
            call.prune_zero_work_barriers();
        }
        debug_assert_eq!(call.textures.len(), call.tells.len());
        #[cfg(feature = "diagnostics")]
        super::diag::title_call(list, count, at, call);
        for barrier in &mut call.textures {
            // Before the native, stream and folded paths copy this payload.
            prepare_for_batch(barrier);
        }
        if !call.twin_copies.is_empty() {
            list.mark_non_pure_barrier();
        }
        for copy in call.twin_copies.iter().filter(|c| !c.entering) {
            list.twin_out(&call.hosts[copy.host], &copy.twin, copy.range);
        }
        if !call.globals.is_empty() || !call.buffers.is_empty() || !call.textures.is_empty() {
            if !call.globals.is_empty() || !call.buffers.is_empty() {
                list.barrier_recorded();
            }
            for res in &call.buffer_hosts {
                list.keep_barrier_buffer(res);
            }
            if list.records_for_title()
                && call.twin_copies.is_empty()
                && crate::perf_flags::opt_coalesce_lists()
                && !crate::pix::capturing()
            {
                list.capture_coalesce_barriers_all(
                    &call.globals,
                    &call.buffer_hosts,
                    &call.buffers,
                    &call.textures,
                );
            }
            let bg_targets: &[crate::shadow::BarrierTargetId] = if call.pure_buffer_global
                && call.globals.len() == 1
                && call.buffers.is_empty()
                && call.textures.is_empty()
                && call.twin_copies.is_empty()
                && !call.buffer_global_targets.is_empty()
            {
                &call.buffer_global_targets
            } else {
                &[]
            };
            #[cfg(feature = "diagnostics")]
            crate::passes::by(super::diag::tallies::SITE_TITLE);
            if !list.coalesce.push_enhanced_barrier_tagged(
                list,
                &call.globals,
                &call.buffer_hosts,
                &call.buffers,
                &call.textures,
                bg_targets,
            ) {
                list.record_native_barriers(&call.globals, &call.buffers, &call.textures);
            }
            #[cfg(feature = "diagnostics")]
            super::diag::recorded(list, super::diag::tallies::SITE_TITLE);
        }
        for copy in call.twin_copies.iter().filter(|c| c.entering) {
            list.twin_in(&call.hosts[copy.host], &copy.twin, copy.range);
        }
        // The list holds the host textures (`HostList::stated`) and buffer hosts
        // (`HostList::keep_barrier_buffer`) from here.
        call.buffers.clear();
        call.buffer_hosts.clear();
        call.textures.clear();
        call.hosts.clear();
        call.twin_copies.clear();
        call.buffer_global_targets.clear();
        call.orders_indirect
    })
}

/// A legacy `ResourceBarrier` transition of the title's on title texture
/// `texture`, of one subresource or all (`u32::MAX`), from state
/// `state_before` to `state_after`: recorded as the title entry it stands for, between the layouts
/// the specification gives the two states, after all work and with any
/// access. A title texture is moved by enhanced barriers only.
pub(crate) fn title_transition(
    list: &HostList,
    texture: usize,
    subresource: u32,
    state_before: u32,
    state_after: u32,
) {
    let entry = TextureEntry {
        stages: [sync::ALL; 2],
        accesses: [access::COMMON; 2],
        layouts: [
            super::tables::state_layout(state_before),
            super::tables::state_layout(state_after),
        ],
        object: texture,
        range: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        tail: 0,
    };
    let group = Group {
        kind: TEXTURE_GROUP,
        len: 1,
        entries: std::ptr::from_ref(&entry).cast(),
    };
    title_groups(list, 1, (&raw const group).cast());
}
