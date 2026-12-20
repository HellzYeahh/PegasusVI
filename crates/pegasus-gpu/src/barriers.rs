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

/// The accesses and layouts other modules name.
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
    fn d3d12_takes(&self) -> bool {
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
        let g = GlobalBarrier::between(stages, accesses);
        let g = if compute { g.for_compute() } else { g };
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
        let list_id = into.as_raw() as usize;
        for barrier in textures {
            named::note("recorded", barrier, None, list_id);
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
    record(list.d3d_list_v7(), &[barrier], &[]);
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

/// Scoped enhanced buffer barrier before a card-side copy touching `buffers`.
pub(crate) fn copy_buffers_before(list: &HostList, buffers: &[&ID3D12Resource]) {
    if buffers.is_empty() {
        return;
    }
    if buffers.len() <= INLINE_SCOPED_BARRIERS {
        let mut entries = [(
            buffers[0],
            [sync::ALL, sync::COPY],
            [access::COMMON, access::COMMON],
        ); INLINE_SCOPED_BARRIERS];
        for (dst, &res) in entries.iter_mut().zip(buffers) {
            dst.0 = res;
        }
        emit_scoped_buffers(list, OwnWait::AheadOfCopy, &entries[..buffers.len()]);
        return;
    }
    let entries: Vec<(&ID3D12Resource, [u32; 2], [u32; 2])> = buffers
        .iter()
        .map(|&res| {
            (
                res,
                [sync::ALL, sync::COPY],
                [access::COMMON, access::COMMON],
            )
        })
        .collect();
    emit_scoped_buffers(list, OwnWait::AheadOfCopy, &entries);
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

/// Scoped enhanced buffer barrier after a card-side copy: synchronizes `dst_buffers`
/// (`COPY_DEST -> ALL/COMMON`, ensuring shader SRV/UAV/indirect/4-byte counter reads see
/// the copy) and `src_buffers` (`COPY_SOURCE -> ALL/COMMON`).
pub(crate) fn copy_buffers_after(
    list: &HostList,
    dst_buffers: &[&ID3D12Resource],
    src_buffers: &[&ID3D12Resource],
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
        let mut entries =
            [(first, [sync::COPY, sync::ALL], [0u32, access::COMMON]); INLINE_SCOPED_BARRIERS];
        let mut idx = 0usize;
        for &dst in dst_buffers {
            entries[idx] = (
                dst,
                [sync::COPY, sync::ALL],
                [access::COPY_DEST, access::COMMON],
            );
            idx += 1;
        }
        for &src in src_buffers {
            entries[idx] = (
                src,
                [sync::COPY, sync::ALL],
                [access::COPY_SOURCE, access::COMMON],
            );
            idx += 1;
        }
        emit_scoped_buffers(list, OwnWait::BehindCopy, &entries[..total]);
        return;
    }
    let mut entries = Vec::with_capacity(total);
    for &dst in dst_buffers {
        entries.push((
            dst,
            [sync::COPY, sync::ALL],
            [access::COPY_DEST, access::COMMON],
        ));
    }
    for &src in src_buffers {
        entries.push((
            src,
            [sync::COPY, sync::ALL],
            [access::COPY_SOURCE, access::COMMON],
        ));
    }
    emit_scoped_buffers(list, OwnWait::BehindCopy, &entries);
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
    record(list.d3d_list_v7(), &[barrier], &[]);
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
    record(list.d3d_list_v7(), &[barrier], &[]);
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
    record(title_list.d3d_list_v7(), &[everything], &[]);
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
