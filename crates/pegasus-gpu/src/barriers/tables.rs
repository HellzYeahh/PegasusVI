//! The enhanced-barrier values, and how a title value becomes a host one.
//!
//! The values are D3D12's own, taken from the `windows` crate so that no
//! number is written twice; the one value D3D12 lacks is the console's
//! layout for a back buffer that is with the display.
//!
//! Three questions are answered here, all by pure functions:
//! - which host layout, access and sync stand for one side of a title
//!   texture entry ([`side`], [`host_layout`]);
//! - which layout a legacy resource state stands for ([`state_layout`]),
//!   and which accesses a host layout already holds ([`holds`]);
//! - what a barrier becomes on a hardware compute list, whose queue knows
//!   no graphics stage, layout or access ([`compute_sync`] and the rest).

use windows::Win32::Graphics::Direct3D12 as d3d;

/// `D3D12_BARRIER_SYNC` bits.
pub(crate) mod sync {
    use super::d3d;
    const fn bits(value: d3d::D3D12_BARRIER_SYNC) -> u32 {
        value.0 as u32
    }
    pub(crate) const NONE: u32 = bits(d3d::D3D12_BARRIER_SYNC_NONE);
    pub(crate) const ALL: u32 = bits(d3d::D3D12_BARRIER_SYNC_ALL);
    pub(crate) const DRAW: u32 = bits(d3d::D3D12_BARRIER_SYNC_DRAW);
    pub(crate) const INDEX_INPUT: u32 = bits(d3d::D3D12_BARRIER_SYNC_INDEX_INPUT);
    pub(crate) const VERTEX_SHADING: u32 = bits(d3d::D3D12_BARRIER_SYNC_VERTEX_SHADING);
    pub(crate) const PIXEL_SHADING: u32 = bits(d3d::D3D12_BARRIER_SYNC_PIXEL_SHADING);
    pub(crate) const DEPTH_STENCIL: u32 = bits(d3d::D3D12_BARRIER_SYNC_DEPTH_STENCIL);
    pub(crate) const RENDER_TARGET: u32 = bits(d3d::D3D12_BARRIER_SYNC_RENDER_TARGET);
    pub(crate) const COMPUTE_SHADING: u32 = bits(d3d::D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    pub(crate) const RAYTRACING: u32 = bits(d3d::D3D12_BARRIER_SYNC_RAYTRACING);
    pub(crate) const COPY: u32 = bits(d3d::D3D12_BARRIER_SYNC_COPY);
    pub(crate) const RESOLVE: u32 = bits(d3d::D3D12_BARRIER_SYNC_RESOLVE);
    pub(crate) const EXECUTE_INDIRECT: u32 = bits(d3d::D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
    pub(crate) const ALL_SHADING: u32 = bits(d3d::D3D12_BARRIER_SYNC_ALL_SHADING);
    pub(crate) const NON_PIXEL_SHADING: u32 = bits(d3d::D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);
    pub(crate) const RTAS_POSTBUILD: u32 =
        bits(d3d::D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO);
    pub(crate) const CLEAR_UAV: u32 = bits(d3d::D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW);
    pub(crate) const RTAS_BUILD: u32 =
        bits(d3d::D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE);
    pub(crate) const RTAS_COPY: u32 =
        bits(d3d::D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE);
    pub(crate) const SPLIT: u32 = bits(d3d::D3D12_BARRIER_SYNC_SPLIT);
}

/// `D3D12_BARRIER_ACCESS` bits. COMMON is no bit: any access.
pub(crate) mod access {
    use super::d3d;
    const fn bits(value: d3d::D3D12_BARRIER_ACCESS) -> u32 {
        value.0 as u32
    }
    pub(crate) const COMMON: u32 = bits(d3d::D3D12_BARRIER_ACCESS_COMMON);
    pub(crate) const VERTEX_BUFFER: u32 = bits(d3d::D3D12_BARRIER_ACCESS_VERTEX_BUFFER);
    pub(crate) const CONSTANT_BUFFER: u32 = bits(d3d::D3D12_BARRIER_ACCESS_CONSTANT_BUFFER);
    pub(crate) const INDEX_BUFFER: u32 = bits(d3d::D3D12_BARRIER_ACCESS_INDEX_BUFFER);
    pub(crate) const RENDER_TARGET: u32 = bits(d3d::D3D12_BARRIER_ACCESS_RENDER_TARGET);
    pub(crate) const UNORDERED_ACCESS: u32 = bits(d3d::D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    pub(crate) const DEPTH_WRITE: u32 = bits(d3d::D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE);
    pub(crate) const DEPTH_READ: u32 = bits(d3d::D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ);
    pub(crate) const SHADER_RESOURCE: u32 = bits(d3d::D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    #[cfg(feature = "diagnostics")]
    pub(crate) const STREAM_OUTPUT: u32 = bits(d3d::D3D12_BARRIER_ACCESS_STREAM_OUTPUT);
    pub(crate) const INDIRECT_ARGUMENT: u32 = bits(d3d::D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
    pub(crate) const COPY_DEST: u32 = bits(d3d::D3D12_BARRIER_ACCESS_COPY_DEST);
    pub(crate) const COPY_SOURCE: u32 = bits(d3d::D3D12_BARRIER_ACCESS_COPY_SOURCE);
    pub(crate) const RESOLVE_DEST: u32 = bits(d3d::D3D12_BARRIER_ACCESS_RESOLVE_DEST);
    pub(crate) const RESOLVE_SOURCE: u32 = bits(d3d::D3D12_BARRIER_ACCESS_RESOLVE_SOURCE);
    pub(crate) const RTAS_READ: u32 =
        bits(d3d::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ);
    pub(crate) const RTAS_WRITE: u32 =
        bits(d3d::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE);
    pub(crate) const SHADING_RATE: u32 = bits(d3d::D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE);
    pub(crate) const NO_ACCESS: u32 = bits(d3d::D3D12_BARRIER_ACCESS_NO_ACCESS);
}

// Compile-time parity check between `pegasus-framegraph::hazard` bit constants and
// the `windows` crate's D3D12 Enhanced Barrier enums.
const _FRAMEGRAPH_BITS: () = {
    use pegasus_framegraph::hazard::{access as fg_a, sync as fg_s};
    assert!(sync::NONE == fg_s::NONE);
    assert!(sync::ALL == fg_s::ALL);
    assert!(sync::DRAW == fg_s::DRAW);
    assert!(sync::INDEX_INPUT == fg_s::INDEX_INPUT);
    assert!(sync::VERTEX_SHADING == fg_s::VERTEX_SHADING);
    assert!(sync::PIXEL_SHADING == fg_s::PIXEL_SHADING);
    assert!(sync::DEPTH_STENCIL == fg_s::DEPTH_STENCIL);
    assert!(sync::RENDER_TARGET == fg_s::RENDER_TARGET);
    assert!(sync::COMPUTE_SHADING == fg_s::COMPUTE_SHADING);
    assert!(sync::RAYTRACING == fg_s::RAYTRACING);
    assert!(sync::COPY == fg_s::COPY);
    assert!(sync::RESOLVE == fg_s::RESOLVE);
    assert!(sync::EXECUTE_INDIRECT == fg_s::EXECUTE_INDIRECT);
    assert!(sync::ALL_SHADING == fg_s::ALL_SHADING);
    assert!(sync::NON_PIXEL_SHADING == fg_s::NON_PIXEL_SHADING);
    assert!(sync::RTAS_POSTBUILD == fg_s::RTAS_POSTBUILD);
    assert!(sync::CLEAR_UAV == fg_s::CLEAR_UAV);
    assert!(sync::RTAS_BUILD == fg_s::RTAS_BUILD);
    assert!(sync::RTAS_COPY == fg_s::RTAS_COPY);
    assert!(sync::SPLIT == fg_s::SPLIT);
    assert!(d3d::D3D12_BARRIER_SYNC_VIDEO_DECODE.0 as u32 == fg_s::VIDEO_DECODE);
    assert!(d3d::D3D12_BARRIER_SYNC_VIDEO_PROCESS.0 as u32 == fg_s::VIDEO_PROCESS);
    assert!(d3d::D3D12_BARRIER_SYNC_VIDEO_ENCODE.0 as u32 == fg_s::VIDEO_ENCODE);

    assert!(access::COMMON == fg_a::COMMON);
    assert!(access::VERTEX_BUFFER == fg_a::VERTEX_BUFFER);
    assert!(access::CONSTANT_BUFFER == fg_a::CONSTANT_BUFFER);
    assert!(access::INDEX_BUFFER == fg_a::INDEX_BUFFER);
    assert!(access::RENDER_TARGET == fg_a::RENDER_TARGET);
    assert!(access::UNORDERED_ACCESS == fg_a::UNORDERED_ACCESS);
    assert!(access::DEPTH_WRITE == fg_a::DEPTH_WRITE);
    assert!(access::DEPTH_READ == fg_a::DEPTH_READ);
    assert!(access::SHADER_RESOURCE == fg_a::SHADER_RESOURCE);
    assert!(d3d::D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0 as u32 == fg_a::STREAM_OUTPUT);
    assert!(access::INDIRECT_ARGUMENT == fg_a::INDIRECT_ARGUMENT);
    assert!(access::COPY_DEST == fg_a::COPY_DEST);
    assert!(access::COPY_SOURCE == fg_a::COPY_SOURCE);
    assert!(access::RESOLVE_DEST == fg_a::RESOLVE_DEST);
    assert!(access::RESOLVE_SOURCE == fg_a::RESOLVE_SOURCE);
    assert!(access::RTAS_READ == fg_a::RTAS_READ);
    assert!(access::RTAS_WRITE == fg_a::RTAS_WRITE);
    assert!(access::SHADING_RATE == fg_a::SHADING_RATE);
    assert!(d3d::D3D12_BARRIER_ACCESS_VIDEO_DECODE_READ.0 as u32 == fg_a::VIDEO_DECODE_READ);
    assert!(d3d::D3D12_BARRIER_ACCESS_VIDEO_DECODE_WRITE.0 as u32 == fg_a::VIDEO_DECODE_WRITE);
    assert!(d3d::D3D12_BARRIER_ACCESS_VIDEO_PROCESS_READ.0 as u32 == fg_a::VIDEO_PROCESS_READ);
    assert!(d3d::D3D12_BARRIER_ACCESS_VIDEO_PROCESS_WRITE.0 as u32 == fg_a::VIDEO_PROCESS_WRITE);
    assert!(d3d::D3D12_BARRIER_ACCESS_VIDEO_ENCODE_READ.0 as u32 == fg_a::VIDEO_ENCODE_READ);
    assert!(d3d::D3D12_BARRIER_ACCESS_VIDEO_ENCODE_WRITE.0 as u32 == fg_a::VIDEO_ENCODE_WRITE);
    assert!(access::NO_ACCESS == fg_a::NO_ACCESS);
};

/// `D3D12_BARRIER_LAYOUT` values, and the console's displayed layout.
pub(crate) mod layout {
    use super::d3d;
    const fn value(layout: d3d::D3D12_BARRIER_LAYOUT) -> u32 {
        layout.0 as u32
    }
    pub(crate) const UNDEFINED: u32 = value(d3d::D3D12_BARRIER_LAYOUT_UNDEFINED);
    pub(crate) const COMMON: u32 = value(d3d::D3D12_BARRIER_LAYOUT_COMMON);
    pub(crate) const GENERIC_READ: u32 = value(d3d::D3D12_BARRIER_LAYOUT_GENERIC_READ);
    pub(crate) const RENDER_TARGET: u32 = value(d3d::D3D12_BARRIER_LAYOUT_RENDER_TARGET);
    pub(crate) const UNORDERED_ACCESS: u32 = value(d3d::D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    pub(crate) const DEPTH_WRITE: u32 = value(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    pub(crate) const DEPTH_READ: u32 = value(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ);
    pub(crate) const SHADER_RESOURCE: u32 = value(d3d::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    pub(crate) const COPY_SOURCE: u32 = value(d3d::D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    pub(crate) const COPY_DEST: u32 = value(d3d::D3D12_BARRIER_LAYOUT_COPY_DEST);
    pub(crate) const RESOLVE_SOURCE: u32 = value(d3d::D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE);
    pub(crate) const RESOLVE_DEST: u32 = value(d3d::D3D12_BARRIER_LAYOUT_RESOLVE_DEST);
    pub(crate) const SHADING_RATE: u32 = value(d3d::D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE);
    pub(crate) const DIRECT_COMMON: u32 = value(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON);
    pub(crate) const DIRECT_READ: u32 = value(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ);
    pub(crate) const DIRECT_UNORDERED: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS);
    pub(crate) const DIRECT_SHADER: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE);
    pub(crate) const DIRECT_COPY_SOURCE: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE);
    pub(crate) const DIRECT_COPY_DEST: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST);
    pub(crate) const COMPUTE_COMMON: u32 = value(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON);
    pub(crate) const COMPUTE_READ: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ);
    pub(crate) const COMPUTE_UNORDERED: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS);
    pub(crate) const COMPUTE_SHADER: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE);
    pub(crate) const COMPUTE_COPY_SOURCE: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE);
    pub(crate) const COMPUTE_COPY_DEST: u32 =
        value(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST);
    /// The console's layout of a back buffer handed to the display (its
    /// resource state 22). D3D12 has no such layout.
    pub(crate) const DISPLAYED: u32 = 31;
}

/// A set of layouts below 32, one bit each: what [`holds`] and
/// [`written_layout`] look layouts up in.
const fn layout_set(members: &[u32]) -> u32 {
    let mut set = 0;
    let mut i = 0;
    while i < members.len() {
        set |= 1 << members[i];
        i += 1;
    }
    set
}

/// Whether `layout` is a member of `set`; UNDEFINED and every value past
/// 31 belong to no set.
fn in_set(set: u32, layout: u32) -> bool {
    layout < 32 && set >> layout & 1 != 0
}

/// The title's sync values: the bits its state-to-sync mapping can give
/// (`gctx_state_code_to_barrier_sync`, 0x144E3A780), which its global
/// barrier ORs together. A value with any other bit is not the title's.
pub(super) const TITLE_SYNCS: u32 = sync::ALL
    | sync::INDEX_INPUT
    | sync::VERTEX_SHADING
    | sync::PIXEL_SHADING
    | sync::DEPTH_STENCIL
    | sync::RENDER_TARGET
    | sync::COMPUTE_SHADING
    | sync::COPY
    | sync::RESOLVE
    | sync::EXECUTE_INDIRECT
    | sync::ALL_SHADING;

/// The title's access values (`gctx_state_code_to_barrier_access`,
/// 0x144E3A820); NO_ACCESS is the title's only alone.
pub(super) const TITLE_ACCESSES: u32 = access::VERTEX_BUFFER
    | access::CONSTANT_BUFFER
    | access::INDEX_BUFFER
    | access::RENDER_TARGET
    | access::UNORDERED_ACCESS
    | access::DEPTH_WRITE
    | access::DEPTH_READ
    | access::SHADER_RESOURCE
    | access::INDIRECT_ARGUMENT
    | access::COPY_DEST
    | access::COPY_SOURCE
    | access::RESOLVE_DEST
    | access::RESOLVE_SOURCE
    | access::SHADING_RATE;

/// For each texture layout that no other one contains, the accesses it is
/// compatible with on a direct queue (the specification's layout access
/// compatibility table): COMMON, GENERIC_READ, RENDER_TARGET, depth write
/// (which also reads), RESOLVE_DEST. A global barrier changes no layout,
/// so the texture accesses it names must all fit one of these.
pub(super) const LAYOUT_ACCESSES: [u32; 5] = [
    access::SHADER_RESOURCE | access::COPY_DEST | access::COPY_SOURCE | access::UNORDERED_ACCESS,
    access::SHADER_RESOURCE
        | access::COPY_SOURCE
        | access::DEPTH_READ
        | access::RESOLVE_SOURCE
        | access::SHADING_RATE,
    access::RENDER_TARGET,
    access::DEPTH_WRITE | access::DEPTH_READ,
    access::RESOLVE_DEST,
];

/// The accesses some texture layout holds; the others are a buffer's.
pub(super) const TEXTURE_ACCESSES: u32 = {
    let mut all = 0;
    let mut i = 0;
    while i < LAYOUT_ACCESSES.len() {
        all |= LAYOUT_ACCESSES[i];
        i += 1;
    }
    all
};

/// The title layouts that write a texture: render target, unordered
/// access, depth write, copy and resolve destination, and the queue
/// specific layouts of these. An entry that ends in one tells the list
/// the texture is written there (`crate::host::HostList::stated`).
pub(super) fn written_layout(layout_after: u32) -> bool {
    const WRITES: u32 = layout_set(&[
        layout::RENDER_TARGET,
        layout::UNORDERED_ACCESS,
        layout::DEPTH_WRITE,
        layout::COPY_DEST,
        layout::RESOLVE_DEST,
        layout::DIRECT_UNORDERED,
        layout::DIRECT_COPY_DEST,
        layout::COMPUTE_UNORDERED,
        layout::COMPUTE_COPY_DEST,
    ]);
    in_set(WRITES, layout_after)
}

/// The host layout of a title layout. Two differ: the displayed back
/// buffer is in the common layout, where the layer reads the frame from it
/// (`crate::host` `present`); a depth texture the title gives unordered
/// access is in the common layout too, since its shaders write a colour
/// twin and the copies between the two need it there. A shader-resource
/// layout becomes GENERIC_READ, so that the layer's copies may read what
/// the title's shaders read.
pub(super) fn host_layout(title_layout: u32, depth_unordered: bool) -> u32 {
    match title_layout {
        layout::DISPLAYED => layout::COMMON,
        layout::UNORDERED_ACCESS if depth_unordered => layout::COMMON,
        layout::SHADER_RESOURCE => layout::GENERIC_READ,
        other => other,
    }
}

/// `sync` widened by the copy stage, unless it is ALL (which stands alone)
/// or NONE (which goes with no access).
fn and_copies(sync_bits: u32) -> u32 {
    if sync_bits == sync::NONE || sync_bits & sync::ALL != 0 {
        sync_bits
    } else {
        sync_bits | sync::COPY
    }
}

/// One side (before or after) of a title texture entry on the host:
/// `(layout, access, sync)` for the title's `(layout, access, sync)`.
///
/// - The layout is [`host_layout`]'s.
/// - The displayed back buffer is used with any access, after all work.
/// - A depth texture in unordered access is used with any access, and the
///   copy stage joins the sync: the twin's copies happen there.
/// - A shader read in a read layout also reads as a copy source, with the
///   copy stage: no list can bracket such a read, since none knows the
///   layout a texture has at its start.
///
/// Last, the sync is made legal: ALL stands alone, and NONE only goes with
/// NO_ACCESS (a title value that breaks either is widened to ALL).
pub(super) fn side(
    title_layout: u32,
    title_access: u32,
    title_sync: u32,
    depth_unordered: bool,
) -> (u32, u32, u32) {
    let host = host_layout(title_layout, depth_unordered);
    let none = title_access == access::NO_ACCESS;
    let (granted, stages) = match title_layout {
        layout::DISPLAYED => (access::COMMON, sync::ALL),
        layout::UNORDERED_ACCESS if depth_unordered && !none => {
            (access::COMMON, and_copies(title_sync))
        }
        layout::SHADER_RESOURCE | layout::GENERIC_READ | layout::DIRECT_READ
            if !none && title_access & access::SHADER_RESOURCE != 0 =>
        {
            (title_access | access::COPY_SOURCE, and_copies(title_sync))
        }
        _ => (title_access, title_sync),
    };
    let legal = if stages & sync::ALL != 0 || (stages == sync::NONE && granted != access::NO_ACCESS)
    {
        sync::ALL
    } else {
        stages
    };
    (host, granted, legal)
}

/// The host layout a title texture is created in, for the layout the title
/// creates it in. One created in no layout (a member of the title's alias
/// pool) is made in the common layout: its first barrier leaves UNDEFINED,
/// and any layout may be left that way.
pub(crate) fn made_in(title_layout: u32, depth_unordered: bool) -> u32 {
    match host_layout(title_layout, depth_unordered) {
        layout::UNDEFINED => layout::COMMON,
        host => host,
    }
}

/// Legacy resource states, as `crate::host::texture_state` leaves them.
mod state {
    pub(super) const COMMON: u32 = 0;
    pub(super) const RENDER_TARGET: u32 = 0x4;
    pub(super) const UNORDERED_ACCESS: u32 = 0x8;
    pub(super) const DEPTH_WRITE: u32 = 0x10;
    pub(super) const DEPTH_READ: u32 = 0x20;
    pub(super) const NON_PIXEL_SHADER: u32 = 0x40;
    pub(super) const PIXEL_SHADER: u32 = 0x80;
    pub(super) const COPY_DEST: u32 = 0x400;
    pub(super) const COPY_SOURCE: u32 = 0x800;
    pub(super) const RESOLVE_DEST: u32 = 0x1000;
    pub(super) const RESOLVE_SOURCE: u32 = 0x2000;
    pub(super) const SHADING_RATE: u32 = 0x100_0000;
}

/// The layout the enhanced barriers specification gives a texture created
/// in legacy state `title_state`.
pub(crate) fn state_layout(title_state: u32) -> u32 {
    const SHADERS: u32 = state::NON_PIXEL_SHADER | state::PIXEL_SHADER;
    let texture = crate::host::texture_state(title_state);
    match texture {
        state::COMMON => layout::COMMON,
        state::RENDER_TARGET => layout::RENDER_TARGET,
        state::UNORDERED_ACCESS => layout::UNORDERED_ACCESS,
        state::DEPTH_WRITE => layout::DEPTH_WRITE,
        state::DEPTH_READ => layout::DEPTH_READ,
        state::NON_PIXEL_SHADER | state::PIXEL_SHADER | SHADERS => layout::SHADER_RESOURCE,
        state::COPY_DEST => layout::COPY_DEST,
        state::COPY_SOURCE => layout::COPY_SOURCE,
        state::RESOLVE_DEST => layout::RESOLVE_DEST,
        state::RESOLVE_SOURCE => layout::RESOLVE_SOURCE,
        state::SHADING_RATE => layout::SHADING_RATE,
        // A mix of read states. With the depth read among them only the
        // direct queue's read layout holds it, and every host queue is a
        // direct one.
        mix if mix & state::DEPTH_READ != 0 => layout::DIRECT_READ,
        _ => layout::GENERIC_READ,
    }
}

/// Whether host layout `host` already allows `wanted` (COPY_SOURCE,
/// COPY_DEST or SHADER_RESOURCE; any other access is allowed by none
/// here), by the specification's layout access compatibility table.
pub(super) fn holds(host: u32, wanted: u32) -> bool {
    const SHADER_READS: u32 = layout_set(&[
        layout::COMMON,
        layout::GENERIC_READ,
        layout::SHADER_RESOURCE,
        layout::DIRECT_COMMON,
        layout::DIRECT_READ,
        layout::DIRECT_SHADER,
        layout::COMPUTE_COMMON,
        layout::COMPUTE_READ,
        layout::COMPUTE_SHADER,
    ]);
    const COPY_READS: u32 = layout_set(&[
        layout::COMMON,
        layout::GENERIC_READ,
        layout::COPY_SOURCE,
        layout::DIRECT_COMMON,
        layout::DIRECT_READ,
        layout::DIRECT_COPY_SOURCE,
        layout::COMPUTE_COMMON,
        layout::COMPUTE_READ,
        layout::COMPUTE_COPY_SOURCE,
    ]);
    const COPY_WRITES: u32 = layout_set(&[
        layout::COMMON,
        layout::COPY_DEST,
        layout::DIRECT_COMMON,
        layout::DIRECT_COPY_DEST,
        layout::COMPUTE_COMMON,
        layout::COMPUTE_COPY_DEST,
    ]);
    let set = match wanted {
        access::SHADER_RESOURCE => SHADER_READS,
        access::COPY_SOURCE => COPY_READS,
        access::COPY_DEST => COPY_WRITES,
        _ => 0,
    };
    in_set(set, host)
}

impl super::GlobalBarrier {
    /// Can this already translated global stand for an adjacent one in the same
    /// recording? Restrict both to ordinary waits valid on direct and compute
    /// lists. In particular FULL can be a pipeline sync or an unknown fallback.
    /// NONE, SPLIT, COMMON, NO_ACCESS and unrecognized bits must survive intact.
    pub(crate) fn covers_adjacent(&self, other: &Self) -> bool {
        fn covers(stage: u32, outer: u32, inner: u32) -> bool {
            let allowed = match stage {
                sync::COMPUTE_SHADING => access::UNORDERED_ACCESS | access::SHADER_RESOURCE,
                sync::COPY => access::COPY_SOURCE | access::COPY_DEST,
                sync::EXECUTE_INDIRECT => access::INDIRECT_ARGUMENT,
                _ => return false,
            };
            // A nonempty subset of a known mask is itself known and nonempty.
            inner != access::COMMON && outer & !allowed == 0 && inner & !outer == 0
        }

        self.sync_before == other.sync_before
            && self.sync_after == other.sync_after
            && covers(self.sync_before, self.access_before, other.access_before)
            && covers(self.sync_after, self.access_after, other.access_after)
    }
}

// What a compute queue knows.

/// The sync bits a compute list may name.
const COMPUTE_STAGES: u32 = sync::ALL
    | sync::COMPUTE_SHADING
    | sync::RAYTRACING
    | sync::COPY
    | sync::EXECUTE_INDIRECT
    | sync::RTAS_POSTBUILD
    | sync::CLEAR_UAV
    | sync::RTAS_BUILD
    | sync::RTAS_COPY
    | sync::SPLIT;

/// The graphics stages, which a compute list replaces by its shading.
const GRAPHICS_STAGES: u32 = sync::DRAW
    | sync::VERTEX_SHADING
    | sync::PIXEL_SHADING
    | sync::DEPTH_STENCIL
    | sync::RENDER_TARGET;

/// The sync bits of `stages` a compute list may name. Shading of every
/// kind becomes compute and ray tracing shading, shading of all but pixels
/// compute shading. When nothing legal is left: graphics stages become
/// compute shading; otherwise ALL, except that a sync of index input or
/// resolve alone with no access becomes NONE.
pub(crate) fn compute_sync(stages: u32, accesses: u32) -> u32 {
    if stages == sync::NONE {
        return sync::NONE;
    }
    if stages & sync::ALL != 0 {
        return sync::ALL;
    }
    let shading = if stages & sync::ALL_SHADING != 0 {
        sync::COMPUTE_SHADING | sync::RAYTRACING
    } else if stages & sync::NON_PIXEL_SHADING != 0 {
        sync::COMPUTE_SHADING
    } else {
        0
    };
    let legal = stages & COMPUTE_STAGES | shading;
    if legal != 0 {
        legal
    } else if stages & GRAPHICS_STAGES != 0 {
        sync::COMPUTE_SHADING
    } else if accesses == access::NO_ACCESS && stages & (sync::INDEX_INPUT | sync::RESOLVE) != 0 {
        sync::NONE
    } else {
        sync::ALL
    }
}

/// The access bits of `accesses` a compute list may name for a texture or
/// a buffer (none left: any access). No access where the sync is NONE.
pub(crate) fn compute_access(stages: u32, accesses: u32, texture: bool) -> u32 {
    const TEXTURE: u32 = access::UNORDERED_ACCESS
        | access::SHADER_RESOURCE
        | access::COPY_DEST
        | access::COPY_SOURCE;
    const BUFFER: u32 = TEXTURE
        | access::CONSTANT_BUFFER
        | access::INDIRECT_ARGUMENT
        | access::RTAS_READ
        | access::RTAS_WRITE;
    if stages == sync::NONE || accesses == access::NO_ACCESS {
        access::NO_ACCESS
    } else {
        // (What is left of COMMON, or of nothing legal, is COMMON.)
        accesses & if texture { TEXTURE } else { BUFFER }
    }
}

/// The layout a compute list may use for `host`: the direct queue's and
/// the graphics layouts become their nearest common or read layout.
pub(crate) fn compute_layout(asked: u32) -> u32 {
    match asked {
        layout::UNDEFINED
        | layout::COMMON
        | layout::GENERIC_READ
        | layout::UNORDERED_ACCESS
        | layout::SHADER_RESOURCE
        | layout::COPY_SOURCE
        | layout::COPY_DEST
        | layout::COMPUTE_COMMON..=layout::COMPUTE_COPY_DEST => asked,
        layout::DEPTH_READ
        | layout::RESOLVE_SOURCE
        | layout::SHADING_RATE
        | layout::DIRECT_READ => layout::GENERIC_READ,
        layout::DIRECT_UNORDERED => layout::UNORDERED_ACCESS,
        layout::DIRECT_SHADER => layout::SHADER_RESOURCE,
        layout::DIRECT_COPY_SOURCE => layout::COPY_SOURCE,
        layout::DIRECT_COPY_DEST => layout::COPY_DEST,
        // Render target, depth write, resolve destination, the direct
        // queue's common layout and anything unknown.
        _ => layout::COMMON,
    }
}

/// `(sync, access)` of one side of a compute list's texture barrier, with
/// the access cut to what `host` (a compute-legal layout) allows. UNDEFINED
/// holds nothing and is entered and left with no sync.
pub(super) fn fit_to_layout(host: u32, stages: u32, accesses: u32) -> (u32, u32) {
    if host == layout::UNDEFINED {
        return (sync::NONE, access::NO_ACCESS);
    }
    if stages == sync::NONE || accesses == access::NO_ACCESS {
        return (stages, access::NO_ACCESS);
    }
    let allowed = match host {
        layout::COMMON | layout::COMPUTE_COMMON => {
            access::UNORDERED_ACCESS
                | access::SHADER_RESOURCE
                | access::COPY_DEST
                | access::COPY_SOURCE
        }
        layout::GENERIC_READ | layout::COMPUTE_READ => {
            access::SHADER_RESOURCE | access::COPY_SOURCE
        }
        layout::UNORDERED_ACCESS | layout::COMPUTE_UNORDERED => access::UNORDERED_ACCESS,
        layout::SHADER_RESOURCE | layout::COMPUTE_SHADER => access::SHADER_RESOURCE,
        layout::COPY_SOURCE | layout::COMPUTE_COPY_SOURCE => access::COPY_SOURCE,
        layout::COPY_DEST | layout::COMPUTE_COPY_DEST => access::COPY_DEST,
        _ => 0,
    };
    // (Nothing allowed left, or COMMON asked: COMMON.)
    (stages, accesses & allowed)
}
