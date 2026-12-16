use super::tables::{
    access, compute_access, compute_layout, compute_sync, holds, layout, side, sync,
};
use super::title::Translation;
use super::{FULL, GlobalBarrier, OwnWait, TextureBarrier, WHOLE};

const GRAPHICS_ONLY_SYNC: u32 = sync::DRAW
    | sync::INDEX_INPUT
    | sync::VERTEX_SHADING
    | sync::PIXEL_SHADING
    | sync::DEPTH_STENCIL
    | sync::RENDER_TARGET
    | sync::RESOLVE
    | sync::ALL_SHADING
    | sync::NON_PIXEL_SHADING;
const GRAPHICS_ONLY_ACCESS: u32 = access::VERTEX_BUFFER
    | access::INDEX_BUFFER
    | access::RENDER_TARGET
    | access::DEPTH_WRITE
    | access::DEPTH_READ
    | 0x100 // stream output
    | access::RESOLVE_DEST
    | access::RESOLVE_SOURCE
    | access::SHADING_RATE;

/// A texture barrier with no texture, for the compute translation.
fn texture(stages: [u32; 2], accesses: [u32; 2], layouts: [u32; 2]) -> TextureBarrier {
    TextureBarrier {
        sync_before: stages[0],
        sync_after: stages[1],
        access_before: accesses[0],
        access_after: accesses[1],
        layout_before: layouts[0],
        layout_after: layouts[1],
        texture: std::ptr::null_mut(),
        range: WHOLE,
        flags: 0,
    }
}

#[test]
fn sanitize_sync_strips_graphics_and_maps_shading() {
    assert_eq!(compute_sync(sync::NONE, access::NO_ACCESS), sync::NONE);
    assert_eq!(
        compute_sync(sync::ALL | sync::DRAW, access::COMMON),
        sync::ALL
    );
    assert_eq!(
        compute_sync(sync::ALL_SHADING, access::UNORDERED_ACCESS),
        sync::COMPUTE_SHADING | sync::RAYTRACING
    );
    assert_eq!(
        compute_sync(sync::NON_PIXEL_SHADING, access::SHADER_RESOURCE),
        sync::COMPUTE_SHADING
    );
    assert_eq!(
        compute_sync(sync::PIXEL_SHADING, access::SHADER_RESOURCE),
        sync::COMPUTE_SHADING
    );
    assert_eq!(
        compute_sync(sync::INDEX_INPUT, access::NO_ACCESS),
        sync::NONE
    );
    assert_eq!(
        compute_sync(
            sync::RTAS_BUILD | sync::COPY | sync::DRAW,
            access::RTAS_WRITE
        ),
        sync::RTAS_BUILD | sync::COPY
    );
    assert_eq!(
        compute_sync(sync::ALL_SHADING | sync::COPY, access::COMMON) & GRAPHICS_ONLY_SYNC,
        0
    );
}

#[test]
fn bracket_copy_dest_always_flushes_layout_common_for_same_ecl_reads() {
    // `holds(COMMON, COPY_DEST)` is true for layout compatibility, yet same-ECL
    // `object_send` uploads MUST still emit explicit pre/post copy sync barriers.
    assert!(holds(layout::COMMON, access::COPY_DEST));
    let (into, out) = super::bracket_copy_dest_ranges(&[
        (WHOLE, layout::COMMON),
        (WHOLE, layout::SHADER_RESOURCE),
        (WHOLE, layout::COPY_DEST),
    ]);
    assert_eq!(into.len(), 3);
    assert_eq!(out.len(), 3);
    // LAYOUT_COMMON: ALL/COMMON -> COPY/COPY_DEST before, COPY/COPY_DEST -> ALL/COMMON after.
    assert_eq!(into[0].sync_before, sync::ALL);
    assert_eq!(into[0].sync_after, sync::COPY);
    assert_eq!(into[0].access_before, access::COMMON);
    assert_eq!(into[0].access_after, access::COPY_DEST);
    assert_eq!(into[0].layout_before, layout::COMMON);
    assert_eq!(into[0].layout_after, layout::COPY_DEST);
    assert_eq!(out[0].sync_before, sync::COPY);
    assert_eq!(out[0].sync_after, sync::ALL);
    assert_eq!(out[0].access_before, access::COPY_DEST);
    assert_eq!(out[0].access_after, access::COMMON);
    assert_eq!(out[0].layout_before, layout::COPY_DEST);
    assert_eq!(out[0].layout_after, layout::COMMON);
}

#[test]
fn sanitize_access_respects_sync_none_and_resource_kind() {
    assert_eq!(
        compute_access(sync::NONE, access::SHADER_RESOURCE, true),
        access::NO_ACCESS
    );
    assert_eq!(
        compute_access(sync::NONE, access::SHADER_RESOURCE, false),
        access::NO_ACCESS
    );
    assert_eq!(
        compute_access(sync::COMPUTE_SHADING, 0x8 | 0x20 | 0x10, true),
        access::UNORDERED_ACCESS
    );
    assert_eq!(
        compute_access(sync::COMPUTE_SHADING, 0x8 | 0x20, true),
        access::COMMON
    );
    assert_eq!(
        compute_access(
            sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT,
            access::CONSTANT_BUFFER | access::INDIRECT_ARGUMENT | 0x4,
            false
        ),
        access::CONSTANT_BUFFER | access::INDIRECT_ARGUMENT
    );
    assert_eq!(
        compute_access(
            sync::COMPUTE_SHADING,
            access::CONSTANT_BUFFER | access::INDIRECT_ARGUMENT | access::SHADER_RESOURCE,
            true
        ),
        access::SHADER_RESOURCE
    );
}

#[test]
fn sync_none_goes_only_with_no_access() {
    let cases = [
        (layout::SHADER_RESOURCE, access::SHADER_RESOURCE, false),
        (layout::UNORDERED_ACCESS, access::UNORDERED_ACCESS, true),
        (layout::COPY_DEST, access::COPY_DEST, false),
        (layout::RENDER_TARGET, access::COMMON, false),
    ];
    for (title_layout, title_access, depth_unordered) in cases {
        let (_, host_access, stages) =
            side(title_layout, title_access, sync::NONE, depth_unordered);
        assert_ne!(host_access, access::NO_ACCESS);
        assert_eq!(stages, sync::ALL);
    }

    assert_eq!(
        side(
            layout::SHADER_RESOURCE,
            access::NO_ACCESS,
            sync::NONE,
            false
        ),
        (layout::GENERIC_READ, access::NO_ACCESS, sync::NONE),
    );
    assert_eq!(
        side(layout::UNDEFINED, access::NO_ACCESS, sync::NONE, false),
        (layout::UNDEFINED, access::NO_ACCESS, sync::NONE),
    );
}

#[test]
fn sanitize_layout_maps_graphics_and_direct_queue_layouts() {
    for legal in [
        layout::UNDEFINED,
        layout::COMMON,
        layout::GENERIC_READ,
        layout::UNORDERED_ACCESS,
        layout::SHADER_RESOURCE,
        layout::COPY_SOURCE,
        layout::COPY_DEST,
        layout::COMPUTE_COMMON,
        layout::COMPUTE_READ,
        layout::COMPUTE_UNORDERED,
        layout::COMPUTE_SHADER,
        layout::COMPUTE_COPY_SOURCE,
        layout::COMPUTE_COPY_DEST,
    ] {
        assert_eq!(compute_layout(legal), legal);
    }
    assert_eq!(compute_layout(layout::RENDER_TARGET), layout::COMMON);
    assert_eq!(compute_layout(layout::DEPTH_WRITE), layout::COMMON);
    assert_eq!(compute_layout(layout::RESOLVE_DEST), layout::COMMON);
    assert_eq!(compute_layout(18), layout::COMMON);
    assert_eq!(compute_layout(layout::DEPTH_READ), layout::GENERIC_READ);
    assert_eq!(compute_layout(layout::DIRECT_READ), layout::GENERIC_READ);
    assert_eq!(compute_layout(20), layout::UNORDERED_ACCESS);
    assert_eq!(compute_layout(21), layout::SHADER_RESOURCE);
    assert_eq!(compute_layout(22), layout::COPY_SOURCE);
    assert_eq!(compute_layout(23), layout::COPY_DEST);
    assert_eq!(compute_layout(layout::DISPLAYED), layout::COMMON);
}

#[test]
fn sanitize_global_and_texture_enforce_compute_legality() {
    let wait_copy = OwnWait::AheadOfCopy.global_for(true);
    assert_eq!(
        [wait_copy.sync_before, wait_copy.sync_after],
        [sync::ALL, sync::COPY]
    );
    assert_eq!(
        [wait_copy.access_before, wait_copy.access_after],
        [access::COMMON, access::COMMON]
    );
    assert_eq!(wait_copy.sync_before & GRAPHICS_ONLY_SYNC, 0);

    let after_copy = OwnWait::BehindCopy.global_for(true);
    assert_eq!(
        [after_copy.sync_before, after_copy.sync_after],
        [sync::COPY, sync::ALL]
    );
    assert_eq!(
        [after_copy.access_before, after_copy.access_after],
        [access::COPY_SOURCE | access::COPY_DEST, access::COMMON]
    );

    let sync_full = FULL.for_compute();
    assert_eq!(sync_full, FULL);

    let tex = texture(
        [
            sync::PIXEL_SHADING | sync::COMPUTE_SHADING,
            sync::ALL_SHADING,
        ],
        [0x8 | access::SHADER_RESOURCE, access::UNORDERED_ACCESS],
        [layout::UNDEFINED, layout::DIRECT_READ],
    )
    .for_compute();
    assert_eq!(
        [tex.sync_before, tex.sync_after],
        [sync::NONE, sync::COMPUTE_SHADING | sync::RAYTRACING]
    );
    assert_eq!(
        [tex.access_before, tex.access_after],
        [access::NO_ACCESS, access::COMMON]
    );
    assert_eq!(
        [tex.layout_before, tex.layout_after],
        [layout::UNDEFINED, layout::GENERIC_READ]
    );
    assert_eq!(
        (tex.access_before | tex.access_after) & GRAPHICS_ONLY_ACCESS,
        0
    );

    let read_tex = texture(
        [sync::ALL_SHADING | sync::COPY, sync::COPY],
        [
            access::SHADER_RESOURCE | access::COPY_SOURCE,
            access::COPY_DEST,
        ],
        [layout::GENERIC_READ, 23],
    )
    .for_compute();
    assert_eq!(
        [read_tex.layout_before, read_tex.layout_after],
        [layout::GENERIC_READ, layout::COPY_DEST]
    );
    assert_eq!(
        [read_tex.access_before, read_tex.access_after],
        [
            access::SHADER_RESOURCE | access::COPY_SOURCE,
            access::COPY_DEST
        ]
    );
    assert!(holds(layout::COMPUTE_COMMON, access::COPY_SOURCE));
    assert!(holds(layout::COMPUTE_READ, access::SHADER_RESOURCE));
    assert!(holds(layout::COMPUTE_COPY_DEST, access::COPY_DEST));
}

#[test]
fn sync_all_stands_alone() {
    let (_, _, stages) = side(
        layout::SHADER_RESOURCE,
        access::SHADER_RESOURCE,
        sync::ALL | sync::COPY,
        false,
    );
    assert_eq!(stages, sync::ALL);
}

#[test]
fn coalesce_dedups_merges_same_sync_and_subsumes_full() {
    let uav_to_srv = GlobalBarrier::between(
        [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
        [access::UNORDERED_ACCESS, access::SHADER_RESOURCE],
    );
    let uav_to_uav = GlobalBarrier::between(
        [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
        [access::UNORDERED_ACCESS, access::UNORDERED_ACCESS],
    );
    let copy_to_srv = GlobalBarrier::between(
        [sync::COPY, sync::COMPUTE_SHADING],
        [access::COPY_DEST, access::SHADER_RESOURCE],
    );

    let mut call = Translation::default();
    call.globals = vec![uav_to_srv, uav_to_srv, uav_to_uav, copy_to_srv];
    call.coalesce();
    assert_eq!(call.globals.len(), 2);
    assert_eq!(
        call.globals[0],
        GlobalBarrier::between(
            [sync::COMPUTE_SHADING, sync::COMPUTE_SHADING],
            [
                access::UNORDERED_ACCESS,
                access::SHADER_RESOURCE | access::UNORDERED_ACCESS
            ],
        )
    );
    assert_eq!(call.globals[1], copy_to_srv);

    let mut full_call = Translation::default();
    full_call.globals = vec![uav_to_srv, FULL, copy_to_srv];
    full_call.coalesce();
    assert_eq!(full_call.globals, vec![FULL]);
}

#[test]
fn own_wait_copy_barriers_cover_all_stages_for_texture_and_buffer_copies() {
    let ahead = OwnWait::AheadOfCopy.global_for(false);
    assert_eq!(ahead.sync_before, sync::ALL);
    assert_eq!(ahead.sync_after, sync::COPY);
    assert_eq!(ahead.access_before, access::COMMON);
    assert_eq!(ahead.access_after, access::COMMON);

    let behind = OwnWait::BehindCopy.global_for(false);
    assert_eq!(behind.sync_before, sync::COPY);
    assert_eq!(behind.sync_after, sync::ALL);
    assert_eq!(behind.access_before, access::COPY_SOURCE | access::COPY_DEST);
    assert_eq!(behind.access_after, access::COMMON);

    // Whole-buffer barriers span `[0, u64::MAX)` and sanitize cleanly for hardware compute lists.
    let fake = crate::host::fake_resource::stand_in(0x4000);
    let buf = super::BufferBarrier::whole(
        &fake,
        [sync::ALL, sync::COPY],
        [access::COMMON, access::COMMON],
        true,
    );
    assert_eq!(buf.sync_before & GRAPHICS_ONLY_SYNC, 0);
    assert_eq!(buf.sync_after & GRAPHICS_ONLY_SYNC, 0);
    assert_eq!(buf.offset, 0);
    assert_eq!(buf.size, u64::MAX);
}
