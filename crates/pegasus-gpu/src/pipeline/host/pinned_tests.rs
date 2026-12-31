//! Tests written against the graphics state and bind plans before their
//! rewrite: what a stream's subobjects make of the state, the blend state
//! the host takes, the input elements' offsets, and a stage's bind plan.

use pegasus_shader::emit::{
    EVERY_ENTRY, HostShader, SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, UserData, sites,
};
use pegasus_shader::resource::RootIndexedView;
use pegasus_shader::{HwStage, ResourceType, RootType, UsedResource};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use super::super::Translated;
use super::{BindPlan, TitleGraphics};

/// The formats taken as integer render targets, by number.
const INTEGER: [i32; 21] = [
    3, 4, 7, 8, 12, 14, 17, 18, 25, 30, 32, 36, 38, 42, 43, 50, 52, 57, 59, 62, 64,
];

fn is_integer(format: i32) -> bool {
    super::integer_format(DXGI_FORMAT(format))
}

fn blend_of(blend: &D3D12_BLEND_DESC, formats: &[i32]) -> D3D12_BLEND_DESC {
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: formats.len() as u32,
        ..Default::default()
    };
    for (slot, &format) in formats.iter().take(8).enumerate() {
        targets.RTFormats[slot] = DXGI_FORMAT(format);
    }
    super::host_blend(blend, &targets)
}

fn enabled(blend: &D3D12_BLEND_DESC) -> [bool; 8] {
    blend
        .RenderTarget
        .map(|target| target.BlendEnable.as_bool())
}

#[test]
fn integer_render_target_formats_are_these() {
    for format in 0..200 {
        assert_eq!(
            is_integer(format),
            INTEGER.contains(&format),
            "format {format}"
        );
    }
}

#[test]
fn blending_is_turned_off_on_integer_targets_only() {
    let mut shared = D3D12_BLEND_DESC::default();
    shared.RenderTarget[0].BlendEnable = true.into();
    shared.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    shared.RenderTarget[3].SrcBlend = D3D12_BLEND_ZERO;
    // No integer target: as given.
    let host = blend_of(&shared, &[28, 2]);
    assert_eq!(format!("{host:?}"), format!("{shared:?}"));
    // An integer target among them: one description each, off there.
    let host = blend_of(&shared, &[28, 62, 2]);
    assert!(host.IndependentBlendEnable.as_bool());
    assert_eq!(
        enabled(&host),
        [true, false, true, true, true, true, true, true]
    );
    assert!(
        host.RenderTarget
            .iter()
            .all(|t| t.SrcBlend == D3D12_BLEND_SRC_ALPHA)
    );
    // Blending off where the integer target is: as given.
    let mut off = shared;
    off.RenderTarget[0].BlendEnable = false.into();
    assert_eq!(format!("{:?}", blend_of(&off, &[62])), format!("{off:?}"));
    // Per target: only the integer one that blends is changed.
    let mut each = D3D12_BLEND_DESC {
        IndependentBlendEnable: true.into(),
        ..Default::default()
    };
    for slot in [0, 1, 2] {
        each.RenderTarget[slot].BlendEnable = true.into();
    }
    each.RenderTarget[1].SrcBlend = D3D12_BLEND_ZERO;
    let host = blend_of(&each, &[42, 28, 43]);
    assert_eq!(
        enabled(&host),
        [false, true, false, false, false, false, false, false]
    );
    assert_eq!(host.RenderTarget[1].SrcBlend, D3D12_BLEND_ZERO);
    // A target past the count does not count.
    let host = blend_of(&shared, &[28]);
    assert_eq!(format!("{host:?}"), format!("{shared:?}"));
    // More than eight claimed: eight looked at.
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: 99,
        ..Default::default()
    };
    targets.RTFormats[7] = DXGI_FORMAT(62);
    let host = super::host_blend(&shared, &targets);
    assert!(!host.RenderTarget[7].BlendEnable.as_bool());
}

/// A subobject of type `kind` holding `data` at +4.
fn subobject<T: Copy>(kind: u32, data: T) -> Vec<u64> {
    let mut words = vec![0u64; 2 + std::mem::size_of::<T>().div_ceil(8)];
    let base = words.as_mut_ptr().cast::<u8>();
    // SAFETY: the buffer holds the type and the data.
    unsafe {
        base.cast::<u32>().write_unaligned(kind);
        base.add(4).cast::<T>().write_unaligned(data);
    }
    words
}

fn read<T: Copy>(state: &mut TitleGraphics, kind: u32, data: T) -> bool {
    let words = subobject(kind, data);
    // SAFETY: a whole subobject.
    unsafe { state.read(kind, words.as_ptr().cast()) }
}

#[test]
fn subobjects_read_into_the_state_and_its_description() {
    let mut state = TitleGraphics::default();
    let start = state.describe();
    // Unknown types are not taken.
    for kind in [0, 1, 7, 18, 19, 20, 22, 30] {
        assert!(!read(&mut state, kind, 0u32), "{kind}");
    }
    assert_eq!(state.describe(), start);
    assert!(read(&mut state, 9, 0x0fu32));
    assert!(read(&mut state, 13, 1i32));
    assert!(read(&mut state, 14, 3i32));
    assert!(read(&mut state, 16, 45u32));
    assert!(read(
        &mut state,
        17,
        DXGI_SAMPLE_DESC {
            Count: 4,
            Quality: 0
        }
    ));
    assert_eq!(state.topology, D3D12_PRIMITIVE_TOPOLOGY_TYPE(3));
    let text = state.describe();
    assert!(text.contains(" 15 "), "{text}");
    assert!(text.ends_with("[] 1 3 D3D12_RT_FORMAT_ARRAY { RTFormats: [DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0)], NumRenderTargets: 0 } 45 DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }"), "{text}");
    // A depth description of the second kind with depth bounds on.
    let depth1 = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: true.into(),
        DepthBoundsTestEnable: true.into(),
        StencilReadMask: 7,
        ..Default::default()
    };
    assert!(read(&mut state, 21, depth1));
    assert!(
        state.describe().contains("} depth-bounds ["),
        "{}",
        state.describe()
    );
    assert!(state.depth1().DepthBoundsTestEnable.as_bool());
    assert_eq!(state.depth1().StencilReadMask, 7);
    // The first kind turns them off again.
    assert!(read(&mut state, 11, D3D12_DEPTH_STENCIL_DESC::default()));
    assert!(!state.describe().contains("depth-bounds"));
    assert!(!state.depth1().DepthBoundsTestEnable.as_bool());
    // Render targets in the host's formats.
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: 2,
        ..Default::default()
    };
    targets.RTFormats[0] = DXGI_FORMAT(28);
    targets.RTFormats[1] = DXGI_FORMAT(118);
    assert!(read(&mut state, 15, targets));
    let expected_second = crate::resource::target_format(crate::resource::pc_format(118)) as i32;
    assert_eq!(state.targets.RTFormats[1].0, expected_second);
    assert_eq!(
        state.targets.RTFormats[0].0,
        crate::resource::target_format(crate::resource::pc_format(28)) as i32
    );
}

#[test]
fn input_elements_get_their_offsets_slots_and_classes() {
    let mut state = TitleGraphics::default();
    let names = ["P", "N", "T", "I"]
        .map(|n| std::ffi::CString::new(n).unwrap())
        .to_vec();
    let append = D3D12_APPEND_ALIGNED_ELEMENT;
    // R32G32B32_FLOAT (6, 12 bytes), R8G8B8A8_UNORM (28, 4 bytes).
    let fields = vec![
        [0, 6, 0, append, 0, 0],
        [0, 28, 0, append, 0, 0],
        [1, 28, 0, 40, 0, 0],
        [0, 6, 33, append, 1, 1],
    ];
    state.lay_out_inputs(names, fields);
    assert_eq!(state.slots(), 1 | 1 << 31);
    let elements = state.elements();
    let got: Vec<(u32, u32, u32, bool)> = elements
        .iter()
        .map(|e| (e.slot, e.offset, e.format, e.per_instance))
        .collect();
    assert_eq!(
        got,
        [
            (0, 0, 6, false),
            (0, 12, 28, false),
            (0, 40, 28, false),
            (31, 0, 6, true)
        ]
    );
    let text = state.describe();
    assert!(text.contains(r#"["\"P\" 0 6 0 4294967295 0 0", "\"N\" 0 28 0 4294967295 0 0", "\"T\" 1 28 0 40 0 0", "\"I\" 0 6 33 4294967295 1 1"]"#), "{text}");
}

fn used(kind: ResourceType, root: RootType, offset: u32, slot: u8) -> UsedResource {
    UsedResource {
        kind,
        root,
        table_offset_dwords: offset,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot,
    }
}

fn user(slot: u8, root: RootType, dword: u32) -> UserData {
    UserData {
        index: 0,
        slot,
        root,
        dword,
    }
}

#[test]
fn a_bind_plan_is_laid_out_from_the_program() {
    let host = HostShader {
        stage: HwStage::Ps,
        dxil: Vec::new(),
        user_data: vec![
            user(5, RootType::Table, 0),
            user(70, RootType::Other(USER_VIEW_BIAS), 0),
            user(3, RootType::Other(USER_VIEW_BIAS), 0),
            user(9, RootType::Other(sites::USER_RTAS + 1), 6),
            user(2, RootType::Table, 0),
        ],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_TABLES, 1],
        root_uavs: Vec::new(),
        root_indexed_views: vec![
            RootIndexedView {
                table_slot: 2,
                constant_slot: 0,
                constant_dword: 1,
                byte_offset: 0,
                shift: 0,
            },
            RootIndexedView {
                table_slot: 7,
                constant_slot: 0,
                constant_dword: 2,
                byte_offset: 0,
                shift: 0,
            },
        ],
        half_views: vec![(2, 17), (2, 9), (2, 16), (5, 3)],
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: vec![(2, 4, 64, 1), (5, 0, 8, 0)],
        slot_views: vec![(2, 1), (2, 130), (5, EVERY_ENTRY)],
        promoted: Vec::new(),
        writes_resource_heap: false,
        uses_heap_rtas: false,
    };
    let translated = Translated {
        host,
        used: vec![
            used(ResourceType::Srv, RootType::Table, 0, 2),
            used(ResourceType::Uav, RootType::Table, 0, 2),
            used(ResourceType::Cbv, RootType::Table, 8 * 70, 2),
            used(ResourceType::Srv, RootType::Table, 16, 4),
            used(ResourceType::Srv, RootType::Descriptor, 0, 8),
        ],
        writes: false,
        writes_by_address: false,
        writes_images: false,
        group_size: None,
        from_override: false,
        override_variant: "stock",
    };
    let plan = BindPlan::of(&translated);
    assert!(plan.tables_by_list && !plan.reads_memory && !plan.traces_structures);
    assert!(
        plan.slot_biased(3) && plan.slot_biased(70) && !plan.slot_biased(4) && !plan.slot_biased(0)
    );
    assert_eq!(plan.bias_bits, [1 << 3, 1 << 6, 0, 0]);
    assert_eq!(plan.structure_user, [None, Some((9, 6)), None, None]);
    assert_eq!(plan.table_entries.len(), 4);
    let slots: Vec<u8> = plan.table_plans.iter().map(|t| t.table_slot).collect();
    assert_eq!(slots, [2, 4, 5]);
    let two = &plan.table_plans[0];
    assert_eq!(two.used.len(), 3);
    assert_eq!(two.entry_kinds.len(), 71);
    assert_eq!(two.entry_kinds[0], Some(ResourceType::Srv));
    assert_eq!(two.entry_kinds[70], Some(ResourceType::Cbv));
    assert!(two.entry_kinds[1..70].iter().all(Option::is_none));
    assert_eq!(two.named_mask, [1, 1 << 6]);
    assert_eq!(two.root_picked.len(), 1);
    assert_eq!(two.half_entry_dwords, [17, 9, 16]);
    assert_eq!(two.half_entries, [1, 2]);
    assert_eq!(two.slot_only_mask, [1 << 1, 0, 1 << 2]);
    assert!(!two.all_slot_only);
    #[cfg(feature = "diagnostics")]
    assert_eq!(two.constant_view_reads, [(4, 64, 1)]);
    let four = &plan.table_plans[1];
    assert_eq!(
        (
            four.entry_kinds.len(),
            four.named_mask.clone(),
            four.half_entries.len()
        ),
        (3, vec![1 << 2], 0)
    );
    let five = &plan.table_plans[2];
    assert!(five.used.is_empty() && five.entry_kinds.is_empty() && five.named_mask.is_empty());
    assert_eq!(
        (five.half_entries.clone(), five.half_entry_dwords.clone()),
        (vec![0], vec![3])
    );
    assert!(five.slot_only_mask.is_empty() && five.all_slot_only);

    // Memory and structure views among the root SRVs.
    let mut with_memory = translated;
    with_memory.host.root_srvs = vec![SLOT_MEMORY, sites::SLOT_RTAS + 1];
    let plan = BindPlan::of(&with_memory);
    assert!(!plan.tables_by_list && plan.reads_memory && plan.traces_structures);
}
