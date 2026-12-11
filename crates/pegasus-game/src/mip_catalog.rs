//! Streamed texture mip-residency and CPU sampler view hook catalog by build.
//!
//! Lists the title functions replaced whole by `apps/pegasus/src/mips.rs`,
//! direct call sites redirected in place, helper functions called back into the
//! title image, and static globals read by our GPU-resident mip streamer.

use crate::rage_hooks::{DetourTarget, fn_detour};

type ImgRva = usize;
type BuildHash = &'static str;
type RawCallBytes = [u8; 5];
type TextureHash64 = u64;

/// Verified 5-byte `call rel32` site inside title code.
#[derive(Debug, Clone, Copy)]
pub struct DirectCallSite {
    pub rva: ImgRva,
    pub bytes: RawCallBytes,
}

/// Public compatibility alias for [`DirectCallSite`].
pub type CallSite = DirectCallSite;

/// How a CPU sampler view fill obtains its backing texture pointer.
#[derive(Debug, Clone, Copy)]
pub enum CpuViewSource {
    /// Image RVA of a static global storing the texture pointer.
    Global(ImgRva),
    /// Image RVA of a zero-argument getter; `thrice` mirrors the title's 3-call check pattern.
    Getter { call: ImgRva, thrice: bool },
}

/// Public compatibility alias for [`CpuViewSource`].
pub use CpuViewSource as ViewTexture;

/// Selection rule for an entry in `g_tex_cpu_view_layouts_q` (+10 when swizzle == 9).
#[derive(Debug, Clone, Copy)]
pub enum CpuViewLayout {
    Fixed(usize), // fixed layout table index
    ByHeight {
        height: u16,
        switch_at: usize,
        otherwise: usize,
    }, // height-conditional layout index
}

/// Public compatibility alias for [`CpuViewLayout`].
pub use CpuViewLayout as ViewLayout;

/// Descriptor for one of the 8 CPU sampler view initializers (`tex_cpu_view_fill_*_q`).
#[derive(Debug, Clone, Copy)]
pub struct CpuViewFill {
    pub function: DetourTarget,
    pub view: ImgRva,
    pub texture: CpuViewSource,
    pub layout: CpuViewLayout,
}

/// Public compatibility alias for [`CpuViewFill`].
pub type ViewFill = CpuViewFill;

/// Image RVAs of title helper functions invoked by the mip-streaming replacements.
#[derive(Debug, Clone, Copy)]
pub struct MipTitleCalls {
    pub pool_release: ImgRva,
    pub round_size: ImgRva,
    pub file_offset: ImgRva,
    pub file_object: ImgRva,
    pub read: ImgRva,
    pub issued_seq: ImgRva,
    pub create_texture: ImgRva,
    pub name_hash: ImgRva,
    pub take_storage: ImgRva,
    pub release_ref: ImgRva,
    pub set_min_mip: ImgRva,
    pub slot_set_min_mip: ImgRva,
    pub level_bytes: ImgRva,
    pub requested_bytes: ImgRva,
    pub push_free: ImgRva,
    pub d3d_desc: ImgRva,
    pub view_alloc: ImgRva,
    pub create_srv: ImgRva,
    pub view_desc: ImgRva,
    pub create_placed_srv: ImgRva,
    pub publish_record: ImgRva,
    pub dict_ready: ImgRva,
    pub texture_by_hash: ImgRva,
    pub readback_item: ImgRva,
    pub item_free_dest: ImgRva,
    pub item_free: ImgRva,
    pub bits_per_element: ImgRva,
    pub linear_offset: ImgRva,
    pub tls_init: ImgRva,
    pub place_base: ImgRva,
    pub needs_state_track: ImgRva,
    pub alloc_state_track: ImgRva,
    pub plain_size: ImgRva,
    pub create_resource: ImgRva,
    pub view_init: ImgRva,
    pub view_params_clamp: ImgRva,
    pub cpu_address_of: ImgRva,
    pub release_parts: ImgRva,
    pub readback_sync_level: ImgRva,
    pub new16: ImgRva,
    pub item_free_source: ImgRva,
    pub array_reserve: ImgRva,
    pub row_pitch: ImgRva,
    pub slice_pitch: ImgRva,
    pub level_extent: ImgRva,
    pub level_depth: ImgRva,
    pub archetype_drawable: ImgRva,
    pub alloc_aligned: ImgRva,
    pub free: ImgRva,
}

/// Public compatibility alias for [`MipTitleCalls`].
pub type Calls = MipTitleCalls;

/// Image RVAs and constants of title globals read by the mip-streaming replacements.
#[derive(Debug, Clone, Copy)]
pub struct MipTitleGlobals {
    pub classes: ImgRva,
    pub slots: ImgRva,
    pub jobs_pending: ImgRva,
    pub jobs_reading: ImgRva,
    pub jobs_reading_tail: ImgRva,
    pub tracked: ImgRva,
    pub readback_done: ImgRva,
    pub readback_dict: ImgRva,
    pub readback_texture: ImgRva,
    pub readback_item: ImgRva,
    pub readback_table: ImgRva,
    pub readback_hash: TextureHash64,
    pub tls_index: ImgRva,
    pub loaded_vtable: ImgRva,
    pub view_params_all: ImgRva,
    pub virtual_free: ImgRva,
    pub view_layouts: ImgRva,
    pub layout_vtable: ImgRva,
    pub default_view: ImgRva,
    pub files: ImgRva,
}

/// Public compatibility alias for [`MipTitleGlobals`].
pub type Globals = MipTitleGlobals;

/// Complete per-build mip-streaming hook table.
#[derive(Debug, Clone, Copy)]
pub struct MipHooks {
    pub blake3: BuildHash,
    pub residency_update: DetourTarget,
    pub release_levels: DetourTarget,
    pub release_ready: DetourTarget,
    pub drop_ready: DetourTarget,
    pub swap_in: DetourTarget,
    pub slot_free_memory: DetourTarget,
    pub gpu_address: DetourTarget,
    pub write_view: DetourTarget,
    pub rewrite_view: DetourTarget,
    pub readback_once: DetourTarget,
    pub init_loaded: DetourTarget,
    pub release: DetourTarget,
    pub fills: [CpuViewFill; 8],
    pub bc_level0: DetourTarget,
    pub wind_levels: DetourTarget,
    pub rows_from_memory: DetourTarget,
    pub ramp_address: DirectCallSite,
    pub ramp_layout: DirectCallSite,
    pub calls: MipTitleCalls,
    pub globals: MipTitleGlobals,
}

/// Public compatibility alias for [`MipHooks`].
pub type Mips = MipHooks;

const fn fill_spec(
    rva: ImgRva,
    entry: &'static [u8],
    view: ImgRva,
    texture: CpuViewSource,
    layout: CpuViewLayout,
) -> CpuViewFill {
    CpuViewFill {
        function: fn_detour(rva, entry),
        view,
        texture,
        layout,
    }
}

const PUSH_RSI_SUB20: &[u8] = &[0x56, 0x48, 0x83, 0xEC, 0x20];
const PUSH_R14_TO_RBX: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const RETAIL_CPU_FILLS: [CpuViewFill; 8] = [
    fill_spec(
        0x000B_4670,
        &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0x94, 0xBD, 0xE1, 0x07, 0x00,
        ],
        0x07ED_0408,
        CpuViewSource::Global(0x07C8_4470),
        CpuViewLayout::Fixed(8),
    ),
    fill_spec(
        0x000B_46E0,
        PUSH_RSI_SUB20,
        0x07EC_8948,
        CpuViewSource::Getter {
            call: 0x05CD_6EE0,
            thrice: true,
        },
        CpuViewLayout::Fixed(0),
    ),
    fill_spec(
        0x000B_4760,
        PUSH_RSI_SUB20,
        0x07ED_03C8,
        CpuViewSource::Getter {
            call: 0x0504_3E10,
            thrice: true,
        },
        CpuViewLayout::Fixed(2),
    ),
    fill_spec(
        0x001F_2960,
        PUSH_RSI_SUB20,
        0x07EC_EB48,
        CpuViewSource::Getter {
            call: 0x0504_3D40,
            thrice: true,
        },
        CpuViewLayout::Fixed(3),
    ),
    fill_spec(
        0x002D_EC90,
        &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0x94, 0x17, 0xBF, 0x07, 0x00,
        ],
        0x07ED_0428,
        CpuViewSource::Global(0x07C8_4480),
        CpuViewLayout::Fixed(9),
    ),
    fill_spec(
        0x02E7_8200,
        &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xC4, 0x1F, 0x05, 0x05, 0x00,
        ],
        0x07EC_A1C8,
        CpuViewSource::Getter {
            call: 0x0504_3D70,
            thrice: false,
        },
        CpuViewLayout::ByHeight {
            height: 2112,
            switch_at: 0,
            otherwise: 5,
        },
    ),
    fill_spec(
        0x02E7_82A0,
        &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xA4, 0x37, 0x05, 0x05, 0x00,
        ],
        0x07EC_BA48,
        CpuViewSource::Getter {
            call: 0x0504_3CE0,
            thrice: false,
        },
        CpuViewLayout::ByHeight {
            height: 2112,
            switch_at: 1,
            otherwise: 6,
        },
    ),
    fill_spec(
        0x02E7_8340,
        &[
            0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xA4, 0x80, 0x05, 0x05, 0x00,
        ],
        0x07ED_03E8,
        CpuViewSource::Getter {
            call: 0x0504_3D10,
            thrice: false,
        },
        CpuViewLayout::ByHeight {
            height: 1056,
            switch_at: 4,
            otherwise: 7,
        },
    ),
];

const MIP_BUILDS: &[MipHooks] = &[MipHooks {
    blake3: crate::RETAIL_SCARLETT_BLAKE3,
    residency_update: fn_detour(
        0x0012_2CE0,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
    ),
    release_levels: fn_detour(
        0x0012_1C70,
        &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
    ),
    release_ready: fn_detour(
        0x04FD_2620,
        &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x4C, 0x89, 0xC6],
    ),
    drop_ready: fn_detour(
        0x04FD_26E0,
        &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
    ),
    swap_in: fn_detour(
        0x043C_4BF0,
        &[0x56, 0x57, 0x55, 0x53, 0x0F, 0xB7, 0x41, 0x06],
    ),
    slot_free_memory: fn_detour(0x0516_B5D0, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53]),
    gpu_address: fn_detour(0x04EC_C8F0, &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8]),
    write_view: fn_detour(0x0501_F530, PUSH_R14_TO_RBX),
    rewrite_view: fn_detour(0x04EC_C510, PUSH_R14_TO_RBX),
    readback_once: fn_detour(
        0x0012_3730,
        &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
    ),
    init_loaded: fn_detour(
        0x0032_5090,
        &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78],
    ),
    release: fn_detour(0x04FB_0460, &[0x56, 0x48, 0x83, 0xEC, 0x40]),
    fills: RETAIL_CPU_FILLS,
    bc_level0: fn_detour(0x56E_1990, &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28]),
    wind_levels: fn_detour(0x097_82F0, &[0x41, 0x57, 0x41, 0x56, 0x56]),
    rows_from_memory: fn_detour(0x404_D770, &[0x55, 0x41, 0x57, 0x41, 0x56]),
    ramp_address: DirectCallSite {
        rva: 0x077_A75D,
        bytes: [0xE8, 0xDE, 0x81, 0x85, 0x04],
    },
    ramp_layout: DirectCallSite {
        rva: 0x077_A876,
        bytes: [0xE8, 0x45, 0xF3, 0x1F, 0x00],
    },
    calls: MipTitleCalls {
        pool_release: 0x0221_C130,
        round_size: 0x04FD_2840,
        file_offset: 0x04ED_31E0,
        file_object: 0x055C_4FE0,
        read: 0x0019_41B0,
        issued_seq: 0x0019_40C0,
        create_texture: 0x0520_4E60,
        name_hash: 0x050E_2130,
        take_storage: 0x0545_4CA0,
        release_ref: 0x04FB_0380,
        set_min_mip: 0x0555_EB70,
        slot_set_min_mip: 0x04EC_C4F0,
        level_bytes: 0x03BD_D2C0,
        requested_bytes: 0x043C_5080,
        push_free: 0x0516_B6B0,
        d3d_desc: 0x04EC_C7F0,
        view_alloc: 0x0006_DE60,
        create_srv: 0x0016_4EE0,
        view_desc: 0x04EC_C890,
        create_placed_srv: 0x04EC_C800,
        publish_record: 0x04EC_C830,
        dict_ready: 0x04E3_EE00,
        texture_by_hash: 0x002E_7220,
        readback_item: 0x05CA_C460,
        item_free_dest: 0x01F7_9130,
        item_free: 0x018E_F680,
        bits_per_element: 0x04D9_F3C0,
        linear_offset: 0x0248_4B50,
        tls_init: 0x055D_B994,
        place_base: 0x04EC_5580,
        needs_state_track: 0x04EC_5500,
        alloc_state_track: 0x0048_D790,
        plain_size: 0x0097_9820,
        create_resource: 0x0193_DE10,
        view_init: 0x04EC_5540,
        view_params_clamp: 0x054D_BDA0,
        cpu_address_of: 0x04FD_2940,
        release_parts: 0x04FB_0540,
        readback_sync_level: 0x0097_9590,
        new16: 0x04F9_7130,
        item_free_source: 0x0097_9E00,
        array_reserve: 0x0579_1040,
        row_pitch: 0x016F_7250,
        slice_pitch: 0x016F_7280,
        level_extent: 0x0515_1F10,
        level_depth: 0x0097_9900,
        archetype_drawable: 0x04E9_1330,
        alloc_aligned: 0x04D9_C140,
        free: 0x04D9_C130,
    },
    globals: MipTitleGlobals {
        classes: 0x09C3_E1D0,
        slots: 0x09C3_E108,
        jobs_pending: 0x09C3_D808,
        jobs_reading: 0x09C3_D818,
        jobs_reading_tail: 0x09C3_D820,
        tracked: 0x0A94_3AB8,
        readback_done: 0x08D4_2B44,
        readback_dict: 0x08D4_2B40,
        readback_texture: 0x08D4_2B48,
        readback_item: 0x08D4_2B50,
        readback_table: 0x08D4_2B60,
        readback_hash: 0xC4A9_C59F_29BB_24DDu64,
        tls_index: 0x06E0_8B2C,
        loaded_vtable: 0x061E_0370,
        view_params_all: 0x0615_C120,
        virtual_free: 0x0679_3A70,
        view_layouts: 0x07EC_88A0,
        layout_vtable: 0x061E_CEF0,
        default_view: 0x0999_E9E0,
        files: 0x0929_CF20,
    },
}];

/// Looks up the mip-streaming hook catalog matching `exe_hash` (case-insensitive BLAKE3 hex).
pub fn lookup_mips(exe_hash: &str) -> Option<&'static MipHooks> {
    MIP_BUILDS
        .iter()
        .find(|entry| entry.blake3.eq_ignore_ascii_case(exe_hash))
}

/// Public compatibility alias for [`lookup_mips`].
pub use lookup_mips as mips;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_mip_catalog_lookup_and_signatures_are_valid() {
        let m = lookup_mips(crate::RETAIL_SCARLETT_BLAKE3).expect("retail build present");
        assert!(lookup_mips("0000").is_none());
        assert_eq!(m.ramp_address.bytes[0], 0xE8);
        assert_eq!(m.ramp_layout.bytes[0], 0xE8);
        for fill in &m.fills {
            assert!(fill.function.entry.len() >= 5);
        }
    }
}
