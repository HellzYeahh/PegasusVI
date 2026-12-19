//! Title-specific metadata, verified build signatures, RAGE hook tables,
//! container formats, button prompt overrides, and settings descriptors.

pub mod mip_catalog;
pub mod prompts;
pub mod rage_hooks;
pub mod sgd5;
pub mod timecycle;
pub mod title_settings;
pub mod worker_scaling;

pub use mip_catalog as mips;
pub use rage_hooks as hooks;
pub use title_settings as settings;
pub use worker_scaling as subrender;

/// BLAKE3 digest (hex) of the verified retail `game_scarlett_master.exe` (1.0.2.1).
pub(crate) const RETAIL_SCARLETT_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: RETAIL_SCARLETT_BLAKE3,
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        live: Some(prompts::LiveHookOffsets {
            define_shape_register_call: prompts::CodeOffset(0x459_6321),
            define_shape_register_callee: prompts::CodeOffset(0x7d_4e40),
            tree_shape_update_cache: prompts::CodeOffset(0x18_29c0),
            tree_cache_shape_update_subtree: prompts::CodeOffset(0x18_4850),
            tree_cache_shape_dtor: prompts::CodeOffset(0x18_21b0),
            build_shape_sort_key: prompts::CodeOffset(0x18_2d90),
            create_mesh_key: prompts::CodeOffset(0x518_3eb0),
            renderer2d_display: prompts::CodeOffset(0x538_96f0),
            global_heap_ptr: prompts::PointerOffset(0xabc_c310),
            shape_data_defs_vtable: prompts::PointerOffset(0x663_6ef0),
            shape_mesh_provider_ctor: prompts::CodeOffset(0x77_3210),
            refcount_add_ref: prompts::CodeOffset(0x503_e5b0),
            refcount_release: prompts::CodeOffset(0x503_e5c0),
            tree_cache_shape_ctor: prompts::CodeOffset(0x18_3970),
            tree_node_get_data: prompts::CodeOffset(0x503_e0d0),
            state_bag_get_state: prompts::CodeOffset(0x503_e140),
            tree_cache_root_add_to_update: prompts::CodeOffset(0x503_d720),
            tree_cache_root_flush_updates: prompts::CodeOffset(0x503_d750),
            tree_cache_root_update_tree_data: prompts::CodeOffset(0x503_d800),
        }),
    },
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}
