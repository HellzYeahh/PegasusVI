//! Title-specific executable fingerprints, verified RAGE engine hook tables,
//! `SGD5` shader package parsing, Scaleform button-prompt rewriting, and
//! settings definitions.

pub mod mip_catalog;
pub mod prepare_sources;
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

/// Verified lowercase hex BLAKE3 digest of retail `game_scarlett_master.exe` (1.0.2.1).
pub(crate) const RETAIL_SCARLETT_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Verified Scaleform GFx 4 render-tree RVAs for retail `game_scarlett_master.exe` (1.0.2.1).
const RETAIL_LIVE_PROMPT_HOOKS: crate::prompts::LiveHookOffsets = crate::prompts::LiveHookOffsets {
    define_shape_register_call: crate::prompts::CodeOffset(0x459_6321),
    define_shape_register_callee: crate::prompts::CodeOffset(0x7d_4e40),
    tree_shape_update_cache: crate::prompts::CodeOffset(0x18_29c0),
    tree_cache_shape_update_subtree: crate::prompts::CodeOffset(0x18_4850),
    tree_cache_shape_dtor: crate::prompts::CodeOffset(0x18_21b0),
    build_shape_sort_key: crate::prompts::CodeOffset(0x18_2d90),
    create_mesh_key: crate::prompts::CodeOffset(0x518_3eb0),
    renderer2d_display: crate::prompts::CodeOffset(0x538_96f0),
    global_heap_ptr: crate::prompts::PointerOffset(0xabc_c310),
    shape_data_defs_vtable: crate::prompts::PointerOffset(0x663_6ef0),
    shape_mesh_provider_ctor: crate::prompts::CodeOffset(0x77_3210),
    refcount_add_ref: crate::prompts::CodeOffset(0x503_e5b0),
    refcount_release: crate::prompts::CodeOffset(0x503_e5c0),
    tree_cache_shape_ctor: crate::prompts::CodeOffset(0x18_3970),
    tree_node_get_data: crate::prompts::CodeOffset(0x503_e0d0),
    state_bag_get_state: crate::prompts::CodeOffset(0x503_e140),
    tree_cache_root_add_to_update: crate::prompts::CodeOffset(0x503_d720),
    tree_cache_root_flush_updates: crate::prompts::CodeOffset(0x503_d750),
    tree_cache_root_update_tree_data: crate::prompts::CodeOffset(0x503_d800),
};

/// Verified prompt movie hook offsets for retail `game_scarlett_master.exe` (1.0.2.1).
const RETAIL_PROMPT_HOOKS: crate::prompts::HookOffsets = crate::prompts::HookOffsets {
    movie_address_builder: crate::prompts::PointerOffset(0x0062_f3388),
    string_assign: crate::prompts::CodeOffset(0x00eb_ba60),
    live: Some(RETAIL_LIVE_PROMPT_HOOKS),
};

/// Metadata describing one verified title executable build.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Human-readable build identifier printed in startup summaries.
    pub label: &'static str,
    /// Lowercase hex BLAKE3 digest of the unpatched title executable.
    pub blake3: &'static str,
    /// Verified Scaleform prompt hook RVAs for this executable build.
    pub key_prompts: crate::prompts::HookOffsets,
}

/// Table of all verified title builds supported by PegasusVI.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: RETAIL_SCARLETT_BLAKE3,
    key_prompts: RETAIL_PROMPT_HOOKS,
}];

/// Looks up a verified [`KnownBuild`] by case-insensitive hex BLAKE3 digest.
#[must_use]
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|build| build.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod build_registry_tests {
    use super::{KNOWN_BUILDS, RETAIL_SCARLETT_BLAKE3, identify};

    #[test]
    fn identifies_retail_build_case_insensitively() {
        let lower = identify(RETAIL_SCARLETT_BLAKE3).expect("retail hash must match");
        assert_eq!(lower.label, "Xbox Series master");
        assert_eq!(KNOWN_BUILDS.len(), 1);

        let upper = RETAIL_SCARLETT_BLAKE3.to_ascii_uppercase();
        assert!(identify(&upper).is_some());
        assert!(identify("0000").is_none());
    }
}
