//! Authoritative catalog of shipped shader replacement stems and headers retired
//! across `v3.0.0` (from `v2.8.0`) and `v3.4.2` (from `v3.4.1`, restored to native
//! Compiler 4.0 RDNA2-to-DXIL translation).
//!
//! Shared between the launcher updater (in-place upgrade pruner) and
//! `pegasus-gpu` (`shader_replace` startup guard) so manual zip-over-zip upgrades
//! never allow stale `.dxil` files to shadow native compiled shaders while
//! preserving unknown third-party user mods.

/// Known retired shipped `(16-hex-hash, stage)` stems (`v2.8.0` and `v3.4.1`).
/// Kept strictly sorted by `(hash, stage)` for `binary_search`.
pub const RETIRED_SHADER_REPLACE_STEMS: &[(&str, &str)] = &[
    ("02737aba304c298a", "compute"),
    ("07fb4c723c4241ed", "compute"),
    ("0873f80dd84a3c5c", "compute"),
    ("08e50a381bf0a55d", "compute"),
    ("0f9382de73901605", "compute"),
    ("0fa0a1fcb90a8d21", "compute"),
    ("1250dc0656b3c091", "compute"),
    ("136986812880cead", "compute"),
    ("17829ac71aab4e8d", "compute"),
    ("191ecaed66eea3b1", "compute"),
    ("1aa247ed3653b616", "compute"),
    ("221925bf9ed4e06e", "compute"),
    ("22f3f0f74693bff9", "compute"),
    ("2561af9577c47289", "compute"),
    ("306e8053bb5c7b83", "compute"),
    ("32ed072b9f845048", "compute"),
    ("3592426e3e9142d8", "compute"),
    ("36f04a4ed0ad1d9b", "compute"),
    ("381ef16494cc782d", "compute"),
    ("3adb6fc86da11a5b", "compute"),
    ("3d121c93c7f9a057", "compute"),
    ("4031c6c05fa7ec48", "compute"),
    ("41d9434155880e8a", "compute"),
    ("43ce3255529b200a", "compute"),
    ("47c46db387f30d7e", "compute"),
    ("4e816e1ef600ddcf", "compute"),
    ("51ada146938b49a2", "compute"),
    ("534b3645dd344ab2", "compute"),
    ("559d9f0184e15fe3", "compute"),
    ("5f13c9550dc4ab39", "compute"),
    ("645f920002a6a43f", "compute"),
    ("6871d6e4b3ac9a10", "compute"),
    ("693d1d787d4a22eb", "compute"),
    ("6d7fe7745ab9c6d8", "compute"),
    ("71883e40620a567a", "compute"),
    ("7c1419b5888b6d38", "compute"),
    ("7ec122fc9eedf367", "compute"),
    ("813783478ebb80e6", "compute"),
    ("81c535cf85fd9fd5", "compute"),
    ("881646f629ed5b13", "compute"),
    ("8e5d070d8d4793ea", "compute"),
    ("926c46bab3b86bd6", "compute"),
    ("9701445db7a7e2f9", "compute"),
    ("9ac4b1d124bf5473", "compute"),
    ("9ad3577822ed8af2", "compute"),
    ("a10179ab7eda0dc3", "compute"),
    ("a1b20bc47e3c9597", "compute"),
    ("a41f0b553a07e79d", "compute"),
    ("a74a0746279f960d", "compute"),
    ("a96bb7e19625fc8d", "compute"),
    ("aeb93e0888250bd3", "compute"),
    ("afeea48bbb9913ad", "compute"),
    ("b0f711280e298008", "compute"),
    ("b1e1f8b58b12a8bb", "compute"),
    ("b58eb3ca6ee46427", "compute"),
    ("b96880482a17f632", "compute"),
    ("be1e7049f0bd75d0", "compute"),
    ("be59cd593738e557", "compute"),
    ("c2d3fdeffa839418", "compute"),
    ("c3f65a5eb6b8cbb3", "pixel"),
    ("c4183d3cbee28e8e", "compute"),
    ("c44697c4f620d86e", "compute"),
    ("ca91c1392fd098a4", "compute"),
    ("caf96a3229145fa6", "compute"),
    ("d3c330847c597f3c", "compute"),
    ("d50c03da6d935d87", "compute"),
    ("d5f6125b52723fc9", "compute"),
    ("d72397c79be4bd1a", "compute"),
    ("e8c962358d862e3f", "compute"),
    ("e9c39e7efe3c508d", "compute"),
    ("ecbdc68c0c21db6f", "compute"),
    ("f22a76fcb967ee59", "compute"),
    ("f607780aa8e502d0", "compute"),
    ("f656e96a62bb116b", "compute"),
    ("f76abe011ea678b3", "compute"),
    ("fb515ca95d694c18", "compute"),
    ("ffd9788ba9fec033", "compute"),
];

/// Retired `.hlsli` helper headers that were removed in `v3.0.0` or `v3.4.2`.
pub const RETIRED_SHADER_REPLACE_HEADERS: &[&str] = &[
    "classification_list_counts.hlsli",
    "rt_tile_classes.hlsli",
    "sr_temporal_resolve_common.hlsli",
    "trace_shadow_rays.hlsli",
];

/// Known `bin/shader-replace` directories (root plus variant subdirectories) where
/// shipped retired artifacts may reside after an in-place upgrade.
pub const RETIRED_SHADER_REPLACE_SUBDIRS: &[&str] = &[
    "",
    "heap-2097152",
    "counts",
    "counts/heap-2097152",
    "nvidia-od",
    "nvidia-od/heap-2097152",
    "full-rt",
    "full-rt/heap-2097152",
    "var-lds",
    "var-lds/heap-2097152",
    "no-local-exposure",
    "no-local-exposure/heap-2097152",
];

/// File suffixes belonging to a retired `(hash, stage)` shader stem.
/// Ordered longest-suffix-first so `_2m.dxil` matches before `.dxil`.
pub const RETIRED_STEM_SUFFIXES: &[&str] = &["_2m.dxil", ".dxil", ".views", ".interface", ".hlsl"];

/// Returns `true` if `(hash_hex, stage)` is a retired shipped `v2.8.0` shader stem.
#[must_use]
pub fn is_retired_shader_stem(hash_hex: &str, stage: &str) -> bool {
    let hash_lower = hash_hex.to_ascii_lowercase();
    let stage_lower = stage.to_ascii_lowercase();
    RETIRED_SHADER_REPLACE_STEMS
        .binary_search(&(hash_lower.as_str(), stage_lower.as_str()))
        .is_ok()
}

/// Returns `true` if `filename` (basename only, no path separators) is a known retired
/// shipped `v2.8.0` shader replacement artifact or retired `.hlsli` header.
///
/// Unknown custom mod files always return `false`.
#[must_use]
pub fn is_retired_replace_filename(filename: &str) -> bool {
    if filename.contains(['/', '\\']) {
        return false;
    }
    let lower = filename.to_ascii_lowercase();
    if RETIRED_SHADER_REPLACE_HEADERS.contains(&lower.as_str()) {
        return true;
    }
    for suffix in RETIRED_STEM_SUFFIXES {
        if let Some(stem) = lower.strip_suffix(suffix)
            && let Some((hash_part, stage_part)) = stem.split_once('.')
            && RETIRED_SHADER_REPLACE_STEMS
                .binary_search(&(hash_part, stage_part))
                .is_ok()
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_stems_are_sorted_unique_and_valid() {
        assert_eq!(RETIRED_SHADER_REPLACE_STEMS.len(), 77);
        for (idx, &(hash, stage)) in RETIRED_SHADER_REPLACE_STEMS.iter().enumerate() {
            assert_eq!(hash.len(), 16, "bad hash len: {hash}");
            assert!(
                hash.bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f')),
                "non-lowercase-hex hash: {hash}"
            );
            assert!(
                matches!(stage, "compute" | "pixel" | "vertex" | "mesh"),
                "unexpected stage: {stage}"
            );
            if idx > 0 {
                assert!(
                    RETIRED_SHADER_REPLACE_STEMS[idx - 1] < (hash, stage),
                    "RETIRED_SHADER_REPLACE_STEMS must be strictly sorted at index {idx}"
                );
            }
        }
    }

    #[test]
    fn active_v300_stems_and_custom_mods_are_never_marked_retired() {
        const ACTIVE_V300: [(&str, &str); 17] = [
            ("002e93a6cc2aa355", "compute"),
            ("07c93bfb77fecebb", "compute"),
            ("0e64f14fae060d04", "compute"),
            ("1f1fbd86759b3da2", "compute"),
            ("34fb51b8a0312e82", "compute"),
            ("4e9b58cc637d9272", "compute"),
            ("65de113e23fa4fdd", "compute"),
            ("67353810417f6c19", "compute"),
            ("7c649c422f6208e4", "pixel"),
            ("96ccb14ef981fd85", "compute"),
            ("a1bf269d5b19f025", "compute"),
            ("b1eb5db361c10621", "compute"),
            ("b8f3f7979d6bbc50", "compute"),
            ("c07823591d4c66c0", "compute"),
            ("dbdbf36298727135", "compute"),
            ("e4a9f58e3acfcf7b", "compute"),
            ("eae3498e6553afa8", "compute"),
        ];
        for (hash, stage) in ACTIVE_V300 {
            assert!(!is_retired_shader_stem(hash, stage));
            assert!(!is_retired_replace_filename(&format!(
                "{hash}.{stage}.dxil"
            )));
            assert!(!is_retired_replace_filename(&format!(
                "{hash}.{stage}.views"
            )));
            assert!(!is_retired_replace_filename(&format!(
                "{hash}.{stage}.interface"
            )));
        }
        assert!(!is_retired_replace_filename(
            "deadbeefcafebabe.compute.dxil"
        ));
        assert!(!is_retired_replace_filename("local_shadow_rayquery.hlsli"));
        assert!(!is_retired_replace_filename("view_heap_layout.hlsli"));
        assert!(!is_retired_replace_filename("sub/trace_shadow_rays.hlsli"));
    }

    #[test]
    fn retired_extensions_and_headers_match_case_insensitively() {
        assert!(is_retired_replace_filename("02737aba304c298a.compute.dxil"));
        assert!(is_retired_replace_filename(
            "02737aba304c298a.compute_2m.dxil"
        ));
        assert!(is_retired_replace_filename(
            "02737aba304c298a.compute.views"
        ));
        assert!(is_retired_replace_filename(
            "02737aba304c298a.compute.interface"
        ));
        assert!(is_retired_replace_filename("02737aba304c298a.compute.hlsl"));
        assert!(is_retired_replace_filename("191ECAED66EEA3B1.COMPUTE.DXIL"));
        assert!(is_retired_replace_filename("c3f65a5eb6b8cbb3.pixel.dxil"));
        assert!(is_retired_replace_filename("trace_shadow_rays.hlsli"));
        assert!(is_retired_replace_filename("rt_tile_classes.hlsli"));
        assert!(is_retired_replace_filename(
            "classification_list_counts.hlsli"
        ));
        assert!(is_retired_replace_filename("4031c6c05fa7ec48.compute.dxil"));
        assert!(is_retired_replace_filename("71883e40620a567a.compute.dxil"));
        assert!(is_retired_replace_filename("81c535cf85fd9fd5.compute.dxil"));
        assert!(is_retired_replace_filename(
            "sr_temporal_resolve_common.hlsli"
        ));
    }
}
