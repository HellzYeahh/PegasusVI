//! Semantic pass tags and verified RAGE shader hash classifier (Section 4.5
//! Cold Wire).
//!
//! Zero runtime overhead unless queried; hash classification uses stack-only
//! ASCII lowercasing with zero heap allocations.

/// Semantic GPU pass category recognized by the Omnissiah Frame Graph.
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FgPassTag {
    #[default]
    Unknown = 0,
    ShadowCsm = 1,
    GBufferOpaque = 2,
    RtTlasBuild = 3,
    LightClusterCull = 4,
    ShadowTileRt = 5,
    GiScreenProbeResolve = 6,
    ReflectionsRayPrePass = 7,
    WaterReflections = 8,
    DeferredLightingComposite = 9,
    PreUpscaleHdr = 10,
    Upscale = 11,
    PostTonemap = 12,
}

impl FgPassTag {
    /// Short snake_case identifier suitable for telemetry, logs, and F10 JSON.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::ShadowCsm => "shadow_csm",
            Self::GBufferOpaque => "gbuffer_opaque",
            Self::RtTlasBuild => "rt_tlas_build",
            Self::LightClusterCull => "light_cluster_cull",
            Self::ShadowTileRt => "shadow_tile_rt",
            Self::GiScreenProbeResolve => "gi_screen_probe_resolve",
            Self::ReflectionsRayPrePass => "reflections_ray_pre_pass",
            Self::WaterReflections => "water_reflections",
            Self::DeferredLightingComposite => "deferred_lighting_composite",
            Self::PreUpscaleHdr => "pre_upscale_hdr",
            Self::Upscale => "upscale",
            Self::PostTonemap => "post_tonemap",
        }
    }
}

/// Classifies a 16-hex-character shader digest (case-insensitive) into its
/// verified [`FgPassTag`]. Unknown or malformed hashes return [`FgPassTag::Unknown`].
pub fn classify_shader_hash(hash: &str) -> FgPassTag {
    let raw = hash.as_bytes();
    if raw.len() != 16 {
        return FgPassTag::Unknown;
    }
    let mut lower = [0u8; 16];
    for (dst, &src) in lower.iter_mut().zip(raw) {
        *dst = src.to_ascii_lowercase();
    }
    let Ok(norm) = std::str::from_utf8(&lower) else {
        return FgPassTag::Unknown;
    };
    match norm {
        // Directional Cascaded Shadow Maps (raster & tiled cascade shadows)
        "3084ebdc38f9b9ec" // PS_CascadeShadows_texture
        | "ff2afa5e9a460ff0" // MSNC_CascadeShadows_skinned
        | "9b330a4c15bc3e97" // MSNC_CascadeShadows_depthOnly
        | "cf7742ebb4352857" // MST_CascadeShadows_PNTri
        | "191ecaed66eea3b1" // CS_ShadowTiledCascades
        => FgPassTag::ShadowCsm,

        // Deferred Opaque GBuffer geometry (props, foliage, terrain, vehicles)
        "6539386abadf88c7" // PS_PropFoliageDeferred_33e09f97
        | "89a622617919c92a" // MSNC_PropFoliageSkinDeferred
        | "64ea0f3428db6a24" // PS_PropFoliageDeferred_490a951c
        | "adc5c689b0552cc2" // MS_PropFoliageDeferred
        | "d9fcb8a4425fc59b" // PS_DeferredTexturedStdNC
        | "df4b2c7798c14c90" // MS_TransformTerrainNormalTint
        | "02ff12078399abd9" // PS_TexturedDeferred_11edf958
        | "56a84ca73fca9a9c" // MST_TerrainTransform
        | "b0e293b1b8fa5a77" // PS_DeferredTextured_a9c57b97
        | "fe660f2d6d57de76" // MSNC_TransformSkinD
        | "43e24028d4a1faef" // PS_DeferredTextured_c5fd36bb
        | "b7a81f5b96f4ca93" // MS_TransformD_c5fd36bb
        | "47ec43235084505f" // PS_DeferredTextured_942fcba4
        | "903776ba469c8bac" // MS_TransformD_942fcba4
        | "26319e68357cef57" // PS_DeferredTextured_aa5a1a1b
        | "bad29c92addfa881" // MS_Transform_0c91b99b
        | "19acd330dacc8f32" // PS_VehicleDeferred
        | "0a2ea81ca59d6510" // MSR_VehicleTransformSkinD
        => FgPassTag::GBufferOpaque,

        // Tiled RT & local shadow tracing, shadow masks, tile classifiers, and spatial shadow denoising
        "2620618869072a85" // CS_RTConstantCostShadowsTileClassificationNormalCones
        | "67353810417f6c19" // CS_CalcRTClassificationListCounts
        | "4e9b58cc637d9272" // CS_WriteRTClassificationResults
        | "ffd9788ba9fec033" // CS_RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled
        | "693d1d787d4a22eb" // CS_RTShadowTrace32TemporalHQ_OneOver4RPP_Tiled
        | "7ec122fc9eedf367" // CS_RTShadowTrace32TemporalHQ_OneOver8RPP_Tiled
        | "65de113e23fa4fdd" // CS_ShadowRenderTiledMisc
        | "31d703207b51549a" // CS_ShadowRenderTiledMiscAlpha
        | "240cb516c1af0bc3" // CS_ShadowRenderTiledMiscHair
        | "1d44a723bdebbf27" // CS_ShadowRenderTiledMiscHairAlpha
        | "ef05293f6107fc99" // CS_DensityShadowMapCheckerboard
        | "47608b6c13152cd1" // CS_GenerateShadowMasksCheckerboard
        | "b1eb5db361c10621" // CS_DenoiseShadowMaskPoissonDisc
        | "c07823591d4c66c0" // CS_DenoiseShadowMaskPoissonDiscPacked
        | "0ea6fac38d096770" // CS_DenoiseShadowMaskLDS
        | "a7ea75e2653e54d1" // CS_DenoiseShadowMaskLDSPacked
        | "04e36794ef6fdf63" // CS_DenoiseShadowMask
        | "1963cfb471a3cf19" // CS_DenoiseShadowMaskPacked
        | "96ccb14ef981fd85" // CS_TraceShadowRays_Eighth
        | "0e64f14fae060d04" // CS_TraceShadowRays_Quarter
        | "002e93a6cc2aa355" // CS_TraceShadowRays_Half
        | "dbdbf36298727135" // CS_TraceShadowRays_FullAdaptive
        | "07c93bfb77fecebb" // CS_TraceShadowRays_Full
        => FgPassTag::ShadowTileRt,

        // GI screen-probe temporal resolve, final gather, and irradiance cache
        "34fb51b8a0312e82" // CS_GI_ScreenProbeResolve / CS_ScreenProbes_TemporalResolve
        | "2dc364df5d3278b8" // CS_FinalGather_0_1_1_0
        | "940c2635dc1312f4" // CS_FinalGather_1_1_1_0
        | "5a51983c7d66607b" // CS_IrradianceCache_ShadeVerify
        | "8bbcbda6008eaa37" // CS_Gather_Classified_2
        | "915ed81ea580a276" // CS_Gather_Classified_3
        | "c7feccae4e01e454" // CS_Gather_Classified_0
        => FgPassTag::GiScreenProbeResolve,

        // Ray-traced reflections ray-binning, spatial filtering, and temporal resolve
        "6d7fe7745ab9c6d8" // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
        | "41d9434155880e8a" // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
        | "08e50a381bf0a55d" // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared
        | "8e5d070d8d4793ea" // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
        | "0fa0a1fcb90a8d21" // CS_RaytraceVBuffer_ShaderBinning
        | "381ef16494cc782d" // CS_RaytraceVBuffer_ShaderBinning_WithFar
        | "63381c3250b287fa" // CS_SpatialFilter_Std
        | "ff6fdf23ce0b9048" // CS_SpatialFilter
        | "71883e40620a567a" // CS_TemporalResolve2_Opaque_FrameStatistics
        | "3c9d23fa83d63d43" // CS_TemporalResolveOpaque2
        | "81c535cf85fd9fd5" // CS_TemporalResolveOpaque
        | "4031c6c05fa7ec48" // CS_TemporalResolveOpaque_FrameStatistics
        | "b74ef432b1989b12" // CS_RaytracingResolve_a26571a0
        | "a5dcdb5ab74beaeb" // CS_RaytracingResolve_a463d683
        => FgPassTag::ReflectionsRayPrePass,

        // Water reflection classification, ray pre-pass (SSR & pure RT twin),
        // ray budgeting/binning (filtered by ud[6] == 2 for Water), and temporal resolve
        "0e366d15868e17bd" // CS_Classification_Water
        | "11276d0c8bbe180a" // CS_RayPrePass_Water_SSR
        | "049459e0c78e0d50" // CS_RayPrePass_Water (SSR-less pure RT twin)
        | "03e3e26783a5799b" // CS_RayBudgeting_Cull_RayBinning
        | "9a33a94e28209a2f" // CS_TemporalResolve2_Water
        => FgPassTag::WaterReflections,

        // Deferred lighting & material composite
        "1cd9bc634417a981" // TL_PS_PBR_MATERIAL_STANDARD
        | "48e74d16cbfa45e3" // TL_PS_NoDir_PBR_STANDARD
        | "f0c91b4d2578f5bf" // CS_GenerateMaterialMasks
        | "6f225b641c5b0708" // CS_TransmissionVolumetrics_LocalLights
        => FgPassTag::DeferredLightingComposite,

        // PostFX composite & tone mapping
        "7c649c422f6208e4" // PS_PostFX_CompositeToneMap
        => FgPassTag::PostTonemap,

        _ => FgPassTag::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_verified_title_shader_hashes() {
        assert_eq!(
            classify_shader_hash("65de113e23fa4fdd"),
            FgPassTag::ShadowTileRt
        );
        assert_eq!(
            classify_shader_hash("34fb51b8a0312e82"),
            FgPassTag::GiScreenProbeResolve
        );
        assert_eq!(
            classify_shader_hash("b1eb5db361c10621"),
            FgPassTag::ShadowTileRt
        );
        assert_eq!(
            classify_shader_hash("96ccb14ef981fd85"),
            FgPassTag::ShadowTileRt
        );
        assert_eq!(
            classify_shader_hash("002e93a6cc2aa355"),
            FgPassTag::ShadowTileRt
        );
        assert_eq!(
            classify_shader_hash("dbdbf36298727135"),
            FgPassTag::ShadowTileRt
        );
        assert_eq!(
            classify_shader_hash("6d7fe7745ab9c6d8"),
            FgPassTag::ReflectionsRayPrePass
        );
        assert_eq!(
            classify_shader_hash("7c649c422f6208e4"),
            FgPassTag::PostTonemap
        );
        assert_eq!(
            classify_shader_hash("191ecaed66eea3b1"),
            FgPassTag::ShadowCsm
        );
        assert_eq!(
            classify_shader_hash("6539386abadf88c7"),
            FgPassTag::GBufferOpaque
        );
        assert_eq!(
            classify_shader_hash("1cd9bc634417a981"),
            FgPassTag::DeferredLightingComposite
        );
        // Section 4.5 Water RT reflection hashes
        for h in [
            "0e366d15868e17bd",
            "11276d0c8bbe180a",
            "049459e0c78e0d50",
            "03e3e26783a5799b",
            "9a33a94e28209a2f",
        ] {
            assert_eq!(
                classify_shader_hash(h),
                FgPassTag::WaterReflections,
                "expected WaterReflections for {h}"
            );
        }
        // Section 4.5 RT local/directional shadow classifier & trace hashes
        for h in [
            "2620618869072a85",
            "67353810417f6c19",
            "4e9b58cc637d9272",
            "ffd9788ba9fec033",
            "693d1d787d4a22eb",
            "7ec122fc9eedf367",
            "0e64f14fae060d04",
            "07c93bfb77fecebb",
            "c07823591d4c66c0",
            "240cb516c1af0bc3",
        ] {
            assert_eq!(
                classify_shader_hash(h),
                FgPassTag::ShadowTileRt,
                "expected ShadowTileRt for {h}"
            );
        }
    }

    #[test]
    fn handles_uppercase_and_unknown_hashes() {
        assert_eq!(
            classify_shader_hash("34FB51B8A0312E82"),
            FgPassTag::GiScreenProbeResolve
        );
        assert_eq!(classify_shader_hash(""), FgPassTag::Unknown);
        assert_eq!(classify_shader_hash("deadbeef"), FgPassTag::Unknown);
        assert_eq!(classify_shader_hash("0000000000000000"), FgPassTag::Unknown);
    }

    #[test]
    fn tag_names_are_distinct_and_non_empty() {
        let all = [
            FgPassTag::Unknown,
            FgPassTag::ShadowCsm,
            FgPassTag::GBufferOpaque,
            FgPassTag::RtTlasBuild,
            FgPassTag::LightClusterCull,
            FgPassTag::ShadowTileRt,
            FgPassTag::GiScreenProbeResolve,
            FgPassTag::ReflectionsRayPrePass,
            FgPassTag::WaterReflections,
            FgPassTag::DeferredLightingComposite,
            FgPassTag::PreUpscaleHdr,
            FgPassTag::Upscale,
            FgPassTag::PostTonemap,
        ];
        for (i, &tag) in all.iter().enumerate() {
            assert!(!tag.as_str().is_empty());
            assert_eq!(tag as usize, i);
        }
    }
}
