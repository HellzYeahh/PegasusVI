// @pegasus-shader-data
// Single-wave compute shaders holding wave-uniform data inside VGPRs.
// Enabling `emit::alike` lets first-lane reads resolve without LDS round-trips
// and allows branches on wave-uniform VGPR predicates to stay synchronized across
// Wave32 half-waves.
hash_set![
    // 64x1x1 SH probe integration (one lane per 8x8 sample): readfirstlane sites
    // consume scalar reciprocals, probe coordinates, neighbor vectors, and loop
    // counters that hold identical bits in every active lane.
    0x0a5d_4f90_47b3_dce4 => "CS_IrradianceCache_IntegrateIrradianceSH",
    // Probe shading variants (also in `whole.rs`): entry-block readfirstlane sites
    // and wave-wide scalar branches over ORed volume/light masks stay uniform.
    0xa53a_7977_fe76_2268 => "CS_IrradianceCache_Shade",
    0xbe14_e72d_8636_2031 => "CS_IrradianceCache_ShadeSecondary",
]
