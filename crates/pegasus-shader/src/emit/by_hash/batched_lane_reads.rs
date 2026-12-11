// @pegasus-shader-data
// Compute shaders whose back-to-back cross-half `v_readlane_b32` operations in
// an all-lane block are coalesced into one shared LDS barrier pair.
hash_set![
    // 27 consecutive `v_readlane_b32` reads from lane 0 at 0x2878..0x2a3c
    // broadcasting reduced SH coefficients (2 barriers total instead of 54).
    0x0a5d_4f90_47b3_dce4 => "CS_IrradianceCache_IntegrateIrradianceSH",
]
