// @pegasus-shader-data
// Single-wave compute shaders whose LDS tree reductions execute exclusively
// inside lanes 0..31 (one Wave32 half), requiring group barriers only between
// reduction rounds rather than inside each round.
hash_set![
    // Five sequential halving rounds (K = 32, 16, 8, 4, 2) over four lane-indexed
    // SH LDS arrays followed by lane-0 readback. Every writer in a round satisfies
    // lane < 32 and writes only its own slot, so inter-round half-wave meetings
    // preserve full visibility.
    0x0a5d_4f90_47b3_dce4 => "CS_IrradianceCache_IntegrateIrradianceSH",
]
