// @pegasus-shader-data
// Shaders that intentionally read LDS past their highest written byte offset,
// paired with the exact byte boundary above which `ds_read` returns zero.
hash_kv_table![
    // Writes LDS[0] (flag) plus an 8x8 sample cache of positions at 4 + 4*c and
    // radiance triplets at 260 + 12*c (total 1028 bytes). At full-resolution GI
    // trace, the 5x5 neighborhood lookup reaches offsets 1028..1244; returning 0
    // marks empty neighbor cells cleanly (paired with cell clamping in `code.rs`).
    0x7188_3e40_620a_567a => 1028 ; "CS_TemporalResolve2_Opaque_FrameStatistics",
]
