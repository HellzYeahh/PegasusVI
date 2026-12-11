// @pegasus-shader-data
// Compute shaders whose LDS `ds_add` / `ds_add_rtn` atomics are lowered via a
// compare-exchange loop rather than `atomicrmw add`.
hash_set![
    // Particle update setup: subtracts each thread's allocation count from LDS[0]
    // by adding the negated value via `ds_add_rtn_u32` at 0x6ac. Native NVIDIA
    // D3D12 PSO compilation rejects negated operands on LDS `atomicrmw add` with
    // E_OUTOFMEMORY (0x8007000E); a CAS loop produces identical results cleanly.
    0x7f61_193d_2c0e_5f22 => "CS_BeginUpdate",
]
