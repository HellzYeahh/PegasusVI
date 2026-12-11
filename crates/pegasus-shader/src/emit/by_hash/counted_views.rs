// @pegasus-shader-data
// Shaders that load a 4-dword buffer descriptor solely to inspect its element
// count (dword 2) without issuing any buffer memory operation through that view.
hash_set![
    // Shallow-water 16x16 min-timestep reduction: loads SRV descriptor at table +0
    // (stride 16) into s[0:3], exits immediately if dword 2 == 0, and never accesses
    // the buffer payload.
    0xceb5_eb68_cd99_cb07 => "CS_MinTimestepReduce",
]
