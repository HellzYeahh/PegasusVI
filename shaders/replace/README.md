# PegasusVI Replacement Shaders

Clean-room HLSL Shader Model 6.6 (`-HV 2021`) replacement shaders compiled into
`target/shader-replace/` by `apps/pegasus/build.rs` and loaded at runtime by
`crates/pegasus-gpu/src/shader_replace.rs`.

## File Layout and Naming

Every shader source file in this directory follows:

```
<16-lowercase-hex>.<stage>.hlsl
```

- `<16-lowercase-hex>`: the 64-bit program digest printed in runtime logs (`hash=`).
- `<stage>`: `compute` (`cs_6_6`), `pixel` (`ps_6_6`), `vertex` (`vs_6_6`), or
  `mesh` (`ms_6_6`), all compiled with entry point `main`.
- Optional sidecars beside the `.hlsl` source (copied verbatim into
  `target/shader-replace/` by `build.rs`):
  - `<hash>.<stage>.views`: host ray-tracing acceleration structure (`RTAS`)
    binding declarations for shaders that trace hardware TLAS views via
    `RayQuery`.
  - `<hash>.<stage>.interface`: minimal binding contract for console programs
    that do not pass through automatic binary translation.

At runtime `shader_replace::load_overrides` searches, in priority order:
1. `PEGASUS_SHADER_REPLACE=<windows path>` (set to `0`, `off`, `none`, or
   `disable` to bypass all replacements and use translated shaders only),
2. `<exe_dir>/shader-replace`,
3. `<exe_dir>/../../shader-replace`.

## Interface Contract

A replacement replaces shader code only; the host constructs the root signature,
populates user data, and binds views from the translated interface (or from the
console layout plus `.interface` when translation is unavailable).

- Do **not** embed `[RootSignature(...)]` in replacement HLSL; any DXIL
  container with an `RTS0` part is refused at load time.
- Every resource bound by the replacement DXIL (inspected via `PSV0` reflection)
  must be declared in the host interface, except host `RTAS` views added via
  `.views`.
- View types accessed through `ResourceDescriptorHeap` must match the descriptor
  types installed by the host: `ByteAddressBuffer` / `RWByteAddressBuffer` for
  raw and structured buffer views, `Buffer<float4>` / `RWBuffer<float4>` for
  typed format buffers, `Texture*<float4>` / `RWTexture*<float4>` for standard
  float/unorm textures, `Texture*<uint4>` for integer-format textures
  (`R16_UINT`, `X24_TYPELESS_G8_UINT`, matching `pegasus-shader`'s
  `texel_only_read_as_integer` lowering), and `RWTexture*<uint>` /
  `RWTexture*<uint2>` for 32/64-bit texture atomics.
- Vertex, pixel, and mesh replacements must match the exact input/output semantic
  signatures of the translated stage.

## Dual-Heap Portability (`view_heap_layout.hlsli`)

PegasusVI supports both portable `1,000,000`-view descriptor heaps (NVIDIA) and
uncapped `2,097,152`-view heaps (AMD Windows and Linux/Proton RADV).

Every replacement shader **must** `#include "view_heap_layout.hlsli"` and use
its symbolic constants instead of literal slot indices:

| Symbol | `1,000,000`-view heap | `2,097,152`-view heap | Role |
|---|---:|---:|---|
| `PEGASUS_VIEW_HEAP_SIZE` | `1000000u` | `2097152u` | Total host CBV/SRV/UAV heap views |
| `NULL_SLOT` | `999999u` | `2097151u` | Clamped null descriptor slot |
| `TITLE_LIMIT` | `606782u` | `1703934u` | End of title-addressable view slots |
| `HEAP_VIEW_SLOT` | `606783u` | `1703935u` | Raw view of title graphics heap for inline CBVs |

`apps/pegasus/build.rs` compiles every `.hlsl` file twice in parallel:
- Default `1M` build into `target/shader-replace/<stem>.dxil`
- `2M` build (`-DPEGASUS_VIEW_HEAP_SIZE=2097152u`) into
  `target/shader-replace/heap-2097152/<stem>.dxil`

At runtime `shader_replace::select_heap_binary` selects the binary matching the
device's probed descriptor heap limit and **fails closed** to the translated
shader if a `heap-2097152/` sidecar is missing on a `2M`-view host. Unit test
`shader_replace::tests::no_hlsl_source_hardcodes_1m_heap_slot_literals` enforces
that no literal `1M` slot constants leak into HLSL sources.

## Root Signature Register Map

### User Data (`b0, space0`)

```hlsl
cbuffer UserData : register(b0, space0) { uint4 ud[N / 4]; };
```

Root constants populated from the console user-data layout (table offsets, root
constants, and host-synthesized words such as `Other(256)` memory-directory slot,
`Other(257..=258)` buffer title addresses, `Other(259)` 16-byte raw-view bias,
`Other(260)` dispatch `SV_GroupID.x` chunk base, and `Other(261..=264)` RTAS
table descriptors).

### Reserved Host Registers (`space1`)

| Register | Type | Purpose |
|---|---|---|
| `b<slot>, t<slot>, u<slot>` | Root CBV / raw SRV / raw UAV | Title root descriptor at root parameter `<slot>` |
| `t248..t251` | `RaytracingAccelerationStructure` | Host TLAS views (`0..3`) |
| `t252` | `ByteAddressBuffer` | Table view slot lists: dword at `((table_ud + byte_off) >> 5u) << 2u` |
| `t253` | `ByteAddressBuffer` | Per-slot raw buffer alignment shift (`0, 4, 8, 12`) or `0x80` for heap RTAS slots |
| `t254`, `u253` | Raw SRV / UAV | Title physical-memory 64 KiB page directory and fault log |
| `t255` | `ByteAddressBuffer` | Per-slot buffer element stride (low 30 bits) and integer/signed flags (bits 30..31) |
| `u248..u251` | `RWByteAddressBuffer` | Per-TLAS instance pool offsets (when `.views` declares `positions`) |
| `u252` | `RWByteAddressBuffer` | Diagnostic ray-query counters (must stay strictly inside `#ifdef RT_COUNTS`) |
| `u254` | `RWByteAddressBuffer` | Triangle vertex-position pool (when `.views` declares `positions`) |

### Static Samplers (`s<n>, space0`)

`SamplerState` / `SamplerComparisonState` registers `s0..s<N-1>` in `space0`,
matching the console immediate sampler descriptors in slot order.

### Table Descriptor Addressing

- **View tables**: read `uint e = table_lists.Load(((table_ud + byte_off) >> 5u) << 2u);`
  and index `ResourceDescriptorHeap[min(e, NULL_SLOT)]`.
- **Constant buffers in tables**: if `(e >> 31u) != 0u`, the constant data lives
  inline inside `ResourceDescriptorHeap[HEAP_VIEW_SLOT]` at byte offset `e << 4u`;
  otherwise it starts at byte `0` of `ResourceDescriptorHeap[min(e, NULL_SLOT)]`.
- **Raw buffer views**: add `view_shifts.Load(min(e, 2097151u) << 2u)` to byte
  offsets (guarding 32-bit wrap) and clamp final offsets to `2147483584u`.
- **Sampler tables**: index `SamplerDescriptorHeap[(table_ud >> 4u) + idx]`.

## Sidecar Formats

### `.views` (Hardware Ray Tracing)

```
# <k 0..3> <root_param> <table_dword_multiple_of_8> [positions]
0 1 24
1 1 32 positions
heap
```

- Each numeric line binds host TLAS `t<248+k>, space1` from the title's
  descriptor at `(root_param, table_dword)`.
- Appending `positions` additionally binds the instance offset table
  `u<248+k>, space1`, the shared triangle position pool `u254, space1`, and
  diagnostic counters `u252, space1`.
- A `heap` line enables tracking view-heap slots that hold host TLAS views so
  the shader can safely test `view_shifts[slot] == 0x80` before tracing via
  `ResourceDescriptorHeap`.

### `.interface` (Standalone Interface Without Translation)

```
user <ud_dword> group-base
strides
sampler <slot> <w0_hex> <w1_hex> <w2_hex> <w3_hex> [compare]
```

Used only when the console shader cannot be automatically translated; builds the
host binding interface directly from the console root layout plus these entries.

## Build Pipeline and Variants

`apps/pegasus/build.rs` locates Windows Kits `dxc.exe` (or `$DXC`) and compiles
all `.hlsl` sources in parallel with `-T <stage>_6_6 -E main -HV 2021 -O3
-Qstrip_reflect`. Stale `.dxil`, `.views`, and `.interface` artifacts in
`target/shader-replace/` whose sources have been removed are pruned
automatically.

Specialized variant subdirectories (each paired with `heap-2097152/`):
- `full-rt/`: `FULL_RT=1` builds of RT shadow tile classifiers (`67353810417f6c19`,
  `4e9b58cc637d9272`) for the frame-graph RT shadow rate override.
- `counts/`: `RT_COUNTS=1` diagnostic builds of instrumented V-buffer RT shaders
  (enabled only when `PEGASUS_RT_COUNTS=1`).
- `var-lds/`: Agility `1.621` `VariableGroupSharedLimits` FP16 (`-enable-16bit-types`,
  `PEGASUS_VAR_LDS_91K=1`) builds (`34fb51b8a0312e82`).
- `no-local-exposure/`: `PEGASUS_DISABLE_LOCAL_EXPOSURE=1` composite build
  (`7c649c422f6208e4`).

To inspect a translated shader's exact host interface offline before writing a
replacement, save its console container with `PEGASUS_SHADER_SAVE=<dir>` and run:

```
pegasus translate <hash>.<stage>.cdxil --pipelines --list
```

## Pass 24A Tier-S Surgical Replacements

Clean-room dual-heap (`1M` / `2M`), Wave32/Wave64-portable SM 6.6 replacements
kept after the Pass 24 live RTX 5090 zero-trap A/B audit (all zero `[WaveSize]`
lock, zero `LDC >= 200 && VGPR >= 112` traps; foliage pixel candidates
`64ea0f3428db6a24` / `6539386abadf88c7` were reverted because translated + Pass 24B
`space2` codegen outperformed raw-heap HLSL on RTX 5090):

| File | Stage | Title Shader | Summary |
|---|---|---|---|
| `02384a60fda6f2d0.compute.hlsl` | `cs_6_6` | `CS_DefragHeap_ComputeRelocations` | Wave-portable `WavePrefixCountBits` / `WaveActiveCountBits` + compact `groupshared` merge replacing serial 1-lane scan |
| `240cb516c1af0bc3.compute.hlsl` | `cs_6_6` | `CS_ShadowRenderTiledMiscHair` | Clean-room sibling of `65de113e23fa4fdd`; 83 pure-ALU branches flattened, vectorized loads, 3 flat barriers, `s0..s4` |
| `2620618869072a85.compute.hlsl` | `cs_6_6` | `CS_RTConstantCostShadowsTileClassificationNormalCones` | Eliminates all 16 console Wave64 waterfalls, 2x 16-way fp16 VGPR switches, 4x branched RMWs; portable wave appends (`rt_lights=1` untouched) |
| `31d703207b51549a.compute.hlsl` | `cs_6_6` | `CS_ShadowRenderTiledMiscAlpha` | Clean-room sibling of `65de113e23fa4fdd`; 83 pure-ALU branches flattened, vectorized loads, 5 flat barriers, `s0..s4` |
