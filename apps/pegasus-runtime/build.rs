//! Build script for `pegasus_runtime.dll`:
//! 1. Delay-loads `d3d12.dll`, `dxgi.dll`, and `d3dcompiler_47.dll` so Windows never
//!    loads Direct3D / DXGI before `pegasus_runtime_bootstrap()` reserves low-4 GiB VA.
//! 2. Exports `pegasus_runtime_bootstrap` and all Xbox/GDKX HLE symbols via explicit
//!    `/EXPORT:<PublicName>=pegasus_rt_<PublicName>` aliases, avoiding any linker symbol
//!    collision with Windows SDK import libraries (`d3d12.lib`, `gameinput.lib`, etc.).

const XBOX_EXPORTS: &[&str] = &[
    // xmem.dll (12 retail + 1 bonus)
    "XMemAlloc",
    "XMemAllocDefault",
    "XMemAllocatePhysicalPages",
    "XMemFree",
    "XMemFreeDefault",
    "XMemFreePhysicalPages",
    "XMemGetWorkingSetStatistics",
    "XMemIsToolsMemAvailable",
    "XMemMapPhysicalPages",
    "XMemMapPhysicalPagesScatter",
    "XMemTransferMemory",
    "XMemVirtualAlloc",
    "XMemVirtualQuery",
    // AcpHal.dll (9 retail + 1 bonus)
    "AcpHalAllocateShapeContexts",
    "AcpHalCreate",
    "AcpHalReleaseShapeContexts",
    "ApuAlloc",
    "ApuCreateHeap",
    "ApuFree",
    "ApuHeapGetState",
    "ApuIsVirtualAddressValid",
    "ApuMapApuAddress",
    "ApuMapVirtualAddress",
    // chad.dll (5 retail)
    "XDspActivate",
    "XDspConnectWithMaximumStreamLimit",
    "XDspDeactivate",
    "XDspDisconnect",
    "XDspSubmitCommand",
    // xapu.dll (5 retail)
    "XApuConnect",
    "XApuDequeueResult",
    "XApuDisconnect",
    "XApuEnqueueCommand",
    "XApuGetResultCount",
    // d3d12_xs.dll (3 retail + 2 bonus)
    "D3D12ConfigureVirtualMemoryX",
    "D3D12CreateRootSignatureDeserializer",
    "D3D12SerializeRootSignature",
    "D3D12SerializeVersionedRootSignature",
    "D3D12XboxCreateDevice",
    // xg_xs.dll (2 retail)
    "XGCreateTextureComputer",
    "XGSuggestSwizzleMode",
    // XCRDAPI.dll (1 retail)
    "DStorageGetFactory",
    // GameInput.dll (#1 rewritten to named GameInputCreate)
    "GameInputCreate",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let is_msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if !is_msvc {
        return;
    }

    // Delay-load D3D12/DXGI so OS loading of `pegasus_runtime.dll` never claims low-4 GiB VA
    // before `xmem::reserve_low_4g_headroom()` executes in `pegasus_runtime_bootstrap`.
    println!("cargo:rustc-cdylib-link-arg=/DELAYLOAD:d3d12.dll");
    println!("cargo:rustc-cdylib-link-arg=/DELAYLOAD:dxgi.dll");
    println!("cargo:rustc-cdylib-link-arg=/DELAYLOAD:d3dcompiler_47.dll");
    println!("cargo:rustc-cdylib-link-arg=delayimp.lib");

    // Export bootstrap and all Xbox/GDKX symbols cleanly without colliding with Windows libs.
    println!("cargo:rustc-cdylib-link-arg=/EXPORT:pegasus_runtime_bootstrap");
    for sym in XBOX_EXPORTS {
        println!("cargo:rustc-cdylib-link-arg=/EXPORT:{sym}=pegasus_rt_{sym}");
    }
}
