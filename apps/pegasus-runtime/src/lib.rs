//! `pegasus_runtime.dll`: Native PE64 runtime companion for PegasusVI (Pass 29 *Project Phoenix*).
//!
//! Exports:
//! - `pegasus_runtime_bootstrap(image_base, orig_entry_rva)` invoked by `.pgtext`
//!   before retail `WinMainCRTStartup` executes.
//! - Zero-overhead tail-jump forwarders for all 38 retail Xbox/GDKX imports
//!   (`xmem`, `AcpHal`, `chad`, `xapu`, `d3d12_xs`, `xg_xs`, `XCRDAPI`, `GameInputCreate`)
//!   plus 5 bonus exports, delegating directly to `pegasus-hle` with zero code duplication.

#![allow(non_snake_case)]

/// Pre-entry bootstrap invoked by the cached native executable's `.pgtext` stub.
///
/// Never unwinds across FFI; on fatal bootstrap error, prints a diagnostic to stderr
/// and terminates the process with a non-zero exit code so the launcher reports failure.
///
/// # Safety
/// Must be called once from `.pgtext` on the process's primary OS thread with `image_base`
/// equal to the natively loaded executable's `HMODULE` and `orig_entry_rva` matching its
/// original retail `AddressOfEntryPoint`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn pegasus_runtime_bootstrap(image_base: usize, orig_entry_rva: u32) {
    let outcome = std::panic::catch_unwind(|| {
        // SAFETY: Forwarded from `.pgtext` entry stub contract.
        unsafe { pegasus_app::run::bootstrap_native_pe(image_base, orig_entry_rva) }
    });

    match outcome {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            eprintln!("pegasus_runtime_bootstrap failed: {err:#}");
            use std::io::Write;
            let _ = std::io::stderr().flush();
            terminate_bootstrap_failure(0xE000_0029);
        }
        Err(_) => {
            eprintln!("pegasus_runtime_bootstrap panicked");
            use std::io::Write;
            let _ = std::io::stderr().flush();
            terminate_bootstrap_failure(0xE000_002A);
        }
    }
}

fn terminate_bootstrap_failure(code: u32) -> ! {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: Terminates current process cleanly on unrecoverable pre-entry error.
        unsafe { TerminateProcess(GetCurrentProcess(), code) };
    }
    std::process::exit(code as i32);
}

#[cfg(target_arch = "x86_64")]
macro_rules! export_forwarders {
    ( $( $alias:ident => $target:path ),* $(,)? ) => {
        $(
            /// Zero-overhead tail-jump DLL export forwarding to the corresponding `pegasus-hle` routine.
            ///
            /// # Safety
            /// Invoked exclusively across the Win64 PE IAT ABI matching the target Xbox/GDKX export.
            #[unsafe(no_mangle)]
            #[unsafe(naked)]
            pub unsafe extern "system" fn $alias() {
                core::arch::naked_asm!(
                    "jmp {func}",
                    func = sym $target,
                );
            }
        )*
    };
}

#[cfg(target_arch = "x86_64")]
export_forwarders!(
    // xmem.dll (12 retail + 1 bonus)
    pegasus_rt_XMemAlloc => pegasus_hle::modules::xmem::XMemAlloc,
    pegasus_rt_XMemAllocDefault => pegasus_hle::modules::xmem::XMemAllocDefault,
    pegasus_rt_XMemAllocatePhysicalPages => pegasus_hle::modules::xmem::XMemAllocatePhysicalPages,
    pegasus_rt_XMemFree => pegasus_hle::modules::xmem::XMemFree,
    pegasus_rt_XMemFreeDefault => pegasus_hle::modules::xmem::XMemFreeDefault,
    pegasus_rt_XMemFreePhysicalPages => pegasus_hle::modules::xmem::XMemFreePhysicalPages,
    pegasus_rt_XMemGetWorkingSetStatistics => pegasus_hle::modules::xmem::XMemGetWorkingSetStatistics,
    pegasus_rt_XMemIsToolsMemAvailable => pegasus_hle::modules::xmem::XMemIsToolsMemAvailable,
    pegasus_rt_XMemMapPhysicalPages => pegasus_hle::modules::xmem::XMemMapPhysicalPages,
    pegasus_rt_XMemMapPhysicalPagesScatter => pegasus_hle::modules::xmem::XMemMapPhysicalPagesScatter,
    pegasus_rt_XMemTransferMemory => pegasus_hle::modules::xmem::XMemTransferMemory,
    pegasus_rt_XMemVirtualAlloc => pegasus_hle::modules::xmem::XMemVirtualAlloc,
    pegasus_rt_XMemVirtualQuery => pegasus_hle::modules::xmem::XMemVirtualQuery,

    // AcpHal.dll (9 retail + 1 bonus)
    pegasus_rt_AcpHalAllocateShapeContexts => pegasus_hle::modules::audio::AcpHalAllocateShapeContexts,
    pegasus_rt_AcpHalCreate => pegasus_hle::modules::audio::AcpHalCreate,
    pegasus_rt_AcpHalReleaseShapeContexts => pegasus_hle::modules::audio::AcpHalReleaseShapeContexts,
    pegasus_rt_ApuAlloc => pegasus_hle::modules::audio::ApuAlloc,
    pegasus_rt_ApuCreateHeap => pegasus_hle::modules::audio::ApuCreateHeap,
    pegasus_rt_ApuFree => pegasus_hle::modules::audio::ApuFree,
    pegasus_rt_ApuHeapGetState => pegasus_hle::modules::audio::ApuHeapGetState,
    pegasus_rt_ApuIsVirtualAddressValid => pegasus_hle::modules::audio::ApuIsVirtualAddressValid,
    pegasus_rt_ApuMapApuAddress => pegasus_hle::modules::audio::ApuMapApuAddress,
    pegasus_rt_ApuMapVirtualAddress => pegasus_hle::modules::audio::ApuMapVirtualAddress,

    // chad.dll (5 retail)
    pegasus_rt_XDspActivate => pegasus_hle::modules::dsp::XDspActivate,
    pegasus_rt_XDspConnectWithMaximumStreamLimit => pegasus_hle::modules::dsp::XDspConnectWithMaximumStreamLimit,
    pegasus_rt_XDspDeactivate => pegasus_hle::modules::dsp::XDspDeactivate,
    pegasus_rt_XDspDisconnect => pegasus_hle::modules::dsp::XDspDisconnect,
    pegasus_rt_XDspSubmitCommand => pegasus_hle::modules::dsp::XDspSubmitCommand,

    // xapu.dll (5 retail)
    pegasus_rt_XApuConnect => pegasus_hle::modules::apu::XApuConnect,
    pegasus_rt_XApuDequeueResult => pegasus_hle::modules::apu::XApuDequeueResult,
    pegasus_rt_XApuDisconnect => pegasus_hle::modules::apu::XApuDisconnect,
    pegasus_rt_XApuEnqueueCommand => pegasus_hle::modules::apu::XApuEnqueueCommand,
    pegasus_rt_XApuGetResultCount => pegasus_hle::modules::apu::XApuGetResultCount,

    // d3d12_xs.dll (3 retail + 2 bonus)
    pegasus_rt_D3D12ConfigureVirtualMemoryX => pegasus_hle::modules::d3d12x::D3D12ConfigureVirtualMemoryX,
    pegasus_rt_D3D12CreateRootSignatureDeserializer => pegasus_hle::modules::d3d12x::D3D12CreateRootSignatureDeserializer,
    pegasus_rt_D3D12SerializeRootSignature => pegasus_hle::modules::d3d12x::D3D12SerializeRootSignature,
    pegasus_rt_D3D12SerializeVersionedRootSignature => pegasus_hle::modules::d3d12x::D3D12SerializeVersionedRootSignature,
    pegasus_rt_D3D12XboxCreateDevice => pegasus_hle::modules::d3d12x::D3D12XboxCreateDevice,

    // xg_xs.dll (2 retail)
    pegasus_rt_XGCreateTextureComputer => pegasus_hle::modules::xg::XGCreateTextureComputer,
    pegasus_rt_XGSuggestSwizzleMode => pegasus_hle::modules::xg::XGSuggestSwizzleMode,

    // XCRDAPI.dll (1 retail)
    pegasus_rt_DStorageGetFactory => pegasus_hle::modules::dstorage::DStorageGetFactory,

    // GameInput.dll (#1 rewritten to named GameInputCreate)
    pegasus_rt_GameInputCreate => pegasus_hle::modules::gameinput::GameInputCreate,
);
