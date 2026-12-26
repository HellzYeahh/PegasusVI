//! `d3d12_xs.dll` HLE export surface backed by `pegasus-gpu`.
//!
//! Exposes Xbox Series D3D12 device initialization, virtual memory configuration,
//! root-signature serialization/deserialization, and the `IID_ID3D12Device` data symbol.

use std::ffi::c_void;
use std::path::PathBuf;

use pegasus_gpu::device as gpu_device;
use pegasus_gpu::object::{HRESULT, Iid, Object};
use pegasus_gpu::root as gpu_root;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};

use crate::{HleExport, HleModule};

pub use pegasus_gpu::{
    pipeline::{
        block_until_built, feed_watchdog_at, keep_pso_resident, save_pipeline_cache,
        stacks_at_stall,
    },
    shader_replace,
};

/// Configures persistent host shader translation and compiled pipeline cache paths.
pub fn use_shader_cache(shader_cache_dir: PathBuf) {
    let pipeline_cache_dir = shader_cache_dir.with_file_name("pipelines");
    pegasus_gpu::pipeline::use_pipeline_cache(pipeline_cache_dir);
    pegasus_gpu::shader_cache::use_shader_cache(shader_cache_dir);
}

/// Fatal GPU failure callback registered on device creation.
///
/// Flushes input shutdown, records the cause in the crash log, and exits immediately
/// with `DXGI_ERROR_DEVICE_REMOVED` to mirror console termination semantics.
fn abort_on_gpu_failure(reason: &str) -> ! {
    const DXGI_ERR_DEVICE_REMOVED: u32 = 0x887A_0005;
    crate::modules::gameinput::shutdown();
    pegasus_loader::log_crash(&format!("pegasus: host GPU failure: {reason}"));
    // SAFETY: Terminating the current process with a Win32 exit status has no memory preconditions.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERR_DEVICE_REMOVED) };
    unreachable!("TerminateProcess does not return for current process")
}

/// `D3D12XboxCreateDevice` entry point.
///
/// Wires `xmem`'s allocator (honoring title-exported allocation hooks) and fatal-error
/// handler into `pegasus-gpu` prior to creating the device instance.
#[allow(non_snake_case)]
pub extern "system" fn D3D12XboxCreateDevice(
    adapter_ptr: *const c_void,
    create_params: *const u32,
    requested_iid: *const Iid,
    out_device: *mut *const Object,
) -> HRESULT {
    pegasus_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
    pegasus_gpu::on_failure(abort_on_gpu_failure);
    gpu_device::create(adapter_ptr, create_params, requested_iid, out_device)
}

pub use gpu_device::configure_virtual_memory as D3D12ConfigureVirtualMemoryX;
pub use gpu_root::create_deserializer as D3D12CreateRootSignatureDeserializer;
pub use gpu_root::serialize as D3D12SerializeRootSignature;
pub use gpu_root::serialize_versioned as D3D12SerializeVersionedRootSignature;

pub(crate) fn module() -> HleModule {
    const SERVED_DLLS: &[&str] = &["d3d12_xs.dll"];
    let table = [
        (
            "D3D12ConfigureVirtualMemoryX",
            D3D12ConfigureVirtualMemoryX as *const () as usize,
        ),
        (
            "D3D12XboxCreateDevice",
            D3D12XboxCreateDevice as *const () as usize,
        ),
        (
            "D3D12SerializeRootSignature",
            D3D12SerializeRootSignature as *const () as usize,
        ),
        (
            "D3D12SerializeVersionedRootSignature",
            D3D12SerializeVersionedRootSignature as *const () as usize,
        ),
        (
            "D3D12CreateRootSignatureDeserializer",
            D3D12CreateRootSignatureDeserializer as *const () as usize,
        ),
        // Data import: address of the static IID_ID3D12Device GUID bytes.
        ("IID_ID3D12Device", (&raw const gpu_device::IID) as usize),
    ];

    HleModule {
        name: "d3d12x",
        dlls: SERVED_DLLS,
        exports: table
            .into_iter()
            .map(|(name, address)| HleExport { name, address })
            .collect(),
    }
}
