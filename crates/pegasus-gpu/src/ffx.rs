//! PegasusVI dynamic loader and C-ABI bridge for AMD FidelityFX (`amd_fidelityfx_loader_dx12.dll`).
//!
//! Dynamically resolves the five FidelityFX API entry points from `PEGASUS_FSR_PATH`
//! without static linking, enabling FSR 3.1 / FSR 4 upscaling (`crate::fsr`) and
//! frame interpolation (`crate::fsrfg`) across AMD, NVIDIA, and Intel GPUs.

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::Interface;
use windows_sys::Win32::System::LibraryLoader as loader;

/// FidelityFX return codes (`FfxApiReturnCodes`).
pub const OK: u32 = 0; // FFX_API_RETURN_OK
pub const ERROR: u32 = 1; // FFX_API_RETURN_ERROR
pub const UNKNOWN_DESCTYPE: u32 = 2; // FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE
pub const PARAMETER: u32 = 6; // FFX_API_RETURN_ERROR_PARAMETER

/// FidelityFX chained descriptor structure identifiers (`ffx_api.h` & effect headers).
pub const QUERY_GET_VERSIONS: u64 = 4u64;
pub const QUERY_GET_PROVIDER_VERSION: u64 = 6u64;
pub const CREATE_BACKEND_DX12: u64 = 0x0000_0002u64;
pub const CREATE_UPSCALE: u64 = 0x0001_0000u64;
pub const DISPATCH_UPSCALE: u64 = 0x0001_0001u64;
pub const QUERY_UPSCALE_JITTER_PHASE_COUNT: u64 = 0x0001_0004u64;
pub const QUERY_UPSCALE_JITTER_OFFSET: u64 = 0x0001_0005u64;
pub const QUERY_UPSCALE_GPU_MEMORY: u64 = 0x0001_0008u64;
pub const CREATE_UPSCALE_VERSION: u64 = 0x0001_000Bu64;
pub const CREATE_FRAMEGENERATION: u64 = 0x0002_0001u64;
pub const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002u64;
pub const DISPATCH_FRAMEGENERATION: u64 = 0x0002_0003u64;
pub const DISPATCH_FRAMEGENERATION_PREPARE: u64 = 0x0002_0004u64;
pub const QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE: u64 = 0x0002_0007u64;
pub const DISPATCH_FRAMEGENERATION_PREPARE_CAMERAINFO: u64 = 0x0002_000Au64;
pub const DISPATCH_FRAMEGENERATION_PREPARE_V2: u64 = 0x0002_000Cu64;
pub const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000Eu64;

/// FidelityFX resource state bitmasks (`FfxApiResourceState`).
pub const STATE_UNORDERED_ACCESS: u32 = 0x02;
pub const STATE_COMPUTE_READ: u32 = 0x04;
pub const STATE_PIXEL_COMPUTE_READ: u32 = 0x0C;

/// C-ABI `FfxApiResourceDescription`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxResourceDesc {
    // FFX texture/buffer metadata
    pub kind: u32,      // FfxApiResourceType
    pub format: u32,    // FfxApiSurfaceFormat
    pub width: u32,     // texel width
    pub height: u32,    // texel height
    pub depth: u32,     // array size or 3D depth
    pub mip_count: u32, // mip level count
    pub flags: u32,     // resource flags
    pub usage: u32,     // FfxApiResourceUsage
}

/// C-ABI `FfxApiResource`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxResource {
    // FFX resource binding
    pub resource: *mut c_void,        // underlying ID3D12Resource*
    pub description: FfxResourceDesc, // surface shape metadata
    pub state: u32,                   // FfxApiResourceState
}

impl FfxResource {
    /// Null / unbound FidelityFX resource sentinel.
    pub const NONE: Self = Self {
        resource: std::ptr::null_mut::<c_void>(),
        description: FfxResourceDesc {
            // zeroed metadata
            kind: 0,
            format: 0,
            width: 0,
            height: 0,
            depth: 0,
            mip_count: 0,
            flags: 0,
            usage: 0,
        },
        state: 0,
    };
}

/// Translates a `DXGI_FORMAT` into the corresponding `FfxApiSurfaceFormat` code.
pub fn surface_format(fmt: dxgi::DXGI_FORMAT) -> u32 {
    match fmt {
        dxgi::DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        dxgi::DXGI_FORMAT_R32G32B32A32_UINT => 2,
        dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        dxgi::DXGI_FORMAT_R32G32_FLOAT => 6,
        dxgi::DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
        | dxgi::DXGI_FORMAT_X24_TYPELESS_G8_UINT
        | dxgi::DXGI_FORMAT_R8_UINT => 7,
        dxgi::DXGI_FORMAT_R24G8_TYPELESS
        | dxgi::DXGI_FORMAT_D24_UNORM_S8_UINT
        | dxgi::DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        | dxgi::DXGI_FORMAT_R32_UINT => 8,
        dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        dxgi::DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        dxgi::DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        dxgi::DXGI_FORMAT_R11G11B10_FLOAT => 16,
        dxgi::DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        dxgi::DXGI_FORMAT_R16G16_FLOAT => 18,
        dxgi::DXGI_FORMAT_R16G16_UINT => 19,
        dxgi::DXGI_FORMAT_R16_FLOAT => 21,
        dxgi::DXGI_FORMAT_R16_UINT => 22,
        dxgi::DXGI_FORMAT_D16_UNORM | dxgi::DXGI_FORMAT_R16_UNORM => 23,
        dxgi::DXGI_FORMAT_R16_SNORM => 24,
        dxgi::DXGI_FORMAT_R8_UNORM | dxgi::DXGI_FORMAT_A8_UNORM => 25,
        dxgi::DXGI_FORMAT_R8G8_UNORM => 26,
        dxgi::DXGI_FORMAT_R8G8_UINT => 27,
        dxgi::DXGI_FORMAT_R32G8X24_TYPELESS
        | dxgi::DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | dxgi::DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        | dxgi::DXGI_FORMAT_D32_FLOAT
        | dxgi::DXGI_FORMAT_R32_FLOAT => 28,
        dxgi::DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        dxgi::DXGI_FORMAT_R32G32_TYPELESS => 31,
        dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        dxgi::DXGI_FORMAT_R16G16_TYPELESS => 33,
        dxgi::DXGI_FORMAT_R16_TYPELESS => 34,
        dxgi::DXGI_FORMAT_R8_TYPELESS => 35,
        dxgi::DXGI_FORMAT_R8G8_TYPELESS => 36,
        dxgi::DXGI_FORMAT_R32_TYPELESS => 37,
        dxgi::DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTH: u32 = 1 << 2;
const USAGE_STENCIL: u32 = 1 << 5;

/// Computes `FfxApiResourceUsage` bitmask from a D3D12 resource format and flags,
/// ensuring typeless depth/stencil targets (`R32_TYPELESS`, `R32G8X24_TYPELESS`, etc.)
/// created with `ALLOW_DEPTH_STENCIL` advertise `DEPTHTARGET` (+ `STENCILTARGET`) to
/// FidelityFX 4.1.2 SR and 4.0.2 FG.
fn resource_usage(fmt: dxgi::DXGI_FORMAT, flags: d3d12::D3D12_RESOURCE_FLAGS) -> u32 {
    let mut usage = match fmt {
        dxgi::DXGI_FORMAT_D16_UNORM | dxgi::DXGI_FORMAT_D32_FLOAT => USAGE_DEPTH,
        dxgi::DXGI_FORMAT_D24_UNORM_S8_UINT | dxgi::DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
            USAGE_DEPTH | USAGE_STENCIL
        }
        dxgi::DXGI_FORMAT_R24G8_TYPELESS | dxgi::DXGI_FORMAT_R32G8X24_TYPELESS
            if flags.contains(d3d12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) =>
        {
            USAGE_DEPTH | USAGE_STENCIL
        }
        _ if flags.contains(d3d12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) => USAGE_DEPTH,
        _ => 0,
    };
    if flags.contains(d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        usage |= USAGE_UAV;
    }
    usage
}

/// Wraps a host `ID3D12Resource` into an `FfxApiResource` with its current `state`.
pub fn resource(tex: &d3d12::ID3D12Resource, state: u32) -> FfxResource {
    // SAFETY: live D3D12 resource reference.
    let d3d = unsafe { tex.GetDesc() };
    let usage = resource_usage(d3d.Format, d3d.Flags);

    let kind = match (d3d.Dimension, d3d.DepthOrArraySize) {
        (d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE1D, _) => 1,
        (d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6) => 3,
        (d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D, _) => 2,
        (d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE3D, _) => 4,
        _ => 0,
    };
    let meta = FfxResourceDesc {
        kind,
        format: surface_format(d3d.Format),
        width: d3d.Width as u32,
        height: d3d.Height,
        depth: u32::from(d3d.DepthOrArraySize),
        mip_count: u32::from(d3d.MipLevels),
        flags: 0,
        usage,
    };
    FfxResource {
        resource: tex.as_raw(),
        description: meta,
        state,
    }
}

/// C-ABI `ffxApiHeader` chaining link.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxHeader {
    // chained descriptor header
    pub kind: u64,            // FFX descriptor type id
    pub next: *mut FfxHeader, // next chained descriptor
}

impl FfxHeader {
    // descriptor header helpers
    pub const fn of_kind(kind: u64) -> Self {
        Self {
            kind,
            next: std::ptr::null_mut(),
        }
    }
}

/// C-ABI `ffxCreateBackendDX12Desc`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxDx12Backend {
    // DX12 backend chain node
    pub header: FfxHeader,   // CREATE_BACKEND_DX12 header
    pub device: *mut c_void, // ID3D12Device*
}

#[repr(C)]
struct VersionsQueryDesc {
    hdr: FfxHeader,
    effect_desc_kind: u64,
    d3d_device: *mut c_void,
    out_count: *mut u64,
    out_ids: *mut u64,
    out_names: *mut *const u8,
}

/// C-ABI `ffxQueryGetProviderVersion`.
#[repr(C)]
pub struct FfxProviderVersion {
    // provider version query node
    pub header: FfxHeader, // QUERY_GET_PROVIDER_VERSION header
    pub id: u64,           // provider numeric ID
    pub name: *const u8,   // static C string owned by runtime
}

pub type Context = *mut c_void; // opaque FFX context pointer
type FnCreate = unsafe extern "C" fn(*mut Context, *mut FfxHeader, *const c_void) -> u32;
type FnDestroy = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;
type FnConfigure = unsafe extern "C" fn(*mut Context, *const FfxHeader) -> u32;
type FnQuery = unsafe extern "C" fn(*mut Context, *mut FfxHeader) -> u32;
type FnDispatch = unsafe extern "C" fn(*mut Context, *const FfxHeader) -> u32;

/// Dynamically loaded FidelityFX C function table.
pub struct FfxTable {
    // FFX loader exports
    pub create: FnCreate,
    pub destroy: FnDestroy,
    pub configure: FnConfigure,
    pub query: FnQuery,
    pub dispatch: FnDispatch,
}

static LOADED_API: OnceLock<FfxTable> = OnceLock::new();

/// Returns the loaded FidelityFX function table if [`load_once`] succeeded.
pub fn table() -> Option<&'static FfxTable> {
    LOADED_API.get()
}

/// Constructs a DX12 backend descriptor pointing at the host D3D12 device.
pub fn dx12_backend() -> Option<FfxDx12Backend> {
    // host device backend desc
    let gpu = crate::host::host()?;
    let hdr = FfxHeader::of_kind(CREATE_BACKEND_DX12);
    Some(FfxDx12Backend {
        header: hdr,
        device: gpu.device.as_raw(),
    })
}

fn resolve_symbol(module_handle: usize, symbol: &CStr) -> Result<usize, String> {
    // SAFETY: valid DLL handle and NUL-terminated ASCII symbol name.
    unsafe { loader::GetProcAddress(module_handle as _, symbol.as_ptr().cast()) }
        .map(|addr| addr as usize)
        .ok_or_else(|| format!("missing FidelityFX export {}", symbol.to_string_lossy()))
}

/// Invokes an external FidelityFX runtime DLL entry point inside SEH isolation so an
/// incompatible or faulting `amd_fidelityfx_*.dll` (e.g. FSR 4 DLL on RDNA 2) degrades
/// cleanly instead of terminating the process silently.
pub(crate) fn call_guarded(
    label: &str,
    f: impl FnOnce() -> u32,
) -> Result<u32, crate::pipeline::seh_guard::SehFault> {
    let _ctx = pegasus_core::crash_context::ContextGuard::enter(label);
    match crate::pipeline::seh_guard::invoke_guarded(|| Ok(f())) {
        Ok(Ok(rc)) => Ok(rc),
        Ok(Err(_)) => Ok(ERROR),
        Err(fault) => {
            tracing::error!(
                op = label,
                exception_code = format_args!("{:#010x}", fault.code),
                exception_loc = %crate::pipeline::seh_guard::resolve_fault_location(fault.addr),
                "pegasus ffx: caught hardware SEH exception inside FidelityFX runtime DLL"
            );
            eprintln!("pegasus ffx: caught {fault} during {label}; disabling failing FSR path");
            Err(fault)
        }
    }
}

/// Enumerates `(version_id, name)` pairs offered by the FidelityFX loader for `effect_desc_kind`.
pub fn versions(effect_desc_kind: u64) -> Vec<(u64, String)> {
    let (Some(table), Some(host)) = (table(), crate::host::host()) else {
        return Vec::new();
    };
    query_versions(effect_desc_kind, host.device.as_raw(), |query| {
        call_guarded("ffxQuery(versions)", || {
            // SAFETY: the count is live throughout both calls. The second call
            // also has arrays sized by the first.
            unsafe { (table.query)(std::ptr::null_mut(), &mut query.hdr) }
        })
        .unwrap_or(ERROR)
    })
    .unwrap_or_default()
}

#[derive(Debug, PartialEq)]
enum VersionError {
    Count(u32),
    List(u32),
}

fn query_versions(
    effect_desc_kind: u64,
    device: *mut c_void,
    mut run: impl FnMut(&mut VersionsQueryDesc) -> u32,
) -> Result<Vec<(u64, String)>, VersionError> {
    let mut num_versions = 0u64;
    let mut query = VersionsQueryDesc {
        hdr: FfxHeader::of_kind(QUERY_GET_VERSIONS),
        effect_desc_kind,
        d3d_device: device,
        out_count: &mut num_versions,
        out_ids: std::ptr::null_mut(),
        out_names: std::ptr::null_mut(),
    };
    match run(&mut query) {
        OK if num_versions == 0 => return Ok(Vec::new()),
        OK if num_versions > 1024 => return Err(VersionError::Count(ERROR)),
        OK => {}
        status => return Err(VersionError::Count(status)),
    }
    let cap = num_versions as usize;
    let mut id_buf = vec![0u64; cap];
    let mut name_buf = vec![std::ptr::null::<u8>(); cap];
    query.out_ids = id_buf.as_mut_ptr();
    query.out_names = name_buf.as_mut_ptr();
    let status = run(&mut query);
    if status != OK {
        return Err(VersionError::List(status));
    }
    let mut out = Vec::with_capacity(cap);
    for idx in 0..cap {
        let label = if name_buf[idx].is_null() {
            // A missing name reads "?", as the prepare line and fsr::runtime_version() showed it.
            "?".to_owned()
        } else {
            // SAFETY: runtime-owned NUL-terminated ASCII provider version string.
            unsafe { CStr::from_ptr(name_buf[idx].cast()) }
                .to_string_lossy()
                .into_owned()
        };
        out.push((id_buf[idx], label));
    }
    Ok(out)
}

#[test]
fn version_query_separates_empty_and_failed_stages() {
    let probe = |count, first, second| {
        query_versions(CREATE_UPSCALE, std::ptr::null_mut(), |q| {
            // SAFETY: query_versions supplies the count, then both arrays of length two.
            unsafe {
                if q.out_ids.is_null() {
                    assert!(q.out_names.is_null());
                    *q.out_count = count;
                    return first;
                }
                assert_eq!(count, 2);
                *q.out_ids = 7;
                *q.out_ids.add(1) = 9;
                *q.out_names = c"sample".as_ptr().cast();
                // Preserve the original capacity even when the list call changes the count.
                *q.out_count = 1;
                second
            }
        })
    };
    assert_eq!(probe(0, OK, 1), Ok(vec![]));
    assert_eq!(probe(2, 5, OK), Err(VersionError::Count(5)));
    assert_eq!(probe(2, OK, 8), Err(VersionError::List(8)));
    assert_eq!(
        probe(2, OK, OK),
        Ok(vec![(7, "sample".into()), (9, "?".into())])
    );
    assert_eq!(probe(4096, OK, OK), Err(VersionError::Count(ERROR)));
}

#[test]
fn resource_usage_flags_cover_typeless_depth_stencil_and_uav() {
    let none = d3d12::D3D12_RESOURCE_FLAG_NONE;
    let dsv = d3d12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let uav = d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    assert_eq!(
        resource_usage(dxgi::DXGI_FORMAT_D32_FLOAT, none),
        USAGE_DEPTH
    );
    assert_eq!(
        resource_usage(dxgi::DXGI_FORMAT_D32_FLOAT_S8X24_UINT, none),
        USAGE_DEPTH | USAGE_STENCIL
    );
    assert_eq!(
        resource_usage(dxgi::DXGI_FORMAT_R32_TYPELESS, dsv),
        USAGE_DEPTH
    );
    assert_eq!(
        resource_usage(dxgi::DXGI_FORMAT_R32G8X24_TYPELESS, dsv),
        USAGE_DEPTH | USAGE_STENCIL
    );
    assert_eq!(
        resource_usage(dxgi::DXGI_FORMAT_R24G8_TYPELESS, dsv),
        USAGE_DEPTH | USAGE_STENCIL
    );
    assert_eq!(resource_usage(dxgi::DXGI_FORMAT_R32_TYPELESS, none), 0);
    assert_eq!(
        resource_usage(dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT, uav),
        USAGE_UAV
    );
}

/// Queries the active provider version name bound to an initialized FidelityFX context.
pub fn provider(ctx: &mut Context) -> Option<String> {
    let table = table()?;
    let mut query = FfxProviderVersion {
        header: FfxHeader::of_kind(QUERY_GET_PROVIDER_VERSION),
        id: 0,
        name: std::ptr::null(),
    };
    let rc = call_guarded("ffxQuery(provider)", || {
        // SAFETY: valid initialized context pointer and writable query descriptor.
        unsafe { (table.query)(ctx, &mut query.header) }
    })
    .unwrap_or(ERROR);
    if rc != OK || query.name.is_null() {
        return None;
    }
    // SAFETY: runtime-owned NUL-terminated string.
    let name = unsafe { CStr::from_ptr(query.name.cast()) };
    Some(name.to_string_lossy().into_owned())
}

/// Loads `amd_fidelityfx_loader_dx12.dll` from `PEGASUS_FSR_PATH` (cached once per run).
pub fn load_once() -> Result<String, String> {
    // one-time loader init
    static INIT_STATUS: OnceLock<Result<String, String>> = OnceLock::new();
    INIT_STATUS.get_or_init(load_runtime).clone()
}

const FSR_LOADER_DLL: &str = "amd_fidelityfx_loader_dx12.dll";

fn candidate_fsr_dll_paths(
    env_dir: Option<&str>,
    exe_dir: Option<&std::path::Path>,
) -> Vec<std::path::PathBuf> {
    if let Some(dir) = env_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let base = std::path::Path::new(dir.trim_end_matches(['\\', '/']));
        return vec![base.join(FSR_LOADER_DLL)];
    }
    let mut out = Vec::new();
    if let Some(ed) = exe_dir {
        out.push(ed.join("fsr").join(FSR_LOADER_DLL));
        out.push(ed.join(FSR_LOADER_DLL));
    }
    out
}

fn resolve_fsr_dll_path(
    env_dir: Option<&str>,
    exe_dir: Option<&std::path::Path>,
) -> Result<std::path::PathBuf, String> {
    let candidates = candidate_fsr_dll_paths(env_dir, exe_dir);
    if env_dir.map(str::trim).is_some_and(|s| !s.is_empty()) {
        return candidates.into_iter().next().ok_or_else(|| {
            format!("PEGASUS_FSR_PATH invalid (expected folder containing {FSR_LOADER_DLL})")
        });
    }
    if let Some(found) = candidates.iter().find(|p| p.is_file()) {
        return Ok(found.clone());
    }
    Err(format!(
        "PEGASUS_FSR_PATH unset and {FSR_LOADER_DLL} not found in <exe_dir>\\fsr or <exe_dir>"
    ))
}

#[test]
fn fsr_auto_probe_checks_fsr_subdir_before_exe_dir() {
    let root = std::env::temp_dir().join(format!("pegasus-fsr-probe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let fsr_dir = root.join("fsr");
    std::fs::create_dir_all(&fsr_dir).unwrap();

    // Neither present -> error.
    assert!(resolve_fsr_dll_path(None, Some(&root)).is_err());

    // Flat exe_dir present -> resolves flat.
    let flat_dll = root.join(FSR_LOADER_DLL);
    std::fs::write(&flat_dll, b"flat").unwrap();
    assert_eq!(resolve_fsr_dll_path(None, Some(&root)).unwrap(), flat_dll);

    // Subdir fsr/ present -> takes precedence over flat exe_dir.
    let sub_dll = fsr_dir.join(FSR_LOADER_DLL);
    std::fs::write(&sub_dll, b"sub").unwrap();
    assert_eq!(resolve_fsr_dll_path(None, Some(&root)).unwrap(), sub_dll);

    // Explicit PEGASUS_FSR_PATH wins over auto-probe.
    assert_eq!(
        resolve_fsr_dll_path(Some(r"C:\CustomFsr\"), Some(&root)).unwrap(),
        std::path::PathBuf::from(r"C:\CustomFsr").join(FSR_LOADER_DLL)
    );

    let _ = std::fs::remove_dir_all(&root);
}

fn load_runtime() -> Result<String, String> {
    if crate::host::host().is_none() {
        return Err(String::from("no host D3D12 device"));
    }
    let env_dir = pegasus_core::env::var("PEGASUS_FSR_PATH").ok();
    let exe_path = pegasus_core::runtime_exe_path().ok();
    let exe_dir = exe_path.as_deref().and_then(std::path::Path::parent);
    let dll_path_buf = resolve_fsr_dll_path(env_dir.as_deref(), exe_dir)?;
    let dll_path = dll_path_buf.to_string_lossy().into_owned();
    let wide_path: Vec<u16> = dll_path.encode_utf16().chain([0]).collect();

    // SAFETY: NUL-terminated UTF-16 DLL path loaded with altered search path to resolve sibling effect DLLs.
    let hmod = unsafe {
        loader::LoadLibraryExW(
            wide_path.as_ptr(),
            std::ptr::null_mut(),
            loader::LOAD_WITH_ALTERED_SEARCH_PATH,
        )
    };
    if hmod.is_null() {
        return Err(format!("could not load FidelityFX loader at {dll_path}"));
    }
    let handle_num = hmod as usize;
    let fn_create = resolve_symbol(handle_num, c"ffxCreateContext")?;
    let fn_destroy = resolve_symbol(handle_num, c"ffxDestroyContext")?;
    let fn_configure = resolve_symbol(handle_num, c"ffxConfigure")?;
    let fn_query = resolve_symbol(handle_num, c"ffxQuery")?;
    let fn_dispatch = resolve_symbol(handle_num, c"ffxDispatch")?;

    // SAFETY: exported symbol addresses match `ffx_api.h` C ABI function signatures.
    let table = unsafe {
        FfxTable {
            // resolved FFX vtable
            create: std::mem::transmute::<usize, FnCreate>(fn_create),
            destroy: std::mem::transmute::<usize, FnDestroy>(fn_destroy),
            configure: std::mem::transmute::<usize, FnConfigure>(fn_configure),
            query: std::mem::transmute::<usize, FnQuery>(fn_query),
            dispatch: std::mem::transmute::<usize, FnDispatch>(fn_dispatch),
        }
    };
    let _ = LOADED_API.set(table);

    let join_names = |desc_ty: u64| -> String {
        let list: Vec<String> = versions(desc_ty)
            .into_iter()
            .map(|(_, label)| label)
            .collect();
        if list.is_empty() {
            String::from("none")
        } else {
            list.join(", ")
        }
    };
    let sr_list = join_names(CREATE_UPSCALE);
    let fg_list = join_names(CREATE_FRAMEGENERATION);
    let summary =
        format!("FidelityFX loader {dll_path}; upscalers [{sr_list}]; frame-gen [{fg_list}]");
    Ok(summary)
}
