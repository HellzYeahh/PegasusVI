//! PegasusVI NVIDIA Nsight Aftermath GPU crash-dump integration (`feature = "aftermath"`).
//!
//! Dynamically loads `GFSDK_Aftermath_Lib.x64.dll` (API 2.27) when
//! `PEGASUS_AFTERMATH=<dir>` is set on native Windows, registers D3D12 resource
//! tracking and deferred shader debug info callbacks, and writes `.nv-gpudmp`,
//! decoded `.json`, and `.nvdbg` shader symbol files on a GPU fault.

use std::ffi::{c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::core::Interface;
use windows_sys::Win32::Foundation::SYSTEMTIME;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::SystemInformation::GetLocalTime;

const AFTERMATH_API_VERSION: u32 = 0x21B;
const AFTERMATH_DLL_NAME: &str = "GFSDK_Aftermath_Lib.x64.dll";
const WATCH_API_DX: u32 = 0x1;
const FEATURE_DEFER_SHADER_DEBUG: u32 = 0x1;
const DX12_FEATURES: u32 = 0x2 | 0x8;
const JSON_DECODE_FLAGS: u32 = 0x3FFF & !0x100;
const DESC_KEY_APP_NAME: u32 = 0x1;

const DUMP_STATUS_NOT_STARTED: u32 = 0;
const DUMP_STATUS_FAILED: u32 = 2;
const DUMP_STATUS_FINISHED: u32 = 4;
const DUMP_STATUS_UNKNOWN: u32 = 5;

const POST_DUMP_EXIT_GRACE_SECS: u64 = 15;

type CrashBlobCallback = unsafe extern "C" fn(*const c_void, u32, *mut c_void);
type AddDescFn = unsafe extern "C" fn(u32, *const c_char);
type DescriptionCallback = unsafe extern "C" fn(AddDescFn, *mut c_void);

type AftermathRc = u32;
type FnEnableCrashDumps = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    Option<CrashBlobCallback>,
    Option<CrashBlobCallback>,
    Option<DescriptionCallback>,
    *const c_void,
    *mut c_void,
) -> AftermathRc;
type FnDx12Init = unsafe extern "C" fn(u32, u32, *mut c_void) -> AftermathRc;
type FnGetStatus = unsafe extern "C" fn(*mut u32) -> AftermathRc;
type FnGetShaderId = unsafe extern "C" fn(u32, *const c_void, u32, *mut [u64; 2]) -> AftermathRc;
type FnCreateDecoder =
    unsafe extern "C" fn(u32, *const c_void, u32, *mut *mut c_void) -> AftermathRc;
type FnDestroyDecoder = unsafe extern "C" fn(*mut c_void) -> AftermathRc;
type FnGenJson = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u32,
) -> AftermathRc;
type FnGetJson = unsafe extern "C" fn(*mut c_void, u32, *mut c_char) -> AftermathRc;

struct AftermathRuntime {
    output_dir: PathBuf,
    dx12_init: FnDx12Init,
    get_status: FnGetStatus,
    get_shader_id: FnGetShaderId,
    create_decoder: FnCreateDecoder,
    destroy_decoder: FnDestroyDecoder,
    generate_json: FnGenJson,
    get_json: FnGetJson,
}

static RUNTIME: OnceLock<AftermathRuntime> = OnceLock::new();

fn output_directory() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_AFTERMATH").filter(|s| !s.is_empty())?;
        let under_wine = crate::host::on_wine();
        if under_wine {
            tracing::warn!("pegasus aftermath disabled under Wine/Proton");
            return None;
        }
        Some(PathBuf::from(raw))
    })
    .as_ref()
}

/// Returns true when Aftermath dump capture is requested on native Windows.
pub(crate) fn wanted() -> bool {
    output_directory().is_some()
}

fn succeeded(code: u32) -> bool {
    (code & 0xFFF0_0000) != 0xBAD0_0000
}

fn format_error(code: u32) -> String {
    let label = match code {
        0xBAD0_0001 => "API version mismatch",
        0xBAD0_0003 => "non-NVIDIA adapter",
        0xBAD0_0007 => "NvAPI version too old",
        0xBAD0_0009 => "already initialized",
        0xBAD0_000B => "driver initialization failed",
        0xBAD0_000C => "driver too old",
        0xBAD0_0014 => "unsupported D3D12 runtime",
        0xBAD0_0015 => "conflicting D3D12 hook (e.g. PIX) active",
        0xBAD0_0016 => "disabled via registry ForceOff",
        _ => "unrecognized error",
    };
    format!("{label} ({code:#x})")
}

/// Loads `GFSDK_Aftermath_Lib.x64.dll` and enables GPU crash-dump collection before device creation.
pub(crate) use init_crash_dumps as enable;

pub(crate) fn init_crash_dumps() {
    let Some(out_dir) = output_directory() else {
        return;
    };
    if let Err(err) = std::fs::create_dir_all(out_dir) {
        tracing::warn!(dir = %out_dir.display(), %err, "pegasus aftermath: cannot create dump directory");
        return;
    }

    let dll_path =
        match pegasus_core::env::var_os("PEGASUS_AFTERMATH_PATH").filter(|s| !s.is_empty()) {
            Some(custom_dir) => PathBuf::from(custom_dir).join(AFTERMATH_DLL_NAME),
            None => PathBuf::from(AFTERMATH_DLL_NAME),
        };
    let wide_path: Vec<u16> = dll_path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: NUL-terminated UTF-16 DLL path.
    let module = unsafe { LoadLibraryW(wide_path.as_ptr()) };
    if module.is_null() {
        let err = std::io::Error::last_os_error();
        tracing::warn!(dll = %dll_path.display(), %err, "pegasus aftermath: failed to load SDK library");
        return;
    }

    macro_rules! load_sym {
        ($sym:literal, $ty:ty) => {{
            // SAFETY: NUL-terminated symbol lookup against a pinned module handle.
            let raw = unsafe { GetProcAddress(module, concat!($sym, "\0").as_ptr()) };
            let Some(func) = raw else {
                tracing::warn!(dll = %dll_path.display(), symbol = $sym, "pegasus aftermath: missing export");
                return;
            };
            // SAFETY: ABI matches NVIDIA Nsight Aftermath 2.27 C header declaration.
            unsafe { std::mem::transmute::<_, $ty>(func) }
        }};
    }

    let enable_dumps = load_sym!("GFSDK_Aftermath_EnableGpuCrashDumps", FnEnableCrashDumps);
    let rt = AftermathRuntime {
        output_dir: out_dir.clone(),
        dx12_init: load_sym!("GFSDK_Aftermath_DX12_Initialize", FnDx12Init),
        get_status: load_sym!("GFSDK_Aftermath_GetCrashDumpStatus", FnGetStatus),
        get_shader_id: load_sym!(
            "GFSDK_Aftermath_GetShaderDebugInfoIdentifier",
            FnGetShaderId
        ),
        create_decoder: load_sym!(
            "GFSDK_Aftermath_GpuCrashDump_CreateDecoder",
            FnCreateDecoder
        ),
        destroy_decoder: load_sym!(
            "GFSDK_Aftermath_GpuCrashDump_DestroyDecoder",
            FnDestroyDecoder
        ),
        generate_json: load_sym!("GFSDK_Aftermath_GpuCrashDump_GenerateJSON", FnGenJson),
        get_json: load_sym!("GFSDK_Aftermath_GpuCrashDump_GetJSON", FnGetJson),
    };

    // SAFETY: static `extern "C"` callbacks remain valid for process lifetime.
    let status = unsafe {
        enable_dumps(
            AFTERMATH_API_VERSION,
            WATCH_API_DX,
            FEATURE_DEFER_SHADER_DEBUG,
            Some(crash_dump_cb),
            Some(shader_debug_cb),
            Some(app_desc_cb),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    if !succeeded(status) {
        tracing::warn!(error = %format_error(status), "pegasus aftermath: EnableGpuCrashDumps rejected");
        return;
    }
    let _ = RUNTIME.set(rt);
}

/// Attaches Aftermath resource tracking and shader debug symbols to `device`.
pub(crate) use attach_device as initialize;

pub(crate) fn attach_device(device: &d3d12::ID3D12Device) {
    let Some(rt) = RUNTIME.get() else {
        return;
    };
    // SAFETY: `device` is a live D3D12 device created after `enable()`.
    let status = unsafe { (rt.dx12_init)(AFTERMATH_API_VERSION, DX12_FEATURES, device.as_raw()) };
    if succeeded(status) {
        tracing::debug!(dir = %rt.output_dir.display(), "pegasus aftermath attached to host D3D12 device");
    } else {
        tracing::warn!(error = %format_error(status), "pegasus aftermath DX12 initialization failed");
    }
}

/// Waits after device removal for NVIDIA's driver thread to finish writing the crash dump.
pub(crate) use await_crash_dump as wait_dump;

pub(crate) fn await_crash_dump() {
    let Some(rt) = RUNTIME.get() else {
        return;
    };
    let start = Instant::now();
    let mut state = DUMP_STATUS_UNKNOWN;
    loop {
        // SAFETY: polling status pointer into local u32.
        let rc = unsafe { (rt.get_status)(&mut state) };
        if !succeeded(rc) {
            tracing::error!(error = %format_error(rc), "pegasus aftermath status poll failed");
            return;
        }
        let timeout_s = if state == DUMP_STATUS_NOT_STARTED || state == DUMP_STATUS_UNKNOWN {
            10
        } else {
            30
        };
        if state == DUMP_STATUS_FINISHED
            || state == DUMP_STATUS_FAILED
            || start.elapsed() > Duration::from_secs(timeout_s)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    match state {
        DUMP_STATUS_FINISHED => {}
        DUMP_STATUS_FAILED => tracing::error!("pegasus aftermath driver dump collection failed"),
        DUMP_STATUS_NOT_STARTED | DUMP_STATUS_UNKNOWN => {
            tracing::error!("pegasus aftermath timed out after 10s with no GPU fault reported");
        }
        other => tracing::error!(
            state = other,
            "pegasus aftermath timed out after 30s waiting for dump completion"
        ),
    }
}

fn local_timestamp() -> String {
    let mut st = SYSTEMTIME::default();
    // SAFETY: valid mutable pointer to `SYSTEMTIME`.
    unsafe { GetLocalTime(&mut st) };
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond
    )
}

impl AftermathRuntime {
    unsafe fn decode_json(&self, blob: *const c_void, size: u32) -> Result<Vec<u8>, String> {
        let mut dec_handle: *mut c_void = std::ptr::null_mut();
        let rc =
            unsafe { (self.create_decoder)(AFTERMATH_API_VERSION, blob, size, &mut dec_handle) };
        if !succeeded(rc) {
            return Err(format_error(rc));
        }

        let mut json_len = 0u32;
        let mut status = unsafe {
            (self.generate_json)(
                dec_handle,
                JSON_DECODE_FLAGS,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut json_len,
            )
        };
        let mut buf = vec![0u8; json_len as usize];
        if succeeded(status) && json_len > 0 {
            status = unsafe { (self.get_json)(dec_handle, json_len, buf.as_mut_ptr().cast()) };
        }
        unsafe { (self.destroy_decoder)(dec_handle) };

        if !succeeded(status) {
            return Err(format_error(status));
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        Ok(buf)
    }
}

unsafe extern "C" fn crash_dump_cb(blob: *const c_void, size: u32, _ctx: *mut c_void) {
    let Some(rt) = RUNTIME.get() else {
        return;
    };
    if blob.is_null() {
        return;
    }
    // SAFETY: Aftermath runtime guarantees `blob` is valid for `size` bytes during callback.
    let bytes = unsafe { std::slice::from_raw_parts(blob.cast::<u8>(), size as usize) };
    let pid = std::process::id();
    let dump_path = rt
        .output_dir
        .join(format!("pegasus-{pid}-{}.nv-gpudmp", local_timestamp()));

    match std::fs::write(&dump_path, bytes) {
        Ok(()) => {
            tracing::error!(path = %dump_path.display(), bytes = size, "pegasus aftermath wrote GPU crash dump")
        }
        Err(err) => {
            tracing::error!(path = %dump_path.display(), %err, "pegasus aftermath failed to save crash dump")
        }
    }

    // SAFETY: `blob` and `size` remain valid for the duration of the callback.
    match unsafe { rt.decode_json(blob, size) } {
        Ok(json_bytes) => {
            let json_path = dump_path.with_extension("json");
            match std::fs::write(&json_path, json_bytes) {
                Ok(()) => {
                    tracing::error!(path = %json_path.display(), "pegasus aftermath wrote decoded JSON")
                }
                Err(err) => {
                    tracing::error!(path = %json_path.display(), %err, "pegasus aftermath failed to save JSON")
                }
            }
        }
        Err(reason) => tracing::error!(%reason, "pegasus aftermath JSON decode failed"),
    }

    let _ = std::thread::Builder::new().name(String::from("pegasus-aftermath-exit")).spawn(|| {
        std::thread::sleep(Duration::from_secs(POST_DUMP_EXIT_GRACE_SECS));
        let msg = format!(
            "NVIDIA Aftermath wrote a GPU crash dump {POST_DUMP_EXIT_GRACE_SECS}s ago without clean process exit"
        );
        crate::host::end_on_gpu_failure(format_args!("{msg}"));
    });
}

unsafe extern "C" fn shader_debug_cb(blob: *const c_void, size: u32, _ctx: *mut c_void) {
    let Some(rt) = RUNTIME.get() else {
        return;
    };
    if blob.is_null() {
        return;
    }
    let mut shader_id = [0u64; 2];
    // SAFETY: Aftermath SDK validates `blob` of length `size`.
    let rc = unsafe { (rt.get_shader_id)(AFTERMATH_API_VERSION, blob, size, &mut shader_id) };
    if !succeeded(rc) {
        tracing::error!(error = %format_error(rc), "pegasus aftermath shader debug info id lookup failed");
        return;
    }
    // SAFETY: valid slice for callback duration.
    let bytes = unsafe { std::slice::from_raw_parts(blob.cast::<u8>(), size as usize) };
    let sym_path = rt.output_dir.join(format!(
        "shader-{:016x}-{:016x}.nvdbg",
        shader_id[0], shader_id[1]
    ));
    if let Err(err) = std::fs::write(&sym_path, bytes) {
        tracing::error!(path = %sym_path.display(), %err, "pegasus aftermath failed to write shader debug symbols");
    }
}

unsafe extern "C" fn app_desc_cb(add_desc: AddDescFn, _ctx: *mut c_void) {
    // SAFETY: static NUL-terminated ASCII string passed synchronously to Aftermath.
    unsafe { add_desc(DESC_KEY_APP_NAME, c"pegasus".as_ptr()) };
}
