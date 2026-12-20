//! NVIDIA Nsight Aftermath GPU crash-dump integration (`feature = "aftermath"`).
//!
//! When `PEGASUS_AFTERMATH=<dir>` is configured on native Windows, this module
//! loads `GFSDK_Aftermath_Lib.x64.dll` (SDK API `0x21B`), hooks D3D12 resource
//! tracking and deferred shader debug info callbacks, and persists `.nv-gpudmp`,
//! decoded `.json`, and `.nvdbg` shader symbol artifacts upon GPU fault.

use std::ffi::{c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::core::Interface;
use windows_sys::Win32::Foundation::SYSTEMTIME;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::SystemInformation::GetLocalTime;

const SDK_VERSION: u32 = 0x21B;
const SDK_DLL: &str = "GFSDK_Aftermath_Lib.x64.dll";
const API_DIRECTX: u32 = 0x1;
const FLAG_DEFER_SHADER_DEBUG: u32 = 0x1;
const DX12_INIT_MASK: u32 = 0x2 | 0x8;
const JSON_DECODE_MASK: u32 = 0x3FFF & !0x100;
const APP_NAME_DESC_KEY: u32 = 0x1;

const STATUS_NOT_STARTED: u32 = 0;
const STATUS_FAILED: u32 = 2;
const STATUS_FINISHED: u32 = 4;
const STATUS_UNKNOWN: u32 = 5;

const EXIT_GRACE_SECONDS: u64 = 15;
const POLL_INTERVAL: Duration = Duration::from_millis(50);

type RcCode = u32;
type BlobFn = unsafe extern "C" fn(*const c_void, u32, *mut c_void);
type DescPushFn = unsafe extern "C" fn(u32, *const c_char);
type DescCbFn = unsafe extern "C" fn(DescPushFn, *mut c_void);

type EnableCrashDumpsFn = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    Option<BlobFn>,
    Option<BlobFn>,
    Option<DescCbFn>,
    *const c_void,
    *mut c_void,
) -> RcCode;
type Dx12InitFn = unsafe extern "C" fn(u32, u32, *mut c_void) -> RcCode;
type CrashDumpStatusFn = unsafe extern "C" fn(*mut u32) -> RcCode;
type ShaderDebugIdFn = unsafe extern "C" fn(u32, *const c_void, u32, *mut [u64; 2]) -> RcCode;
type CreateDecoderFn = unsafe extern "C" fn(u32, *const c_void, u32, *mut *mut c_void) -> RcCode;
type DestroyDecoderFn = unsafe extern "C" fn(*mut c_void) -> RcCode;
type GenerateJsonFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut u32,
) -> RcCode;
type CopyJsonFn = unsafe extern "C" fn(*mut c_void, u32, *mut c_char) -> RcCode;

struct SdkSession {
    dump_dir: PathBuf,
    dx12_init: Dx12InitFn,
    poll_status: CrashDumpStatusFn,
    shader_debug_id: ShaderDebugIdFn,
    decoder_open: CreateDecoderFn,
    decoder_close: DestroyDecoderFn,
    json_build: GenerateJsonFn,
    json_read: CopyJsonFn,
}

static SESSION: OnceLock<SdkSession> = OnceLock::new();

#[inline]
fn is_ok(code: RcCode) -> bool {
    (code & 0xFFF0_0000) != 0xBAD0_0000
}

fn describe_error(code: RcCode) -> String {
    let detail = match code {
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
    format!("{detail} ({code:#x})")
}

fn configured_dump_dir() -> Option<&'static PathBuf> {
    static CACHED_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHED_DIR
        .get_or_init(|| {
            let value = pegasus_core::env::var_os("PEGASUS_AFTERMATH")?;
            if value.is_empty() {
                return None;
            }
            if crate::host::on_wine() {
                tracing::warn!("pegasus aftermath disabled under Wine/Proton");
                return None;
            }
            Some(PathBuf::from(value))
        })
        .as_ref()
}

/// Reports whether Aftermath crash-dump collection is enabled on native Windows.
pub(crate) fn wanted() -> bool {
    configured_dump_dir().is_some()
}

fn resolve_sdk_dll_path() -> PathBuf {
    match pegasus_core::env::var_os("PEGASUS_AFTERMATH_PATH") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join(SDK_DLL),
        _ => PathBuf::from(SDK_DLL),
    }
}

fn load_export<T>(module: *mut c_void, dll_path: &Path, name_nul: &str) -> Option<T> {
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<usize>());
    // SAFETY: `module` is a loaded HMODULE and `name_nul` is NUL-terminated ASCII.
    let raw = unsafe { GetProcAddress(module, name_nul.as_ptr()) };
    let Some(proc_ptr) = raw else {
        let display_name = name_nul.trim_end_matches('\0');
        tracing::warn!(
            dll = %dll_path.display(),
            symbol = display_name,
            "pegasus aftermath: missing export"
        );
        return None;
    };
    // SAFETY: Caller supplies the exact Aftermath C ABI function pointer type `T`.
    Some(unsafe { std::mem::transmute_copy(&proc_ptr) })
}

/// Loads `GFSDK_Aftermath_Lib.x64.dll` and activates crash-dump capture before
/// the host D3D12 device is constructed.
pub(crate) use init_crash_dumps as enable;

pub(crate) fn init_crash_dumps() {
    let Some(dump_dir) = configured_dump_dir() else {
        return;
    };
    if let Err(err) = std::fs::create_dir_all(dump_dir) {
        tracing::warn!(
            dir = %dump_dir.display(),
            %err,
            "pegasus aftermath: cannot create dump directory"
        );
        return;
    }

    let dll_path = resolve_sdk_dll_path();
    let utf16_path: Vec<u16> = dll_path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `utf16_path` is NUL-terminated UTF-16.
    let hmod = unsafe { LoadLibraryW(utf16_path.as_ptr()) };
    if hmod.is_null() {
        let err = std::io::Error::last_os_error();
        tracing::warn!(
            dll = %dll_path.display(),
            %err,
            "pegasus aftermath: failed to load SDK library"
        );
        return;
    }

    let Some(enable_fn): Option<EnableCrashDumpsFn> =
        load_export(hmod, &dll_path, "GFSDK_Aftermath_EnableGpuCrashDumps\0")
    else {
        return;
    };
    let (
        Some(dx12_init),
        Some(poll_status),
        Some(shader_debug_id),
        Some(decoder_open),
        Some(decoder_close),
        Some(json_build),
        Some(json_read),
    ) = (
        load_export(hmod, &dll_path, "GFSDK_Aftermath_DX12_Initialize\0"),
        load_export(hmod, &dll_path, "GFSDK_Aftermath_GetCrashDumpStatus\0"),
        load_export(
            hmod,
            &dll_path,
            "GFSDK_Aftermath_GetShaderDebugInfoIdentifier\0",
        ),
        load_export(
            hmod,
            &dll_path,
            "GFSDK_Aftermath_GpuCrashDump_CreateDecoder\0",
        ),
        load_export(
            hmod,
            &dll_path,
            "GFSDK_Aftermath_GpuCrashDump_DestroyDecoder\0",
        ),
        load_export(
            hmod,
            &dll_path,
            "GFSDK_Aftermath_GpuCrashDump_GenerateJSON\0",
        ),
        load_export(hmod, &dll_path, "GFSDK_Aftermath_GpuCrashDump_GetJSON\0"),
    )
    else {
        return;
    };

    let session = SdkSession {
        dump_dir: dump_dir.clone(),
        dx12_init,
        poll_status,
        shader_debug_id,
        decoder_open,
        decoder_close,
        json_build,
        json_read,
    };

    let null_cb = std::ptr::null();
    let null_ud = std::ptr::null_mut();
    // SAFETY: Static `extern "C"` callbacks remain live for process lifetime.
    let rc = unsafe {
        enable_fn(
            SDK_VERSION,
            API_DIRECTX,
            FLAG_DEFER_SHADER_DEBUG,
            Some(on_crash_dump),
            Some(on_shader_debug_info),
            Some(on_app_description),
            null_cb,
            null_ud,
        )
    };
    if !is_ok(rc) {
        tracing::warn!(
            error = %describe_error(rc),
            "pegasus aftermath: EnableGpuCrashDumps rejected"
        );
        return;
    }
    let _ = SESSION.set(session);
}

/// Attaches Aftermath resource tracking and deferred shader symbols to `device`.
pub(crate) use attach_device as initialize;

pub(crate) fn attach_device(device: &ID3D12Device) {
    let Some(sess) = SESSION.get() else {
        return;
    };
    // SAFETY: `device` is a valid D3D12 device constructed after `enable()`.
    let rc = unsafe { (sess.dx12_init)(SDK_VERSION, DX12_INIT_MASK, device.as_raw()) };
    if is_ok(rc) {
        tracing::debug!(
            dir = %sess.dump_dir.display(),
            "pegasus aftermath attached to host D3D12 device"
        );
    } else {
        tracing::warn!(
            error = %describe_error(rc),
            "pegasus aftermath DX12 initialization failed"
        );
    }
}

/// Waits after GPU device removal for the NVIDIA driver thread to finish dump emission.
pub(crate) use await_crash_dump as wait_dump;

pub(crate) fn await_crash_dump() {
    let Some(sess) = SESSION.get() else {
        return;
    };
    let begun = Instant::now();
    let mut current = STATUS_UNKNOWN;
    loop {
        // SAFETY: Valid mutable local `u32` status pointer.
        let rc = unsafe { (sess.poll_status)(&mut current) };
        if !is_ok(rc) {
            tracing::error!(
                error = %describe_error(rc),
                "pegasus aftermath status poll failed"
            );
            return;
        }
        let max_wait = match current {
            STATUS_NOT_STARTED | STATUS_UNKNOWN => Duration::from_secs(10),
            _ => Duration::from_secs(30),
        };
        if matches!(current, STATUS_FINISHED | STATUS_FAILED) || begun.elapsed() > max_wait {
            break;
        }
        std::thread::sleep(POLL_INTERVAL);
    }

    match current {
        STATUS_FINISHED => {}
        STATUS_FAILED => tracing::error!("pegasus aftermath driver dump collection failed"),
        STATUS_NOT_STARTED | STATUS_UNKNOWN => {
            tracing::error!("pegasus aftermath timed out after 10s with no GPU fault reported");
        }
        other => tracing::error!(
            state = other,
            "pegasus aftermath timed out after 30s waiting for dump completion"
        ),
    }
}

fn format_local_stamp() -> String {
    let mut local = SYSTEMTIME::default();
    // SAFETY: Valid mutable pointer to `SYSTEMTIME`.
    unsafe { GetLocalTime(&mut local) };
    format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        local.wYear, local.wMonth, local.wDay, local.wHour, local.wMinute, local.wSecond
    )
}

struct DecoderHandle<'a> {
    session: &'a SdkSession,
    raw: *mut c_void,
}

impl Drop for DecoderHandle<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Handle obtained from `decoder_open` and closed exactly once.
            unsafe { (self.session.decoder_close)(self.raw) };
        }
    }
}

impl SdkSession {
    unsafe fn decode_dump_to_json(
        &self,
        blob: *const c_void,
        size: u32,
    ) -> Result<Vec<u8>, String> {
        let mut handle = std::ptr::null_mut();
        let open_rc = unsafe { (self.decoder_open)(SDK_VERSION, blob, size, &mut handle) };
        if !is_ok(open_rc) {
            return Err(describe_error(open_rc));
        }
        let guard = DecoderHandle {
            session: self,
            raw: handle,
        };

        let mut json_bytes = 0u32;
        let null_cb = std::ptr::null();
        let mut rc = unsafe {
            (self.json_build)(
                guard.raw,
                JSON_DECODE_MASK,
                0,
                null_cb,
                null_cb,
                null_cb,
                std::ptr::null_mut(),
                &mut json_bytes,
            )
        };

        let mut out = vec![0u8; json_bytes as usize];
        if is_ok(rc) && json_bytes != 0 {
            rc = unsafe { (self.json_read)(guard.raw, json_bytes, out.as_mut_ptr().cast()) };
        }
        drop(guard);

        if !is_ok(rc) {
            return Err(describe_error(rc));
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        Ok(out)
    }
}

unsafe extern "C" fn on_crash_dump(blob: *const c_void, byte_len: u32, _user_data: *mut c_void) {
    let (Some(sess), false) = (SESSION.get(), blob.is_null()) else {
        return;
    };
    // SAFETY: Aftermath guarantees `blob` is readable for `byte_len` bytes during callback.
    let dump_bytes = unsafe { std::slice::from_raw_parts(blob.cast::<u8>(), byte_len as usize) };
    let pid = std::process::id();
    let stamp = format_local_stamp();
    let filename = format!("pegasus-{pid}-{stamp}.nv-gpudmp");
    let dump_path = sess.dump_dir.join(filename);

    if let Err(err) = std::fs::write(&dump_path, dump_bytes) {
        tracing::error!(
            path = %dump_path.display(),
            %err,
            "pegasus aftermath failed to save crash dump"
        );
    } else {
        tracing::error!(
            path = %dump_path.display(),
            bytes = byte_len,
            "pegasus aftermath wrote GPU crash dump"
        );
    }

    // SAFETY: `blob` and `byte_len` remain valid for the duration of the callback.
    match unsafe { sess.decode_dump_to_json(blob, byte_len) } {
        Ok(json) => {
            let json_path = dump_path.with_extension("json");
            if let Err(err) = std::fs::write(&json_path, json) {
                tracing::error!(
                    path = %json_path.display(),
                    %err,
                    "pegasus aftermath failed to save JSON"
                );
            } else {
                tracing::error!(
                    path = %json_path.display(),
                    "pegasus aftermath wrote decoded JSON"
                );
            }
        }
        Err(reason) => tracing::error!(%reason, "pegasus aftermath JSON decode failed"),
    }

    let _ = std::thread::Builder::new()
        .name(String::from("pegasus-aftermath-exit"))
        .spawn(|| {
            std::thread::sleep(Duration::from_secs(EXIT_GRACE_SECONDS));
            crate::host::end_on_gpu_failure(format_args!(
                "NVIDIA Aftermath wrote a GPU crash dump {EXIT_GRACE_SECONDS}s ago without clean process exit"
            ));
        });
}

unsafe extern "C" fn on_shader_debug_info(
    blob: *const c_void,
    byte_len: u32,
    _user_data: *mut c_void,
) {
    let (Some(sess), false) = (SESSION.get(), blob.is_null()) else {
        return;
    };
    let mut id_words = [0u64; 2];
    // SAFETY: Aftermath SDK validates `blob` over `byte_len` bytes.
    let rc = unsafe { (sess.shader_debug_id)(SDK_VERSION, blob, byte_len, &mut id_words) };
    if !is_ok(rc) {
        tracing::error!(
            error = %describe_error(rc),
            "pegasus aftermath shader debug info id lookup failed"
        );
        return;
    }
    // SAFETY: Callback buffer valid for `byte_len` bytes.
    let payload = unsafe { std::slice::from_raw_parts(blob.cast::<u8>(), byte_len as usize) };
    let symbol_path = sess.dump_dir.join(format!(
        "shader-{:016x}-{:016x}.nvdbg",
        id_words[0], id_words[1]
    ));
    if let Err(err) = std::fs::write(&symbol_path, payload) {
        tracing::error!(
            path = %symbol_path.display(),
            %err,
            "pegasus aftermath failed to write shader debug symbols"
        );
    }
}

unsafe extern "C" fn on_app_description(push_desc: DescPushFn, _user_data: *mut c_void) {
    // SAFETY: Static C-string literal consumed synchronously by Aftermath.
    unsafe { push_desc(APP_NAME_DESC_KEY, c"pegasus".as_ptr()) };
}
