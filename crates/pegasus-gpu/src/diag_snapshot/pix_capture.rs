//! Optional zero-dependency dynamic PIX GPU capture hook (`WinPixGpuCapturer.dll`).
//!
//! Checks `GetModuleHandleW("WinPixGpuCapturer.dll")` at snapshot arm time without
//! ever loading the DLL. If PIX's GPU capturer is already attached to the process,
//! dynamically resolves `PIXGpuCaptureNextFrames` (or `WinPixGpuCapturer.dll`'s
//! internal `CaptureNextFrame` export) and schedules a 1-frame `.wpix` capture into
//! the snapshot bundle directory.

use std::path::Path;

/// Attempts to trigger a 1-frame programmatic PIX GPU capture to `wpix_path`
/// when `WinPixGpuCapturer.dll` is already loaded in the current process.
///
/// Returns `Some("frame.wpix")` on success, or `None` if PIX is not attached,
/// running under Wine, or the export is unavailable / returns an error HRESULT.
pub(crate) fn try_capture_next_frame(wpix_path: &Path) -> Option<String> {
    #[cfg(windows)]
    {
        if crate::host::on_wine() {
            return None;
        }
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

        let dll_w: Vec<u16> = "WinPixGpuCapturer.dll"
            .encode_utf16()
            .chain(Some(0))
            .collect();
        // SAFETY: NUL-terminated UTF-16 module name; `GetModuleHandleW` never loads DLLs.
        let module = unsafe { GetModuleHandleW(dll_w.as_ptr()) };
        if module.is_null() {
            return None;
        }

        // WinPixEventRuntime exposes `PIXGpuCaptureNextFrames` which forwards to
        // `WinPixGpuCapturer.dll`'s `CaptureNextFrame(PCWSTR fileName, UINT32 numFrames)`.
        let sym = [
            b"PIXGpuCaptureNextFrames\0".as_slice(),
            b"CaptureNextFrame\0".as_slice(),
        ]
        .into_iter()
        .find_map(|name| {
            // SAFETY: live module handle and NUL-terminated ASCII export name.
            unsafe { GetProcAddress(module, name.as_ptr()) }
        })?;

        if let Some(parent) = wpix_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let path_w: Vec<u16> = wpix_path.as_os_str().encode_wide().chain(Some(0)).collect();
        type CaptureNextFramesFn = unsafe extern "system" fn(*const u16, u32) -> i32;
        // SAFETY: matches WinPix `HRESULT WINAPI CaptureNextFrame(PCWSTR, UINT32)` ABI.
        let func: CaptureNextFramesFn = unsafe { std::mem::transmute(sym) };
        let hr = unsafe { func(path_w.as_ptr(), 1) };
        if hr >= 0 {
            let fname = wpix_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| String::from("frame.wpix"));
            tracing::info!(
                path = %wpix_path.display(),
                "diag_snapshot: triggered programmatic 1-frame PIX GPU capture"
            );
            Some(fname)
        } else {
            tracing::warn!(
                hr = format_args!("{hr:#010x}"),
                path = %wpix_path.display(),
                "diag_snapshot: WinPixGpuCapturer refused programmatic capture"
            );
            None
        }
    }
    #[cfg(not(windows))]
    {
        let _ = wpix_path;
        None
    }
}
