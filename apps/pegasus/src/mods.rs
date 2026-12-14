//! Native mod DLL/ASI loader and optional MFG Unlocker pre-loader for PegasusVI.
//!
//! - `PEGASUS_MFG_UNLOCKER=1` or `PEGASUS_MFG_UNLOCKER_DLL=<path>`: pre-loads
//!   `winmm.dll` before D3D12 / Streamline bring-up so frame generation unlockers
//!   hook early on older GPUs.
//! - Built-in `mods\` loader: loads every `.dll` and `.asi` in `<pegasus-root>\mods`,
//!   `<exe-dir>\mods`, and `%LOCALAPPDATA%\pegasus\mods` (deduplicated case-insensitively
//!   by file name). Set `PEGASUS_NO_MODS=1` to bypass mod loading.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use pegasus_hle::modules::gameinput::mod_bridge::{self, ModInputSnapshot};

static MFG_UNLOCKER_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Versioned C-ABI host interface optionally handed to loaded native mods that
/// export `pegasus_mod_init(const PegasusModHostApi*)`. Zero-cost when unused.
#[repr(C)]
#[allow(dead_code)]
pub struct PegasusModHostApi {
    pub version: u32,
    pub struct_size: u32,
    pub get_title_image_base: extern "C" fn() -> usize,
    pub get_trainer_ipc_page: extern "C" fn() -> usize,
    pub get_output_size: extern "C" fn(*mut u32, *mut u32) -> bool,
    pub get_mod_overlay_rect: extern "C" fn(*mut i32, *mut i32, *mut u32, *mut u32) -> bool,
    pub submit_overlay_rgb: extern "C" fn(*const u8, u32, u32, u32, i32, i32),
    pub clear_overlay: extern "C" fn(),
    pub set_input_capture: extern "C" fn(bool),
    pub set_cursor_hand: extern "C" fn(bool),
    pub poll_input: extern "C" fn(*mut ModInputSnapshot) -> bool,
    pub get_runtime_dir: extern "C" fn(*mut u8, usize) -> usize,
}

extern "C" fn host_get_title_image_base() -> usize {
    pegasus_hle::runtime::main_image().unwrap_or(0)
}

extern "C" fn host_get_trainer_ipc_page() -> usize {
    mod_bridge::ensure_ipc_page()
}

extern "C" fn host_get_output_size(out_w: *mut u32, out_h: *mut u32) -> bool {
    let Some((w, h)) = mod_bridge::output_size() else {
        return false;
    };
    if !out_w.is_null() {
        // SAFETY: Caller provided writable out pointer.
        unsafe { *out_w = w };
    }
    if !out_h.is_null() {
        // SAFETY: Caller provided writable out pointer.
        unsafe { *out_h = h };
    }
    true
}

extern "C" fn host_get_mod_overlay_rect(
    out_x: *mut i32,
    out_y: *mut i32,
    out_w: *mut u32,
    out_h: *mut u32,
) -> bool {
    let Some((x, y, w, h, _, _)) = mod_bridge::mod_overlay_rect() else {
        return false;
    };
    if !out_x.is_null() {
        unsafe { *out_x = x };
    }
    if !out_y.is_null() {
        unsafe { *out_y = y };
    }
    if !out_w.is_null() {
        unsafe { *out_w = w };
    }
    if !out_h.is_null() {
        unsafe { *out_h = h };
    }
    true
}

extern "C" fn host_submit_overlay_rgb(
    rgb: *const u8,
    width: u32,
    height: u32,
    pos_mode: u32,
    offset_x: i32,
    offset_y: i32,
) {
    if rgb.is_null() || width == 0 || height == 0 {
        return;
    }
    let Some(byte_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
    else {
        return;
    };
    // SAFETY: Caller guarantees `rgb` points to `width * height * 3` readable bytes for this call.
    let slice = unsafe { std::slice::from_raw_parts(rgb, byte_len) };
    mod_bridge::show_mod_bitmap(width, height, slice, pos_mode, offset_x, offset_y);
}

extern "C" fn host_clear_overlay() {
    mod_bridge::hide_mod_bitmap();
}

extern "C" fn host_set_input_capture(active: bool) {
    mod_bridge::set_input_capture(active);
}

extern "C" fn host_set_cursor_hand(hand: bool) {
    mod_bridge::set_cursor_hand(hand);
}

extern "C" fn host_poll_input(out: *mut ModInputSnapshot) -> bool {
    if out.is_null() {
        return false;
    }
    // SAFETY: Caller provided a writable `ModInputSnapshot` pointer.
    unsafe { *out = mod_bridge::poll_snapshot() };
    true
}

extern "C" fn host_get_runtime_dir(buf: *mut u8, cap: usize) -> usize {
    let dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|d| d.parent()).map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let bytes = dir.to_string_lossy().into_owned().into_bytes();
    if !buf.is_null() && cap > 0 {
        let copy_len = bytes.len().min(cap.saturating_sub(1));
        // SAFETY: Caller provided a writable buffer of `cap` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
            *buf.add(copy_len) = 0;
        }
    }
    bytes.len()
}

static HOST_API: PegasusModHostApi = PegasusModHostApi {
    version: 1,
    struct_size: std::mem::size_of::<PegasusModHostApi>() as u32,
    get_title_image_base: host_get_title_image_base,
    get_trainer_ipc_page: host_get_trainer_ipc_page,
    get_output_size: host_get_output_size,
    get_mod_overlay_rect: host_get_mod_overlay_rect,
    submit_overlay_rgb: host_submit_overlay_rgb,
    clear_overlay: host_clear_overlay,
    set_input_capture: host_set_input_capture,
    set_cursor_hand: host_set_cursor_hand,
    poll_input: host_poll_input,
    get_runtime_dir: host_get_runtime_dir,
};

#[allow(dead_code)]
pub fn mfg_loaded() -> bool {
    MFG_UNLOCKER_ACTIVE.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn load_native_module(path: &Path, hand_host_api: bool) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader;

    let wide_path: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `wide_path` is a valid NUL-terminated UTF-16 Windows path.
    let module = unsafe { LibraryLoader::LoadLibraryW(wide_path.as_ptr()) };
    if module.is_null() {
        // SAFETY: Called immediately after a failed Win32 API call on this thread.
        Err(unsafe { GetLastError() })
    } else {
        if hand_host_api {
            // SAFETY: Optional C-ABI handshake symbol on host-aware mod DLLs.
            let sym =
                unsafe { LibraryLoader::GetProcAddress(module, b"pegasus_mod_init\0".as_ptr()) };
            if let Some(proc_fn) = sym {
                mod_bridge::register_mod();
                // SAFETY: Validated export matching `extern "C" fn(*const PegasusModHostApi)`.
                let init: unsafe extern "C" fn(*const PegasusModHostApi) =
                    unsafe { std::mem::transmute(proc_fn) };
                unsafe { init(&HOST_API) };
            }
        }
        Ok(())
    }
}

#[cfg(not(windows))]
fn load_native_module(_path: &Path, _hand_host_api: bool) -> Result<(), u32> {
    Err(0)
}

fn locate_mfg_unlocker_dll() -> Option<PathBuf> {
    if let Some(override_dll) = pegasus_core::env::var_os("PEGASUS_MFG_UNLOCKER_DLL")
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
    {
        return Some(override_dll);
    }
    let requested =
        pegasus_core::env::var("PEGASUS_MFG_UNLOCKER").is_ok_and(|val| val.trim() == "1");
    if !requested {
        return None;
    }
    let mut search_paths = Vec::new();
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            search_paths.push(exe_dir.join("mfg").join("winmm.dll"));
            if let Some(install_root) = exe_dir.parent() {
                search_paths.push(install_root.join("mfg").join("winmm.dll"));
            }
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        search_paths.push(local_app_data.join("pegasus").join("mfg").join("winmm.dll"));
    }
    search_paths
        .into_iter()
        .find(|candidate| candidate.is_file())
}

/// Pre-loads the optional MFG Unlocker library before D3D12 / Streamline init.
pub fn load_mfg() {
    let Some(dll_path) = locate_mfg_unlocker_dll() else {
        if pegasus_core::env::var("PEGASUS_MFG_UNLOCKER").is_ok_and(|val| val.trim() == "1") {
            tracing::warn!(
                "PEGASUS_MFG_UNLOCKER=1 set, but winmm.dll was not found in mfg\\ or %LOCALAPPDATA%\\pegasus\\mfg\\"
            );
        }
        return;
    };
    match load_native_module(&dll_path, false) {
        Ok(()) => {
            MFG_UNLOCKER_ACTIVE.store(true, Ordering::Relaxed);
            tracing::info!(path = %dll_path.display(), "MFG Unlocker loaded (Backspace opens its menu)");
            eprintln!(
                "MFG Unlocker loaded ({}). Backspace opens its menu.",
                dll_path.display()
            );
        }
        Err(win_err) => {
            tracing::warn!(path = %dll_path.display(), error = win_err, "MFG Unlocker failed to load");
            eprintln!("MFG Unlocker did not load (Windows error {win_err}): running without it.");
        }
    }
}

/// Loads `.dll` and `.asi` plugins from `<pegasus-root>\mods`, `<exe-dir>\mods`,
/// and `%LOCALAPPDATA%\pegasus\mods`.
pub fn load_mods() {
    if pegasus_core::env::var("PEGASUS_NO_MODS").is_ok_and(|val| val.trim() == "1") {
        return;
    }
    let mut mod_dirs = Vec::new();
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            if let Some(install_root) = exe_dir.parent() {
                mod_dirs.push(install_root.join("mods"));
            }
            mod_dirs.push(exe_dir.join("mods"));
        }
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        mod_dirs.push(local_app_data.join("pegasus").join("mods"));
    }

    let mut loaded_names: HashSet<String> = HashSet::new();
    let mut queued_modules: Vec<PathBuf> = Vec::new();

    for dir in mod_dirs {
        let Ok(listing) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut discovered: Vec<PathBuf> = listing
            .flatten()
            .filter_map(|entry| {
                let candidate = entry.path();
                let is_mod = candidate.is_file()
                    && candidate.extension().is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("dll") || ext.eq_ignore_ascii_case("asi")
                    });
                is_mod.then_some(candidate)
            })
            .collect();
        discovered.sort_unstable();
        for path in discovered {
            // A file name seen in an earlier folder wins; the later copy is skipped.
            let Some(name) = path.file_name() else {
                continue;
            };
            if loaded_names.insert(name.to_string_lossy().to_ascii_lowercase()) {
                queued_modules.push(path);
            }
        }
    }

    for dll_path in queued_modules {
        let mod_name = dll_path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        match load_native_module(&dll_path, true) {
            Ok(()) => {
                tracing::info!(mod_name = %mod_name, path = %dll_path.display(), "mod loaded");
                eprintln!("Mod {mod_name} loaded ({}).", dll_path.display());
            }
            Err(win_err) => {
                tracing::warn!(mod_name = %mod_name, path = %dll_path.display(), error = win_err, "mod failed to load");
                eprintln!(
                    "Mod {mod_name} did not load (Windows error {win_err}): running without it."
                );
            }
        }
    }
}
