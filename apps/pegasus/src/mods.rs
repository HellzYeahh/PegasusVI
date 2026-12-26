//! Native mod loader (`.dll` / `.asi`) and optional MFG Unlocker bootstrap
//! for PegasusVI.
//!
//! - `PEGASUS_MFG_UNLOCKER=1` or `PEGASUS_MFG_UNLOCKER_DLL=<path>`: pre-loads
//!   `winmm.dll` prior to D3D12 / Streamline initialization.
//! - Built-in `mods\` directory scanner: loads every `.dll` and `.asi` inside
//!   `<install-root>\mods`, `<exe-dir>\mods`, and `%LOCALAPPDATA%\pegasus\mods`
//!   (first directory wins on case-insensitive filename collision). Disabled
//!   when `PEGASUS_NO_MODS=1`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use pegasus_hle::modules::gameinput::mod_bridge::{self, ModInputSnapshot};

const MOD_HOST_ABI_VERSION: u32 = 1;
const MOD_INIT_SYMBOL: &[u8] = b"pegasus_mod_init\0";

static UNLOCKER_PRESENT: AtomicBool = AtomicBool::new(false);

/// Versioned C-ABI table handed to native mods that export
/// `pegasus_mod_init(const PegasusModHostApi*)`.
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

#[inline]
unsafe fn write_out_if_nonnull<T>(dst: *mut T, value: T) {
    if !dst.is_null() {
        // SAFETY: Caller supplied a valid writable output pointer when non-null.
        unsafe { dst.write(value) };
    }
}

extern "C" fn abi_title_image_base() -> usize {
    pegasus_hle::runtime::main_image().unwrap_or_default()
}

extern "C" fn abi_trainer_ipc_page() -> usize {
    mod_bridge::ensure_ipc_page()
}

extern "C" fn abi_output_size(out_w: *mut u32, out_h: *mut u32) -> bool {
    let Some((width, height)) = mod_bridge::output_size() else {
        return false;
    };
    // SAFETY: Caller owns optional out pointers.
    unsafe {
        write_out_if_nonnull(out_w, width);
        write_out_if_nonnull(out_h, height);
    }
    true
}

extern "C" fn abi_mod_overlay_rect(
    out_x: *mut i32,
    out_y: *mut i32,
    out_w: *mut u32,
    out_h: *mut u32,
) -> bool {
    let Some((x, y, w, h, _, _)) = mod_bridge::mod_overlay_rect() else {
        return false;
    };
    // SAFETY: Caller owns optional out pointers.
    unsafe {
        write_out_if_nonnull(out_x, x);
        write_out_if_nonnull(out_y, y);
        write_out_if_nonnull(out_w, w);
        write_out_if_nonnull(out_h, h);
    }
    true
}

fn checked_rgb_byte_count(width: u32, height: u32) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(3)
}

extern "C" fn abi_submit_overlay_rgb(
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
    let Some(total_bytes) = checked_rgb_byte_count(width, height) else {
        return;
    };
    // SAFETY: Caller guarantees `rgb` spans `width * height * 3` readable bytes.
    let pixels = unsafe { std::slice::from_raw_parts(rgb, total_bytes) };
    mod_bridge::show_mod_bitmap(width, height, pixels, pos_mode, offset_x, offset_y);
}

extern "C" fn abi_clear_overlay() {
    mod_bridge::hide_mod_bitmap();
}

extern "C" fn abi_set_input_capture(active: bool) {
    mod_bridge::set_input_capture(active);
}

extern "C" fn abi_set_cursor_hand(hand: bool) {
    mod_bridge::set_cursor_hand(hand);
}

extern "C" fn abi_poll_input(out: *mut ModInputSnapshot) -> bool {
    if out.is_null() {
        return false;
    }
    let snapshot = mod_bridge::poll_snapshot();
    // SAFETY: Non-null output buffer provided by mod caller.
    unsafe { out.write(snapshot) };
    true
}

fn write_utf8_cstr(text: &[u8], dst: *mut u8, capacity: usize) -> usize {
    if !dst.is_null() && capacity > 0 {
        let written = text.len().min(capacity - 1);
        // SAFETY: Caller owns `[dst, dst + capacity)`.
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), dst, written);
            dst.add(written).write(0);
        }
    }
    text.len()
}

extern "C" fn abi_runtime_dir(buf: *mut u8, cap: usize) -> usize {
    let root = resolve_install_root().unwrap_or_else(|| PathBuf::from("."));
    let encoded = root.to_string_lossy();
    write_utf8_cstr(encoded.as_bytes(), buf, cap)
}

static MOD_HOST_TABLE: PegasusModHostApi = PegasusModHostApi {
    version: MOD_HOST_ABI_VERSION,
    struct_size: std::mem::size_of::<PegasusModHostApi>() as u32,
    get_title_image_base: abi_title_image_base,
    get_trainer_ipc_page: abi_trainer_ipc_page,
    get_output_size: abi_output_size,
    get_mod_overlay_rect: abi_mod_overlay_rect,
    submit_overlay_rgb: abi_submit_overlay_rgb,
    clear_overlay: abi_clear_overlay,
    set_input_capture: abi_set_input_capture,
    set_cursor_hand: abi_set_cursor_hand,
    poll_input: abi_poll_input,
    get_runtime_dir: abi_runtime_dir,
};

fn resolve_exe_dir() -> Option<PathBuf> {
    let exe_path = pegasus_core::runtime_exe_path().ok()?;
    exe_path.parent().map(Path::to_path_buf)
}

fn resolve_install_root() -> Option<PathBuf> {
    resolve_exe_dir().and_then(|bin| bin.parent().map(Path::to_path_buf))
}

fn env_is_enabled(var_name: &str) -> bool {
    pegasus_core::env::var(var_name).is_ok_and(|raw| raw.trim() == "1")
}

/// Reports whether the optional MFG Unlocker DLL was successfully pre-loaded.
#[allow(dead_code)]
pub fn mfg_loaded() -> bool {
    UNLOCKER_PRESENT.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn attach_native_dll(dll_path: &Path, invoke_mod_init: bool) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation as win_err;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    let mut utf16: Vec<u16> = dll_path.as_os_str().encode_wide().collect();
    utf16.push(0);
    // SAFETY: `utf16` is NUL-terminated UTF-16 passed to `LoadLibraryW`.
    let handle = unsafe { LoadLibraryW(utf16.as_ptr()) };
    if handle.is_null() {
        // SAFETY: Query thread-local error code immediately after failed Win32 load.
        let code = unsafe { win_err::GetLastError() };
        return Err(code);
    }
    if invoke_mod_init {
        // SAFETY: Probing optional `pegasus_mod_init` export on the newly loaded module.
        if let Some(entry_sym) = unsafe { GetProcAddress(handle, MOD_INIT_SYMBOL.as_ptr()) } {
            mod_bridge::register_mod();
            // SAFETY: Host-aware PegasusVI mods export `extern "C" fn(*const PegasusModHostApi)`.
            let entry_fn: unsafe extern "C" fn(*const PegasusModHostApi) =
                unsafe { std::mem::transmute(entry_sym) };
            unsafe { entry_fn(&MOD_HOST_TABLE) };
        }
    }
    Ok(())
}

#[cfg(unix)]
fn attach_native_dll(_dll_path: &Path, _invoke_mod_init: bool) -> Result<(), u32> {
    Err(0)
}

fn unlocker_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    if let Some(bin_dir) = resolve_exe_dir() {
        dirs.push(bin_dir.join("mfg").join("winmm.dll"));
        if let Some(root_dir) = bin_dir.parent() {
            dirs.push(root_dir.join("mfg").join("winmm.dll"));
        }
    }
    if let Some(local_app) = std::env::var_os("LOCALAPPDATA") {
        dirs.push(PathBuf::from(local_app).join("pegasus\\mfg\\winmm.dll"));
    }
    dirs
}

fn find_unlocker_binary() -> Option<PathBuf> {
    if let Some(explicit) =
        pegasus_core::env::var_os("PEGASUS_MFG_UNLOCKER_DLL").filter(|value| !value.is_empty())
    {
        return Some(PathBuf::from(explicit));
    }
    if !env_is_enabled("PEGASUS_MFG_UNLOCKER") {
        return None;
    }
    unlocker_candidates()
        .into_iter()
        .find(|candidate| candidate.is_file())
}

/// Pre-loads the optional MFG Unlocker library ahead of D3D12 / Streamline startup.
pub fn load_mfg() {
    let Some(target) = find_unlocker_binary() else {
        if env_is_enabled("PEGASUS_MFG_UNLOCKER") {
            tracing::warn!(
                "PEGASUS_MFG_UNLOCKER=1 set, but winmm.dll was not found in mfg\\ or %LOCALAPPDATA%\\pegasus\\mfg\\"
            );
        }
        return;
    };
    match attach_native_dll(&target, false) {
        Ok(()) => {
            UNLOCKER_PRESENT.store(true, Ordering::Relaxed);
            tracing::info!(
                path = %target.display(),
                "MFG Unlocker loaded (Backspace opens its menu)"
            );
            eprintln!(
                "MFG Unlocker loaded ({}). Backspace opens its menu.",
                target.display()
            );
        }
        Err(code) => {
            tracing::warn!(
                path = %target.display(),
                error = code,
                "MFG Unlocker failed to load"
            );
            eprintln!("MFG Unlocker load failed (Win32 error {code}); continuing without it.");
        }
    }
}

fn is_plugin_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("dll") || ext.eq_ignore_ascii_case("asi"))
}

fn collect_unique_plugins(search_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut seen_lower: HashSet<String> = HashSet::new();
    let mut ordered = Vec::new();
    for folder in search_dirs {
        let Ok(entries) = std::fs::read_dir(folder) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|candidate| is_plugin_file(candidate))
            .collect();
        files.sort_unstable();
        for plugin in files {
            let Some(file_name) = plugin.file_name() else {
                continue;
            };
            let key = file_name.to_string_lossy().to_ascii_lowercase();
            if seen_lower.insert(key) {
                ordered.push(plugin);
            }
        }
    }
    ordered
}

fn default_mod_directories() -> Vec<PathBuf> {
    let mut folders = Vec::with_capacity(3);
    if let Some(root_dir) = resolve_install_root() {
        folders.push(root_dir.join("mods"));
    }
    if let Some(bin_dir) = resolve_exe_dir() {
        folders.push(bin_dir.join("mods"));
    }
    if let Some(local_app) = std::env::var_os("LOCALAPPDATA") {
        folders.push(PathBuf::from(local_app).join("pegasus").join("mods"));
    }
    folders
}

fn load_single_plugin(plugin_path: &Path) {
    let label = plugin_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    match attach_native_dll(plugin_path, true) {
        Ok(()) => {
            tracing::info!(
                mod_name = %label,
                path = %plugin_path.display(),
                "mod loaded"
            );
            eprintln!("Mod {label} loaded ({}).", plugin_path.display());
        }
        Err(code) => {
            tracing::warn!(
                mod_name = %label,
                path = %plugin_path.display(),
                error = code,
                "mod failed to load"
            );
            eprintln!("Mod {label} did not load (Windows error {code}): running without it.");
        }
    }
}

/// Scans standard `mods\` directories and loads every unique `.dll` / `.asi` plugin.
pub fn load_mods() {
    if env_is_enabled("PEGASUS_NO_MODS") {
        return;
    }
    let search_dirs = default_mod_directories();
    for plugin_path in collect_unique_plugins(&search_dirs) {
        load_single_plugin(&plugin_path);
    }
}

#[cfg(test)]
mod mod_loader_tests {
    use super::{
        MOD_HOST_TABLE, PegasusModHostApi, checked_rgb_byte_count, collect_unique_plugins,
        write_utf8_cstr,
    };

    #[test]
    fn host_api_header_reports_version_and_exact_struct_size() {
        assert_eq!(MOD_HOST_TABLE.version, 1);
        assert_eq!(
            MOD_HOST_TABLE.struct_size as usize,
            std::mem::size_of::<PegasusModHostApi>()
        );
        assert_eq!(
            std::mem::size_of::<PegasusModHostApi>(),
            8 + 10 * std::mem::size_of::<usize>()
        );
        assert_eq!(std::mem::offset_of!(PegasusModHostApi, version), 0);
        assert_eq!(std::mem::offset_of!(PegasusModHostApi, struct_size), 4);
        assert_eq!(
            std::mem::offset_of!(PegasusModHostApi, get_title_image_base),
            8
        );
        assert_eq!(
            std::mem::offset_of!(PegasusModHostApi, get_runtime_dir),
            8 + 9 * std::mem::size_of::<usize>()
        );
    }

    #[test]
    fn rgb_byte_count_rejects_arithmetic_overflow() {
        assert_eq!(checked_rgb_byte_count(64, 32), Some(64 * 32 * 3));
        assert_eq!(checked_rgb_byte_count(u32::MAX, u32::MAX), None);
    }

    #[test]
    fn cstr_writer_truncates_and_terminates_cleanly() {
        let mut buf = [0xAAu8; 6];
        let full_len = write_utf8_cstr(b"pegasus-dir", buf.as_mut_ptr(), buf.len());
        assert_eq!(full_len, 11);
        assert_eq!(&buf, b"pegas\0");
        assert_eq!(write_utf8_cstr(b"abc", std::ptr::null_mut(), 0), 3);
    }

    #[test]
    fn plugin_scanner_deduplicates_case_insensitively_with_first_dir_priority() {
        let root = std::env::temp_dir().join(format!("pegasus_mod_scan_{}", std::process::id()));
        let dir_a = root.join("first");
        let dir_b = root.join("second");
        let purge = |dir: &std::path::Path| drop(std::fs::remove_dir_all(dir));
        purge(&root);
        std::fs::create_dir_all(&dir_a).expect("create dir_a");
        std::fs::create_dir_all(&dir_b).expect("create dir_b");

        std::fs::write(dir_a.join("Alpha.DLL"), b"").expect("alpha");
        std::fs::write(dir_a.join("readme.txt"), b"").expect("readme");
        std::fs::write(dir_a.join("pegasus_trainer.dll.disabled"), b"").expect("disabled dll");
        std::fs::write(dir_a.join("camera.asi.DISABLED"), b"").expect("disabled asi");
        std::fs::write(dir_a.join("pegasus_trainer.ini"), b"").expect("trainer ini");
        std::fs::write(dir_b.join("alpha.dll"), b"").expect("dup alpha");
        std::fs::write(dir_b.join("beta.asi"), b"").expect("beta");

        let found = collect_unique_plugins(&[dir_a.clone(), dir_b.clone()]);
        assert_eq!(found, vec![dir_a.join("Alpha.DLL"), dir_b.join("beta.asi")]);
        purge(&root);
    }
}
