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

static MFG_UNLOCKER_ACTIVE: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
pub fn mfg_loaded() -> bool {
    MFG_UNLOCKER_ACTIVE.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn load_native_module(path: &Path) -> Result<(), u32> {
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
        Ok(())
    }
}

#[cfg(not(windows))]
fn load_native_module(_path: &Path) -> Result<(), u32> {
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
        search_paths.push(local_app_data.join("darner").join("mfg").join("winmm.dll"));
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
                "PEGASUS_MFG_UNLOCKER=1 set, but winmm.dll was not found in mfg\\, %LOCALAPPDATA%\\pegasus\\mfg\\, or %LOCALAPPDATA%\\darner\\mfg\\"
            );
        }
        return;
    };
    match load_native_module(&dll_path) {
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
        match load_native_module(&dll_path) {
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
