//! Runtime root discovery, `game_scarlett_master.exe` auto-detection, `pegasus-launcher.ini`
//! persistence, Win32 shell/dialog/clipboard utilities, and game launching.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Write;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::MetadataExt;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use windows::Win32::Foundation::{
    CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, HGLOBAL, HWND,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIFactory4,
};
use windows::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_ATTRIBUTE_TAG_INFO, FileAttributeTagInfo, FindClose,
    FindFirstFileW, GetFileInformationByHandleEx, WIN32_FIND_DATAW,
};
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetExitCodeProcess, INFINITE, WaitForSingleObject,
};
use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
use windows::Win32::UI::Shell::{
    FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog,
    IFileOpenDialog, SIGDN_FILESYSPATH, ShellExecuteW,
};
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
use windows_core::{PCWSTR, w};

use crate::first_run::SetupStatus;
use crate::settings_io::QuickSettings;

const CF_UNICODETEXT_ID: u32 = 13;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
pub const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;
pub const IO_REPARSE_TAG_LX_SYMLINK: u32 = 0xA000_001D;
pub const IO_REPARSE_TAG_CLOUD: u32 = 0x9000_001A;
pub const IO_REPARSE_TAG_CLOUD_MASK: u32 = 0x0000_F000;
pub const IO_REPARSE_TAG_PROJFS: u32 = 0x9000_001C;

/// Permits non-redirecting Windows cloud/projection placeholders (`IO_REPARSE_TAG_CLOUD*`
/// used by OneDrive Known Folder Move and `IO_REPARSE_TAG_PROJFS`), while rejecting symlinks
/// (`0xA000000C`), junctions/mount points (`0xA0000003`), WSL symlinks (`0xA000001D`), and
/// all unknown non-cloud reparse tags.
pub fn is_permitted_reparse_tag(tag: u32) -> bool {
    if matches!(
        tag,
        IO_REPARSE_TAG_MOUNT_POINT | IO_REPARSE_TAG_SYMLINK | IO_REPARSE_TAG_LX_SYMLINK
    ) {
        return false;
    }
    (tag & !IO_REPARSE_TAG_CLOUD_MASK) == IO_REPARSE_TAG_CLOUD || tag == IO_REPARSE_TAG_PROJFS
}

/// Returns `true` when `path` is a symlink, junction, or unknown non-cloud reparse point.
/// Inspects the actual Windows reparse tag via `FindFirstFileW` (`WIN32_FIND_DATAW.dwReserved0`)
/// whenever `FILE_ATTRIBUTE_REPARSE_POINT` is set.
pub fn path_is_unsafe_reparse(path: &Path, meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0 {
        return false;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 3 && matches!(wide.last().copied(), Some(0x5C | 0x2F)) {
        wide.pop();
    }
    wide.push(0);
    let mut data = WIN32_FIND_DATAW::default();
    // SAFETY: `wide` is NUL-terminated UTF-16 and `data` is writable for the duration of the call.
    let Ok(handle) = (unsafe { FindFirstFileW(PCWSTR(wide.as_ptr()), &mut data) }) else {
        return true;
    };
    // SAFETY: `handle` was returned by `FindFirstFileW`.
    let _ = unsafe { FindClose(handle) };
    if (data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0 {
        return false;
    }
    !is_permitted_reparse_tag(data.dwReserved0)
}

/// Handle-backed TOCTOU-free reparse check using `GetFileInformationByHandleEx(FileAttributeTagInfo)`.
pub fn handle_is_unsafe_reparse(file: &File, meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0 {
        return false;
    }
    let mut info = FILE_ATTRIBUTE_TAG_INFO::default();
    // SAFETY: `file` owns a live Win32 handle and `info` is writable.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            HANDLE(file.as_raw_handle()),
            FileAttributeTagInfo,
            (&raw mut info).cast(),
            size_of::<FILE_ATTRIBUTE_TAG_INFO>() as u32,
        )
    };
    if ok.is_err() {
        return true;
    }
    if (info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0) == 0 {
        return false;
    }
    !is_permitted_reparse_tag(info.ReparseTag)
}

/// Launcher-specific preferences stored in `<runtime_root>\pegasus-launcher.ini`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LauncherConfig {
    pub setup: SetupStatus,
    pub game_dir: Option<PathBuf>,
    pub hyperion_packs_dir: Option<PathBuf>,
    pub skip_intro: bool,
    pub d3d12_debug: bool,
    pub extra_args: String,
    pub last_update_check: String,
}

impl Default for LauncherConfig {
    fn default() -> Self {
        Self {
            setup: SetupStatus::New,
            game_dir: None,
            hyperion_packs_dir: None,
            skip_intro: true,
            d3d12_debug: false,
            extra_args: String::new(),
            last_update_check: String::new(),
        }
    }
}

impl LauncherConfig {
    pub fn load(runtime_root: &Path) -> Self {
        let mut cfg = Self::default();
        let ini_path = runtime_root.join("pegasus-launcher.ini");
        // Decide before discovery or any writes. A sibling game is not a previous launch.
        let text = fs::read_to_string(&ini_path).ok();
        cfg.setup = SetupStatus::detect(runtime_root, text.as_deref());
        if let Some(text) = text {
            for line in text.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with(';') || t.starts_with('#') || t.starts_with('[') {
                    continue;
                }
                let Some((k, v)) = t.split_once('=') else {
                    continue;
                };
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "game_dir" if !val.is_empty() => cfg.game_dir = Some(PathBuf::from(val)),
                    "hyperion_packs_dir" if !val.is_empty() => {
                        cfg.hyperion_packs_dir = Some(PathBuf::from(val));
                    }
                    "skip_intro" => {
                        cfg.skip_intro = matches!(
                            val.to_ascii_lowercase().as_str(),
                            "1" | "on" | "true" | "yes"
                        );
                    }
                    "d3d12_debug" => {
                        cfg.d3d12_debug = matches!(
                            val.to_ascii_lowercase().as_str(),
                            "1" | "on" | "true" | "yes"
                        );
                    }
                    "setup" if val == "finished" => cfg.setup = SetupStatus::Finished,
                    "setup" if val == "skipped" => cfg.setup = SetupStatus::Skipped,
                    "extra_args" => cfg.extra_args = val.to_owned(),
                    "last_update_check" => cfg.last_update_check = val.to_owned(),
                    _ => {}
                }
            }
        }
        if cfg
            .game_dir
            .as_ref()
            .is_none_or(|d| !d.join("game_scarlett_master.exe").is_file())
            && let Some(found) = auto_detect_game_dir(runtime_root)
        {
            cfg.game_dir = Some(found);
        }
        cfg
    }

    pub fn save(&self, runtime_root: &Path) -> Result<()> {
        let ini_path = runtime_root.join("pegasus-launcher.ini");
        let game_str = self
            .game_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let packs_str = self
            .configured_hyperion_packs_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let body = format!(
            "; PegasusVI Native Launcher configuration\r\n\
             [launcher]\r\n\
             game_dir = {game_str}\r\n\
             hyperion_packs_dir = {packs_str}\r\n\
             skip_intro = {}\r\n\
             d3d12_debug = {}\r\n\
             extra_args = {}\r\n\
             last_update_check = {}\r\n\
             setup = {}\r\n",
            if self.skip_intro { "on" } else { "off" },
            if self.d3d12_debug { "on" } else { "off" },
            self.extra_args.trim(),
            self.last_update_check.trim(),
            self.setup.token(),
        );
        fs::write(&ini_path, body).with_context(|| format!("writing {}", ini_path.display()))?;

        // Keep `game-dir.txt` synced whenever `self.game_dir` points to a valid title directory.
        if let Some(gd) = &self.game_dir
            && gd.join("game_scarlett_master.exe").is_file()
        {
            let gdf = runtime_root.join("game-dir.txt");
            let desired_str = gd.to_string_lossy();
            let existing = fs::read_to_string(&gdf).ok();
            if existing.as_deref().map(str::trim) != Some(desired_str.as_ref()) {
                let _ = fs::write(&gdf, format!("{desired_str}\r\n"));
            }
        }
        Ok(())
    }

    pub fn title_exe(&self) -> Option<PathBuf> {
        let p = self.game_dir.as_ref()?.join("game_scarlett_master.exe");
        p.is_file().then_some(p)
    }

    /// Returns the custom Hyperion `.pgtx` packs directory when configured and non-empty.
    pub fn configured_hyperion_packs_dir(&self) -> Option<&Path> {
        self.hyperion_packs_dir
            .as_deref()
            .filter(|p| !p.as_os_str().is_empty())
    }
}

fn detect_sibling_runtime(exe_dir: &Path) -> Option<PathBuf> {
    for ancestor in exe_dir.ancestors().take(5) {
        for folder in ["pegasus-v3", "pegasus-v2"] {
            let candidate = ancestor.join(folder);
            if candidate.join("bin").join("pegasus.exe").is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolves the PegasusVI runtime root directory (where `bin\pegasus.exe`, `cache\`, and `data\` live).
pub fn resolve_runtime_root(override_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        if exe_dir.join("bin").join("pegasus.exe").is_file() {
            return exe_dir.to_path_buf();
        }
        if exe_dir
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
            && let Some(parent) = exe_dir.parent()
        {
            return parent.to_path_buf();
        }
        // During dev runs from `PegasusVI-v2/target/...`, detect sibling `pegasus-v3` then `pegasus-v2`.
        if let Some(sibling) = detect_sibling_runtime(exe_dir) {
            return sibling;
        }
        return exe_dir.to_path_buf();
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// Cleans up any leftover `pegasus-launcher.exe.old` file created during a previous self-update.
pub fn cleanup_self_update_remnant() {
    if let Ok(exe) = std::env::current_exe() {
        let old_name = format!(
            "{}.old",
            exe.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("pegasus-launcher.exe")
        );
        let old_path = exe.with_file_name(old_name);
        if old_path.is_file() {
            let _ = fs::remove_file(&old_path);
        }
    }
}

/// Attempts to locate the directory containing `game_scarlett_master.exe`.
pub fn auto_detect_game_dir(runtime_root: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(env_dir) = std::env::var("PEGASUS_GAME_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }

    let gdf = runtime_root.join("game-dir.txt");
    if let Ok(txt) = fs::read_to_string(&gdf)
        && let Some(first) = txt.lines().next().map(str::trim)
        && !first.is_empty()
    {
        candidates.push(PathBuf::from(first));
    }

    candidates.push(runtime_root.to_path_buf());
    if let Some(parent) = runtime_root.parent() {
        candidates.push(parent.to_path_buf());
        if let Ok(rd) = fs::read_dir(parent) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    candidates.push(p);
                }
            }
        }
    }

    candidates
        .into_iter()
        .find(|dir| dir.join("game_scarlett_master.exe").is_file())
}

pub fn pegasus_exe_path(runtime_root: &Path) -> PathBuf {
    let primary = runtime_root.join("bin").join("pegasus.exe");
    if primary.is_file() {
        return primary;
    }
    let flat = runtime_root.join("pegasus.exe");
    if flat.is_file() {
        return flat;
    }
    primary
}

pub fn settings_ini_path(runtime_root: &Path) -> PathBuf {
    runtime_root
        .join("data")
        .join("7952987A")
        .join("settings.ini")
}

/// Shared runtime environment. Only the Play action adds execution flags and title arguments.
fn runtime_command(runtime_root: &Path, cfg: &LauncherConfig) -> Result<(Command, PathBuf)> {
    let runtime_root = std::path::absolute(runtime_root)?;
    let exe = pegasus_exe_path(&runtime_root);
    if !exe.is_file() {
        bail!("pegasus.exe not found at {}", exe.display());
    }
    let title_exe = cfg
        .title_exe()
        .context("Locate game_scarlett_master.exe first before launching")?;
    let title_exe = std::path::absolute(title_exe)?;
    let game_dir = title_exe.parent().unwrap_or(&runtime_root);

    let cache_dir = runtime_root.join("cache");
    let data_dir = runtime_root.join("data");

    let bin_dir = exe.parent().unwrap_or(&runtime_root);
    let mut cmd = Command::new(&exe);
    cmd.current_dir(&runtime_root)
        .env("PEGASUS_CACHE_DIR", &cache_dir)
        .env("PEGASUS_DATA_DIR", &data_dir)
        .env("PEGASUS_GAME_DIR", game_dir)
        .env("PEGASUS_SHADER_REPLACE", bin_dir.join("shader-replace"))
        .env("PEGASUS_DLSS_PATH", bin_dir.join("dlss"))
        .env("PEGASUS_FSR_PATH", bin_dir.join("fsr"))
        .env("PEGASUS_DISPLAY_MODE", "borderless")
        .env("PEGASUS_DS_TRIGGERS", "1");

    if cfg.d3d12_debug {
        cmd.env("PEGASUS_D3D12_DEBUG", "1");
    }

    cmd.creation_flags(CREATE_NO_WINDOW);
    Ok((cmd, title_exe))
}

pub fn prepare_command(
    runtime_root: &Path,
    cfg: &LauncherConfig,
    qs: &QuickSettings,
) -> Result<Command> {
    let (mut cmd, title_exe) = runtime_command(runtime_root, cfg)?;
    cmd.arg("prepare")
        .arg(title_exe)
        .arg("--console")
        .arg(qs.console_profile.as_ini())
        .env_remove("PEGASUS_PRELOAD")
        .env_remove("PEGASUS_HIDDEN_WINDOW")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    Ok(cmd)
}

/// Quote-aware argument tokenizer for `extra_args` so Windows paths with spaces
/// (e.g. `-log "C:\My Games\out.log"` or `--dir="C:\My Games"`) stay intact.
pub fn split_extra_args(input: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('"') => {
                if ch == '\\' {
                    let mut slashes = 1usize;
                    while chars.peek() == Some(&'\\') {
                        chars.next();
                        slashes += 1;
                    }
                    if chars.peek() == Some(&'"') {
                        for _ in 0..(slashes / 2) {
                            current.push('\\');
                        }
                        if slashes % 2 == 1 {
                            chars.next();
                            current.push('"');
                        } else {
                            chars.next();
                            quote = None;
                        }
                    } else {
                        for _ in 0..slashes {
                            current.push('\\');
                        }
                    }
                } else if ch == '"' {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            Some(_) => unreachable!(),
            None => {
                if ch.is_whitespace() {
                    if in_token {
                        args.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                } else if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_token = true;
                } else {
                    current.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if in_token {
        args.push(current);
    }
    args
}

/// Decodes a Windows NTSTATUS / HRESULT / Win32 process exit code into
/// `(symbolic_name, plain_english_hint)`.
pub fn decode_windows_exit_code(code: u32) -> (&'static str, &'static str) {
    match code {
        0x0000_0000 => ("STATUS_SUCCESS", "clean process exit"),
        0xC000_0005 => (
            "STATUS_ACCESS_VIOLATION",
            "invalid memory read/write/execute (often GPU driver, shader compiler, or title null-pointer fault)",
        ),
        0xC000_0409 => (
            "STATUS_STACK_BUFFER_OVERRUN",
            "Windows __fastfail security abort (CRT/driver/stack corruption; bypasses UnhandledExceptionFilter)",
        ),
        0xC000_00FD => (
            "STATUS_STACK_OVERFLOW",
            "thread stack exhausted (deep recursion or shader compiler stack overflow)",
        ),
        0xC000_001D => (
            "STATUS_ILLEGAL_INSTRUCTION",
            "unsupported CPU instruction (e.g. AMD Zen CLZERO on non-CLZERO CPU)",
        ),
        0xC000_0374 => (
            "STATUS_HEAP_CORRUPTION",
            "Windows heap corruption detected by ntdll",
        ),
        0xC000_0135 => (
            "STATUS_DLL_NOT_FOUND",
            "required runtime DLL could not be loaded",
        ),
        0xC000_0139 => (
            "STATUS_ENTRYPOINT_NOT_FOUND",
            "incompatible or mismatched DLL version missing a required export",
        ),
        0xC000_013A => (
            "STATUS_CONTROL_C_EXIT",
            "terminated by user Ctrl+C / console close",
        ),
        0xC000_0094 => (
            "STATUS_INTEGER_DIVIDE_BY_ZERO",
            "integer divide by zero fault",
        ),
        0xC000_0096 => (
            "STATUS_PRIVILEGED_INSTRUCTION",
            "privileged CPU instruction fault",
        ),
        0x4000_0015 => (
            "STATUS_FATAL_APP_EXIT",
            "fatal runtime abort() / CRT termination",
        ),
        0x8000_0003 => (
            "STATUS_BREAKPOINT",
            "debug breakpoint or title assertion trap (int3)",
        ),
        0x887A_0005 => (
            "DXGI_ERROR_DEVICE_REMOVED",
            "Windows reset the GPU driver / D3D12 device lost",
        ),
        0x887A_0006 => (
            "DXGI_ERROR_DEVICE_HUNG",
            "GPU command timed out (Windows TDR reset)",
        ),
        0x887A_0007 => (
            "DXGI_ERROR_DEVICE_RESET",
            "GPU device reset due to a badly formed command",
        ),
        0x887A_0020 => (
            "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
            "GPU driver encountered an unrecoverable internal error",
        ),
        0x8007_000E => ("E_OUTOFMEMORY", "out of system RAM or GPU VRAM"),
        0x0000_0001 => (
            "EXIT_FAILURE",
            "process exited with generic error code 1 (check play.log / pegasus.log tail)",
        ),
        _ => (
            "UNKNOWN_NONZERO_EXIT",
            "unexpected non-zero exit code without a runtime crash record",
        ),
    }
}

/// Returns `true` when `exit_code` represents an unexpected non-zero crash exit that should
/// trigger `[SILENT_EXIT]` synthesis if no new `crashes.log` entry was written.
pub const fn is_unexpected_exit_code(exit_code: u32) -> bool {
    const STATUS_CONTROL_C_EXIT: u32 = 0xC000_013A;
    const DBG_TERMINATE_PROCESS: u32 = 0x4001_0004;
    const STILL_ACTIVE_CODE: u32 = 259;
    !matches!(
        exit_code,
        0 | STATUS_CONTROL_C_EXIT | DBG_TERMINATE_PROCESS | STILL_ACTIVE_CODE
    )
}

#[derive(Default)]
struct ExitWatchState {
    generation: u64,
    running_handle: usize,
    finalizing: bool,
}

static EXIT_WATCH: LazyLock<(Mutex<ExitWatchState>, Condvar)> =
    LazyLock::new(|| (Mutex::new(ExitWatchState::default()), Condvar::new()));

/// Waits briefly for a just-exited `pegasus.exe` watcher thread to finish writing its
/// `[SILENT_EXIT]` report so Crash Doctor never races with `WorkerEvent::GameExited`.
/// Returns immediately if no game was launched or if the game is still running.
pub fn wait_for_exited_game_report(timeout: Duration) {
    const STILL_ACTIVE_CODE: u32 = 259;
    let (lock, cvar) = &*EXIT_WATCH;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = Instant::now() + timeout;

    loop {
        if state.finalizing {
            let now = Instant::now();
            if now >= deadline {
                return;
            }
            let (guard, res) = cvar
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
            if res.timed_out() {
                return;
            }
            continue;
        }
        if state.running_handle == 0 {
            return;
        }
        // Probe whether the tracked process already exited; if it is still alive, return immediately.
        let mut code: u32 = STILL_ACTIVE_CODE;
        // SAFETY: `running_handle` is kept alive by the watcher thread until it clears `running_handle`.
        let queried =
            unsafe { GetExitCodeProcess(HANDLE(state.running_handle as *mut _), &mut code) };
        if queried.is_err() || code == STILL_ACTIVE_CODE {
            return;
        }
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let (guard, res) = cvar
            .wait_timeout(state, (deadline - now).min(Duration::from_millis(25)))
            .unwrap_or_else(|e| e.into_inner());
        state = guard;
        if res.timed_out() && !state.finalizing {
            // Re-loop to re-check `running_handle` / `finalizing` until overall `deadline`.
            continue;
        }
    }
}

/// Lightweight DXGI-only primary hardware GPU summary (`Vendor — Name`) cached once per launcher run.
pub fn detect_primary_gpu_summary() -> String {
    static CACHED: OnceLock<String> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            // SAFETY: Standard DXGI 1.4 enumeration; COM interfaces released cleanly on drop.
            let factory: IDXGIFactory4 = match unsafe { CreateDXGIFactory1() } {
                Ok(f) => f,
                Err(_) => return "Unknown GPU (DXGI unavailable)".to_owned(),
            };
            let mut best: Option<(u64, String)> = None;
            let mut idx = 0u32;
            while let Ok(adapter) = unsafe { factory.EnumAdapters1(idx) } {
                idx += 1;
                let adapter: IDXGIAdapter1 = adapter;
                let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                    continue;
                };
                if (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0 {
                    continue;
                }
                let nul = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..nul])
                    .trim()
                    .to_owned();
                let vendor = crate::hardware::GpuVendor::from_pci_id(desc.VendorId).label();
                let vram = desc.DedicatedVideoMemory as u64;
                let summary = format!("{vendor} — {name} (PCI {:#06x})", desc.VendorId);
                if best.as_ref().is_none_or(|(best_vram, _)| vram > *best_vram) {
                    best = Some((vram, summary));
                }
            }
            best.map(|(_, s)| s)
                .unwrap_or_else(|| "Unknown GPU".to_owned())
        })
        .clone()
}

fn file_len_or_zero(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn collect_sanitized_log_tail(runtime_root: &Path, game_dir: Option<&Path>) -> Vec<String> {
    let candidates = [
        runtime_root.join("logs").join("pegasus.log"),
        runtime_root.join("logs").join("play.log"),
        runtime_root.join("pegasus.log"),
    ];
    for path in &candidates {
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        let tail: Vec<&str> = content
            .lines()
            .rev()
            .filter(|l| !l.trim().is_empty())
            .take(12)
            .collect();
        if !tail.is_empty() {
            let label = path
                .strip_prefix(runtime_root)
                .unwrap_or(path)
                .to_string_lossy();
            let mut out = Vec::with_capacity(tail.len() + 1);
            out.push(format!("  tail ({label}):"));
            for line in tail.into_iter().rev() {
                let scrubbed =
                    crate::crash_doctor::scrub_privacy_paths(line.trim(), runtime_root, game_dir);
                let clipped: String = scrubbed.chars().take(220).collect();
                out.push(format!("    {clipped}"));
            }
            return out;
        }
    }
    Vec::new()
}

/// Synthesizes and atomically appends a `[SILENT_EXIT]` crash report to `logs\crashes.log`
/// whenever `pegasus.exe` terminates with an unexpected non-zero exit code without having
/// appended a new entry to either `logs\crashes.log` or `data\7952987A\crashes.log`.
///
/// Returns `Ok(true)` if a new `[SILENT_EXIT]` record was appended, or `Ok(false)` if skipped
/// (clean exit, intentional cancel, or runtime already wrote a crash record).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_silent_exit_report(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    pid: u32,
    exit_code: u32,
    duration_secs: f64,
    gpu_summary: &str,
    prev_logs_crash_len: u64,
    prev_data_crash_len: u64,
) -> Result<bool> {
    if !is_unexpected_exit_code(exit_code) {
        return Ok(false);
    }
    let logs_crash_path = runtime_root.join("logs").join("crashes.log");
    let data_crash_path = runtime_root
        .join("data")
        .join("7952987A")
        .join("crashes.log");
    let logs_grew = file_len_or_zero(&logs_crash_path) > prev_logs_crash_len;
    let data_grew = file_len_or_zero(&data_crash_path) > prev_data_crash_len;
    if logs_grew || data_grew {
        return Ok(false);
    }

    let (code_name, code_hint) = decode_windows_exit_code(exit_code);
    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut record = format!(
        "unix time {unix_secs}, process {pid}\n\
         [SILENT_EXIT] pegasus.exe exited unexpectedly with code {exit_code:#010x} ({code_name} — {code_hint})\n\
         \x20 duration: {duration_secs:.1}s\n\
         \x20 gpu: {gpu_summary}\n\
         \x20 note: process terminated before PegasusVI could write an unhandled-exception entry to crashes.log\n"
    );
    for tail_line in collect_sanitized_log_tail(runtime_root, game_dir) {
        record.push_str(&tail_line);
        record.push('\n');
    }
    record.push('\n');

    if let Some(parent) = logs_crash_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&logs_crash_path)
        .with_context(|| format!("opening {}", logs_crash_path.display()))?;
    file.write_all(record.as_bytes())?;
    file.flush()?;
    Ok(true)
}

fn spawn_silent_exit_watcher(
    child: &Child,
    runtime_root: PathBuf,
    game_dir: Option<PathBuf>,
    prev_logs_crash_len: u64,
    prev_data_crash_len: u64,
    started_at: Instant,
) {
    let pid = child.id();
    let mut dup = HANDLE::default();
    // SAFETY: Duplicates the live child process handle so the watcher thread can observe
    // its exit code independently of `Child::wait()` in the UI worker.
    let dup_ok = unsafe {
        let cur = GetCurrentProcess();
        DuplicateHandle(
            cur,
            HANDLE(child.as_raw_handle()),
            cur,
            &mut dup,
            0,
            false,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if dup_ok.is_err() || dup.is_invalid() {
        return;
    }
    let raw_handle = dup.0 as usize;
    let gpu_summary = detect_primary_gpu_summary();
    let session_gen = {
        let (lock, _) = &*EXIT_WATCH;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.generation = st.generation.wrapping_add(1);
        st.running_handle = raw_handle;
        st.finalizing = false;
        st.generation
    };

    let spawn_res = std::thread::Builder::new()
        .name("launcher-exit-watch".to_owned())
        .spawn(move || {
            let handle = HANDLE(raw_handle as *mut _);
            // SAFETY: `handle` is an owned duplicated process handle.
            unsafe { WaitForSingleObject(handle, INFINITE) };
            let mut exit_code: u32 = 0;
            // SAFETY: `handle` is still valid until `CloseHandle` below.
            let got_code = unsafe { GetExitCodeProcess(handle, &mut exit_code) }.is_ok();
            let superseded = {
                let (lock, cvar) = &*EXIT_WATCH;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                let is_latest = st.generation == session_gen;
                if is_latest {
                    st.running_handle = 0;
                    st.finalizing = true;
                }
                cvar.notify_all();
                !is_latest
            };
            // SAFETY: `running_handle` cleared above before closing handle.
            let _ = unsafe { CloseHandle(handle) };

            if got_code && !superseded {
                let elapsed = started_at.elapsed().as_secs_f64();
                let _ = synthesize_silent_exit_report(
                    &runtime_root,
                    game_dir.as_deref(),
                    pid,
                    exit_code,
                    elapsed,
                    &gpu_summary,
                    prev_logs_crash_len,
                    prev_data_crash_len,
                );
            }

            let (lock, cvar) = &*EXIT_WATCH;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if st.generation == session_gen {
                st.finalizing = false;
            }
            cvar.notify_all();
        });
    if spawn_res.is_err() {
        let (lock, cvar) = &*EXIT_WATCH;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if st.generation == session_gen {
            st.running_handle = 0;
            st.finalizing = false;
        }
        cvar.notify_all();
        // SAFETY: watcher failed to spawn; release duplicated handle.
        let _ = unsafe { CloseHandle(HANDLE(raw_handle as *mut _)) };
    }
}

fn apply_hyperion_packs_env(cmd: &mut Command, cfg: &LauncherConfig) {
    if let Some(dir) = cfg.configured_hyperion_packs_dir() {
        cmd.env("PEGASUS_HYPERION_PACKS_DIR", dir);
    }
}

/// The launcher tracks this child until exit so preparation cannot overlap Play.
pub fn launch_game(runtime_root: &Path, cfg: &LauncherConfig, qs: &QuickSettings) -> Result<Child> {
    let (mut cmd, title_exe) = runtime_command(runtime_root, cfg)?;
    apply_hyperion_packs_env(&mut cmd, cfg);
    let logs_dir = runtime_root.join("logs");
    let _ = fs::create_dir_all(runtime_root.join("cache"));
    let _ = fs::create_dir_all(runtime_root.join("data"));
    let _ = fs::create_dir_all(&logs_dir);
    cmd.arg("run")
        .arg(&title_exe)
        .arg("--execute")
        .arg("--console")
        .arg(qs.console_profile.as_ini())
        .arg("--");

    if cfg.skip_intro {
        cmd.arg("-skipToIIS");
    }
    for extra in split_extra_args(&cfg.extra_args) {
        cmd.arg(extra);
    }

    // Redirect stdout/stderr into `logs/play.log` so Crash Doctor always has fresh diagnostics.
    let play_log = logs_dir.join("play.log");
    if let Ok(log_out) = fs::File::create(&play_log)
        && let Ok(log_err) = log_out.try_clone()
    {
        cmd.stdout(log_out).stderr(log_err);
    }

    let prev_logs_crash_len = file_len_or_zero(&logs_dir.join("crashes.log"));
    let prev_data_crash_len = file_len_or_zero(
        &runtime_root
            .join("data")
            .join("7952987A")
            .join("crashes.log"),
    );
    let started_at = Instant::now();
    let child = cmd.spawn().context("spawning pegasus.exe")?;
    spawn_silent_exit_watcher(
        &child,
        runtime_root.to_path_buf(),
        cfg.game_dir.clone(),
        prev_logs_crash_len,
        prev_data_crash_len,
        started_at,
    );
    Ok(child)
}

pub fn to_wide_null(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

pub fn str_to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Opens a folder or file in Windows Explorer.
pub fn open_in_explorer(path: &Path) -> Result<()> {
    let _ = fs::create_dir_all(path);
    let target = to_wide_null(path.as_os_str());
    // SAFETY: `target` is valid NUL-terminated UTF-16 for the duration of `ShellExecuteW`.
    let rc = unsafe {
        ShellExecuteW(
            None,
            w!("open"),
            PCWSTR(target.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        )
    };
    if (rc.0 as isize) <= 32 {
        bail!(
            "ShellExecuteW failed opening {} (code {})",
            path.display(),
            rc.0 as isize
        );
    }
    Ok(())
}

/// Opens an existing file in its default Windows viewer without creating directories.
pub fn open_existing_file(path: &Path) -> Result<()> {
    if !path.is_file() {
        bail!("file does not exist: {}", path.display());
    }
    let target = to_wide_null(path.as_os_str());
    // SAFETY: `target` is valid NUL-terminated UTF-16 for the duration of `ShellExecuteW`.
    let rc = unsafe {
        ShellExecuteW(
            None,
            w!("open"),
            PCWSTR(target.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        )
    };
    if (rc.0 as isize) <= 32 {
        bail!(
            "ShellExecuteW failed opening {} (code {})",
            path.display(),
            rc.0 as isize
        );
    }
    Ok(())
}

/// Runs `pegasus.exe nv-profile --mb 2048` elevated via UAC (`runas`) to apply NVIDIA's 2 GiB
/// driver shader heap setting (`0x001ABC0F`).
pub fn apply_nvidia_shader_heap_elevated(runtime_root: &Path) -> Result<()> {
    let exe = pegasus_exe_path(runtime_root);
    if !exe.is_file() {
        bail!("pegasus.exe not found at {}", exe.display());
    }
    let exe_w = to_wide_null(exe.as_os_str());
    let params_w = str_to_wide_null("nv-profile --mb 2048");
    let dir_w = to_wide_null(runtime_root.as_os_str());
    // SAFETY: All wide string pointers remain live during `ShellExecuteW`.
    let rc = unsafe {
        ShellExecuteW(
            None,
            w!("runas"),
            PCWSTR(exe_w.as_ptr()),
            PCWSTR(params_w.as_ptr()),
            PCWSTR(dir_w.as_ptr()),
            SW_SHOWNORMAL,
        )
    };
    if (rc.0 as isize) <= 32 {
        bail!(
            "Elevated nv-profile was cancelled or failed (code {})",
            rc.0 as isize
        );
    }
    Ok(())
}

/// Copies UTF-8 text to the Windows clipboard as `CF_UNICODETEXT`.
pub fn copy_text_to_clipboard(text: &str) -> Result<()> {
    let wide = str_to_wide_null(text);
    let byte_len = wide.len() * 2;
    // SAFETY: Standard Win32 clipboard sequence; ownership of `hmem` passes to OS on success.
    unsafe {
        OpenClipboard(None).context("OpenClipboard failed")?;
        let _ = EmptyClipboard();
        let hmem: HGLOBAL = match GlobalAlloc(GMEM_MOVEABLE, byte_len) {
            Ok(h) => h,
            Err(e) => {
                let _ = CloseClipboard();
                return Err(e.into());
            }
        };
        let ptr = GlobalLock(hmem) as *mut u16;
        if ptr.is_null() {
            let _ = CloseClipboard();
            bail!("GlobalLock returned null");
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
        let _ = GlobalUnlock(hmem);
        if SetClipboardData(CF_UNICODETEXT_ID, Some(HANDLE(hmem.0))).is_err() {
            let _ = CloseClipboard();
            bail!("SetClipboardData failed");
        }
        let _ = CloseClipboard();
    }
    Ok(())
}

/// Opens a native Win32 `IFileOpenDialog` to pick either a folder or `game_scarlett_master.exe`.
pub fn pick_path_dialog(owner: HWND, pick_folders: bool, title: &str) -> Option<PathBuf> {
    // SAFETY: COM apartment is initialized on the UI thread; COM interfaces are released on drop.
    unsafe {
        let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_ALL).ok()?;
        let mut opts = dialog.GetOptions().ok()?;
        opts |= FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST;
        if pick_folders {
            opts |= FOS_PICKFOLDERS;
        } else {
            opts |= FOS_FILEMUSTEXIST;
            let specs = [COMDLG_FILTERSPEC {
                pszName: w!("Xbox Series Title (game_scarlett_master.exe)"),
                pszSpec: w!("game_scarlett_master.exe;*.exe"),
            }];
            let _ = dialog.SetFileTypes(&specs);
        }
        let _ = dialog.SetOptions(opts);
        let title_w = str_to_wide_null(title);
        let _ = dialog.SetTitle(PCWSTR(title_w.as_ptr()));
        if dialog.Show(Some(owner)).is_err() {
            return None;
        }
        let item = dialog.GetResult().ok()?;
        let pwstr = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let mut len = 0usize;
        while *pwstr.0.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(pwstr.0, len);
        let path = PathBuf::from(std::ffi::OsString::from_wide(slice));
        CoTaskMemFree(Some(pwstr.0 as *const _));
        Some(path)
    }
}

/// Formats a byte count in human-readable binary units (`GiB`, `MiB`, `KiB`, `B`).
pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a `SystemTime` as `YYYYMMDD_HHMMSS` UTC (zero external chrono crate needed).
pub fn format_timestamp_compact(t: std::time::SystemTime) -> String {
    let secs = t
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d, hh, mm, ss) = unix_secs_to_ymd_hms(secs);
    format!("{y:04}{m:02}{d:02}_{hh:02}{mm:02}{ss:02}")
}

/// Formats a `SystemTime` as `YYYY-MM-DD HH:MM UTC`.
pub fn format_timestamp_display(t: std::time::SystemTime) -> String {
    let secs = t
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d, hh, mm, _) = unix_secs_to_ymd_hms(secs);
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02} UTC")
}

/// Howard Hinnant's civil-from-days conversion (proleptic Gregorian calendar, UTC).
pub fn unix_secs_to_ymd_hms(secs: u64) -> (i32, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = (rem / 3600) as u32;
    let mm = ((rem % 3600) / 60) as u32;
    let ss = (rem % 60) as u32;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m, d, hh, mm, ss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reparse_tag_classification_permits_onedrive_cloud_and_projfs_only() {
        for tag in [
            IO_REPARSE_TAG_CLOUD,
            0x9000_101A,
            0x9000_601A,
            0x9000_F01A,
            IO_REPARSE_TAG_PROJFS,
        ] {
            assert!(is_permitted_reparse_tag(tag), "{tag:#x}");
        }
        for tag in [
            IO_REPARSE_TAG_MOUNT_POINT,
            IO_REPARSE_TAG_SYMLINK,
            IO_REPARSE_TAG_LX_SYMLINK,
            0x8000_001B,
            0x9000_0000,
            0,
        ] {
            assert!(!is_permitted_reparse_tag(tag), "{tag:#x}");
        }
    }

    #[test]
    fn split_extra_args_preserves_quoted_paths_and_embedded_quotes() {
        assert_eq!(
            split_extra_args(
                r#"-log "C:\My Games\GTA VI\out.log" --flag="a b" 'single arg' "" plain"#
            ),
            vec![
                "-log",
                r"C:\My Games\GTA VI\out.log",
                "--flag=a b",
                "single arg",
                "",
                "plain",
            ]
        );
        assert_eq!(
            split_extra_args(r#"-msg "say \"hi\"" -dir "C:\My Dir\\""#),
            vec!["-msg", r#"say "hi""#, "-dir", r"C:\My Dir\"]
        );
    }

    #[test]
    fn sibling_runtime_prefers_pegasus_v3_over_v2() {
        let base = std::env::temp_dir().join(format!("pegasus-sibling-rt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let exe_dir = base.join("PegasusVI-v2/target/release");
        let v2 = base.join("pegasus-v2");
        let v3 = base.join("pegasus-v3");
        fs::create_dir_all(&exe_dir).unwrap();
        fs::create_dir_all(v2.join("bin")).unwrap();
        fs::write(v2.join("bin/pegasus.exe"), b"v2").unwrap();
        assert_eq!(detect_sibling_runtime(&exe_dir), Some(v2.clone()));

        fs::create_dir_all(v3.join("bin")).unwrap();
        fs::write(v3.join("bin/pegasus.exe"), b"v3").unwrap();
        assert_eq!(detect_sibling_runtime(&exe_dir), Some(v3));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn save_updates_game_dir_txt_when_valid_game_dir_changes() {
        let base =
            std::env::temp_dir().join(format!("pegasus-gamedir-sync-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let rt = base.join("rt");
        let g1 = base.join("game1");
        let g2 = base.join("game2");
        for d in [&rt, &g1, &g2] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(g1.join("game_scarlett_master.exe"), b"g1").unwrap();
        fs::write(g2.join("game_scarlett_master.exe"), b"g2").unwrap();

        let mut cfg = LauncherConfig {
            game_dir: Some(g1.clone()),
            ..Default::default()
        };
        cfg.save(&rt).unwrap();
        assert_eq!(
            fs::read_to_string(rt.join("game-dir.txt")).unwrap().trim(),
            g1.to_string_lossy()
        );

        cfg.game_dir = Some(g2.clone());
        cfg.save(&rt).unwrap();
        assert_eq!(
            fs::read_to_string(rt.join("game-dir.txt")).unwrap().trim(),
            g2.to_string_lossy()
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn decode_windows_exit_code_identifies_key_ntstatus_and_dxgi_faults() {
        assert_eq!(decode_windows_exit_code(0).0, "STATUS_SUCCESS");
        assert_eq!(
            decode_windows_exit_code(0xC000_0005).0,
            "STATUS_ACCESS_VIOLATION"
        );
        assert_eq!(
            decode_windows_exit_code(0xC000_0409).0,
            "STATUS_STACK_BUFFER_OVERRUN"
        );
        assert_eq!(
            decode_windows_exit_code(0x887A_0005).0,
            "DXGI_ERROR_DEVICE_REMOVED"
        );
        assert_eq!(
            decode_windows_exit_code(0x887A_0006).0,
            "DXGI_ERROR_DEVICE_HUNG"
        );
        assert_eq!(
            decode_windows_exit_code(0xC000_00FD).0,
            "STATUS_STACK_OVERFLOW"
        );
        assert_eq!(
            decode_windows_exit_code(0xC000_001D).0,
            "STATUS_ILLEGAL_INSTRUCTION"
        );
        assert_eq!(
            decode_windows_exit_code(0xC000_0374).0,
            "STATUS_HEAP_CORRUPTION"
        );
        assert_eq!(decode_windows_exit_code(0x8007_000E).0, "E_OUTOFMEMORY");
        assert!(!is_unexpected_exit_code(0));
        assert!(!is_unexpected_exit_code(0xC000_013A));
        assert!(is_unexpected_exit_code(0xC000_0005));
        assert!(is_unexpected_exit_code(0xC000_0409));
        assert!(is_unexpected_exit_code(1));
    }

    #[test]
    fn silent_exit_synthesis_appends_only_when_nonzero_and_no_crash_log_grew() {
        let base =
            std::env::temp_dir().join(format!("pegasus-silent-exit-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let logs = base.join("logs");
        let data = base.join("data").join("7952987A");
        fs::create_dir_all(&logs).unwrap();
        fs::create_dir_all(&data).unwrap();
        fs::write(
            logs.join("pegasus.log"),
            "INFO booting world\nWARN loading C:\\Users\\TestPlayer\\secret.bin\nINFO two years ago complete\n",
        )
        .unwrap();

        // Clean exit (0) must never synthesize a crash entry.
        assert!(
            !synthesize_silent_exit_report(
                &base,
                None,
                1234,
                0,
                15.0,
                "AMD — AMD Radeon RX 6700 XT (PCI 0x1002)",
                0,
                0,
            )
            .unwrap()
        );
        assert!(!logs.join("crashes.log").exists());

        // Unexpected 0xC0000005 with no crash log growth synthesizes `[SILENT_EXIT]` with scrubbed tail.
        assert!(
            synthesize_silent_exit_report(
                &base,
                None,
                4321,
                0xC000_0005,
                28.4,
                "AMD — AMD Radeon RX 6700 XT (PCI 0x1002)",
                0,
                0,
            )
            .unwrap()
        );
        let body = fs::read_to_string(logs.join("crashes.log")).unwrap();
        assert!(body.contains("[SILENT_EXIT]"));
        assert!(body.contains("0xc0000005"));
        assert!(body.contains("STATUS_ACCESS_VIOLATION"));
        assert!(body.contains("duration: 28.4s"));
        assert!(body.contains("RX 6700 XT"));
        assert!(body.contains("two years ago complete"));
        assert!(
            !body.contains("TestPlayer"),
            "tail must be privacy-scrubbed: {body}"
        );

        // If `data\7952987A\crashes.log` already grew during the session, skip synthesis.
        fs::write(
            data.join("crashes.log"),
            "unix time 1, process 9\nreal crash\n",
        )
        .unwrap();
        let cur_logs_len = file_len_or_zero(&logs.join("crashes.log"));
        assert!(
            !synthesize_silent_exit_report(
                &base,
                None,
                5555,
                0xC000_0409,
                12.0,
                "AMD — AMD Radeon RX 6700 XT (PCI 0x1002)",
                cur_logs_len,
                0,
            )
            .unwrap()
        );
        assert_eq!(file_len_or_zero(&logs.join("crashes.log")), cur_logs_len);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn hyperion_packs_dir_persists_and_propagates_to_game_env() {
        let base =
            std::env::temp_dir().join(format!("pegasus-hyperion-packs-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let custom = base.join("NVMePacks");
        let cfg = LauncherConfig {
            hyperion_packs_dir: Some(custom.clone()),
            ..Default::default()
        };
        cfg.save(&base).unwrap();

        let reloaded = LauncherConfig::load(&base);
        assert_eq!(
            reloaded.configured_hyperion_packs_dir(),
            Some(custom.as_path())
        );

        let mut cmd = Command::new("pegasus.exe");
        apply_hyperion_packs_env(&mut cmd, &reloaded);
        let has_env = cmd.get_envs().any(|(k, v)| {
            k == OsStr::new("PEGASUS_HYPERION_PACKS_DIR") && v == Some(custom.as_os_str())
        });
        assert!(has_env, "PEGASUS_HYPERION_PACKS_DIR should be propagated");

        // Clearing back to None omits the env var and reloads as None.
        let cleared = LauncherConfig {
            hyperion_packs_dir: Some(PathBuf::new()),
            ..Default::default()
        };
        cleared.save(&base).unwrap();
        let reloaded_empty = LauncherConfig::load(&base);
        assert_eq!(reloaded_empty.hyperion_packs_dir, None);
        assert_eq!(reloaded_empty.configured_hyperion_packs_dir(), None);

        let mut cmd2 = Command::new("pegasus.exe");
        apply_hyperion_packs_env(&mut cmd2, &reloaded_empty);
        assert!(
            !cmd2
                .get_envs()
                .any(|(k, _)| k == OsStr::new("PEGASUS_HYPERION_PACKS_DIR")),
            "empty hyperion_packs_dir must not set PEGASUS_HYPERION_PACKS_DIR"
        );

        let _ = fs::remove_dir_all(&base);
    }
}
