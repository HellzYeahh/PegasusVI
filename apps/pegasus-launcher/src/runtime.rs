//! Runtime root discovery, `game_scarlett_master.exe` auto-detection, `pegasus-launcher.ini`
//! persistence, Win32 shell/dialog/clipboard utilities, and game launching.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::MetadataExt;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, bail};
use windows::Win32::Foundation::{HANDLE, HGLOBAL, HWND};
use windows::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_ATTRIBUTE_TAG_INFO, FileAttributeTagInfo, FindClose,
    FindFirstFileW, GetFileInformationByHandleEx, WIN32_FIND_DATAW,
};
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};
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
        {
            if let Some(found) = auto_detect_game_dir(runtime_root) {
                cfg.game_dir = Some(found);
            }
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
        let body = format!(
            "; PegasusVI Native Launcher configuration\r\n\
             [launcher]\r\n\
             game_dir = {game_str}\r\n\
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
        if let Some(gd) = &self.game_dir {
            if gd.join("game_scarlett_master.exe").is_file() {
                let gdf = runtime_root.join("game-dir.txt");
                let desired_str = gd.to_string_lossy();
                let existing = fs::read_to_string(&gdf).ok();
                if existing.as_deref().map(str::trim) != Some(desired_str.as_ref()) {
                    let _ = fs::write(&gdf, format!("{desired_str}\r\n"));
                }
            }
        }
        Ok(())
    }

    pub fn title_exe(&self) -> Option<PathBuf> {
        let p = self.game_dir.as_ref()?.join("game_scarlett_master.exe");
        p.is_file().then_some(p)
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
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if exe_dir.join("bin").join("pegasus.exe").is_file() {
                return exe_dir.to_path_buf();
            }
            if exe_dir
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
            {
                if let Some(parent) = exe_dir.parent() {
                    return parent.to_path_buf();
                }
            }
            // During dev runs from `PegasusVI-v2/target/...`, detect sibling `pegasus-v3` then `pegasus-v2`.
            if let Some(sibling) = detect_sibling_runtime(exe_dir) {
                return sibling;
            }
            return exe_dir.to_path_buf();
        }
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
    if let Ok(txt) = fs::read_to_string(&gdf) {
        if let Some(first) = txt.lines().next().map(str::trim) {
            if !first.is_empty() {
                candidates.push(PathBuf::from(first));
            }
        }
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

/// The launcher tracks this child until exit so preparation cannot overlap Play.
pub fn launch_game(runtime_root: &Path, cfg: &LauncherConfig, qs: &QuickSettings) -> Result<Child> {
    let (mut cmd, title_exe) = runtime_command(runtime_root, cfg)?;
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
    if let Ok(log_out) = fs::File::create(&play_log) {
        if let Ok(log_err) = log_out.try_clone() {
            cmd.stdout(log_out).stderr(log_err);
        }
    }

    cmd.spawn().context("spawning pegasus.exe")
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
}
