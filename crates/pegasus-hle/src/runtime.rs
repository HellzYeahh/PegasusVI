//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// Reads the PE64 optional header `SizeOfImage` field for a mapped module at `base`.
pub(crate) fn image_size(image_base: usize) -> usize {
    const DOS_LFANEW_OFF: usize = 0x3C;
    const NT64_SIZE_OF_IMAGE_OFF: usize = 0x50;
    // SAFETY: Caller supplies a mapped PE64 image base whose DOS/NT headers remain resident.
    unsafe {
        let lfanew =
            (image_base.wrapping_add(DOS_LFANEW_OFF) as *const u32).read_unaligned() as usize;
        let nt_hdr = image_base.wrapping_add(lfanew);
        (nt_hdr.wrapping_add(NT64_SIZE_OF_IMAGE_OFF) as *const u32).read_unaligned() as usize
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
}

impl Title {
    /// Id, store id and storage quota from the manifest (zero or empty
    /// where it has none); the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        let elements = elements(text);
        let get = |path: &str| {
            elements
                .iter()
                .find(|(p, _)| p == path)
                .map(|(_, text)| text.as_str())
        };
        let id = get("Game/TitleId").and_then(|v| u32::from_str_radix(v, 16).ok());
        let storage_mb = get("Game/PersistentLocalStorage/SizeMB").and_then(|v| v.parse().ok());
        Title {
            id: id.unwrap_or(0),
            store_id: get("Game/StoreId").unwrap_or_default().to_owned(),
            storage: PathBuf::new(),
            storage_bytes: storage_mb.unwrap_or(0) << 20,
        }
    }

    /// Where game saves live: next to persistent local storage, under the
    /// data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }

    /// Path to PegasusVI's per-title `settings.ini`, located beside persistent storage and saves.
    pub fn settings_file(&self) -> std::path::PathBuf {
        let mut path = self.storage.clone();
        path.set_file_name("settings.ini");
        path
    }
}

/// Each element of an XML text as its path from the root (`Game/TitleId`)
/// and its trimmed text up to the first child, the predefined entities
/// decoded; comments, CDATA sections, declarations and attributes are
/// skipped.
fn elements(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut path: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open..];
        let end = if rest.starts_with("<!--") {
            rest.find("-->").map(|e| e + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|e| e + 3)
        } else {
            rest.find('>').map(|e| e + 1)
        };
        let Some(end) = end else { break };
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            if let Some(at) = path.iter().rposition(|n| *n == name.trim()) {
                path.truncate(at);
            }
            continue;
        }
        let closed = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        path.push(name);
        let body = rest[..rest.find('<').unwrap_or(rest.len())].trim();
        let body = [
            ("&lt;", "<"),
            ("&gt;", ">"),
            ("&quot;", "\""),
            ("&apos;", "'"),
            ("&amp;", "&"),
        ]
        .iter()
        .fold(body.to_owned(), |b, (entity, c)| b.replace(entity, c));
        out.push((path.join("/"), body));
        if closed {
            path.pop();
        }
    }
    out
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

pub fn set_title(title: Title) {
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

fn parse_ecoqos_allowed(raw: Option<&std::ffi::OsStr>) -> bool {
    let Some(val) = raw else {
        return false;
    };
    let s = val.to_string_lossy();
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

/// Gives the process the console's millisecond timers and disables Windows 11
/// EcoQoS execution-speed throttling by default (`PEGASUS_ECOQOS=1` opts back in).
///
/// The two `SetProcessInformation(ProcessPowerThrottling)` requests are issued
/// independently so an OS or Wine/Proton build that rejects one flag never
/// silently drops the high-resolution timer opt-out needed by the 5.3 ms audio
/// mixer. Process-wide, for the whole run.
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading as thr;
    let keep_timer = thr::PROCESS_POWER_THROTTLING_STATE {
        Version: thr::PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: thr::PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        StateMask: 0,
    };
    // SAFETY: plain process settings; `keep_timer` outlives the call.
    unsafe {
        thr::SetProcessInformation(
            thr::GetCurrentProcess(),
            thr::ProcessPowerThrottling,
            (&raw const keep_timer).cast(),
            size_of_val(&keep_timer) as u32,
        );
    }
    if !parse_ecoqos_allowed(pegasus_core::env::var_os("PEGASUS_ECOQOS").as_deref()) {
        let disable_ecoqos = thr::PROCESS_POWER_THROTTLING_STATE {
            Version: thr::PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: thr::PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        // SAFETY: independent call clearing EcoQoS execution throttling.
        unsafe {
            thr::SetProcessInformation(
                thr::GetCurrentProcess(),
                thr::ProcessPowerThrottling,
                (&raw const disable_ecoqos).cast(),
                size_of_val(&disable_ecoqos) as u32,
            );
        }
    }
    // SAFETY: process-wide 1 ms timer resolution for audio mixer pacing.
    unsafe {
        timeBeginPeriod(1);
    }
}

#[cfg(test)]
mod ecoqos_tests {
    use super::parse_ecoqos_allowed;
    use std::ffi::OsStr;

    #[test]
    fn ecoqos_disabled_by_default_and_opt_in_via_env() {
        assert!(!parse_ecoqos_allowed(None));
        for off in ["", "0", "off", "false", "no", "invalid"] {
            assert!(!parse_ecoqos_allowed(Some(OsStr::new(off))), "{off:?}");
        }
        for on in ["1", "on", "ON", "true", "TRUE", " yes "] {
            assert!(parse_ecoqos_allowed(Some(OsStr::new(on))), "{on:?}");
        }
    }
}
