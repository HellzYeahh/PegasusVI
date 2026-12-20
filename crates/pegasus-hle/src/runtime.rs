//! Process-wide runtime context shared across HLE modules.
//!
//! Tracks mapped title PE images and original paths, dynamic title-DLL loading,
//! parsed `MicrosoftGame.config` metadata, and console millisecond timer / EcoQoS
//! host configuration.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

/// Base address of the mapped title executable (`GetModuleHandle(NULL)` target).
static PRIMARY_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records the mapped base address of the title's main executable.
pub fn set_main_image(base: usize) {
    PRIMARY_IMAGE_BASE.store(base, Ordering::Release);
}

/// Returns the mapped base address of the title's main executable, if registered.
pub fn main_image() -> Option<usize> {
    let base = PRIMARY_IMAGE_BASE.load(Ordering::Acquire);
    (base != 0).then_some(base)
}

/// Reads `OptionalHeader.SizeOfImage` from a mapped PE64 image header at `image_base`.
pub(crate) fn image_size(image_base: usize) -> usize {
    const DOS_E_LFANEW_OFFSET: usize = 0x3C;
    const PE64_SIZE_OF_IMAGE_OFFSET: usize = 0x50;
    // SAFETY: Caller provides the base of a resident PE64 image mapped in this process.
    unsafe {
        let pe_off =
            (image_base.wrapping_add(DOS_E_LFANEW_OFFSET) as *const u32).read_unaligned() as usize;
        let nt_headers = image_base.wrapping_add(pe_off);
        (nt_headers.wrapping_add(PE64_SIZE_OF_IMAGE_OFFSET) as *const u32).read_unaligned() as usize
    }
}

struct MappedImageRecord {
    base: usize,
    disk_path: PathBuf,
}

static MAPPED_IMAGES: RwLock<Vec<MappedImageRecord>> = RwLock::new(Vec::new());

/// Registers the original on-disk file path for a mapped title PE image so
/// `GetModuleFileName` reports the title package path rather than any cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let resolved = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut records = MAPPED_IMAGES.write().unwrap_or_else(|p| p.into_inner());
    if let Some(existing) = records.iter_mut().find(|rec| rec.base == base) {
        existing.disk_path = resolved;
    } else {
        records.push(MappedImageRecord {
            base,
            disk_path: resolved,
        });
    }
}

/// Removes a previously registered title PE image upon unmapping.
pub fn forget_image(base: usize) {
    let mut records = MAPPED_IMAGES.write().unwrap_or_else(|p| p.into_inner());
    records.retain(|rec| rec.base != base);
}

/// Returns the original disk path recorded for the title image mapped at `base`.
pub fn image_path(base: usize) -> Option<PathBuf> {
    let records = MAPPED_IMAGES.read().unwrap_or_else(|p| p.into_inner());
    records
        .iter()
        .find(|rec| rec.base == base)
        .map(|rec| rec.disk_path.clone())
}

/// Finds a mapped title image base address by case-insensitive file basename.
pub fn image_named(file_name: &str) -> Option<usize> {
    let records = MAPPED_IMAGES.read().unwrap_or_else(|p| p.into_inner());
    records
        .iter()
        .find(|rec| {
            rec.disk_path
                .file_name()
                .is_some_and(|leaf| leaf.eq_ignore_ascii_case(file_name))
        })
        .map(|rec| rec.base)
}

/// Callback that dynamically maps a companion DLL from the title package.
///
/// Returns `Ok(Some(base))` when mapped, `Ok(None)` when the requested file is not
/// a title DLL, or `Err(reason)` if mapping failed.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static DLL_LOADER_HOOK: OnceLock<TitleDllLoader> = OnceLock::new();

/// Installs the one-shot callback used by `LoadLibrary` shims to map title DLLs.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = DLL_LOADER_HOOK.set(loader);
}

/// Attempts to map `file` as a title-packaged DLL via the registered loader hook.
pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    match DLL_LOADER_HOOK.get() {
        Some(loader) => loader(file),
        None => Ok(None),
    }
}

/// Metadata extracted from the title's `MicrosoftGame.config` manifest plus host storage paths.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Title {
    /// Host folder backing persistent local storage (`saves` and `settings.ini` sit beside it).
    pub storage: PathBuf,
    pub storage_bytes: u64,
    pub id: u32,
    /// Store product identifier (empty when absent from the manifest).
    pub store_id: String,
}

impl Title {
    /// Parses TitleId (hex), StoreId, and PersistentLocalStorage SizeMB from manifest XML.
    pub fn from_manifest(manifest_xml: &str) -> Self {
        let fields = parse_manifest_fields(manifest_xml);
        let lookup = |key: &str| -> Option<&str> {
            fields
                .iter()
                .find(|(path, _)| path == key)
                .map(|(_, val)| val.as_str())
        };
        let id = lookup("Game/TitleId")
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .unwrap_or(0);
        let store_id = lookup("Game/StoreId").unwrap_or_default().to_owned();
        let storage_mb = lookup("Game/PersistentLocalStorage/SizeMB")
            .and_then(|mb| mb.parse::<u64>().ok())
            .unwrap_or(0);
        Self {
            id,
            store_id,
            storage: PathBuf::new(),
            storage_bytes: storage_mb.saturating_mul(1 << 20),
        }
    }

    /// Returns the persistent saves directory positioned beside persistent local storage.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }

    /// Returns the per-title `settings.ini` file path beside persistent local storage.
    pub fn settings_file(&self) -> PathBuf {
        self.storage.with_file_name("settings.ini")
    }
}

/// Decodes standard XML entities (`&lt;`, `&gt;`, `&quot;`, `&apos;`, `&amp;`) in a single pass.
fn unescape_xml_entities(input: &str) -> String {
    let mut decoded = String::with_capacity(input.len());
    let mut cursor = input;
    while let Some(amp_pos) = cursor.find('&') {
        decoded.push_str(&cursor[..amp_pos]);
        let tail = &cursor[amp_pos..];
        let matched = [
            ("&lt;", '<'),
            ("&gt;", '>'),
            ("&quot;", '"'),
            ("&apos;", '\''),
            ("&amp;", '&'),
        ]
        .into_iter()
        .find_map(|(entity, ch)| tail.strip_prefix(entity).map(|after| (ch, after)));
        if let Some((ch, after)) = matched {
            decoded.push(ch);
            cursor = after;
        } else {
            decoded.push('&');
            cursor = &tail[1..];
        }
    }
    decoded.push_str(cursor);
    decoded
}

/// Lightweight forward XML element scanner producing `(slash_path, trimmed_text)` pairs.
///
/// Ignores comments, CDATA blocks, processing instructions, declarations, and attributes.
fn parse_manifest_fields(xml: &str) -> Vec<(String, String)> {
    let mut collected = Vec::new();
    let mut stack: Vec<&str> = Vec::new();
    let mut pos = 0usize;
    let bytes = xml.as_bytes();

    while pos < bytes.len() {
        let Some(rel_lt) = xml[pos..].find('<') else {
            break;
        };
        pos += rel_lt;
        let slice = &xml[pos..];

        if slice.starts_with("<!--") {
            let Some(end) = slice.find("-->") else { break };
            pos += end + 3;
            continue;
        }
        if slice.starts_with("<![CDATA[") {
            let Some(end) = slice.find("]]>") else { break };
            pos += end + 3;
            continue;
        }

        let Some(rel_gt) = slice.find('>') else { break };
        let inner = &slice[1..rel_gt];
        pos += rel_gt + 1;

        if inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        if let Some(closing) = inner.strip_prefix('/') {
            let target = closing.trim();
            if let Some(depth) = stack.iter().rposition(|&tag| tag == target) {
                stack.truncate(depth);
            }
            continue;
        }

        let self_closing = inner.ends_with('/');
        let tag_name = inner
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        stack.push(tag_name);

        let text_end = xml[pos..].find('<').map_or(xml.len(), |n| pos + n);
        let raw_text = xml[pos..text_end].trim();
        collected.push((stack.join("/"), unescape_xml_entities(raw_text)));

        if self_closing {
            stack.pop();
        }
    }
    collected
}

static ACTIVE_TITLE: Mutex<Option<Title>> = Mutex::new(None);

/// Stores the active title metadata for process-wide HLE queries.
pub fn set_title(meta: Title) {
    let mut guard = ACTIVE_TITLE.lock().unwrap_or_else(|p| p.into_inner());
    *guard = Some(meta);
}

/// Returns a clone of the active title metadata, or defaults if not yet initialized.
pub fn title() -> Title {
    ACTIVE_TITLE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .unwrap_or_default()
}

fn ecoqos_opt_in(raw: Option<&OsStr>) -> bool {
    let Some(val) = raw else {
        return false;
    };
    let text = val.to_string_lossy();
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes"
    )
}

/// Configures console-like 1 ms host timer resolution and opts out of Windows 11
/// EcoQoS execution-speed throttling by default (`PEGASUS_ECOQOS=1` re-enables EcoQoS).
///
/// Both `ProcessPowerThrottling` flags are submitted in separate calls so OS builds
/// or Wine/Proton layers rejecting one mask cannot invalidate the timer opt-out
/// required by the 5.3 ms audio mixer.
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        PROCESS_POWER_THROTTLING_STATE, ProcessPowerThrottling, SetProcessInformation,
    };

    let apply_power_flag = |control_mask: u32| {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: control_mask,
            StateMask: 0,
        };
        let state_bytes = size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32;
        // SAFETY: `state` is stack-allocated and lives for the full `SetProcessInformation` call.
        let current_proc = unsafe { GetCurrentProcess() };
        unsafe {
            SetProcessInformation(
                current_proc,
                ProcessPowerThrottling,
                (&raw const state).cast(),
                state_bytes,
            );
        }
    };

    apply_power_flag(PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION);
    if !ecoqos_opt_in(pegasus_core::env::var_os("PEGASUS_ECOQOS").as_deref()) {
        apply_power_flag(PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
    }

    // SAFETY: Process-wide 1 ms multimedia timer granularity for console audio pacing.
    unsafe {
        timeBeginPeriod(1);
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::{Title, ecoqos_opt_in, forget_image, image_named, image_path, set_image_path};
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    #[test]
    fn ecoqos_disabled_by_default_and_opt_in_via_env() {
        assert!(!ecoqos_opt_in(None));
        for disabled in ["", "0", "off", "false", "no", "invalid"] {
            assert!(!ecoqos_opt_in(Some(OsStr::new(disabled))), "{disabled:?}");
        }
        for enabled in ["1", "on", "ON", "true", "TRUE", " yes "] {
            assert!(ecoqos_opt_in(Some(OsStr::new(enabled))), "{enabled:?}");
        }
    }

    #[test]
    fn manifest_parser_extracts_title_id_store_id_and_storage_quota() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?>
        <Game configVersion="1">
          <!-- comment with <TitleId>DEADBEEF</TitleId> -->
          <Identity Name="Test" />
          <TitleId>1A2B3C4D</TitleId>
          <StoreId>9NBLGGH4&amp;amp;X</StoreId>
          <PersistentLocalStorage>
            <SizeMB>256</SizeMB>
          </PersistentLocalStorage>
        </Game>"#;
        let parsed = Title::from_manifest(xml);
        assert_eq!(parsed.id, 0x1A2B_3C4D);
        assert_eq!(parsed.store_id, "9NBLGGH4&amp;X");
        assert_eq!(parsed.storage_bytes, 256 << 20);

        let with_dir = Title {
            storage: PathBuf::from(r"C:\Data\pls"),
            ..parsed
        };
        assert_eq!(with_dir.saves(), PathBuf::from(r"C:\Data\saves"));
        assert_eq!(
            with_dir.settings_file(),
            PathBuf::from(r"C:\Data\settings.ini")
        );
    }

    #[test]
    fn mapped_image_table_registers_queries_and_forgets() {
        const FAKE_BASE: usize = 0x7FFF_0012_0000;
        set_image_path(FAKE_BASE, Path::new(r"C:\Temp\PegasusProbe.dll"));
        assert!(
            image_path(FAKE_BASE)
                .expect("registered base")
                .ends_with("PegasusProbe.dll")
        );
        assert_eq!(image_named("pegasusprobe.dll"), Some(FAKE_BASE));
        forget_image(FAKE_BASE);
        assert_eq!(image_path(FAKE_BASE), None);
        assert_eq!(image_named("pegasusprobe.dll"), None);
    }
}
