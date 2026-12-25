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

/// Configures console-like 1 ms host timer resolution, opts out of Windows 11
/// EcoQoS execution-speed throttling by default (`PEGASUS_ECOQOS=1` re-enables EcoQoS),
/// anchors `title-main` via `pegasus_core::topology`, and applies the byte-verified
/// RAGE `sysDependencyScheduler` worker scaling unlock when `PEGASUS_RAGE_EXTRA_WORKERS`
/// is explicitly enabled.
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

    // Place `title-main` onto physical core 0 of the V-Cache / P-core cluster.
    let _ = apply_thread_topology(pegasus_core::topology::ThreadRole::TitleMain);

    // Optional byte-verified RAGE `sysDependencyScheduler` Pool 0/1 worker scaling
    // (`PEGASUS_RAGE_EXTRA_WORKERS=auto|N|P0:P1`; disabled by default to preserve stock 8/5).
    if let Some(base) = main_image() {
        let size = image_size(base);
        let plan = pegasus_core::topology::recommended_rage_worker_plan(8);
        if !plan.is_stock() {
            // SAFETY: `base..base+size` is the mapped main title PE image registered by the loader.
            let report = unsafe { apply_rage_worker_scaling(base, size, plan) };
            tracing::info!(?report, "runtime: RAGE worker scaling outcome");
        }
    }
}

/// Applies the clean-room CPU topology placement for `role` to the calling thread.
#[inline]
pub fn apply_thread_topology(
    role: pegasus_core::topology::ThreadRole,
) -> pegasus_core::topology::AppliedPlacement {
    crate::host::apply_thread_topology(role)
}

/// Steers a background host/HLE thread (DirectStorage decompression, PSO writer,
/// Sentinel I/O, DXCache trim) onto secondary CCDs / E-cores / low-contention cores.
#[inline]
pub fn apply_background_topology() -> pegasus_core::topology::AppliedPlacement {
    apply_thread_topology(pegasus_core::topology::ThreadRole::Background)
}

/// Byte-verified retail offsets & signatures for RAGE `sysDependencyScheduler`
/// Pool 0/1 dynamic worker scaling in `game_scarlett_master.exe` (Xbox Series X 1.0.2.1).
pub mod rage_worker_pools {
    /// RVA of `sysDependencyScheduler` pool spawner (`+0x1ad0d60`).
    pub const RVA_SPAWNER: usize = 0x1ad_0d60;
    /// Exact 15-byte prologue of `+0x1ad0d60`:
    /// `push r15..rbx; sub rsp, 0x40`.
    pub const SPAWNER_PROLOGUE: [u8; 15] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40,
    ];
    /// RVA of live worker-count read (`mov ebx, dword ptr [r8+0x4]`) inside `+0x1ad0d60`.
    pub const RVA_WORKER_COUNT_READ: usize = 0x1ad_0d92;
    pub const WORKER_COUNT_READ_BYTES: [u8; 4] = [0x41, 0x8b, 0x58, 0x04];
    /// RVA of pool-spawn thunk (`+0x582cab0`, 26 bytes ending in `jmp +0x1ad0d60`).
    pub const RVA_THUNK: usize = 0x582_cab0;
    pub const THUNK_BYTES: [u8; 26] = [
        0x89, 0xc8, 0x49, 0x89, 0xd0, 0x89, 0xca, 0x48, 0x8d, 0x0d, 0x42, 0x32, 0x99, 0x01, 0x48,
        0xc1, 0xe0, 0x06, 0x48, 0x01, 0xc1, 0xe9, 0x96, 0x42, 0x2a, 0xfc,
    ];
    /// RVA of `.rdata` Pool 0..3 descriptor table (`4 * 0x18 = 96` bytes: Pool 0, 1, 3, 2).
    pub const RVA_POOL_DESCRIPTORS: usize = 0x618_8d28;
    /// Expected retail `.rdata` descriptor table (96 bytes):
    /// - Pool 0 (`+0x6188d28`): `queue_blocks=6, workers=8, prio=2, cpu_ids=NULL`
    /// - Pool 1 (`+0x6188d40`): `queue_blocks=6, workers=5, prio=2, cpu_ids=NULL`
    /// - Pool 3 (`+0x6188d58`): `queue_blocks=6, workers=1, prio=15, cpu_ids=NULL`
    /// - Pool 2 (`+0x6188d70`): `queue_blocks=0, workers=1, prio=-2, cpu_ids=NULL`
    pub const EXPECTED_DESC_BLOCK: [u8; 96] = [
        // Pool 0 (+0x6188d28)
        0x06, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Pool 1 (+0x6188d40)
        0x06, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Pool 3 (+0x6188d58)
        0x06, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // Pool 2 (+0x6188d70)
        0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xfe, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    /// Byte offsets inside `EXPECTED_DESC_BLOCK` for Pool 0 and Pool 1 `workers: u32`.
    pub const POOL0_WORKERS_OFFSET: usize = 0x04;
    pub const POOL1_WORKERS_OFFSET: usize = 0x1c;
    /// Byte offsets of `cpu_ids_ptr: u64` inside each 24-byte descriptor (`NULL` required).
    pub const CPU_IDS_OFFSETS: [usize; 4] = [0x10, 0x28, 0x40, 0x58];
}

/// Outcome of attempting to apply RAGE `sysDependencyScheduler` Pool 0/1 scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RageWorkerPatchReport {
    /// Plan matches stock `(8, 5)`; no image bytes touched.
    StockUnchanged,
    /// Image too small to contain target RVAs.
    ImageTooSmall,
    /// One or more retail code/descriptor signatures did not match; 0 bytes modified.
    FingerprintMismatch(&'static str),
    /// Non-null per-worker affinity pointer detected; refused to prevent OOB read.
    AffinityArrayPresent,
    /// `VirtualProtect` failed on `.rdata`; 0 bytes modified.
    ProtectFailed,
    /// Pool 0 and Pool 1 worker counts patched cleanly in `.rdata`.
    Patched {
        old_pool0: u32,
        old_pool1: u32,
        new_pool0: u32,
        new_pool1: u32,
    },
}

/// Verifies all 4 RAGE worker-pool retail byte fingerprints against `image` without mutating memory.
pub fn verify_rage_worker_fingerprint(image: &[u8]) -> Result<(), RageWorkerPatchReport> {
    use rage_worker_pools as rwp;
    let needed = rwp::RVA_POOL_DESCRIPTORS + rwp::EXPECTED_DESC_BLOCK.len();
    if image.len() < needed {
        return Err(RageWorkerPatchReport::ImageTooSmall);
    }
    if image[rwp::RVA_SPAWNER..rwp::RVA_SPAWNER + rwp::SPAWNER_PROLOGUE.len()]
        != rwp::SPAWNER_PROLOGUE
    {
        return Err(RageWorkerPatchReport::FingerprintMismatch(
            "spawner_prologue",
        ));
    }
    if image[rwp::RVA_WORKER_COUNT_READ
        ..rwp::RVA_WORKER_COUNT_READ + rwp::WORKER_COUNT_READ_BYTES.len()]
        != rwp::WORKER_COUNT_READ_BYTES
    {
        return Err(RageWorkerPatchReport::FingerprintMismatch(
            "worker_count_read",
        ));
    }
    if image[rwp::RVA_THUNK..rwp::RVA_THUNK + rwp::THUNK_BYTES.len()] != rwp::THUNK_BYTES {
        return Err(RageWorkerPatchReport::FingerprintMismatch("pool_thunk"));
    }
    let desc = &image
        [rwp::RVA_POOL_DESCRIPTORS..rwp::RVA_POOL_DESCRIPTORS + rwp::EXPECTED_DESC_BLOCK.len()];
    for &off in &rwp::CPU_IDS_OFFSETS {
        let ptr = u64::from_le_bytes(desc[off..off + 8].try_into().unwrap());
        if ptr != 0 {
            return Err(RageWorkerPatchReport::AffinityArrayPresent);
        }
    }
    if desc != rwp::EXPECTED_DESC_BLOCK {
        return Err(RageWorkerPatchReport::FingerprintMismatch(
            "pool_descriptors",
        ));
    }
    Ok(())
}

/// Patches a mutable byte buffer representing a mapped PE image after strict fingerprint checks.
/// Pure safe helper used by unit tests and offline verification.
pub fn patch_rage_worker_buffer(
    image: &mut [u8],
    plan: pegasus_core::topology::RageWorkerPlan,
) -> RageWorkerPatchReport {
    use rage_worker_pools as rwp;
    if plan.is_stock() {
        return RageWorkerPatchReport::StockUnchanged;
    }
    if let Err(err) = verify_rage_worker_fingerprint(image) {
        return err;
    }
    let p0_off = rwp::RVA_POOL_DESCRIPTORS + rwp::POOL0_WORKERS_OFFSET;
    let p1_off = rwp::RVA_POOL_DESCRIPTORS + rwp::POOL1_WORKERS_OFFSET;
    let old_pool0 = u32::from_le_bytes(image[p0_off..p0_off + 4].try_into().unwrap());
    let old_pool1 = u32::from_le_bytes(image[p1_off..p1_off + 4].try_into().unwrap());
    let new_pool0 = plan.pool0.clamp(
        pegasus_core::topology::MIN_RAGE_POOL_WORKERS,
        pegasus_core::topology::MAX_RAGE_POOL_WORKERS,
    );
    let new_pool1 = plan.pool1.clamp(
        pegasus_core::topology::MIN_RAGE_POOL_WORKERS,
        pegasus_core::topology::MAX_RAGE_POOL_WORKERS,
    );
    image[p0_off..p0_off + 4].copy_from_slice(&new_pool0.to_le_bytes());
    image[p1_off..p1_off + 4].copy_from_slice(&new_pool1.to_le_bytes());
    RageWorkerPatchReport::Patched {
        old_pool0,
        old_pool1,
        new_pool0,
        new_pool1,
    }
}

/// Applies RAGE `sysDependencyScheduler` Pool 0/1 worker scaling in-place to the mapped
/// title PE image after strict byte-fingerprint verification and scoped `VirtualProtect`.
///
/// # Safety
/// `image_base..image_base + image_size` must be the readable mapped title PE image, called
/// strictly before the title executes `+0x221edc0` (pool boot init).
pub unsafe fn apply_rage_worker_scaling(
    image_base: usize,
    image_size: usize,
    plan: pegasus_core::topology::RageWorkerPlan,
) -> RageWorkerPatchReport {
    use rage_worker_pools as rwp;
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    if plan.is_stock() {
        return RageWorkerPatchReport::StockUnchanged;
    }
    let needed = rwp::RVA_POOL_DESCRIPTORS + rwp::EXPECTED_DESC_BLOCK.len();
    if image_base == 0 || image_size < needed {
        return RageWorkerPatchReport::ImageTooSmall;
    }
    // SAFETY: Caller guarantees `image_base..image_base+image_size` is readable mapped PE memory.
    let img_ro = unsafe { std::slice::from_raw_parts(image_base as *const u8, image_size) };
    if let Err(err) = verify_rage_worker_fingerprint(img_ro) {
        return err;
    }
    let desc_addr = (image_base + rwp::RVA_POOL_DESCRIPTORS) as *mut core::ffi::c_void;
    let desc_len = rwp::EXPECTED_DESC_BLOCK.len();
    let mut old_protect: u32 = 0;
    // SAFETY: temporarily unprotects the 96-byte `.rdata` descriptor block to patch two u32s.
    let ok = unsafe { VirtualProtect(desc_addr, desc_len, PAGE_READWRITE, &mut old_protect) };
    if ok == 0 {
        return RageWorkerPatchReport::ProtectFailed;
    }
    let new_pool0 = plan.pool0.clamp(
        pegasus_core::topology::MIN_RAGE_POOL_WORKERS,
        pegasus_core::topology::MAX_RAGE_POOL_WORKERS,
    );
    let new_pool1 = plan.pool1.clamp(
        pegasus_core::topology::MIN_RAGE_POOL_WORKERS,
        pegasus_core::topology::MAX_RAGE_POOL_WORKERS,
    );
    let p0_ptr = (image_base + rwp::RVA_POOL_DESCRIPTORS + rwp::POOL0_WORKERS_OFFSET) as *mut u32;
    let p1_ptr = (image_base + rwp::RVA_POOL_DESCRIPTORS + rwp::POOL1_WORKERS_OFFSET) as *mut u32;
    // SAFETY: inside the writable `VirtualProtect` range covering `EXPECTED_DESC_BLOCK`.
    let (old_pool0, old_pool1) = unsafe {
        let o0 = p0_ptr.read_unaligned();
        let o1 = p1_ptr.read_unaligned();
        p0_ptr.write_unaligned(new_pool0);
        p1_ptr.write_unaligned(new_pool1);
        (o0, o1)
    };
    let mut restored: u32 = 0;
    // SAFETY: restores original `.rdata` page protection immediately after the 8-byte write.
    unsafe {
        VirtualProtect(desc_addr, desc_len, old_protect, &mut restored);
    }
    RageWorkerPatchReport::Patched {
        old_pool0,
        old_pool1,
        new_pool0,
        new_pool1,
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::{
        RageWorkerPatchReport, Title, ecoqos_opt_in, forget_image, image_named, image_path,
        patch_rage_worker_buffer, rage_worker_pools as rwp, set_image_path,
    };
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    #[test]
    fn rage_worker_patch_verifies_fingerprints_and_scales_pools_safely() {
        let img_len = rwp::RVA_POOL_DESCRIPTORS + rwp::EXPECTED_DESC_BLOCK.len() + 64;
        let mut img = vec![0u8; img_len];
        img[rwp::RVA_SPAWNER..rwp::RVA_SPAWNER + rwp::SPAWNER_PROLOGUE.len()]
            .copy_from_slice(&rwp::SPAWNER_PROLOGUE);
        img[rwp::RVA_WORKER_COUNT_READ
            ..rwp::RVA_WORKER_COUNT_READ + rwp::WORKER_COUNT_READ_BYTES.len()]
            .copy_from_slice(&rwp::WORKER_COUNT_READ_BYTES);
        img[rwp::RVA_THUNK..rwp::RVA_THUNK + rwp::THUNK_BYTES.len()]
            .copy_from_slice(&rwp::THUNK_BYTES);
        img[rwp::RVA_POOL_DESCRIPTORS..rwp::RVA_POOL_DESCRIPTORS + rwp::EXPECTED_DESC_BLOCK.len()]
            .copy_from_slice(&rwp::EXPECTED_DESC_BLOCK);

        // Non-null cpu_ids_ptr MUST abort cleanly with 0 bytes patched.
        let mut bad_aff = img.clone();
        bad_aff[rwp::RVA_POOL_DESCRIPTORS + 0x10] = 0x10;
        let plan_7800 = pegasus_core::topology::compute_rage_worker_plan(
            &pegasus_core::topology::CpuTopology::fallback(16),
            8,
            pegasus_core::topology::RageWorkerOverride::Auto,
        );
        assert_eq!(
            patch_rage_worker_buffer(&mut bad_aff, plan_7800),
            RageWorkerPatchReport::AffinityArrayPresent
        );

        // Corrupted prologue MUST abort cleanly.
        let mut bad_code = img.clone();
        bad_code[rwp::RVA_SPAWNER] ^= 0xff;
        assert_eq!(
            patch_rage_worker_buffer(&mut bad_code, plan_7800),
            RageWorkerPatchReport::FingerprintMismatch("spawner_prologue")
        );

        // Valid retail bytes patch ONLY Pool 0 (8->4) and Pool 1 (5->2), preserving Pools 2/3 & priorities!
        assert_eq!(
            patch_rage_worker_buffer(&mut img, plan_7800),
            RageWorkerPatchReport::Patched {
                old_pool0: 8,
                old_pool1: 5,
                new_pool0: 4,
                new_pool1: 2,
            }
        );
        let p0 = u32::from_le_bytes(
            img[rwp::RVA_POOL_DESCRIPTORS + 0x04..rwp::RVA_POOL_DESCRIPTORS + 0x08]
                .try_into()
                .unwrap(),
        );
        let p1 = u32::from_le_bytes(
            img[rwp::RVA_POOL_DESCRIPTORS + 0x1c..rwp::RVA_POOL_DESCRIPTORS + 0x20]
                .try_into()
                .unwrap(),
        );
        let p3 = u32::from_le_bytes(
            img[rwp::RVA_POOL_DESCRIPTORS + 0x34..rwp::RVA_POOL_DESCRIPTORS + 0x38]
                .try_into()
                .unwrap(),
        );
        let p2 = u32::from_le_bytes(
            img[rwp::RVA_POOL_DESCRIPTORS + 0x4c..rwp::RVA_POOL_DESCRIPTORS + 0x50]
                .try_into()
                .unwrap(),
        );
        assert_eq!((p0, p1, p2, p3), (4, 2, 1, 1));
    }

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
