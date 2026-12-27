//! Windows module mapping, import table binding, companion DLL loading,
//! and runtime slot validation for prepared Xbox Series PE32+ images.

use std::{
    collections::HashSet,
    ffi::{CString, c_void},
    os::windows::ffi::OsStrExt,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, bail};
use pegasus_pe::{ImageInfo, ImportSymbol};
use windows_sys::Win32::{
    Foundation as win_base,
    System::{LibraryLoader as win_lib, Memory as win_mem},
};

use crate::thunks::{ImportStubArena, MissingExportRecord, UnimplementedPolicy};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
    prepare,
};

const EXEC_SECTION_FLAG: u32 = 0x2000_0000;
const MIN_MAIN_STACK_BYTES: usize = 1 << 20;

type TlsCallbackFn = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
type DllMainFn = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
type ExeEntryFn = unsafe extern "system" fn(*mut c_void) -> u32;

/// Handle to a title PE32+ image mapped into the host process address space.
///
/// Cloning shares the same underlying `HMODULE` without incrementing the OS
/// module reference count; only one handle should call [`Self::unload`].
#[derive(Clone, Debug)]
pub struct LoadedImage {
    info: ImageInfo,
    cached_path: PathBuf,
    module: win_base::HMODULE,
}

/// One import entry that no resolver satisfied during [`LoadedImage::bind_imports`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MissingImport {
    pub symbol: String,
    pub dll: String,
}

// SAFETY: `HMODULE` is an immutable process-wide base address handle safe to share across threads.
unsafe impl Send for LoadedImage {}

/// Summary statistics returned by [`LoadedImage::bind_imports`].
#[derive(Clone, Debug, Default)]
pub struct BindReport {
    pub missing: Vec<MissingImport>,
    pub title: usize,
    pub host: usize,
    pub hle: usize,
}

/// Summary statistics returned by [`LoadedImage::rebind_native_iat`].
#[derive(Clone, Debug, Default)]
pub struct NativeIatReport {
    pub os_xbox: usize,
    pub os_win32: usize,
    pub hle_rebound: usize,
    pub companion_bound: usize,
    pub missing: Vec<MissingImport>,
}

impl BindReport {
    fn tally_resolved(&mut self, origin: Provenance) {
        match origin {
            Provenance::Title => self.title += 1,
            Provenance::Host => self.host += 1,
            Provenance::Hle => self.hle += 1,
        }
    }
}

// SAFETY: `LoadedImage` contains no unsynchronized interior mutability.
unsafe impl Sync for LoadedImage {}

/// Validation or memory-protection failure while inspecting or patching a mapped image RVA.
#[derive(thiserror::Error, Debug)]
pub enum SlotError {
    #[error("VirtualProtect failed for RVA {rva:#x}: {error}")]
    Unwritable { rva: u32, error: std::io::Error },
    #[error("RVA {rva:#x} does not reside within an executable code section")]
    NotCode { rva: u32 },
    #[error("RVA {rva:#x} does not reside within a non-executable data section")]
    NotData { rva: u32 },
    #[error("data pointer at RVA {rva:#x} lacks 8-byte alignment")]
    Misaligned { rva: u32 },
    #[error("RVA {rva:#x} lies outside the mapped image bounds")]
    OutsideImage { rva: u32 },
}

/// Writes `prepared` into the cache directory `dir` if needed and maps it into
/// the current process via `LoadLibraryExW`.
///
/// `dir` stores derived game artifacts and must live outside the source repository.
pub fn load(prepared: &PreparedImage, dir: &Path) -> Result<LoadedImage> {
    pegasus_core::ensure_outside_repo(dir)?;
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating image cache directory {}", dir.display()))?;

    let cached_path = dir.join(prepared.file_name());
    sync_cached_binary(&cached_path, &prepared.bytes)?;

    let wide_path: Vec<u16> = cached_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: `wide_path` is NUL-terminated; prepared images have no active imports,
    // TLS callbacks, or entry points so mapping runs zero title instructions.
    let module = unsafe { win_lib::LoadLibraryExW(wide_path.as_ptr(), std::ptr::null_mut(), 0) };
    if module.is_null() {
        let os_err = std::io::Error::last_os_error();
        let hint = if prepared.info.has_relocations {
            ""
        } else {
            " (image lacks base relocations; preferred load address may already be occupied)"
        };
        bail!(
            "LoadLibraryExW({}) failed: {os_err}{hint}",
            cached_path.display()
        );
    }

    let loaded = LoadedImage {
        info: prepared.info.clone(),
        cached_path,
        module,
    };

    // Only main executables hardcode TLS slot 0; DLLs index via `_tls_index`.
    if !loaded.info.is_dll() {
        // SAFETY: freshly mapped image with zero executing title threads.
        unsafe { crate::tls::redirect(loaded.base(), &loaded.info) }?;
    }

    // Statically rewrite AMD-only `clzero` sites on CPUs lacking CLZERO before launch.
    // SAFETY: freshly mapped image with zero executing title threads.
    let _ = unsafe { crate::clzero_patch::patch_image_if_needed(loaded.base(), &loaded.info) };

    tracing::debug!(
        base = format_args!("{:#x}", loaded.base()),
        preferred = format_args!("{:#x}", loaded.info.image_base),
        path = %loaded.cached_path.display(),
        "mapped prepared PE image"
    );
    crate::threads::mapped(&loaded);
    Ok(loaded)
}

/// Persists `payload` at `dest` only when absent or changed, avoiding unnecessary
/// writes to already-mapped cached DLL files.
fn sync_cached_binary(dest: &Path, payload: &[u8]) -> Result<()> {
    let matches_existing = std::fs::metadata(dest)
        .ok()
        .is_some_and(|meta| meta.len() == payload.len() as u64)
        && std::fs::read(dest).is_ok_and(|disk| disk == payload);
    if matches_existing {
        return Ok(());
    }
    let staged = dest.with_extension("tmp");
    std::fs::write(&staged, payload)
        .with_context(|| format!("writing staged image {}", staged.display()))?;
    std::fs::rename(&staged, dest)
        .with_context(|| format!("committing cached image {}", dest.display()))?;
    Ok(())
}

/// Recursively maps title-shipped DLLs imported by `root_info` from `game_root`,
/// returning them in dependency-first initialization order without binding imports.
pub fn load_title_dlls(
    root_info: &ImageInfo,
    game_root: &Path,
    staging_dir: &Path,
    accept_dll: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut walker = TitleDllWalker::new(game_root, staging_dir, accept_dll);
    walker.visit_image_dependencies(root_info)?;
    Ok(walker.into_ordered())
}

struct TitleDllWalker<'a> {
    title_dir: &'a Path,
    cache_dir: &'a Path,
    wanted: &'a dyn Fn(&str) -> bool,
    visited: HashSet<String>,
    ordered: Vec<(String, LoadedImage)>,
}

impl<'a> TitleDllWalker<'a> {
    fn new(title_dir: &'a Path, cache_dir: &'a Path, wanted: &'a dyn Fn(&str) -> bool) -> Self {
        Self {
            title_dir,
            cache_dir,
            wanted,
            visited: HashSet::new(),
            ordered: Vec::new(),
        }
    }

    fn visit_image_dependencies(&mut self, info: &ImageInfo) -> Result<()> {
        for dep in info.imports.iter().chain(&info.delay_imports) {
            self.visit_named_dll(&dep.dll)?;
        }
        Ok(())
    }

    fn visit_named_dll(&mut self, raw_name: &str) -> Result<()> {
        let canonical = raw_name.to_ascii_lowercase();
        if !self.visited.insert(canonical.clone()) || !(self.wanted)(&canonical) {
            return Ok(());
        }
        let source_path = self.title_dir.join(&canonical);
        if !source_path.is_file() {
            return Ok(());
        }
        let raw_bytes = std::fs::read(&source_path)
            .with_context(|| format!("reading title DLL {}", source_path.display()))?;
        let prepared = prepare(&raw_bytes)
            .with_context(|| format!("preparing title DLL {}", source_path.display()))?;
        let mapped = load(&prepared, self.cache_dir)
            .with_context(|| format!("mapping title DLL {}", source_path.display()))?;

        // Post-order DFS guarantees transitive dependencies appear ahead of dependents.
        self.visit_image_dependencies(&mapped.info)?;
        self.ordered.push((canonical, mapped));
        Ok(())
    }

    fn into_ordered(self) -> Vec<(String, LoadedImage)> {
        self.ordered
    }
}

/// Maps companion DLL `dll_name` from `game_root` along with any transitive title DLL
/// dependencies it requires (dependencies first, `dll_name` last).
pub fn load_title_dll(
    dll_name: &str,
    game_root: &Path,
    staging_dir: &Path,
    accept_dll: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut walker = TitleDllWalker::new(game_root, staging_dir, accept_dll);
    walker.visit_named_dll(dll_name)?;
    Ok(walker.into_ordered())
}

/// Composite [`ImportResolver`] that queries `inner` first and falls back to
/// exports of mapped companion title DLLs.
pub struct WithTitleDlls<'a> {
    pub dlls: &'a [(String, LoadedImage)],
    pub inner: &'a dyn ImportResolver,
}

impl WithTitleDlls<'_> {
    fn lookup_companion_export(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        self.dlls
            .iter()
            .find(|(module_name, _)| module_name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
    }
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match self.inner.resolve(dll, symbol) {
            Resolution::Missing => {
                self.lookup_companion_export(dll, symbol)
                    .map_or(Resolution::Missing, |address| Resolution::Found {
                        address,
                        provenance: Provenance::Title,
                    })
            }
            resolved => resolved,
        }
    }
}

/// RAII wrapper granting temporary `PAGE_READWRITE` access to a mapped address span.
struct WritableWindow {
    addr: *const c_void,
    len: usize,
    prior_prot: u32,
}

impl WritableWindow {
    /// # Safety
    /// `[addr, addr + len)` must belong to committed virtual memory in the current process.
    unsafe fn acquire(addr: *const c_void, len: usize) -> std::io::Result<Self> {
        let mut prior_prot = 0u32;
        // SAFETY: forwarded from caller.
        let ok =
            unsafe { win_mem::VirtualProtect(addr, len, win_mem::PAGE_READWRITE, &mut prior_prot) };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            addr,
            len,
            prior_prot,
        })
    }
}

impl Drop for WritableWindow {
    fn drop(&mut self) {
        let mut discard = 0u32;
        // SAFETY: restores the exact memory protection changed in `acquire`.
        unsafe {
            win_mem::VirtualProtect(self.addr, self.len, self.prior_prot, &mut discard);
        }
    }
}

/// Classifies RVAs against an image's section table to enforce data vs code contracts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SectionKind {
    Code,
    Data,
}

fn classify_rva_span(info: &ImageInfo, rva: u32, width: u32) -> Option<SectionKind> {
    let span_end = rva.checked_add(width)?;
    for sec in &info.sections {
        let Some(sec_end) = sec.rva.checked_add(sec.virtual_size) else {
            continue;
        };
        if rva >= sec.rva && span_end <= sec_end {
            let kind = if (sec.characteristics & EXEC_SECTION_FLAG) != 0 {
                SectionKind::Code
            } else {
                SectionKind::Data
            };
            return Some(kind);
        }
    }
    None
}

fn validate_data_word_rva(info: &ImageInfo, rva: u32) -> Result<(), SlotError> {
    const WORD_BYTES: u32 = size_of::<usize>() as u32;
    let within_image = rva
        .checked_add(WORD_BYTES)
        .is_some_and(|end| end <= info.size_of_image);
    if !within_image {
        return Err(SlotError::OutsideImage { rva });
    }
    if !rva.is_multiple_of(WORD_BYTES) {
        return Err(SlotError::Misaligned { rva });
    }
    match classify_rva_span(info, rva, WORD_BYTES) {
        Some(SectionKind::Data) => Ok(()),
        _ => Err(SlotError::NotData { rva }),
    }
}

fn validate_code_rva(info: &ImageInfo, rva: u32) -> Result<(), SlotError> {
    if rva >= info.size_of_image {
        return Err(SlotError::OutsideImage { rva });
    }
    match classify_rva_span(info, rva, 1) {
        Some(SectionKind::Code) => Ok(()),
        _ => Err(SlotError::NotCode { rva }),
    }
}

impl LoadedImage {
    /// Wraps an already OS-mapped primary native PE executable (`game_scarlett_native_*.exe`)
    /// without calling `LoadLibraryExW`, rewriting TLS, or registering it for manual TLS
    /// callback replay (Windows owns TLS slot `0` and `.pdata` SEH natively).
    ///
    /// # Safety
    /// `base` must be the live base `HMODULE` of the process's primary executable described by `info`.
    pub unsafe fn from_native_mapping(base: usize, info: ImageInfo, source_path: PathBuf) -> Self {
        Self {
            info,
            cached_path: source_path,
            module: base as win_base::HMODULE,
        }
    }

    /// Original PE32+ metadata parsed before preparation.
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// Validates that `rva` lies inside an executable section and returns its live VA.
    pub fn code_address(&self, rva: u32) -> Result<usize, SlotError> {
        validate_code_rva(&self.info, rva)?;
        Ok(self.base().wrapping_add(rva as usize))
    }

    /// Base virtual address at which Windows mapped this module.
    pub fn base(&self) -> usize {
        self.module as usize
    }

    /// Looks up either a named or ordinal export from this mapped module.
    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        match symbol {
            ImportSymbol::Name { name, .. } => self.export(name),
            ImportSymbol::Ordinal(ord) => {
                // SAFETY: `MAKEINTRESOURCEA`-style ordinal encoding on a live `HMODULE`.
                unsafe { win_lib::GetProcAddress(self.module, usize::from(*ord) as *const u8) }
                    .map(|proc| proc as *const () as usize)
            }
        }
    }

    /// Looks up a named export from this mapped module via `GetProcAddress`.
    pub fn export(&self, export_name: &str) -> Option<usize> {
        let c_name = CString::new(export_name).ok()?;
        // SAFETY: `self.module` is a live `HMODULE` and `c_name` is NUL-terminated.
        unsafe { win_lib::GetProcAddress(self.module, c_name.as_ptr().cast::<u8>()) }
            .map(|proc| proc as *const () as usize)
    }

    /// Resolves and populates every standard and delay-load IAT slot in the image.
    ///
    /// Unresolved symbols receive executable diagnostic trampolines configured with `missing_policy`.
    pub fn bind_imports(
        &self,
        imports_resolver: &dyn ImportResolver,
        missing_policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut summary = BindReport::default();
        let mut pending_writes: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut missing_entries: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        // Bind delay-load imports eagerly alongside normal imports so the title's
        // delay-load helper never tries to resolve console DLLs via the host OS.
        for import_mod in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &import_mod.entries {
                match imports_resolver.resolve(&import_mod.dll, &entry.symbol) {
                    Resolution::Missing => {
                        missing_entries.push((entry.iat_slot_rva, &import_mod.dll, &entry.symbol));
                    }
                    Resolution::Found {
                        provenance,
                        address,
                    } => {
                        summary.tally_resolved(provenance);
                        pending_writes.push((entry.iat_slot_rva, address));
                    }
                }
            }
        }

        if !missing_entries.is_empty() {
            let mut arena = ImportStubArena::allocate(missing_entries.len())?;
            for (slot_rva, dll_name, sym) in missing_entries {
                let record = MissingExportRecord::leak_new(
                    dll_name.to_owned(),
                    sym.to_string(),
                    missing_policy,
                );
                let stub_va = arena.append_stub(record)?;
                pending_writes.push((slot_rva, stub_va));
                summary.missing.push(MissingImport {
                    dll: record.module_name().to_owned(),
                    symbol: record.export_name().to_owned(),
                });
            }
            arena.finalize_executable()?;
        }

        self.patch_iat_slots(&pending_writes)?;
        Ok(summary)
    }

    /// Rebinds only the HLE-overridden Win32/CRT IAT slots and deferred companion DLL
    /// IAT slots on a natively booted primary `.exe`, leaving OS-bound native Win32/CRT
    /// and Xbox-redirected (`pegasus_runtime.dll`) slots intact.
    ///
    /// Executes in a single contiguous `VirtualProtect` pass when all target slots lie
    /// inside the retail IAT span.
    pub fn rebind_native_iat(
        &self,
        hle_lookup: &dyn Fn(&str, &ImportSymbol) -> Option<usize>,
        companion_resolver: &dyn ImportResolver,
        xbox_dlls: &[&str],
        companion_dlls: &[&str],
        missing_policy: UnimplementedPolicy,
    ) -> Result<NativeIatReport> {
        let mut report = NativeIatReport::default();
        let mut pending_writes: Vec<(u32, usize)> = Vec::new();
        let mut missing_entries: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        let matches_list = |dll: &str, list: &[&str]| {
            list.iter().any(|item| item.eq_ignore_ascii_case(dll))
        };

        for import_mod in self.info.imports.iter().chain(&self.info.delay_imports) {
            let is_xbox = matches_list(&import_mod.dll, xbox_dlls);
            let is_companion = matches_list(&import_mod.dll, companion_dlls);

            for entry in &import_mod.entries {
                if is_xbox {
                    let slot_ptr =
                        self.base().wrapping_add(entry.iat_slot_rva as usize) as *const u64;
                    // SAFETY: `iat_slot_rva` is a validated 8-byte IAT slot inside the mapped image.
                    let existing = unsafe { slot_ptr.read_volatile() } as usize;
                    if existing != 0 {
                        report.os_xbox += 1;
                    } else if let Some(addr) = hle_lookup(&import_mod.dll, &entry.symbol) {
                        pending_writes.push((entry.iat_slot_rva, addr));
                        report.hle_rebound += 1;
                    } else {
                        missing_entries.push((entry.iat_slot_rva, &import_mod.dll, &entry.symbol));
                    }
                    continue;
                }

                if is_companion {
                    match companion_resolver.resolve(&import_mod.dll, &entry.symbol) {
                        Resolution::Found { address, .. } => {
                            pending_writes.push((entry.iat_slot_rva, address));
                            report.companion_bound += 1;
                        }
                        Resolution::Missing => {
                            missing_entries.push((
                                entry.iat_slot_rva,
                                &import_mod.dll,
                                &entry.symbol,
                            ));
                        }
                    }
                    continue;
                }

                // Win32 / CRT DLL natively bound by the Windows OS loader:
                // override strictly those symbols with an explicit HLE replacement.
                if let Some(hle_addr) = hle_lookup(&import_mod.dll, &entry.symbol) {
                    pending_writes.push((entry.iat_slot_rva, hle_addr));
                    report.hle_rebound += 1;
                } else {
                    report.os_win32 += 1;
                }
            }
        }

        if !missing_entries.is_empty() {
            let mut arena = ImportStubArena::allocate(missing_entries.len())?;
            for (slot_rva, dll_name, sym) in missing_entries {
                let record = MissingExportRecord::leak_new(
                    dll_name.to_owned(),
                    sym.to_string(),
                    missing_policy,
                );
                let stub_va = arena.append_stub(record)?;
                pending_writes.push((slot_rva, stub_va));
                report.missing.push(MissingImport {
                    dll: record.module_name().to_owned(),
                    symbol: record.export_name().to_owned(),
                });
            }
            arena.finalize_executable()?;
        }

        self.patch_iat_slots_batched(&pending_writes)?;
        Ok(report)
    }

    fn patch_iat_slots_batched(&self, writes: &[(u32, usize)]) -> Result<()> {
        if writes.is_empty() {
            return Ok(());
        }
        let min_rva = writes.iter().map(|&(rva, _)| rva).min().unwrap_or(0);
        let max_rva = writes.iter().map(|&(rva, _)| rva).max().unwrap_or(0);
        let span = (max_rva - min_rva) as usize + size_of::<u64>();
        // Fast single VirtualProtect pass when all target slots fit within a compact IAT window.
        if span <= 64 * 1024 {
            let start_ptr = self.base().wrapping_add(min_rva as usize) as *const c_void;
            // SAFETY: `[min_rva, max_rva + 8)` lies within the mapped retail IAT pages.
            if let Ok(_guard) = unsafe { WritableWindow::acquire(start_ptr, span) } {
                for &(slot_rva, target_va) in writes {
                    let slot_ptr = self.base().wrapping_add(slot_rva as usize) as *mut u64;
                    // SAFETY: slot is writable and 8-byte aligned within the protected window.
                    unsafe { slot_ptr.write_volatile(target_va as u64) };
                }
                return Ok(());
            }
        }
        self.patch_iat_slots(writes)
    }

    /// Finds the first standard import whose DLL name contains `dll_substr`
    /// (case-insensitive) and symbol name contains `sym_substr`, returning `(iat_rva, bound_va)`.
    pub fn bound_import(&self, dll_substr: &str, sym_substr: &str) -> Option<(u32, usize)> {
        let dll_needle = dll_substr.to_ascii_lowercase();
        for import_mod in &self.info.imports {
            if !import_mod.dll.to_ascii_lowercase().contains(&dll_needle) {
                continue;
            }
            for entry in &import_mod.entries {
                let ImportSymbol::Name { name, .. } = &entry.symbol else {
                    continue;
                };
                if name.contains(sym_substr) {
                    let slot_ptr =
                        self.base().wrapping_add(entry.iat_slot_rva as usize) as *const u64;
                    // SAFETY: `iat_slot_rva` is validated inside the mapped PE image.
                    let bound_va = unsafe { slot_ptr.read_volatile() } as usize;
                    return Some((entry.iat_slot_rva, bound_va));
                }
            }
        }
        None
    }

    /// Overwrites the first matching IAT entry with `hook_va` before title launch,
    /// returning the previously bound address when present.
    pub fn hook_import(
        &self,
        dll_substr: &str,
        sym_substr: &str,
        hook_va: usize,
    ) -> Result<Option<usize>> {
        let Some((slot_rva, previous_va)) = self.bound_import(dll_substr, sym_substr) else {
            return Ok(None);
        };
        self.patch_iat_slots(&[(slot_rva, hook_va)])?;
        Ok(Some(previous_va))
    }

    /// Reads an 8-byte aligned pointer from a mapped non-executable data section at `rva`.
    ///
    /// # Safety
    /// Caller must ensure no concurrent title threads race on `rva` and its page is readable.
    pub unsafe fn read_pointer(&self, rva: u32) -> Result<usize, SlotError> {
        validate_data_word_rva(&self.info, rva)?;
        let ptr = self.base().wrapping_add(rva as usize) as *const usize;
        // SAFETY: `validate_data_word_rva` verified bounds, alignment, and data section membership.
        Ok(unsafe { ptr.read_volatile() })
    }

    /// Writes an 8-byte aligned pointer into a mapped non-executable data section at `rva`.
    ///
    /// # Safety
    /// Caller must ensure no concurrent title threads access `rva` or its page during patching.
    pub unsafe fn write_pointer(&self, rva: u32, pointer: usize) -> Result<(), SlotError> {
        validate_data_word_rva(&self.info, rva)?;
        let ptr = self.base().wrapping_add(rva as usize) as *mut usize;
        // SAFETY: verified pointer inside committed image data; restored by RAII guard.
        let _guard = unsafe { WritableWindow::acquire(ptr.cast::<c_void>(), size_of::<usize>()) }
            .map_err(|error| SlotError::Unwritable { rva, error })?;
        // SAFETY: page is temporarily writable and single-threaded per caller contract.
        unsafe { ptr.write_volatile(pointer) };
        Ok(())
    }

    fn patch_iat_slots(&self, writes: &[(u32, usize)]) -> Result<()> {
        for &(slot_rva, target_va) in writes {
            let slot_ptr = self.base().wrapping_add(slot_rva as usize) as *mut u64;
            // SAFETY: each IAT slot may reside in a differently protected section (e.g. `.didat`).
            let _guard =
                unsafe { WritableWindow::acquire(slot_ptr.cast::<c_void>(), size_of::<u64>()) }
                    .with_context(|| format!("VirtualProtect failed for IAT slot {slot_rva:#x}"))?;
            // SAFETY: slot is writable and 8-byte aligned inside the mapped image.
            unsafe { slot_ptr.write_volatile(target_va as u64) };
        }
        Ok(())
    }

    /// Invokes every static TLS callback recorded in the original image for `reason`.
    ///
    /// # Safety
    /// Executes title code; imports must already be bound.
    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: caller guarantees bound imports and valid execution state.
        unsafe { self.invoke_tls_callbacks(reason, std::ptr::null_mut()) };
    }

    unsafe fn invoke_tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else {
            return;
        };
        for &cb_rva in &tls.callback_rvas {
            let cb_va = self.base().wrapping_add(cb_rva as usize);
            // SAFETY: callback RVA was parsed from the image's own TLS directory.
            let cb_fn: TlsCallbackFn = unsafe { std::mem::transmute(cb_va) };
            // SAFETY: caller guarantees imports are bound before executing title code.
            unsafe { cb_fn(self.module, reason, reserved) };
        }
    }

    /// Runs a companion DLL's TLS callbacks and `DllMain(DLL_PROCESS_ATTACH)`,
    /// then subscribes it to process-wide thread attach/detach notifications.
    ///
    /// # Safety
    /// Executes title code; imports must be bound and dependencies already attached.
    pub unsafe fn attach(&self) -> Result<()> {
        // SAFETY: caller guarantees bound imports and dependency order.
        let outcome = unsafe { self.notify(DLL_PROCESS_ATTACH, true, std::ptr::null_mut()) };
        if outcome == Some(0) {
            bail!("DllMain(DLL_PROCESS_ATTACH) returned FALSE");
        }
        crate::threads::attached(self.base());
        Ok(())
    }

    /// Dispatches `notify_reason` to the image's TLS callbacks and optionally its `DllMain`.
    ///
    /// # Safety
    /// Executes title code; imports must be bound.
    pub(crate) unsafe fn notify(
        &self,
        notify_reason: u32,
        invoke_dllmain: bool,
        reserved_arg: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from caller.
        unsafe { self.invoke_tls_callbacks(notify_reason, reserved_arg) };
        if !invoke_dllmain || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        let entry_va = self.base().wrapping_add(self.info.entry_rva as usize);
        // SAFETY: entry point RVA came from the original PE optional header.
        let dll_main: DllMainFn = unsafe { std::mem::transmute(entry_va) };
        // SAFETY: forwarded from caller.
        Some(unsafe { dll_main(self.module, notify_reason, reserved_arg) })
    }

    /// Spawns the title's main thread using the stack reserve requested in its PE
    /// header, runs `pre_entry_cb`, attaches companion `dlls` in order, runs the
    /// executable's `DLL_PROCESS_ATTACH` TLS callbacks, and transfers control to
    /// the original entry point.
    ///
    /// # Safety
    /// Executes title code; imports of `self` and every companion DLL must be bound.
    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
        pre_entry_cb: fn(),
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("cannot launch title image with zero AddressOfEntryPoint");
        }
        let stack_bytes = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(MIN_MAIN_STACK_BYTES);

        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack_bytes)
            .spawn(move || {
                pre_entry_cb();
                #[cfg(feature = "diagnostics")]
                crate::tls_guard::arm_current_thread();

                for (dll_name, dll_img) in &dlls {
                    // SAFETY: forwarded from `spawn_main` caller contract.
                    unsafe { dll_img.attach() }
                        .with_context(|| format!("attaching companion DLL {dll_name}"))?;
                }
                // SAFETY: forwarded from `spawn_main` caller contract.
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                crate::threads::attached(self.base());

                let entry_va = self.base().wrapping_add(self.info.entry_rva as usize);
                // SAFETY: entry point RVA came from the original PE optional header.
                let entry_fn: ExeEntryFn = unsafe { std::mem::transmute(entry_va) };
                // SAFETY: forwarded from `spawn_main` caller contract.
                Ok(unsafe { entry_fn(std::ptr::null_mut()) })
            })
            .context("spawning title-main thread")
    }

    /// Unsubscribes the module from future thread notices and dispatches
    /// `DLL_PROCESS_DETACH` to its TLS callbacks and `DllMain`.
    ///
    /// # Safety
    /// Executes title code; no other thread may be using this module.
    pub unsafe fn detach(&self) {
        crate::threads::detached(self.base());
        let null_ctx = std::ptr::null_mut();
        // SAFETY: forwarded from caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, null_ctx) };
    }

    /// Removes thread-notification tracking and unmaps the Windows module.
    ///
    /// # Safety
    /// No title threads may execute inside or hold pointers into this image afterwards.
    pub unsafe fn unload(self) {
        crate::threads::unmapped(self.base());
        // SAFETY: caller guarantees exclusive ownership and quiesced threads.
        let _ = unsafe { win_base::FreeLibrary(self.module) };
    }
}

#[cfg(test)]
mod windows_unit_tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_pe::SectionInfo;

    use super::{
        EXEC_SECTION_FLAG, ImageInfo, ImportResolver, ImportSymbol, Provenance, Resolution,
        SlotError, WithTitleDlls, sync_cached_binary, validate_code_rva, validate_data_word_rva,
    };

    fn dummy_image_info() -> ImageInfo {
        ImageInfo {
            machine: pegasus_pe::MACHINE_AMD64,
            characteristics: 0x0022,
            timestamp: 0,
            subsystem: 14,
            dll_characteristics: 0,
            image_base: 0x1_4000_0000,
            size_of_image: 0x4000,
            entry_rva: 0x1000,
            stack_reserve: 0x10_0000,
            stack_commit: 0x1000,
            sections: vec![
                SectionInfo {
                    name: ".text".into(),
                    rva: 0x1000,
                    virtual_size: 0x1000,
                    file_offset: 0x200,
                    file_size: 0x200,
                    characteristics: EXEC_SECTION_FLAG | 0x4000_0020,
                },
                SectionInfo {
                    name: ".data".into(),
                    rva: 0x2000,
                    virtual_size: 0x1000,
                    file_offset: 0x400,
                    file_size: 0x200,
                    characteristics: 0xC000_0040,
                },
            ],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: true,
            has_exception_table: false,
            has_load_config: false,
            codeview: None,
        }
    }

    #[test]
    fn slot_validation_enforces_section_kind_alignment_and_bounds() {
        let info = dummy_image_info();

        assert!(validate_code_rva(&info, 0x1000).is_ok());
        assert!(matches!(
            validate_code_rva(&info, 0x2000),
            Err(SlotError::NotCode { rva: 0x2000 })
        ));
        assert!(matches!(
            validate_code_rva(&info, 0x4000),
            Err(SlotError::OutsideImage { rva: 0x4000 })
        ));

        assert!(validate_data_word_rva(&info, 0x2008).is_ok());
        assert!(matches!(
            validate_data_word_rva(&info, 0x2004),
            Err(SlotError::Misaligned { rva: 0x2004 })
        ));
        assert!(matches!(
            validate_data_word_rva(&info, 0x1000),
            Err(SlotError::NotData { rva: 0x1000 })
        ));
        assert!(matches!(
            validate_data_word_rva(&info, u32::MAX),
            Err(SlotError::OutsideImage { rva: u32::MAX })
        ));
    }

    #[test]
    fn sync_cached_binary_creates_skips_unchanged_and_replaces() {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let nonce = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pegasus_loader_sync_{}_{}",
            std::process::id(),
            nonce
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.dll");

        sync_cached_binary(&path, b"payload-v1").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"payload-v1");
        let mtime1 = std::fs::metadata(&path).unwrap().modified().ok();

        sync_cached_binary(&path, b"payload-v1").unwrap();
        let mtime2 = std::fs::metadata(&path).unwrap().modified().ok();
        assert_eq!(mtime1, mtime2);

        sync_cached_binary(&path, b"payload-version-2").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"payload-version-2");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn with_title_dlls_prioritizes_inner_resolver() {
        struct FixedInner;
        impl ImportResolver for FixedInner {
            fn resolve(&self, dll: &str, _symbol: &ImportSymbol) -> Resolution {
                if dll.eq_ignore_ascii_case("hle.dll") {
                    Resolution::Found {
                        address: 0xCAFE,
                        provenance: Provenance::Hle,
                    }
                } else {
                    Resolution::Missing
                }
            }
        }
        let composite = WithTitleDlls {
            inner: &FixedInner,
            dlls: &[],
        };
        assert_eq!(
            composite.resolve("HLE.DLL", &ImportSymbol::Ordinal(1)),
            Resolution::Found {
                address: 0xCAFE,
                provenance: Provenance::Hle
            }
        );
        assert_eq!(
            composite.resolve("other.dll", &ImportSymbol::Ordinal(1)),
            Resolution::Missing
        );
    }
}
