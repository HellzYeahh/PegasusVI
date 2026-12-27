//! Virtual console drive mapping and Win32/UCRT/MSVCP140 filesystem interception.
//!
//! Xbox Series titles address package storage, temporary space, and persistent local
//! storage via dedicated drive letters (`G:`, `T:`, plus auto-assigned unused letters).
//! Every path-taking Win32, UCRT, and C++ stream import is intercepted here: paths on a
//! mounted virtual drive are rewritten to their backing host UTF-16 directory (upgrading
//! narrow ANSI calls straight to the host wide routine so non-ANSI folders work without
//! double-rewriting), while non-mounted host paths pass through untouched.
//!
//! Read-only opens of `G:\data\ttdb\*.ttpf` also support non-destructive shadowing from
//! `mods\vfs\data\ttdb\*.ttpf` with strict traversal, ADS, device-name, and reparse guards.

#![allow(
    non_snake_case,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::too_many_arguments
)]

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError, SetLastError};
use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
use windows_sys::Win32::Storage::FileSystem::GetLogicalDrives;

use crate::{HleExport, HleModule, hle_export};

/// Lazily resolves and caches an underlying System32 host function pointer for HLE shims.
macro_rules! host {
    ($dll_name:literal, $sym_name:expr, $sig:ty) => {{
        static CACHED_VA: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let fn_va = *CACHED_VA.get_or_init(|| {
            crate::host::function($dll_name, $sym_name)
                .unwrap_or_else(|| panic!("missing host export {}!{}", $dll_name, $sym_name))
        });
        // SAFETY: System32 exports `$sym_name` from `$dll_name` with calling convention `$sig`.
        unsafe { std::mem::transmute::<usize, $sig>(fn_va) }
    }};
    ($dll_name:literal, $sym_name:literal: $sig:ty) => {
        $crate::modules::files::host!($dll_name, $sym_name, $sig)
    };
}
pub(crate) use host;

const UTF16_BACKSLASH: u16 = b'\\' as u16;
const UTF16_SLASH: u16 = b'/' as u16;
const UTF16_COLON: u16 = b':' as u16;
const UTF16_DOT: u16 = b'.' as u16;
const VERBATIM_WIDE_PREFIX: [u16; 4] = [
    UTF16_BACKSLASH,
    UTF16_BACKSLASH,
    b'?' as u16,
    UTF16_BACKSLASH,
];
/// Win32 directory `MAX_PATH` threshold (`248` UTF-16 code units); paths reaching
/// this length are emitted in `\\?\` verbatim form.
const MAX_STANDARD_PATH_LEN: usize = 248;

#[inline]
fn is_wide_sep(ch: u16) -> bool {
    ch == UTF16_BACKSLASH || ch == UTF16_SLASH
}

#[inline]
fn ascii_drive_slot(ch: u8) -> Option<usize> {
    if ch.is_ascii_alphabetic() {
        Some(usize::from(ch.to_ascii_uppercase() - b'A'))
    } else {
        None
    }
}

/// Pre-normalized host folder backing a virtual console drive letter.
#[derive(Debug)]
struct MountRoot {
    /// Absolute UTF-16 host root without trailing separator (except bare drive roots like `C:\`).
    canonical: Box<[u16]>,
    /// Pre-formatted `\\?\...` or `\\?\UNC\...` base without trailing separator.
    verbatim_base: Box<[u16]>,
    /// Cached check for whether `canonical` already ends with a path separator.
    ends_with_sep: bool,
}

impl MountRoot {
    fn from_host_path(path: &Path) -> Self {
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
        let mut units: Vec<u16> = abs.as_os_str().encode_wide().collect();
        while units.len() > 3 && units.last().copied().is_some_and(is_wide_sep) {
            units.pop();
        }
        Self::from_utf16_units(units)
    }

    fn from_utf16_units(canonical: Vec<u16>) -> Self {
        let ends_with_sep = canonical.last().copied().is_some_and(is_wide_sep);
        let mut verbatim_base = if canonical.starts_with(&VERBATIM_WIDE_PREFIX) {
            canonical.clone()
        } else if let Some(unc_body) = canonical.strip_prefix(&[UTF16_BACKSLASH, UTF16_BACKSLASH]) {
            let mut v = Vec::with_capacity(8 + unc_body.len());
            v.extend_from_slice(&VERBATIM_WIDE_PREFIX);
            v.extend("UNC\\".encode_utf16());
            v.extend_from_slice(unc_body);
            v
        } else {
            let mut v = Vec::with_capacity(VERBATIM_WIDE_PREFIX.len() + canonical.len());
            v.extend_from_slice(&VERBATIM_WIDE_PREFIX);
            v.extend_from_slice(&canonical);
            v
        };
        while verbatim_base.last() == Some(&UTF16_BACKSLASH) {
            verbatim_base.pop();
        }
        Self {
            canonical: canonical.into_boxed_slice(),
            verbatim_base: verbatim_base.into_boxed_slice(),
            ends_with_sep,
        }
    }

    /// Assembles a NUL-terminated UTF-16 host path from this mount root and the
    /// drive-relative `remainder` (everything following `X:`).
    fn assemble_zutf16(&self, force_verbatim: bool, remainder: &[u16]) -> Vec<u16> {
        let remainder_has_sep = remainder.first().copied().is_some_and(is_wide_sep);
        let insert_sep = !remainder_has_sep && !self.ends_with_sep;
        let standard_len = self.canonical.len() + usize::from(insert_sep) + remainder.len();
        if force_verbatim || standard_len >= MAX_STANDARD_PATH_LEN {
            return self.assemble_verbatim_zutf16(remainder);
        }
        let mut assembled = Vec::with_capacity(standard_len + 1);
        assembled.extend_from_slice(&self.canonical);
        if insert_sep {
            assembled.push(UTF16_BACKSLASH);
        }
        if self.ends_with_sep && remainder_has_sep {
            assembled.extend_from_slice(&remainder[1..]);
        } else {
            assembled.extend_from_slice(remainder);
        }
        assembled.push(0);
        assembled
    }

    /// Resolves `/`, `.`, and `..` (clamped at the mount root) under `\\?\` prefix.
    fn assemble_verbatim_zutf16(&self, remainder: &[u16]) -> Vec<u16> {
        let mut stack: Vec<&[u16]> = Vec::new();
        for segment in remainder.split(|&c| is_wide_sep(c)) {
            if segment.is_empty() || segment == [UTF16_DOT] {
                continue;
            }
            if segment == [UTF16_DOT, UTF16_DOT] {
                stack.pop();
                continue;
            }
            stack.push(segment);
        }
        let extra: usize = stack.iter().map(|s| 1 + s.len()).sum();
        let mut out = Vec::with_capacity(self.verbatim_base.len() + extra + 2);
        out.extend_from_slice(&self.verbatim_base);
        for segment in stack {
            out.push(UTF16_BACKSLASH);
            out.extend_from_slice(segment);
        }
        // Windows interprets `\\?\C:` as a raw volume device; append `\` for the root directory.
        if out.last() == Some(&UTF16_COLON) {
            out.push(UTF16_BACKSLASH);
        }
        out.push(0);
        out
    }
}

/// Concurrent virtual-drive mount table with lock-free unmounted-drive rejection.
struct VirtualDriveRegistry {
    active_mask: AtomicU32,
    slots: RwLock<[Option<Arc<MountRoot>>; 26]>,
}

static REGISTRY: VirtualDriveRegistry = VirtualDriveRegistry {
    active_mask: AtomicU32::new(0),
    slots: RwLock::new([const { None }; 26]),
};

impl VirtualDriveRegistry {
    #[inline]
    fn slot_active(&self, slot: usize) -> bool {
        (self.active_mask.load(Ordering::Acquire) & (1u32 << slot)) != 0
    }

    fn mount_auto(&self, root: &Path) -> Option<char> {
        let candidate = MountRoot::from_host_path(root);
        let mut table = self.slots.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing_slot) = table.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|m| m.canonical == candidate.canonical)
        }) {
            return Some(char::from(b'A' + existing_slot as u8));
        }
        // SAFETY: Win32 `GetLogicalDrives` takes no arguments.
        let host_drives = unsafe { GetLogicalDrives() };
        let chosen = (b'D'..=b'Z').rev().find(|&ch| {
            let slot = usize::from(ch - b'A');
            ((host_drives >> slot) & 1) == 0 && table[slot].is_none()
        })?;
        let slot = usize::from(chosen - b'A');
        tracing::debug!(
            drive = %char::from(chosen),
            root = %root.display(),
            "files: assigned virtual drive"
        );
        table[slot] = Some(Arc::new(candidate));
        self.active_mask.fetch_or(1u32 << slot, Ordering::Release);
        Some(char::from(chosen))
    }

    fn mount_fixed(&self, letter: char, root: &Path) {
        let upper = letter.to_ascii_uppercase();
        let Some(slot) = u32::from(upper)
            .checked_sub(u32::from('A'))
            .filter(|&s| s < 26)
            .map(|s| s as usize)
        else {
            return;
        };
        let entry = Arc::new(MountRoot::from_host_path(root));
        // SAFETY: Win32 `GetLogicalDrives` takes no arguments.
        let shadows_host = ((unsafe { GetLogicalDrives() } >> slot) & 1) != 0;
        tracing::debug!(
            drive = %upper,
            root = %root.display(),
            shadows_host,
            "files: mounted fixed virtual drive"
        );
        let mut table = self.slots.write().unwrap_or_else(|e| e.into_inner());
        table[slot] = Some(entry);
        self.active_mask.fetch_or(1u32 << slot, Ordering::Release);
    }

    fn resolve_utf16(&self, raw: &[u16]) -> Option<Vec<u16>> {
        let (force_verbatim, body) = match raw.strip_prefix(&VERBATIM_WIDE_PREFIX) {
            Some(stripped) => (true, stripped),
            None => (false, raw),
        };
        let &[drive_unit, colon_unit, ..] = body else {
            return None;
        };
        if colon_unit != UTF16_COLON {
            return None;
        }
        let slot = u8::try_from(drive_unit).ok().and_then(ascii_drive_slot)?;
        if !self.slot_active(slot) {
            return None;
        }
        let mount = {
            let table = self.slots.read().unwrap_or_else(|e| e.into_inner());
            table[slot].as_ref().map(Arc::clone)?
        };
        Some(mount.assemble_zutf16(force_verbatim, &body[2..]))
    }

    fn resolve_ansi(&self, raw_cstr: *const c_char) -> Option<Vec<u16>> {
        if raw_cstr.is_null() {
            return None;
        }
        // SAFETY: title supplies a NUL-terminated ANSI path string.
        let raw_bytes = unsafe { CStr::from_ptr(raw_cstr) }.to_bytes();
        // ASCII drive letters are invariant across ANSI code pages; bypass
        // MultiByteToWideChar completely for unmounted host paths.
        let trimmed = raw_bytes.strip_prefix(br"\\?\").unwrap_or(raw_bytes);
        let mounted_drive = matches!(
            trimmed,
            [drive, b':', ..] if ascii_drive_slot(*drive).is_some_and(|s| self.slot_active(s))
        );
        if !mounted_drive {
            tracing::trace!(
                path = %String::from_utf8_lossy(raw_bytes),
                "files: pass-through narrow path"
            );
            return None;
        }
        let byte_len = i32::try_from(raw_bytes.len()).ok()?;
        // SAFETY: two-pass Win32 CP_ACP -> UTF-16 conversion into exact-sized Vec.
        let wide_units = unsafe {
            let needed = MultiByteToWideChar(
                CP_ACP,
                0,
                raw_bytes.as_ptr(),
                byte_len,
                std::ptr::null_mut(),
                0,
            );
            let count = usize::try_from(needed).ok().filter(|&c| c > 0)?;
            let mut buf = vec![0u16; count];
            MultiByteToWideChar(
                CP_ACP,
                0,
                raw_bytes.as_ptr(),
                byte_len,
                buf.as_mut_ptr(),
                needed,
            );
            buf
        };
        let translated = self.resolve_utf16(&wide_units);
        log_path_translation(&wide_units, translated.as_deref());
        translated
    }
}

/// Assigns a free drive letter (scanning down from `Z:` to `D:`) to `root`,
/// reusing the existing letter if `root` is already mounted.
pub fn mount(root: &Path) -> Option<char> {
    REGISTRY.mount_auto(root)
}

/// Mounts `root` at an explicit console drive letter (`G:`, `T:`, etc.).
pub fn mount_at(letter: char, root: &Path) {
    REGISTRY.mount_fixed(letter, root);
}

/// Translates a UTF-16 path (without trailing NUL) on a mounted virtual drive
/// into a NUL-terminated UTF-16 host path.
pub(crate) fn translate(path: &[u16]) -> Option<Vec<u16>> {
    REGISTRY.resolve_utf16(path)
}

/// Extracts a NUL-terminated volume root (`X:\`) from a translated host path.
fn extract_volume_root(zpath: &[u16]) -> Option<[u16; 4]> {
    let trimmed = zpath.strip_prefix(&VERBATIM_WIDE_PREFIX).unwrap_or(zpath);
    match trimmed {
        &[drive, colon, sep, ..] if colon == UTF16_COLON && is_wide_sep(sep) => {
            Some([drive, colon, sep, 0])
        }
        _ => None,
    }
}

/// Holds either the title's original UTF-16 pointer or an owned translated host path.
struct ResolvedWidePath {
    original: *const u16,
    rewritten: Option<Vec<u16>>,
}

impl ResolvedWidePath {
    #[inline]
    fn as_ptr(&self) -> *const u16 {
        self.rewritten
            .as_deref()
            .map_or(self.original, <[u16]>::as_ptr)
    }
}

const IO_REPARSE_TAG_CLOUD: u32 = 0x9000_001A;
const IO_REPARSE_TAG_CLOUD_MASK: u32 = 0x0000_F000;
const IO_REPARSE_TAG_PROJFS: u32 = 0x9000_001C;

/// Permits non-redirecting Windows cloud/projection placeholders (`IO_REPARSE_TAG_CLOUD*`
/// and `IO_REPARSE_TAG_PROJFS`) while rejecting symlinks (`0xA000000C`), junctions/mount points
/// (`0xA0000003`), WSL symlinks (`0xA000001D`), and unknown non-cloud reparse tags.
fn is_permitted_reparse_tag(tag: u32) -> bool {
    (tag & !IO_REPARSE_TAG_CLOUD_MASK) == IO_REPARSE_TAG_CLOUD || tag == IO_REPARSE_TAG_PROJFS
}

/// Inspects a Windows reparse point's actual tag via `FindFirstFileW` (`dwReserved0`).
fn is_unsafe_reparse_point(path: &Path, meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, FindClose, FindFirstFileW as win32_find_first_file_w,
        WIN32_FIND_DATAW,
    };

    if meta.file_type().is_symlink() {
        return true;
    }
    if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0 {
        return false;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 3 && wide.last().copied().is_some_and(is_wide_sep) {
        wide.pop();
    }
    wide.push(0);
    // SAFETY: `WIN32_FIND_DATAW` is POD and `wide` is NUL-terminated UTF-16.
    let mut find_data: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
    let handle = unsafe { win32_find_first_file_w(wide.as_ptr(), &mut find_data) };
    if handle == INVALID_HANDLE_VALUE {
        return true;
    }
    // SAFETY: `handle` is valid and non-INVALID_HANDLE_VALUE.
    unsafe { FindClose(handle) };
    if find_data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT == 0 {
        return false;
    }
    !is_permitted_reparse_tag(find_data.dwReserved0)
}

/// Zero-allocation UTF-16 suffix check for `.ttpf` (case-insensitive ASCII).
#[inline]
fn has_ttpf_suffix_utf16(request: &[u16]) -> bool {
    const SUFFIX: [u8; 5] = *b".ttpf";
    let Some(tail) = request.len().checked_sub(5).and_then(|s| request.get(s..)) else {
        return false;
    };
    tail.iter().zip(SUFFIX).all(|(&unit, expected)| {
        u8::try_from(unit).is_ok_and(|b| b.to_ascii_lowercase() == expected)
    })
}

/// Resolves the runtime root from `pegasus.exe`, supporting both `<root>/bin/pegasus.exe`
/// and flat `<root>/pegasus.exe` layouts.
fn runtime_root_from_exe(exe_path: &Path) -> Option<std::path::PathBuf> {
    let exe_dir = exe_path.parent()?;
    if exe_dir
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("bin"))
    {
        exe_dir.parent().map(Path::to_path_buf)
    } else {
        Some(exe_dir.to_path_buf())
    }
}

/// Whole TTDB files only. The caller has already resolved a mounted path.
/// Keep the original available for a missing, locked or unreadable override.
fn ttdb_override(root: &Path, request: &[u16]) -> Option<Vec<u16>> {
    if !has_ttpf_suffix_utf16(request) {
        return None;
    }
    let path = String::from_utf16(
        request
            .strip_prefix(&VERBATIM_WIDE_PREFIX)
            .unwrap_or(request),
    )
    .ok()?;
    let mut parts = path.split(['/', '\\']);
    if !parts.next()?.eq_ignore_ascii_case("G:")
        || !parts.next()?.eq_ignore_ascii_case("data")
        || !parts.next()?.eq_ignore_ascii_case("ttdb")
    {
        return None;
    }
    let mut candidate = root.to_path_buf();
    for part in ["mods", "vfs", "data", "ttdb"].into_iter().chain(parts) {
        // Reject relative components, streams, drive prefixes, wildcards,
        // Windows device names and aliases normalized by Win32.
        if part.is_empty()
            || part.ends_with('.')
            || !part
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        {
            return None;
        }
        let stem = part.split('.').next()?.to_ascii_uppercase();
        if matches!(stem.as_str(), "" | "CON" | "PRN" | "AUX" | "NUL")
            || matches!(
                stem.as_bytes(),
                [b'C', b'O', b'M', b'0'..=b'9'] | [b'L', b'P', b'T', b'0'..=b'9']
            )
        {
            return None;
        }
        candidate.push(part);
        let info = candidate.symlink_metadata().ok()?;
        if is_unsafe_reparse_point(&candidate, &info) {
            return None;
        }
    }
    if !candidate.is_file() {
        return None;
    }
    Some(candidate.as_os_str().encode_wide().chain([0]).collect())
}

fn read_only_open(access: u32, disposition: u32, flags: u32) -> bool {
    use windows_sys::Win32::Foundation::GENERIC_READ;
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_DELETE_ON_CLOSE, OPEN_EXISTING};
    access == GENERIC_READ && disposition == OPEN_EXISTING && flags & FILE_FLAG_DELETE_ON_CLOSE == 0
}

fn resolve_wide_path(path: *const u16) -> ResolvedWidePath {
    resolve_wide_for_open(path, false).0
}

fn resolve_wide_for_open(
    path: *const u16,
    read_only: bool,
) -> (ResolvedWidePath, Option<Vec<u16>>) {
    if path.is_null() {
        return (
            ResolvedWidePath {
                original: path,
                rewritten: None,
            },
            None,
        );
    }
    // SAFETY: Caller provides a NUL-terminated UTF-16 path string.
    let path_slice = unsafe {
        let mut count = 0usize;
        while *path.add(count) != 0 {
            count += 1;
        }
        std::slice::from_raw_parts(path, count)
    };
    let resolved = translate(path_slice);
    log_path_translation(path_slice, resolved.as_deref());
    let alternate = if read_only && resolved.is_some() && has_ttpf_suffix_utf16(path_slice) {
        static RUNTIME_ROOT: std::sync::OnceLock<Option<std::path::PathBuf>> =
            std::sync::OnceLock::new();
        RUNTIME_ROOT
            .get_or_init(|| {
                let exe = pegasus_core::runtime_exe_path().ok()?;
                let root = runtime_root_from_exe(&exe)?;
                root.join(r"mods\vfs\data\ttdb").is_dir().then_some(root)
            })
            .as_deref()
            .and_then(|root| ttdb_override(root, path_slice))
    } else {
        None
    };
    (
        ResolvedWidePath {
            original: path,
            rewritten: resolved,
        },
        alternate,
    )
}

fn log_path_translation(source: &[u16], rewritten: Option<&[u16]>) {
    tracing::trace!(
        source = %String::from_utf16_lossy(source),
        rewritten = rewritten.map(|h| String::from_utf16_lossy(&h[..h.len().saturating_sub(1)])),
        "files: wide path lookup"
    );
}

#[inline]
fn resolve_narrow_path(path: *const c_char) -> Option<Vec<u16>> {
    REGISTRY.resolve_ansi(path)
}

/// Zero-alloc-friendly ASCII-to-UTF-16 widening for CRT open mode strings (`"rb"`, `"w"`, etc.).
fn widen_ascii_cstr(raw: *const c_char) -> Vec<u16> {
    if raw.is_null() {
        return vec![0];
    }
    // SAFETY: Caller supplies a NUL-terminated ASCII mode string.
    let bytes = unsafe { CStr::from_ptr(raw) }.to_bytes();
    let mut wide = Vec::with_capacity(bytes.len() + 1);
    wide.extend(bytes.iter().map(|&b| u16::from(b)));
    wide.push(0);
    wide
}

type WinHandle = *mut c_void;
type CrtStream = *mut c_void;

/// Generates a Win32 wide-path forwarding shim that translates the first `*const u16` argument.
macro_rules! win32_wide_shim {
    ($fn_name:ident ($path:ident : *const u16 $(, $arg:ident : $ty:ty)* $(,)?) -> $ret:ty) => {
        pub extern "system" fn $fn_name($path: *const u16 $(, $arg: $ty)*) -> $ret {
            let translated = resolve_wide_path($path);
            let target = host!(
                "kernel32.dll",
                stringify!($fn_name),
                extern "system" fn(*const u16 $(, $ty)*) -> $ret
            );
            target(translated.as_ptr() $(, $arg)*)
        }
    };
}

/// Generates a Win32 ANSI-path shim that routes mounted virtual drives to the wide host routine.
macro_rules! win32_ansi_shim {
    ($ansi_fn:ident -> $wide_fn:literal ($path:ident : *const c_char $(, $arg:ident : $ty:ty)* $(,)?) -> $ret:ty) => {
        pub extern "system" fn $ansi_fn($path: *const c_char $(, $arg: $ty)*) -> $ret {
            if let Some(wide_path) = resolve_narrow_path($path) {
                let target_w = host!(
                    "kernel32.dll",
                    $wide_fn,
                    extern "system" fn(*const u16 $(, $ty)*) -> $ret
                );
                return target_w(wide_path.as_ptr() $(, $arg)*);
            }
            let target_a = host!(
                "kernel32.dll",
                stringify!($ansi_fn),
                extern "system" fn(*const c_char $(, $ty)*) -> $ret
            );
            target_a($path $(, $arg)*)
        }
    };
}

// === Kernel32 & File API-Set Exports ===

pub extern "system" fn CreateFileW(
    wide_path: *const u16,
    desired_access: u32,
    share_mode: u32,
    sec_attrs: *const c_void,
    creation_disp: u32,
    flags_attrs: u32,
    template_file: WinHandle,
) -> WinHandle {
    open_file_w(
        wide_path,
        desired_access,
        share_mode,
        sec_attrs,
        creation_disp,
        flags_attrs,
        template_file,
    )
    .0
}

/// Opens a wide path through virtual-drive mapping and optional read-only TTDB VFS shadowing.
///
/// The returned boolean is `true` when satisfied from a `mods\vfs\data\ttdb\*.ttpf` shadow
/// file so DirectStorage skips its persistent decoded-block cache for the override.
pub(super) fn open_file_w(
    wide_path: *const u16,
    desired_access: u32,
    share_mode: u32,
    sec_attrs: *const c_void,
    creation_disp: u32,
    flags_attrs: u32,
    template_file: WinHandle,
) -> (WinHandle, bool) {
    let ro = read_only_open(desired_access, creation_disp, flags_attrs);
    let (primary, shadow) = resolve_wide_for_open(wide_path, ro);
    let host_create = host!(
        "kernel32.dll",
        "CreateFileW": extern "system" fn(
            *const u16,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
            WinHandle,
        ) -> WinHandle
    );
    if let Some(override_path) = shadow {
        let h = host_create(
            override_path.as_ptr(),
            desired_access,
            share_mode,
            sec_attrs,
            creation_disp,
            flags_attrs,
            template_file,
        );
        if h as isize != -1 {
            return (h, true);
        }
    }
    let h = host_create(
        primary.as_ptr(),
        desired_access,
        share_mode,
        sec_attrs,
        creation_disp,
        flags_attrs,
        template_file,
    );
    (h, false)
}

win32_ansi_shim!(
    CreateFileA -> "CreateFileW"(
        ansi_path: *const c_char,
        desired_access: u32,
        share_mode: u32,
        sec_attrs: *const c_void,
        creation_disp: u32,
        flags_attrs: u32,
        template_file: WinHandle
    ) -> WinHandle
);
win32_wide_shim!(
    CreateFile2(
        path: *const u16,
        access: u32,
        share: u32,
        disposition: u32,
        ext_params: *const c_void,
    ) -> WinHandle
);
win32_ansi_shim!(DeleteFileA -> "DeleteFileW"(path: *const c_char) -> i32);
win32_wide_shim!(DeleteFileW(path: *const u16) -> i32);
win32_wide_shim!(RemoveDirectoryW(path: *const u16) -> i32);
win32_wide_shim!(SetFileAttributesW(path: *const u16, attrs: u32) -> i32);
win32_ansi_shim!(GetFileAttributesA -> "GetFileAttributesW"(path: *const c_char) -> u32);
win32_wide_shim!(CreateDirectoryW(path: *const u16, security: *const c_void) -> i32);
win32_wide_shim!(
    GetFileAttributesExW(path: *const u16, info_level: i32, out_info: *mut c_void) -> i32
);
win32_wide_shim!(GetFileAttributesW(path: *const u16) -> u32);
win32_wide_shim!(
    GetDiskFreeSpaceExW(
        path: *const u16,
        caller_avail: *mut u64,
        total_bytes: *mut u64,
        total_free: *mut u64,
    ) -> i32
);

/// Resolves a virtual drive path to the underlying host volume root (`X:\`) for `GetDiskFreeSpaceW`.
pub extern "system" fn GetDiskFreeSpaceW(
    root_path: *const u16,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    total_clusters: *mut u32,
) -> i32 {
    let mut resolved = resolve_wide_path(root_path);
    if let Some(buf) = resolved.rewritten.as_mut()
        && let Some(volume_root) = extract_volume_root(buf)
    {
        buf.clear();
        buf.extend_from_slice(&volume_root);
    }
    let host_fn = host!(
        "kernel32.dll",
        "GetDiskFreeSpaceW": extern "system" fn(
            *const u16,
            *mut u32,
            *mut u32,
            *mut u32,
            *mut u32,
        ) -> i32
    );
    host_fn(
        resolved.as_ptr(),
        sectors_per_cluster,
        bytes_per_sector,
        free_clusters,
        total_clusters,
    )
}

win32_wide_shim!(FindFirstFileW(pattern: *const u16, find_data: *mut c_void) -> WinHandle);
win32_wide_shim!(
    FindFirstFileExW(
        pattern: *const u16,
        info_level: i32,
        find_data: *mut c_void,
        search_op: i32,
        search_filter: *mut c_void,
        additional_flags: u32,
    ) -> WinHandle
);

pub extern "system" fn MoveFileExW(
    existing_path: *const u16,
    new_path: *const u16,
    move_flags: u32,
) -> i32 {
    let src = resolve_wide_path(existing_path);
    let dst = resolve_wide_path(new_path);
    let host_fn = host!(
        "kernel32.dll",
        "MoveFileExW": extern "system" fn(*const u16, *const u16, u32) -> i32
    );
    host_fn(src.as_ptr(), dst.as_ptr(), move_flags)
}

win32_ansi_shim!(SetCurrentDirectoryA -> "SetCurrentDirectoryW"(path: *const c_char) -> i32);

// === UCRT Stream & Filesystem Exports ===

/// Generates a UCRT wide-path shim translating the first `*const u16` argument.
macro_rules! crt_wide_shim {
    ($fn_name:ident ($path:ident : *const u16 $(, $arg:ident : $ty:ty)* $(,)?) -> $ret:ty) => {
        pub extern "C" fn $fn_name($path: *const u16 $(, $arg: $ty)*) -> $ret {
            let translated = resolve_wide_path($path);
            let target = host!(
                "ucrtbase.dll",
                stringify!($fn_name),
                extern "C" fn(*const u16 $(, $ty)*) -> $ret
            );
            target(translated.as_ptr() $(, $arg)*)
        }
    };
}

/// Generates a UCRT narrow-path shim promoting mounted virtual drives to the wide host symbol.
macro_rules! crt_ansi_shim {
    ($ansi_fn:ident -> $wide_fn:literal ($path:ident : *const c_char $(, $arg:ident : $ty:ty)* $(,)?) -> $ret:ty) => {
        pub extern "C" fn $ansi_fn($path: *const c_char $(, $arg: $ty)*) -> $ret {
            if let Some(wide_path) = resolve_narrow_path($path) {
                let target_w = host!(
                    "ucrtbase.dll",
                    $wide_fn,
                    extern "C" fn(*const u16 $(, $ty)*) -> $ret
                );
                return target_w(wide_path.as_ptr() $(, $arg)*);
            }
            let target_a = host!(
                "ucrtbase.dll",
                stringify!($ansi_fn),
                extern "C" fn(*const c_char $(, $ty)*) -> $ret
            );
            target_a($path $(, $arg)*)
        }
    };
}

crt_wide_shim!(_wfopen(path: *const u16, mode: *const u16) -> CrtStream);
crt_wide_shim!(_wfsopen(path: *const u16, mode: *const u16, share_flag: i32) -> CrtStream);

pub extern "C" fn _wfopen_s(out_stream: *mut CrtStream, path: *const u16, mode: *const u16) -> i32 {
    let translated = resolve_wide_path(path);
    let host_fn = host!(
        "ucrtbase.dll",
        "_wfopen_s": extern "C" fn(*mut CrtStream, *const u16, *const u16) -> i32
    );
    host_fn(out_stream, translated.as_ptr(), mode)
}

// === Guarded GPU-Memory File Reads (`ReadFile` & Staged `fread`) ===

/// Synchronous kernel reads targeting title GPU memory lift write-watch page guards
/// beforehand and pin virtual views against concurrent `xmem` remaps.
pub extern "system" fn ReadFile(
    file_handle: WinHandle,
    dst_buf: *mut u8,
    byte_len: u32,
    bytes_read_out: *mut u32,
    overlapped_ptr: *mut c_void,
) -> i32 {
    let dst_addr = dst_buf as usize;
    let dst_len = byte_len as usize;
    pegasus_gpu::kernel_write_begins(dst_addr, dst_len);
    let (ok, win32_err) = {
        let _pin_views = pegasus_gpu::title_memory_reading(dst_addr, dst_len);
        let host_read = host!(
            "kernel32.dll",
            "ReadFile": extern "system" fn(WinHandle, *mut u8, u32, *mut u32, *mut c_void) -> i32
        );
        let ok = host_read(
            file_handle,
            dst_buf,
            byte_len,
            bytes_read_out,
            overlapped_ptr,
        );
        // SAFETY: reads calling thread's Win32 last-error code.
        let win32_err = unsafe { GetLastError() };
        (ok, win32_err)
    };
    if ok == 0 && win32_err == ERROR_IO_PENDING {
        static OVERLAPPED_COUNT: AtomicU64 = AtomicU64::new(0);
        let seen = OVERLAPPED_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if seen.is_power_of_two() {
            tracing::warn!(
                overlapped_reads = seen,
                len = byte_len,
                dst = format_args!("{dst_addr:#x}"),
                "files: overlapped ReadFile returned ERROR_IO_PENDING; GPU dirty notification ran before completion"
            );
        }
    }
    pegasus_gpu::kernel_wrote(dst_addr, dst_len);
    // SAFETY: restores the exact Win32 last-error code produced by `ReadFile`.
    unsafe { SetLastError(win32_err) };
    ok
}

const FREAD_STAGING_LIMIT: usize = 1 << 20;

fn copy_staged_fread(
    host_fread: extern "C" fn(*mut u8, usize, usize, CrtStream) -> usize,
    dst: *mut u8,
    elem_size: usize,
    total_bytes: usize,
    stream: CrtStream,
    staging: &mut Vec<u8>,
) -> usize {
    let chunk_cap = total_bytes.min(FREAD_STAGING_LIMIT);
    if staging.len() < chunk_cap {
        let needed = chunk_cap - staging.len();
        if staging.capacity() < chunk_cap {
            staging.reserve_exact(needed);
        }
        staging.resize(chunk_cap, 0);
    }
    let mut copied = 0usize;
    while copied < total_bytes {
        let chunk_len = (total_bytes - copied).min(FREAD_STAGING_LIMIT);
        let bytes_read = host_fread(staging.as_mut_ptr(), 1, chunk_len, stream);
        if bytes_read != 0 {
            let target_addr = (dst as usize).wrapping_add(copied);
            pegasus_gpu::kernel_write_begins(target_addr, bytes_read);
            // SAFETY: caller owns `total_bytes` writable bytes starting at `dst`, and `copied + bytes_read <= total_bytes`.
            unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dst.add(copied), bytes_read) };
            pegasus_gpu::kernel_wrote(target_addr, bytes_read);
            copied += bytes_read;
        }
        if bytes_read < chunk_len {
            break;
        }
    }
    if staging.capacity() > FREAD_STAGING_LIMIT {
        staging.clear();
        staging.shrink_to(FREAD_STAGING_LIMIT);
    }
    copied / elem_size
}

/// Routes UCRT `fread` through a reusable per-thread staging buffer so writes
/// into guarded GPU-watched memory happen from user mode rather than failing
/// inside kernel `ReadFile`.
pub extern "C" fn fread(buffer: *mut u8, size: usize, count: usize, stream: CrtStream) -> usize {
    let host_fread =
        host!("ucrtbase.dll", "fread": extern "C" fn(*mut u8, usize, usize, CrtStream) -> usize);
    let total_bytes = size.saturating_mul(count);
    if buffer.is_null() || total_bytes == 0 {
        return host_fread(buffer, size, count, stream);
    }
    thread_local! {
        static FREAD_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    let run_fallback = || {
        let mut temp = vec![0u8; total_bytes.min(FREAD_STAGING_LIMIT)];
        copy_staged_fread(host_fread, buffer, size, total_bytes, stream, &mut temp)
    };
    match FREAD_SCRATCH.try_with(|slot| match slot.try_borrow_mut() {
        Ok(mut staging_buf) => Some(copy_staged_fread(
            host_fread,
            buffer,
            size,
            total_bytes,
            stream,
            &mut staging_buf,
        )),
        Err(_) => None,
    }) {
        Ok(Some(items)) => items,
        _ => run_fallback(),
    }
}

pub extern "C" fn fopen(path: *const c_char, mode: *const c_char) -> CrtStream {
    if let Some(wide_path) = resolve_narrow_path(path) {
        let wide_mode = widen_ascii_cstr(mode);
        let host_w = host!(
            "ucrtbase.dll",
            "_wfopen": extern "C" fn(*const u16, *const u16) -> CrtStream
        );
        return host_w(wide_path.as_ptr(), wide_mode.as_ptr());
    }
    let host_a = host!(
        "ucrtbase.dll",
        "fopen": extern "C" fn(*const c_char, *const c_char) -> CrtStream
    );
    host_a(path, mode)
}

pub extern "C" fn fopen_s(
    out_stream: *mut CrtStream,
    path: *const c_char,
    mode: *const c_char,
) -> i32 {
    if let Some(wide_path) = resolve_narrow_path(path) {
        let wide_mode = widen_ascii_cstr(mode);
        let host_w = host!(
            "ucrtbase.dll",
            "_wfopen_s": extern "C" fn(*mut CrtStream, *const u16, *const u16) -> i32
        );
        return host_w(out_stream, wide_path.as_ptr(), wide_mode.as_ptr());
    }
    let host_a = host!(
        "ucrtbase.dll",
        "fopen_s": extern "C" fn(*mut CrtStream, *const c_char, *const c_char) -> i32
    );
    host_a(out_stream, path, mode)
}

// `_open(path, oflag[, pmode])` passes the optional 3rd integer in r8 on Win64.
crt_ansi_shim!(_open -> "_wopen"(path: *const c_char, oflag: i32, pmode: i32) -> i32);
crt_wide_shim!(_wopen(path: *const u16, oflag: i32, pmode: i32) -> i32);
crt_wide_shim!(_wstat64(path: *const u16, stat_buf: *mut c_void) -> i32);
crt_ansi_shim!(_stat64i32 -> "_wstat64i32"(path: *const c_char, stat_buf: *mut c_void) -> i32);
crt_ansi_shim!(remove -> "_wremove"(path: *const c_char) -> i32);
crt_wide_shim!(_wchmod(path: *const u16, mode: i32) -> i32);
crt_wide_shim!(_wutime64(path: *const u16, times_buf: *mut c_void) -> i32);

// === MSVC C++ Standard Library (`msvcp140.dll` `std::_Fiopen`) ===

const MSVCP_FIOPEN_CHAR: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z";
const MSVCP_FIOPEN_WCHAR: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z";

extern "C" fn fiopen_wchar(path: *const u16, open_mode: i32, prot_flags: i32) -> CrtStream {
    let translated = resolve_wide_path(path);
    let host_fn = host!(
        "msvcp140.dll",
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> CrtStream
    );
    host_fn(translated.as_ptr(), open_mode, prot_flags)
}

extern "C" fn fiopen_char(path: *const c_char, open_mode: i32, prot_flags: i32) -> CrtStream {
    if let Some(wide_path) = resolve_narrow_path(path) {
        let host_w = host!(
            "msvcp140.dll",
            "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> CrtStream
        );
        return host_w(wide_path.as_ptr(), open_mode, prot_flags);
    }
    let host_a = host!(
        "msvcp140.dll",
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z": extern "C" fn(*const c_char, i32, i32) -> CrtStream
    );
    host_a(path, open_mode, prot_flags)
}

pub(crate) fn module() -> HleModule {
    const FILES_DLLS: &[&str] = &[
        "api-ms-win-core-file-*",
        "api-ms-win-core-processenvironment-*",
        "api-ms-win-crt-filesystem-*",
        "api-ms-win-crt-stdio-*",
        "api-ms-win-crt-time-*",
        "kernel32.dll",
        "kernelbase.dll",
        "msvcp140.dll",
        "ucrtbase.dll",
    ];
    let exports = vec![
        hle_export!(CreateDirectoryW),
        hle_export!(CreateFile2),
        hle_export!(CreateFileA),
        hle_export!(CreateFileW),
        hle_export!(DeleteFileA),
        hle_export!(DeleteFileW),
        hle_export!(FindFirstFileExW),
        hle_export!(FindFirstFileW),
        hle_export!(GetDiskFreeSpaceExW),
        hle_export!(GetDiskFreeSpaceW),
        hle_export!(GetFileAttributesA),
        hle_export!(GetFileAttributesExW),
        hle_export!(GetFileAttributesW),
        hle_export!(MoveFileExW),
        hle_export!(ReadFile),
        hle_export!(RemoveDirectoryW),
        hle_export!(SetCurrentDirectoryA),
        hle_export!(SetFileAttributesW),
        hle_export!(_open),
        hle_export!(_stat64i32),
        hle_export!(_wchmod),
        hle_export!(_wfopen),
        hle_export!(_wfopen_s),
        hle_export!(_wfsopen),
        hle_export!(_wopen),
        hle_export!(_wstat64),
        hle_export!(_wutime64),
        hle_export!(fopen),
        hle_export!(fopen_s),
        hle_export!(fread),
        hle_export!(remove),
        HleExport {
            name: MSVCP_FIOPEN_CHAR,
            address: fiopen_char as *const () as usize,
        },
        HleExport {
            name: MSVCP_FIOPEN_WCHAR,
            address: fiopen_wchar as *const () as usize,
        },
    ];
    HleModule {
        name: "files",
        dlls: FILES_DLLS,
        exports,
    }
}

// Virtual drive mounting, verbatim path normalization, and Pass 14A TTDB shadow guard tests.
#[cfg(test)]
mod vfs_tests {
    use super::*;

    fn encode_wide(text: &str) -> Vec<u16> {
        text.encode_utf16().collect()
    }

    fn decode_zwide(units: &[u16]) -> String {
        assert_eq!(
            units.last().copied(),
            Some(0),
            "output must be NUL-terminated"
        );
        String::from_utf16_lossy(&units[..units.len() - 1])
    }

    #[test]
    fn only_existing_read_handles_may_shadow_ttdb() {
        const READ: u32 = 0x8000_0000;
        assert!(read_only_open(READ, 3, 0x4000_0000));
        for access in [0, 0x4000_0000, READ | 2, READ | 0x10000, 0x1000_0000] {
            assert!(!read_only_open(access, 3, 0));
        }
        for mode in [1, 2, 4, 5] {
            assert!(!read_only_open(READ, mode, 0));
        }
        assert!(!read_only_open(READ, 3, 0x0400_0000));
    }

    #[test]
    fn ttdb_shadow_requires_exact_mounted_relative_path() {
        let root = std::env::temp_dir().join(format!("pegasus-ttdb-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let folder = root.join(r"mods\vfs\data\ttdb\lighting");
        std::fs::create_dir_all(&folder).unwrap();
        let lookup = |path| ttdb_override(&root, &encode_wide(path));
        let asset = folder.join("probe.ttpf");
        let request = r"G:\data\ttdb\lighting\probe.ttpf";
        assert!(lookup(request).is_none());
        std::fs::write(&asset, b"synthetic").unwrap();
        std::fs::write(folder.join("probe.rpf"), b"synthetic").unwrap();
        std::fs::create_dir(folder.join("folder.ttpf")).unwrap();
        for path in [
            request,
            "g:/DATA/ttdb/lighting/probe.TTPF",
            r"\\?\G:\data\ttdb\lighting\probe.ttpf",
        ] {
            let resolved = decode_zwide(&lookup(path).unwrap());
            assert_eq!(
                std::fs::canonicalize(resolved).unwrap(),
                asset.canonicalize().unwrap()
            );
        }
        for path in [
            r"T:\data\ttdb\lighting\probe.ttpf",
            r"G:data\ttdb\lighting\probe.ttpf",
            r"G:\data\ttdb\lighting\probe.rpf",
            r"G:\data\ttdb\lighting\folder.ttpf",
            r"G:\data\ttdb\lighting\..\lighting\probe.ttpf",
            r"G:\data\ttdb\lighting\.\probe.ttpf",
            r"G:\data\ttdb\lighting\\probe.ttpf",
            r"G:\data\ttdb\lighting\probe.ttpf:stream.ttpf",
            r"G:\data\ttdb\lighting\NUL.ttpf",
            r"G:\data\ttdb\other\probe.ttpf",
        ] {
            assert!(lookup(path).is_none(), "{path}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn standard_and_relative_drive_assembly() {
        let folder = MountRoot::from_utf16_units(encode_wide(r"D:\PegasusTitle\Game"));
        assert_eq!(
            decode_zwide(&folder.assemble_zutf16(false, &encode_wide(r"\assets\world.rpf"))),
            r"D:\PegasusTitle\Game\assets\world.rpf"
        );
        assert_eq!(
            decode_zwide(&folder.assemble_zutf16(false, &encode_wide("world.rpf"))),
            r"D:\PegasusTitle\Game\world.rpf"
        );
        assert_eq!(
            decode_zwide(&folder.assemble_zutf16(false, &encode_wide(""))),
            r"D:\PegasusTitle\Game\"
        );

        let drive_only = MountRoot::from_utf16_units(encode_wide(r"E:\"));
        assert_eq!(
            decode_zwide(&drive_only.assemble_zutf16(false, &encode_wide("boot.bin"))),
            r"E:\boot.bin"
        );
        assert_eq!(
            decode_zwide(&drive_only.assemble_zutf16(false, &encode_wide(r"\boot.bin"))),
            r"E:\boot.bin"
        );
    }

    #[test]
    fn verbatim_unc_bare_drive_and_dotdot_clamping() {
        let already_verbatim = MountRoot::from_utf16_units(encode_wide(r"\\?\D:\Title"));
        assert_eq!(
            decode_zwide(&already_verbatim.assemble_zutf16(true, &encode_wide(r"\x/y\z.dat"))),
            r"\\?\D:\Title\x\y\z.dat"
        );

        let unc_share = MountRoot::from_utf16_units(encode_wide(r"\\nas\games\Title"));
        assert_eq!(
            decode_zwide(&unc_share.assemble_zutf16(true, &encode_wide(r"\pack\0.rpf"))),
            r"\\?\UNC\nas\games\Title\pack\0.rpf"
        );

        let bare_drive = MountRoot::from_utf16_units(encode_wide(r"F:\"));
        assert_eq!(
            decode_zwide(&bare_drive.assemble_zutf16(true, &encode_wide(""))),
            r"\\?\F:\"
        );
        assert_eq!(
            decode_zwide(&bare_drive.assemble_zutf16(true, &encode_wide(r"\"))),
            r"\\?\F:\"
        );

        let base = MountRoot::from_utf16_units(encode_wide(r"C:\Root\Pkg"));
        assert_eq!(
            decode_zwide(&base.assemble_zutf16(true, &encode_wide(r"\one\..\two/./three"))),
            r"\\?\C:\Root\Pkg\two\three"
        );
        assert_eq!(
            decode_zwide(&base.assemble_zutf16(true, &encode_wide(r"\..\..\..\clamped"))),
            r"\\?\C:\Root\Pkg\clamped"
        );
    }

    #[test]
    fn verbatim_promotion_triggers_at_exact_max_path_boundary() {
        let base = MountRoot::from_utf16_units(encode_wide(r"C:\Games\Title"));
        let sep_len = 1usize;
        let fill_len = MAX_STANDARD_PATH_LEN - base.canonical.len() - sep_len;
        let leaf = "x".repeat(fill_len);
        let at_limit = decode_zwide(&base.assemble_zutf16(false, &encode_wide(&leaf)));
        assert_eq!(at_limit, format!(r"\\?\C:\Games\Title\{leaf}"));

        let below_leaf = "x".repeat(fill_len - 1);
        let below_limit = decode_zwide(&base.assemble_zutf16(false, &encode_wide(&below_leaf)));
        assert_eq!(below_limit, format!(r"C:\Games\Title\{below_leaf}"));
    }

    #[test]
    fn volume_root_extraction_handles_standard_and_verbatim_paths() {
        let std_z = encode_wide("C:\\Games\\Title\0");
        assert_eq!(
            extract_volume_root(&std_z).map(|v| decode_zwide(&v)),
            Some(r"C:\".to_owned())
        );
        let verb_z = encode_wide("\\\\?\\E:\\Folder\\Sub\0");
        assert_eq!(
            extract_volume_root(&verb_z).map(|v| decode_zwide(&v)),
            Some(r"E:\".to_owned())
        );
        let unc_z = encode_wide("\\\\?\\UNC\\srv\\share\0");
        assert_eq!(extract_volume_root(&unc_z), None);
    }

    #[test]
    fn registry_mount_fixed_resolves_wide_and_narrow_and_skips_unmounted() {
        let local = VirtualDriveRegistry {
            active_mask: AtomicU32::new(0),
            slots: RwLock::new([const { None }; 26]),
        };
        local.mount_fixed('Q', Path::new(r"C:\PegasusSandbox"));

        assert!(
            local
                .resolve_utf16(&encode_wide(r"A:\Windows\win.ini"))
                .is_none()
        );
        let wide_res = local
            .resolve_utf16(&encode_wide(r"q:\content\data.rpf"))
            .expect("lowercase virtual drive resolves");
        assert_eq!(
            decode_zwide(&wide_res),
            r"C:\PegasusSandbox\content\data.rpf"
        );

        let host_cstr = std::ffi::CString::new(r"A:\Windows\win.ini").unwrap();
        assert!(local.resolve_ansi(host_cstr.as_ptr()).is_none());

        let virt_cstr = std::ffi::CString::new(r"Q:\content\data.rpf").unwrap();
        let narrow_res = local
            .resolve_ansi(virt_cstr.as_ptr())
            .expect("mounted narrow path resolves");
        assert_eq!(
            decode_zwide(&narrow_res),
            r"C:\PegasusSandbox\content\data.rpf"
        );
    }

    #[test]
    fn ttpf_suffix_runtime_root_and_reparse_tags_are_classified_cleanly() {
        assert!(has_ttpf_suffix_utf16(&encode_wide(r"G:\data\ttdb\a.ttpf")));
        assert!(has_ttpf_suffix_utf16(&encode_wide(r"G:\data\ttdb\A.TTPF")));
        assert!(!has_ttpf_suffix_utf16(&encode_wide(r"G:\data\world.rpf")));
        assert!(!has_ttpf_suffix_utf16(&encode_wide("ttpf")));

        assert_eq!(
            runtime_root_from_exe(Path::new(r"C:\PegasusVI\bin\pegasus.exe")),
            Some(std::path::PathBuf::from(r"C:\PegasusVI"))
        );
        assert_eq!(
            runtime_root_from_exe(Path::new(r"C:\PegasusVI\BIN\pegasus.exe")),
            Some(std::path::PathBuf::from(r"C:\PegasusVI"))
        );
        assert_eq!(
            runtime_root_from_exe(Path::new(r"C:\PegasusVI\pegasus.exe")),
            Some(std::path::PathBuf::from(r"C:\PegasusVI"))
        );

        for allowed in [
            0x9000_001A,
            0x9000_101A,
            0x9000_601A,
            0x9000_F01A,
            0x9000_001C,
        ] {
            assert!(is_permitted_reparse_tag(allowed), "{allowed:#x}");
        }
        for rejected in [
            0xA000_0003,
            0xA000_000C,
            0xA000_001D,
            0x8000_001B,
            0x9000_0000,
        ] {
            assert!(!is_permitted_reparse_tag(rejected), "{rejected:#x}");
        }
    }
}
