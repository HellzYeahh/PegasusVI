//! Offline `XPackage` runtime provider.
//!
//! Presents the active title installation as a single fully installed,
//! immediately launchable package backed by the executable's directory, with no
//! additional content or add-on packages mounted or installable offline.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

use super::xasync::{self, AsyncBlock};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, VtableBuilder, put, put_string, text, token,
};
use crate::runtime;

pub const PROVIDER: Guid = Guid::from_groups(
    0xaf40_6016,
    0xe850,
    0x4aa8,
    0xa88d,
    [0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e],
);

/// Retail 2026 interface GUID spanning slots `0x18..=0x138`.
pub const IID_2026: Guid = Guid::from_groups(
    0x0b9d_556e,
    0xab70,
    0x43f4,
    0xbaa0,
    [0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40],
);

pub static OBJECT: Object = Object::new("package", &VTABLE);
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID_2026, &OBJECT)];

/// `E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER`: package identifier cannot be resolved.
pub const NO_PACKAGE: HRESULT = 0x8924_5208_u32 as i32;

const CHUNK_AVAILABILITY_READY: u32 = 0;

/// Returns the title's 8-hex-digit uppercase package identifier.
pub fn identifier() -> String {
    format!("{:08X}", runtime::title().id)
}

/// Binary-compatible `XPackageInstallationProgress` (`32` bytes with padding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Progress {
    pub total_size_bytes: u64,
    pub installed_size_bytes: u64,
    pub launch_size_bytes: u64,
    pub is_launchable: bool,
    pub is_completed: bool,
}
const _: () = assert!(size_of::<Progress>() == 32);

impl Progress {
    const fn finished(total_size_bytes: u64) -> Self {
        Self {
            total_size_bytes,
            installed_size_bytes: total_size_bytes,
            launch_size_bytes: total_size_bytes,
            is_launchable: true,
            is_completed: true,
        }
    }
}

/// Lazily computed immutable snapshot representing the title's local installation.
struct LocalInstallation {
    cached_progress: OnceLock<Progress>,
}

impl LocalInstallation {
    const fn new() -> Self {
        Self {
            cached_progress: OnceLock::new(),
        }
    }

    fn monitor_handle(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }

    fn snapshot(&self) -> Progress {
        *self.cached_progress.get_or_init(|| {
            let exe_path = runtime::main_image().and_then(runtime::image_path);
            let total = exe_path
                .as_deref()
                .and_then(Path::parent)
                .map_or(0, sum_package_tree);
            Progress::finished(total)
        })
    }
}

static LOCAL_INSTALL: LocalInstallation = LocalInstallation::new();

fn sum_package_tree(root: &Path) -> u64 {
    let mut pending: Vec<PathBuf> = vec![root.to_path_buf()];
    let mut accumulated = 0u64;

    while let Some(folder) = pending.pop() {
        let Ok(read_dir) = fs::read_dir(folder) else {
            continue;
        };
        for entry in read_dir.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                pending.push(entry.path());
            } else {
                accumulated = accumulated.saturating_add(meta.len());
            }
        }
    }
    accumulated
}

/// Returns `true` when `raw_id` matches the active title's package identifier exactly.
pub(super) fn is_ours(raw_id: *const c_char) -> bool {
    if raw_id.is_null() {
        return false;
    }
    // SAFETY: Caller supplies a NUL-terminated UTF-8/ASCII package identifier string.
    let candidate = unsafe { CStr::from_ptr(raw_id) };
    candidate.to_bytes() == identifier().as_bytes()
}

/// Enforces package-identifier validation prior to touching caller outputs.
fn require_local_package(raw_id: *const c_char, on_match: impl FnOnce() -> HRESULT) -> HRESULT {
    if !is_ours(raw_id) {
        return NO_PACKAGE;
    }
    on_match()
}

#[repr(u8)]
enum PackageAsyncOp {
    InstallChunks,
    MountPackage,
}

static OP_INSTALL_CHUNKS: PackageAsyncOp = PackageAsyncOp::InstallChunks;
static OP_MOUNT_PACKAGE: PackageAsyncOp = PackageAsyncOp::MountPackage;

impl PackageAsyncOp {
    fn tag(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }
}

type This = *const Object;

extern "system" fn get_current_package_id(_: This, buffer_size: usize, buffer: *mut u8) -> HRESULT {
    put_string(&identifier(), buffer_size, buffer, ptr::null_mut())
}

extern "system" fn is_packaged_process(_: This) -> bool {
    true
}

extern "system" fn create_installation_monitor(
    _: This,
    package_id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
    _minimum_update_interval_ms: u32,
    _queue: *const c_void,
    out_monitor: *mut *const c_void,
) -> HRESULT {
    require_local_package(package_id, || {
        put(out_monitor, LOCAL_INSTALL.monitor_handle())
    })
}

extern "system" fn close_installation_monitor(_: This, _monitor: *const c_void) {}

extern "system" fn get_installation_progress(
    _: This,
    _monitor: *const c_void,
    out_progress: *mut Progress,
) {
    let _ = put(out_progress, LOCAL_INSTALL.snapshot());
}

extern "system" fn register_progress_changed(
    _: This,
    _monitor: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out_token: *mut u64,
) -> HRESULT {
    put(out_token, token())
}

extern "system" fn find_chunk_availability(
    _: This,
    package_id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
    out_availability: *mut u32,
) -> HRESULT {
    require_local_package(package_id, || {
        put(out_availability, CHUNK_AVAILABILITY_READY)
    })
}

extern "system" fn change_chunk_install_order(
    _: This,
    package_id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
) -> HRESULT {
    require_local_package(package_id, || S_OK)
}

extern "system" fn install_chunks_async(
    _: This,
    package_id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
    _minimum_update_interval_ms: u32,
    _suppress_user_confirmation: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    let outcome = if is_ours(package_id) {
        Ok(xasync::bytes(LOCAL_INSTALL.monitor_handle()))
    } else {
        Err(NO_PACKAGE)
    };
    xasync::finished_with(block, OP_INSTALL_CHUNKS.tag(), outcome)
}

extern "system" fn install_chunks_result(
    _: This,
    block: *mut AsyncBlock,
    out_monitor: *mut *const c_void,
) -> HRESULT {
    xasync::result(block, OP_INSTALL_CHUNKS.tag(), out_monitor)
}

extern "system" fn estimate_download_size(
    _: This,
    package_id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
    out_download_bytes: *mut u64,
    out_should_confirm: *mut bool,
) -> HRESULT {
    require_local_package(package_id, || {
        let _ = put(out_should_confirm, false);
        put(out_download_bytes, 0)
    })
}

extern "system" fn uninstall_chunks(
    _: This,
    package_id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
) -> HRESULT {
    require_local_package(package_id, || S_OK)
}

extern "system" fn get_mount_path(
    _: This,
    _mount_handle: *const c_void,
    _path_size: usize,
    _path: *mut u8,
) -> HRESULT {
    xasync::E_INVALIDARG
}

extern "system" fn close_mount_handle(_: This, _mount_handle: *const c_void) {}

extern "system" fn uninstall_package(_: This, package_id: *const c_char) -> bool {
    tracing::debug!(
        package_id = text(package_id).unwrap_or_default(),
        "xpackage uninstall denied offline"
    );
    false
}

extern "system" fn mount_with_ui_async(
    _: This,
    package_id: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    tracing::debug!(
        id = text(package_id).unwrap_or_default(),
        "xpackage mount denied: external package unavailable offline"
    );
    xasync::finished(block, OP_MOUNT_PACKAGE.tag(), NO_PACKAGE)
}

extern "system" fn mount_with_ui_result(
    _: This,
    block: *mut AsyncBlock,
    out_mount: *mut *const c_void,
) -> HRESULT {
    xasync::result(block, OP_MOUNT_PACKAGE.tag(), out_mount)
}

extern "system" fn enumerate_packages(
    _: This,
    pkg_kind: u32,
    _enum_scope: u32,
    _user_ctx: *mut c_void,
    _enum_cb: *const c_void,
) -> HRESULT {
    tracing::debug!(kind = pkg_kind, "xpackage enumerate returned empty list");
    S_OK
}

static VTABLE: Methods<40> = VtableBuilder::<40>::with_iunknown()
    .bind(0x18, get_current_package_id as *const ())
    .bind(0x20, is_packaged_process as *const ())
    .bind(0x28, create_installation_monitor as *const ())
    .bind(0x30, close_installation_monitor as *const ())
    .bind(0x38, get_installation_progress as *const ())
    .bind(0x48, register_progress_changed as *const ())
    .bind(0x60, find_chunk_availability as *const ())
    .bind(0x70, change_chunk_install_order as *const ())
    .bind(0x80, install_chunks_async as *const ())
    .bind(0x88, install_chunks_result as *const ())
    .bind(0x90, estimate_download_size as *const ())
    .bind(0x98, uninstall_chunks as *const ())
    .bind(0xc8, get_mount_path as *const ())
    .bind(0xd0, close_mount_handle as *const ())
    .bind(0x110, uninstall_package as *const ())
    .bind(0x128, mount_with_ui_async as *const ())
    .bind(0x130, mount_with_ui_result as *const ())
    .bind(0x138, enumerate_packages as *const ())
    .finish();

#[cfg(test)]
mod offline_contract {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn completed_progress_snapshot_and_unique_listener_tokens() {
        let snap = Progress::finished(4096);
        assert_eq!(snap.total_size_bytes, 4096);
        assert_eq!(snap.installed_size_bytes, 4096);
        assert_eq!(snap.launch_size_bytes, 4096);
        assert!(snap.is_launchable);
        assert!(snap.is_completed);

        let mut first = 0u64;
        let mut second = 0u64;
        assert_eq!(
            register_progress_changed(
                null(),
                LOCAL_INSTALL.monitor_handle(),
                null_mut(),
                null(),
                &mut first
            ),
            S_OK
        );
        assert_eq!(
            register_progress_changed(
                null(),
                LOCAL_INSTALL.monitor_handle(),
                null_mut(),
                null(),
                &mut second
            ),
            S_OK
        );
        assert_ne!(first, second);
    }

    #[test]
    fn only_active_package_resolves_monitor_and_async_install() {
        let local_id = std::ffi::CString::new(identifier()).unwrap();
        let mut monitor = null();
        assert_eq!(
            create_installation_monitor(
                null(),
                local_id.as_ptr(),
                0,
                null(),
                0,
                null(),
                &mut monitor
            ),
            S_OK
        );
        assert_eq!(monitor, LOCAL_INSTALL.monitor_handle());

        let mut confirm = true;
        let mut bytes = 99u64;
        assert_eq!(
            estimate_download_size(
                null(),
                c"nonexistent".as_ptr(),
                0,
                null(),
                &mut bytes,
                &mut confirm
            ),
            NO_PACKAGE
        );
        assert!(confirm);
        assert_eq!(bytes, 99);

        assert_eq!(
            estimate_download_size(
                null(),
                local_id.as_ptr(),
                0,
                null(),
                null_mut(),
                &mut confirm
            ),
            xasync::E_INVALIDARG
        );
        assert!(!confirm);

        let mut block = AsyncBlock {
            queue: null(),
            context: null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let mut handle = null();
        assert_eq!(
            install_chunks_async(null(), local_id.as_ptr(), 0, null(), 0, false, &mut block),
            S_OK
        );
        assert_eq!(
            mount_with_ui_result(null(), &mut block, &mut handle),
            xasync::E_INVALIDARG
        );
        assert_eq!(install_chunks_result(null(), &mut block, &mut handle), S_OK);
        assert_eq!(handle, monitor);

        assert_eq!(
            install_chunks_async(null(), null(), 0, null(), 0, true, &mut block),
            S_OK
        );
        assert_eq!(
            install_chunks_result(null(), &mut block, &mut handle),
            NO_PACKAGE
        );

        assert_eq!(
            mount_with_ui_async(null(), local_id.as_ptr(), &mut block),
            S_OK
        );
        assert_eq!(
            mount_with_ui_result(null(), &mut block, &mut handle),
            NO_PACKAGE
        );
        assert_eq!(handle, monitor);
        assert!(!uninstall_package(null(), local_id.as_ptr()));
    }
}
