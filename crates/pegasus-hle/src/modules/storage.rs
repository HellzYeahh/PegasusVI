//! Persistent Local Storage (`XPersistentLocalStorage`) runtime provider.
//!
//! Maps each title's configured host storage directory (`runtime::Title::storage`)
//! onto a virtual console drive root via `modules::files::mount`, accounts used
//! bytes against the title's manifest quota, and caps writable space by host
//! volume availability.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::{self, null_mut};

use super::xasync::{self, AsyncBlock, E_ABORT};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, S_OK, VtableBuilder, put, put_string,
};
use crate::runtime;

pub const PROVIDER: Guid = Guid::from_groups(
    0xf4fa_f4d4,
    0x2d04,
    0x4fce,
    0xb3e0,
    [0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84],
);

pub const IID: Guid = Guid::from_groups(
    0xd294_11df,
    0x0794,
    0x4553,
    0x8b27,
    [0x95, 0xfc, 0x02, 0xd0, 0xf7, 0x5d],
);

/// Retail 2026 interface GUID sharing slots `0x18..=0x38`.
pub const IID_2026: Guid = Guid::from_groups(
    0x41a4_e10c,
    0x5a7e,
    0x41d9,
    0x8c37,
    [0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6],
);

pub static OBJECT: Object = Object::new("persistent local storage", &VTABLE);
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

type This = *const Object;

/// Binary-compatible `XPersistentLocalStorageSpaceInfo` (`32` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SpaceInfo {
    /// Bytes immediately writable (bounded by both quota and host free space).
    pub available_free_bytes: u64,
    /// Bytes remaining inside the title's declared quota.
    pub total_free_bytes: u64,
    /// Bytes currently occupied under the storage root.
    pub used_bytes: u64,
    /// Declared quota ceiling.
    pub total_quota_bytes: u64,
}
const _: () = assert!(size_of::<SpaceInfo>() == 32);

impl SpaceInfo {
    fn compute(quota_total: u64, occupied: u64, host_available: u64) -> Self {
        let quota_remaining = quota_total.saturating_sub(occupied);
        Self {
            available_free_bytes: host_available.min(quota_remaining),
            total_free_bytes: quota_remaining,
            used_bytes: occupied,
            total_quota_bytes: quota_total,
        }
    }

    fn evaluate_prompt(&self, requested_bytes: u64) -> HRESULT {
        if requested_bytes <= self.total_free_bytes {
            S_OK
        } else {
            E_ABORT
        }
    }
}

/// Returns free bytes available to the caller on the host volume hosting `dir`,
/// falling back to `u64::MAX` when the OS query fails.
pub(crate) fn disk_free(dir: &Path) -> u64 {
    let wide_path: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut free_for_caller = 0u64;
    // SAFETY: `wide_path` is NUL-terminated UTF-16 and `free_for_caller` is valid writable storage.
    let succeeded = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            wide_path.as_ptr(),
            &mut free_for_caller,
            null_mut(),
            null_mut(),
        )
    };
    if succeeded != 0 {
        free_for_caller
    } else {
        u64::MAX
    }
}

/// Sums regular file sizes under `root` iteratively, skipping unreadable entries.
fn measure_directory_tree(root: &Path) -> u64 {
    let mut queue: Vec<PathBuf> = vec![root.to_path_buf()];
    let mut total_bytes = 0u64;

    while let Some(dir) = queue.pop() {
        let Ok(listing) = fs::read_dir(dir) else {
            continue;
        };
        for item in listing.flatten() {
            let Ok(meta) = item.metadata() else {
                continue;
            };
            if meta.is_dir() {
                queue.push(item.path());
            } else {
                total_bytes = total_bytes.saturating_add(meta.len());
            }
        }
    }
    total_bytes
}

/// Resolves the virtual drive root (`"<DRIVE>:\\"`) for the active title's storage folder.
fn mounted_storage_root() -> Option<String> {
    let host_dir = runtime::title().storage;
    if host_dir.as_os_str().is_empty() {
        return None;
    }
    let drive_letter = super::files::mount(&host_dir)?;
    Some(format!("{drive_letter}:\\"))
}

fn current_space_info() -> SpaceInfo {
    let cfg = runtime::title();
    let occupied = measure_directory_tree(&cfg.storage);
    let host_free = disk_free(&cfg.storage);
    SpaceInfo::compute(cfg.storage_bytes, occupied, host_free)
}

static PROMPT_TAG: u8 = 0;

fn prompt_identity() -> *const c_void {
    ptr::from_ref(&PROMPT_TAG).cast()
}

extern "system" fn get_path_size(_: This, out_size: *mut usize) -> HRESULT {
    match mounted_storage_root() {
        Some(root) => put(out_size, root.len() + 1),
        None => NOT_SUPPORTED,
    }
}

/// Xbox contract returns `E_FAIL` when the supplied path buffer is too short.
extern "system" fn get_path(
    _: This,
    buffer_size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    let Some(root) = mounted_storage_root() else {
        return NOT_SUPPORTED;
    };
    if buffer_size <= root.len() {
        return E_FAIL;
    }
    put_string(&root, buffer_size, buffer, used)
}

extern "system" fn get_space_info(_: This, out_info: *mut SpaceInfo) -> HRESULT {
    put(out_info, current_space_info())
}

extern "system" fn prompt_for_space_async(
    _: This,
    requested_bytes: u64,
    block: *mut AsyncBlock,
) -> HRESULT {
    let status = current_space_info().evaluate_prompt(requested_bytes);
    xasync::finished(block, prompt_identity(), status)
}

extern "system" fn prompt_for_space_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::XAsyncGetResult(block, prompt_identity(), 0, null_mut(), null_mut())
}

static VTABLE: Methods<8> = VtableBuilder::<8>::with_iunknown()
    .bind(0x18, get_path_size as *const ())
    .bind(0x20, get_path as *const ())
    .bind(0x28, get_space_info as *const ())
    .bind(0x30, prompt_for_space_async as *const ())
    .bind(0x38, prompt_for_space_result as *const ())
    .finish();

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null;

    #[test]
    fn tree_measurement_counts_nested_files_and_ignores_missing_dirs() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!("pegasus-pls-{}-{stamp}", std::process::id()));
        fs::create_dir(&root).unwrap();
        assert_eq!(measure_directory_tree(&root.join("missing")), 0);
        fs::create_dir_all(root.join("sub/deep")).unwrap();
        fs::write(root.join("sub/deep/blob.bin"), b"1234").unwrap();
        fs::write(root.join("index.dat"), b"xy").unwrap();
        assert_eq!(measure_directory_tree(&root), 6);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn space_info_separates_quota_remaining_from_host_volume_limit() {
        let capped = SpaceInfo::compute(200, 50, 20);
        assert_eq!(capped.total_quota_bytes, 200);
        assert_eq!(capped.used_bytes, 50);
        assert_eq!(capped.total_free_bytes, 150);
        assert_eq!(capped.available_free_bytes, 20);
        assert_eq!(capped.evaluate_prompt(150), S_OK);
        assert_eq!(capped.evaluate_prompt(151), E_ABORT);

        let plenty_host = SpaceInfo::compute(200, 50, u64::MAX);
        assert_eq!(plenty_host.available_free_bytes, 150);

        let oversubscribed = SpaceInfo::compute(64, 96, 1024);
        assert_eq!(oversubscribed.total_free_bytes, 0);
        assert_eq!(oversubscribed.available_free_bytes, 0);
        assert_eq!(oversubscribed.evaluate_prompt(0), S_OK);
        assert_eq!(oversubscribed.evaluate_prompt(1), E_ABORT);
    }

    #[test]
    fn prompt_async_round_trip_honors_identity() {
        let mut block = AsyncBlock {
            queue: null(),
            context: null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(prompt_for_space_async(&OBJECT, 0, &mut block), S_OK);
        assert_eq!(prompt_for_space_result(&OBJECT, &mut block), S_OK);
    }
}
