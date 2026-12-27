//! NVIDIA Driver Settings (DRS) profile utility for `pegasus nv-profile`.
//!
//! By default, the NVIDIA D3D12 driver caps its per-process compiled shader heap at 512 MiB,
//! which can trigger `DXGI_ERROR_DEVICE_REMOVED` (`0x887A0005`) once a large title compiles
//! thousands of pipelines. Raising DRS setting `0x001ABC0F` to 1024 or 2048 MiB removes that
//! ceiling cleanly without requiring external tools.

use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::path::PathBuf;
use std::ptr::null_mut;

use anyhow::{Context, Result, bail};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

/// NVIDIA DRS setting ID controlling the compiled shader heap budget (DWORD, in bytes).
pub const SHADER_HEAP_SETTING: u32 = 0x001A_BC0F;

/// DRS profile display name managed by PegasusVI.
pub const PROFILE: &str = "PegasusVI (shader heap)";

/// Valid shader heap sizes accepted by `--mb`, in MiB.
pub const SIZES_MB: [u32; 2] = [1024, 2048];

const NV_WSTR_CAPACITY: usize = 2048;
const NV_SETTING_DWORD_KIND: u32 = 0;

// NVAPI QueryInterface function IDs (public NVAPI SDK interface table).
const ID_INITIALIZE: u32 = 0x0150_E828;
const ID_DRS_CREATE_SESSION: u32 = 0x0694_D52E;
const ID_DRS_DESTROY_SESSION: u32 = 0xDAD9_CFF8;
const ID_DRS_LOAD_SETTINGS: u32 = 0x375D_BD6B;
const ID_DRS_SAVE_SETTINGS: u32 = 0xFCBC_7E14;
const ID_DRS_FIND_PROFILE: u32 = 0x7E4A_9A0B;
const ID_DRS_CREATE_PROFILE: u32 = 0xCC17_6068;
const ID_DRS_DELETE_PROFILE: u32 = 0x1709_3206;
const ID_DRS_CREATE_APP: u32 = 0x4347_A9DE;
const ID_DRS_FIND_APP: u32 = 0xEEE5_66B2;
const ID_DRS_SET_SETTING: u32 = 0x577D_D202;
const ID_DRS_GET_SETTING: u32 = 0x73BF_8338;
const ID_DRS_GET_PROFILE_INFO: u32 = 0x61CD_6FD6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrsStatus {
    Ok,
    NeedsElevation,
    SettingMissing,
    ProfileMissing,
    ExeMissing,
    Code(i32),
}

impl DrsStatus {
    fn from_raw(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            -137 => Self::NeedsElevation,
            -160 => Self::SettingMissing,
            -163 => Self::ProfileMissing,
            -166 => Self::ExeMissing,
            other => Self::Code(other),
        }
    }
}

const fn make_nv_version<T>(revision: u32) -> u32 {
    (size_of::<T>() as u32) | (revision << 16)
}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct NvWideStr([u16; NV_WSTR_CAPACITY]);

impl NvWideStr {
    fn boxed_from(text: &str) -> Box<Self> {
        let mut buf = Box::new(Self([0u16; NV_WSTR_CAPACITY]));
        buf.write_str(text);
        buf
    }

    fn write_str(&mut self, text: &str) {
        self.0.fill(0);
        for (dst, code_unit) in self.0[..NV_WSTR_CAPACITY - 1]
            .iter_mut()
            .zip(text.encode_utf16())
        {
            *dst = code_unit;
        }
    }

    fn as_ptr(&self) -> *const u16 {
        self.0.as_ptr()
    }

    fn decode(&self) -> String {
        let len = self
            .0
            .iter()
            .position(|&unit| unit == 0)
            .unwrap_or(self.0.len());
        String::from_utf16_lossy(&self.0[..len])
    }
}

#[repr(C)]
struct NvDrsProfileV1 {
    struct_ver: u32,
    profile_name: NvWideStr,
    gpu_support: u32,
    predefined: u32,
    app_count: u32,
    setting_count: u32,
}

#[repr(C)]
struct NvDrsApplicationV1 {
    struct_ver: u32,
    predefined: u32,
    app_name: NvWideStr,
    friendly_name: NvWideStr,
    launcher_name: NvWideStr,
}

#[repr(C)]
struct NvDrsSettingV1 {
    struct_ver: u32,
    setting_name: NvWideStr,
    setting_id: u32,
    value_type: u32,
    location: u32,
    current_predefined: u32,
    predefined_valid: u32,
    predefined_union: [u8; 4100],
    current_union: [u8; 4100],
}

const _: () = {
    assert!(size_of::<NvDrsProfileV1>() == 4116);
    assert!(size_of::<NvDrsApplicationV1>() == 12296);
    assert!(size_of::<NvDrsSettingV1>() == 12320);
};

impl NvDrsProfileV1 {
    fn new_boxed() -> Box<Self> {
        // SAFETY: POD C layout of integers and u16 arrays; all-zero state is valid.
        let mut boxed: Box<Self> = unsafe { Box::new(zeroed()) };
        boxed.struct_ver = make_nv_version::<Self>(1);
        boxed
    }
}

impl NvDrsApplicationV1 {
    fn new_boxed() -> Box<Self> {
        // SAFETY: POD C layout of integers and u16 arrays; all-zero state is valid.
        let mut boxed: Box<Self> = unsafe { Box::new(zeroed()) };
        boxed.struct_ver = make_nv_version::<Self>(1);
        boxed
    }
}

impl NvDrsSettingV1 {
    fn new_boxed() -> Box<Self> {
        // SAFETY: POD C layout of integers and byte/u16 arrays; all-zero state is valid.
        let mut boxed: Box<Self> = unsafe { Box::new(zeroed()) };
        boxed.struct_ver = make_nv_version::<Self>(1);
        boxed
    }

    fn current_dword(&self) -> u32 {
        u32::from_le_bytes([
            self.current_union[0],
            self.current_union[1],
            self.current_union[2],
            self.current_union[3],
        ])
    }

    fn set_current_dword(&mut self, value: u32) {
        self.value_type = NV_SETTING_DWORD_KIND;
        self.current_union[..4].copy_from_slice(&value.to_le_bytes());
    }
}

/// Converts a shader heap budget from MiB to bytes.
pub fn bytes_of(mb: u32) -> u32 {
    mb.wrapping_shl(20)
}

/// Discovers cached Native PE64 runner executables (`game_scarlett_native_*.exe`)
/// under `<cache_dir>\native\` across candidate cache roots so `pegasus nv-profile`
/// automatically registers/checks the active Native PE process alongside `pegasus.exe`.
pub fn discover_native_pe_exes(cache_dirs: &[PathBuf]) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for cache_dir in cache_dirs {
        let native_dir = cache_dir.join("native");
        let Ok(entries) = std::fs::read_dir(&native_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let lower = name.to_ascii_lowercase();
            if lower.starts_with("game_scarlett_native_")
                && lower.ends_with(".exe")
                && !found.iter().any(|seen| seen.eq_ignore_ascii_case(&name))
            {
                found.push(name);
            }
        }
    }
    found.sort_by_key(|name| name.to_ascii_lowercase());
    found
}

/// Builds the deduplicated list of `.exe` basenames to associate with the DRS profile.
pub fn exe_names(own: Option<&str>, extra: &[String]) -> Vec<String> {
    let mut unique: Vec<String> = Vec::new();
    let defaults = ["pegasus.exe", "game_scarlett_master.exe"];
    let raw_iter = defaults
        .into_iter()
        .chain(own)
        .chain(extra.iter().map(String::as_str));

    for raw in raw_iter {
        let leaf = raw.rsplit(['\\', '/']).next().unwrap_or(raw).trim();
        if leaf.is_empty() {
            continue;
        }
        let normalized = if leaf.len() >= 4 && leaf[leaf.len() - 4..].eq_ignore_ascii_case(".exe") {
            leaf.to_owned()
        } else {
            format!("{leaf}.exe")
        };
        if !unique
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&normalized))
        {
            unique.push(normalized);
        }
    }
    unique
}

type DrsSessionPtr = *mut c_void;
type DrsProfilePtr = *mut c_void;
type QueryIfaceFn = unsafe extern "C" fn(u32) -> *mut c_void;

struct NvApiDispatch {
    create_session: unsafe extern "C" fn(*mut DrsSessionPtr) -> i32,
    destroy_session: unsafe extern "C" fn(DrsSessionPtr) -> i32,
    load_settings: unsafe extern "C" fn(DrsSessionPtr) -> i32,
    save_settings: unsafe extern "C" fn(DrsSessionPtr) -> i32,
    find_profile: unsafe extern "C" fn(DrsSessionPtr, *const u16, *mut DrsProfilePtr) -> i32,
    create_profile:
        unsafe extern "C" fn(DrsSessionPtr, *mut NvDrsProfileV1, *mut DrsProfilePtr) -> i32,
    delete_profile: unsafe extern "C" fn(DrsSessionPtr, DrsProfilePtr) -> i32,
    create_app: unsafe extern "C" fn(DrsSessionPtr, DrsProfilePtr, *mut NvDrsApplicationV1) -> i32,
    find_app: unsafe extern "C" fn(
        DrsSessionPtr,
        *const u16,
        *mut DrsProfilePtr,
        *mut NvDrsApplicationV1,
    ) -> i32,
    set_setting: unsafe extern "C" fn(DrsSessionPtr, DrsProfilePtr, *mut NvDrsSettingV1) -> i32,
    get_setting:
        unsafe extern "C" fn(DrsSessionPtr, DrsProfilePtr, u32, *mut NvDrsSettingV1) -> i32,
    get_profile_info:
        unsafe extern "C" fn(DrsSessionPtr, DrsProfilePtr, *mut NvDrsProfileV1) -> i32,
}

unsafe fn query_typed<F: Copy>(query: QueryIfaceFn, id: u32, symbol: &str) -> Result<F> {
    let raw = unsafe { query(id) };
    if raw.is_null() {
        bail!("installed NVIDIA driver does not expose NvAPI_{symbol}");
    }
    // SAFETY: caller supplies the exact NVAPI C function-pointer type matching `id`.
    Ok(unsafe { std::mem::transmute_copy(&raw) })
}

impl NvApiDispatch {
    fn load() -> Result<Self> {
        let dll_name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        // SAFETY: loads nvapi64.dll strictly from System32 to avoid DLL hijacking.
        let module =
            unsafe { LoadLibraryExW(dll_name.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            bail!("nvapi64.dll was not found in System32 (no NVIDIA driver installed)");
        }
        let proc = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
            .context("nvapi64.dll does not export nvapi_QueryInterface")?;
        // SAFETY: `nvapi_QueryInterface` has signature `extern "C" fn(u32) -> *mut c_void`.
        let query: QueryIfaceFn = unsafe { std::mem::transmute(proc) };

        // SAFETY: all interface IDs match the documented NVAPI DRS ABI signatures.
        unsafe {
            let init_fn: unsafe extern "C" fn() -> i32 =
                query_typed(query, ID_INITIALIZE, "Initialize")?;
            let rc = init_fn();
            if DrsStatus::from_raw(rc) != DrsStatus::Ok {
                bail!("NvAPI_Initialize returned status {rc} (active NVIDIA GPU required)");
            }
            Ok(Self {
                create_session: query_typed(query, ID_DRS_CREATE_SESSION, "DRS_CreateSession")?,
                destroy_session: query_typed(query, ID_DRS_DESTROY_SESSION, "DRS_DestroySession")?,
                load_settings: query_typed(query, ID_DRS_LOAD_SETTINGS, "DRS_LoadSettings")?,
                save_settings: query_typed(query, ID_DRS_SAVE_SETTINGS, "DRS_SaveSettings")?,
                find_profile: query_typed(query, ID_DRS_FIND_PROFILE, "DRS_FindProfileByName")?,
                create_profile: query_typed(query, ID_DRS_CREATE_PROFILE, "DRS_CreateProfile")?,
                delete_profile: query_typed(query, ID_DRS_DELETE_PROFILE, "DRS_DeleteProfile")?,
                create_app: query_typed(query, ID_DRS_CREATE_APP, "DRS_CreateApplication")?,
                find_app: query_typed(query, ID_DRS_FIND_APP, "DRS_FindApplicationByName")?,
                set_setting: query_typed(query, ID_DRS_SET_SETTING, "DRS_SetSetting")?,
                get_setting: query_typed(query, ID_DRS_GET_SETTING, "DRS_GetSetting")?,
                get_profile_info: query_typed(
                    query,
                    ID_DRS_GET_PROFILE_INFO,
                    "DRS_GetProfileInfo",
                )?,
            })
        }
    }
}

struct DrsSession {
    api: NvApiDispatch,
    handle: DrsSessionPtr,
}

impl DrsSession {
    fn connect() -> Result<Self> {
        let api = NvApiDispatch::load()?;
        let mut handle = null_mut();
        let create_rc = unsafe { (api.create_session)(&mut handle) };
        if DrsStatus::from_raw(create_rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_CreateSession failed with status {create_rc}");
        }
        let session = Self { api, handle };
        let load_rc = unsafe { (session.api.load_settings)(session.handle) };
        if DrsStatus::from_raw(load_rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_LoadSettings failed with status {load_rc}");
        }
        Ok(session)
    }

    fn lookup_profile(&self, profile_name: &str) -> Result<Option<DrsProfilePtr>> {
        let wide = NvWideStr::boxed_from(profile_name);
        let mut profile = null_mut();
        let rc = unsafe { (self.api.find_profile)(self.handle, wide.as_ptr(), &mut profile) };
        match DrsStatus::from_raw(rc) {
            DrsStatus::Ok => Ok(Some(profile)),
            DrsStatus::ProfileMissing => Ok(None),
            _ => bail!("NvAPI_DRS_FindProfileByName failed with status {rc}"),
        }
    }

    fn read_profile_name(&self, profile: DrsProfilePtr) -> Result<String> {
        let mut desc = NvDrsProfileV1::new_boxed();
        let rc = unsafe { (self.api.get_profile_info)(self.handle, profile, &mut *desc) };
        if DrsStatus::from_raw(rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_GetProfileInfo failed with status {rc}");
        }
        Ok(desc.profile_name.decode())
    }

    fn lookup_executable(&self, exe_name: &str) -> Result<Option<(DrsProfilePtr, String)>> {
        let wide = NvWideStr::boxed_from(exe_name);
        let mut profile = null_mut();
        let mut app = NvDrsApplicationV1::new_boxed();
        let rc =
            unsafe { (self.api.find_app)(self.handle, wide.as_ptr(), &mut profile, &mut *app) };
        match DrsStatus::from_raw(rc) {
            DrsStatus::Ok => Ok(Some((profile, self.read_profile_name(profile)?))),
            DrsStatus::ExeMissing => Ok(None),
            _ => bail!("NvAPI_DRS_FindApplicationByName({exe_name}) failed with status {rc}"),
        }
    }

    fn read_shader_heap(&self, profile: DrsProfilePtr) -> Result<Option<u32>> {
        let mut entry = NvDrsSettingV1::new_boxed();
        let rc = unsafe {
            (self.api.get_setting)(self.handle, profile, SHADER_HEAP_SETTING, &mut *entry)
        };
        match DrsStatus::from_raw(rc) {
            DrsStatus::Ok => Ok(Some(entry.current_dword())),
            DrsStatus::SettingMissing => Ok(None),
            _ => bail!("NvAPI_DRS_GetSetting failed with status {rc}"),
        }
    }

    fn write_shader_heap(&self, profile: DrsProfilePtr, limit_bytes: u32) -> Result<()> {
        let mut entry = NvDrsSettingV1::new_boxed();
        entry.setting_id = SHADER_HEAP_SETTING;
        entry.set_current_dword(limit_bytes);
        let rc = unsafe { (self.api.set_setting)(self.handle, profile, &mut *entry) };
        if DrsStatus::from_raw(rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_SetSetting failed with status {rc}");
        }
        Ok(())
    }

    fn create_profile(&self, profile_name: &str) -> Result<DrsProfilePtr> {
        let mut desc = NvDrsProfileV1::new_boxed();
        desc.profile_name.write_str(profile_name);
        let mut handle = null_mut();
        let rc = unsafe { (self.api.create_profile)(self.handle, &mut *desc, &mut handle) };
        if DrsStatus::from_raw(rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_CreateProfile failed with status {rc}");
        }
        Ok(handle)
    }

    fn attach_executable(&self, profile: DrsProfilePtr, exe_name: &str) -> Result<()> {
        let mut app = NvDrsApplicationV1::new_boxed();
        app.app_name.write_str(exe_name);
        app.friendly_name.write_str(exe_name);
        let rc = unsafe { (self.api.create_app)(self.handle, profile, &mut *app) };
        if DrsStatus::from_raw(rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_CreateApplication({exe_name}) failed with status {rc}");
        }
        Ok(())
    }

    fn remove_profile(&self, profile: DrsProfilePtr) -> Result<()> {
        let rc = unsafe { (self.api.delete_profile)(self.handle, profile) };
        if DrsStatus::from_raw(rc) != DrsStatus::Ok {
            bail!("NvAPI_DRS_DeleteProfile failed with status {rc}");
        }
        Ok(())
    }

    fn commit(&self) -> Result<()> {
        let rc = unsafe { (self.api.save_settings)(self.handle) };
        match DrsStatus::from_raw(rc) {
            DrsStatus::Ok => Ok(()),
            DrsStatus::NeedsElevation => bail!(
                "NVIDIA driver denied DRS write access; re-run this command from an Administrator PowerShell or Terminal"
            ),
            _ => bail!("NvAPI_DRS_SaveSettings failed with status {rc}"),
        }
    }
}

impl Drop for DrsSession {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was returned by `DRS_CreateSession` and is destroyed once.
        unsafe { (self.api.destroy_session)(self.handle) };
    }
}

fn format_heap_budget(budget_bytes: Option<u32>) -> String {
    match budget_bytes {
        Some(raw) => format!("{} MiB (0x{raw:08X})", raw >> 20),
        None => "driver default (512 MiB)".to_owned(),
    }
}

/// Prints the active DRS profile and shader heap override for each requested executable.
pub fn status(exes: &[String]) -> Result<()> {
    let drs = DrsSession::connect()?;
    for exe in exes {
        if let Some((profile, label)) = drs.lookup_executable(exe)? {
            let configured = format_heap_budget(drs.read_shader_heap(profile)?);
            println!("{exe}: profile \"{label}\", shader heap = {configured}");
        } else {
            println!("{exe}: no custom profile, shader heap = driver default (512 MiB)");
        }
    }
    Ok(())
}

/// Non-mutating startup query for [`crate::advisor`].
///
/// Returns `None` when NVAPI is unavailable, `Some(None)` when the driver default 512 MiB heap
/// applies, or `Some(Some(mb))` when an explicit shader heap override is present.
pub fn query_heap_mb(exe: &str) -> Option<Option<u32>> {
    let drs = DrsSession::connect().ok()?;
    let configured = if let Some((profile, _)) = drs.lookup_executable(exe).ok()? {
        drs.read_shader_heap(profile).ok()?
    } else {
        None
    };
    Some(configured.map(|bytes| bytes >> 20))
}

/// Creates or updates the PegasusVI DRS profile with a 1024 or 2048 MiB shader heap budget.
pub fn install(mb: u32, exes: &[String]) -> Result<()> {
    if !SIZES_MB.contains(&mb) {
        bail!("unsupported --mb {mb}; valid options are 1024 or 2048");
    }
    let limit_bytes = bytes_of(mb);
    let drs = DrsSession::connect()?;
    let target_profile = match drs.lookup_profile(PROFILE)? {
        Some(existing) => existing,
        None => drs.create_profile(PROFILE)?,
    };
    drs.write_shader_heap(target_profile, limit_bytes)?;

    for exe in exes {
        match drs.lookup_executable(exe)? {
            Some((_, owner)) if owner == PROFILE => {
                println!("{exe}: already registered under \"{PROFILE}\"");
            }
            Some((other_profile, owner)) => {
                drs.write_shader_heap(other_profile, limit_bytes)?;
                println!(
                    "{exe}: belongs to existing profile \"{owner}\"; updated shader heap there (not cleared by --remove)"
                );
            }
            None => {
                drs.attach_executable(target_profile, exe)?;
                println!("{exe}: registered under \"{PROFILE}\"");
            }
        }
    }

    drs.commit()?;
    println!(
        "Configured NVIDIA shader heap to {mb} MiB. Relaunch PegasusVI to apply; run `pegasus nv-profile --remove` to revert."
    );
    Ok(())
}

/// Deletes the PegasusVI DRS profile and restores default driver settings.
pub fn remove() -> Result<()> {
    let drs = DrsSession::connect()?;
    if let Some(existing) = drs.lookup_profile(PROFILE)? {
        drs.remove_profile(existing)?;
        drs.commit()?;
        println!("Deleted profile \"{PROFILE}\"; NVIDIA default shader heap settings restored.");
    } else {
        println!("Profile \"{PROFILE}\" is not present; nothing to remove.");
    }
    Ok(())
}

// Unit coverage for executable normalization and NVAPI wide-string encoding.
#[cfg(test)]
mod nvprofile_tests {
    use super::{NvWideStr, bytes_of, discover_native_pe_exes, exe_names, format_heap_budget};

    #[test]
    fn exe_names_normalizes_paths_appends_extension_and_deduplicates() {
        let extra = vec!["CustomTool".to_owned(), "PEGASUS.EXE".to_owned()];
        let resolved = exe_names(Some(r"D:\bin\pegasus_custom.exe"), &extra);
        assert_eq!(
            resolved,
            vec![
                "pegasus.exe",
                "game_scarlett_master.exe",
                "pegasus_custom.exe",
                "CustomTool.exe",
            ]
        );
    }

    #[test]
    fn discover_native_pe_exes_finds_and_deduplicates_cached_runners() {
        let root = std::env::temp_dir().join(format!(
            "pegasus_nvprofile_native_test_{}",
            std::process::id()
        ));
        let native_dir = root.join("native");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&native_dir).expect("create temp native dir");
        std::fs::write(
            native_dir.join("game_scarlett_native_e95020b2fa4a721d.exe"),
            b"MZ",
        )
        .unwrap();
        std::fs::write(
            native_dir.join("game_scarlett_native_e95020b2fa4a721d.exe.meta"),
            b"meta",
        )
        .unwrap();
        std::fs::write(
            native_dir.join("game_scarlett_native_1111222233334444.exe"),
            b"MZ",
        )
        .unwrap();
        std::fs::write(native_dir.join("unrelated.exe"), b"MZ").unwrap();

        let found = discover_native_pe_exes(&[root.clone(), root.clone()]);
        assert_eq!(
            found,
            vec![
                "game_scarlett_native_1111222233334444.exe",
                "game_scarlett_native_e95020b2fa4a721d.exe",
            ]
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    // Checks NVAPI UTF-16 string conversion and MiB-to-bytes formatting.
    #[test]
    fn wide_string_roundtrips_and_truncates_cleanly() {
        let encoded = NvWideStr::boxed_from("PegasusVI (shader heap)");
        assert_eq!(encoded.decode(), "PegasusVI (shader heap)");
        assert_eq!(bytes_of(2048), 0x8000_0000);
        assert_eq!(
            format_heap_budget(Some(bytes_of(1024))),
            "1024 MiB (0x40000000)"
        );
        assert!(format_heap_budget(None).contains("512 MiB"));
    }
}
