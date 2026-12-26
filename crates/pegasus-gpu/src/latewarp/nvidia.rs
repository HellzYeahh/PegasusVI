//! Optional user-supplied NVIDIA `nvngx_latewarp.dll` discovery and hardened
//! offline Authenticode signature verification (`wintrust.dll` + `crypt32.dll`).
//!
//! Strictly local / zero outbound traffic: WinTrust is invoked exclusively with
//! `WTD_REVOKE_NONE | WTD_REVOCATION_CHECK_NONE | WTD_CACHE_ONLY_URL_RETRIEVAL`
//! so certificate chains are verified cryptographically against Windows' local
//! trust store without issuing OCSP/CRL network requests. Unsigned, tampered,
//! reparse-pointed, or non-NVIDIA binaries are strictly rejected and never loaded.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Probe outcome for an optional user-supplied `nvngx_latewarp.dll`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LateWarpDllStatus {
    /// `nvngx_latewarp.dll` was not found in `bin\dlss\` or NGX search paths.
    NotInstalled,
    /// `nvngx_latewarp.dll` passed offline Authenticode verification with NVIDIA Corporation signer.
    VerifiedSigned { path: PathBuf, signer: String },
    /// File exists but is unsigned, tampered, or failed Authenticode chain verification.
    RejectedUnsigned { path: PathBuf, code: u32 },
    /// File has a valid Authenticode signature, but is NOT signed by NVIDIA Corporation.
    RejectedWrongSigner { path: PathBuf, signer: String },
    /// File or parent directory is a symlink / reparse point (refused for security).
    RejectedReparsePoint { path: PathBuf },
}

impl LateWarpDllStatus {
    pub fn is_verified(&self) -> bool {
        matches!(self, Self::VerifiedSigned { .. })
    }

    pub fn summary(&self) -> String {
        match self {
            Self::NotInstalled => String::from("Not Installed — Using Native WarpForge SM 6.6"),
            Self::VerifiedSigned { signer, .. } => {
                format!("Detected (Signed: {signer})")
            }
            Self::RejectedUnsigned { code, .. } => {
                format!("Rejected unsigned/invalid DLL ({code:#010x}) — Using Native SM 6.6")
            }
            Self::RejectedWrongSigner { signer, .. } => {
                format!("Rejected non-NVIDIA signer ({signer}) — Using Native SM 6.6")
            }
            Self::RejectedReparsePoint { .. } => {
                String::from("Rejected symlink/reparse DLL — Using Native SM 6.6")
            }
        }
    }
}

/// Checks whether an extracted Authenticode signer subject belongs to NVIDIA Corporation.
pub fn is_nvidia_signer(signer: &str) -> bool {
    let lower = signer.trim().to_ascii_lowercase();
    lower == "nvidia corporation" || lower.starts_with("nvidia corporation ")
}

/// Builds ordered candidate paths for `nvngx_latewarp.dll`.
pub fn candidate_dll_paths(env_dlss_path: Option<&str>, exe_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut push_unique = |candidate: PathBuf| {
        if !out
            .iter()
            .any(|p: &PathBuf| p.as_os_str().eq_ignore_ascii_case(candidate.as_os_str()))
        {
            out.push(candidate);
        }
    };
    if let Some(dir) = env_dlss_path.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(Path::new(dir).join("nvngx_latewarp.dll"));
    }
    if let Some(ed) = exe_dir {
        push_unique(ed.join("dlss").join("nvngx_latewarp.dll"));
        push_unique(ed.join("nvngx_latewarp.dll"));
    }
    out
}

/// Probes and caches the optional `nvngx_latewarp.dll` availability & Authenticode status.
pub fn cached_probe() -> &'static LateWarpDllStatus {
    static STATUS: OnceLock<LateWarpDllStatus> = OnceLock::new();
    STATUS.get_or_init(|| {
        let env_dir = pegasus_core::env::var("PEGASUS_DLSS_PATH").ok();
        let exe_path = pegasus_core::runtime_exe_path().ok();
        let exe_dir = exe_path.as_deref().and_then(Path::parent);
        let candidates = candidate_dll_paths(env_dir.as_deref(), exe_dir);
        for cand in candidates {
            let status = verify_latewarp_dll_path(&cand);
            if !matches!(status, LateWarpDllStatus::NotInstalled) {
                match &status {
                    LateWarpDllStatus::VerifiedSigned { path, signer } => {
                        tracing::info!(
                            path = %path.display(),
                            signer,
                            "latewarp: verified Authenticode-signed nvngx_latewarp.dll"
                        );
                    }
                    other => {
                        tracing::warn!(
                            path = %cand.display(),
                            status = %other.summary(),
                            "latewarp: refused nvngx_latewarp.dll; using Native WarpForge SM 6.6"
                        );
                    }
                }
                return status;
            }
        }
        LateWarpDllStatus::NotInstalled
    })
}

/// Verifies a specific path as a regular (non-reparse), Authenticode-valid NVIDIA DLL.
pub fn verify_latewarp_dll_path(path: &Path) -> LateWarpDllStatus {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return LateWarpDllStatus::NotInstalled;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return LateWarpDllStatus::RejectedReparsePoint {
                path: path.to_path_buf(),
            };
        }
    }
    if !meta.file_type().is_file() {
        return LateWarpDllStatus::NotInstalled;
    }

    #[cfg(windows)]
    {
        win_authenticode::verify_file_nvidia(path)
    }
    #[cfg(not(windows))]
    {
        LateWarpDllStatus::RejectedUnsigned {
            path: path.to_path_buf(),
            code: 0x800B_0100,
        }
    }
}

#[cfg(windows)]
mod win_authenticode {
    use std::ffi::{CStr, OsStr, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };

    use super::{LateWarpDllStatus, is_nvidia_signer};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    /// `WINTRUST_ACTION_GENERIC_VERIFY_V2` (`{00AAC56B-CD44-11d0-8CC2-00C04FC295EE}`).
    const WINTRUST_ACTION_GENERIC_VERIFY_V2: Guid = Guid {
        data1: 0x00AA_C56B,
        data2: 0xCD44,
        data3: 0x11D0,
        data4: [0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE],
    };

    const WTD_UI_NONE: u32 = 2;
    const WTD_REVOKE_NONE: u32 = 0;
    const WTD_CHOICE_FILE: u32 = 1;
    const WTD_STATEACTION_VERIFY: u32 = 1;
    const WTD_STATEACTION_CLOSE: u32 = 2;
    const WTD_REVOCATION_CHECK_NONE: u32 = 0x0000_0010;
    const WTD_CACHE_ONLY_URL_RETRIEVAL: u32 = 0x0000_1000;
    const WTD_UICONTEXT_EXECUTE: u32 = 0;
    const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;

    #[repr(C)]
    struct WintrustFileInfo {
        cb_struct: u32,
        pcwsz_file_path: *const u16,
        h_file: *mut c_void,
        pg_known_subject: *mut Guid,
    }

    #[repr(C)]
    struct WintrustData {
        cb_struct: u32,
        p_policy_callback_data: *mut c_void,
        p_sip_client_data: *mut c_void,
        dw_ui_choice: u32,
        fdw_revocation_checks: u32,
        dw_union_choice: u32,
        p_file: *mut WintrustFileInfo,
        dw_state_action: u32,
        h_wvt_state_data: *mut c_void,
        pwsz_url_reference: *mut u16,
        dw_prov_flags: u32,
        dw_ui_context: u32,
        p_signature_settings: *mut c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CryptoApiBlob {
        cb_data: u32,
        pb_data: *mut u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CryptBitBlob {
        cb_data: u32,
        pb_data: *mut u8,
        c_unused_bits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CryptAlgorithmIdentifier {
        psz_obj_id: *mut i8,
        parameters: CryptoApiBlob,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CertPublicKeyInfo {
        algorithm: CryptAlgorithmIdentifier,
        public_key: CryptBitBlob,
    }

    #[repr(C)]
    struct CertInfo {
        dw_version: u32,
        serial_number: CryptoApiBlob,
        signature_algorithm: CryptAlgorithmIdentifier,
        issuer: CryptoApiBlob,
        not_before: FileTime,
        not_after: FileTime,
        subject: CryptoApiBlob,
        subject_public_key_info: CertPublicKeyInfo,
        issuer_unique_id: CryptBitBlob,
        subject_unique_id: CryptBitBlob,
        c_extension: u32,
        rg_extension: *mut c_void,
    }

    #[repr(C)]
    struct CmsgSignerInfo {
        dw_version: u32,
        issuer: CryptoApiBlob,
        serial_number: CryptoApiBlob,
        hash_algorithm: CryptAlgorithmIdentifier,
        hash_encryption_algorithm: CryptAlgorithmIdentifier,
        encrypted_hash: CryptoApiBlob,
        auth_attrs: [usize; 2],
        unauth_attrs: [usize; 2],
    }

    const X509_ASN_ENCODING: u32 = 0x0000_0001;
    const PKCS_7_ASN_ENCODING: u32 = 0x0001_0000;
    const ENCODING: u32 = X509_ASN_ENCODING | PKCS_7_ASN_ENCODING;
    const CERT_QUERY_OBJECT_FILE: u32 = 1;
    const CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED: u32 = 1 << 10;
    const CERT_QUERY_FORMAT_FLAG_BINARY: u32 = 1 << 1;
    const CMSG_SIGNER_INFO_PARAM: u32 = 6;
    const CERT_FIND_SUBJECT_CERT: u32 = 11 << 16;
    const CERT_NAME_SIMPLE_DISPLAY_TYPE: u32 = 4;

    type FnWinVerifyTrust = unsafe extern "system" fn(*mut c_void, *mut Guid, *mut c_void) -> i32;
    type FnCryptQueryObject = unsafe extern "system" fn(
        u32,
        *const c_void,
        u32,
        u32,
        u32,
        *mut u32,
        *mut u32,
        *mut u32,
        *mut *mut c_void,
        *mut *mut c_void,
        *mut *const c_void,
    ) -> i32;
    type FnCryptMsgGetParam =
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut c_void, *mut u32) -> i32;
    type FnCertFindCertificateInStore = unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        *const c_void,
        *const c_void,
    ) -> *const c_void;
    type FnCertGetNameStringW =
        unsafe extern "system" fn(*const c_void, u32, u32, *mut c_void, *mut u16, u32) -> u32;
    type FnCertFreeCertificateContext = unsafe extern "system" fn(*const c_void) -> i32;
    type FnCertCloseStore = unsafe extern "system" fn(*mut c_void, u32) -> i32;
    type FnCryptMsgClose = unsafe extern "system" fn(*mut c_void) -> i32;

    fn wide_nul(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    unsafe fn load_system_dll(name: &str) -> Option<HMODULE> {
        let w = wide_nul(OsStr::new(name));
        // SAFETY: `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts resolution strictly to System32.
        let h = unsafe { LoadLibraryExW(w.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        (!h.is_null()).then_some(h)
    }

    unsafe fn proc_addr(h: HMODULE, sym: &CStr) -> Option<*const c_void> {
        // SAFETY: `h` is a live module handle and `sym` is NUL-terminated ASCII.
        let p = unsafe { GetProcAddress(h, sym.as_ptr().cast()) }?;
        Some(p as *const c_void)
    }

    pub(super) fn verify_file_nvidia(path: &Path) -> LateWarpDllStatus {
        let wide_path = wide_nul(path.as_os_str());
        // SAFETY: Loading Windows system DLLs from System32 and calling documented WinTrust / Crypt32 APIs.
        unsafe {
            let Some(wintrust) = load_system_dll("wintrust.dll") else {
                return LateWarpDllStatus::RejectedUnsigned {
                    path: path.to_path_buf(),
                    code: 0x8007_007E,
                };
            };
            let Some(p_verify) = proc_addr(wintrust, c"WinVerifyTrust") else {
                return LateWarpDllStatus::RejectedUnsigned {
                    path: path.to_path_buf(),
                    code: 0x8007_007F,
                };
            };
            let win_verify_trust: FnWinVerifyTrust = std::mem::transmute(p_verify);

            let mut file_info = WintrustFileInfo {
                cb_struct: std::mem::size_of::<WintrustFileInfo>() as u32,
                pcwsz_file_path: wide_path.as_ptr(),
                h_file: null_mut(),
                pg_known_subject: null_mut(),
            };
            let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
            let mut data = WintrustData {
                cb_struct: std::mem::size_of::<WintrustData>() as u32,
                p_policy_callback_data: null_mut(),
                p_sip_client_data: null_mut(),
                dw_ui_choice: WTD_UI_NONE,
                fdw_revocation_checks: WTD_REVOKE_NONE,
                dw_union_choice: WTD_CHOICE_FILE,
                p_file: &raw mut file_info,
                dw_state_action: WTD_STATEACTION_VERIFY,
                h_wvt_state_data: null_mut(),
                pwsz_url_reference: null_mut(),
                dw_prov_flags: WTD_REVOCATION_CHECK_NONE | WTD_CACHE_ONLY_URL_RETRIEVAL,
                dw_ui_context: WTD_UICONTEXT_EXECUTE,
                p_signature_settings: null_mut(),
            };

            let status = win_verify_trust(
                INVALID_HANDLE_VALUE,
                &raw mut action,
                (&raw mut data).cast(),
            );
            // Always close WinTrust state data to prevent handle leaks.
            data.dw_state_action = WTD_STATEACTION_CLOSE;
            let _ = win_verify_trust(
                INVALID_HANDLE_VALUE,
                &raw mut action,
                (&raw mut data).cast(),
            );

            if status != 0 {
                return LateWarpDllStatus::RejectedUnsigned {
                    path: path.to_path_buf(),
                    code: status as u32,
                };
            }

            let Some(signer) = extract_embedded_signer_name(&wide_path) else {
                return LateWarpDllStatus::RejectedWrongSigner {
                    path: path.to_path_buf(),
                    signer: String::from("<unknown signer>"),
                };
            };
            if is_nvidia_signer(&signer) {
                LateWarpDllStatus::VerifiedSigned {
                    path: path.to_path_buf(),
                    signer,
                }
            } else {
                LateWarpDllStatus::RejectedWrongSigner {
                    path: path.to_path_buf(),
                    signer,
                }
            }
        }
    }

    unsafe fn extract_embedded_signer_name(wide_path: &[u16]) -> Option<String> {
        unsafe {
            let crypt32 = load_system_dll("crypt32.dll")?;
            let crypt_query: FnCryptQueryObject =
                std::mem::transmute(proc_addr(crypt32, c"CryptQueryObject")?);
            let msg_get_param: FnCryptMsgGetParam =
                std::mem::transmute(proc_addr(crypt32, c"CryptMsgGetParam")?);
            let cert_find: FnCertFindCertificateInStore =
                std::mem::transmute(proc_addr(crypt32, c"CertFindCertificateInStore")?);
            let cert_name: FnCertGetNameStringW =
                std::mem::transmute(proc_addr(crypt32, c"CertGetNameStringW")?);
            let cert_free: FnCertFreeCertificateContext =
                std::mem::transmute(proc_addr(crypt32, c"CertFreeCertificateContext")?);
            let store_close: FnCertCloseStore =
                std::mem::transmute(proc_addr(crypt32, c"CertCloseStore")?);
            let msg_close: FnCryptMsgClose =
                std::mem::transmute(proc_addr(crypt32, c"CryptMsgClose")?);

            let mut encoding = 0u32;
            let mut content_type = 0u32;
            let mut format_type = 0u32;
            let mut store: *mut c_void = null_mut();
            let mut msg: *mut c_void = null_mut();
            let ok = crypt_query(
                CERT_QUERY_OBJECT_FILE,
                wide_path.as_ptr().cast(),
                CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED,
                CERT_QUERY_FORMAT_FLAG_BINARY,
                0,
                &raw mut encoding,
                &raw mut content_type,
                &raw mut format_type,
                &raw mut store,
                &raw mut msg,
                null_mut(),
            );
            if ok == 0 || store.is_null() || msg.is_null() {
                if !store.is_null() {
                    let _ = store_close(store, 0);
                }
                if !msg.is_null() {
                    let _ = msg_close(msg);
                }
                return None;
            }

            let mut signer_bytes = 0u32;
            let got_len = msg_get_param(
                msg,
                CMSG_SIGNER_INFO_PARAM,
                0,
                null_mut(),
                &raw mut signer_bytes,
            );
            let mut result = None;
            if got_len != 0 && signer_bytes as usize >= std::mem::size_of::<CmsgSignerInfo>() {
                // Allocate aligned storage for CMSG_SIGNER_INFO.
                let words = (signer_bytes as usize).div_ceil(8);
                let mut buf = vec![0u64; words];
                if msg_get_param(
                    msg,
                    CMSG_SIGNER_INFO_PARAM,
                    0,
                    buf.as_mut_ptr().cast(),
                    &raw mut signer_bytes,
                ) != 0
                {
                    let info = &*(buf.as_ptr().cast::<CmsgSignerInfo>());
                    let mut cert_query: CertInfo = std::mem::zeroed();
                    cert_query.issuer = info.issuer;
                    cert_query.serial_number = info.serial_number;
                    let cert = cert_find(
                        store,
                        ENCODING,
                        0,
                        CERT_FIND_SUBJECT_CERT,
                        (&raw const cert_query).cast(),
                        null(),
                    );
                    if !cert.is_null() {
                        let chars = cert_name(
                            cert,
                            CERT_NAME_SIMPLE_DISPLAY_TYPE,
                            0,
                            null_mut(),
                            null_mut(),
                            0,
                        );
                        if chars > 1 && chars <= 512 {
                            let mut name_buf = vec![0u16; chars as usize];
                            let wrote = cert_name(
                                cert,
                                CERT_NAME_SIMPLE_DISPLAY_TYPE,
                                0,
                                null_mut(),
                                name_buf.as_mut_ptr(),
                                chars,
                            );
                            if wrote > 1 {
                                let len = name_buf
                                    .iter()
                                    .position(|&u| u == 0)
                                    .unwrap_or(name_buf.len());
                                result = Some(String::from_utf16_lossy(&name_buf[..len]));
                            }
                        }
                        let _ = cert_free(cert);
                    }
                }
            }
            let _ = store_close(store, 0);
            let _ = msg_close(msg);
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signer_filter_requires_nvidia_corporation() {
        assert!(is_nvidia_signer("NVIDIA Corporation"));
        assert!(is_nvidia_signer("nvidia corporation"));
        assert!(is_nvidia_signer("  NVIDIA Corporation  "));
        assert!(!is_nvidia_signer("Microsoft Corporation"));
        assert!(!is_nvidia_signer("Microsoft Windows"));
        assert!(!is_nvidia_signer("NotNVIDIA Corporation"));
        assert!(!is_nvidia_signer(""));
    }

    #[test]
    fn missing_and_unsigned_files_are_rejected_cleanly() {
        let missing = std::env::temp_dir().join("pegasus_nonexistent_nvngx_latewarp_test.dll");
        assert_eq!(
            verify_latewarp_dll_path(&missing),
            LateWarpDllStatus::NotInstalled
        );

        let unsigned_path = std::env::temp_dir().join(format!(
            "pegasus_unsigned_latewarp_test_{}.dll",
            std::process::id()
        ));
        std::fs::write(&unsigned_path, b"MZ\x90\x00not a signed nvidia binary").unwrap();
        let status = verify_latewarp_dll_path(&unsigned_path);
        let _ = std::fs::remove_file(&unsigned_path);
        assert!(
            matches!(status, LateWarpDllStatus::RejectedUnsigned { .. }),
            "unsigned DLL must be rejected, got {status:?}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn valid_non_nvidia_signed_binary_is_rejected_by_signer_check() {
        // Windows Kits dxc.exe carries a valid Microsoft embedded Authenticode signature
        // (verified strictly offline via local trust store) and must be rejected as non-NVIDIA.
        let candidate =
            Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe");
        if candidate.is_file() {
            let status = verify_latewarp_dll_path(candidate);
            assert!(
                matches!(status, LateWarpDllStatus::RejectedWrongSigner { .. }),
                "Microsoft-signed binary must fail NVIDIA signer check, got {status:?}"
            );
        }
    }
}
