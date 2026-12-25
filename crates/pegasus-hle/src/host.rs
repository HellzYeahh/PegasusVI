//! Host System32 pass-through policy and symbol loader for shared Windows APIs.
//!
//! Xbox titles import heavily from Windows API sets whose behavior is identical
//! on desktop Windows. Allowlisted DLLs fall back to System32 whenever no HLE
//! module overrides the requested symbol.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{OnceLock, RwLock};

use pegasus_pe::ImportSymbol;
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

use crate::registry::dll_pattern_matches;

/// Default set of desktop Windows DLLs and API-set prefixes permitted for pass-through
/// (sorted alphabetically; network egress across `ws2_32.dll`, `winhttp.dll`, `iphlpapi.dll`,
/// `mfreadwrite.dll`, and `crypt32.dll` is guarded by [`crate::modules::net`], and Media
/// Foundation source resolution by [`crate::modules::media`]).
const DEFAULT_HOST_ALLOWLIST: &[&str] = &[
    "advapi32.dll",
    "api-ms-win-core-*",
    "api-ms-win-crt-*",
    "api-ms-win-eventing-*",
    "api-ms-win-security-*",
    "api-ms-win-shcore-*",
    "avrt.dll",
    "bcrypt.dll",
    "cabinet.dll",
    "crypt32.dll",
    "dbghelp.dll",
    "ext-ms-win-rtcore-ntuser-*",
    "iphlpapi.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "mfplat.dll",
    "mfreadwrite.dll",
    "msvcp140*",
    "msvcp_win.dll",
    "ncrypt.dll",
    "ntdll.dll",
    "ole32.dll",
    "sspicli.dll",
    "ucrtbase.dll",
    "vcruntime140*",
    "winhttp.dll",
    "ws2_32.dll",
    "xaudio2_9.dll",
];

/// Defense-in-depth denylist for network-egress exports inside allowlisted host DLLs.
/// Normally intercepted first by [`crate::modules::net`], this prevents raw System32
/// fallback even if `HostPolicy::resolve` is queried directly.
fn is_blocked_egress_symbol(dll: &str, symbol: &ImportSymbol) -> bool {
    let ImportSymbol::Name { name, .. } = symbol else {
        return false;
    };
    if dll.eq_ignore_ascii_case("iphlpapi.dll") {
        matches!(
            name.as_str(),
            "IcmpSendEcho" | "IcmpSendEcho2" | "IcmpSendEcho2Ex" | "Icmp6SendEcho2" | "SendARP"
        )
    } else if dll.eq_ignore_ascii_case("mfreadwrite.dll") {
        name == "MFCreateSourceReaderFromURL"
    } else if dll.eq_ignore_ascii_case("crypt32.dll") {
        matches!(
            name.as_str(),
            "CryptRetrieveObjectByUrlW" | "CryptRetrieveObjectByUrlA"
        )
    } else {
        false
    }
}

/// Controls which host DLLs may satisfy title imports not overridden by HLE modules.
#[derive(Clone, Debug)]
pub struct HostPolicy {
    /// Lowercase DLL names or trailing-`*` prefix patterns.
    pub allow: Vec<String>,
}

impl HostPolicy {
    /// Creates an empty pass-through policy (all unresolved symbols report as missing).
    pub fn none() -> Self {
        Self { allow: Vec::new() }
    }

    /// Returns `true` when `dll` matches any configured allowlist pattern.
    pub fn allows(&self, dll: &str) -> bool {
        self.allow.iter().any(|rule| dll_pattern_matches(rule, dll))
    }

    /// Resolves `symbol` from System32 `dll` if allowed by this policy.
    pub(crate) fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        if !self.allows(dll) || is_blocked_egress_symbol(dll, symbol) {
            return None;
        }
        system_libraries().resolve_symbol(dll, symbol)
    }
}

impl Default for HostPolicy {
    fn default() -> Self {
        Self {
            allow: DEFAULT_HOST_ALLOWLIST
                .iter()
                .map(|entry| (*entry).to_owned())
                .collect(),
        }
    }
}

/// Looks up a named export directly in a host System32 DLL (used by HLE shims
/// that wrap or delegate to the underlying OS routine).
pub(crate) fn function(dll: &str, export_name: &str) -> Option<usize> {
    let sym = ImportSymbol::Name {
        hint: 0,
        name: export_name.to_owned(),
    };
    system_libraries().resolve_symbol(dll, &sym)
}

/// Applies the clean-room CPU topology placement for `role` to the calling thread.
///
/// Honors `PEGASUS_TOPOLOGY=0` and `PEGASUS_CORES=free`, steering latency-critical
/// roles onto distinct physical cores inside the V-Cache / P-core cluster and
/// background host workers onto secondary CCDs, E-cores, or lower-contention cores.
#[inline]
pub(crate) fn apply_thread_topology(
    role: pegasus_core::topology::ThreadRole,
) -> pegasus_core::topology::AppliedPlacement {
    pegasus_core::topology::apply_current_thread(role)
}

/// Thread-safe cache of `HMODULE` handles loaded strictly from `%SystemRoot%\System32`.
struct SystemLibraryBank {
    loaded: RwLock<HashMap<String, usize>>,
}

impl SystemLibraryBank {
    fn new() -> Self {
        Self {
            loaded: RwLock::new(HashMap::new()),
        }
    }

    fn load_system32(&self, dll: &str) -> Option<usize> {
        let normalized = dll.to_ascii_lowercase();
        {
            let guard = self.loaded.read().unwrap_or_else(|p| p.into_inner());
            if let Some(&handle) = guard.get(&normalized) {
                return Some(handle);
            }
        }

        if normalized.contains('\0') {
            return None;
        }
        let wide_name: Vec<u16> = normalized.encode_utf16().chain(Some(0)).collect();
        // Restrict lookup exclusively to System32 so title/working directories cannot shadow OS DLLs.
        // SAFETY: `wide_name` is a NUL-terminated UTF-16 DLL name.
        let raw_handle = unsafe {
            LoadLibraryExW(
                wide_name.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        } as usize;
        if raw_handle == 0 {
            return None;
        }

        let mut guard = self.loaded.write().unwrap_or_else(|p| p.into_inner());
        Some(*guard.entry(normalized).or_insert(raw_handle))
    }

    fn resolve_symbol(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        let module_handle = self.load_system32(dll)?;
        let proc_ptr = match symbol {
            ImportSymbol::Name { name, .. } => {
                let c_name = CString::new(name.as_str()).ok()?;
                // SAFETY: `module_handle` is a resident System32 HMODULE and `c_name` is NUL-terminated.
                unsafe { GetProcAddress(module_handle as _, c_name.as_ptr().cast()) }
            }
            ImportSymbol::Ordinal(ord) => {
                let ord_ptr = (*ord as usize) as *const u8;
                // SAFETY: `module_handle` is a resident System32 HMODULE and `ord_ptr` encodes an ordinal.
                unsafe { GetProcAddress(module_handle as _, ord_ptr) }
            }
        };
        proc_ptr.map(|fp| fp as *const () as usize)
    }
}

static SYSTEM_LIBS: OnceLock<SystemLibraryBank> = OnceLock::new();

fn system_libraries() -> &'static SystemLibraryBank {
    SYSTEM_LIBS.get_or_init(SystemLibraryBank::new)
}

#[cfg(test)]
mod host_policy_tests {
    use super::{HostPolicy, function};

    #[test]
    fn default_policy_matches_core_sets_and_blocks_unknown_dlls() {
        let policy = HostPolicy::default();
        assert!(policy.allows("KERNEL32.dll"));
        assert!(policy.allows("api-ms-win-core-synch-l1-2-0.dll"));
        assert!(policy.allows("VCRUNTIME140_1.dll"));
        assert!(policy.allows("mfplat.dll"));
        assert!(!policy.allows("wininet.dll"));
        assert!(!policy.allows("xgameruntime.dll"));

        let empty = HostPolicy::none();
        assert!(!empty.allows("kernel32.dll"));
    }

    #[test]
    fn system32_lookup_finds_kernel32_get_current_process_id() {
        let addr = function("kernel32.dll", "GetCurrentProcessId");
        assert!(addr.is_some_and(|ptr| ptr != 0));
    }

    #[test]
    fn host_policy_blocks_raw_passthrough_of_egress_symbols() {
        let policy = HostPolicy::default();
        for (dll, sym) in [
            ("iphlpapi.dll", "IcmpSendEcho"),
            ("iphlpapi.dll", "SendARP"),
            ("mfreadwrite.dll", "MFCreateSourceReaderFromURL"),
            ("crypt32.dll", "CryptRetrieveObjectByUrlW"),
        ] {
            let import = super::ImportSymbol::Name {
                hint: 0,
                name: sym.to_owned(),
            };
            assert!(
                policy.resolve(dll, &import).is_none(),
                "raw host resolve must block {dll}!{sym}"
            );
        }
    }
}
