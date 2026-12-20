//! Export catalog mapping Xbox DLL import names to PegasusVI HLE implementations.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::modules;

/// Single exported function or data symbol served by an HLE module.
///
/// Ordinal imports are encoded as `#<ordinal>`.
#[derive(Clone, Copy, Debug)]
pub struct HleExport {
    pub address: usize,
    pub name: &'static str,
}

/// Case-insensitive ASCII pattern matcher supporting an optional trailing `*` wildcard.
#[inline]
pub(crate) fn dll_pattern_matches(pattern: &str, candidate: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => candidate
            .get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix)),
        None => candidate.eq_ignore_ascii_case(pattern),
    }
}

/// Collection of HLE exports attached to one or more console DLL name patterns.
#[derive(Debug)]
pub struct HleModule {
    /// Lowercase DLL patterns handled by this module; a trailing `*` matches a prefix
    /// (covering versioned Windows API sets such as `api-ms-win-core-file-*`).
    pub dlls: &'static [&'static str],
    pub exports: Vec<HleExport>,
    /// Subsystem identifier (for diagnostics and logs), e.g. `"kernel"`.
    pub name: &'static str,
}

impl HleModule {
    /// Returns `true` if `dll` matches any DLL name or prefix pattern served by this module.
    pub fn serves(&self, dll: &str) -> bool {
        self.dlls
            .iter()
            .any(|pattern| dll_pattern_matches(pattern, dll))
    }
}

/// Constructs an [`HleExport`] whose exported symbol name matches the Rust function identifier.
#[macro_export]
macro_rules! hle_export {
    ($symbol:ident) => {
        $crate::HleExport {
            name: stringify!($symbol),
            address: $symbol as *const () as usize,
        }
    };
}

struct ExportCatalog {
    modules: Vec<HleModule>,
    /// Index from symbol name to `(module_index, address)` pairs in registration order.
    by_symbol: HashMap<&'static str, Vec<(usize, usize)>>,
}

impl ExportCatalog {
    fn build(modules: Vec<HleModule>) -> Self {
        let mut by_symbol: HashMap<&'static str, Vec<(usize, usize)>> = HashMap::new();
        for (mod_idx, module) in modules.iter().enumerate() {
            for exp in &module.exports {
                by_symbol
                    .entry(exp.name)
                    .or_default()
                    .push((mod_idx, exp.address));
            }
        }
        Self { modules, by_symbol }
    }

    fn resolve(&self, dll: &str, symbol: &str) -> Option<usize> {
        let candidates = self.by_symbol.get(symbol)?;
        candidates
            .iter()
            .find(|&&(mod_idx, _)| self.modules[mod_idx].serves(dll))
            .map(|&(_, addr)| addr)
    }
}

static CATALOG: OnceLock<ExportCatalog> = OnceLock::new();

fn catalog() -> &'static ExportCatalog {
    CATALOG.get_or_init(|| ExportCatalog::build(modules::all()))
}

/// Returns the immutable list of all registered HLE modules.
pub fn registry() -> &'static [HleModule] {
    &catalog().modules
}

/// Resolves an HLE export address for `(dll, symbol)` using the indexed catalog.
pub(crate) fn lookup(dll: &str, symbol: &str) -> Option<usize> {
    catalog().resolve(dll, symbol)
}

#[cfg(test)]
mod catalog_tests {
    use super::{ExportCatalog, HleExport, HleModule, dll_pattern_matches};

    #[test]
    fn dll_matcher_handles_exact_wildcard_and_case() {
        assert!(dll_pattern_matches("kernel32.dll", "KERNEL32.DLL"));
        assert!(!dll_pattern_matches("kernel32.dll", "kernel32.dll.bak"));
        assert!(dll_pattern_matches(
            "api-ms-win-core-file-*",
            "API-MS-WIN-CORE-FILE-L1-2-0.DLL"
        ));
        assert!(!dll_pattern_matches("api-ms-win-core-file-*", "api-ms-win"));
    }

    #[test]
    fn catalog_resolves_first_matching_module_per_dll() {
        let mods = vec![
            HleModule {
                name: "alpha",
                dlls: &["kernel32.dll", "api-ms-win-core-synch-*"],
                exports: vec![HleExport {
                    name: "Sleep",
                    address: 0x1000,
                }],
            },
            HleModule {
                name: "beta",
                dlls: &["kernelbase.dll"],
                exports: vec![HleExport {
                    name: "Sleep",
                    address: 0x2000,
                }],
            },
        ];
        let cat = ExportCatalog::build(mods);
        assert_eq!(cat.resolve("KERNEL32.DLL", "Sleep"), Some(0x1000));
        assert_eq!(
            cat.resolve("api-ms-win-core-synch-l1-2-0.dll", "Sleep"),
            Some(0x1000)
        );
        assert_eq!(cat.resolve("kernelbase.dll", "Sleep"), Some(0x2000));
        assert_eq!(cat.resolve("ntdll.dll", "Sleep"), None);
        assert_eq!(cat.resolve("kernel32.dll", "Missing"), None);
    }
}
