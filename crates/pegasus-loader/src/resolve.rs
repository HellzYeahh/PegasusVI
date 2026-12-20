//! Import address resolution contract between mapped title images and symbol providers.

use pegasus_pe::ImportSymbol;

/// Origin of a resolved import target address.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Provenance {
    /// Supplied by a companion DLL distributed alongside the title binary.
    Title,
    /// Supplied directly by a native Windows host module.
    Host,
    /// Supplied by PegasusVI's console high-level emulation layer.
    Hle,
}

/// Result of attempting to locate an imported symbol's runtime address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Resolution {
    /// No provider supplies this symbol; the loader emits a diagnostic stub.
    Missing,
    /// Symbol was bound to a live runtime entry point.
    Found {
        provenance: Provenance,
        address: usize,
    },
}

impl Resolution {
    /// Returns the bound target address if the symbol resolved.
    pub fn address(self) -> Option<usize> {
        match self {
            Self::Missing => None,
            Self::Found { address, .. } => Some(address),
        }
    }

    /// Returns the provider provenance if the symbol resolved.
    pub fn provenance(self) -> Option<Provenance> {
        match self {
            Self::Missing => None,
            Self::Found { provenance, .. } => Some(provenance),
        }
    }
}

/// Resolves imported symbols from mapped PE images to callable host addresses.
///
/// Module names arrive with the exact casing recorded in the PE import directory;
/// implementations should match `dll` case-insensitively.
pub trait ImportResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution;
}

#[cfg(test)]
mod resolve_unit_tests {
    use super::{ImportResolver, ImportSymbol, Provenance, Resolution};

    struct StaticTable<'a>(&'a [(&'a str, &'a str, usize, Provenance)]);

    impl ImportResolver for StaticTable<'_> {
        fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
            let ImportSymbol::Name { name, .. } = symbol else {
                return Resolution::Missing;
            };
            self.0
                .iter()
                .find(|(m, s, _, _)| m.eq_ignore_ascii_case(dll) && *s == name)
                .map_or(Resolution::Missing, |&(_, _, address, provenance)| {
                    Resolution::Found {
                        address,
                        provenance,
                    }
                })
        }
    }

    #[test]
    fn case_insensitive_dll_matching_and_helpers() {
        let table = StaticTable(&[
            ("kernelbase.dll", "CreateFileW", 0x1100, Provenance::Hle),
            (
                "ntdll.dll",
                "RtlNtStatusToDosError",
                0x2200,
                Provenance::Host,
            ),
        ]);
        let hit = table.resolve(
            "KERNELBASE.DLL",
            &ImportSymbol::Name {
                hint: 0,
                name: "CreateFileW".into(),
            },
        );
        assert_eq!(hit.address(), Some(0x1100));
        assert_eq!(hit.provenance(), Some(Provenance::Hle));

        let ord_miss = table.resolve("kernelbase.dll", &ImportSymbol::Ordinal(42));
        assert_eq!(ord_miss, Resolution::Missing);
        assert_eq!(ord_miss.address(), None);
        assert_eq!(ord_miss.provenance(), None);
    }
}
