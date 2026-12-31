//! High-level emulation of the Xbox Series runtime surface for PegasusVI.
//!
//! Imports requested by a title image pass through two lookup tiers inside
//! [`HleResolver`]:
//! 1. Console-specific and overridden Win32 implementations registered under
//!    [`modules`] (returned with [`Provenance::Hle`]).
//! 2. Host Windows DLL pass-through allowed by [`HostPolicy`] (returned with
//!    [`Provenance::Host`]).
//!
//! Any import absent from both tiers yields [`Resolution::Missing`].

/// Compile-time and test-time byte-size/field-offset assertion macro for C-ABI structs.
#[cfg(all(test, target_pointer_width = "64"))]
#[macro_use]
mod abi_assert {
    macro_rules! assert_layout {
        ($struct_ty:ty, $byte_len:expr, { $($member:ident: $byte_off:expr),* $(,)? }) => {{
            let ty_name = std::any::type_name::<$struct_ty>();
            $(
                assert_eq!(
                    std::mem::offset_of!($struct_ty, $member),
                    $byte_off,
                    "offset mismatch in {ty_name}::{}",
                    stringify!($member),
                );
            )*
            assert_eq!(
                std::mem::size_of::<$struct_ty>(),
                $byte_len,
                "size mismatch in {ty_name}"
            );
        }};
    }
} // end abi_assert

// Host import routing & export table
mod host;
mod registry;
pub mod runtime;

// Emulated console API modules
pub mod modules;

// Native PC input, camera, audio, visual, and settings controllers
pub mod audio_rt;
pub mod mapmouse;
pub mod mousehook;
pub mod rainrange;
pub mod settings;
pub mod timecycle;
pub mod vehicle;

pub use crate::host::HostPolicy;
pub use crate::modules::xmem::alias_pool_pages;
pub use crate::registry::{HleExport, HleModule, registry};
#[cfg(feature = "diagnostics")]
pub use pegasus_gpu::tableslots;
pub use pegasus_gpu::{
    bvh, cardmem, cardzones, clwb, console, copyback,
    descriptor::{translate_as_host, view_slot_freed, view_slot_freeing},
    diag_snapshot, direct_tex, dlss, dlssfg, dlssnr, ffx, frame, fsr, heapfeed, mips, native_book,
    note_title_wc_allocator, pager, pieces, reflex, resident, rootsize, rt_omm,
    settle_for_fence_if_ahead, sharpen, slotfree, stall_prof, static_shader_abi_hex, streamed,
    tablefill, texevents, wcdemand, wcheap,
};

use pegasus_loader::{ImportResolver, Provenance, Resolution};
use pegasus_pe::ImportSymbol;

/// Two-tier import resolver combining PegasusVI's HLE export registry with
/// filtered Windows host DLL resolution.
#[derive(Default, Debug)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        Self::resolve_from_hle(dll, symbol)
            .or_else(|| self.resolve_from_host(dll, symbol))
            .unwrap_or(Resolution::Missing)
    }
}

impl HleResolver {
    /// Constructs a resolver backed by the supplied [`HostPolicy`].
    pub fn new(host: HostPolicy) -> Self {
        Self { host }
    }

    /// Queries which provenance tier would satisfy `(dll, symbol)` without binding.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }

    /// Queries only the PegasusVI HLE export catalog (excluding host System32 pass-through).
    /// Used by Native PE bootstrap to rebind only HLE-overridden Win32/CRT IAT slots while
    /// leaving OS-bound native Win32/CRT slots untouched.
    pub fn lookup_hle_override(dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        let key = symbol.to_string();
        registry::lookup(dll, &key)
    }

    fn resolve_from_hle(dll: &str, symbol: &ImportSymbol) -> Option<Resolution> {
        let key = symbol.to_string();
        registry::lookup(dll, &key).map(|address| Resolution::Found {
            address,
            provenance: Provenance::Hle,
        })
    }

    fn resolve_from_host(&self, dll: &str, symbol: &ImportSymbol) -> Option<Resolution> {
        self.host
            .resolve(dll, symbol)
            .map(|address| Resolution::Found {
                address,
                provenance: Provenance::Host,
            })
    }
}
