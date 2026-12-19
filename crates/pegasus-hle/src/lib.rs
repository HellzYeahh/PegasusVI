//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

/// Asserts a struct's size and field offsets against the Xbox console ABI.
#[cfg(test)]
macro_rules! assert_layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {{
        assert_eq!(::core::mem::size_of::<$t>(), $size, "size of {}", stringify!($t));
        $(
            assert_eq!(
                ::core::mem::offset_of!($t, $field),
                $offset,
                "{}.{}",
                stringify!($t),
                stringify!($field)
            );
        )*
    }};
}

pub mod audio_rt;
mod host;
pub mod mapmouse;
pub mod modules;
pub mod mousehook;
pub mod rainrange; // rain heightmap snapshot latch
mod registry;
pub mod runtime;
pub mod settings; // host runtime settings & F1 menu
pub mod timecycle; // live CTimecycle PC visual dials state
pub mod vehicle;

pub use crate::host::HostPolicy;
pub use crate::modules::xmem::alias_pool_pages;
pub use crate::registry::{HleExport, HleModule, registry};
#[cfg(feature = "diagnostics")]
pub use pegasus_gpu::tableslots;
pub use pegasus_gpu::{
    bvh, cardmem, cardzones, console, copyback,
    descriptor::{translate_as_host, view_slot_freed, view_slot_freeing},
    diag_snapshot, dlss, dlssfg, dlssnr, ffx, frame, fsr, heapfeed, mips, note_title_wc_allocator,
    pager, pieces, reflex, resident, rootsize, rt_omm, sharpen, slotfree, static_shader_abi_hex,
    streamed, tablefill, texevents, wcdemand, wcheap,
};

use pegasus_loader::{ImportResolver, Provenance, Resolution};
use pegasus_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}
