//! Xbox Series shader translation pipeline: converts console DXBC/DXIL
//! packages and embedded GFX10/RDNA2 machine code into validated PC SM 6.6
//! DXIL containers.
//!
//! Console shader containers ([`dxbc`]) carry Xbox-specific `XDAT` metadata
//! inside the `DXIL` chunk ([`dxil`]), referencing compiler option blobs
//! (`xbop`) and zlib-compressed GFX10 ISA. Because console bitcode uses
//! Xbox-only intrinsics, PegasusVI translates the precompiled GFX10 program.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, fspx_programs,
    native_programs, native_programs_from_container,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

macro_rules! register_compiler_sources {
    ($($rel:literal),* $(,)?) => {
        &[$(include_str!($rel)),*]
    };
}

/// Complete list of translator source files hashed into disk cache keys by
/// `pegasus-gpu` (`shader_cache`). Static per-program rule tables under
/// `emit/by_hash/` and `emit/sites/table.rs` are excluded because each
/// translated shader hashes only the rules matched by [`emit::rules_for`].
/// Explicit serialized shader-cache ABI schema version (`PSH6` / Compiler 6.0).
/// Folded into `COMPILER_SOURCES` so stale pre-Compiler-6.0 caches invalidate cleanly.
pub const SHADER_CACHE_SCHEMA_VERSION: u32 = 6;

const COMPILER_SOURCES: &[&str] = register_compiler_sources![
    "bvh.rs",
    "dxbc.rs",
    "dxil.rs",
    "emit/alike.rs",
    "emit/bitcode.rs",
    "emit/bitcode/compiler4.rs",
    "emit/bitcode/compiler41.rs",
    "emit/bitcode/compiler5.rs",
    "emit/bitcode/compiler6.rs",
    "emit/bitcode/compiler61.rs",
    "emit/bitcode/driver_guards.rs",
    "emit/bitcode/opt.rs",
    "emit/bitcode/pairs.rs",
    "emit/bitcode/pegasus_opt.rs",
    "emit/b2_chain.rs",
    "emit/bvh_auto.rs",
    "emit/by_hash.rs",
    "emit/container.rs",
    "emit/corpus_xray.rs",
    "emit/counted.rs",
    "emit/halves.rs",
    "emit/host.rs",
    "emit/intersect.rs",
    "emit/lower.rs",
    "emit/lower/mesh_dynamic.rs",
    "emit/lower/perm.rs",
    "emit/made.rs",
    "emit/mod.rs",
    "emit/own_bits.rs",
    "emit/pegasus_lower.rs",
    "emit/positions_gadget.rs",
    "emit/promote.rs",
    "emit/rayquery.rs",
    "emit/rect.rs",
    "emit/sampler.rs",
    "emit/shader.rs",
    "emit/sites.rs",
    "emit/threading.rs",
    "emit/tunings/corrections.rs",
    "emit/tunings/hair_search.rs",
    "emit/tunings/hair_shapes.rs",
    "emit/tunings/micro_passes.rs",
    "emit/tunings/mod.rs",
    "emit/tunings/ray_jobs.rs",
    "emit/tunings/step_reads.rs",
    "emit/tunings/sun_march.rs",
    "emit/validator.rs",
    "emit/wave.rs",
    "gfx10/fields.rs",
    "gfx10/mod.rs",
    "gfx10/opcodes.rs",
    "gfx10/sp3.rs",
    "io.rs",
    "ir.rs",
    "lib.rs",
    "native.rs",
    "resource.rs",
    "spill.rs",
    "structure.rs",
];

#[inline]
pub fn sources() -> &'static [&'static str] {
    COMPILER_SOURCES
}

/// Environment variables consulted during shader translation and folded into
/// the persistent translation cache fingerprint.
pub const SWITCHES: &[&str] = &[
    "PEGASUS_AMD_RDNA2_SAFE",
    "PEGASUS_BIND_SKIP",
    "PEGASUS_C41_OPT",
    "PEGASUS_C4_OPT",
    "PEGASUS_C5_OPT",
    "PEGASUS_C61_MASK",
    "PEGASUS_C6_OPT",
    "PEGASUS_C6_TABLES",
    "PEGASUS_CORRECTIONS_MASK",
    "PEGASUS_DG_NUMBERS_FULL",
    "PEGASUS_DRIVER_GUARDS",
    "PEGASUS_HOST_RADV",
    "PEGASUS_LOOP_REPORT",
    "PEGASUS_MESH_EDGE_FLAGS",
    "PEGASUS_MS_DYNAMIC_COUNTS",
    "PEGASUS_NV_MESH_PS_CBV_FIX",
    "PEGASUS_OPT_VGPR_DIET",
    "PEGASUS_P24_OPT",
    "PEGASUS_SHADER_LOOP_LIMIT",
    "PEGASUS_SHADER_OPT",
    "PEGASUS_SPACE2",
    "PEGASUS_TUNING_MASK",
];

pub(crate) fn env_var(key: &str) -> Result<String, std::env::VarError> {
    match std::env::var(key) {
        Ok(val) if !val.trim().is_empty() => Ok(val),
        _ => Err(std::env::VarError::NotPresent),
    }
}

pub(crate) fn env_var_os(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key).filter(|val| !val.is_empty())
}
