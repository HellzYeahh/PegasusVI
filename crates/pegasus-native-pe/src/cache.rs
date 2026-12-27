//! Atomic cache management and runtime companion staging for native PE64 images.
//!
//! Emits `<cache_dir>\native\game_scarlett_native_<sha256_16>.exe` alongside a
//! lightweight `.meta` verification stamp and stages `pegasus_runtime.dll` and
//! `D3D12\D3D12Core.dll` (+ `d3d12SDKLayers.dll` when present) via NTFS hardlinks
//! (falling back cleanly to file copy across volumes) so `D3D12SDKPath = ".\\D3D12\\"`
//! resolves with zero extra disk usage on NTFS.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::builder::{AGILITY_SDK_VERSION, BUILDER_SCHEMA_VERSION, RUNTIME_DLL_NAME, build_native_pe};
use crate::sha256;

/// Result of preparing or validating the cached native PE64 executable.
#[derive(Clone, Debug)]
pub struct CachedNativePe {
    pub native_exe_path: PathBuf,
    pub native_dir: PathBuf,
    pub source_sha256: String,
    pub source_blake3: String,
    pub cache_hit: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheMeta {
    schema_version: u32,
    agility_sdk_version: u32,
    source_size: u64,
    source_sha256: String,
    source_blake3: String,
    output_size: u64,
}

impl CacheMeta {
    fn format(&self) -> String {
        format!(
            "schema_version={}\nagility_sdk_version={}\nsource_size={}\nsource_sha256={}\nsource_blake3={}\noutput_size={}\n",
            self.schema_version,
            self.agility_sdk_version,
            self.source_size,
            self.source_sha256,
            self.source_blake3,
            self.output_size
        )
    }

    fn parse(text: &str) -> Option<Self> {
        let mut schema_version = None;
        let mut agility_sdk_version = None;
        let mut source_size = None;
        let mut source_sha256 = None;
        let mut source_blake3 = None;
        let mut output_size = None;
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            match k.trim() {
                "schema_version" => schema_version = v.trim().parse().ok(),
                "agility_sdk_version" => agility_sdk_version = v.trim().parse().ok(),
                "source_size" => source_size = v.trim().parse().ok(),
                "source_sha256" => source_sha256 = Some(v.trim().to_owned()),
                "source_blake3" => source_blake3 = Some(v.trim().to_owned()),
                "output_size" => output_size = v.trim().parse().ok(),
                _ => {}
            }
        }
        Some(Self {
            schema_version: schema_version?,
            agility_sdk_version: agility_sdk_version?,
            source_size: source_size?,
            source_sha256: source_sha256?,
            source_blake3: source_blake3?,
            output_size: output_size?,
        })
    }
}

/// Ensures the cached native PE executable for `orig_exe` exists and is up to date
/// inside `<cache_dir>\native\`, strictly reading `orig_exe` read-only and never
/// modifying files inside the game directory.
pub fn ensure_cached_native_pe(
    orig_exe: &Path,
    cache_dir: &Path,
    bin_dir: &Path,
) -> Result<CachedNativePe> {
    pegasus_core::ensure_outside_repo(cache_dir)?;
    let native_dir = cache_dir.join("native");
    fs::create_dir_all(&native_dir)
        .with_context(|| format!("creating native PE cache dir {}", native_dir.display()))?;

    let raw_bytes = fs::read(orig_exe)
        .with_context(|| format!("reading source executable {}", orig_exe.display()))?;
    let source_size = raw_bytes.len() as u64;
    let source_sha256_bytes = sha256::digest(&raw_bytes);
    let source_sha256 = sha256::to_hex(&source_sha256_bytes);
    let source_blake3 = blake3::hash(&raw_bytes).to_hex().to_string();

    let exe_name = format!("game_scarlett_native_{}.exe", &source_sha256[..16]);
    let native_exe_path = native_dir.join(&exe_name);
    let meta_path = native_dir.join(format!("{exe_name}.meta"));

    let existing_valid = fs::read_to_string(&meta_path)
        .ok()
        .and_then(|s| CacheMeta::parse(&s))
        .is_some_and(|meta| {
            meta.schema_version == BUILDER_SCHEMA_VERSION
                && meta.agility_sdk_version == AGILITY_SDK_VERSION
                && meta.source_size == source_size
                && meta.source_sha256 == source_sha256
                && meta.source_blake3 == source_blake3
                && fs::metadata(&native_exe_path)
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() == meta.output_size)
        });

    let cache_hit = if existing_valid {
        true
    } else {
        let built = build_native_pe(&raw_bytes).with_context(|| {
            format!(
                "building clean-room native PE64 shim from {}",
                orig_exe.display()
            )
        })?;
        let output_size = built.bytes.len() as u64;
        write_atomic(&native_exe_path, &built.bytes)?;
        let meta = CacheMeta {
            schema_version: BUILDER_SCHEMA_VERSION,
            agility_sdk_version: AGILITY_SDK_VERSION,
            source_size,
            source_sha256: source_sha256.clone(),
            source_blake3: source_blake3.clone(),
            output_size,
        };
        write_atomic(&meta_path, meta.format().as_bytes())?;
        false
    };

    stage_native_runtime_dir(&native_dir, bin_dir)?;

    Ok(CachedNativePe {
        native_exe_path,
        native_dir,
        source_sha256,
        source_blake3,
        cache_hit,
    })
}

/// Stages `pegasus_runtime.dll` and `D3D12\` Agility SDK binaries into `native_dir`
/// via NTFS hardlinks (with transparent copy fallback across volumes).
pub fn stage_native_runtime_dir(native_dir: &Path, bin_dir: &Path) -> Result<()> {
    let runtime_src = bin_dir.join(RUNTIME_DLL_NAME);
    if !runtime_src.is_file() {
        bail!(
            "native PE runtime DLL not found at {}",
            runtime_src.display()
        );
    }
    sync_linked_file(&runtime_src, &native_dir.join(RUNTIME_DLL_NAME))?;

    let pdb_src = bin_dir.join("pegasus_runtime.pdb");
    if pdb_src.is_file() {
        let _ = sync_linked_file(&pdb_src, &native_dir.join("pegasus_runtime.pdb"));
    }

    let d3d12_src_dir = bin_dir.join("D3D12");
    if d3d12_src_dir.is_dir() {
        let d3d12_dst_dir = native_dir.join("D3D12");
        fs::create_dir_all(&d3d12_dst_dir).with_context(|| {
            format!(
                "creating Agility SDK directory {}",
                d3d12_dst_dir.display()
            )
        })?;
        for name in ["D3D12Core.dll", "d3d12SDKLayers.dll"] {
            let src = d3d12_src_dir.join(name);
            if src.is_file() {
                sync_linked_file(&src, &d3d12_dst_dir.join(name))?;
            }
        }
    }

    Ok(())
}

fn sync_linked_file(src: &Path, dst: &Path) -> Result<()> {
    let up_to_date = match (fs::metadata(src), fs::metadata(dst)) {
        (Ok(sm), Ok(dm)) if dm.is_file() && sm.len() == dm.len() => {
            matches!((sm.modified(), dm.modified()), (Ok(st), Ok(dt)) if st == dt)
        }
        _ => false,
    };
    if up_to_date {
        return Ok(());
    }
    let tmp = dst.with_extension("stage_tmp");
    let _ = fs::remove_file(&tmp);
    if fs::hard_link(src, &tmp).is_err() {
        fs::copy(src, &tmp).with_context(|| {
            format!("copying {} -> {}", src.display(), tmp.display())
        })?;
    }
    let _ = fs::remove_file(dst);
    fs::rename(&tmp, dst)
        .with_context(|| format!("staging {} -> {}", src.display(), dst.display()))?;
    Ok(())
}

fn write_atomic(dest: &Path, data: &[u8]) -> Result<()> {
    let tmp = dest.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, data).with_context(|| format!("writing staged file {}", tmp.display()))?;
    let _ = fs::remove_file(dest);
    fs::rename(&tmp, dest)
        .with_context(|| format!("committing cached file {}", dest.display()))?;
    Ok(())
}
