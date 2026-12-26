//! Host directory configuration resolved from `PEGASUS_*` environment variables
//! with per-user OS fallbacks.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::policy::ensure_outside_repo;

const ENV_GAME_DIR: &str = "PEGASUS_GAME_DIR";
const ENV_CACHE_DIR: &str = "PEGASUS_CACHE_DIR";
const ENV_DATA_DIR: &str = "PEGASUS_DATA_DIR";
const ENV_HOST_EXE: &str = "PEGASUS_HOST_EXE";
const ENV_BIN_DIR: &str = "PEGASUS_BIN_DIR";
const APP_STORAGE_DIR: &str = "pegasusvi";

/// Returns the host `pegasus.exe` path used to resolve sibling runtime assets
/// (`shader-replace\`, `dlss\`, `fsr\`, `xess\`, `SDL3.dll`, `mods\`, `captures\`).
///
/// In classic loader mode, returns `std::env::current_exe()`.
/// In Native PE mode (`game_scarlett_native_*.exe` loading `pegasus_runtime.dll`),
/// honors `PEGASUS_HOST_EXE` or `<PEGASUS_BIN_DIR>\pegasus.exe` so runtime assets
/// always resolve against the staged PegasusVI `bin\` directory rather than the
/// cached native PE directory.
pub fn runtime_exe_path() -> std::io::Result<PathBuf> {
    if let Some(raw) = crate::env::var_os(ENV_HOST_EXE) {
        return Ok(PathBuf::from(raw));
    }
    if let Some(bin_dir) = crate::env::var_os(ENV_BIN_DIR) {
        return Ok(PathBuf::from(bin_dir).join("pegasus.exe"));
    }
    std::env::current_exe()
}

/// Returns the PegasusVI `bin\` directory containing `pegasus.exe` and runtime DLLs.
pub fn runtime_bin_dir() -> std::io::Result<PathBuf> {
    if let Some(bin_dir) = crate::env::var_os(ENV_BIN_DIR) {
        return Ok(PathBuf::from(bin_dir));
    }
    let exe = runtime_exe_path()?;
    exe.parent().map(Path::to_path_buf).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "runtime executable has no parent directory",
        )
    })
}

/// Active runtime directory locations for PegasusVI tools and the host launcher.
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// Derived shader, image, and pipeline cache root (`PEGASUS_CACHE_DIR`).
    pub cache_dir: PathBuf,
    /// Persistent save and per-title data root (`PEGASUS_DATA_DIR`).
    pub data_dir: PathBuf,
    /// Local user-supplied title directory (`PEGASUS_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
}

impl Config {
    /// Reads runtime paths from the process environment, falling back to per-user
    /// OS directories when cache or data overrides are omitted.
    pub fn load() -> Result<Self> {
        let game_dir = read_env_path(ENV_GAME_DIR);
        let cache_dir = match read_env_path(ENV_CACHE_DIR) {
            Some(dir) => dir,
            None => default_app_subdir("cache")?,
        };
        let data_dir = match read_env_path(ENV_DATA_DIR) {
            Some(dir) => dir,
            None => default_app_subdir("data")?,
        };
        Ok(Self {
            game_dir,
            cache_dir,
            data_dir,
        })
    }

    /// Creates and returns `<cache_dir>/<sub>` after verifying it sits outside any
    /// PegasusVI source checkout.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        ensure_external_subdir(&self.cache_dir, sub)
    }

    /// Creates and returns `<data_dir>/<sub>` after verifying it sits outside any
    /// PegasusVI source checkout.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        ensure_external_subdir(&self.data_dir, sub)
    }
}

fn read_env_path(var_name: &str) -> Option<PathBuf> {
    crate::env::var_os(var_name).map(PathBuf::from)
}

fn ensure_external_subdir(base: &Path, leaf: &str) -> Result<PathBuf> {
    let target = base.join(leaf);
    ensure_outside_repo(&target)?;
    std::fs::create_dir_all(&target)
        .with_context(|| format!("failed to create runtime directory {}", target.display()))?;
    Ok(target)
}

fn default_app_subdir(category: &str) -> Result<PathBuf> {
    let user_root = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
        .context(
            "unable to locate user storage root; set PEGASUS_CACHE_DIR and PEGASUS_DATA_DIR",
        )?;
    Ok(user_root.join(APP_STORAGE_DIR).join(category))
}

#[cfg(test)]
mod config_tests {
    use super::*;
    use crate::policy::ROOT_MARKER;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn subdirs_create_external_paths_and_block_repo_paths() {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("pegasus-config-test-{}-{id}", std::process::id()));
        let cache_root = root.join("cache");
        let data_root = root.join("data");
        let cfg = Config {
            game_dir: None,
            cache_dir: cache_root.clone(),
            data_dir: data_root.clone(),
        };

        let shaders = cfg.cache_subdir("shaders").expect("create cache subdir");
        assert!(shaders.is_dir());
        let saves = cfg
            .data_subdir("title/storage")
            .expect("create data subdir");
        assert!(saves.is_dir());

        let marked = root.join("marked_repo");
        std::fs::create_dir_all(&marked).unwrap();
        std::fs::write(marked.join(ROOT_MARKER), b"").unwrap();
        let bad_cfg = Config {
            game_dir: None,
            cache_dir: marked.join("cache"),
            data_dir: marked.join("data"),
        };
        assert!(bad_cfg.cache_subdir("shaders").is_err());
        assert!(bad_cfg.data_subdir("saves").is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runtime_exe_path_falls_back_to_current_exe_when_unset() {
        // Without PEGASUS_HOST_EXE / PEGASUS_BIN_DIR set, resolves to current_exe.
        if crate::env::var_os(ENV_HOST_EXE).is_none() && crate::env::var_os(ENV_BIN_DIR).is_none() {
            assert_eq!(
                runtime_exe_path().unwrap(),
                std::env::current_exe().unwrap()
            );
            assert_eq!(
                runtime_bin_dir().unwrap(),
                std::env::current_exe().unwrap().parent().unwrap()
            );
        }
    }
}
