//! Runtime directory paths resolved from `PEGASUS_*` environment variables
//! with per-user OS defaults.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// Local title dump directory (`PEGASUS_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
    /// Derived cache root (`PEGASUS_CACHE_DIR`), enforced outside the source tree.
    pub cache_dir: PathBuf,
    /// Persistent title save/data root (`PEGASUS_DATA_DIR`), kept separate from caches.
    pub data_dir: PathBuf,
}

impl Config {
    /// Resolves runtime directories from `PEGASUS_*` environment variables.
    pub fn load() -> Result<Self> {
        let env_path = |k: &str| crate::env::var_os(k).map(PathBuf::from);
        let cache_dir = env_path("PEGASUS_CACHE_DIR").map_or_else(|| default_dir("cache"), Ok)?;
        let data_dir = env_path("PEGASUS_DATA_DIR").map_or_else(|| default_dir("data"), Ok)?;
        Ok(Config {
            game_dir: env_path("PEGASUS_GAME_DIR"),
            cache_dir,
            data_dir,
        })
    }

    /// Ensures `<cache_dir>/<sub>` exists outside the PegasusVI source checkout.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Ensures `<data_dir>/<sub>` exists outside the PegasusVI source checkout.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `%LOCALAPPDATA%/pegasusvi/<name>` (elsewhere the XDG or home cache).
fn default_dir(name: &str) -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("cannot determine a user directory; set PEGASUS_CACHE_DIR and PEGASUS_DATA_DIR")?;
    Ok(base.join("pegasusvi").join(name))
}
