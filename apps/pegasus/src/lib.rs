//! Shared PegasusVI title runtime library (`pegasus_app`) linked by both
//! `pegasus.exe` (CLI + classic loader fallback) and `pegasus_runtime.dll`
//! (Native PE64 runtime — Pass 29 *Project Phoenix*).
//!
//! Keeping all HLE wiring, RAGE engine hooks, mod loading, and runtime lifecycle
//! orchestration inside this single library guarantees zero code duplication and
//! 100% behavioral parity between Native PE and `--classic-loader` modes.

pub mod advisor;
pub mod agility;
mod heap_feed_bridge;
mod mip_bridge;
pub mod mods;
#[cfg(windows)]
pub mod nvprofile;
pub mod prepare;
pub mod run;
mod stream_buffers;
mod tex_readback;
mod title_hooks;
pub mod title_mem;
mod worker_scaling;

use clap::ValueEnum;

/// Fallback behavior when title code jumps through an unimplemented import thunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Unimplemented {
    Trap,
    Zero,
}

/// CLI selector for the emulated console hardware profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Console {
    SeriesX,
    #[value(name = "ps5-pro")]
    Ps5Pro,
    SeriesS,
}

impl From<Console> for pegasus_hle::console::Console {
    fn from(choice: Console) -> Self {
        match choice {
            Console::SeriesX => Self::SeriesX,
            Console::Ps5Pro => Self::Ps5Pro,
            Console::SeriesS => Self::SeriesS,
        }
    }
}

/// Execution architecture selected for `pegasus run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoaderMode {
    /// Non-destructive cached Native Win64 PE64 executable (`game_scarlett_native_*.exe`)
    /// with native OS TLS slot 0 (0 TLS instruction rewrites) and native `.pdata` SEH.
    NativePe,
    /// Legacy in-process DLL-mapped loader (`prepare.rs` + `LoadLibraryExW` + TLS rewrite).
    ClassicLoader,
}

/// Resolves whether `pegasus run` uses Native PE or `--classic-loader`, honoring
/// explicit CLI flags first, then `PEGASUS_NATIVE_PE` / `PEGASUS_CLASSIC_LOADER`,
/// and defaulting to Native PE whenever `pegasus_runtime.dll` is present beside `pegasus.exe`.
pub fn resolve_loader_mode(
    cli_native_pe: bool,
    cli_classic_loader: bool,
    env_native_pe: Option<&str>,
    env_classic_loader: Option<&str>,
    runtime_dll_present: bool,
) -> anyhow::Result<LoaderMode> {
    if cli_native_pe && cli_classic_loader {
        anyhow::bail!("--native-pe and --classic-loader cannot be combined");
    }
    if cli_native_pe {
        if !runtime_dll_present {
            anyhow::bail!(
                "--native-pe requested, but {} was not found beside pegasus.exe",
                pegasus_native_pe::RUNTIME_DLL_NAME
            );
        }
        return Ok(LoaderMode::NativePe);
    }
    if cli_classic_loader {
        return Ok(LoaderMode::ClassicLoader);
    }

    if let Some(raw) = env_classic_loader {
        let lower = raw.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "1" | "true" | "yes" | "on") {
            return Ok(LoaderMode::ClassicLoader);
        }
    }
    if let Some(raw) = env_native_pe {
        let lower = raw.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "0" | "false" | "no" | "off") {
            return Ok(LoaderMode::ClassicLoader);
        }
        if matches!(lower.as_str(), "1" | "true" | "yes" | "on") {
            if !runtime_dll_present {
                anyhow::bail!(
                    "PEGASUS_NATIVE_PE=1 requested, but {} was not found beside pegasus.exe",
                    pegasus_native_pe::RUNTIME_DLL_NAME
                );
            }
            return Ok(LoaderMode::NativePe);
        }
    }

    if runtime_dll_present {
        Ok(LoaderMode::NativePe)
    } else {
        Ok(LoaderMode::ClassicLoader)
    }
}

#[cfg(test)]
mod loader_mode_tests {
    use super::{LoaderMode, resolve_loader_mode};

    #[test]
    fn loader_mode_resolution_respects_cli_env_and_runtime_presence() {
        assert_eq!(
            resolve_loader_mode(true, false, Some("0"), Some("1"), true).unwrap(),
            LoaderMode::NativePe
        );
        assert!(resolve_loader_mode(true, false, None, None, false).is_err());
        assert_eq!(
            resolve_loader_mode(false, true, Some("1"), None, true).unwrap(),
            LoaderMode::ClassicLoader
        );
        assert!(resolve_loader_mode(true, true, None, None, true).is_err());
        assert_eq!(
            resolve_loader_mode(false, false, Some("0"), None, true).unwrap(),
            LoaderMode::ClassicLoader
        );
        assert_eq!(
            resolve_loader_mode(false, false, None, Some("1"), true).unwrap(),
            LoaderMode::ClassicLoader
        );
        assert_eq!(
            resolve_loader_mode(false, false, Some("1"), None, true).unwrap(),
            LoaderMode::NativePe
        );
        assert!(resolve_loader_mode(false, false, Some("1"), None, false).is_err());
        assert_eq!(
            resolve_loader_mode(false, false, None, None, true).unwrap(),
            LoaderMode::NativePe
        );
        assert_eq!(
            resolve_loader_mode(false, false, None, None, false).unwrap(),
            LoaderMode::ClassicLoader
        );
    }
}
