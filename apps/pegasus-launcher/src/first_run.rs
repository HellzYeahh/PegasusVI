//! The portable release includes binaries and examples. Only local state counts as prior use.

use std::fs;
use std::path::Path;

use crate::runtime::settings_ini_path;
use crate::saves_mods::saves_dir;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupStatus {
    New,
    Existing,
    Skipped,
    Finished,
}

impl SetupStatus {
    pub fn detect(root: &Path, launcher_ini: Option<&str>) -> Self {
        let previous = launcher_ini.is_some_and(|s| !s.trim().is_empty())
            || fs::read_to_string(root.join("game-dir.txt")).is_ok_and(|s| !s.trim().is_empty())
            || settings_ini_path(root).is_file()
            || ["logs/play.log", "pegasus.log", "data/7952987A/crashes.log"]
                .iter()
                .any(|name| root.join(name).is_file())
            || has_files(&saves_dir(root))
            || ["pipelines", "shaders", "images", "dstorage"]
                .iter()
                .any(|name| has_files(&root.join("cache").join(name)));
        if previous { Self::Existing } else { Self::New }
    }

    pub fn token(self) -> &'static str {
        match self {
            // The first config write (including Locate or closing the window) acknowledges
            // this install. Merely loading it, including offscreen previews, never does.
            Self::New | Self::Existing => "seen",
            Self::Skipped => "skipped",
            Self::Finished => "finished",
        }
    }
}

fn has_files(dir: &Path) -> bool {
    walkdir::WalkDir::new(dir)
        .follow_root_links(false)
        .into_iter()
        .flatten()
        .any(|entry| {
            entry.file_type().is_file()
                && !matches!(
                    entry.file_name().to_str(),
                    Some(".gitkeep" | ".keep" | "desktop.ini" | crate::shaders::CACHE_LOCK)
                )
        })
}

/// Keep the local runner idle during file changes, even if it was started by play.cmd
/// or by an earlier launcher instance. Windows denies write access to a loaded image
/// and refuses to map an image opened for writing. Never create, truncate or write it.
pub fn reserve_runner(root: &Path) -> anyhow::Result<Option<fs::File>> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows::Win32::Storage::FileSystem::FILE_SHARE_READ;

    let exe = crate::runtime::pegasus_exe_path(root);
    match fs::File::options()
        .write(true)
        .share_mode(FILE_SHARE_READ.0)
        .open(exe)
    {
        Ok(file) => Ok(Some(file)),
        // Allow recovering saves in a partial installation with no runner.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => anyhow::bail!(
            "Close the game and any shader jobs, then check the launcher folder permissions."
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::LauncherConfig;

    struct IsolatedRoot {
        outer: std::path::PathBuf,
        runtime: std::path::PathBuf,
    }

    impl std::ops::Deref for IsolatedRoot {
        type Target = Path;

        fn deref(&self) -> &Self::Target {
            &self.runtime
        }
    }

    impl Drop for IsolatedRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.outer);
        }
    }

    /// Isolates `runtime` inside its own parent directory so `auto_detect_game_dir`'s
    /// sibling scan never discovers parallel test fixtures placed directly in `%TEMP%`.
    fn fixture(name: &str) -> IsolatedRoot {
        let outer =
            std::env::temp_dir().join(format!("launcher-welcome-{name}-{}", std::process::id()));
        let runtime = outer.join("runtime");
        fs::create_dir_all(&runtime).unwrap();
        IsolatedRoot { outer, runtime }
    }

    #[test]
    fn runner_reservation_blocks_another_writer_and_preserves_bytes() {
        let root = fixture("reservation");
        assert!(reserve_runner(&root).unwrap().is_none());
        let bin = root.join("bin");
        fs::create_dir(&bin).unwrap();
        let exe = bin.join("pegasus.exe");
        fs::write(&exe, b"fixture only").unwrap();
        let lease = reserve_runner(&root).unwrap().unwrap();
        assert!(reserve_runner(&root).is_err());
        drop(lease);
        assert!(reserve_runner(&root).unwrap().is_some());
        assert_eq!(fs::read(exe).unwrap(), b"fixture only");
    }

    #[test]
    fn release_layout_and_game_discovery_do_not_hide_setup_or_write_config() {
        let root = fixture("fresh");
        fs::create_dir_all(root.join("data/7952987A/saves")).unwrap();
        fs::create_dir_all(root.join("cache/pipelines/blobs")).unwrap();
        fs::create_dir_all(root.join("bin/dlss")).unwrap();
        fs::create_dir_all(root.join("bin/fsr")).unwrap();
        fs::create_dir_all(root.join("bin/xess")).unwrap();
        for f in [
            "bin/pegasus.exe",
            "bin/dlss/nvngx_dlss.dll",
            "bin/dlss/nvngx_dlssg.dll",
            "bin/dlss/nvngx_dlssd.dll",
            "bin/dlss/README.txt",
            "bin/fsr/README.txt",
            "bin/xess/README.txt",
            "settings.example.ini",
            "game_scarlett_master.exe",
            "cache/pipelines/.keep",
            "cache/pipelines/.pegasus-cache.lock",
        ] {
            fs::write(root.join(f), b"fixture").unwrap();
        }
        let cfg = LauncherConfig::load(&root);
        assert_eq!(cfg.setup, SetupStatus::New);
        assert!(cfg.title_exe().is_some());
        assert!(!root.join("pegasus-launcher.ini").exists());
        assert!(!root.join("game-dir.txt").exists());
    }

    #[test]
    fn recognize_existing_portable_and_legacy_installs() {
        let root = fixture("legacy");
        for f in [
            "pegasus-launcher.ini",
            "game-dir.txt",
            "logs/play.log",
            "pegasus.log",
            "data/7952987A/settings.ini",
            "data/7952987A/saves/slot/save",
            "cache/pipelines/created-pipelines.bin",
            "cache/pipelines/created-shaders.bin",
            "cache/pipelines/blobs/warm-manifest-pegasus-v1.bin",
            "cache/images/title.bin",
            "cache/shaders/entry",
            "cache/dstorage/block",
        ] {
            let file = root.join(f);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, "skip_intro = off").unwrap();
            assert_eq!(
                LauncherConfig::load(&root).setup,
                SetupStatus::Existing,
                "{f}"
            );
            fs::remove_file(file).unwrap();
        }
        assert_eq!(LauncherConfig::load(&root).setup, SetupStatus::New);
    }

    #[test]
    fn closing_skipping_and_finishing_persist_across_setting_changes() {
        let root = fixture("config");
        let mut cfg = LauncherConfig::default();
        cfg.save(&root).unwrap();
        assert_eq!(LauncherConfig::load(&root).setup, SetupStatus::Existing);
        for status in [SetupStatus::Skipped, SetupStatus::Finished] {
            cfg.setup = status;
            cfg.save(&root).unwrap();
            let mut loaded = LauncherConfig::load(&root);
            assert_eq!(loaded.setup, status);
            loaded.skip_intro = false;
            loaded.save(&root).unwrap();
            assert_eq!(LauncherConfig::load(&root), loaded);
        }
    }
}
