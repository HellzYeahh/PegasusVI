//! Tab 4: 1-Click Backup-Safe SHA-256 Verified Save Migrator & Non-Destructive Mod Manager.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use walkdir::WalkDir;

mod migration;

use crate::runtime::format_timestamp_display;
pub use migration::*;

pub const TITLE_ID: &str = "7952987A";
pub const BUILTIN_TRAINER_DLL: &str = "pegasus_trainer.dll";

const DISABLED_SUFFIX: &str = ".disabled";
const TRAINER_SIDECAR_FILES: &[&str] = &[
    "pegasus_trainer.ini",
    "pegasus_trainer_waypoints.ini",
    "pegasus_trainer_collected.ini",
];

fn strip_disabled_suffix(name: &str) -> Option<&str> {
    if name.len() <= DISABLED_SUFFIX.len() {
        return None;
    }
    let split = name.len() - DISABLED_SUFFIX.len();
    name.get(split..)
        .filter(|tail| tail.eq_ignore_ascii_case(DISABLED_SUFFIX))
        .map(|_| &name[..split])
}

fn is_trainer_sidecar_file(name: &str) -> bool {
    TRAINER_SIDECAR_FILES
        .iter()
        .any(|&sidecar| name.eq_ignore_ascii_case(sidecar))
}

pub fn is_builtin_trainer(name: &str) -> bool {
    name.eq_ignore_ascii_case(BUILTIN_TRAINER_DLL)
}

#[derive(Debug, Clone, Default)]
pub struct SaveSlotSummary {
    pub saves_dir: PathBuf,
    pub file_count: usize,
    pub total_bytes: u64,
    pub last_modified: Option<String>,
    pub backup_count: usize,
    pub detected_sources: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct MigrateReport {
    pub backup_dir: Option<PathBuf>,
    pub files_copied: usize,
    pub bytes_copied: u64,
    pub sha256_verified: usize,
}

#[derive(Debug, Clone)]
pub struct ModItem {
    pub name: String,
    pub display_name: String,
    pub enabled: bool,
    pub disabled_in_place: bool,
    pub builtin_trainer: bool,
    pub file_count: usize,
    pub total_bytes: u64,
    pub kind_tag: String,
}

pub fn saves_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("data").join(TITLE_ID).join("saves")
}

pub fn backups_root(runtime_root: &Path) -> PathBuf {
    runtime_root.join("backups")
}

pub fn mods_enabled_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("mods")
}

pub fn mods_disabled_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("mods_disabled")
}

/// Scans current saves, backups, and candidate external save directories (never mutates files).
pub fn inspect_saves(runtime_root: &Path) -> SaveSlotSummary {
    let dest = saves_dir(runtime_root);
    let mut file_count = 0usize;
    let mut total_bytes = 0u64;
    let mut latest: Option<SystemTime> = None;

    if dest.is_dir() {
        for ent in WalkDir::new(&dest).into_iter().flatten() {
            if ent.file_type().is_file() {
                file_count += 1;
                if let Ok(meta) = ent.metadata() {
                    total_bytes += meta.len();
                    if let Ok(m) = meta.modified() {
                        latest = Some(latest.map_or(m, |prev| prev.max(m)));
                    }
                }
            }
        }
    }

    let backup_count = fs::read_dir(backups_root(runtime_root))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| {
            e.file_type().is_ok_and(|t| t.is_dir())
                && e.file_name().to_string_lossy().starts_with("saves_")
        })
        .count();

    let mut detected_sources = Vec::new();
    let dest_canon = fs::canonicalize(&dest).ok();

    let mut push_candidate = |cand: PathBuf| {
        if !cand.is_dir() {
            return;
        }
        if let (Some(c1), Ok(c2)) = (&dest_canon, fs::canonicalize(&cand))
            && c1 == &c2
        {
            return;
        }
        let has_files = WalkDir::new(&cand)
            .follow_root_links(false)
            .max_depth(5)
            .into_iter()
            .flatten()
            .any(|e| e.file_type().is_file());
        if has_files && !detected_sources.contains(&cand) {
            detected_sources.push(cand);
        }
    };

    // Check `%LOCALAPPDATA%` and sibling folders for previous installations' save folders.
    if let Some(lad) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        push_candidate(
            lad.join("pegasus")
                .join("data")
                .join(TITLE_ID)
                .join("saves"),
        );
        push_candidate(
            lad.join("PegasusVI")
                .join("data")
                .join(TITLE_ID)
                .join("saves"),
        );
    }
    if let Some(parent) = runtime_root.parent()
        && let Ok(rd) = fs::read_dir(parent)
    {
        for ent in rd.flatten() {
            let p = ent.path();
            if ent.file_type().is_ok_and(|t| t.is_dir()) {
                push_candidate(saves_dir(&p));
                push_candidate(p.join("saves"));
            }
        }
    }

    SaveSlotSummary {
        saves_dir: dest,
        file_count,
        total_bytes,
        last_modified: latest.map(format_timestamp_display),
        backup_count,
        detected_sources,
    }
}

/// Validates a single mod filename/folder name strictly against path traversal.
pub fn validate_single_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains(['/', '\\', ':', '\0'])
        || name.contains("..")
    {
        bail!("invalid mod entry name: {name}");
    }
    Ok(())
}

/// Scans `mods\` (enabled + `.disabled` suffix entries) and `mods_disabled\` (disabled)
/// non-destructively. Pins the built-in `F5` Cheat & Director Menu (`pegasus_trainer.dll`)
/// first and hides its INI sidecar config/waypoint files from accidental disabling.
pub fn scan_mods(runtime_root: &Path) -> Vec<ModItem> {
    let mut items = Vec::new();
    for (dir, in_enabled_dir) in [
        (mods_enabled_dir(runtime_root), true),
        (mods_disabled_dir(runtime_root), false),
    ] {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let path = ent.path();
            let Some(raw_name) = ent.file_name().to_str().map(ToOwned::to_owned) else {
                continue;
            };
            let is_dir = path.is_dir();
            if !is_dir && is_trainer_sidecar_file(&raw_name) {
                continue;
            }
            let (name, enabled, disabled_in_place) = if in_enabled_dir && !is_dir {
                if let Some(base) = strip_disabled_suffix(&raw_name) {
                    (base.to_owned(), false, true)
                } else {
                    (raw_name, true, false)
                }
            } else {
                (raw_name, in_enabled_dir, false)
            };
            let builtin_trainer = !is_dir && is_builtin_trainer(&name);
            let (file_count, total_bytes, kind_tag) = if is_dir {
                let mut fc = 0usize;
                let mut tb = 0u64;
                for w in WalkDir::new(&path).into_iter().flatten() {
                    if w.file_type().is_file() {
                        fc += 1;
                        tb += w.metadata().map(|m| m.len()).unwrap_or(0);
                    }
                }
                (fc, tb, "FOLDER".to_owned())
            } else {
                let ext = Path::new(&name)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_uppercase())
                    .unwrap_or_else(|| "FILE".to_owned());
                let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
                let tag = if builtin_trainer {
                    "F5 MENU".to_owned()
                } else {
                    ext
                };
                (1, size, tag)
            };
            let display_name = if builtin_trainer {
                "F5 Cheat & Director Menu (pegasus_trainer.dll)".to_owned()
            } else {
                name.clone()
            };
            items.push(ModItem {
                name,
                display_name,
                enabled,
                disabled_in_place,
                builtin_trainer,
                file_count,
                total_bytes,
                kind_tag,
            });
        }
    }
    items.sort_by(|a, b| {
        b.builtin_trainer
            .cmp(&a.builtin_trainer)
            .then_with(|| b.enabled.cmp(&a.enabled))
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
    });
    items
}

fn find_in_place_disabled(enabled_dir: &Path, base_name: &str) -> Option<PathBuf> {
    let direct = enabled_dir.join(format!("{base_name}{DISABLED_SUFFIX}"));
    if direct.exists() {
        return Some(direct);
    }
    let rd = fs::read_dir(enabled_dir).ok()?;
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        if let Some(raw) = ent.file_name().to_str()
            && let Some(stripped) = strip_disabled_suffix(raw)
            && stripped.eq_ignore_ascii_case(base_name)
        {
            return Some(p);
        }
    }
    None
}

/// Toggles a mod cleanly between enabled (`mods\`) and disabled (`mods_disabled\`),
/// and also seamlessly re-enables in-place `mods\<name>.disabled` files via rename.
pub fn toggle_mod(runtime_root: &Path, mod_name: &str, currently_enabled: bool) -> Result<bool> {
    validate_single_name(mod_name)?;
    let enabled_dir = mods_enabled_dir(runtime_root);
    let disabled_dir = mods_disabled_dir(runtime_root);
    if currently_enabled {
        let src = enabled_dir.join(mod_name);
        if !src.exists() {
            bail!("mod entry not found: {}", src.display());
        }
        fs::create_dir_all(&disabled_dir)
            .with_context(|| format!("creating {}", disabled_dir.display()))?;
        let dst = disabled_dir.join(mod_name);
        if dst.exists() {
            bail!(
                "cannot toggle '{mod_name}': destination already exists at {}",
                dst.display()
            );
        }
        fs::rename(&src, &dst)
            .with_context(|| format!("moving {} -> {}", src.display(), dst.display()))?;
        Ok(false)
    } else {
        let dst = enabled_dir.join(mod_name);
        if dst.exists() {
            bail!(
                "cannot toggle '{mod_name}': destination already exists at {}",
                dst.display()
            );
        }
        let from_disabled_dir = disabled_dir.join(mod_name);
        let src = if from_disabled_dir.exists() {
            from_disabled_dir
        } else if let Some(in_place) = find_in_place_disabled(&enabled_dir, mod_name) {
            in_place
        } else {
            bail!("mod entry not found: {}", from_disabled_dir.display());
        };
        fs::create_dir_all(&enabled_dir)
            .with_context(|| format!("creating {}", enabled_dir.display()))?;
        fs::rename(&src, &dst)
            .with_context(|| format!("moving {} -> {}", src.display(), dst.display()))?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) struct Fixture(pub PathBuf);

    impl Fixture {
        pub fn new() -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let root = std::env::temp_dir().join(format!(
                "launcher-saves-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn save_migration_always_creates_verified_backup_before_copy() {
        let root = &Fixture::new().0;
        let rt = root.join("runtime");
        let src = root.join("old_saves");

        fs::create_dir_all(saves_dir(&rt)).unwrap();
        fs::write(saves_dir(&rt).join("slot0.sav"), b"EXISTING_USER_SAVE_V1").unwrap();

        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("slot0.sav"), b"MIGRATED_SAVE_V2").unwrap();
        fs::write(src.join("slot1.sav"), b"EXTRA_SLOT").unwrap();

        let report = migrate_saves_safely(&src, &rt).unwrap();
        assert_eq!(report.files_copied, 2);
        assert_eq!(report.sha256_verified, 2);
        let bak = report.backup_dir.expect("must have created backup");
        assert_eq!(
            fs::read(bak.join("slot0.sav")).unwrap(),
            b"EXISTING_USER_SAVE_V1"
        );
        assert_eq!(
            fs::read(saves_dir(&rt).join("slot0.sav")).unwrap(),
            b"MIGRATED_SAVE_V2"
        );
    }

    #[test]
    fn mod_toggle_moves_non_destructively_and_blocks_traversal() {
        let root = &Fixture::new().0;
        fs::create_dir_all(mods_enabled_dir(root)).unwrap();
        fs::write(mods_enabled_dir(root).join("camera.asi"), b"MODDATA").unwrap();

        // Path traversal must be rejected.
        assert!(toggle_mod(root, "../evil.dll", true).is_err());
        assert!(toggle_mod(root, "sub\\mod.asi", true).is_err());

        // Disable then re-enable.
        let now_enabled = toggle_mod(root, "camera.asi", true).unwrap();
        assert!(!now_enabled);
        assert!(mods_disabled_dir(root).join("camera.asi").is_file());
        assert!(!mods_enabled_dir(root).join("camera.asi").exists());

        let re_enabled = toggle_mod(root, "camera.asi", false).unwrap();
        assert!(re_enabled);
        assert!(mods_enabled_dir(root).join("camera.asi").is_file());
    }

    #[test]
    fn builtin_trainer_is_pinned_first_filters_ini_sidecars_and_toggles_cleanly() {
        let root = &Fixture::new().0;
        let mods_dir = mods_enabled_dir(root);
        fs::create_dir_all(&mods_dir).unwrap();
        fs::write(mods_dir.join("aaa_other.asi"), b"OTHER").unwrap();
        fs::write(mods_dir.join(BUILTIN_TRAINER_DLL), b"TRAINER_DLL").unwrap();
        fs::write(mods_dir.join("pegasus_trainer.ini"), b"[trainer]\n").unwrap();
        fs::write(mods_dir.join("pegasus_trainer_waypoints.ini"), b"").unwrap();
        fs::write(mods_dir.join("pegasus_trainer_collected.ini"), b"").unwrap();

        let mods = scan_mods(root);
        assert_eq!(mods.len(), 2, "trainer INI sidecars must be filtered out");
        assert_eq!(mods[0].name, BUILTIN_TRAINER_DLL);
        assert!(mods[0].builtin_trainer);
        assert!(mods[0].enabled);
        assert_eq!(mods[0].kind_tag, "F5 MENU");
        assert_eq!(mods[1].name, "aaa_other.asi");

        // 1-click disable moves only the DLL and preserves user INI sidecars in mods\.
        assert!(!toggle_mod(root, BUILTIN_TRAINER_DLL, true).unwrap());
        assert!(mods_disabled_dir(root).join(BUILTIN_TRAINER_DLL).is_file());
        assert!(mods_dir.join("pegasus_trainer.ini").is_file());
        let after_disable = scan_mods(root);
        assert_eq!(after_disable[0].name, BUILTIN_TRAINER_DLL);
        assert!(!after_disable[0].enabled);

        // 1-click re-enable restores mods\pegasus_trainer.dll.
        assert!(toggle_mod(root, BUILTIN_TRAINER_DLL, false).unwrap());
        assert!(mods_dir.join(BUILTIN_TRAINER_DLL).is_file());
    }

    #[test]
    fn in_place_disabled_suffix_trainer_is_detected_and_reenabled() {
        let root = &Fixture::new().0;
        let mods_dir = mods_enabled_dir(root);
        fs::create_dir_all(&mods_dir).unwrap();
        fs::write(mods_dir.join("pegasus_trainer.dll.disabled"), b"TRAINER").unwrap();

        let mods = scan_mods(root);
        assert_eq!(mods.len(), 1);
        assert_eq!(mods[0].name, BUILTIN_TRAINER_DLL);
        assert!(mods[0].builtin_trainer);
        assert!(!mods[0].enabled);
        assert!(mods[0].disabled_in_place);
        assert_eq!(mods[0].kind_tag, "F5 MENU");

        assert!(toggle_mod(root, BUILTIN_TRAINER_DLL, false).unwrap());
        assert!(mods_dir.join(BUILTIN_TRAINER_DLL).is_file());
        assert!(!mods_dir.join("pegasus_trainer.dll.disabled").exists());
    }
}
