//! Tab 4: 1-Click Backup-Safe SHA-256 Verified Save Migrator & Non-Destructive Mod Manager.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use walkdir::WalkDir;

use crate::crypto::sha256_file;
use crate::runtime::{format_timestamp_compact, format_timestamp_display};

pub const TITLE_ID: &str = "7952987A";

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
    pub enabled: bool,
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
        if let (Some(c1), Ok(c2)) = (&dest_canon, fs::canonicalize(&cand)) {
            if c1 == &c2 {
                return;
            }
        }
        let has_files = WalkDir::new(&cand)
            .max_depth(3)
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
    if let Some(parent) = runtime_root.parent() {
        if let Ok(rd) = fs::read_dir(parent) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    push_candidate(p.join("data").join(TITLE_ID).join("saves"));
                    push_candidate(p.join("saves"));
                }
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

/// Validates a relative path so copy operations can never escape the target directory.
fn validate_safe_rel_path(rel: &Path) -> Result<()> {
    if rel.is_absolute() {
        bail!("refusing absolute relative path: {}", rel.display());
    }
    for comp in rel.components() {
        if !matches!(comp, Component::Normal(_)) {
            bail!("refusing traversal component in path: {}", rel.display());
        }
    }
    Ok(())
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

/// Creates a timestamped backup of `data\7952987A\saves\` into `backups\saves_<YYYYMMDD_HHMMSS>\`
/// and verifies every copied file via SHA-256.
pub fn backup_current_saves(runtime_root: &Path) -> Result<Option<(PathBuf, usize)>> {
    let src = saves_dir(runtime_root);
    if !src.is_dir() {
        return Ok(None);
    }
    let files: Vec<PathBuf> = WalkDir::new(&src)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    if files.is_empty() {
        return Ok(None);
    }

    let stamp = format_timestamp_compact(SystemTime::now());
    let mut dst_root = backups_root(runtime_root).join(format!("saves_{stamp}"));
    let mut suffix = 1u32;
    while dst_root.exists() {
        dst_root = backups_root(runtime_root).join(format!("saves_{stamp}_{suffix}"));
        suffix += 1;
    }
    fs::create_dir_all(&dst_root)
        .with_context(|| format!("creating backup dir {}", dst_root.display()))?;

    let mut copied = 0usize;
    for src_file in files {
        let rel = src_file
            .strip_prefix(&src)
            .context("computing relative save path")?;
        validate_safe_rel_path(rel)?;
        let dst_file = dst_root.join(rel);
        if let Some(parent) = dst_file.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(&src_file, &dst_file).with_context(|| {
            format!(
                "backing up {} -> {}",
                src_file.display(),
                dst_file.display()
            )
        })?;
        let src_hash = sha256_file(&src_file)?;
        let dst_hash = sha256_file(&dst_file)?;
        if src_hash != dst_hash {
            bail!(
                "SHA-256 verification failed during backup for {}",
                rel.display()
            );
        }
        copied += 1;
    }

    Ok(Some((dst_root, copied)))
}

/// Migrates saves from `source_dir` into `data\7952987A\saves\`:
/// 1. Refuses if `source_dir` is identical to destination or empty.
/// 2. ALWAYS backs up any existing destination saves into `backups\saves_<timestamp>\` first.
/// 3. Copies every file and verifies exact SHA-256 equality via Windows CNG `BCrypt`.
pub fn migrate_saves_safely(source_dir: &Path, runtime_root: &Path) -> Result<MigrateReport> {
    if !source_dir.is_dir() {
        bail!(
            "source save folder does not exist: {}",
            source_dir.display()
        );
    }
    let dest = saves_dir(runtime_root);
    if let (Ok(c_src), Ok(c_dst)) = (fs::canonicalize(source_dir), fs::canonicalize(&dest)) {
        if c_src == c_dst {
            bail!("source folder is already the active saves directory");
        }
    }

    // If user picked a parent folder containing `data\7952987A\saves`, resolve cleanly into it.
    let effective_src = if source_dir
        .join("data")
        .join(TITLE_ID)
        .join("saves")
        .is_dir()
    {
        source_dir.join("data").join(TITLE_ID).join("saves")
    } else if source_dir.join(TITLE_ID).join("saves").is_dir() {
        source_dir.join(TITLE_ID).join("saves")
    } else if source_dir.join("saves").is_dir() {
        source_dir.join("saves")
    } else {
        source_dir.to_path_buf()
    };

    let src_files: Vec<PathBuf> = WalkDir::new(&effective_src)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    if src_files.is_empty() {
        bail!("no save files found under {}", effective_src.display());
    }

    // Step 1: Mandatory timestamped backup of any existing saves BEFORE modifying destination.
    let backup_dir = backup_current_saves(runtime_root)?.map(|(p, _)| p);

    fs::create_dir_all(&dest)
        .with_context(|| format!("creating saves destination {}", dest.display()))?;

    let mut files_copied = 0usize;
    let mut bytes_copied = 0u64;
    let mut sha256_verified = 0usize;

    for src_file in src_files {
        let rel = src_file
            .strip_prefix(&effective_src)
            .context("computing relative source save path")?;
        validate_safe_rel_path(rel)?;
        let dst_file = dest.join(rel);
        if let Some(parent) = dst_file.parent() {
            fs::create_dir_all(parent)?;
        }
        let n = fs::copy(&src_file, &dst_file).with_context(|| {
            format!(
                "copying save {} -> {}",
                src_file.display(),
                dst_file.display()
            )
        })?;
        let src_hash = sha256_file(&src_file)?;
        let dst_hash = sha256_file(&dst_file)?;
        if src_hash != dst_hash {
            bail!(
                "SHA-256 verification mismatch after migrating {} (src={src_hash}, dst={dst_hash})",
                rel.display()
            );
        }
        files_copied += 1;
        bytes_copied += n;
        sha256_verified += 1;
    }

    Ok(MigrateReport {
        backup_dir,
        files_copied,
        bytes_copied,
        sha256_verified,
    })
}

/// Scans `mods\` (enabled) and `mods_disabled\` (disabled) non-destructively.
pub fn scan_mods(runtime_root: &Path) -> Vec<ModItem> {
    let mut items = Vec::new();
    for (dir, enabled) in [
        (mods_enabled_dir(runtime_root), true),
        (mods_disabled_dir(runtime_root), false),
    ] {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let path = ent.path();
            let Some(name) = ent.file_name().to_str().map(ToOwned::to_owned) else {
                continue;
            };
            let is_dir = path.is_dir();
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
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_uppercase())
                    .unwrap_or_else(|| "FILE".to_owned());
                let size = ent.metadata().map(|m| m.len()).unwrap_or(0);
                (1, size, ext)
            };
            items.push(ModItem {
                name,
                enabled,
                file_count,
                total_bytes,
                kind_tag,
            });
        }
    }
    items.sort_by(|a, b| {
        b.enabled.cmp(&a.enabled).then_with(|| {
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase())
        })
    });
    items
}

/// Toggles a mod cleanly by moving it between `mods\` and `mods_disabled\` (never deletes).
pub fn toggle_mod(runtime_root: &Path, mod_name: &str, currently_enabled: bool) -> Result<bool> {
    validate_single_name(mod_name)?;
    let (src_dir, dst_dir) = if currently_enabled {
        (
            mods_enabled_dir(runtime_root),
            mods_disabled_dir(runtime_root),
        )
    } else {
        (
            mods_disabled_dir(runtime_root),
            mods_enabled_dir(runtime_root),
        )
    };
    let src = src_dir.join(mod_name);
    if !src.exists() {
        bail!("mod entry not found: {}", src.display());
    }
    fs::create_dir_all(&dst_dir).with_context(|| format!("creating {}", dst_dir.display()))?;
    let dst = dst_dir.join(mod_name);
    if dst.exists() {
        bail!(
            "cannot toggle '{mod_name}': destination already exists at {}",
            dst.display()
        );
    }
    fs::rename(&src, &dst)
        .with_context(|| format!("moving {} -> {}", src.display(), dst.display()))?;
    Ok(!currently_enabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_migration_always_creates_verified_backup_before_copy() {
        let root = std::env::temp_dir().join("pegasus_launcher_save_mig_test");
        let _ = fs::remove_dir_all(&root);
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

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn mod_toggle_moves_non_destructively_and_blocks_traversal() {
        let root = std::env::temp_dir().join("pegasus_launcher_mod_toggle_test");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(mods_enabled_dir(&root)).unwrap();
        fs::write(mods_enabled_dir(&root).join("camera.asi"), b"MODDATA").unwrap();

        // Path traversal must be rejected.
        assert!(toggle_mod(&root, "../evil.dll", true).is_err());
        assert!(toggle_mod(&root, "sub\\mod.asi", true).is_err());

        // Disable then re-enable.
        let now_enabled = toggle_mod(&root, "camera.asi", true).unwrap();
        assert!(!now_enabled);
        assert!(mods_disabled_dir(&root).join("camera.asi").is_file());
        assert!(!mods_enabled_dir(&root).join("camera.asi").exists());

        let re_enabled = toggle_mod(&root, "camera.asi", false).unwrap();
        assert!(re_enabled);
        assert!(mods_enabled_dir(&root).join("camera.asi").is_file());

        let _ = fs::remove_dir_all(&root);
    }
}
