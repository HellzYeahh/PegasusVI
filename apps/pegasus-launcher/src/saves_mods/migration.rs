//! Preview is read-only. Build and verify an independent tree before moving any live directory.
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf, Prefix};
use std::time::SystemTime;

use anyhow::{Result, anyhow, bail, ensure};
use windows::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_READ, FILE_SHARE_WRITE,
};

use super::{MigrateReport, TITLE_ID, backups_root, saves_dir};
use crate::crypto::sha256_file;
use crate::runtime::{format_timestamp_compact, handle_is_unsafe_reparse, path_is_unsafe_reparse};

#[cfg(test)]
mod tests;

// Directory entries matter too: an absent, empty or newly populated target must compare differently.
type Tree = BTreeMap<PathBuf, Option<(u64, String)>>;

#[derive(Clone, PartialEq, Eq)]
pub struct MigrationPreview {
    pub source_dir: PathBuf,
    pub file_count: usize,
    pub total_bytes: u64,
    pub target_dir: PathBuf,
    pub backup_dir: Option<PathBuf>,
    selection: PathBuf,
    stamp: SystemTime,
    incoming: Tree,
    previous: Option<Tree>,
}

impl MigrationPreview {
    /// Incoming files in stable relative-path order. No filesystem access during rendering.
    pub fn file_list(&self) -> Vec<(&Path, u64)> {
        self.incoming
            .iter()
            .filter_map(|(path, entry)| {
                let (size, _) = entry.as_ref()?;
                Some((path.as_path(), *size))
            })
            .collect()
    }
}

const UNSAFE: &str = "Choose local save folders without links, redirects or invalid names.";
const INVALID: &str = "Choose an old installation or a non-empty PegasusVI save folder.";
const CHANGED: &str = "The save folders changed. Preview them again before importing.";
const COLLISION: &str = "Conflicting save paths found. Check the selected folders.";
const BACKUP: &str = "Cannot use the backup folder. Check permissions and preview again.";

fn valid_name(name: &str) -> bool {
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    !name.is_empty()
        && !name.ends_with(['.', ' '])
        && !name.contains([':', '\\', '/', '<', '>', '|', '"', '?', '*'])
        && !name.chars().any(char::is_control)
        && !matches!(
            base.as_str(),
            "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
        )
        && !base
            .strip_prefix("COM")
            .or_else(|| base.strip_prefix("LPT"))
            .is_some_and(|n| n.chars().count() == 1 && "0123456789¹²³".contains(n))
}

// Reject network/device paths and parent traversal before the first filesystem lookup.
fn local(path: &Path) -> Result<PathBuf> {
    ensure!(!path.as_os_str().is_empty(), UNSAFE);
    for part in path.components() {
        match part {
            Component::Prefix(p)
                if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
                    && path.is_absolute() => {}
            Component::RootDir | Component::CurDir => {}
            Component::Normal(s) if s.to_str().is_some_and(valid_name) => {}
            _ => bail!(UNSAFE),
        }
    }
    Ok(std::path::absolute(path)?)
}

fn plain_path(path: &Path, meta: &fs::Metadata) -> bool {
    !path_is_unsafe_reparse(path, meta)
}

fn plain_handle(file: &File, meta: &fs::Metadata) -> bool {
    !handle_is_unsafe_reparse(file, meta)
}

// Hold ancestors without delete sharing through publication. Inspect each component itself,
// including dangling junctions, before attempting to open the next one.
fn directories(path: &Path, create: bool) -> Result<Option<Vec<File>>> {
    let mut pins = Vec::new();
    for dir in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        let open = || {
            File::options()
                .access_mode(0)
                .share_mode((FILE_SHARE_READ | FILE_SHARE_WRITE).0)
                .custom_flags((FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS).0)
                .open(dir)
        };
        let file = match open() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if !create {
                    return Ok(None);
                }
                fs::create_dir(dir)?;
                open()?
            }
            other => other?,
        };
        let meta = file.metadata()?;
        ensure!(plain_handle(&file, &meta) && meta.is_dir(), UNSAFE);
        pins.push(file);
    }
    Ok(Some(pins))
}

fn resolve(selection: &Path) -> Result<PathBuf> {
    let _pins = directories(selection, false)?.ok_or_else(|| anyhow!(INVALID))?;
    let name = selection
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    if name == "saves" || name == "old_saves" || name.starts_with("saves_") {
        check_title(selection)?;
        return Ok(selection.to_owned());
    }
    let mut found = None;
    for path in [
        saves_dir(selection),
        selection.join(TITLE_ID).join("saves"),
        selection.join("saves"),
        saves_dir(&selection.join("pegasus-v2")),
        saves_dir(&selection.join("pegasus")),
    ] {
        if directories(&path, false)?.is_some() {
            check_title(&path)?;
            ensure!(found.replace(path).is_none(), COLLISION);
        }
    }
    found.ok_or_else(|| anyhow!(INVALID))
}

fn check_title(path: &Path) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        && parent.len() == 8
        && parent.bytes().all(|b| b.is_ascii_hexdigit())
    {
        ensure!(parent.eq_ignore_ascii_case(TITLE_ID), INVALID);
    }
    Ok(())
}

fn open_save(path: &Path) -> Result<(Vec<File>, File)> {
    const FILE_ATTR_RECALL_ON_DATA_ACCESS: u32 = 0x0040_0000;
    let pins = directories(path.parent().unwrap(), false)?.ok_or_else(|| anyhow!(CHANGED))?;
    let file = File::options()
        .read(true)
        .share_mode(FILE_SHARE_READ.0)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT.0)
        .open(path)?;
    let meta = file.metadata()?;
    ensure!(plain_handle(&file, &meta) && meta.is_file(), UNSAFE);
    let attrs = meta.file_attributes();
    let file = if (attrs & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0
        && (attrs & FILE_ATTR_RECALL_ON_DATA_ACCESS) != 0
    {
        // Reopen verified OneDrive cloud placeholder without FILE_FLAG_OPEN_REPARSE_POINT so reads hydrate.
        drop(file);
        let hydrated = File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ.0)
            .open(path)?;
        let hmeta = hydrated.metadata()?;
        ensure!(plain_handle(&hydrated, &hmeta) && hmeta.is_file(), UNSAFE);
        hydrated
    } else {
        file
    };
    Ok((pins, file))
}

fn snapshot(root: &Path, source: bool) -> Result<Option<Tree>> {
    let Some(_pins) = directories(root, false)? else {
        return Ok(None);
    };
    let mut tree = Tree::new();
    let mut pending = vec![root.to_owned()];
    while let Some(dir) = pending.pop() {
        let _guard = directories(&dir, false)?.ok_or_else(|| anyhow!(CHANGED))?;
        for item in fs::read_dir(&dir)? {
            let entry = item?;
            ensure!(entry.file_name().to_str().is_some_and(valid_name), UNSAFE);
            let meta = entry.metadata()?;
            ensure!(
                plain_path(&entry.path(), &meta) && (meta.is_dir() || meta.is_file()),
                UNSAFE
            );
            let rel = entry.path().strip_prefix(root)?.to_owned();
            if meta.is_dir() {
                ensure!(!source || rel.iter().count() <= 4, INVALID);
                pending.push(entry.path());
            }
            tree.insert(rel, meta.is_file().then(|| (meta.len(), String::new())));
        }
    }
    if source {
        validate_layout(&tree)?;
    }
    for (rel, item) in &mut tree {
        if let Some((_, hash)) = item {
            let path = root.join(rel);
            let _guard = open_save(&path)?;
            *hash = sha256_file(&path).map_err(|_| anyhow!("Unable to verify save data."))?;
        }
    }
    Ok(Some(tree))
}

// XGameSave has two on-disk layouts. Older containers use encoded blob names. Newer
// containers have committed vN directories, each with its own manifest and numbered blobs.
// Keep flat .sav slots supported by the original launcher as well.
fn validate_layout(tree: &Tree) -> Result<()> {
    let hex_id = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    let index = |s: &str| s.parse::<u64>().is_ok_and(|i| i.to_string() == s);
    let mut data = false;
    for (rel, entry) in tree {
        let Some((size, _)) = entry else { continue };
        let parts: Vec<_> = rel.iter().map(|s| s.to_str().unwrap()).collect();
        let payload = match parts.as_slice() {
            [slot] if slot.to_ascii_lowercase().ends_with(".sav") && slot.len() > 4 => true,
            [user, _, slot, blob]
                if hex_id(user)
                    && !slot.contains(['~', '.'])
                    && (*blob == ".display" || !blob.contains('.')) =>
            {
                *blob != ".display"
            }
            [user, _, slot, rev, blob]
                if hex_id(user)
                    && slot.rsplit_once('~').is_some_and(|(_, hash)| hex_id(hash))
                    && rev.strip_prefix('v').is_some_and(|n| n != "0" && index(n))
                    && (*blob == "manifest" || index(blob)) =>
            {
                let manifest = rel.with_file_name("manifest");
                ensure!(matches!(tree.get(&manifest), Some(Some((1.., _)))), INVALID);
                *blob != "manifest"
            }
            _ => bail!(INVALID),
        };
        data |= payload && *size > 0;
    }
    ensure!(data, INVALID);
    Ok(())
}

// Mirror xgamesave::container_dir for legacy encoded names. Without this match the
// runtime would silently discard an imported legacy slot if a newer layout exists.
fn slot_key(slot: &Path) -> PathBuf {
    let Some(name) = slot.iter().nth(2).and_then(|s| s.to_str()) else {
        return slot.to_owned();
    };
    if !name.is_ascii() || name.contains(['~', '.']) {
        return slot.to_owned();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut bytes = name.bytes();
    while let Some(mut b) = bytes.next() {
        if b == b'%' {
            let (Some(a), Some(c)) = (bytes.next(), bytes.next()) else {
                return slot.to_owned();
            };
            let Ok(decoded) = u8::from_str_radix(&format!("{}{}", a as char, c as char), 16) else {
                return slot.to_owned();
            };
            b = decoded;
        }
        hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    slot.with_file_name(format!("{:.100}~{hash:016x}", name))
}

// A newer vN left alongside an older import would silently win when the game loads.
// Replace matching containers as units. Preserve all unrelated slots and auxiliary files.
fn merged(incoming: &Tree, current: Option<&Tree>) -> Result<Tree> {
    let mut names = BTreeMap::new();
    for (rel, entry) in current.into_iter().flatten().chain(incoming) {
        let key = rel.to_string_lossy().to_uppercase();
        let value = (rel, entry.is_some());
        if let Some(prev) = names.insert(key, value) {
            ensure!(prev == value, COLLISION);
        }
    }
    let slot = |rel: &Path| rel.iter().take(3).collect::<PathBuf>();
    let mut replaced = BTreeMap::new();
    for (rel, item) in incoming {
        if item.is_some() {
            let name = slot(rel);
            if let Some(other) = replaced.insert(slot_key(&name), name.clone()) {
                ensure!(other == name, COLLISION);
            }
        }
    }
    let mut result = incoming.clone();
    for (rel, entry) in current.into_iter().flatten() {
        if !replaced.contains_key(&slot_key(&slot(rel))) {
            result.insert(rel.clone(), entry.clone());
        }
    }
    Ok(result)
}

fn backup_path(root: &Path, stamp: SystemTime) -> Result<PathBuf> {
    let parent = backups_root(root);
    let _pins = directories(&parent, false)?;
    let suffix = stamp.duration_since(SystemTime::UNIX_EPOCH)?.subsec_nanos();
    let path = parent.join(format!(
        "saves_{}_{suffix:09}",
        format_timestamp_compact(stamp)
    ));
    ensure!(directories(&path, false)?.is_none(), BACKUP);
    Ok(path)
}

fn plan(selection: PathBuf, root: &Path, stamp: SystemTime) -> Result<MigrationPreview> {
    let source_dir = resolve(&selection)?;
    let target_dir = saves_dir(root);
    let backup = backup_path(root, stamp)?;
    let _pins = directories(&target_dir, false)?;
    let canonical = |p: &Path| -> Result<PathBuf> {
        let existing = p
            .ancestors()
            .find(|a| a.exists())
            .ok_or_else(|| anyhow!(UNSAFE))?;
        let path = existing.canonicalize()?.join(p.strip_prefix(existing)?);
        Ok(PathBuf::from(path.to_string_lossy().to_uppercase()))
    };
    let src = canonical(&source_dir)?;
    for other in [&target_dir, &backup] {
        let path = canonical(other)?;
        ensure!(
            !src.starts_with(&path) && !path.starts_with(&src),
            COLLISION
        );
    }
    let incoming = snapshot(&source_dir, true)?.ok_or_else(|| anyhow!(INVALID))?;
    let previous = snapshot(&target_dir, false)?;
    merged(&incoming, previous.as_ref())?;
    let file_count = incoming.values().flatten().count();
    let total_bytes = incoming
        .values()
        .flatten()
        .try_fold(0u64, |total, (size, _)| total.checked_add(*size))
        .ok_or_else(|| anyhow!(INVALID))?;
    Ok(MigrationPreview {
        source_dir,
        target_dir,
        file_count,
        total_bytes,
        backup_dir: previous.as_ref().map(|_| backup),
        selection,
        stamp,
        incoming,
        previous,
    })
}

/// Read-only. The selected root, resolved folders, file lists and hashes are bound to confirmation.
pub fn preview_migration(source: &Path, runtime_root: &Path) -> Result<MigrationPreview> {
    plan(local(source)?, &local(runtime_root)?, SystemTime::now())
}

// Only ever write in a newly created sibling. Never truncate an existing path, even on
// a case-insensitive volume, a short-name alias, or a hard-linked save blob.
fn stage_tree(
    dest: &Path,
    expected: &Tree,
    from: impl Fn(&Path) -> PathBuf,
    publish: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let parent = dest.parent().unwrap();
    let _pins = directories(parent, true)?;
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_nanos();
    let stage = parent.join(format!(".saves-{}-{nonce}", std::process::id()));
    fs::create_dir(&stage)?;
    let mut created = Vec::new();
    let result = (|| {
        for (rel, item) in expected {
            let out = stage.join(rel);
            let _parents =
                directories(out.parent().unwrap(), false)?.ok_or_else(|| anyhow!(CHANGED))?;
            if item.is_none() {
                fs::create_dir(&out)?;
                created.push((out, true));
                continue;
            }
            let (_input, mut input) = open_save(&from(rel))?;
            let mut output = File::create_new(&out)?;
            created.push((out, false));
            io::copy(&mut input, &mut output)?;
            output.sync_all()?;
        }
        ensure!(
            snapshot(&stage, false)?.as_ref() == Some(expected),
            "Save copy verification failed."
        );
        publish(&stage)
    })();
    if result.is_err() {
        // Never recurse into a changed or redirected tree on a failed import.
        for (path, dir) in created.into_iter().rev() {
            if let Ok(Some(_parents)) = directories(path.parent().unwrap(), false)
                && path.symlink_metadata().is_ok_and(|m| plain_path(&path, &m))
            {
                let _ = if dir {
                    fs::remove_dir(path)
                } else {
                    fs::remove_file(path)
                };
            }
        }
        let _ = fs::remove_dir(stage);
    }
    result
}

fn move_to_free_path(from: &Path, to: &Path) -> Result<()> {
    ensure!(directories(to, false)?.is_none(), COLLISION);
    let meta = from.symlink_metadata()?;
    ensure!(plain_path(from, &meta) && meta.is_dir(), UNSAFE);
    fs::rename(from, to)?;
    Ok(())
}

// Keep the original directory intact as the backup, with all metadata and hard links.
// No fallible work follows the final same-volume rename.
fn publish(preview: &MigrationPreview, staged: &Path) -> Result<()> {
    let target = &preview.target_dir;
    ensure!(snapshot(target, false)? == preview.previous, CHANGED);
    let Some(backup) = &preview.backup_dir else {
        return move_to_free_path(staged, target);
    };
    let _pins = directories(backup.parent().unwrap(), true)?;
    move_to_free_path(target, backup)?;
    let result = (|| {
        ensure!(snapshot(backup, false)? == preview.previous, BACKUP);
        move_to_free_path(staged, target)
    })();
    if result.is_err() && move_to_free_path(backup, target).is_err() {
        bail!(
            "Could not restore the save folder. Your previous saves are in backups. Close the game before restoring them."
        );
    }
    result
}

/// Rebuild the entire preview, including private hashes, before trusting any public field.
pub fn apply_migration(preview: &MigrationPreview, runtime_root: &Path) -> Result<MigrateReport> {
    let checked = plan(
        preview.selection.clone(),
        &local(runtime_root)?,
        preview.stamp,
    )?;
    ensure!(checked == *preview, CHANGED);
    let expected = merged(&checked.incoming, checked.previous.as_ref())?;
    stage_tree(
        &checked.target_dir,
        &expected,
        |rel| {
            if checked.incoming.contains_key(rel) {
                checked.source_dir.join(rel)
            } else {
                checked.target_dir.join(rel)
            }
        },
        |stage| {
            ensure!(
                snapshot(&checked.source_dir, true)?.as_ref() == Some(&checked.incoming),
                CHANGED
            );
            publish(&checked, stage)
        },
    )?;
    Ok(MigrateReport {
        backup_dir: checked.backup_dir,
        files_copied: checked.file_count,
        bytes_copied: checked.total_bytes,
        sha256_verified: checked.file_count,
    })
}

/// Compatibility entry point for callers which have already obtained confirmation.
#[allow(dead_code)] // Legacy API. The interactive launcher uses preview + apply.
pub fn migrate_saves_safely(source_dir: &Path, runtime_root: &Path) -> Result<MigrateReport> {
    apply_migration(&preview_migration(source_dir, runtime_root)?, runtime_root)
}

pub fn backup_current_saves(runtime_root: &Path) -> Result<Option<(PathBuf, usize)>> {
    let root = local(runtime_root)?;
    let current = saves_dir(&root);
    let Some(tree) = snapshot(&current, false)? else {
        return Ok(None);
    };
    let count = tree.values().flatten().count();
    if count == 0 {
        return Ok(None);
    }
    let backup = backup_path(&root, SystemTime::now())?;
    stage_tree(
        &backup,
        &tree,
        |rel| current.join(rel),
        |stage| {
            ensure!(snapshot(&current, false)?.as_ref() == Some(&tree), CHANGED);
            move_to_free_path(stage, &backup)
        },
    )?;
    Ok(Some((backup, count)))
}
