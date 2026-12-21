//! Stage on the destination volume. Publish by no-replace renames only after
//! the entire selection verifies. A failed rollback leaves its backups intact.
use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle, MoveFileW,
};
use windows_core::PCWSTR;

use super::{PackDir, check_cancel};
#[cfg(test)]
use crate::crypto::sha256_bytes;
use crate::crypto::{Sha256Hasher, sha256_file};
use crate::runtime::{handle_is_unsafe_reparse, path_is_unsafe_reparse, to_wide_null};

const DOWNLOAD_PART_NAME: &str = ".download.part";

struct HashingFileWriter {
    file: File,
    hasher: Sha256Hasher,
}

impl Write for HashingFileWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write_all(buf)?;
        self.hasher.update(buf).map_err(io::Error::other)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn is_benign_explorer_metadata(name: &str) -> bool {
    name.eq_ignore_ascii_case("desktop.ini") || name.eq_ignore_ascii_case("thumbs.db")
}

fn is_pack_dll_filename(dir: PackDir, name: &str) -> bool {
    dir.allowed_dlls()
        .iter()
        .any(|&dll| name.eq_ignore_ascii_case(dll))
}

fn canonical_pack_dll_for_backup(dir: PackDir, name: &str) -> Option<&'static str> {
    let stem = name.strip_suffix(".old").or_else(|| {
        (name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".old"))
            .then_some(&name[..name.len() - 4])
    })?;
    dir.allowed_dlls()
        .iter()
        .copied()
        .find(|&dll| stem.eq_ignore_ascii_case(dll))
}

fn is_allowed_pack_filename(dir: PackDir, name: &str) -> bool {
    name.eq_ignore_ascii_case("README.txt") || is_pack_dll_filename(dir, name)
}

// Keep directories open without delete sharing so their names cannot be
// exchanged for junctions between validation, staging and rollback.
fn pin_directory(path: &Path) -> Result<File> {
    let dir = File::options()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0 | FILE_FLAG_OPEN_REPARSE_POINT.0)
        .share_mode(FILE_SHARE_READ.0 | FILE_SHARE_WRITE.0)
        .open(path)?;
    let meta = dir.metadata()?;
    ensure!(
        meta.is_dir() && !handle_is_unsafe_reparse(&dir, &meta),
        "Expected a regular directory"
    );
    Ok(dir)
}

fn pin_file(path: &Path) -> Result<File> {
    let file = File::options()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT.0)
        .share_mode(FILE_SHARE_READ.0)
        .open(path)?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: file owns the live handle and info is writable until the call returns.
    unsafe { GetFileInformationByHandle(HANDLE(file.as_raw_handle()), &mut info)? };
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && info.nNumberOfLinks == 1 && !handle_is_unsafe_reparse(&file, &meta),
        "Expected a plain file without links"
    );
    Ok(file)
}

/// Safely recovers an orphaned non-redirection `.pegasus-install` staging directory
/// left behind by a previously crashed/interrupted install before destination validation:
/// - Acquires an exclusive handle (`share_mode(0)`) first so a concurrent live transaction
///   still fails cleanly instead of having its staging directory touched.
/// - Restores any `*.old` backups whose live DLL is missing.
/// - Removes stale staged DLLs / temp download files / Explorer metadata and deletes the dir.
fn recover_orphaned_staging(dest: &Path, staging: &Path, dir: PackDir) -> Result<()> {
    match fs::symlink_metadata(staging) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    }
    let exclusive = File::options()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0 | FILE_FLAG_OPEN_REPARSE_POINT.0)
        .share_mode(0)
        .open(staging)
        .with_context(|| {
            format!(
                "bin\\{} staging directory is busy or inaccessible",
                dir.subdir()
            )
        })?;
    let meta = exclusive.metadata()?;
    ensure!(
        meta.is_dir() && !handle_is_unsafe_reparse(&exclusive, &meta),
        "Expected a regular staging directory"
    );
    drop(exclusive);

    for item in fs::read_dir(staging)? {
        let item = item?;
        let path = item.path();
        let name_os = item.file_name();
        let Some(name) = name_os.to_str() else {
            bail!(
                "Unexpected entry in orphaned bin\\{} staging directory",
                dir.subdir()
            );
        };
        let entry_meta = fs::symlink_metadata(&path)?;
        ensure!(
            entry_meta.is_file() && !path_is_unsafe_reparse(&path, &entry_meta),
            "Unsafe entry in orphaned bin\\{} staging directory",
            dir.subdir()
        );
        if is_benign_explorer_metadata(name) {
            fs::remove_file(&path)?;
        } else if name.eq_ignore_ascii_case(DOWNLOAD_PART_NAME) || is_pack_dll_filename(dir, name) {
            drop(pin_file(&path)?);
            fs::remove_file(&path)?;
        } else if let Some(canonical_dll) = canonical_pack_dll_for_backup(dir, name) {
            drop(pin_file(&path)?);
            let live_path = dest.join(canonical_dll);
            match fs::symlink_metadata(&live_path) {
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    move_new(&path, &live_path)?;
                }
                Ok(_) => {
                    fs::remove_file(&path)?;
                }
                Err(e) => return Err(e.into()),
            }
        } else {
            bail!(
                "Unexpected file in orphaned bin\\{} staging directory",
                dir.subdir()
            );
        }
    }
    fs::remove_dir(staging)?;
    Ok(())
}

fn pin_runtime(root: &Path) -> Result<Vec<File>> {
    let mut parts = root.components();
    let local_drive = matches!(parts.next(), Some(Component::Prefix(p))
        if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)));
    ensure!(
        local_drive && parts.next() == Some(Component::RootDir) && parts.clone().next().is_some(),
        "Expected an absolute runtime directory on a local drive"
    );
    for part in parts {
        let Component::Normal(name) = part else {
            bail!("Invalid runtime path")
        };
        let name = name.to_string_lossy();
        ensure!(
            !name.contains([':', '/']) && !name.ends_with([' ', '.']),
            "Unsafe runtime path"
        );
    }
    let mut pins = Vec::new();
    let mut path = PathBuf::new();
    for part in root.join("bin").components() {
        path.push(part);
        if matches!(part, Component::Normal(_)) {
            pins.push(pin_directory(&path)?);
        }
    }
    Ok(pins)
}

fn move_new(src: &Path, dst: &Path) -> Result<()> {
    let src = to_wide_null(src.as_os_str());
    let dst = to_wide_null(dst.as_os_str());
    // SAFETY: both strings are live and NUL-terminated. Unlike fs::rename
    // on Windows, MoveFileW refuses to replace an unexpected destination.
    unsafe { MoveFileW(PCWSTR(src.as_ptr()), PCWSTR(dst.as_ptr()))? };
    Ok(())
}

struct Entry {
    staged: PathBuf,
    dest: PathBuf,
    backup: PathBuf,
    hash: String,
    backed_up: bool,
    published: bool,
}

impl Entry {
    fn verify(&self, path: &Path) -> Result<File> {
        let guard = pin_file(path)?;
        ensure!(
            sha256_file(path)? == self.hash,
            "Upscaler file changed during installation"
        );
        Ok(guard)
    }

    fn publish(&mut self) -> Result<()> {
        drop(self.verify(&self.staged)?);
        match fs::symlink_metadata(&self.dest) {
            Ok(_) => {
                drop(pin_file(&self.dest)?);
                move_new(&self.dest, &self.backup)?;
                self.backed_up = true;
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        move_new(&self.staged, &self.dest)?;
        self.published = true;
        Ok(())
    }

    fn restore(&mut self) -> Result<()> {
        if self.published {
            move_new(&self.dest, &self.staged)?;
            self.published = false;
        }
        if self.backed_up {
            move_new(&self.backup, &self.dest)?;
            self.backed_up = false;
        }
        Ok(())
    }
}

pub(super) struct Transaction {
    _runtime: Vec<File>,
    dir: PackDir,
    dest: PathBuf,
    dest_pin: Option<File>,
    created_dest: bool,
    staging: PathBuf,
    staging_pin: Option<File>,
    entries: Vec<Entry>,
    committed: bool,
}

impl Transaction {
    pub(super) fn begin(root: &Path, dir: PackDir) -> Result<Self> {
        let runtime = pin_runtime(root)?;
        let dest = root.join("bin").join(dir.subdir());
        let created_dest = match fs::create_dir(&dest) {
            Ok(()) => true,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => false,
            Err(e) => return Err(e.into()),
        };
        let dest_pin = pin_directory(&dest)?;
        let staging = dest.join(".pegasus-install");
        recover_orphaned_staging(&dest, &staging, dir)?;
        let mut tx = Self {
            _runtime: runtime,
            dir,
            dest_pin: Some(dest_pin),
            created_dest,
            staging,
            staging_pin: None,
            dest,
            entries: Vec::new(),
            committed: false,
        };
        tx.validate_destination()?;
        fs::create_dir(&tx.staging)?;
        tx.staging_pin = Some(pin_directory(&tx.staging)?);
        Ok(tx)
    }

    pub(super) fn create_download_part(&self) -> Result<(PathBuf, File)> {
        let path = self.staging.join(DOWNLOAD_PART_NAME);
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(&path)?;
        Ok((path, file))
    }

    fn validate_destination(&self) -> Result<()> {
        for item in fs::read_dir(&self.dest)? {
            let item = item?;
            let path = item.path();
            if self.staging_pin.is_some() && path == self.staging {
                continue;
            }
            let name_os = item.file_name();
            let Some(name) = name_os.to_str() else {
                bail!("Unexpected file in bin\\{} directory", self.dir.subdir());
            };
            if is_benign_explorer_metadata(name) {
                let meta = fs::symlink_metadata(&path)?;
                ensure!(
                    meta.is_file() && !path_is_unsafe_reparse(&path, &meta),
                    "Unexpected file in bin\\{} directory",
                    self.dir.subdir()
                );
                continue;
            }
            ensure!(
                is_allowed_pack_filename(self.dir, name),
                "Unexpected file in bin\\{} directory",
                self.dir.subdir()
            );
            drop(pin_file(&path)?);
        }
        Ok(())
    }

    pub(super) fn stage_streaming(
        &mut self,
        name: &'static str,
        write_payload: &mut dyn FnMut(&mut dyn Write) -> Result<()>,
    ) -> Result<()> {
        let staged = self.staging.join(name);
        let file = File::options()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(&staged)?;
        let mut writer = HashingFileWriter {
            file,
            hasher: Sha256Hasher::new()?,
        };
        if let Err(err) = write_payload(&mut writer) {
            drop(writer);
            let _ = fs::remove_file(&staged);
            return Err(err);
        }
        if let Err(err) = writer.file.sync_all() {
            drop(writer);
            let _ = fs::remove_file(&staged);
            return Err(err.into());
        }
        let hash = match writer.hasher.finalize_hex() {
            Ok(h) => h,
            Err(err) => {
                let _ = fs::remove_file(&staged);
                return Err(err);
            }
        };
        let entry = Entry {
            staged,
            dest: self.dest.join(name),
            backup: self.staging.join(format!("{name}.old")),
            hash,
            backed_up: false,
            published: false,
        };
        self.entries.push(entry);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn stage(&mut self, name: &'static str, bytes: &[u8]) -> Result<()> {
        let entry = Entry {
            staged: self.staging.join(name),
            dest: self.dest.join(name),
            backup: self.staging.join(format!("{name}.old")),
            hash: sha256_bytes(bytes)?,
            backed_up: false,
            published: false,
        };
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(&entry.staged)?;
        self.entries.push(entry);
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    }

    fn publish_all(&mut self, cancel: &AtomicBool) -> Result<()> {
        self.validate_destination()?;
        for item in fs::read_dir(&self.staging)? {
            let path = item?.path();
            ensure!(
                self.entries.iter().any(|entry| entry.staged == path),
                "Unexpected staged file"
            );
        }
        let mut verified = Vec::new();
        for entry in &mut self.entries {
            check_cancel(cancel)?;
            entry.publish()?;
            if entry.backed_up {
                verified.push(pin_file(&entry.backup)?);
            }
            verified.push(entry.verify(&entry.dest)?);
        }
        check_cancel(cancel)
    }

    pub(super) fn commit(mut self, cancel: &AtomicBool) -> Result<()> {
        if let Err(error) = self.publish_all(cancel) {
            let mut failed = false;
            for entry in self.entries.iter_mut().rev() {
                failed |= entry.restore().is_err();
            }
            if failed {
                bail!(
                    "Upscaler rollback incomplete. Check backups in bin/{}/.pegasus-install.",
                    self.dir.subdir()
                );
            }
            check_cancel(cancel)?;
            return Err(error).context("Upscaler install failed. Previous files restored.");
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for Transaction {
    fn drop(&mut self) {
        // Never recurse or discard backups from an incomplete rollback.
        if self.staging_pin.is_some() {
            for entry in &self.entries {
                if self.committed && entry.backed_up {
                    let _ = fs::remove_file(&entry.backup);
                } else if !entry.published {
                    let _ = fs::remove_file(&entry.staged);
                }
            }
            self.staging_pin.take();
            let _ = fs::remove_dir(&self.staging);
        }
        if self.created_dest && !self.committed {
            self.dest_pin.take();
            let _ = fs::remove_dir(&self.dest);
        }
    }
}
