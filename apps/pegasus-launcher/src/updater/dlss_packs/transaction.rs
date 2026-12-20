//! Stage on the destination volume. Publish by no-replace renames only after
//! the entire selection verifies. A failed rollback leaves its backups intact.
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle,
    MoveFileW,
};
use windows_core::PCWSTR;

use super::{Pack, check_cancel};
use crate::crypto::{sha256_bytes, sha256_file};
use crate::runtime::to_wide_null;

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
        meta.is_dir() && meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0 == 0,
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
    ensure!(
        file.metadata()?.is_file()
            && info.nNumberOfLinks == 1
            && info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT.0 == 0,
        "Expected a plain file without links"
    );
    Ok(file)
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
            "DLSS file changed during installation"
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
    dest: PathBuf,
    dest_pin: Option<File>,
    created_dest: bool,
    staging: PathBuf,
    staging_pin: Option<File>,
    entries: Vec<Entry>,
    committed: bool,
}

impl Transaction {
    pub(super) fn begin(root: &Path) -> Result<Self> {
        let runtime = pin_runtime(root)?;
        let dest = root.join("bin").join("dlss");
        let created_dest = match fs::create_dir(&dest) {
            Ok(()) => true,
            Err(e) if e.kind() == ErrorKind::AlreadyExists => false,
            Err(e) => return Err(e.into()),
        };
        let mut tx = Self {
            _runtime: runtime,
            dest_pin: Some(pin_directory(&dest)?),
            created_dest,
            staging: dest.join(".pegasus-install"),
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

    fn validate_destination(&self) -> Result<()> {
        for item in fs::read_dir(&self.dest)? {
            let item = item?;
            if self.staging_pin.is_some() && item.path() == self.staging {
                continue;
            }
            let name = item.file_name();
            ensure!(
                name == "README.txt"
                    || Pack::ALL
                        .iter()
                        .any(|kind| kind.files().iter().any(|&dll| name == dll)),
                "Unexpected file in DLSS directory"
            );
            drop(pin_file(&item.path())?);
        }
        Ok(())
    }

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
                bail!("DLSS rollback incomplete. Check backups in bin/dlss/.pegasus-install.");
            }
            check_cancel(cancel)?;
            return Err(error).context("DLSS install failed. Previous files restored.");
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
