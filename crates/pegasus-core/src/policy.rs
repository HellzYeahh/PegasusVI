//! Workspace-boundary policy enforcing that title assets, derived caches, and
//! runtime outputs are never stored inside a PegasusVI source checkout.
//!
//! Source trees are identified by the [`ROOT_MARKER`] sentinel file at the
//! repository root.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Sentinel file placed at the top level of every PegasusVI source checkout.
pub const ROOT_MARKER: &str = ".pegasus-root";

/// Error returned when a target path violates the workspace boundary or cannot
/// be resolved against the host filesystem.
#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error(
        "refusing to write or store title artifacts under {path} because it falls within \
         the PegasusVI source tree at {root}; choose a cache or data directory outside the checkout"
    )]
    InsideRepo { path: PathBuf, root: PathBuf },
    #[error("failed to resolve filesystem path {path}: {source}")]
    Io { path: PathBuf, source: io::Error },
}

/// Validates that `path` resolves outside any directory tree marked by [`ROOT_MARKER`].
///
/// The target need not already exist on disk: the longest existing prefix is
/// canonicalized first, non-existent trailing segments are lexically folded, and
/// both the resulting path and the running executable's repository root (if any)
/// are checked against the marker sentinel.
pub fn ensure_outside_repo(path: &Path) -> Result<(), PolicyError> {
    let normalized = canonicalize_with_tail(path).map_err(|source| PolicyError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    if let Some(exe_root) = active_exe_repo_root()
        && normalized.starts_with(&exe_root)
    {
        return Err(PolicyError::InsideRepo {
            path: path.to_path_buf(),
            root: exe_root,
        });
    }

    if let Some(marked_root) = locate_marked_ancestor(&normalized) {
        return Err(PolicyError::InsideRepo {
            path: path.to_path_buf(),
            root: marked_root,
        });
    }

    Ok(())
}

fn active_exe_repo_root() -> Option<PathBuf> {
    let exe_path = std::env::current_exe().ok()?;
    let canonical_exe = fs::canonicalize(exe_path).ok()?;
    locate_marked_ancestor(&canonical_exe)
}

fn locate_marked_ancestor(target: &Path) -> Option<PathBuf> {
    target
        .ancestors()
        .find(|dir| dir.join(ROOT_MARKER).is_file())
        .map(Path::to_path_buf)
}

fn canonicalize_with_tail(target: &Path) -> io::Result<PathBuf> {
    let rooted = if target.is_absolute() {
        target.to_path_buf()
    } else {
        std::env::current_dir()?.join(target)
    };

    let mut probe = rooted.as_path();
    let mut pending_segments: Vec<OsString> = Vec::new();
    let canonical_prefix = loop {
        match fs::canonicalize(probe) {
            Ok(resolved) => break resolved,
            Err(err) => {
                let Some(leaf) = probe.file_name() else {
                    return Err(err);
                };
                let Some(parent) = probe.parent() else {
                    return Err(err);
                };
                pending_segments.push(leaf.to_os_string());
                probe = parent;
            }
        }
    };

    let mut combined = canonical_prefix;
    for seg in pending_segments.into_iter().rev() {
        combined.push(seg);
    }
    Ok(fold_dot_components(&combined))
}

fn fold_dot_components(path: &Path) -> PathBuf {
    let mut acc = PathBuf::new();
    for seg in path.components() {
        match seg {
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = acc.pop();
            }
            other => acc.push(other),
        }
    }
    acc
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_sandbox(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("pegasus-policy-{tag}-{}-{id}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp sandbox");
        dir
    }

    #[test]
    fn rejects_existing_and_planned_paths_inside_marked_checkout() {
        let sandbox = temp_sandbox("inside");
        let fake_repo = sandbox.join("checkout");
        let nested = fake_repo.join("sub").join("dir");
        fs::create_dir_all(&nested).unwrap();
        fs::write(fake_repo.join(ROOT_MARKER), b"").unwrap();

        assert!(matches!(
            ensure_outside_repo(&nested),
            Err(PolicyError::InsideRepo { .. })
        ));
        let planned = nested.join("not_created_yet").join("cache");
        assert!(matches!(
            ensure_outside_repo(&planned),
            Err(PolicyError::InsideRepo { .. })
        ));

        let escaped = fake_repo.join("sub").join("..").join("..").join("outside");
        assert!(ensure_outside_repo(&escaped).is_ok());

        let _ = fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn allows_external_directories_and_folds_dot_segments() {
        let sandbox = temp_sandbox("outside");
        let external = sandbox.join("external_cache").join("sub");
        assert!(ensure_outside_repo(&external).is_ok());

        let folded = fold_dot_components(Path::new("alpha/./beta/../gamma"));
        assert_eq!(folded, PathBuf::from("alpha/gamma"));

        let _ = fs::remove_dir_all(&sandbox);
    }
}
