//! Runtime safety guard: game-derived data never lands inside a source checkout.
//!
//! Everything PegasusVI produces from user-supplied files (converted assets,
//! prepared images, shader caches, crash dumps) is kept outside any source tree
//! marked by [`.pegasus-root`][ROOT_MARKER].

use std::path::{Component, Path, PathBuf};

/// Marker file at the root of the PegasusVI source tree.
pub const ROOT_MARKER: &str = ".pegasus-root";

#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error(
        "refusing to use {path} for game-derived data: it is inside the PegasusVI source tree \
         ({root}); place game files, caches, and outputs outside the source checkout"
    )]
    InsideRepo { path: PathBuf, root: PathBuf },
    #[error("cannot resolve {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Returns `Ok` only if `path` is outside every PegasusVI source tree.
///
/// `path` does not have to exist yet. We walk the ancestors of `path` (and of
/// the running executable when launched directly from a build directory) and
/// reject any destination beneath a directory containing [`ROOT_MARKER`].
pub fn ensure_outside_repo(path: &Path) -> Result<(), PolicyError> {
    let resolved = resolve(path)?;

    if let Ok(exe) = std::env::current_exe()
        && let Ok(exe_canon) = std::fs::canonicalize(exe)
    {
        for ancestor in exe_canon.ancestors() {
            if ancestor.join(ROOT_MARKER).is_file() && resolved.starts_with(ancestor) {
                return Err(PolicyError::InsideRepo {
                    path: path.to_path_buf(),
                    root: ancestor.to_path_buf(),
                });
            }
        }
    }

    for ancestor in resolved.ancestors() {
        if ancestor.join(ROOT_MARKER).is_file() {
            return Err(PolicyError::InsideRepo {
                path: path.to_path_buf(),
                root: ancestor.to_path_buf(),
            });
        }
    }
    Ok(())
}

/// Canonicalizes the longest existing prefix of `path` and re-appends the
/// rest, so that paths which do not exist yet can still be compared.
fn resolve(path: &Path) -> Result<PathBuf, PolicyError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|source| PolicyError::Io {
                path: path.to_path_buf(),
                source,
            })?
            .join(path)
    };

    let mut existing = absolute.as_path();
    let mut rest = Vec::new();
    loop {
        match std::fs::canonicalize(existing) {
            Ok(canon) => {
                let mut out = canon;
                for component in rest.iter().rev() {
                    out.push(component);
                }
                return Ok(normalize(&out));
            }
            Err(source) => match (existing.parent(), existing.file_name()) {
                (Some(parent), Some(name)) => {
                    rest.push(name.to_os_string());
                    existing = parent;
                }
                _ => {
                    return Err(PolicyError::Io {
                        path: path.to_path_buf(),
                        source,
                    });
                }
            },
        }
    }
}

/// Removes `.` and resolves `..` lexically (only used on the non-existing tail).
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}
