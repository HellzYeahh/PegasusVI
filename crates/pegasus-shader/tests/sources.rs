//! Verifies that `pegasus_shader::sources()` tracks every compiler source file
//! exactly once and excludes static per-program data tables (`emit/by_hash/*`
//! and `emit/sites/table.rs`). Kept as an integration test so edits here do
//! not churn `lib.rs` and invalidate on-disk shader caches.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Prefix required on line 1 of static per-shader rule data tables so they
/// remain excluded from the global compiler fingerprint.
const DATA_FILE_TAG: &str = "// @pegasus-shader-data";

fn collect_rs_paths(root: &Path, acc: &mut Vec<PathBuf>) {
    for item in std::fs::read_dir(root).expect("read crate src directory") {
        let entry_path = item.expect("directory entry").path();
        if entry_path.is_dir() {
            collect_rs_paths(&entry_path, acc);
        } else if entry_path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            acc.push(entry_path);
        }
    }
}

#[test]
fn sources_tracks_compiler_files_and_skips_rule_tables() {
    let crate_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut rs_files = Vec::new();
    collect_rs_paths(&crate_src, &mut rs_files);
    rs_files.sort();

    let registered = pegasus_shader::sources();
    let registered_set: BTreeSet<&str> = registered.iter().copied().collect();
    assert_eq!(
        registered_set.len(),
        registered.len(),
        "duplicate entry detected inside pegasus_shader::sources()"
    );

    let mut compiler_file_count = 0usize;
    let mut unlisted = Vec::new();

    for file_path in &rs_files {
        let content = std::fs::read_to_string(file_path).expect("read source file");
        let rel_path: String = file_path
            .strip_prefix(&crate_src)
            .expect("path inside src/")
            .to_string_lossy()
            .chars()
            .map(|ch| if ch == '\\' { '/' } else { ch })
            .collect();

        let is_registered = registered_set.contains(content.as_str());
        let is_data_table = content.starts_with(DATA_FILE_TAG);

        if is_data_table {
            let allowed_loc =
                rel_path.starts_with("emit/by_hash/") || rel_path == "emit/sites/table.rs";
            assert!(
                allowed_loc,
                "{rel_path}: rule data header found outside emit/by_hash/ or emit/sites/table.rs"
            );
            assert!(
                !is_registered,
                "{rel_path}: rule data table must not appear in pegasus_shader::sources()"
            );
        } else {
            compiler_file_count += 1;
            if !is_registered {
                unlisted.push(rel_path);
            }
        }
    }

    assert!(
        unlisted.is_empty(),
        "compiler files missing from pegasus_shader::sources(): {unlisted:?}"
    );
    assert_eq!(
        compiler_file_count,
        registered.len(),
        "pegasus_shader::sources() count does not match compiler file count"
    );
}
