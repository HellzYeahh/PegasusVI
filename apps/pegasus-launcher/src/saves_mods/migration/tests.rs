use super::*;
use crate::saves_mods::tests::Fixture;

fn put(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn pair(root: &Path) -> (PathBuf, PathBuf) {
    let src = saves_dir(&root.join("old"));
    let rt = root.join("new");
    put(&src.join("slot.sav"), b"new");
    put(&saves_dir(&rt).join("slot.sav"), b"old");
    (src, rt)
}

#[test]
fn preview_resolves_build_runtime_data_title_and_saves_without_writing() -> Result<()> {
    let root = &Fixture::new().0;
    let build = root.join("build");
    let src = saves_dir(&build.join("pegasus-v2"));
    let rt = root.join("fresh");
    let slot = src.join("0000000000000001/provider/legacy");
    put(&slot.join(".display"), b"label");
    put(&slot.join("blob%2Edat"), b"data");
    for selection in src.ancestors().take(5) {
        let p = preview_migration(selection, &rt)?;
        assert_eq!(p.source_dir, src);
        assert_eq!((p.file_count, p.total_bytes), (2, 9));
        assert_eq!(p.target_dir, saves_dir(&rt));
        assert_eq!(p.backup_dir, None);
        assert!(!rt.exists());
    }
    let p = preview_migration(&build, &rt)?;
    let report = apply_migration(&p, &rt)?;
    assert_eq!((report.sha256_verified, report.bytes_copied), (2, 9));
    assert_eq!(snapshot(&p.target_dir, false)?, snapshot(&src, false)?);
    assert!(!backups_root(&rt).exists());
    Ok(())
}

#[test]
fn matching_container_switches_revision_and_preserves_other_slots() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let target = saves_dir(&rt);
    let slot = "0000000000000001/provider/slot~0123456789abcdef";
    let old = target.join(slot).join("v31");
    let new = src.join(slot).join("v1");
    for rev in [&old, &new] {
        put(&rev.join("manifest"), b"fixture");
        put(&rev.join("0"), b"data");
    }
    put(&target.join("other.sav"), b"keep");
    let before = snapshot(&target, false)?;
    let p = preview_migration(&src, &rt)?;
    let report = apply_migration(&p, &rt)?;
    assert_eq!(report.backup_dir, p.backup_dir);
    assert_eq!(snapshot(&report.backup_dir.unwrap(), false)?, before);
    assert_eq!(fs::read(target.join("other.sav"))?, b"keep");
    assert!(!old.exists());
    assert_eq!(fs::read(target.join(slot).join("v1/0"))?, b"data");
    assert_eq!(fs::read(new.join("0"))?, b"data");
    Ok(())
}

#[test]
fn rejects_empty_unrelated_partial_ambiguous_and_overlapping_sources() -> Result<()> {
    let root = &Fixture::new().0;
    let rt = root.join("new");
    let src = root.join("saves");
    fs::create_dir(&src)?;
    assert!(preview_migration(&src, &rt).is_err());
    put(&src.join("slot.sav"), b"");
    assert!(preview_migration(&src, &rt).is_err());
    put(&src.join("slot.sav"), b"ok");
    put(&src.join("private.txt"), b"not a save");
    let err = preview_migration(&src, &rt).err().unwrap().to_string();
    assert!(!err.contains("private") && !err.contains(&*src.to_string_lossy()));
    fs::remove_file(src.join("private.txt"))?;
    assert!(preview_migration(&src.join("../saves"), &rt).is_err());
    assert!(preview_migration(&src, &src.join("nested")).is_err());
    put(&saves_dir(&rt).join("slot.sav"), b"ok");
    assert!(preview_migration(&rt, &rt).is_err());
    put(&saves_dir(root).join("slot.sav"), b"ambiguous");
    assert!(preview_migration(root, &rt).is_err());
    put(
        &src.join("0000000000000001/p/slot~0123456789abcdef/v1/0"),
        b"no manifest",
    );
    assert!(preview_migration(&src, &rt).is_err());
    for name in [
        "..",
        "NUL.sav",
        "data:stream",
        "COM1",
        "a.",
        "a ",
        "x/y",
        "x\\y",
    ] {
        assert!(!valid_name(name));
    }
    assert!(!backups_root(&rt).exists());
    Ok(())
}

#[test]
fn same_size_edits_additions_and_preview_tampering_abort_before_writes() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let dest = saves_dir(&rt);
    let mut p = preview_migration(&src, &rt)?;
    put(&src.join("slot.sav"), b"NEW");
    assert!(apply_migration(&p, &rt).is_err());
    put(&src.join("slot.sav"), b"new");
    put(&dest.join("slot.sav"), b"OLD");
    assert!(apply_migration(&p, &rt).is_err());
    assert_eq!(fs::read(dest.join("slot.sav"))?, b"OLD");
    p = preview_migration(&src, &rt)?;
    put(&dest.join("extra.sav"), b"extra");
    assert!(apply_migration(&p, &rt).is_err());
    p = preview_migration(&src, &rt)?;
    assert!(apply_migration(&p, &root.join("different")).is_err());
    p.backup_dir = Some(src.clone());
    assert!(apply_migration(&p, &rt).is_err());
    assert!(!backups_root(&rt).exists());
    Ok(())
}

#[test]
fn refuses_case_type_and_backup_collisions() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let dest = saves_dir(&rt);
    put(&dest.join("Other.sav"), b"old");
    put(&src.join("other.sav"), b"new");
    assert!(preview_migration(&src, &rt).is_err());
    fs::remove_file(src.join("other.sav"))?;
    fs::create_dir(src.join("Other.sav"))?;
    assert!(preview_migration(&src, &rt).is_err());
    fs::remove_dir(src.join("Other.sav"))?;
    let p = preview_migration(&src, &rt)?;
    let existing = p.backup_dir.as_ref().unwrap().join("untouched");
    put(&existing, b"previous");
    assert!(apply_migration(&p, &rt).is_err());
    assert_eq!(fs::read(existing)?, b"previous");
    assert_eq!(fs::read(dest.join("slot.sav"))?, b"old");
    Ok(())
}

#[test]
fn failed_publish_restores_directory_and_standalone_backup_is_independent() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let p = preview_migration(&src, &rt)?;
    // Force the second rename to fail after the verified original was parked in backups.
    assert!(publish(&p, &root.join("missing-stage")).is_err());
    assert_eq!(snapshot(&p.target_dir, false)?, p.previous);
    assert!(!p.backup_dir.unwrap().exists());
    let (backup, n) = backup_current_saves(&rt)?.unwrap();
    assert_eq!(n, 1);
    put(&p.target_dir.join("slot.sav"), b"changed");
    assert_eq!(fs::read(backup.join("slot.sav"))?, b"old");
    Ok(())
}

#[test]
fn rejects_redirected_source_target_backup_and_nested_files() -> Result<()> {
    use std::os::windows::fs::{symlink_dir, symlink_file};
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let alias = root.join("alias");
    symlink_dir(root.join("old"), &alias)?;
    assert!(preview_migration(&alias, &rt).is_err());
    assert!(preview_migration(&src, &alias).is_err());
    let p = preview_migration(&src, &rt)?;
    symlink_dir(root.join("old"), backups_root(&rt))?;
    assert!(apply_migration(&p, &rt).is_err());
    assert!(backup_current_saves(&rt).is_err());
    fs::remove_dir(backups_root(&rt))?;
    symlink_file(src.join("slot.sav"), saves_dir(&rt).join("link.sav"))?;
    assert!(apply_migration(&p, &rt).is_err());
    fs::remove_file(saves_dir(&rt).join("link.sav"))?;
    symlink_dir(root.join("missing"), src.join("dangling"))?;
    assert!(preview_migration(&src, &rt).is_err());
    assert_eq!(fs::read(saves_dir(&rt).join("slot.sav"))?, b"old");
    Ok(())
}

#[test]
fn imported_legacy_slot_is_not_shadowed_by_the_same_versioned_slot() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let provider = Path::new("0000000000000001/provider");
    let legacy = provider.join("slot%201");
    let current = provider.join("slot%201~af95cfff58e10276");
    let target = saves_dir(&rt);
    put(&src.join(&legacy).join("blob"), b"import");
    put(&target.join(&current).join("v2/0"), b"current");
    put(&target.join(&current).join("v2/manifest"), b"fixture");
    let p = preview_migration(&src, &rt)?;
    apply_migration(&p, &rt)?;
    assert_eq!(fs::read(target.join(legacy).join("blob"))?, b"import");
    assert!(!target.join(&current).exists());
    assert_eq!(
        fs::read(p.backup_dir.unwrap().join(current).join("v2/0"))?,
        b"current"
    );
    Ok(())
}

#[test]
fn wrong_title_and_corrupt_staging_never_publish() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    let other = root.join("11111111/saves");
    put(&other.join("slot.sav"), b"other");
    assert!(preview_migration(&other, &rt).is_err());
    let p = preview_migration(&src, &rt)?;
    // Same file size, different content. Only the digest distinguishes this copy.
    let result = stage_tree(
        &p.target_dir,
        &p.incoming,
        |rel| p.target_dir.join(rel),
        |_| panic!("published unverified files"),
    );
    assert!(result.is_err());
    assert_eq!(snapshot(&p.target_dir, false)?, p.previous);
    assert_eq!(fs::read_dir(p.target_dir.parent().unwrap())?.count(), 1);
    Ok(())
}

#[test]
fn file_list_is_ordered_relative_and_uses_only_the_verified_snapshot() -> Result<()> {
    let root = &Fixture::new().0;
    let (src, rt) = pair(root);
    put(&src.join("z.sav"), b"last");
    put(&src.join("0000000000000001/provider/legacy/blob"), b"first");
    put(&saves_dir(&rt).join("existing.sav"), b"target only");
    let p = preview_migration(&src, &rt)?;
    fs::rename(&src, root.join("moved"))?;
    let expected = vec![
        (Path::new("0000000000000001/provider/legacy/blob"), 5),
        (Path::new("slot.sav"), 3),
        (Path::new("z.sav"), 4),
    ];
    assert_eq!(p.file_list(), expected);
    assert_eq!(p.file_list().len(), p.file_count);
    assert_eq!(
        p.file_list().iter().map(|(_, n)| n).sum::<u64>(),
        p.total_bytes
    );
    assert!(apply_migration(&p, &rt).is_err());
    Ok(())
}
