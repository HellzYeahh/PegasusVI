//! The first save's index made from what the listed thread read: equal to
//! the one a save reads itself, and not trusted once the files changed.

use std::{
    collections::HashSet,
    fs,
    io::{self, Write as _},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use super::record::PsoRecord;
use super::saving::{
    Index, Known, Queue, Seen, append_containers, read_or_none, save_queue, seed_slot,
};
use super::startup::{ListedCatalog, each_record, read_catalog};
use super::{
    DRAWN_LIST_FILE, PSO_LIST_FILE, PSO_LIST_MAGIC, QUAD_LIST_FILE, SHADER_STORE_FILE,
    SHADER_STORE_MAGIC,
};

/// A folder of its own for each test case; the count keeps folders made
/// within one clock tick on several threads apart.
fn folder(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::UNIX_EPOCH
        .elapsed()
        .map_or(0, |since| since.as_nanos());
    let made = std::env::temp_dir().join(format!(
        "pegasus-seed-{name}-{}-{nanos}-{n}",
        std::process::id()
    ));
    std::fs::create_dir_all(&made).unwrap();
    made
}

/// The short value naming `container` in a record.
fn short_of(container: &[u8]) -> u64 {
    super::startup::short_value(&blake3::hash(container))
}

/// Writes `contents` to the file `name` in `dir`.
fn put(dir: &Path, name: &str, contents: impl AsRef<[u8]>) {
    fs::write(dir.join(name), contents).unwrap();
}

/// A record body naming `shaders` (stage number, short value), with an
/// empty stream or none.
fn body(shaders: &[(u8, u64)], has_stream: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 + 9 * shaders.len());
    bytes.push(shaders.len() as u8);
    for &(stage, short) in shaders {
        bytes.push(stage);
        bytes.extend(short.to_le_bytes());
    }
    bytes.push(has_stream.into());
    bytes
}

/// A file of `tag` holding `frames`, then optionally a frame cut short:
/// its stated length and the bytes that made it.
fn file_with(tag: &[u8; 8], frames: &[&[u8]], cut: Option<(u32, &[u8])>) -> Vec<u8> {
    let mut bytes = tag.to_vec();
    let all = frames
        .iter()
        .map(|frame| (frame.len() as u32, *frame))
        .chain(cut);
    for (length, data) in all {
        bytes.extend(length.to_le_bytes());
        bytes.extend_from_slice(data);
    }
    bytes
}

/// What `make::listed` reads and seeds, into `slot`.
fn seed_from_files(dir: &Path, slot: &Mutex<Option<Index>>) -> io::Result<bool> {
    let read = read_catalog(dir, Arc::new)?;
    Ok(seed_slot(slot, dir, read))
}

/// A list and a store, each ending in a cut frame; with the key files or not.
fn write_list_and_store(dir: &Path, with_key_files: bool) {
    let (first, second): (&[u8], &[u8]) = (b"first stored container", b"second stored container");
    let (s1, s2, missing) = (short_of(first), short_of(second), short_of(b"never stored"));
    let records = [
        body(&[(1, s1)], false),
        body(&[(0, s2), (1, s1)], true),
        // Names a container the store lacks: listed (its key counts) but not
        // queued.
        body(&[(0, missing)], false),
        // `s1` once more, under stage 0: the shader made under stage 1 for
        // the first record keeps that stage, so this record keeps its own key.
        body(&[(0, s1)], false),
    ];
    let refs: Vec<&[u8]> = records.iter().map(Vec::as_slice).collect();
    put(
        dir,
        PSO_LIST_FILE,
        file_with(PSO_LIST_MAGIC, &refs, Some((64, &[1, 2, 3]))),
    );
    put(
        dir,
        SHADER_STORE_FILE,
        file_with(
            SHADER_STORE_MAGIC,
            &[first, second],
            Some((100, &[9, 9, 9])),
        ),
    );
    if with_key_files {
        put(dir, QUAD_LIST_FILE, "q1\n\nq2\n");
        put(dir, DRAWN_LIST_FILE, "d1\n");
    }
}

#[test]
fn an_index_seeded_at_the_start_is_the_one_a_save_would_read() {
    let other_tags = |dir: &Path| {
        put(dir, PSO_LIST_FILE, b"NOTATAG1\x02\x00\x00\x00\x00\x00");
        put(dir, SHADER_STORE_FILE, b"NOTATAG1\x01\x00\x00\x00\x07");
        put(dir, QUAD_LIST_FILE, "q\n");
    };
    let cases: [(&str, &dyn Fn(&Path)); 4] = [
        ("full", &|dir| write_list_and_store(dir, true)),
        ("no-key-files", &|dir| write_list_and_store(dir, false)),
        ("wrong-tags", &other_tags),
        ("empty", &|_| ()),
    ];
    for (case, make) in cases {
        let dir = folder(case);
        make(&dir);
        let slot = Mutex::new(None);
        assert!(seed_from_files(&dir, &slot).unwrap(), "{case}: seeded");
        let seeded = slot.into_inner().unwrap().unwrap();
        // Left for the first save to check against the files.
        let seen = seeded
            .unchecked
            .unwrap_or_else(|| panic!("{case}: not left to check"));
        let missing = case == "empty";
        assert_eq!(seen.list.is_none(), missing, "{case}: {seen:?}");
        assert_eq!(seen.store.is_none(), missing, "{case}: {seen:?}");
        // Trusted only where nothing follows the last whole frame: a cut
        // frame or a strange tag sends the first save to read and repair.
        assert_eq!(seeded.holds(&dir), missing, "{case}");
        // All else as a save reads it.
        let seeded = Index {
            unchecked: None,
            ..seeded
        };
        assert_eq!(seeded, Index::read(&dir).unwrap(), "{case}");
        if case == "full" {
            // Four keys: the last record keyed by its pipeline (stage 1)
            // would have the first one's.
            assert_eq!(seeded.list.keys.len(), 4);
            assert_eq!(seeded.store.keys.len(), 2);
            assert!(seeded.list.end > PSO_LIST_MAGIC.len() as u64);
            assert_eq!(2, seeded.quads.len());
            // The drawn file waits for the first save, as in `Index::read`.
            assert_eq!((seeded.drawn.keys.len(), seeded.drawn.end), (0, 0));
        }
        if case == "wrong-tags" || case == "empty" {
            assert_eq!((seeded.list.end, seeded.store.end), (0, 0));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Another instance sharing the cache folder appends between this one's
/// seed and its first save: the save keeps those records, as one that read
/// the files itself would.
#[test]
fn records_another_instance_appended_after_the_seed_are_kept() {
    let [ours, theirs, mine] = [1, 2, 3].map(|short| body(&[(1, short)], false));
    let queue_with_mine = || {
        let mut queue = Queue::default();
        queue.records.items.push(("mine".to_owned(), mine.clone()));
        Mutex::new(Some(queue))
    };
    for grown in [false, true].into_iter() {
        let dir = folder(if grown { "grown" } else { "unchanged" });
        put(
            &dir,
            PSO_LIST_FILE,
            file_with(PSO_LIST_MAGIC, &[&ours], None),
        );
        let slot = Mutex::new(None);
        assert!(seed_from_files(&dir, &slot).unwrap());
        let mut index = slot.into_inner().unwrap();
        let mut expected: Vec<&[u8]> = vec![&ours];
        if grown {
            put(
                &dir,
                PSO_LIST_FILE,
                file_with(PSO_LIST_MAGIC, &[&ours, &theirs], None),
            );
            expected.push(&theirs);
        }
        let saved = save_queue(&dir, &mut index, &queue_with_mine(), append_containers);
        assert!(matches!(saved, Some(Ok((1, _)))), "grown={grown}");
        expected.push(&mine);
        assert_eq!(
            std::fs::read(dir.join(PSO_LIST_FILE)).unwrap(),
            file_with(PSO_LIST_MAGIC, &expected, None),
            "grown={grown}"
        );
        let index = index.unwrap();
        assert!(index.unchecked.is_none(), "grown={grown}: checked once");
        assert_eq!(index.list.keys.len(), expected.len(), "grown={grown}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Another program replaces the store between the seed and the first save
/// with one of the same length holding another container: the save must
/// not trust the seed, or it would leave out a container the list names.
/// By rename, by an in-place rewrite with a later time, and by one with
/// the very same time (a 2 s file clock, a writer left open).
#[test]
fn a_store_replaced_by_one_of_the_same_length_is_read_again() {
    let [a, b] = [b"stored shader container A", b"stored shader container B"]
        .map(|bytes| super::super::shader("pixel", bytes));
    assert!(a.console_code.len() == b.console_code.len() && a.hash != b.hash);
    for how in ["renamed", "in-place", "in-place-same-mtime"] {
        let dir = folder(&format!("replaced-{how}"));
        let store = dir.join(SHADER_STORE_FILE);
        let before = file_with(SHADER_STORE_MAGIC, &[&a.console_code], None);
        fs::write(&store, &before).unwrap();
        let slot = Mutex::new(None);
        assert!(seed_from_files(&dir, &slot).unwrap());
        let mut index = slot.into_inner().unwrap();
        assert!(index.as_ref().unwrap().store.keys.contains(&a.hash));
        // Untouched: trusted.
        assert!(index.as_ref().unwrap().holds(&dir), "{how}");

        let after = file_with(SHADER_STORE_MAGIC, &[&b.console_code], None);
        assert_eq!(after.len(), before.len());
        let rewrite = |keep_time: bool| {
            let modified = |at: &Path| fs::metadata(at).and_then(|meta| meta.modified()).unwrap();
            let then = modified(&store);
            let mut rewriting = fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&store)
                .unwrap();
            rewriting.write_all(&after).unwrap();
            let time = if keep_time {
                then
            } else {
                then + std::time::Duration::from_secs(2)
            };
            rewriting.set_modified(time).unwrap();
            drop(rewriting);
            if keep_time {
                assert_eq!(modified(&store), then);
            }
        };
        if how == "renamed" {
            let beside = dir.join("staged.bin");
            fs::write(&beside, &after).unwrap();
            fs::rename(&beside, &store).unwrap();
        } else {
            rewrite(how == "in-place-same-mtime");
        }
        assert_eq!(fs::metadata(&store).unwrap().len(), before.len() as u64);
        assert!(
            !index.as_ref().unwrap().holds(&dir),
            "{how}: the replacement is seen"
        );

        let mut of_a = PsoRecord::new(false);
        of_a.shader(&a);
        let key = super::super::make::key_of([(a.stage, a.hash.as_str())].into_iter(), None);
        let mut queue = Queue::default();
        queue.note(&key, &of_a, std::slice::from_ref(&a));
        let queue = Mutex::new(Some(queue));
        assert!(
            matches!(
                save_queue(&dir, &mut index, &queue, append_containers),
                Some(Ok((1, 1)))
            ),
            "{how}"
        );

        let stored = fs::read(&store).unwrap();
        let held: Vec<Vec<u8>> = super::frames::frames(&stored, SHADER_STORE_MAGIC)
            .unwrap()
            .map(|(c, _)| c.to_vec())
            .collect();
        assert_eq!(
            held,
            [b.console_code.clone(), a.console_code.clone()],
            "{how}: A written again"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_file_that_cannot_be_read_is_an_error_and_nothing_is_seeded() {
    let slot = Mutex::new(None);
    // A folder where the list belongs: not a missing file, an error.
    let dir = folder("unreadable-list");
    fs::create_dir(dir.join(PSO_LIST_FILE)).unwrap();
    assert!(read_or_none(&dir.join(PSO_LIST_FILE)).is_err());
    assert!(Index::read(&dir).is_err());
    assert!(seed_from_files(&dir, &slot).is_err());
    assert!(slot.lock().unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);

    let dir = folder("unreadable-shaders");
    fs::create_dir(dir.join(SHADER_STORE_FILE)).unwrap();
    assert!(read_or_none(&dir.join(SHADER_STORE_FILE)).is_err());
    assert!(seed_from_files(&dir, &slot).is_err());
    assert!(slot.lock().unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);

    // A quad file that does not read: no seed, the first save reads it all.
    let dir = folder("unreadable-quads");
    write_list_and_store(&dir, false);
    fs::create_dir(dir.join(QUAD_LIST_FILE)).unwrap();
    assert!(!seed_from_files(&dir, &slot).unwrap());
    assert!(slot.lock().unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);

    // No files at all is no error: nothing listed, nothing stored.
    let dir = folder("missing");
    assert!(
        read_or_none(&dir.join(SHADER_STORE_FILE))
            .unwrap()
            .is_empty()
    );
    let list = read_or_none(&dir.join(PSO_LIST_FILE)).unwrap();
    assert!(list.is_empty());
    assert_eq!(each_record(&list, |_| panic!("no record")), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_seed_neither_replaces_an_index_nor_waits_for_a_save() {
    let dir = folder("present");
    write_list_and_store(&dir, true);
    let before = Index::read(&dir).unwrap();
    let slot = Mutex::new(Some(Index::read(&dir).unwrap()));
    let stranger = || {
        let names = HashSet::from(["other".to_owned()]);
        ListedCatalog {
            missing_shader: 0,
            seen: Seen::default(),
            store: Known {
                keys: names.clone(),
                end: 1,
            },
            list: Known {
                keys: names,
                end: 1,
            },
        }
    };
    assert!(!seed_slot(&slot, &dir, stranger()));
    assert_eq!(slot.lock().unwrap().as_ref(), Some(&before));

    // Held by a save that reads the files: left to it.
    let saving = Mutex::new(None);
    let save_holds = saving.lock().unwrap();
    assert!(!seed_slot(&saving, &dir, stranger()));
    drop(save_holds);
    assert!(saving.into_inner().unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}
