//! A save that fails partway: what the files keep and what the next save
//! writes.

use std::{
    collections::HashSet,
    fs,
    io::{self, Write},
    path::Path,
    sync::{Arc, Mutex},
};

use super::super::Shader;
use super::creation_tests::TestFolder;
use super::frames::{self, buffered, index_containers, open_at, put_frames};
use super::lines::{append_quads, read_keys};
use super::record::PsoRecord;
use super::saving::{Index, Queue, Waiting, append_containers, save_queue};
use super::startup::each_record;
use super::{
    DRAWN_LIST_FILE, PSO_LIST_FILE, QUAD_LIST_FILE, SHADER_STORE_FILE, SHADER_STORE_MAGIC,
};

const FAILURE: &str = "injected shader write failure";

/// Writes to `target` until `budget` bytes are written, then fails.
struct Failing {
    target: fs::File,
    budget: usize,
}

impl Write for Failing {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.budget == 0 && !data.is_empty() {
            return Err(io::Error::other(FAILURE));
        }
        let wrote = self.target.write(&data[..self.budget.min(data.len())])?;
        self.budget -= wrote;
        Ok(wrote)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.target.flush()
    }
}

/// The text of the file at `path`.
fn text(path: &Path) -> String {
    fs::read_to_string(path).unwrap()
}

/// A drawn or quad key: `digit` 32 times.
fn key_of_digit(digit: char) -> String {
    std::iter::repeat_n(digit, 32).collect()
}

/// Notes a compute creation of `shader` alone.
fn note_alone(queue: &Mutex<Option<Queue>>, shader: &Arc<Shader>) {
    let mut alone = PsoRecord::new(false);
    alone.shader(shader);
    let key = super::super::make::key_of([(shader.stage, shader.hash.as_str())].into_iter(), None);
    queue
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .note(&key, &alone, std::slice::from_ref(shader));
}

/// Checks that the store's `bytes` hold `expected` in order and nothing
/// else whole; where its last whole container ends.
fn holds_exactly(bytes: &[u8], expected: &[&Arc<Shader>]) -> u64 {
    let mut end = 0;
    let mut wanted = expected.iter();
    for (container, container_end) in frames::frames(bytes, SHADER_STORE_MAGIC).unwrap() {
        let shader = wanted
            .next()
            .expect("a container more than expected, or one twice");
        assert_eq!(blake3::hash(container).to_hex()[..16], *shader.hash);
        assert!(
            container == shader.console_code.as_slice(),
            "the bytes of {} differ",
            shader.hash.as_str()
        );
        end = container_end as u64;
    }
    assert!(wanted.next().is_none(), "a container is missing");
    end
}

/// The shaders of each record of a list file's `bytes`, and where it ends.
fn listed_shaders(bytes: &[u8]) -> (Vec<Vec<(&'static str, u64)>>, u64) {
    let mut all = Vec::new();
    let end = each_record(bytes, |body| all.push(body.stage_refs().collect()));
    (all, end)
}

#[test]
fn a_store_cut_mid_container_is_rewritten_from_its_last_whole_one_before_the_list() {
    let scratch = TestFolder::make();
    let committed = super::super::shader("compute", b"already committed shader");
    let first = super::super::shader("compute", &vec![0x31; 256 << 10]);
    let second = super::super::shader("compute", &vec![0x72; 256 << 10]);
    let queue = Mutex::new(Some(Queue::default()));
    let mut index = None;
    let (store_path, list_path) = (scratch.file(SHADER_STORE_FILE), scratch.file(PSO_LIST_FILE));

    note_alone(&queue, &committed);
    assert_eq!(
        save_queue(scratch.path(), &mut index, &queue, append_containers)
            .unwrap()
            .unwrap(),
        (1, 1)
    );
    let store_before = fs::read(&store_path).unwrap();
    let list_before = fs::read(&list_path).unwrap();

    note_alone(&queue, &first);
    note_alone(&queue, &second);
    let past_first = 4 + first.console_code.len();
    let budget = past_first + 4 + second.console_code.len() / 2;
    let failed = save_queue(
        scratch.path(),
        &mut index,
        &queue,
        |at_path, from, shaders| {
            assert_eq!(from, store_before.len() as u64);
            let mut sink = buffered(Failing {
                target: open_at(at_path, from)?,
                budget,
            });
            let reached = put_frames(
                &mut sink,
                from,
                SHADER_STORE_MAGIC,
                shaders.iter().map(|shader| shader.console_code.as_slice()),
            )?;
            sink.flush().map(|()| reached)
        },
    );
    assert_eq!(failed.unwrap().unwrap_err().to_string(), FAILURE);
    let partial = fs::read(&store_path).unwrap();
    assert_eq!(partial.len(), store_before.len() + budget);
    assert!(partial.starts_with(&store_before));
    let whole_part = (store_before.len() + past_first) as u64;
    assert_eq!(holds_exactly(&partial, &[&committed, &first]), whole_part);
    let names = HashSet::from([committed.hash.clone(), first.hash.clone()]);
    assert_eq!(
        index_containers(&store_path, SHADER_STORE_MAGIC).unwrap(),
        (names, whole_part)
    );
    assert_eq!(fs::read(&list_path).unwrap(), list_before);

    assert_eq!(
        save_queue(scratch.path(), &mut index, &queue, append_containers)
            .unwrap()
            .unwrap(),
        (2, 3)
    );
    let store = fs::read(&store_path).unwrap();
    let all = [&committed, &first, &second];
    assert_eq!(holds_exactly(&store, &all), store.len() as u64);
    let list = fs::read(&list_path).unwrap();
    let (records, end) = listed_shaders(&list);
    assert_eq!(end, list.len() as u64);
    assert_eq!(records.len(), all.len());
    for (shaders, made) in records.iter().zip(all) {
        assert_eq!(
            shaders,
            &[(made.stage, u64::from_str_radix(&made.hash, 16).unwrap())]
        );
    }
}

/// Saves `keys` as drawn through `index`.
fn save_drawn(dir: &Path, index: &mut Option<Index>, keys: &[&str]) {
    let queue = Queue {
        drawn: Waiting::with_queued(&[], keys.iter().map(|key| (*key).to_owned()).collect()),
        ..Queue::default()
    };
    save_queue(dir, index, &Mutex::new(Some(queue)), append_containers)
        .unwrap()
        .unwrap();
}

#[test]
fn a_drawn_batch_cut_mid_key_keeps_its_whole_lines_and_writes_the_rest_after_them() {
    let scratch = TestFolder::make();
    let drawn = scratch.file(DRAWN_LIST_FILE);
    let mut index = None;
    let [a, b, c, d] = ['a', 'b', 'c', 'd'].map(key_of_digit);
    save_drawn(scratch.path(), &mut index, &[&a]);

    // A batch that failed after one whole line and part of the next.
    let mut cut = Failing {
        target: fs::OpenOptions::new().append(true).open(&drawn).unwrap(),
        budget: 33 + 13,
    };
    let batch = format!("{b}\n{c}\n");
    assert!(cut.write_all(batch.as_bytes()).is_err());
    drop(cut);
    assert_eq!(
        fs::metadata(&drawn).map(|meta| meta.len()).unwrap(),
        33 + 33 + 13
    );

    // A new draw arrives before the failed batch is tried again.
    save_drawn(scratch.path(), &mut index, &[&d, &b, &c]);
    assert_eq!(text(&drawn), format!("{a}\n{b}\n{d}\n{c}\n"));
}

#[test]
fn at_a_restart_a_whole_last_key_stays_and_a_cut_one_goes() {
    let scratch = TestFolder::make();
    let drawn = scratch.file(DRAWN_LIST_FILE);
    let [a, b, c] = ['a', 'b', 'c'].map(key_of_digit);
    for kept in [0, 1, 13, 31, 32] {
        fs::write(&drawn, format!("{a}\r\n{}", &b[..kept])).unwrap();
        save_drawn(scratch.path(), &mut None, &[&c, &b]);
        let expected = if kept == 32 {
            format!("{a}\r\n{b}\n{c}\n")
        } else {
            format!("{a}\r\n{c}\n{b}\n")
        };
        assert_eq!(text(&drawn), expected, "a tail of {kept} bytes");
    }
}

#[test]
fn a_last_line_that_is_no_cut_key_is_kept_and_ended() {
    let scratch = TestFolder::make();
    let drawn = scratch.file(DRAWN_LIST_FILE);
    let after = key_of_digit('c');
    let padded = format!(" {} ", key_of_digit('a'));
    let too_long: String = std::iter::repeat_n('b', 33).collect();
    for last in ["legacy-key", too_long.as_str(), padded.as_str()] {
        fs::write(&drawn, last).unwrap();
        save_drawn(scratch.path(), &mut None, &[&after]);
        assert_eq!(text(&drawn), format!("{last}\n{after}\n"));
    }
}

#[test]
fn quad_keys_appended_after_a_restart_stay_on_lines_of_their_own() {
    let first = "0123456789abcdef0123456789abcdef";
    let second = "fedcba9876543210fedcba9876543210";
    for line_end in ["", "\n", "\r\n"] {
        let scratch = TestFolder::make();
        let quads = scratch.file(QUAD_LIST_FILE);
        fs::write(&quads, [first, line_end].concat()).unwrap();
        let queue = Queue {
            quads: Waiting::with_queued(&[], vec![first.into(), second.into()]),
            ..Queue::default()
        };
        save_queue(
            scratch.path(),
            &mut None,
            &Mutex::new(Some(queue)),
            append_containers,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            read_keys(scratch.path(), QUAD_LIST_FILE).unwrap(),
            HashSet::from([first.to_owned(), second.to_owned()])
        );
        let between = if line_end.is_empty() { "\n" } else { line_end };
        assert_eq!(text(&quads), format!("{first}{between}{second}\n"));
    }
}

#[test]
fn a_quad_batch_tried_again_after_a_cut_line_still_reads() {
    let scratch = TestFolder::make();
    let quads = scratch.file(QUAD_LIST_FILE);
    let wanted = "0123456789abcdef0123456789abcdef";
    let queue = Mutex::new(Some(Queue {
        quads: Waiting::with_queued(&[], vec![wanted.into()]),
        ..Queue::default()
    }));
    let mut index = Some(Index::read(scratch.path()).unwrap());

    // The append fails; then a short write is left on disk before the batch
    // is tried again with the same index.
    fs::create_dir(&quads).unwrap();
    assert!(
        save_queue(scratch.path(), &mut index, &queue, append_containers)
            .unwrap()
            .is_err()
    );
    fs::remove_dir(&quads).unwrap();
    fs::write(&quads, wanted.get(..8).unwrap()).unwrap();
    save_queue(scratch.path(), &mut index, &queue, append_containers)
        .unwrap()
        .unwrap();
    assert!(
        read_keys(scratch.path(), QUAD_LIST_FILE)
            .unwrap()
            .contains(wanted)
    );
}

#[test]
fn a_quad_file_new_or_empty_begins_with_the_first_key() {
    let scratch = TestFolder::make();
    let quads = scratch.file(QUAD_LIST_FILE);
    let pair = [String::from("first"), String::from("second")];
    for start in [None, Some("")] {
        if let Some(empty) = start {
            fs::write(&quads, empty).unwrap();
        }
        append_quads(&quads, &pair).unwrap();
        assert_eq!(text(&quads), "first\nsecond\n");
    }
}
