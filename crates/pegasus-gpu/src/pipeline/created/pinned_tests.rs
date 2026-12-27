//! Tests written against the module before its rewrite. The list files
//! outlive a build: the next start reads what this one wrote, so their names,
//! tags and byte layout must stay exactly as they are. Only the small
//! adapters at the top may change with a rewrite; the expected values may not.

use std::{
    collections::HashSet,
    io,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
};

use super::super::Shader;
use super::super::host::TitleGraphics;
use super::record::{Body, PsoRecord, replay_state};
use super::saving::{Index, Queue};
use super::{
    DRAWN_LIST_FILE, PSO_LIST_FILE, PSO_LIST_MAGIC, QUAD_LIST_FILE, SHADER_STORE_FILE,
    SHADER_STORE_MAGIC,
};

/// The index a save keeps of the files, under the name the tests below use.
type Disk = Index;

fn shader(stage: &'static str, hash: &str) -> Shader {
    Shader {
        stage,
        hash: hash.to_owned(),
        console_code: vec![7; 4],
        translated: OnceLock::new(),
        baseline: OnceLock::new(),
        masked: OnceLock::new(),
        mesh_pixel: OnceLock::new(),
        mesh_baseline: OnceLock::new(),
        mesh_masked: OnceLock::new(),
    }
}

/// The bytes a record is stored as, without its length prefix.
fn stored_body(record: &PsoRecord) -> Vec<u8> {
    record.encode()
}

/// A list or shader file holding `bodies`, as an append to a new file writes it.
fn new_file(tag: &[u8; 8], bodies: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    super::frames::put_frames(&mut out, 0, tag, bodies.iter().copied()).unwrap();
    out
}

/// Visits each record of a list file; where reading stopped.
fn visit_listed<'a>(bytes: &'a [u8], visit: impl FnMut(Body<'a>)) -> u64 {
    super::startup::each_record(bytes, visit)
}

/// Each record of a list file as (stages with short hashes, key), and the
/// length up to the last whole record.
fn read_list(bytes: &[u8]) -> (Vec<(Vec<(&'static str, u64)>, String)>, u64) {
    let mut states = super::startup::States::default();
    let mut seen = Vec::new();
    let whole = visit_listed(bytes, |record| {
        let key = super::startup::key_of(&record, states.described(&record));
        seen.push((record.stage_refs().collect(), key));
    });
    (seen, whole)
}

/// The short names of the containers in a shader file, and its whole length.
fn read_shader_file(bytes: &[u8]) -> (Vec<String>, u64) {
    let mut names = Vec::new();
    let mut whole = 0;
    if let Some(frames) = super::frames::frames(bytes, SHADER_STORE_MAGIC) {
        whole = SHADER_STORE_MAGIC.len();
        for (container, end) in frames {
            names.push(super::frames::short_name(&blake3::hash(container)));
            whole = end;
        }
    }
    (names, whole as u64)
}

/// The keys a drawn-pipelines file holds, and its length without a torn key.
fn read_drawn(bytes: &[u8]) -> (Vec<String>, usize) {
    let (found, kept) = super::lines::drawn_keys(bytes);
    let mut sorted: Vec<String> = found.into_iter().collect();
    sorted.sort();
    (sorted, kept)
}

/// What one record body reads as: its stages with short hashes, and the
/// description of its graphics state (`None` for no stream); `None` for a
/// body that does not read.
fn read_body(body: &[u8]) -> Option<(Vec<(&'static str, u64)>, Option<String>)> {
    let record = Body::read(body)?;
    let state = record
        .stream()
        .map(|stream| replay_state(stream).describe());
    Some((record.stage_refs().collect(), state))
}

/// What the save index holds of the shader file at `path`: its short
/// names and its length up to the last whole container.
fn index_shader_file(path: &Path) -> (HashSet<String>, u64) {
    super::frames::index_containers(path, SHADER_STORE_MAGIC).unwrap()
}

/// A fresh put-aside queue, and one creation noted into it.
fn queue() -> Mutex<Option<Queue>> {
    Mutex::new(Some(Queue::default()))
}
fn note_into(queue: &Mutex<Option<Queue>>, key: &str, record: &PsoRecord, shaders: &[Arc<Shader>]) {
    queue
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .note(key, record, shaders);
}
/// How many records, containers, quad keys and drawn keys wait in `queue`.
fn waiting_in(queue: &Mutex<Option<Queue>>) -> [usize; 4] {
    let guard = queue.lock().unwrap();
    let n = guard.as_ref().unwrap();
    [
        n.records.items.len(),
        n.containers.items.len(),
        n.quads.items.len(),
        n.drawn.items.len(),
    ]
}
/// One save of `queue` into `dir` with the index `index` (`None`: read it).
fn save_queue(
    dir: &Path,
    index: &mut Option<Disk>,
    queue: &Mutex<Option<Queue>>,
) -> Option<io::Result<(usize, usize)>> {
    super::saving::save_queue(dir, index, queue, super::saving::append_containers)
}
fn scratch_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let folder = std::env::temp_dir().join(format!(
        "pegasus-created-pin-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

const NAMES: [(&str, &str); 4] = [
    ("list", "created-pipelines.bin"),
    ("shaders", "created-shaders.bin"),
    ("quads", "quad-pipelines.txt"),
    ("drawn", "drawn-pipelines.txt"),
];

#[test]
fn file_names_and_tags_are_unchanged() {
    assert_eq!(
        [
            PSO_LIST_FILE,
            SHADER_STORE_FILE,
            QUAD_LIST_FILE,
            DRAWN_LIST_FILE
        ],
        NAMES.map(|(_, name)| name)
    );
    assert_eq!(PSO_LIST_MAGIC, b"VICPSOS1");
    assert_eq!(SHADER_STORE_MAGIC, b"VICPSHD1");
}

#[test]
fn a_record_is_stored_with_the_same_bytes() {
    // Two shaders and a stream with one plain subobject: type 5, data 1..=4.
    let mut record = PsoRecord::new(true);
    record.shader(&shader("vertex", "0123456789abcdef"));
    record.shader(&shader("pixel", "fedcba9876543210"));
    // A shader of an unknown stage or with a bad hash is left out.
    record.shader(&shader("ray", "0123456789abcdef"));
    record.shader(&shader("pixel", "not hex"));
    let subobject: [u8; 8] = [5, 0, 0, 0, 1, 2, 3, 4];
    // SAFETY: a whole 8-byte subobject of a plain type.
    unsafe { record.subobject(5, subobject.as_ptr(), subobject.len()) };
    let body = stored_body(&record);
    let expected: Vec<u8> = [
        &[2u8][..],
        &[0],
        &0x0123456789abcdefu64.to_le_bytes(),
        &[1],
        &0xfedcba9876543210u64.to_le_bytes(),
        &[1],
        &5u32.to_le_bytes(),
        &4u32.to_le_bytes(),
        &[1, 2, 3, 4],
    ]
    .concat();
    assert_eq!(body, expected);

    // A compute creation: no stream.
    let mut compute = PsoRecord::new(false);
    compute.shader(&shader("compute", "00000000000000ff"));
    let expected: Vec<u8> = [&[1u8][..], &[5], &0xffu64.to_le_bytes(), &[0]].concat();
    assert_eq!(stored_body(&compute), expected);

    // A list file: the tag, then each body behind its u32 length.
    let file = new_file(PSO_LIST_MAGIC, &[&body]);
    let expected: Vec<u8> = [&b"VICPSOS1"[..], &(body.len() as u32).to_le_bytes(), &body].concat();
    assert_eq!(file, expected);
}

#[test]
fn a_hand_built_list_reads_back_and_stops_at_a_torn_record() {
    let compute: Vec<u8> = [&[1u8][..], &[5], &0x00112233aabbccddu64.to_le_bytes(), &[0]].concat();
    let pair: Vec<u8> = [
        &[2u8][..],
        &[0],
        &1u64.to_le_bytes(),
        &[1],
        &2u64.to_le_bytes(),
        &[0],
    ]
    .concat();
    let mut file: Vec<u8> = b"VICPSOS1".to_vec();
    for record in [&compute, &pair] {
        file.extend((record.len() as u32).to_le_bytes());
        file.extend(record.iter());
    }
    let whole = u64::try_from(file.len()).unwrap();
    // A record cut short by a kill.
    file.extend_from_slice(&40u32.to_le_bytes());
    file.extend_from_slice(&[1, 5]);

    let (records, read_to) = read_list(&file);
    assert_eq!(read_to, whole);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].0, [("compute", 0x00112233aabbccdd)]);
    assert_eq!(records[1].0, [("vertex", 1), ("pixel", 2)]);
    // Keys are the ones `make` gives the same creation.
    assert_eq!(
        records[0].1,
        super::super::make::key_of(std::iter::once(("compute", "00112233aabbccdd")), None)
    );
    assert_eq!(
        records[1].1,
        super::super::make::key_of(
            [
                ("vertex", "0000000000000001"),
                ("pixel", "0000000000000002")
            ]
            .into_iter(),
            None
        )
    );
    // Another tag: nothing.
    assert_eq!(read_list(b"VICPSOS2\x01\x00\x00\x00\x00").1, 0);
}

#[test]
fn a_shader_file_names_containers_by_their_blake3_prefix() {
    let containers: [&[u8]; 2] = [b"first container", b"second"];
    let file = new_file(SHADER_STORE_MAGIC, &containers);
    let expected: Vec<u8> = [
        &b"VICPSHD1"[..],
        &15u32.to_le_bytes(),
        b"first container",
        &6u32.to_le_bytes(),
        b"second",
    ]
    .concat();
    assert_eq!(file, expected);
    let (names, whole) = read_shader_file(&file);
    assert_eq!(whole as usize, file.len());
    let short = |bytes: &[u8]| blake3::hash(bytes).to_hex()[..16].to_owned();
    assert_eq!(names, [short(b"first container"), short(b"second")]);
    // A torn container is not named and not counted.
    let mut torn = file.clone();
    torn.extend_from_slice(&9u32.to_le_bytes());
    torn.extend_from_slice(b"cut");
    assert_eq!(read_shader_file(&torn), (names, file.len() as u64));
}

#[test]
fn the_drawn_file_is_one_key_per_line() {
    let a = "0123456789abcdef0123456789abcdef";
    let b = "fedcba9876543210fedcba9876543210";
    let file = format!("{a}\n{b}\n");
    assert_eq!(
        read_drawn(file.as_bytes()),
        (vec![a.to_owned(), b.to_owned()], file.len())
    );
    // A short hex tail is a torn key, dropped; a whole key without its newline stays.
    let torn = format!("{a}\n{}", &b[..10]);
    assert_eq!(
        read_drawn(torn.as_bytes()),
        (vec![a.to_owned()], a.len() + 1)
    );
    let unterminated = format!("{a}\n{b}");
    assert_eq!(
        read_drawn(unterminated.as_bytes()),
        (vec![a.to_owned(), b.to_owned()], unterminated.len())
    );
}

#[test]
fn an_input_layout_is_stored_with_its_names_and_fields() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::PCSTR;
    let name = std::ffi::CString::new("TEXCOORD").unwrap();
    let element = D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(name.as_ptr().cast()),
        SemanticIndex: 3,
        Format: DXGI_FORMAT(16),
        InputSlot: 2,
        AlignedByteOffset: 40,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
        InstanceDataStepRate: 1,
    };
    // The subobject: its type at +0, the description at +8.
    let mut layout_subobject = [12u64, 0, 0];
    let at = layout_subobject.as_mut_ptr().cast::<u8>();
    let mut record = PsoRecord::new(true);
    // SAFETY: a whole input layout subobject whose element and name live
    // through the call.
    unsafe {
        at.add(8)
            .cast::<D3D12_INPUT_LAYOUT_DESC>()
            .write_unaligned(D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: &element,
                NumElements: 1,
            });
        record.subobject(12, at, 24);
    }
    let data: Vec<u8> = [
        &1u32.to_le_bytes()[..],
        &8u32.to_le_bytes(),
        b"TEXCOORD",
        &3u32.to_le_bytes(),
        &16u32.to_le_bytes(),
        &2u32.to_le_bytes(),
        &40u32.to_le_bytes(),
        &1u32.to_le_bytes(),
        &1u32.to_le_bytes(),
    ]
    .concat();
    let expected: Vec<u8> = [
        &[0u8, 1][..],
        &12u32.to_le_bytes(),
        &(data.len() as u32).to_le_bytes(),
        &data,
    ]
    .concat();
    assert_eq!(stored_body(&record), expected);

    // No element array: the subobject is left out, the stream stays.
    let mut empty = PsoRecord::new(true);
    // SAFETY: as above, with a null element pointer.
    unsafe {
        at.add(8)
            .cast::<D3D12_INPUT_LAYOUT_DESC>()
            .write_unaligned(D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: std::ptr::null(),
                NumElements: 4,
            });
        empty.subobject(12, at, 24);
    }
    assert_eq!(stored_body(&empty), [0, 1]);

    // A record without a stream keeps no subobject at all.
    let mut compute = PsoRecord::new(false);
    let plain: [u8; 8] = [9, 0, 0, 0, 1, 2, 3, 4];
    // SAFETY: a whole 8-byte subobject.
    unsafe { compute.subobject(9, plain.as_ptr(), 8) };
    assert_eq!(stored_body(&compute), [0, 0]);

    // A plain subobject shorter than its type field: no data.
    let mut short = PsoRecord::new(true);
    // SAFETY: the reading stops at the given size.
    unsafe { short.subobject(9, plain.as_ptr(), 2) };
    let expected: Vec<u8> = [&[0u8, 1][..], &9u32.to_le_bytes(), &0u32.to_le_bytes()].concat();
    assert_eq!(stored_body(&short), expected);
}

#[test]
fn a_body_that_does_not_read_ends_the_list_before_it() {
    let good: Vec<u8> = [&[1u8][..], &[0], &7u64.to_le_bytes(), &[0]].concat();
    // Stage 8 is no stage.
    let bad_stage: Vec<u8> = [&[1u8][..], &[8], &7u64.to_le_bytes(), &[0]].concat();
    // A subobject longer than what follows it.
    let bad_trail: Vec<u8> = [
        &[0u8, 1][..],
        &9u32.to_le_bytes(),
        &8u32.to_le_bytes(),
        &[1, 2],
    ]
    .concat();
    // A hash cut short.
    let short_hash: Vec<u8> = [&[1u8][..], &[0], &[1, 2, 3]].concat();
    // No stream flag.
    let no_flag: Vec<u8> = [&[1u8][..], &[0], &7u64.to_le_bytes()].concat();
    for bad in [&bad_stage, &bad_trail, &short_hash, &no_flag] {
        assert!(read_body(bad).is_none(), "{bad:?}");
        let file = new_file(PSO_LIST_MAGIC, &[&good, bad, &good]);
        let (records, whole) = read_list(&file);
        assert_eq!(records.len(), 1);
        assert_eq!(whole, (PSO_LIST_MAGIC.len() + 4 + good.len()) as u64);
    }
    // Any flag but 0 is a stream; after 0 the rest of the body is not read.
    let flag_two: Vec<u8> = [
        &[0u8, 2][..],
        &9u32.to_le_bytes(),
        &4u32.to_le_bytes(),
        &[1, 0, 0, 0],
    ]
    .concat();
    assert!(read_body(&flag_two).unwrap().1.is_some());
    let junk_after_zero: Vec<u8> = [&[0u8, 0][..], &[0xff, 0xff, 0xff]].concat();
    assert_eq!(read_body(&junk_after_zero), Some((vec![], None)));
    // An empty stream reads as the default state.
    assert_eq!(
        read_body(&[0, 1]).unwrap().1.unwrap(),
        TitleGraphics::default().describe()
    );
}

#[test]
fn a_stored_subobject_is_read_zero_filled_and_cut_at_its_largest_size() {
    let mask = |data: &[u8]| -> String {
        let body: Vec<u8> = [
            &[0u8, 1][..],
            &9u32.to_le_bytes(),
            &(data.len() as u32).to_le_bytes(),
            data,
        ]
        .concat();
        read_body(&body).unwrap().1.unwrap()
    };
    let whole = mask(&[0xaa, 0x55, 0, 0]);
    assert_ne!(whole, TitleGraphics::default().describe());
    assert_eq!(mask(&[0xaa, 0x55]), whole);
    let mut long = vec![0xaa, 0x55, 0, 0];
    long.resize(400, 0x77);
    assert_eq!(mask(&long), whole);
    // An input layout whose count runs past its data is passed over.
    let layout: Vec<u8> = [
        &[0u8, 1][..],
        &12u32.to_le_bytes(),
        &4u32.to_le_bytes(),
        &5u32.to_le_bytes(),
    ]
    .concat();
    assert_eq!(
        read_body(&layout).unwrap().1.unwrap(),
        TitleGraphics::default().describe()
    );
    // A name with a NUL in it does not make a layout either.
    let nul: Vec<u8> = [
        &1u32.to_le_bytes()[..],
        &2u32.to_le_bytes(),
        &[b'A', 0],
        &[0u8; 24],
    ]
    .concat();
    let layout: Vec<u8> = [
        &[0u8, 1][..],
        &12u32.to_le_bytes(),
        &(nul.len() as u32).to_le_bytes(),
        &nul,
    ]
    .concat();
    assert_eq!(
        read_body(&layout).unwrap().1.unwrap(),
        TitleGraphics::default().describe()
    );
}

#[test]
fn noting_keeps_one_record_per_key_and_one_container_per_shader() {
    let vs = super::super::shader("vertex", b"pin vertex");
    let ps = super::super::shader("pixel", b"pin pixel");
    let other = super::super::shader("pixel", b"pin other pixel");
    let q = queue();
    let mut created = PsoRecord::new(false);
    created.shader(&vs);
    let record = &created;
    note_into(&q, "k1", record, &[Arc::clone(&vs), Arc::clone(&ps)]);
    assert_eq!(waiting_in(&q), [1, 2, 0, 0]);
    // The same key again, even with other shaders: nothing new.
    note_into(&q, "k1", record, &[Arc::clone(&other)]);
    assert_eq!(waiting_in(&q), [1, 2, 0, 0]);
    // A new key sharing a shader: its record, and only the new container.
    note_into(&q, "k2", record, &[Arc::clone(&vs), Arc::clone(&other)]);
    assert_eq!(waiting_in(&q), [2, 3, 0, 0]);
}

#[test]
fn a_failed_list_append_keeps_the_containers_and_puts_the_records_back() {
    let dir = scratch_dir("list-fails");
    let shader = super::super::shader("compute", b"pin container for a failing list");
    let mut alone = PsoRecord::new(false);
    alone.shader(&shader);
    let q = queue();
    note_into(&q, "only", &alone, std::slice::from_ref(&shader));
    let mut index = Some(Disk::read(&dir).unwrap());
    // A folder where the list belongs: its append fails.
    std::fs::create_dir(dir.join(PSO_LIST_FILE)).unwrap();
    assert!(matches!(save_queue(&dir, &mut index, &q), Some(Err(_))));
    let stored = std::fs::read(dir.join(SHADER_STORE_FILE)).unwrap();
    assert_eq!(
        read_shader_file(&stored).0,
        std::slice::from_ref(&shader.hash)
    );
    assert_eq!(waiting_in(&q), [1, 0, 0, 0]);
    std::fs::remove_dir(dir.join(PSO_LIST_FILE)).unwrap();
    assert!(matches!(save_queue(&dir, &mut index, &q), Some(Ok((1, 1)))));
    // The container is not written twice.
    assert_eq!(std::fs::read(dir.join(SHADER_STORE_FILE)).unwrap(), stored);
    assert_eq!(
        read_list(&std::fs::read(dir.join(PSO_LIST_FILE)).unwrap())
            .0
            .len(),
        1
    );
    assert_eq!(waiting_in(&q), [0, 0, 0, 0]);
    // Nothing waits: no save.
    assert!(save_queue(&dir, &mut index, &q).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_save_index_of_a_shader_file_stops_at_a_torn_length_or_a_wrong_tag() {
    let dir = scratch_dir("index");
    let store = dir.join(SHADER_STORE_FILE);
    let path = store.as_path();
    assert_eq!(index_shader_file(path), (HashSet::new(), 0));
    let file = new_file(SHADER_STORE_MAGIC, &[b"one", b"two"]);
    let names: HashSet<String> = read_shader_file(&file).0.into_iter().collect();
    for tail in [&[][..], &[5, 0], &[5, 0, 0, 0, 1]] {
        std::fs::write(path, [&file[..], tail].concat()).unwrap();
        assert_eq!(
            index_shader_file(path),
            (names.clone(), file.len() as u64),
            "{tail:?}"
        );
    }
    std::fs::write(path, b"VICPSHD").unwrap();
    assert_eq!(index_shader_file(path), (HashSet::new(), 0));
    std::fs::write(path, [&b"VICPSHD2"[..], &file[8..]].concat()).unwrap();
    assert_eq!(index_shader_file(path), (HashSet::new(), 0));
    let _ = std::fs::remove_dir_all(&dir);
}
