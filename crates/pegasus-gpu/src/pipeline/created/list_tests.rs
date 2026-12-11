//! Reading the list and the store back: where reading stops, how states
//! and containers are shared, and the keys records get.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use super::super::host::TitleGraphics;
use super::frames::put_frames;
use super::record::{Body, INPUT_LAYOUT, PsoRecord};
use super::saving::{Index, Queue, Waiting, append_containers, save_queue};
use super::startup::{Containers, States, each_record, key_of, short_value, spell};
use super::{
    DRAWN_LIST_FILE, PSO_LIST_FILE, PSO_LIST_MAGIC, SHADER_STORE_FILE, SHADER_STORE_MAGIC,
};

/// A file of `tag` holding `frames`, as a first append writes it.
fn file_of(tag: &[u8; 8], frames: &[&[u8]]) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_frames(&mut bytes, 0, tag, frames.iter().copied()).unwrap();
    bytes
}

/// Every record of a list file, kept, and where reading stopped.
fn all_records(bytes: &[u8]) -> (Vec<Body<'_>>, u64) {
    let mut kept = Vec::new();
    let end = each_record(bytes, |body| kept.push(body));
    (kept, end)
}

/// The folder of a populated pipeline cache to time against, if given.
fn bench_folder() -> Option<std::path::PathBuf> {
    pegasus_core::env::var_os("PEGASUS_LIST_BENCH_DIR").map(Into::into)
}

/// A record's key with its state replayed afresh, not shared.
fn fresh_key(body: &Body<'_>) -> String {
    let text = body
        .stream()
        .map(|stream| super::record::replay_state(stream).describe());
    key_of(body, text.as_deref().unwrap_or(""))
}

#[test]
fn reading_the_list_stops_before_a_record_that_does_not_read() {
    let empty_compute: &[u8] = &[0, 0];
    // One shader of stage 255: no such stage.
    let bad: &[u8] = &[1, 255];
    let good_only = file_of(PSO_LIST_MAGIC, &[empty_compute]);
    let file = file_of(PSO_LIST_MAGIC, &[empty_compute, bad, empty_compute]);
    let mut count = 0;
    assert_eq!(each_record(&file, |_| count += 1), good_only.len() as u64);
    assert_eq!(count, 1);
    assert_eq!(
        each_record(b"wrong tag", |_| unreachable!(
            "a record behind another tag"
        )),
        0
    );
}

#[test]
fn drawn_keys_are_saved_once_each_and_read_back() {
    let nanos = std::time::UNIX_EPOCH
        .elapsed()
        .map_or(0, |since| since.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("pegasus-drawn-keys-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let queue = Mutex::new(Some(Queue {
        drawn: Waiting::with_queued(&["aaa", "bbb"], vec!["aaa".into(), "bbb".into()]),
        ..Queue::default()
    }));
    let mut index = None;
    assert!(matches!(
        save_queue(&dir, &mut index, &queue, append_containers),
        Some(Ok((0, 0)))
    ));
    let on_disk = super::lines::read_keys(&dir, DRAWN_LIST_FILE).unwrap();
    assert_eq!(on_disk, HashSet::from(["aaa".to_owned(), "bbb".to_owned()]));
    // One key the file has and one it lacks: only the second is appended.
    queue
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .drawn
        .items
        .extend(["aaa".to_owned(), "ccc".to_owned()]);
    assert!(matches!(
        save_queue(&dir, &mut index, &queue, append_containers),
        Some(Ok((0, 0)))
    ));
    let text = std::fs::read_to_string(dir.join(DRAWN_LIST_FILE)).unwrap();
    assert_eq!(text.lines().collect::<Vec<_>>(), ["aaa", "bbb", "ccc"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "times a private, populated pipeline cache named by PEGASUS_LIST_BENCH_DIR"]
fn keys_of_the_whole_list_agree_however_it_is_read() {
    let Some(cache) = bench_folder() else { return };
    let list = std::fs::read(cache.join(PSO_LIST_FILE)).unwrap();
    // Keys of every record, with states shared or replayed afresh, visited
    // one at a time or all held at once: the same keys every way.
    fn pass<'a>(bytes: &'a [u8], shared: bool, hold_all: bool) -> (usize, u64, blake3::Hash) {
        let began = std::time::Instant::now();
        let mut states = States::default();
        let mut keys_digest = blake3::Hasher::new();
        let mut keyed = 0usize;
        let mut key_one = |body: &Body<'a>| {
            let key = if shared {
                key_of(body, states.described(body))
            } else {
                fresh_key(body)
            };
            keys_digest.update(key.as_bytes());
            keyed += 1;
        };
        let (end, held) = if hold_all {
            let (all, end) = all_records(bytes);
            all.iter().for_each(&mut key_one);
            (end, all.capacity())
        } else {
            (each_record(bytes, |body| key_one(&body)), 1)
        };
        let live = held * std::mem::size_of::<Body<'a>>();
        println!(
            "catalog shared={shared} hold_all={hold_all}: {keyed} records, {} distinct states, {live} record bytes live, {} ms",
            states.by_bytes.len(),
            began.elapsed().as_millis()
        );
        (keyed, end, keys_digest.finalize())
    }
    let first = pass(&list, false, false);
    assert!(first.0 > 0);
    for (shared, hold_all) in [(true, false), (true, false), (false, true)] {
        assert_eq!(pass(&list, shared, hold_all), first);
    }
}

#[test]
fn listed_shaders_share_live_creations_and_ignore_a_torn_last_record() {
    let data: &[u8] = b"synthetic listed shader";
    let whole = file_of(SHADER_STORE_MAGIC, &[data]);
    let mut store = whole.clone();
    store.extend_from_slice(&12u32.to_le_bytes());
    store.push(9);
    let frames: Vec<_> = super::frames::frames(&store, SHADER_STORE_MAGIC)
        .unwrap()
        .collect();
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].1, whole.len());
    let live = super::super::shader("pixel", data);
    let (mut containers, end) = Containers::load(&store);
    assert_eq!(end, whole.len() as u64);
    assert_eq!(containers.names(), HashSet::from([live.hash.clone()]));
    assert!(
        containers
            .shader("pixel", short_value(&blake3::hash(b"absent")))
            .is_none()
    );
    // A name that is no hex number names nothing.
    let by_name = |containers: &mut Containers<'_>, name: &str| {
        u64::from_str_radix(name, 16)
            .ok()
            .and_then(|short| containers.shader("pixel", short))
    };
    assert!(by_name(&mut containers, "not in the file").is_none());
    let short = u64::from_str_radix(&live.hash, 16).unwrap();
    for _ in 0..2 {
        assert!(Arc::ptr_eq(
            &live,
            &containers.shader("pixel", short).unwrap()
        ));
    }
}

#[test]
fn a_short_value_spelled_out_is_the_blake3_prefix() {
    let samples: [&[u8]; 4] = [b"", b"a", b"shader container bytes", &[0xff; 64]];
    for sample in samples {
        let digest = blake3::hash(sample);
        assert_eq!(
            spell(short_value(&digest)),
            digest.to_hex().as_bytes()[..16]
        );
    }
    for (value, text) in [
        (0, "0000000000000000"),
        (0x0001_0203_abcd_ef09, "00010203abcdef09"),
        (u64::MAX, "ffffffffffffffff"),
    ] {
        assert_eq!(spell(value), text.as_bytes());
    }
}

#[test]
fn records_of_any_shader_count_read_back_whole_and_keyed_as_make_keys_them() {
    // Records of 0 to 10 shaders read back whole and in order, and their
    // keys match `make`'s on both sides of the eight spelled on the stack.
    let stages = [
        "vertex",
        "pixel",
        "domain",
        "hull",
        "geometry",
        "mesh",
        "compute",
        "amplification",
        "pixel",
        "vertex",
    ];
    for count in 0..=stages.len() {
        let wanted: Vec<(&'static str, u64)> = stages[..count]
            .iter()
            .zip(1u64..)
            .map(|(&stage, short)| (stage, short))
            .collect();
        let mut body = vec![count as u8];
        for &(stage, short) in &wanted {
            body.push(
                super::record::STAGES
                    .iter()
                    .position(|&s| s == stage)
                    .unwrap() as u8,
            );
            body.extend_from_slice(&short.to_le_bytes());
        }
        body.push(0);
        let read = Body::read(&body).unwrap();
        assert_eq!(read.stage_refs().collect::<Vec<_>>(), wanted);
        let spelled: Vec<(&str, String)> = wanted
            .iter()
            .map(|&(stage, short)| (stage, format!("{short:016x}")))
            .collect();
        let expected = super::super::make::key_of(
            spelled.iter().map(|(stage, hex)| (*stage, hex.as_str())),
            None,
        );
        assert_eq!(key_of(&read, ""), expected, "{count} shaders");
    }
}

#[test]
fn an_input_layout_claiming_too_many_elements_reads_as_none() {
    // An input layout claiming u32::MAX elements in 4 bytes of data: it does
    // not read, and the record's state is the default one.
    let mut body = vec![0u8, 1];
    body.extend(INPUT_LAYOUT.to_le_bytes());
    body.extend(4u32.to_le_bytes());
    body.extend(u32::MAX.to_le_bytes());
    let file = file_of(PSO_LIST_MAGIC, &[&body]);
    let default = TitleGraphics::default().describe();
    let mut records = 0;
    let end = each_record(&file, |record| {
        records += 1;
        let replayed = super::record::replay_state(record.stream().expect("a stream"));
        assert_eq!(replayed.describe(), default);
    });
    assert_eq!((records, end), (1, file.len() as u64));
}

/// The description the golden record's state has, assembled from literals.
fn golden_description() -> String {
    let target = [
        "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), ",
        "SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), ",
        "SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), ",
        "LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }",
    ]
    .concat();
    let stencil_face = "D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: D3D12_STENCIL_OP(1), \
        StencilDepthFailOp: D3D12_STENCIL_OP(1), StencilPassOp: D3D12_STENCIL_OP(1), StencilFunc: D3D12_COMPARISON_FUNC(8) }";
    let mut text = String::new();
    text += "D3D12_BLEND_DESC { AlphaToCoverageEnable: BOOL(0), IndependentBlendEnable: BOOL(0), RenderTarget: [";
    text += &vec![target.as_str(); 8].join(", ");
    text += "] } 21930 ";
    text += "D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE(3), CullMode: D3D12_CULL_MODE(3), \
        FrontCounterClockwise: BOOL(0), DepthBias: 0, DepthBiasClamp: 0.0, SlopeScaledDepthBias: 0.0, \
        DepthClipEnable: BOOL(1), MultisampleEnable: BOOL(0), AntialiasedLineEnable: BOOL(0), \
        ForcedSampleCount: 0, ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(0) } ";
    text += "D3D12_DEPTH_STENCIL_DESC { DepthEnable: BOOL(1), DepthWriteMask: D3D12_DEPTH_WRITE_MASK(1), \
        DepthFunc: D3D12_COMPARISON_FUNC(2), StencilEnable: BOOL(0), StencilReadMask: 255, StencilWriteMask: 255, ";
    text += &format!("FrontFace: {stencil_face}, BackFace: {stencil_face} }} ");
    text += r#"["\"POSITION\" 0 45 1 12 0 0"] 0 0 "#;
    text += "D3D12_RT_FORMAT_ARRAY { RTFormats: [";
    text += &["DXGI_FORMAT(0)"; 8].join(", ");
    text += "], NumRenderTargets: 0 } 0 DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }";
    text
}

#[test]
fn equal_stored_states_are_replayed_once_and_describe_as_the_title_call_does() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::PCSTR;

    let semantic = CString::new("POSITION").unwrap();
    // DXGI_FORMAT(118) is console-only and `pc_format` makes it 45: the
    // golden description fails if `lay_out_inputs` stops mapping it.
    let element = D3D12_INPUT_ELEMENT_DESC {
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        Format: DXGI_FORMAT(118),
        SemanticName: PCSTR(semantic.as_ptr().cast()),
        InputSlot: 1,
        AlignedByteOffset: 12,
        SemanticIndex: 0,
        InstanceDataStepRate: 0,
    };
    let mut layout = [0u64; 3];
    layout[0] = u64::from(INPUT_LAYOUT);
    // SAFETY: the description goes 8 bytes into the 24-byte subobject.
    unsafe {
        let desc = D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: &element,
            NumElements: 1,
        };
        layout
            .as_mut_ptr()
            .cast::<u8>()
            .add(8)
            .cast::<D3D12_INPUT_LAYOUT_DESC>()
            .write_unaligned(desc);
    }
    let sample_mask = |mask: u32| -> [u8; 8] {
        let mut subobject = [0u8; 8];
        subobject[..4].copy_from_slice(&9u32.to_le_bytes());
        subobject[4..].copy_from_slice(&mask.to_le_bytes());
        subobject
    };
    let (mask_a, mask_c) = (sample_mask(0x55aa), sample_mask(0x1234));

    // The state the title's own call makes; its description must change
    // as it is read into.
    let mut direct = TitleGraphics::default();
    let untouched = direct.describe();
    // SAFETY: whole subobjects of the types read.
    unsafe {
        assert!(direct.read(INPUT_LAYOUT, layout.as_ptr().cast()));
        assert!(direct.read(9, mask_a.as_ptr()));
    }
    assert_ne!(
        direct.describe(),
        untouched,
        "the description follows the state"
    );

    // Records a and b share their state's bytes; c has another mask.
    let (vs, ps_a, ps_b) = (
        super::super::shader("vertex", b"vs-a"),
        super::super::shader("pixel", b"ps-a"),
        super::super::shader("pixel", b"ps-b"),
    );
    let make = |pixel: &super::super::Shader, mask: &[u8; 8]| {
        let mut record = PsoRecord::new(true);
        record.shader(&vs);
        record.shader(pixel);
        // SAFETY: whole subobjects, the layout's element alive.
        unsafe {
            record.subobject(INPUT_LAYOUT, layout.as_ptr().cast(), 24);
            record.subobject(9, mask.as_ptr(), 8);
        }
        record.encode()
    };
    let bodies = [
        make(&ps_a, &mask_a),
        make(&ps_b, &mask_a),
        make(&ps_a, &mask_c),
    ];
    let file = file_of(PSO_LIST_MAGIC, &[&bodies[0], &bodies[1], &bodies[2]]);
    let (records, end) = all_records(&file);
    assert_eq!((records.len(), end), (3, file.len() as u64));

    let mut states = States::default();
    let shared: Vec<_> = records
        .iter()
        .map(|record| states.of(record).0.unwrap())
        .collect();
    assert!(
        Arc::ptr_eq(&shared[0], &shared[1]),
        "the same bytes share one state"
    );
    assert!(!Arc::ptr_eq(&shared[0], &shared[2]));
    assert_eq!(shared[0].describe(), direct.describe());
    // Values taken from the code before it was rewritten, for the record of
    // vertex "vs-a", pixel "ps-a", POSITION in format 118 (45 on the host)
    // and mask 0x55aa: a change to the key or the description shows here.
    assert_eq!(shared[0].describe(), golden_description());
    assert_eq!(
        key_of(&records[0], states.described(&records[0])),
        "4c62d289523e020bb8d6062ef4017d4b"
    );
    for record in &records {
        assert_eq!(key_of(record, states.described(record)), fresh_key(record));
    }
}

#[test]
#[ignore = "times a private, populated pipeline cache named by PEGASUS_LIST_BENCH_DIR (PEGASUS_LIST_BENCH_MODE: parse_only or full)"]
fn reading_the_whole_list_at_the_start_in_time_and_memory() {
    use std::time::Instant;
    use windows_sys::Win32::System::{
        ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX},
        Threading::GetCurrentProcess,
    };

    /// Private bytes and peak working set, in MiB.
    fn memory() -> (f64, f64) {
        // SAFETY: a plain counters struct, its size given in `cb`.
        let mut counters: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
        counters.cb = std::mem::size_of_val(&counters) as u32;
        // SAFETY: this process's handle and the struct above.
        let filled = unsafe {
            K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut counters).cast(), counters.cb)
        };
        assert!(filled != 0, "K32GetProcessMemoryInfo failed");
        const MIB: f64 = 1024.0 * 1024.0;
        (
            counters.PrivateUsage as f64 / MIB,
            counters.PeakWorkingSetSize as f64 / MIB,
        )
    }

    // This one reads the process environment alone, as a separate process.
    let Some(named) = std::env::var_os("PEGASUS_LIST_BENCH_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(named);
    let mode = std::env::var("PEGASUS_LIST_BENCH_MODE").unwrap_or_else(|_| String::from("full"));
    let share = mode != "parse_only";
    let read_began = Instant::now();
    let store = std::fs::read(dir.join(SHADER_STORE_FILE)).unwrap();
    let list = std::fs::read(dir.join(PSO_LIST_FILE)).unwrap();
    let read_ms = read_began.elapsed().as_secs_f64() * 1e3;

    let (private_before, peak_before) = memory();
    let began = Instant::now();
    let (mut containers, _) = Containers::load(&store);
    let mut states = States::default();
    let mut by_key: HashMap<String, Arc<super::super::make::Pending>> = HashMap::new();
    let mut keys_digest = blake3::Hasher::new();
    let mut handed = 0usize;
    each_record(&list, |body| {
        let Some(shaders) = body
            .stage_refs()
            .map(|(stage, short)| containers.shader(stage, short))
            .collect::<Option<Vec<_>>>()
        else {
            return;
        };
        let pending = if share {
            let (state, text) = states.of(&body);
            super::super::make::Pending::from_description(shaders, state, text)
        } else {
            let state = body
                .stream()
                .map(|stream| Arc::new(super::record::replay_state(stream)));
            super::super::make::Pending::new(shaders, state)
        };
        keys_digest.update(pending.run_key().as_bytes());
        by_key
            .entry(pending.run_key().to_owned())
            .or_insert_with(|| Arc::new(pending));
        handed += 1;
    });
    let distinct_states = states.by_bytes.len();
    drop(states);
    let work_ms = began.elapsed().as_secs_f64() * 1e3;
    let (private_after, peak_after) = memory();
    println!(
        "BENCH mode={mode} queued={handed} unique={} unique_states={distinct_states} io_ms={read_ms:.1} cpu_ms={work_ms:.1} \
         priv_before_mib={private_before:.1} priv_after_mib={private_after:.1} delta_priv_mib={:.1} \
         peak_ws_before_mib={peak_before:.1} peak_ws_after_mib={peak_after:.1} digest={}",
        by_key.len(),
        private_after - private_before,
        keys_digest.finalize().to_hex().get(..16).unwrap()
    );
    std::hint::black_box(&by_key);
}

#[test]
#[ignore = "times a private, populated pipeline cache named by PEGASUS_LIST_BENCH_DIR"]
fn shaders_made_once_per_container_equal_those_made_per_reference() {
    use std::time::Instant;
    let Some(dir) = bench_folder() else { return };
    let list = std::fs::read(dir.join(PSO_LIST_FILE)).unwrap();
    let records = all_records(&list).0;
    let store = std::fs::read(dir.join(SHADER_STORE_FILE)).unwrap();
    let mut first = None;
    // Shaders made once per container, or interned anew per reference.
    for shared in [false, true, true, false] {
        let began = Instant::now();
        let (mut containers, _) = Containers::load(&store);
        let mut references = 0;
        let mut made = blake3::Hasher::new();
        for record in &records {
            for (stage, short) in record.stage_refs() {
                let shader = if shared {
                    containers.shader(stage, short).unwrap()
                } else {
                    super::super::shader(stage, containers.by_short[&short].bytes)
                };
                made.update(shader.stage.as_bytes())
                    .update(shader.hash.as_bytes());
                references += 1;
            }
        }
        let made = made.finalize();
        assert_eq!(*first.get_or_insert(made), made);
        println!(
            "listed resolver cached={shared} records={} references={references} containers={} ms={:.2}",
            records.len(),
            containers.by_short.len(),
            began.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// An index read from a folder holding nothing.
#[test]
fn an_empty_folder_reads_as_an_empty_index() {
    let dir = std::env::temp_dir().join(format!("pegasus-empty-index-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let index = Index::read(&dir).unwrap();
    assert_eq!(
        (
            index.list.end,
            index.store.end,
            index.list.keys.len(),
            index.quads.len()
        ),
        (0, 0, 0, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
