use super::super::{
    PSO_LIST_FILE, PSO_LIST_MAGIC, QUAD_LIST_FILE, SHADER_STORE_FILE, SHADER_STORE_MAGIC, frames,
    startup,
};
use super::*;
use std::{fs, path::PathBuf};

/// Local maintainer workflow. Takes an authorized reference directory and
/// a NEW destination. Replays through Pending without building a host PSO.
/// Neither the learned pair nor the generated file belongs in source control.
#[test]
#[ignore = "requires an explicit local reference pair and an unused destination"]
fn export_local_recipes() {
    // This ignored test runs alone. Even the legacy key comparison below
    // can reach target_format and otherwise initialize a D3D12 device.
    assert!(
        crate::host::host_slot().set(None).is_ok(),
        "run export in a fresh process"
    );
    let dir = PathBuf::from(std::env::var_os("PEGASUS_RECIPE_INPUT").expect("reference folder"));
    let out = PathBuf::from(std::env::var_os("PEGASUS_RECIPE_OUTPUT").expect("new recipe file"));
    let stats = export(&dir, &out).unwrap();
    let loaded = Catalog::read(&out).unwrap();
    assert_eq!(loaded.stats(), stats);
    let (local, sources) = Catalog::from_created(&dir).unwrap();
    assert_eq!(codec::encode(&local), fs::read(&out).unwrap());

    let list = fs::read(dir.join(PSO_LIST_FILE)).unwrap();
    let original = startup::key_list(&list);
    assert_eq!(original.end, list.len() as u64);
    let mut remaining = original.keys;
    let mut mesh = 0;
    let mut compute = 0;
    let rows = loaded
        .records
        .iter()
        .map(|(r, _)| loaded.shaders[r.primary as usize].stage);
    for stage in rows {
        mesh += usize::from(stage == 7);
        compute += usize::from(stage == 5);
    }
    let report = loaded.replay(
        |hash| sources.get(hash),
        |pending| {
            assert!(
                remaining.remove(pending.run_key()),
                "unexpected or duplicate replay key"
            );
        },
    );
    assert!(remaining.is_empty());
    assert_eq!(
        report,
        Replay {
            submitted: stats.records,
            ..Default::default()
        }
    );
    let requests = super::super::lines::read_keys(&dir, QUAD_LIST_FILE).unwrap();
    assert!(loaded.quad_keys().is_subset(&requests));
    println!(
        "{stats:?}, {mesh} mesh, {compute} compute, {} unmatched quad keys, {} bytes, {report:?}",
        requests.len() - stats.quads,
        fs::metadata(&out).unwrap().len()
    );
}

// A synthetic header with a sentinel in the digest field. No shader code.
fn container(kind: u16) -> Vec<u8> {
    let mut bytes = vec![0; 72];
    bytes[..4].copy_from_slice(b"DXBC");
    bytes[4..20].copy_from_slice(b"DO-NOT-EXPORT-ME");
    bytes[20] = 1;
    bytes[24] = 72;
    bytes[28] = 1;
    bytes[32] = 36;
    bytes[36..40].copy_from_slice(b"DXIL");
    bytes[40] = 28;
    bytes[46..48].copy_from_slice(&kind.to_le_bytes());
    bytes[48] = 7;
    bytes[52..56].copy_from_slice(b"DXIL");
    bytes[68..72].copy_from_slice(b"XDAT");
    bytes
}

fn frames_of(magic: &[u8; 8], bodies: &[&[u8]]) -> Vec<u8> {
    let mut bytes = Vec::new();
    frames::put_frames(&mut bytes, 0, magic, bodies.iter().copied()).unwrap();
    bytes
}

fn row(ids: &[(u8, &[u8])], stream: Option<&[u8]>) -> Vec<u8> {
    let mut row = vec![ids.len() as u8];
    for &(stage, code) in ids {
        row.push(stage);
        row.extend(startup::short_value(&blake3::hash(code)).to_le_bytes());
    }
    row.push(u8::from(stream.is_some()));
    row.extend(stream.unwrap_or_default());
    row
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn graphics() -> Vec<u8> {
    let mut bytes = words(&[8, 332, 0, 0]);
    for _ in 0..8 {
        bytes.extend(words(&[0, 0, 2, 1, 1, 2, 1, 1, 4, 15]));
    }
    bytes.extend(words(&[0, 9, 4, u32::MAX]));
    bytes.extend(words(&[10, 44, 3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0]));
    bytes.extend(words(&[
        21, 60, 1, 1, 2, 0, 65535, 1, 1, 1, 8, 1, 1, 1, 8, 0, 0,
    ]));
    bytes.extend(words(&[17, 12, 1, 0, 0]));
    bytes.extend(words(&[12, 40, 1, 8]));
    bytes.extend(b"POSITION");
    bytes.extend(words(&[0, 6, 0, 0, 0, 0]));
    bytes.extend(words(&[14, 4, 3]));
    bytes.extend(words(&[15, 36, 28, 0, 0, 0, 0, 0, 0, 0, 1]));
    bytes.extend(words(&[16, 4, 40]));
    bytes
}

fn sample() -> (Vec<u8>, Vec<u8>) {
    let (vs, ps, cs) = (container(1), container(0), container(5));
    let graphics = row(&[(0, &vs), (1, &ps)], Some(&graphics()));
    let compute = row(&[(5, &cs)], None);
    (
        frames_of(SHADER_STORE_MAGIC, &[&cs, &ps, &vs]),
        frames_of(PSO_LIST_MAGIC, &[&graphics, &compute]),
    )
}

#[test]
fn output_is_independent_of_order_repetition_unused_entries_and_padding() {
    let (store, list) = sample();
    let (clean, _) = source::import(&store, &list, HashSet::new(), false).unwrap();
    let (vs, ps, cs) = (container(1), container(0), container(5));
    let mut padded = graphics();
    for index in [53, 54, 55, 336, 430, 431, 468, 488] {
        padded[index] = 0xab;
    }
    assert_eq!(state::rebuild(&padded).unwrap(), graphics());
    let graphics = row(&[(0, &vs), (1, &ps)], Some(&padded));
    let compute = row(&[(5, &cs)], None);
    let store = frames_of(SHADER_STORE_MAGIC, &[&vs, &ps, &vs, &cs, &container(13)]);
    let list = frames_of(PSO_LIST_MAGIC, &[&compute, &graphics, &graphics]);
    let requests = HashSet::from(["0".repeat(32)]);
    let (dirty, _) = source::import(&store, &list, requests, false).unwrap();
    let bytes = codec::encode(&dirty);
    assert_eq!(bytes, codec::encode(&clean));
    assert!(!bytes.windows(16).any(|w| w == b"DO-NOT-EXPORT-ME"));
    assert_eq!(
        dirty.stats(),
        Stats {
            records: 2,
            states: 1,
            shaders: 3,
            quads: 0
        }
    );
}

#[test]
fn exact_match_only_and_never_a_partial_pipeline() {
    let (store, list) = sample();
    let (catalog, mut sources) = source::import(&store, &list, HashSet::new(), true).unwrap();
    let loaded = codec::decode(&codec::encode(&catalog)).unwrap();
    let digest = *blake3::hash(&container(0)).as_bytes();
    let mut calls = 0;
    let report = loaded.replay(
        |id| {
            calls += 1;
            sources.get(id)
        },
        |_| {},
    );
    assert_eq!(calls, 3);
    assert_eq!(
        report,
        Replay {
            submitted: 2,
            ..Default::default()
        }
    );

    let mut changed = sources.remove(&digest).unwrap();
    let missing = loaded.replay(|id| sources.get(id), |_| {});
    assert_eq!(
        missing,
        Replay {
            submitted: 1,
            missing_shader: 1,
            ..Default::default()
        }
    );
    changed[4] ^= 1;
    sources.insert(digest, changed);
    let wrong = loaded.replay(|id| sources.get(id), |_| {});
    assert_eq!(
        wrong,
        Replay {
            submitted: 1,
            mismatched_shader: 1,
            ..Default::default()
        }
    );
}

#[test]
fn rejects_unrecognized_or_pointer_bearing_graphics_data() {
    let stream = graphics();
    for end in 0..stream.len() {
        assert!(state::rebuild(&stream[..end]).is_none());
    }
    for (offset, bad) in [
        (0, 0),                    // root signature
        (4, 336),                  // wrong blend length
        (52, 16),                  // invalid write mask
        (376, f32::NAN.to_bits()), // depth bias clamp
        (492, 7),                  // stream output
        (500, 33),                 // too many elements
        (504, 0xffff_ffff),        // invalid name length
        (508, 0),                  // unknown semantic
        (524, 32),                 // input slot out of bounds
        (592, 9),                  // too many render targets
    ] {
        let mut invalid = stream.clone();
        invalid[offset..offset + 4].copy_from_slice(&bad.to_le_bytes());
        assert!(state::rebuild(&invalid).is_none(), "offset {offset}");
    }
    let mut extra = stream;
    extra.extend(words(&[19, 8, 0, 0]));
    assert!(state::rebuild(&extra).is_none());
}

#[test]
fn strict_legacy_reader_does_not_accept_partial_or_ambiguous_input() {
    let (store, list) = sample();
    let bad = |store: &[u8], list: &[u8]| {
        assert!(source::import(store, list, HashSet::new(), false).is_err());
    };
    bad(&store[1..], &list);
    bad(&store[..store.len() - 1], &list);
    bad(&store, &list[..list.len() - 1]);
    bad(&store, PSO_LIST_MAGIC);
    bad(&frames_of(SHADER_STORE_MAGIC, &[&container(5)]), &list);
    let cs = container(5);
    let mut trailing = row(&[(5, &cs)], None);
    trailing.push(0);
    let mut flag = row(&[(5, &cs)], None);
    *flag.last_mut().unwrap() = 2;
    for data in [
        trailing,
        flag,
        row(&[(0, &cs)], Some(&graphics())),
        row(&[(5, &cs)], Some(&graphics())),
        row(&[(5, &cs), (5, &cs)], None),
        row(&[(0, &container(1))], None),
        row(&[(1, &container(0))], Some(&graphics())),
    ] {
        bad(&store, &frames_of(PSO_LIST_MAGIC, &[&data]));
    }
    let mut padded = cs;
    padded.push(0);
    bad(&frames_of(SHADER_STORE_MAGIC, &[&padded]), &list);
}

fn seal(contents: &mut Vec<u8>) {
    contents.extend(blake3::hash(contents).as_bytes());
}

#[test]
fn strict_v1_reader_checks_contents_even_with_recomputed_checksum() {
    let (store, list) = sample();
    let (catalog, _) = source::import(&store, &list, HashSet::new(), false).unwrap();
    let bytes = codec::encode(&catalog);
    for end in 0..bytes.len() {
        assert!(codec::decode(&bytes[..end]).is_err());
    }
    let contents = &bytes[..bytes.len() - 32];
    let state = 52 + 3 * 33 + 4;
    let first = contents.len() - 26;
    for (offset, value) in [
        (7, b'2'),
        (8, bytes[8] ^ 1),
        (40, 0),
        (43, 255),
        (52, 8),
        (state + 53, 7),
        (state + 508, 0),
        (first, 250),
        (first + 12, 2),
    ] {
        let mut bad = contents.to_vec();
        bad[offset] = value;
        seal(&mut bad);
        assert!(codec::decode(&bad).is_err(), "offset {offset}");
    }
    let mut bad = contents.to_vec();
    bad.copy_within(53..61, 86);
    seal(&mut bad);
    assert!(codec::decode(&bad).is_err(), "short ID collision");
    let mut extra = contents.to_vec();
    extra.push(0);
    seal(&mut extra);
    assert!(codec::decode(&extra).is_err());
}

#[test]
fn round_trip_only_matched_quad_keys_and_never_overwrite() {
    let (store, list) = sample();
    let first = frames::frames(&list, PSO_LIST_MAGIC)
        .unwrap()
        .next()
        .unwrap()
        .0;
    let base = startup::key_list(&frames_of(PSO_LIST_MAGIC, &[first]))
        .keys
        .into_iter()
        .next()
        .unwrap();
    let stamp = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("recipes-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("recipes.bin");
    fs::write(dir.join(SHADER_STORE_FILE), &store).unwrap();
    fs::write(dir.join(PSO_LIST_FILE), &list).unwrap();
    fs::write(
        dir.join(QUAD_LIST_FILE),
        format!("{base}\n{}\n", "0".repeat(32)),
    )
    .unwrap();
    let stats = export(&dir, &path).unwrap();
    assert_eq!(stats.quads, 1);
    let loaded = Catalog::read(&path).unwrap();
    assert_eq!(loaded.quad_keys(), &HashSet::from([base]));
    assert_eq!(
        export(&dir, &path).unwrap_err().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(dir.join(PSO_LIST_FILE)).unwrap(), list);
    assert_eq!(fs::read(dir.join(SHADER_STORE_FILE)).unwrap(), store);
    fs::write(dir.join(QUAD_LIST_FILE), b"bad request\n").unwrap();
    assert!(Catalog::from_created(&dir).is_err());
    for name in [
        SHADER_STORE_FILE,
        PSO_LIST_FILE,
        QUAD_LIST_FILE,
        "recipes.bin",
    ] {
        fs::remove_file(dir.join(name)).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}

#[test]
fn adapter_dependent_targets_keep_original_formats_and_cannot_set_quad_bits() {
    let vs = container(1);
    let store = frames_of(SHADER_STORE_MAGIC, &[&vs]);
    for format in [86u32, 115, 67] {
        let mut stream = graphics();
        stream[560..564].copy_from_slice(&format.to_le_bytes());
        let list = frames_of(PSO_LIST_MAGIC, &[&row(&[(0, &vs)], Some(&stream))]);
        let (catalog, _) = source::import(&store, &list, HashSet::new(), false).unwrap();
        let mut bytes = codec::encode(&catalog);
        let read = codec::decode(&bytes).unwrap();
        let target = &read.states[0];
        assert_eq!(target.state.targets.RTFormats[0].0 as u32, format);
        assert!(target.adapter_sensitive());
        assert!(read.quad_key(read.records[0].0).is_none());

        bytes.truncate(bytes.len() - 32);
        *bytes.last_mut().unwrap() = 1;
        seal(&mut bytes);
        assert!(codec::decode(&bytes).is_err());
    }
}
