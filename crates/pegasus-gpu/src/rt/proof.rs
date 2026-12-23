//! Proof on the card that the layer's compute passes in [`super::compute`] give the results
//! they gave before they were rewritten.
//!
//! A case is a set of input buffers, output buffers with their starting contents, and the
//! dispatches the Rust side would record (root constants, root view offsets, thread groups),
//! generated from a fixed seed. Each pass runs its cases through the production `make_pass` and
//! root layout, and every byte of every output buffer, including the untouched tail past what a
//! pass should write, goes into one digest per pass. Two checks use that:
//!
//! - the digests recorded in [`SMALL_DIGESTS`] and [`LARGEST_DIGESTS`], always;
//! - with `PEGASUS_RT_REFERENCE_DIR` naming a folder that holds the earlier sources (one
//!   `<pass>.hlsl` each, as they were at commit 9ee1fd8; they are not kept in the repository),
//!   each case also runs on the earlier source and the two outputs are compared byte for byte.
//!
//! The card tests are ignored by default like the crate's other hardware tests:
//! `cargo test -p pegasus-gpu -- --ignored rt::proof`.

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use super::compute::{
    self, COPY_LAYOUT, ComputePass, DECODE_LAYOUT, INSTANCES_LAYOUT, Layout, MOST_GROUPS,
    TRIANGLES_LAYOUT, decoded_indices,
};

/// The variable naming the folder of earlier sources for the side-by-side comparison.
const REFERENCE_DIR: &str = "PEGASUS_RT_REFERENCE_DIR";

/// Byte length and FNV-1a of each earlier source, so a folder holding anything else is refused.
const EARLIER_SOURCES: [(&str, usize, u64); 5] = [
    ("decode", 1287, 0xd015_5e28_b1f1_1c04),
    ("positions", 694, 0x5cc4_2004_c17c_e0e4),
    ("instances", 1719, 0x3a11_257a_4236_f6c5),
    ("triangles", 4481, 0x43d8_1360_9043_69bd),
    ("copy", 315, 0x0003_ee76_6226_2379),
];

/// Digest of every output byte of every case of [`passes_keep_their_results_on_the_card`], per
/// pass. Recorded from the earlier sources (commit 9ee1fd8) on the card of the machine the
/// rewrite was made on. Float results may differ between vendors' cards: on another vendor's
/// card these need not hold, and the side-by-side mode (`PEGASUS_RT_REFERENCE_DIR`) is the check
/// to use.
const SMALL_DIGESTS: [(&str, u64); 5] = [
    ("decode", 0x6fbc_ef9d_0203_f37a),
    ("positions", 0x31b5_74b7_8241_895f),
    ("instances", 0xdf8b_0c99_15c6_bc14),
    ("triangles", 0x626e_8a81_d399_63e9),
    ("copy", 0xd826_0eec_5575_6853),
];

/// As [`SMALL_DIGESTS`], for [`passes_keep_their_results_at_the_largest_dispatches`], recorded
/// the same way.
const LARGEST_DIGESTS: [(&str, u64); 5] = [
    ("decode", 0x4074_32d2_3efe_2bfd),
    ("positions", 0x245a_f68b_afa7_343c),
    ("instances", 0x082e_b22f_ced7_71c0),
    ("triangles", 0x4b63_adfb_6137_94f9),
    ("copy", 0xa52e_ffd8_e0c0_e282),
];

/// FNV-1a over `bytes`, continuing from `seed`.
fn fold_bytes(seed: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(seed, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// FNV-1a of a whole text.
fn fingerprint(text: &str) -> u64 {
    fold_bytes(0xcbf2_9ce4_8422_2325, text.as_bytes())
}

/// The earlier source of pass `name` from the folder `PEGASUS_RT_REFERENCE_DIR` names; `None`
/// when the variable is not set. Panics when the file is missing or is not that source.
fn earlier_source(name: &str) -> Option<String> {
    let folder = std::env::var_os(REFERENCE_DIR)?;
    let path = std::path::Path::new(&folder).join(format!("{name}.hlsl"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{name}: no earlier source at {}: {e}", path.display()));
    let (_, len, hash) = EARLIER_SOURCES
        .into_iter()
        .find(|(pass, _, _)| *pass == name)
        .expect("a known pass");
    let shown = path.display();
    assert_eq!(
        (text.len(), fingerprint(&text)),
        (len, hash),
        "{name}: {shown} is not the source at 9ee1fd8"
    );
    Some(text)
}

// ---- generated inputs ----

/// A seeded generator (splitmix64), so every run of the proof feeds the same bytes.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn word(&mut self) -> u32 {
        (self.roll() >> 32) as u32
    }

    /// A value in `0..n` (0 when `n` is 0).
    fn under(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            (self.roll() % u64::from(n)) as u32
        }
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.under(from.len() as u32) as usize]
    }

    /// Float bits: zeros, infinities, NaNs, denormals and extremes, wholly random patterns,
    /// and ordinary values.
    fn float(&mut self) -> u32 {
        const ODD: [u32; 14] = [
            0x0000_0000,
            0x8000_0000,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_0000,
            0xFFC0_0000,
            0x7F80_0001,
            0x0000_0001,
            0x807F_FFFF,
            0x0080_0000,
            0x7F7F_FFFF,
            0xFF7F_FFFF,
            0x3F80_0000,
            0xBF80_0000,
        ];
        match self.under(8) {
            0 => self.pick(&ODD),
            1 => self.word(),
            _ => ((self.under(2_000_001) as f32 - 1_000_000.0) / 997.0).to_bits(),
        }
    }

    /// A 16-bit pattern that is often a half-float special or a SNORM/UNORM edge.
    fn half(&mut self) -> u16 {
        const ODD: [u16; 16] = [
            0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFE00, 0x0001, 0x03FF, 0x8001, 0x7BFF,
            0x3C00, 0xBC00, 0x7FFF, 0xFFFF, 0x8002,
        ];
        if self.under(4) == 0 {
            self.pick(&ODD)
        } else {
            self.word() as u16
        }
    }

    /// A byte that is often a SNORM/UNORM edge.
    fn byte(&mut self) -> u8 {
        const ODD: [u8; 6] = [0x00, 0x80, 0x81, 0x7F, 0xFF, 0x01];
        if self.under(4) == 0 {
            self.pick(&ODD)
        } else {
            self.word() as u8
        }
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len + 8);
        while out.len() < len {
            out.extend_from_slice(&self.roll().to_le_bytes());
        }
        out.truncate(len);
        out
    }
}

fn put(buffer: &mut [u8], at: usize, value: u32) {
    buffer[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// What an output buffer holds before a pass runs, so bytes a pass must leave alone are checked.
const UNTOUCHED: u8 = 0xA5;

/// Room past each output's end that no pass should write.
const TAIL: usize = 256;

fn untouched(len: usize) -> Vec<u8> {
    vec![UNTOUCHED; len + TAIL]
}

// ---- cases ----

/// One dispatch as the Rust side records it: root constants, each root SRV's byte offset into
/// its buffer (missing offsets are 0), thread groups in x.
struct Dispatch {
    root_words: Vec<u32>,
    views: Vec<u64>,
    groups: u32,
}

/// Buffers and dispatches for one run of a pass.
struct Case {
    case_name: String,
    /// Root SRVs t0, t1, ... in register order.
    inputs: Vec<Vec<u8>>,
    /// Root UAVs u0, u1, ... in register order, with their starting contents.
    outputs: Vec<Vec<u8>>,
    dispatches: Vec<Dispatch>,
    /// Whether the earlier source changes some output byte here (a check on the case itself).
    writes: bool,
}

/// A packed index stream (format 53) and the decode dispatch over it.
fn decode_case(
    dice: &mut Dice,
    triangles: u32,
    words: u32,
    blocks: u32,
    swap: u32,
    bias: u32,
) -> Case {
    let first = 12 + 16 * blocks as usize;
    // A block's first index reaches 2^17 - 1 and a corner adds 127; a triangle may name any of
    // 2048 block records; u16 reads take whole dwords.
    let indices_end = bias as usize + first + 4 * words as usize + 2 * ((1 << 17) + 128) + 8;
    let records_end = bias as usize + 12 + 16 * 2048 + 8;
    let mut stream = dice.bytes(indices_end.max(records_end));
    let b = bias as usize;
    put(&mut stream, b, blocks | (dice.word() << 17));
    put(&mut stream, b + 4, words);
    for t in 0..words as usize {
        let block = if dice.under(16) == 0 {
            dice.under(2048)
        } else {
            dice.under(blocks.max(1))
        };
        let corners = dice.word() & 0x1F_FFFF;
        put(&mut stream, b + first + 4 * t, corners | (block << 21));
    }
    let out = decoded_indices(triangles) as usize;
    Case {
        case_name: format!(
            "decode triangles={triangles} words={words} blocks={blocks} swap={swap} bias={bias}"
        ),
        inputs: vec![stream],
        outputs: vec![untouched(out)],
        dispatches: vec![Dispatch {
            root_words: vec![triangles, swap, bias, 0],
            views: vec![],
            groups: triangles.div_ceil(2).div_ceil(64).max(1),
        }],
        writes: triangles > 0,
    }
}

fn decode_cases(dice: &mut Dice) -> Vec<Case> {
    let shapes = [
        (0, 0, 1),
        (0, 5, 1),
        (1, 1, 1),
        (2, 2, 3),
        (3, 3, 1),
        (63, 63, 7),
        (64, 64, 7),
        (65, 65, 0),
        (127, 127, 300),
        (128, 128, 300),
        (129, 129, 2048),
        (1000, 1000, 2047),
        (1001, 1001, 70_000),
        (100, 37, 5),
        (101, 0, 5),
        (50, 80, 5),
        (4097, 4097, 64),
    ];
    let mut cases = Vec::new();
    for (n, &(triangles, words, blocks)) in shapes.iter().enumerate() {
        for swap in [0, 1] {
            let bias = 4 * ((n as u32 + swap) % 4);
            cases.push(decode_case(dice, triangles, words, blocks, swap, bias));
        }
    }
    cases
}

/// Quantised positions (format 16) behind their 32-byte header, and the positions dispatch.
fn positions_case(dice: &mut Dice, vertices: u32, stride: u32, mode: u32, bias: u32) -> Case {
    let b = bias as usize;
    let len = b + 32 + stride as usize * vertices as usize + 8;
    let mut stream = dice.bytes(len);
    for k in [0, 4, 8, 16, 20, 24] {
        let bits = dice.float();
        put(&mut stream, b + k, bits);
    }
    put(&mut stream, b + 12, mode);
    let out = (vertices as usize * 12).next_multiple_of(256);
    Case {
        case_name: format!(
            "positions vertices={vertices} stride={stride} mode={mode:#x} bias={bias}"
        ),
        inputs: vec![stream],
        outputs: vec![untouched(out)],
        dispatches: vec![Dispatch {
            root_words: vec![vertices, stride, bias, 0],
            views: vec![],
            groups: vertices.div_ceil(64).max(1),
        }],
        writes: vertices > 0,
    }
}

fn positions_cases(dice: &mut Dice) -> Vec<Case> {
    let counts = [0, 1, 2, 63, 64, 65, 1000, 4097];
    let strides = [8, 12, 16, 20, 64];
    let modes = [0, 1, 2, u32::MAX, 3];
    let mut cases = Vec::new();
    for (n, &vertices) in counts.iter().enumerate() {
        for (k, &stride) in strides.iter().enumerate() {
            let mode = modes[(n + k) % modes.len()];
            let bias = 4 * ((n * 5 + k) % 4) as u32;
            cases.push(positions_case(dice, vertices, stride, mode, bias));
        }
    }
    cases
}

/// A table of (title, host) bottom-level pairs sorted by title address as the shader compares
/// them (high dword first), with repeated keys and keys sharing a high dword.
fn bottom_table(dice: &mut Dice, entries: u32) -> Vec<[u32; 4]> {
    let highs = [0, 1, 0x7FFF, 0xFFFF_FFFF, dice.word()];
    let mut rows: Vec<[u32; 4]> = Vec::with_capacity(entries as usize);
    while rows.len() < entries as usize {
        if let (Some(&last), true) = (rows.last(), dice.under(8) == 0) {
            rows.push([last[0], last[1], dice.word(), dice.word()]);
            continue;
        }
        let high = dice.pick(&highs);
        let low = match dice.under(4) {
            0 => dice.under(4),
            1 => u32::MAX - dice.under(4),
            _ => dice.word(),
        };
        if low == 0 && high == 0 {
            continue;
        }
        rows.push([low, high, dice.word(), dice.word()]);
    }
    rows.sort_by_key(|row| (row[1], row[0]));
    rows
}

/// Title instance descriptions naming bottom levels in, near and out of `table`, and the
/// instance dispatch over them.
fn instances_case(dice: &mut Dice, count: u32, entries: u32, bias: u32) -> Case {
    let table = bottom_table(dice, entries);
    let b = bias as usize;
    let mut source = dice.bytes(b + 64 * count as usize + 16);
    for i in 0..count as usize {
        let named = |dice: &mut Dice| match table.len() {
            0 => [dice.word(), dice.word()],
            n => {
                let row = table[dice.under(n as u32) as usize];
                [row[0], row[1]]
            }
        };
        let [low, high] = match dice.under(9) {
            0 => [0, 0],
            1 | 2 => named(dice),
            near @ (3 | 4) => {
                // One dword of a known address off by one.
                let [l, h] = named(dice);
                let nudge = dice.pick(&[1, u32::MAX]);
                if near == 3 {
                    [l.wrapping_add(nudge), h]
                } else {
                    [l, h.wrapping_add(nudge)]
                }
            }
            5 => [dice.word(), 0],
            6 => [0, dice.word()],
            7 => dice.pick(&[[1, 0], [u32::MAX, u32::MAX]]),
            _ => [dice.word(), dice.word()],
        };
        let at = b + 64 * i;
        put(&mut source, at + 56, low);
        put(&mut source, at + 60, high);
        if dice.under(2) == 0 {
            // The title's flag bits above D3D12's four.
            source[at + 55] |= 0xC0;
        }
    }
    let table_bytes: Vec<u8> = table
        .iter()
        .flat_map(|row| row.iter().flat_map(|w| w.to_le_bytes()))
        .chain([0u8; 16])
        .collect();
    let copies: Vec<u8> = (0..entries + 4)
        .flat_map(|_| {
            let offset = if dice.under(4) == 0 {
                u32::MAX
            } else {
                dice.under(1 << 28)
            };
            offset.to_le_bytes()
        })
        .collect();
    let mut misses = untouched(4);
    put(&mut misses, 0, dice.under(100));
    Case {
        case_name: format!("instances count={count} entries={entries} bias={bias}"),
        inputs: vec![source, table_bytes, copies],
        outputs: vec![
            untouched(64 * count as usize),
            misses,
            untouched(4 * count as usize),
        ],
        dispatches: vec![Dispatch {
            root_words: vec![count, entries, bias, 0],
            views: vec![],
            groups: count.div_ceil(64),
        }],
        writes: count > 0,
    }
}

fn instances_cases(dice: &mut Dice) -> Vec<Case> {
    let mut cases = Vec::new();
    for (n, &entries) in [0, 1, 2, 17, 1000].iter().enumerate() {
        for (k, &count) in [0, 1, 63, 64, 65, 1000].iter().enumerate() {
            let bias = 4 * ((n + k) % 4) as u32;
            cases.push(instances_case(dice, count, entries, bias));
        }
    }
    cases
}

/// The bytes a vertex of DXGI `format` takes and the alignment of its components, for the
/// formats the triangles pass reads (others decode as zero and are given 4 and 4).
fn vertex_shape(format: u32) -> (u32, u32) {
    match format {
        6 => (12, 4),
        10 | 13 | 11 => (8, 2),
        34 | 37 | 35 => (4, 2),
        24 => (4, 4),
        28 | 31 => (4, 1),
        49 | 51 => (2, 1),
        _ => (4, 4),
    }
}

const VERTEX_FORMATS: [u32; 14] = [6, 10, 34, 13, 37, 11, 35, 24, 28, 31, 49, 51, 0, 99];

/// One geometry of a bottom level as the triangles pass is given it.
struct Shape {
    tri_count: u32,
    dxgi_format: u32,
    vertex_stride: u32,
    vertex_count: u32,
    index_width: u32,
    transform: Option<[u32; 12]>,
    /// Groups to dispatch in place of the production count, to make threads loop.
    groups: Option<u32>,
}

/// Transforms: identity, a plain one, all zero, a mirror, one with infinities and NaNs, and
/// random bits.
fn transform(dice: &mut Dice) -> [u32; 12] {
    let f = |v: f32| v.to_bits();
    match dice.under(6) {
        0 => [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].map(f),
        1 => [
            0.5, -1.25, 3.0, 10.0, 2.0, 0.75, -0.125, -7.5, 0.0, 4.0, 1.5, 0.25,
        ]
        .map(f),
        2 => [0; 12],
        3 => [-1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0].map(f),
        4 => {
            let mut m = [
                1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ]
            .map(f);
            m[1] = 0x7F80_0000;
            m[6] = 0x7FC0_0000;
            m[11] = 0xFF80_0000;
            m
        }
        _ => std::array::from_fn(|_| dice.float()),
    }
}

/// A bottom level of `geometries`: vertex, index and transform data for each, one dispatch per
/// geometry writing into one copy of positions.
fn triangles_case(dice: &mut Dice, label: String, geometries: &[Shape]) -> Case {
    let (mut vb, mut ib, mut tf) = (Vec::new(), Vec::new(), Vec::new());
    let mut dispatches = Vec::new();
    let mut next_first = 0u32;
    let count = geometries.len() as u32;
    for (number, g) in geometries.iter().enumerate() {
        let (_, unit) = vertex_shape(g.dxgi_format);
        // Biases as `addr & 15` of an address aligned to the component, or to the index width.
        let vertex_skew = unit * dice.under(16 / unit);
        let index_skew = match g.index_width {
            2 => 2 * dice.under(8),
            4 => 4 * dice.under(4),
            _ => 0,
        };
        let rows_skew = 4 * dice.under(4);

        let vertex_at = vb.len();
        let vertex_len =
            vertex_skew as usize + g.vertex_stride as usize * g.vertex_count as usize + 16;
        for _ in 0..vertex_len.div_ceil(4) {
            let word = match g.dxgi_format {
                6 => dice.float(),
                10 | 34 | 13 | 37 | 11 | 35 => {
                    u32::from(dice.half()) | u32::from(dice.half()) << 16
                }
                _ => u32::from_le_bytes([dice.byte(), dice.byte(), dice.byte(), dice.byte()]),
            };
            vb.extend_from_slice(&word.to_le_bytes());
        }
        vb.resize(vb.len().next_multiple_of(256), 0);

        let index_at = ib.len();
        let corners = 3 * g.tri_count as usize;
        ib.extend(dice.bytes(index_skew as usize));
        for _ in 0..corners {
            let index = match dice.under(10) {
                0 => g.vertex_count + dice.under(5),
                1 => dice.word(),
                _ => dice.under(g.vertex_count),
            };
            match g.index_width {
                2 => ib.extend_from_slice(&(index as u16).to_le_bytes()),
                4 => ib.extend_from_slice(&index.to_le_bytes()),
                _ => {}
            }
        }
        ib.extend(dice.bytes(16));
        ib.resize(ib.len().next_multiple_of(256), 0);

        let transform_at = tf.len();
        tf.extend(dice.bytes(rows_skew as usize));
        let rows = g
            .transform
            .unwrap_or_else(|| std::array::from_fn(|_| dice.word()));
        tf.extend(rows.iter().flat_map(|w| w.to_le_bytes()));
        tf.resize(tf.len().next_multiple_of(256), 0);

        let groups = g
            .groups
            .unwrap_or_else(|| MOST_GROUPS.min(g.tri_count.div_ceil(64).max(1)));
        dispatches.push(Dispatch {
            root_words: vec![
                g.tri_count,
                next_first,
                number as u32,
                count,
                g.dxgi_format,
                g.vertex_stride,
                g.vertex_count,
                vertex_skew,
                g.index_width,
                index_skew,
                u32::from(g.transform.is_some()),
                rows_skew,
                64 * groups,
                0,
                0,
                0,
            ],
            views: vec![vertex_at as u64, index_at as u64, transform_at as u64],
            groups,
        });
        next_first += g.tri_count;
    }
    let out = 4 * (count as usize + 2) + 36 * next_first as usize;
    Case {
        case_name: label,
        inputs: vec![vb, ib, tf],
        outputs: vec![untouched(out)],
        dispatches,
        writes: !geometries.is_empty(),
    }
}

fn plain_geometry(dice: &mut Dice, format: u32, index_size: u32, triangles: u32) -> Shape {
    let (size, unit) = vertex_shape(format);
    let vertices = if index_size == 0 {
        3 * triangles + dice.under(3)
    } else {
        1 + dice.under(40)
    };
    Shape {
        tri_count: triangles,
        dxgi_format: format,
        vertex_stride: size + unit * dice.pick(&[0, 0, 1, 3, 8]),
        vertex_count: vertices,
        index_width: index_size,
        transform: None,
        groups: None,
    }
}

fn triangles_cases(dice: &mut Dice) -> Vec<Case> {
    let mut cases = Vec::new();
    let sizes = [1, 5, 64, 65, 200];
    for (n, &format) in VERTEX_FORMATS.iter().enumerate() {
        for (k, index_size) in [0, 2, 4].into_iter().enumerate() {
            for with_transform in [false, true] {
                let triangles = sizes[(n + k + usize::from(with_transform)) % sizes.len()];
                let mut g = plain_geometry(dice, format, index_size, triangles);
                if with_transform {
                    g.transform = Some(transform(dice));
                }
                let label = format!(
                    "triangles format={format} index={index_size} triangles={triangles} \
                     transform={with_transform}"
                );
                cases.push(triangles_case(dice, label, &[g]));
            }
        }
    }
    // Nothing to write but the header, alone and inside a bottom level.
    let empty = |dice: &mut Dice| {
        let mut g = plain_geometry(dice, 6, 0, 0);
        g.vertex_count = 0;
        g
    };
    let alone = empty(dice);
    cases.push(triangles_case(
        dice,
        "triangles empty geometry".into(),
        &[alone],
    ));
    let mixed = [
        plain_geometry(dice, 10, 2, 7),
        empty(dice),
        plain_geometry(dice, 28, 4, 30),
        plain_geometry(dice, 6, 0, 4),
    ];
    cases.push(triangles_case(
        dice,
        "triangles four geometries, one empty".into(),
        &mixed,
    ));
    let mut moved = [
        plain_geometry(dice, 13, 2, 50),
        plain_geometry(dice, 51, 0, 9),
        plain_geometry(dice, 24, 4, 70),
    ];
    for g in &mut moved {
        g.transform = Some(transform(dice));
    }
    cases.push(triangles_case(
        dice,
        "triangles three transformed geometries".into(),
        &moved,
    ));
    // Fewer threads than triangles, so each thread loops.
    for (format, index_size, groups) in [(6, 2, 1), (11, 4, 2), (31, 0, 3), (34, 2, 1)] {
        for with_transform in [false, true] {
            let mut g = plain_geometry(dice, format, index_size, 1000);
            g.groups = Some(groups);
            if with_transform {
                g.transform = Some(transform(dice));
            }
            let label = format!(
                "triangles looping format={format} index={index_size} groups={groups} \
                 transform={with_transform}"
            );
            cases.push(triangles_case(dice, label, &[g]));
        }
    }
    cases
}

/// A pool of random bytes and the copy of `quads` 16-byte units from `source` to `dest` in it.
fn copy_case(dice: &mut Dice, quads: u32, source: u32, dest: u32, groups: Option<u32>) -> Case {
    let end = source.max(dest) as usize + 16 * quads as usize + TAIL;
    let groups = groups.unwrap_or_else(|| MOST_GROUPS.min(quads.div_ceil(64).max(1)));
    Case {
        case_name: format!("copy quads={quads} source={source} dest={dest} groups={groups}"),
        inputs: vec![],
        outputs: vec![dice.bytes(end)],
        dispatches: vec![Dispatch {
            root_words: vec![source, dest, quads, 64 * groups],
            views: vec![],
            groups,
        }],
        writes: quads > 0,
    }
}

fn copy_cases(dice: &mut Dice) -> Vec<Case> {
    let mut cases = Vec::new();
    for (n, quads) in [0u32, 1, 2, 63, 64, 65, 1000, 4097].into_iter().enumerate() {
        let gap = 16 * (n as u32 % 3);
        let (source, dest) = if n % 2 == 0 {
            (0, 16 * quads + gap)
        } else {
            (16 * quads + gap + 256, 256)
        };
        cases.push(copy_case(dice, quads, source, dest, None));
    }
    for groups in [1, 3] {
        cases.push(copy_case(dice, 1000, 512, 16 * 1000 + 1024, Some(groups)));
    }
    cases
}

/// The largest dispatch each pass is given: the uncapped passes at 65535 groups, and the
/// looping passes past 65535 groups' worth of threads.
fn largest_cases(dice: &mut Dice, pass: &str) -> Vec<Case> {
    let full = MOST_GROUPS;
    match pass {
        "decode" => vec![decode_case(dice, 128 * full, 128 * full, 2048, 1, 4)],
        "positions" => vec![positions_case(dice, 64 * full, 8, 1, 8)],
        "instances" => vec![instances_case(dice, 64 * full, 1000, 12)],
        "triangles" => {
            let mut g = plain_geometry(dice, 10, 2, 64 * full + 777);
            g.vertex_count = 5000;
            let mut moved = plain_geometry(dice, 28, 4, 64 * full + 333);
            moved.vertex_count = 5000;
            moved.transform = Some(transform(dice));
            vec![
                triangles_case(dice, "triangles largest".into(), &[g]),
                triangles_case(dice, "triangles largest transformed".into(), &[moved]),
            ]
        }
        _ => vec![copy_case(
            dice,
            64 * full + 1000,
            0,
            16 * (64 * full + 1000) + 256,
            None,
        )],
    }
}

// ---- the card ----

/// The fence value before anything was submitted.
const NOTHING_SUBMITTED: u64 = 0;

/// The device, one direct queue and one list the proof records on, and the fence it waits on.
struct Card {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    submitted: u64,
}

impl Card {
    fn open() -> Self {
        let mut made: Option<ID3D12Device> = None;
        // SAFETY: a device on the default adapter, written into a local of ours.
        let created = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut made) };
        let device = created
            .ok()
            .and(made)
            .expect("a D3D12 device at feature level 12_0 on the default adapter");
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: a queue, an allocator, a list and a fence made on a live device.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: direct,
                    ..Default::default()
                })
                .expect("a direct queue");
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(direct)
                .expect("a command allocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, direct, &allocator, None)
                .expect("a command list");
            // Each run resets it, which a list only allows once closed.
            list.Close().expect("the new list closes");
            let fence = device
                .CreateFence::<ID3D12Fence>(NOTHING_SUBMITTED, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            Card {
                device,
                queue,
                allocator,
                list,
                fence,
                submitted: NOTHING_SUBMITTED,
            }
        }
    }

    /// A committed buffer of at least `len` bytes on `heap`; card buffers allow UAV access.
    fn buffer(
        &self,
        heap: D3D12_HEAP_TYPE,
        len: usize,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let on_card = heap == D3D12_HEAP_TYPE_DEFAULT;
        let access = [
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ][usize::from(on_card)];
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len.max(256).next_multiple_of(256) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: access,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: the descriptions and the out slot are locals that outlive the call.
        let created = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut made,
            )
        };
        created.ok().and(made).expect("a committed buffer")
    }

    /// A card buffer holding `data`, filled on the list from an upload buffer that is returned
    /// to be kept alive until the list has run.
    fn filled(&self, data: &[u8]) -> (ID3D12Resource, ID3D12Resource) {
        // Every buffer of a case has bytes, so the copy below always moves the buffer out of
        // its common state into the copy destination state the caller's barrier starts from.
        assert!(!data.is_empty(), "an empty buffer in a case");
        let upload = D3D12_RESOURCE_STATE_GENERIC_READ;
        let staging = self.buffer(D3D12_HEAP_TYPE_UPLOAD, data.len(), upload);
        let target = self.buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            data.len(),
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: the upload buffer is at least `data.len()` bytes and mapped for the copy.
        unsafe {
            let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
            staging
                .Map(0, None, Some(&mut mapped))
                .expect("the upload buffer maps");
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
            staging.Unmap(0, None);
            self.list
                .CopyBufferRegion(&target, 0, &staging, 0, data.len() as u64);
        }
        (target, staging)
    }

    /// Runs what was recorded and waits for it; panics when the device was lost.
    fn finish(&mut self) {
        self.submitted += 1;
        let ticket = self.submitted;
        // SAFETY: a closed list on its own queue, and a fence wait on an event of ours.
        unsafe {
            self.list.Close().expect("the list closes");
            let recorded: ID3D12CommandList = self.list.cast().expect("a command list");
            self.queue.ExecuteCommandLists(&[Some(recorded)]);
            self.queue
                .Signal(&self.fence, ticket)
                .expect("the queue signals");
            let wake = CreateEventW(None, false, false, None).expect("an event to wait on");
            self.fence
                .SetEventOnCompletion(ticket, wake)
                .expect("the fence wakes the event");
            WaitForSingleObject(wake, INFINITE);
            let _ = CloseHandle(wake);
            if let Err(lost) = self.device.GetDeviceRemovedReason() {
                panic!("the device was lost running a case: {lost}");
            }
        }
    }

    /// Runs `case` through `pass` with root parameters as `layout` orders them (constants, the
    /// SRVs, the UAVs); the bytes of every output after the run.
    fn run(&mut self, pass: &ComputePass, layout: Layout, case: &Case) -> Vec<Vec<u8>> {
        let (words, srvs, uavs) = layout;
        assert_eq!(
            (case.inputs.len(), case.outputs.len()),
            (srvs as usize, uavs as usize)
        );
        let (signature, pipeline) = pass.parts();
        // SAFETY: every buffer the list names is held below until `finish` has waited for it.
        unsafe {
            self.allocator.Reset().expect("the allocator resets");
            self.list
                .Reset(&self.allocator, None)
                .expect("the list resets");
            let read: Vec<_> = case.inputs.iter().map(|data| self.filled(data)).collect();
            let written: Vec<_> = case.outputs.iter().map(|data| self.filled(data)).collect();
            let after_copy = D3D12_RESOURCE_STATE_COPY_DEST;
            let to_read = read.iter().map(|(card, _)| {
                crate::host::transition(
                    card,
                    after_copy,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            });
            let to_write = written.iter().map(|(card, _)| {
                crate::host::transition(card, after_copy, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            });
            let to_shader: Vec<_> = to_read.chain(to_write).collect();
            self.list.ResourceBarrier(&to_shader);
            self.list.SetComputeRootSignature(signature);
            self.list.SetPipelineState(pipeline);
            let first_uav = 1 + srvs;
            for dispatch in &case.dispatches {
                assert_eq!(dispatch.root_words.len(), words as usize);
                let root_words = dispatch.root_words.as_ptr().cast();
                self.list
                    .SetComputeRoot32BitConstants(0, words, root_words, 0);
                for (slot, (card, _)) in read.iter().enumerate() {
                    let offset = dispatch.views.get(slot).copied().unwrap_or(0);
                    let view = card.GetGPUVirtualAddress() + offset;
                    self.list
                        .SetComputeRootShaderResourceView(1 + slot as u32, view);
                }
                for (slot, (card, _)) in written.iter().enumerate() {
                    let view = card.GetGPUVirtualAddress();
                    self.list
                        .SetComputeRootUnorderedAccessView(first_uav + slot as u32, view);
                }
                self.list.Dispatch(dispatch.groups, 1, 1);
                self.list.ResourceBarrier(&[compute::uav_barrier()]);
            }
            let to_copy: Vec<_> = written
                .iter()
                .map(|(card, _)| {
                    crate::host::transition(
                        card,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )
                })
                .collect();
            self.list.ResourceBarrier(&to_copy);
            let landing = D3D12_RESOURCE_STATE_COPY_DEST;
            let readbacks: Vec<(ID3D12Resource, usize)> = written
                .iter()
                .zip(&case.outputs)
                .map(|((card, _), data)| {
                    let back = self.buffer(D3D12_HEAP_TYPE_READBACK, data.len(), landing);
                    self.list
                        .CopyBufferRegion(&back, 0, card, 0, data.len() as u64);
                    (back, data.len())
                })
                .collect();
            self.finish();
            drop((read, written));
            readbacks
                .iter()
                .map(|(back, len)| {
                    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                    let whole = D3D12_RANGE {
                        Begin: 0,
                        End: *len,
                    };
                    back.Map(0, Some(&whole), Some(&mut mapped))
                        .expect("the readback buffer maps");
                    let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), *len).to_vec();
                    back.Unmap(0, Some(&D3D12_RANGE::default()));
                    bytes
                })
                .collect()
        }
    }
}

/// Where two runs' outputs differ, as a line for the report; `None` when every byte agrees.
fn difference(earlier: &[Vec<u8>], now: &[Vec<u8>]) -> Option<String> {
    let (slot, (a, b)) = earlier
        .iter()
        .zip(now)
        .enumerate()
        .find(|(_, (a, b))| a != b)?;
    let shared = a.len().min(b.len());
    let unequal = |k: &usize| a[*k] != b[*k];
    let first = (0..shared).find(unequal).unwrap_or(shared);
    let count = (0..shared).filter(unequal).count();
    let dword_at = |bytes: &[u8]| {
        let start = first & !3;
        bytes
            .get(start..start + 4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    Some(format!(
        "u{slot}: {count} bytes differ, the first at byte {first} \
         (its dword {:#x?} from the earlier source, {:#x?} now)",
        dword_at(a),
        dword_at(b)
    ))
}

/// A pass as the proof runs it: name, current source, root layout, cases.
type Pass = (&'static str, &'static str, Layout, Cases);

/// What makes a pass's cases from the dice.
type Cases = fn(&mut Dice) -> Vec<Case>;

fn passes() -> [Pass; 5] {
    [
        ("decode", compute::DECODE, DECODE_LAYOUT, decode_cases),
        (
            "positions",
            compute::POSITIONS,
            DECODE_LAYOUT,
            positions_cases,
        ),
        (
            "instances",
            compute::INSTANCES,
            INSTANCES_LAYOUT,
            instances_cases,
        ),
        (
            "triangles",
            compute::TRIANGLES,
            TRIANGLES_LAYOUT,
            triangles_cases,
        ),
        ("copy", compute::COPY, COPY_LAYOUT, copy_cases),
    ]
}

/// Runs every case of every pass, checks each pass's digest against `digests` and, when the
/// earlier sources are available, every output against theirs; panics with everything that
/// differs.
fn prove(digests: &[(&str, u64); 5], cases_of: impl Fn(&str, Cases, &mut Dice) -> Vec<Case>) {
    let mut card = Card::open();
    let mut mismatches: Vec<String> = Vec::new();
    if std::env::var_os(REFERENCE_DIR).is_none() {
        println!("side-by-side comparison skipped: {REFERENCE_DIR} is not set");
    }
    for (name, current, layout, make) in passes() {
        let built = |source: &str| {
            compute::make_pass(&card.device, name, source, layout).unwrap_or_else(|| {
                panic!("{name}: the pass does not compile or the device refuses it")
            })
        };
        let now = built(current);
        let earlier = earlier_source(name).map(|text| built(&text));
        let mut dice = Dice(fingerprint(name));
        let cases = cases_of(name, make, &mut dice);
        let start = fingerprint("");
        let (mut digest_now, mut digest_earlier) = (start, start);
        let mut agreed = 0;
        for case in &cases {
            let after = card.run(&now, layout, case);
            digest_now = after
                .iter()
                .fold(digest_now, |h, bytes| fold_bytes(h, bytes));
            if case.writes && after == case.outputs {
                mismatches.push(format!("{name}: {}: nothing was written", case.case_name));
            }
            let Some(earlier) = &earlier else {
                continue;
            };
            let before = card.run(earlier, layout, case);
            digest_earlier = before
                .iter()
                .fold(digest_earlier, |h, bytes| fold_bytes(h, bytes));
            if let Some(why) = difference(&before, &after) {
                mismatches.push(format!("{name}: {}: {why}", case.case_name));
            } else {
                agreed += 1;
            }
        }
        let recorded = digests
            .iter()
            .find(|(pass, _)| *pass == name)
            .map(|(_, digest)| *digest)
            .expect("a digest for every pass");
        if digest_now != recorded {
            mismatches.push(format!(
                "{name}: digest {digest_now:#018x}, recorded {recorded:#018x}"
            ));
        }
        if earlier.is_some() {
            println!(
                "{name}: {agreed} of {} cases byte for byte the same as the earlier source; \
                 digest {digest_now:#018x}, earlier source {digest_earlier:#018x}",
                cases.len()
            );
        } else {
            println!(
                "{name}: {} cases, digest {digest_now:#018x}, recorded {recorded:#018x}",
                cases.len()
            );
        }
    }
    let report = mismatches.join("\n");
    assert!(
        report.is_empty(),
        "{} differences:\n{report}",
        mismatches.len()
    );
}

#[test]
#[ignore = "sends work to the graphics card (a D3D12 device)"]
fn passes_keep_their_results_on_the_card() {
    prove(&SMALL_DIGESTS, |_, make, dice| make(dice));
}

#[test]
#[ignore = "sends work to the graphics card: 65535-group dispatches over buffers of hundreds of MB"]
fn passes_keep_their_results_at_the_largest_dispatches() {
    prove(&LARGEST_DIGESTS, |name, _, dice| largest_cases(dice, name));
}
