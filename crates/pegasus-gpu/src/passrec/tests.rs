//! Tests of the pass recorder's parts that need no card. The expected
//! values of the tests named `*_as_recorded` were taken by running the
//! recorder as it was before this rewrite; they are kept unchanged.

use std::collections::{HashMap, VecDeque};
use std::fmt::Debug;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

use super::device::{compressed, crop_box};
use super::flash::{Detector, block_means, bytes_per_texel, half, luma};
use super::index::{Heading, constant_pack, index};
use super::records::{
    ConstRange, Counted, Exec, Fate, Frame, Frames, Spot, TextureCopy, file_word, frame_slot,
    give_up, in_full, in_submission,
};
use super::save::{SAVES, Saves, trigger};
use super::settings::{Settings, Watch};
use super::space::{Ask, Denied, Noting, Space, Terms};
use super::tally::{KINDS, Report, Tallies, Tally};
use super::writer::prb_header;
use super::{TALLY, lock};

// Log capture.

#[derive(Default)]
struct Heard {
    message: String,
    fields: String,
}

impl Visit for Heard {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}"),
            name => self.fields += &format!(" {name}={value:?}"),
        }
    }
}

struct Catch(Arc<Mutex<Vec<String>>>);

impl Subscriber for Catch {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut heard = Heard::default();
        event.record(&mut heard);
        let level = event.metadata().level();
        let line = format!("{level} {}{}", heard.message, heard.fields);
        self.0.lock().unwrap().push(line);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

/// The lines `work` logs on this thread, as `<LEVEL> <message> <fields>`.
fn logged(work: impl FnOnce()) -> Vec<String> {
    let kept = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Catch(kept.clone()), work);
    std::mem::take(&mut *kept.lock().unwrap())
}

// Settings.

/// The settings a set of variables gives, and the lines read logs. A blank
/// value counts as unset, as `pegasus_core::env::var` has it.
fn read_with(vars: &[(&str, &str)]) -> (Option<Settings>, Vec<String>) {
    let look = |name: &str| {
        vars.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.to_string())
            .filter(|v| !v.trim().is_empty())
    };
    let mut got = None;
    let lines = logged(|| got = Settings::read(look));
    (got, lines)
}

fn plain() -> Settings {
    read_with(&[("PEGASUS_RECORD", "0123abcd")]).0.unwrap()
}

/// The settings as the recorded values were printed.
fn shown(s: &Settings) -> String {
    let programs: Vec<String> = s
        .programs
        .iter()
        .map(|w| format!("{}/{}", w.digits, w.textures))
        .collect();
    format!(
        "watch={programs:?} first={} copies={} consts={} ring={} flash={} crop={:?} depth={} pool={} chunk={} \
         backlog={} cap={}",
        s.full_per_frame,
        s.copies,
        s.consts,
        s.ring,
        s.flash,
        s.crop,
        s.depth,
        s.pool,
        s.chunk,
        s.backlog,
        s.session_cap
    )
}

const DEFAULTS: &str = "first=4 copies=64 consts=512 ring=2147483648 flash=false crop=None depth=true \
                        pool=1073741824 chunk=134217728 backlog=1610612736 cap=42949672960";

fn startup(watching: &str, tail: &str) -> String {
    format!(
        "DEBUG pass recorder (PEGASUS_RECORD): watching {watching}; the first 4 executions of each a frame in full; \
         8 frames kept, ring 2048 MiB, at most 64 texture copies and 512 constant ranges (4096 bytes each) a frame; \
         flash detector off; 6 saves at most, 120 frames apart; toggle pool 1024 MiB in chunks of 128 MiB, backlog \
         1536 MiB, 40 GiB a session; crop {tail}; F8 starts and stops continuous recording"
    )
}

#[test]
fn settings_and_their_lines_as_recorded() {
    let (got, lines) = read_with(&[("PEGASUS_RECORD", "0123abcd")]);
    assert_eq!(
        shown(&got.unwrap()),
        format!("watch=[\"0123abcd/true\"] {DEFAULTS}")
    );
    assert_eq!(
        lines,
        [startup("0123abcd", "none, depth textures copied whole")]
    );

    let (got, lines) = read_with(&[(
        "PEGASUS_RECORD",
        " 0x0123ABCD:c , 89abcdef01234567,zz, 12345:c, 0123abcd:x,,",
    )]);
    assert_eq!(
        shown(&got.unwrap()),
        format!("watch=[\"0123abcd/false\", \"89abcdef01234567/true\"] {DEFAULTS}")
    );
    let left_out = |e: &str| {
        format!(
            "WARN PEGASUS_RECORD: {e:?} is not 8 or 16 hex digits with an optional :c; left out"
        )
    };
    assert_eq!(
        lines,
        [
            left_out("zz"),
            left_out("12345:c"),
            left_out("0123abcd:x"),
            startup(
                "0123abcd:c, 89abcdef01234567",
                "none, depth textures copied whole"
            ),
        ]
    );

    let (got, lines) = read_with(&[("PEGASUS_RECORD", "nothing,0123")]);
    assert!(got.is_none());
    assert_eq!(
        lines,
        [
            left_out("nothing"),
            left_out("0123"),
            "WARN PEGASUS_RECORD: names no program, the pass recorder is off".to_owned(),
        ]
    );

    let (got, lines) = read_with(&[
        ("PEGASUS_RECORD", "0123abcd"),
        ("PEGASUS_RECORD_FIRST", "0"),
        ("PEGASUS_RECORD_COPIES", "0"),
        ("PEGASUS_RECORD_CONSTANTS", " 9 "),
        ("PEGASUS_RECORD_RING_MB", "0"),
        ("PEGASUS_RECORD_FLASH", "1"),
        ("PEGASUS_RECORD_DEPTH", "0"),
        ("PEGASUS_RECORD_POOL_MB", "x"),
        ("PEGASUS_RECORD_CHUNK_MB", "3"),
        ("PEGASUS_RECORD_BACKLOG_MB", "-1"),
        ("PEGASUS_RECORD_TOGGLE_GB", "0"),
    ]);
    assert_eq!(
        shown(&got.unwrap()),
        "watch=[\"0123abcd/true\"] first=1 copies=0 consts=9 ring=1048576 flash=true crop=None depth=false \
         pool=1073741824 chunk=3145728 backlog=1610612736 cap=1073741824"
    );
    assert_eq!(
        lines,
        [
            "DEBUG pass recorder (PEGASUS_RECORD): watching 0123abcd; the first 1 executions of each a frame in full; 8 frames kept, ring 1 MiB, at most 0 texture copies and 9 constant ranges (4096 bytes each) a frame; flash detector on (36 rows, 32 columns, a block jumps by more than 0.06 from both neighbours that agree within 0.02, 1 block(s)); 6 saves at most, 120 frames apart; toggle pool 1024 MiB in chunks of 3 MiB, backlog 1536 MiB, 1 GiB a session; crop none, depth textures left out; F8 starts and stops continuous recording"
        ]
    );

    let (got, lines) = read_with(&[
        ("PEGASUS_RECORD", "0123abcd"),
        ("PEGASUS_RECORD_FLASH", "yes"),
        ("PEGASUS_RECORD_DEPTH", "7"),
        ("PEGASUS_RECORD_CROP", "0.25, 0.5,0.5,0.5"),
    ]);
    assert_eq!(
        shown(&got.unwrap()),
        "watch=[\"0123abcd/true\"] first=4 copies=64 consts=512 ring=2147483648 flash=false \
         crop=Some([0.25, 0.5, 0.5, 0.5]) depth=true pool=1073741824 chunk=134217728 backlog=1610612736 \
         cap=42949672960"
    );
    assert_eq!(
        lines,
        [startup(
            "0123abcd",
            "[0.25, 0.5, 0.5, 0.5] (textures of 64 texels or more a side), depth textures copied whole"
        )]
    );

    for bad in ["0.5,0.5,0.6,0.1", "0,0,0,1", "0,0,1"] {
        let (got, lines) =
            read_with(&[("PEGASUS_RECORD", "0123abcd"), ("PEGASUS_RECORD_CROP", bad)]);
        assert_eq!(
            shown(&got.unwrap()),
            format!("watch=[\"0123abcd/true\"] {DEFAULTS}"),
            "{bad}"
        );
        assert_eq!(
            lines,
            [
                format!(
                    "WARN PEGASUS_RECORD_CROP: {bad:?} is not x,y,w,h in fractions of a texture, textures are \
                     copied whole"
                ),
                startup("0123abcd", "none, depth textures copied whole"),
            ]
        );
    }

    let (got, lines) = read_with(&[
        ("PEGASUS_RECORD", "0123abcd"),
        ("PEGASUS_RECORD_CROP", "0,0,1,1"),
    ]);
    assert_eq!(got.unwrap().crop, Some([0.0, 0.0, 1.0, 1.0]));
    assert_eq!(
        lines,
        [startup(
            "0123abcd",
            "[0.0, 0.0, 1.0, 1.0] (textures of 64 texels or more a side), depth textures copied whole"
        )]
    );

    let (_, lines) = read_with(&[("PEGASUS_RECORD", "0123abcd,89abcdef01234567:c")]);
    assert_eq!(
        lines,
        [startup(
            "0123abcd, 89abcdef01234567:c",
            "none, depth textures copied whole"
        )]
    );
}

#[test]
fn nothing_set_is_off_without_a_word() {
    let (got, lines) = read_with(&[]);
    assert!(got.is_none());
    assert!(lines.is_empty());
    let (got, _) = read_with(&[("PEGASUS_RECORD", "   ")]);
    assert!(got.is_none());
}

#[test]
fn a_watch_entry_is_kept_lowercase_with_its_suffix() {
    let s = read_with(&[("PEGASUS_RECORD", "0123ABCD:c,0xFEDCBA9876543210")])
        .0
        .unwrap();
    let labels: Vec<String> = s.programs.iter().map(Watch::label).collect();
    assert_eq!(labels, ["0123abcd:c", "fedcba9876543210"]);
    let first = &s.programs[0];
    assert!(first.hits("0123ABCDffff0000"));
    assert!(first.hits("0123abcd"));
    assert!(!first.hits("1123abcdffff0000"));
    assert!(!first.hits("0123abc"));
}

// Small functions.

#[test]
fn crop_boxes_as_recorded() {
    let sizes = [
        (1920u32, 1080u32, false, false),
        (1920, 1080, true, false),
        (1920, 1080, false, true),
        (63, 1080, false, false),
        (64, 64, true, false),
        (130, 77, true, false),
        (1001, 999, false, false),
    ];
    let expected: [(Option<[f32; 4]>, [[u32; 4]; 7]); 5] = [
        (
            None,
            [
                [0, 0, 1920, 1080],
                [0, 0, 1920, 1080],
                [0, 0, 1920, 1080],
                [0, 0, 63, 1080],
                [0, 0, 64, 64],
                [0, 0, 130, 77],
                [0, 0, 1001, 999],
            ],
        ),
        (
            Some([0.25, 0.5, 0.5, 0.5]),
            [
                [480, 540, 960, 540],
                [480, 540, 960, 540],
                [0, 0, 1920, 1080],
                [0, 0, 63, 1080],
                [16, 32, 32, 32],
                [32, 36, 68, 40],
                [250, 499, 501, 500],
            ],
        ),
        (
            Some([0.9, 0.9, 0.1, 0.1]),
            [
                [1728, 972, 192, 108],
                [1728, 972, 192, 108],
                [0, 0, 1920, 1080],
                [0, 0, 63, 1080],
                [56, 56, 8, 8],
                [116, 68, 14, 8],
                [900, 899, 101, 100],
            ],
        ),
        (
            Some([0.0, 0.0, 1.0, 1.0]),
            [
                [0, 0, 1920, 1080],
                [0, 0, 1920, 1080],
                [0, 0, 1920, 1080],
                [0, 0, 63, 1080],
                [0, 0, 64, 64],
                [0, 0, 130, 77],
                [0, 0, 1001, 999],
            ],
        ),
        (
            Some([0.33, 0.1, 0.01, 0.2]),
            [
                [633, 108, 20, 216],
                [632, 108, 20, 216],
                [0, 0, 1920, 1080],
                [0, 0, 63, 1080],
                [20, 4, 4, 16],
                [40, 4, 4, 16],
                [330, 99, 11, 200],
            ],
        ),
    ];
    let mut s = plain();
    for (crop, boxes) in expected {
        s.crop = crop;
        for (&(w, h, block, depth), want) in sizes.iter().zip(boxes) {
            assert_eq!(
                crop_box(&s, w, h, block, depth),
                want,
                "{crop:?} {w}x{h} block={block} depth={depth}"
            );
        }
    }
}

#[test]
fn formats_and_words_as_recorded() {
    let blocks: Vec<u32> = (0..=140).filter(|&f| compressed(f)).collect();
    let mut want: Vec<u32> = (70..=84).collect();
    want.extend(94..=99);
    assert_eq!(blocks, want);
    assert_eq!(file_word("ps t3+12 uav"), "ps-t3-12-uav");
    assert_eq!(file_word("target 0/\u{e4}.x"), "target-0---x");
    let read: Vec<(u32, u64)> = (0..=120)
        .filter_map(|f| bytes_per_texel(f).map(|b| (f, b)))
        .collect();
    assert_eq!(read, [(10, 8), (24, 4), (28, 4), (29, 4), (87, 4), (91, 4)]);
}

#[test]
fn halves_and_brightness_as_recorded() {
    let halves: [(u16, u32); 12] = [
        (0x0000, 0),
        (0x0001, 864026624),
        (0x03ff, 947896320),
        (0x0400, 947912704),
        (0x3c00, 1065353216),
        (0xbc00, 3212836864),
        (0x7bff, 1199562752),
        (0x7c00, 2139095040),
        (0xfc00, 4286578688),
        (0x7e00, 2139095040),
        (0x3555, 1051369472),
        (0x8001, 3011510272),
    ];
    for (bits, value) in halves {
        assert_eq!(half(bits).to_bits(), value, "{bits:#06x}");
    }
    let texels: [(u32, [u8; 8], u32); 9] = [
        (28, [10, 200, 30, 255, 0, 0, 0, 0], 1058269416),
        (29, [255, 255, 255, 0, 0, 0, 0, 0], 1065353216),
        (87, [10, 200, 30, 255, 0, 0, 0, 0], 1058454163),
        (91, [0, 0, 255, 9, 0, 0, 0, 0], 1046066128),
        (24, [255, 3, 240, 63, 0, 0, 0, 0], 1049743694),
        (24, [18, 52, 86, 120, 0, 0, 0, 0], 1051759682),
        (10, [0, 60, 0, 56, 0, 52, 0, 60], 1058445197),
        (10, [0, 188, 255, 123, 1, 0, 0, 0], 1194786880),
        (2, [1, 2, 3, 4, 5, 6, 7, 8], 0),
    ];
    for (format, texel, value) in texels {
        assert_eq!(luma(format, &texel).to_bits(), value, "{format} {texel:?}");
    }
}

#[test]
fn prb_header_is_the_tag_and_five_words() {
    let head = prb_header([256, 128, 28, 1024, 128]);
    assert_eq!(&head[..4], b"PRB1");
    let words: Vec<u32> = head[4..]
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(words, [256, 128, 28, 1024, 128]);
}

// Records.

#[test]
fn frames_stay_in_order_as_recorded() {
    let mut kept: VecDeque<Frame> = VecDeque::new();
    let expected: [(u64, &[(u64, usize)]); 9] = [
        (5, &[(5, 1)]),
        (3, &[(3, 1), (5, 1)]),
        (9, &[(3, 1), (5, 1), (9, 1)]),
        (5, &[(3, 1), (5, 2), (9, 1)]),
        (7, &[(3, 1), (5, 2), (7, 1), (9, 1)]),
        (1, &[(1, 1), (3, 1), (5, 2), (7, 1), (9, 1)]),
        (9, &[(1, 1), (3, 1), (5, 2), (7, 1), (9, 2)]),
        (12, &[(1, 1), (3, 1), (5, 2), (7, 1), (9, 2), (12, 1)]),
        (
            2,
            &[(1, 1), (2, 1), (3, 1), (5, 2), (7, 1), (9, 2), (12, 1)],
        ),
    ];
    for (number, want) in expected {
        frame_slot(&mut kept, number).flips.push(number * 10);
        let order: Vec<(u64, usize)> = kept.iter().map(|f| (f.number, f.flips.len())).collect();
        assert_eq!(order, want, "after frame {number}");
    }
}

/// An execution as the recorded index texts had them: program and command
/// named after the id, list 7.
fn run(id: u64, frame: u64, sent_as: u64, list_no: u32, nth: u32, whole: bool) -> Exec {
    let mut e = Exec::new(id, format!("ps:{id:016x}"), format!("draw {id}"), 7, frame);
    (e.nth, e.sent_as, e.list_no, e.frame, e.whole) = (nth, sent_as, list_no, frame, whole);
    e
}

/// A texture copy of the fixture: side, place, title resource (ours is
/// 0x1000 above it), format and footprint format, size, row pitch and rows,
/// state, fate. The copied part is the whole texture.
type CopyRow = (
    &'static str,
    &'static str,
    usize,
    [u32; 2],
    [u32; 3],
    [u32; 2],
    u32,
    Fate,
);

fn texture_copy(row: CopyRow) -> TextureCopy {
    let (side, at, title, [format, laid_format], size, [pitch, row_total], state, fate) = row;
    TextureCopy {
        side,
        at: at.to_owned(),
        title,
        ours: title + 0x1000,
        format,
        laid_format,
        size,
        area: [0, 0, size[0], size[1]],
        row_pitch: pitch,
        row_total,
        state,
        fate,
    }
}

/// The frames the recorded index texts were made of.
fn fixture() -> [Frame; 2] {
    let ring_at = |at: u64, bytes: u64| Fate::Copied(Spot::Ring { at, bytes });
    let rows: [CopyRow; 5] = [
        (
            "in",
            "ps t2+0 srv",
            0x1000,
            [28, 28],
            [256, 128, 1],
            [1024, 128],
            0x40,
            ring_at(4096, 131072),
        ),
        (
            "in",
            "ps t2+1 srv",
            0x1100,
            [71, 71],
            [64, 64, 1],
            [256, 16],
            0,
            ring_at(1, 4096),
        ),
        (
            "out",
            "target 0",
            0x1200,
            [10, 10],
            [8, 8, 6],
            [512, 8],
            4,
            Fate::Earlier {
                by: 2,
                at: "target 1".into(),
            },
        ),
        (
            "out",
            "depth",
            0x1300,
            [40, 0],
            [8, 8, 1],
            [0, 0],
            0,
            Fate::Declined("depth textures are left out"),
        ),
        (
            "in",
            "cs t0+0 srv",
            0x1400,
            [28, 28],
            [4, 4, 1],
            [512, 4],
            0,
            Fate::Copied(Spot::Pool {
                chunk_no: 1,
                start: 512,
            }),
        ),
    ];
    let mut third = run(3, 11, 45, 1, 0, true);
    third.textures = rows.into_iter().map(texture_copy).collect();
    third.constants = vec![
        ConstRange {
            at: "vs t1+0 cbv".into(),
            address: 0xdead_0000,
            kept: 256,
            view: 256,
            at_bind: vec![1; 256],
            at_submit: Some(vec![2; 256]),
            card: Ok(Spot::Ring {
                at: 9000,
                bytes: 256,
            }),
        },
        ConstRange {
            at: "ps t1+3 cbv".into(),
            address: 0xbeef_0100,
            kept: 4096,
            view: 65536,
            at_bind: Vec::new(),
            at_submit: None,
            card: Err("not in the fed heap"),
        },
    ];
    let tally = |name: &str, times: u64, first: u64, until: u64| Counted {
        name: name.to_owned(),
        times,
        first,
        last: until,
    };
    let eleventh = Frame {
        number: 11,
        flips: vec![40, 44],
        title_present: Some(47),
        after_host: Some(48),
        execs: vec![
            third,
            run(2, 11, 45, 0, 1, true),
            run(4, 11, 44, 3, 0, true),
        ],
        counted: vec![tally("ps:aa", 3, 40, 46), tally("cs:bb", 1, 45, 45)],
    };
    let twelfth = Frame {
        number: 12,
        ..Frame::default()
    };
    [eleventh, twelfth]
}

fn watched() -> Vec<Watch> {
    let s = read_with(&[("PEGASUS_RECORD", "0123abcd,89abcdef01234567:c")])
        .0
        .unwrap();
    s.programs
}

#[test]
fn index_texts_as_recorded() {
    let frames = fixture();
    let watch = watched();
    let still_there = |at: u64| at >= 4000;
    let heading = Heading {
        kind: "ring save",
        reason: "a flash in frame 11",
        programs: &watch,
    };
    let saved_text = index(&frames, Some(heading), Some(&still_there), &[]);
    assert_eq!(
        saved_text,
        "# pass record: ring save; a flash in frame 11\n# watched: 0123abcd 89abcdef01234567:c\n# lines: frame <n> flips <ordinals> present <ordinal> host-present <ordinal>; exec <id> frame <n> submission <ordinal> list-in-submission <k> list <id> pos <p> recorded-at-frame <n> program <stage:hash,...> what <command> (a clear by the title: program clear:<title resource>, what its value); copy (file <name>|same-as exec <id> place <place>|refused <why>) role in|out place <place> resource <title> host <host texture> format <texture format> footprint <format> size <w>x<h>x<d> box <x>,<y>,<w>,<h> pitch <p> rows <r> state <hex>; constants place <place> address <hex> bytes <kept> view <size> bind <file|-> submission <file|-> card (<file>|- <why>); counted <program> <count> submissions <first>..<last>\n# files: a name that is no file of the folder is a line of packs.txt: <name> <file> <first byte> <bytes>, and for a texture <box w> <box h> <footprint format> <pitch> <rows>\nframe 11 flips 40,44 present 47 host-present 48\nexec 4 frame 11 submission 44 list-in-submission 3 list 7 pos 0 recorded-at-frame 11 program ps:0000000000000004 what draw 4\nexec 2 frame 11 submission 45 list-in-submission 0 list 7 pos 1 recorded-at-frame 11 program ps:0000000000000002 what draw 2\nexec 3 frame 11 submission 45 list-in-submission 1 list 7 pos 0 recorded-at-frame 11 program ps:0000000000000003 what draw 3\n  copy file f11-e3-in-ps-t2-0-srv.prb role in place ps t2+0 srv resource 0x1000 host 0x2000 format 28 footprint 28 size 256x128x1 box 0,0,256,128 pitch 1024 rows 128 state 0x40\n  copy - lost (overwritten in the ring, or recorded for continuous recording that had ended) role in place ps t2+1 srv resource 0x1100 host 0x2100 format 71 footprint 71 size 64x64x1 box 0,0,64,64 pitch 256 rows 16 state 0x0\n  copy same-as exec 2 place target 1 role out place target 0 resource 0x1200 host 0x2200 format 10 footprint 10 size 8x8x6 box 0,0,8,8 pitch 512 rows 8 state 0x4\n  copy refused depth textures are left out role out place depth resource 0x1300 host 0x2300 format 40 footprint 0 size 8x8x1 box 0,0,8,8 pitch 0 rows 0 state 0x0\n  copy - lost (overwritten in the ring, or recorded for continuous recording that had ended) role in place cs t0+0 srv resource 0x1400 host 0x2400 format 28 footprint 28 size 4x4x1 box 0,0,4,4 pitch 512 rows 4 state 0x0\n  constants place vs t1+0 cbv address 0xdead0000 bytes 256 view 256 bind f11-e3-c0-bind.bin submission f11-e3-c0-submit.bin card f11-e3-c0-card.bin\n  constants place ps t1+3 cbv address 0xbeef0100 bytes 4096 view 65536 bind - (not readable) submission - (not readable) card - not in the fed heap\ncounted ps:aa 3 submissions 40..46\ncounted cs:bb 1 submissions 45..45\nframe 12 flips - present - host-present -\n"
    );
    assert_eq!(
        index(&frames, None, None, &[11]),
        "frame 11 flips 40,44 present 47 host-present 48\nexec 4 frame 11 submission 44 list-in-submission 3 list 7 pos 0 recorded-at-frame 11 program ps:0000000000000004 what draw 4\nexec 2 frame 11 submission 45 list-in-submission 0 list 7 pos 1 recorded-at-frame 11 program ps:0000000000000002 what draw 2\nexec 3 frame 11 submission 45 list-in-submission 1 list 7 pos 0 recorded-at-frame 11 program ps:0000000000000003 what draw 3\n  copy - dropped (the frame's copies were dropped) role in place ps t2+0 srv resource 0x1000 host 0x2000 format 28 footprint 28 size 256x128x1 box 0,0,256,128 pitch 1024 rows 128 state 0x40\n  copy - dropped (the frame's copies were dropped) role in place ps t2+1 srv resource 0x1100 host 0x2100 format 71 footprint 71 size 64x64x1 box 0,0,64,64 pitch 256 rows 16 state 0x0\n  copy same-as exec 2 place target 1 role out place target 0 resource 0x1200 host 0x2200 format 10 footprint 10 size 8x8x6 box 0,0,8,8 pitch 512 rows 8 state 0x4\n  copy refused depth textures are left out role out place depth resource 0x1300 host 0x2300 format 40 footprint 0 size 8x8x1 box 0,0,8,8 pitch 0 rows 0 state 0x0\n  copy - dropped (the frame's copies were dropped) role in place cs t0+0 srv resource 0x1400 host 0x2400 format 28 footprint 28 size 4x4x1 box 0,0,4,4 pitch 512 rows 4 state 0x0\n  constants place vs t1+0 cbv address 0xdead0000 bytes 256 view 256 bind f11-e3-c0-bind.bin submission f11-e3-c0-submit.bin card - dropped (the frame's copies were dropped)\n  constants place ps t1+3 cbv address 0xbeef0100 bytes 4096 view 65536 bind - (not readable) submission - (not readable) card - not in the fed heap\ncounted ps:aa 3 submissions 40..46\ncounted cs:bb 1 submissions 45..45\nframe 12 flips - present - host-present -\n"
    );
    assert_eq!(
        index(&frames, None, None, &[3]),
        "frame 11 flips 40,44 present 47 host-present 48\nexec 4 frame 11 submission 44 list-in-submission 3 list 7 pos 0 recorded-at-frame 11 program ps:0000000000000004 what draw 4\nexec 2 frame 11 submission 45 list-in-submission 0 list 7 pos 1 recorded-at-frame 11 program ps:0000000000000002 what draw 2\nexec 3 frame 11 submission 45 list-in-submission 1 list 7 pos 0 recorded-at-frame 11 program ps:0000000000000003 what draw 3\n  copy file f11-e3-in-ps-t2-0-srv.prb role in place ps t2+0 srv resource 0x1000 host 0x2000 format 28 footprint 28 size 256x128x1 box 0,0,256,128 pitch 1024 rows 128 state 0x40\n  copy file f11-e3-in-ps-t2-1-srv.prb role in place ps t2+1 srv resource 0x1100 host 0x2100 format 71 footprint 71 size 64x64x1 box 0,0,64,64 pitch 256 rows 16 state 0x0\n  copy same-as exec 2 place target 1 role out place target 0 resource 0x1200 host 0x2200 format 10 footprint 10 size 8x8x6 box 0,0,8,8 pitch 512 rows 8 state 0x4\n  copy refused depth textures are left out role out place depth resource 0x1300 host 0x2300 format 40 footprint 0 size 8x8x1 box 0,0,8,8 pitch 0 rows 0 state 0x0\n  copy file f11-e3-in-cs-t0-0-srv.prb role in place cs t0+0 srv resource 0x1400 host 0x2400 format 28 footprint 28 size 4x4x1 box 0,0,4,4 pitch 512 rows 4 state 0x0\n  constants place vs t1+0 cbv address 0xdead0000 bytes 256 view 256 bind f11-e3-c0-bind.bin submission f11-e3-c0-submit.bin card f11-e3-c0-card.bin\n  constants place ps t1+3 cbv address 0xbeef0100 bytes 4096 view 65536 bind - (not readable) submission - (not readable) card - not in the fed heap\ncounted ps:aa 3 submissions 40..46\ncounted cs:bb 1 submissions 45..45\nframe 12 flips - present - host-present -\n"
    );
    let heading = Heading {
        kind: "continuous recording",
        reason: "from frame 5",
        programs: &watch,
    };
    assert_eq!(
        index(&[], Some(heading), None, &[]),
        "# pass record: continuous recording; from frame 5\n# watched: 0123abcd 89abcdef01234567:c\n# lines: frame <n> flips <ordinals> present <ordinal> host-present <ordinal>; exec <id> frame <n> submission <ordinal> list-in-submission <k> list <id> pos <p> recorded-at-frame <n> program <stage:hash,...> what <command> (a clear by the title: program clear:<title resource>, what its value); copy (file <name>|same-as exec <id> place <place>|refused <why>) role in|out place <place> resource <title> host <host texture> format <texture format> footprint <format> size <w>x<h>x<d> box <x>,<y>,<w>,<h> pitch <p> rows <r> state <hex>; constants place <place> address <hex> bytes <kept> view <size> bind <file|-> submission <file|-> card (<file>|- <why>); counted <program> <count> submissions <first>..<last>\n# files: a name that is no file of the folder is a line of packs.txt: <name> <file> <first byte> <bytes>, and for a texture <box w> <box h> <footprint format> <pitch> <rows>\n"
    );
}

#[test]
fn constant_pack_as_recorded() {
    let frames = fixture();
    let (file, packed, listing) = constant_pack(&frames[0]).unwrap();
    assert_eq!(file, "f11-consts.bin");
    assert_eq!(
        listing,
        "f11-e3-c0-bind.bin f11-consts.bin 0 256\nf11-e3-c0-submit.bin f11-consts.bin 256 256\n"
    );
    assert_eq!(packed.len(), 512);
    assert_eq!((packed.first(), packed.get(256)), (Some(&1), Some(&2)));
    assert!(constant_pack(&frames[1]).is_none());
}

#[test]
fn unsubmitted_lists_are_given_up_as_recorded() {
    let mut unsent: HashMap<u64, Vec<Exec>> = HashMap::new();
    unsent.insert(
        1,
        vec![run(50, 1, 0, 0, 0, true), run(51, 1, 0, 0, 1, false)],
    );
    unsent.insert(
        2,
        vec![run(52, 1, 0, 0, 0, true), run(53, 5, 0, 0, 1, true)],
    );
    unsent.insert(3, Vec::new());
    let mut gone = 0;
    for frame in 1..=130u64 {
        gone += give_up(&mut unsent, frame);
        let mut left: Vec<(u64, usize)> = unsent.iter().map(|(k, v)| (*k, v.len())).collect();
        left.sort();
        match frame {
            121 => assert_eq!((left, gone), (vec![(1, 2), (2, 2)], 0)),
            122 | 125 => assert_eq!((left, gone), (vec![(2, 2)], 2)),
            126 => assert_eq!((left, gone), (vec![], 4)),
            _ => {}
        }
    }
}

#[test]
fn the_ring_keeps_nine_frames_as_recorded() {
    // As the hooks run with no work sent: every ordinal is 0 and every flip
    // falls in frame 1.
    let mut book = Frames::new();
    frame_slot(book.side(false), 1).flips.push(0);
    for frame in 1..=130u64 {
        if frame % 40 == 0 {
            frame_slot(book.side(false), 1).flips.push(0);
        }
        book.presented(false, frame, 0, 0);
    }
    let kept: Vec<(u64, Vec<u64>, Option<u64>, Option<u64>)> = book
        .ring
        .iter()
        .map(|f| (f.number, f.flips.clone(), f.title_present, f.after_host))
        .collect();
    let want: Vec<(u64, Vec<u64>, Option<u64>, Option<u64>)> = (122..=130)
        .map(|n| (n, Vec::new(), Some(0), Some(0)))
        .collect();
    assert_eq!(kept, want);
    assert!(book.session.is_empty());
}

#[test]
fn submitted_executions_are_filed_by_frame() {
    let mut book = Frames::new();
    let mut only_counted = run(9, 3, 0, 0, 0, false);
    only_counted.name = "ps:aa".into();
    let mut again = run(10, 3, 0, 0, 1, false);
    again.name = "ps:aa".into();
    let mut for_session = run(11, 3, 0, 0, 2, true);
    for_session.continuous = true;
    book.file(vec![run(8, 3, 0, 0, 0, true), only_counted], 3, 40);
    book.file(vec![again, for_session], 3, 42);
    let third = &book.ring[0];
    assert_eq!(third.execs.len(), 1);
    let c = &third.counted[0];
    assert_eq!(
        (c.name.as_str(), c.times, c.first, c.last),
        ("ps:aa", 2, 40, 42)
    );
    assert_eq!(book.session[0].execs[0].id, 11);
    for n in 4..20 {
        book.file(Vec::new(), n, 50);
        book.presented(false, n, 1, 2);
    }
    assert_eq!(book.ring.len(), 9);
}

#[test]
fn the_first_executions_of_an_entry_a_frame_are_full() {
    let mut seen = Vec::new();
    let full: Vec<bool> = (0..5).map(|_| in_full(&mut seen, 2, 1, 7, 3)).collect();
    assert_eq!(full, [true, true, true, false, false]);
    assert_eq!(seen, [(0, 0), (7, 5)]);
    // An older frame counts into the newer one; a newer frame starts again.
    assert!(!in_full(&mut seen, 2, 1, 6, 3));
    assert!(in_full(&mut seen, 2, 1, 8, 3));
    assert!(in_full(&mut seen, 2, 0, 8, 1));
    assert!(!in_full(&mut seen, 2, 0, 8, 1));
}

#[test]
fn lists_are_counted_within_their_submission() {
    let mut counting = (0, 0);
    assert_eq!(
        [4, 4, 4, 5, 5].map(|o| in_submission(&mut counting, o)),
        [0, 1, 2, 0, 1]
    );
}

// Saves and triggers.

#[test]
fn saves_and_their_lines_as_recorded() {
    *lock(&SAVES) = Saves::new();
    TALLY.unsaved.store(0, Relaxed);
    let watch = watched();
    let steps: [(u64, u64, u32, u64, u64); 10] = [
        (200, 199, 1, 320, 0),
        (250, 249, 1, 320, 1),
        (320, 318, 2, 440, 1),
        (321, 320, 2, 440, 2),
        (440, 439, 3, 560, 2),
        (560, 559, 4, 680, 2),
        (680, 679, 5, 800, 2),
        (800, 799, 6, 920, 2),
        (920, 919, 6, 920, 3),
        (1040, 1039, 6, 920, 4),
    ];
    let lines = logged(|| {
        for (frame, named, written, armed, unsaved) in steps {
            trigger(&watch, frame, format!("why {frame}"), named);
            let s = lock(&SAVES);
            assert_eq!(
                (s.written, s.armed_at, TALLY.unsaved.load(Relaxed)),
                (written, armed, unsaved),
                "{frame}"
            );
        }
    });
    let nothing = |n: u64| format!("DEBUG pass recorder: why {n}; nothing in the ring to save");
    let refused = |n: u64| {
        format!(
            "DEBUG pass recorder: why {n}; not saved (no saves left, not re-armed, or continuous recording on)"
        )
    };
    assert_eq!(
        lines,
        [
            nothing(200),
            refused(250),
            nothing(320),
            refused(321),
            nothing(440),
            nothing(560),
            nothing(680),
            nothing(800),
            refused(920),
            refused(1040),
        ]
    );
}

#[test]
fn no_save_while_continuous_recording_is_on() {
    let mut s = Saves::new();
    assert_eq!(s.allow(10, true), None);
    assert_eq!(s.allow(10, false), Some(1));
    assert_eq!(s.allow(129, false), None);
    assert_eq!(s.allow(130, false), Some(2));
}

// The report.

#[test]
fn the_report_line_as_recorded() {
    let mut per_kind = [0u64; KINDS];
    for (i, c) in per_kind.iter_mut().enumerate() {
        *c = (i as u64 + 1) * 3;
    }
    per_kind[Tally::CopyBytes as usize] = 3 << 21;
    per_kind[Tally::RingBytes as usize] = 5 << 20;
    per_kind[Tally::Queued as usize] = 7 << 19;
    per_kind[Tally::WrittenBytes as usize] = 1 << 20;
    let report = Report {
        per_kind,
        frames: 4.0,
        best: 0.123456,
        triggers: [2, 4, 0],
        continuous: false,
        backlog: 3 << 20,
        ring_mib: 2048,
    };
    assert_eq!(
        format!("DEBUG {report}"),
        "DEBUG   pass recorder, per frame: 0.8 watched executions, 1.5 in full, 2.2 counted only; texture copies 3.0 (1.5 MiB), refused 4.50 at the frame's cap, 5.25 for room, 6.00 while saving, 6.75 the list had no use of, 7.50 multisampled or other, 8.25 dropped with their frame; 9.0 inputs copied before this frame, 9.8 asset textures copied before this session; constant ranges 10.5 (11.25 over the cap, 12.00 cut short), 12.8 read on the card, 13.5 not; ring 1.2 MiB a frame of 2048 MiB; 14.25 executions on lists never submitted; flash detector: 15.00 frames read, 15.75 with no free slot, largest score 0.123; triggers since the start: 2 flashes, 4 not saved, 0 saves written; toggle off: 16.50 frames closed, 69 dropped, 0.9 MiB queued to the writer and 0.2 written, backlog 3.0 MiB, 19.50 copies lost"
    );
    let zero = Report {
        per_kind: [0; KINDS],
        best: 0.0,
        ..report
    };
    assert_eq!(
        format!("DEBUG {zero}"),
        "DEBUG   pass recorder, per frame: 0.0 watched executions, 0.0 in full, 0.0 counted only; texture copies 0.0 (0.0 MiB), refused 0.00 at the frame's cap, 0.00 for room, 0.00 while saving, 0.00 the list had no use of, 0.00 multisampled or other, 0.00 dropped with their frame; 0.0 inputs copied before this frame, 0.0 asset textures copied before this session; constant ranges 0.0 (0.00 over the cap, 0.00 cut short), 0.0 read on the card, 0.0 not; ring 0.0 MiB a frame of 2048 MiB; 0.00 executions on lists never submitted; flash detector: 0.00 frames read, 0.00 with no free slot, largest score 0.000; triggers since the start: 2 flashes, 4 not saved, 0 saves written; toggle off: 0.00 frames closed, 0 dropped, 0.0 MiB queued to the writer and 0.0 written, backlog 3.0 MiB, 0.00 copies lost"
    );
}

#[test]
fn a_report_takes_the_counters_and_the_best_score() {
    let t = Tallies::new();
    for i in 0..KINDS {
        t.set(i, (i as u64 + 1) * 3);
    }
    t.score(0.123456);
    t.score(0.1);
    t.queued.store(3 << 20, Relaxed);
    t.flashes.store(2, Relaxed);
    let taken = t.take();
    assert_eq!(taken[0], 3);
    assert_eq!(taken[KINDS - 1], KINDS as u64 * 3);
    assert_eq!(t.take(), [0; KINDS]);
    assert_eq!(t.take_best(), 0.123456);
    assert_eq!(t.take_best(), 0.0);
    // Not since the last report: kept.
    assert_eq!(
        (t.queued.load(Relaxed), t.flashes.load(Relaxed)),
        (3 << 20, 2)
    );
}

// Room on the card.

fn clock() -> u64 {
    77
}

fn terms(continuous: bool) -> Terms {
    Terms {
        ring: 1 << 20,
        chunk: 4096,
        backlog: 8192,
        continuous,
        queued: 0,
    }
}

fn ask(len: u64, recorded_at: u64) -> Ask {
    Ask {
        len,
        recorded_at,
        tail: format!("e1-in-x-{len}.prb"),
        head: None,
    }
}

#[test]
fn the_ring_is_a_stream_of_aligned_copies_that_wraps() {
    let t = Tallies::new();
    let mut sp: Space<u8> = Space::new(clock);
    let made = std::cell::Cell::new(0);
    let room = |sp: &mut Space<u8>, len: u64| {
        let make = |cap| {
            made.set(made.get() + 1);
            assert_eq!(cap, 1 << 20);
            Some(9)
        };
        sp.room(terms(false), ask(len, 1), make, &t)
    };
    let in_ring = |at: u64, bytes: u64| Spot::Ring { at, bytes };
    assert_eq!(room(&mut sp, 100), Ok((9, 0, in_ring(0, 100))));
    assert_eq!(room(&mut sp, 1000), Ok((9, 512, in_ring(512, 1000))));
    assert_eq!(
        room(&mut sp, (1 << 19) + 1),
        Err(Denied::Room("larger than half the ring"))
    );
    // 1536 + 2^19 fits; the next one would straddle the end and starts the
    // next lap.
    assert_eq!(
        room(&mut sp, 1 << 19),
        Ok((9, 1536, in_ring(1536, 1 << 19)))
    );
    assert_eq!(
        room(&mut sp, 1 << 19),
        Ok((9, 0, in_ring(1 << 20, 1 << 19)))
    );
    assert_eq!(t.peek(Tally::RingBytes), 100 + 1000 + 2 * (1 << 19));
    assert_eq!(made.get(), 1);
    sp.frozen = true;
    assert_eq!(room(&mut sp, 8), Err(Denied::Frozen));
}

#[test]
fn no_ring_is_made_again_after_a_failure() {
    let t = Tallies::new();
    let mut sp: Space<u8> = Space::new(clock);
    let mut tries = 0;
    for _ in 0..3 {
        let make = |_| {
            tries += 1;
            None
        };
        assert_eq!(
            sp.room(terms(false), ask(8, 1), make, &t),
            Err(Denied::Room("no ring"))
        );
    }
    assert_eq!(tries, 1);
}

#[test]
fn the_pool_fills_chunks_and_drops_frames_it_has_no_room_for() {
    let t = Tallies::new();
    let mut sp: Space<u8> = Space::new(clock);
    let mut next = 0u8;
    let grow = || {
        next += 1;
        Some(next)
    };
    assert_eq!(sp.open_pool(2, grow), 2);
    let room = |sp: &mut Space<u8>, len: u64, frame: u64| {
        sp.room(terms(true), ask(len, frame), |_| None, &t)
    };
    let in_pool = |chunk_no: usize, start: u64| Spot::Pool { chunk_no, start };
    assert_eq!(
        room(&mut sp, 5000, 1),
        Err(Denied::Room("larger than a chunk of the pool"))
    );
    assert_eq!(room(&mut sp, 3000, 1), Ok((1, 0, in_pool(0, 0))));
    // 3072 + 1100 > 4096: the chunk is sealed at the clock's present and the
    // next one taken.
    assert_eq!(room(&mut sp, 1100, 1), Ok((2, 0, in_pool(1, 0))));
    assert_eq!(sp.chunks[0].sealed, Some(77));
    assert_eq!(room(&mut sp, 1100, 1), Ok((2, 1536, in_pool(1, 1536))));
    assert_eq!(sp.waiting(), 3000);
    // No free chunk: the frame is dropped, its copies marked.
    assert_eq!(
        room(&mut sp, 3000, 2),
        Err(Denied::Dropped("the pool was empty"))
    );
    assert_eq!(sp.dropped, [2]);
    assert_eq!(t.peek(Tally::FramesDropped), 1);
    assert_eq!(
        room(&mut sp, 8, 2),
        Err(Denied::Dropped("the frame's copies were dropped"))
    );
    // A new frame starts again.
    sp.turn(3);
    assert_eq!(sp.chunks[1].sealed, Some(77));
    assert_eq!(
        room(&mut sp, 8, 3),
        Err(Denied::Dropped("the pool was empty"))
    );
    assert_eq!(sp.dropped, [2, 3]);
    assert_eq!(t.peek(Tally::FramesDropped), 2);
}

#[test]
fn the_pool_drops_a_frame_while_the_writer_is_behind() {
    let t = Tallies::new();
    let mut sp: Space<u8> = Space::new(clock);
    sp.open_pool(3, || Some(0));
    let behind = Terms {
        queued: 9000,
        ..terms(true)
    };
    let first = sp.room(terms(true), ask(100, 4), |_| None, &t);
    assert_eq!(
        first.map(|r| r.2),
        Ok(Spot::Pool {
            chunk_no: 0,
            start: 0
        })
    );
    assert_eq!(
        sp.room(behind, ask(100, 4), |_| None, &t),
        Err(Denied::Dropped("the writer was behind"))
    );
    assert!(sp.chunks[0].entries[0].dropped);
    sp.turn(5);
    assert_eq!(
        sp.room(behind, ask(100, 5), |_| None, &t),
        Err(Denied::Dropped("the writer was behind"))
    );
    assert_eq!(sp.dropped, [4, 5]);
}

#[test]
fn chunks_are_written_once_their_lists_ran_or_were_given_up() {
    let t = Tallies::new();
    let mut sp: Space<u8> = Space::new(clock);
    sp.open_pool(2, || Some(3));
    sp.room(terms(true), ask(100, 1), |_| None, &t).unwrap();
    sp.room(terms(true), ask(100, 1), |_| None, &t).unwrap();
    assert!(sp.ready(1000, 1000).is_empty(), "not sealed");
    sp.seal();
    let first = Spot::Pool {
        chunk_no: 0,
        start: 0,
    };
    sp.submitted(first, 50, |tail| {
        std::path::PathBuf::from(format!("f2-{tail}"))
    });
    let named = sp.chunks[0].entries[0].path.as_deref();
    assert_eq!(named, Some(std::path::Path::new("f2-e1-in-x-100.prb")));
    // One copy's list never went in: the chunk waits until given up.
    assert!(sp.ready(50, 77 + 120).is_empty());
    let second = Spot::Pool {
        chunk_no: 0,
        start: 512,
    };
    sp.submitted(second, 51, |tail| tail.into());
    assert!(
        sp.ready(50, 77).is_empty(),
        "submission 51 has not finished"
    );
    let ready = sp.ready(51, 77);
    assert_eq!(ready.len(), 1);
    let (chunk_no, buffer, used, entries) = &ready[0];
    assert_eq!((*chunk_no, *buffer, *used, entries.len()), (0, 3, 612, 2));
    assert!(sp.ready(51, 77).is_empty(), "taken once");
    sp.give_back(0);
    assert!(!sp.chunks[0].busy);
    // Given up 120 presents after sealing.
    sp.room(terms(true), ask(100, 2), |_| None, &t).unwrap();
    sp.seal();
    assert!(sp.ready(0, 77 + 120).is_empty());
    assert_eq!(sp.ready(0, 77 + 121).len(), 1);
}

#[test]
fn texture_room_keeps_the_frame_cap_and_the_input_and_asset_rules() {
    let t = Tallies::new();
    let mut sp: Space<u8> = Space::new(clock);
    let noting = |input: bool, asset: Option<usize>| Noting {
        host: 0x50,
        input,
        asset,
        exec: 6,
        place: "ps t0+0 srv",
    };
    let place = |sp: &mut Space<u8>, frame: u64, input: bool, asset| {
        let asked_for = ask(64, frame);
        sp.texture_room(
            terms(false),
            2,
            asked_for,
            noting(input, asset),
            |_| Some(1),
            &t,
        )
    };
    let by_six = |asset: bool| Some((6, "ps t0+0 srv".to_owned(), asset));
    assert!(place(&mut sp, 1, true, None).is_ok());
    assert_eq!(sp.earlier(1, 0x50, None, true), by_six(false));
    // An output copy makes the input one to copy again.
    assert!(place(&mut sp, 1, false, None).is_ok());
    assert_eq!(sp.earlier(1, 0x50, None, true), None);
    assert_eq!(place(&mut sp, 1, true, None), Err(Denied::Cap));
    // The next frame: the cap and the inputs start again; an asset stays.
    assert!(place(&mut sp, 2, true, Some(0x9)).is_ok());
    sp.turn(3);
    assert_eq!(sp.earlier(3, 0x50, None, true), None);
    assert_eq!(sp.earlier(3, 0x50, Some(0x9), false), by_six(true));
    // Constant views have a cap of their own.
    assert_eq!(
        [3, 3, 3, 4].map(|f| sp.count_const(f, 2)),
        [true, true, false, true]
    );
}

#[test]
fn refusals_name_their_counter_and_words() {
    let all = [
        (
            Denied::Cap,
            "the frame's copies were at the cap",
            Tally::AtCap,
        ),
        (
            Denied::Frozen,
            "the ring was being saved",
            Tally::WhileSaving,
        ),
        (
            Denied::Dropped("the writer was behind"),
            "the writer was behind",
            Tally::DroppedWithFrame,
        ),
        (Denied::Room("no ring"), "no ring", Tally::NoRoom),
    ];
    for (r, why, counter) in all {
        assert_eq!((r.why(), r.tally() as usize), (why, counter as usize));
    }
}

// The flash detector.

#[test]
fn a_block_that_jumps_for_one_frame_is_a_flash() {
    let mut d = Detector::default();
    assert_eq!(d.push(1, vec![0.5, 0.5]), None);
    assert_eq!(d.push(2, vec![0.6, 0.52]), None);
    let (frame, flashing, score) = d.push(3, vec![0.5, 0.5]).unwrap();
    assert_eq!((frame, flashing), (2, 1));
    assert!((score - 0.1).abs() < 1e-6);
    // A gap in the frames starts the history again.
    assert_eq!(d.push(5, vec![0.5, 0.5]), None);
    assert_eq!(d.push(6, vec![0.5, 0.5]), None);
    assert_eq!(d.push(7, vec![0.5, 0.5]), Some((6, 0, 0.0)));
    // Neighbours that disagree are not compared.
    let mut d = Detector::default();
    d.push(1, vec![0.5]);
    d.push(2, vec![0.9]);
    assert_eq!(d.push(3, vec![0.6]), Some((2, 0, 0.0)));
}

#[test]
fn block_means_average_bands_of_four_rows() {
    // Two texels a row (R8G8B8A8): left white, right black.
    let step = 512;
    let mut read = vec![0u8; step * 36];
    for row_no in 0..36 {
        read[row_no * step..][..4].copy_from_slice(&[255, 255, 255, 255]);
    }
    let means = block_means(&read, step, 2, 28, 4);
    assert_eq!(means.len(), 9 * 32);
    assert_eq!(means[0], 1.0);
    assert_eq!(means[16], 0.0);
    assert_eq!(means[1], 0.0, "a column no texel falls in");
}
