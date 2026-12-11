//! Diagnostics: table entries that draws read as null views, and how
//! buffer views are made.
//!
//! A placed texture view (device call 0x230, no resource object) takes its
//! host view either from `crate::texevents`' registry or, at an object's
//! memory, from the resource `crate::resource::texture_at` makes for it.
//! Both can leave the host slot null. Each stage bind (the stage of a draw
//! or dispatch whose tables get made) counts the entries it reads that hold
//! such a null view, by reason and by the stage's program (its hash, as the
//! drop lines name programs), and logs the first few in full. Buffer views
//! read as null are counted the same way under their own reasons on a line
//! of their own, as are buffer views read through raw handles that the host
//! has as structured ([`MISMATCH`]).
//!
//! Apart from what is read, every path that makes buffer views (title slots
//! as the title writes them, title slots made for a draw, the views of a
//! stage's lists, root views) counts the views it made by how, and the ones
//! it made null by path and reason.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    fmt::Write,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

use crate::descriptor::{View, host::buffer_null_notes};

// Why a placed texture view's host slot shows nothing; 0 means it shows
// its texture. Codes 1 to 9 are textures', and buffer views' codes
// (`buffer_null`) follow from 10.

/// The registry has nothing at the view's address.
pub(crate) const NULL_NO_RECORD: u8 = 1;
/// The registry's entry there has another description.
pub(crate) const OTHER_DESC: u8 = NULL_NO_RECORD + 1;
/// The view names address 0 (a mip slot's texture before its levels).
pub(crate) const NO_MEMORY: u8 = OTHER_DESC + 1;
/// The host will not make the view (levels, slices or format).
pub(crate) const REFUSED: u8 = NO_MEMORY + 1;
/// Made, but its texture's first copy has not been drained yet; that comes
/// before the list runs.
pub(crate) const NOT_FILLED: u8 = REFUSED + 1;
/// At an object's memory: no resource made at the address, a resource
/// with no host texture, or a view the host will not make.
pub(crate) const OLD_NO_RESOURCE: u8 = NOT_FILLED + 1;
pub(crate) const OLD_NO_HOST: u8 = OLD_NO_RESOURCE + 1;
pub(crate) const OLD_REFUSED: u8 = OLD_NO_HOST + 1;
/// The registry again: a mip handle's view before the handle has a
/// texture (its creation view, `crate::mips`). It stays null until the
/// title next writes a view for it, and no draw reads it before that.
pub(crate) const CREATION: u8 = OLD_REFUSED + 1;
/// Where buffer views' codes start.
const BUF_FIRST: u8 = buffer_null_notes::NO_COPY;
const _: () = assert!(CREATION + 1 == BUF_FIRST);
/// Not a null: a structured view whose bytes do not start on a 16-byte
/// boundary of its host copy, made structured. Translated shaders read
/// untyped buffers through raw handles, and D3D12 leaves a raw read of a
/// structured view undefined. No view is actually made that way: such a
/// view is made raw from the 16 bytes at or below its start
/// (`crate::descriptor::host` `raw_window`), and this counts it.
pub(crate) const MISMATCH: u8 = buffer_null_notes::STRUCTURED_OFF_16;
/// Codes kept, the last of them standing for any higher one.
const REASONS: usize = buffer_null_notes::ROOT_OFF_16 as usize + 1;

/// The words for a code.
fn words(code: u8) -> &'static str {
    match code {
        0 => "",
        NULL_NO_RECORD => "nothing in the registry",
        OTHER_DESC => "registry entry of another description",
        NO_MEMORY => "names address 0",
        REFUSED => "the host would not make it",
        NOT_FILLED => "made, texture not copied in yet",
        OLD_NO_RESOURCE => "object memory: no resource there",
        OLD_NO_HOST => "object memory: resource without a host texture",
        OLD_REFUSED => "object memory: the host would not make it",
        CREATION => "mip handle's creation view, before its texture",
        buffer_null_notes::NO_COPY => "no host copy of the buffer",
        buffer_null_notes::OFF_ELEMENT => "off its copy's elements (given a buffer of its own)",
        buffer_null_notes::OFF_ELEMENT_NO_ALIAS => "off its copy's elements, no grid buffer to use",
        buffer_null_notes::TYPELESS => "typeless with channels narrower than 32 bits",
        buffer_null_notes::EMPTY_RANGE => "zero elements",
        buffer_null_notes::PAST_END => "no element within its copy",
        buffer_null_notes::RAW_REFUSED => "raw view the host would not make",
        buffer_null_notes::REFUSED => "the host would not take its format or stride",
        buffer_null_notes::NOT_WRITABLE => "unordered view of a copy that cannot be written",
        buffer_null_notes::STRUCTURED_OFF_16 => "structured off a 16-byte boundary (read as raw)",
        buffer_null_notes::ROOT_OFF_16 => {
            "root view off a 16-byte boundary, no bias in its program"
        }
        _ => "a reason not known here",
    }
}

/// The paths that make buffer views ([`path`]): title slots as the title
/// writes them (device calls, descriptor copies); title slots made for a
/// draw (its tables, and the whole heap for programs that pick buffers by
/// a computed index); views of a stage's lists (staged, or a list's single
/// slot); root views.
pub(crate) const PATH_BY_WRITE: u8 = 0;
pub(crate) const PATH_DRAW: u8 = PATH_BY_WRITE + 1;
pub(crate) const PATH_LIST: u8 = PATH_DRAW + 1;
pub(crate) const PATH_ROOT: u8 = PATH_LIST + 1;
const PATH_COUNT: usize = PATH_ROOT as usize + 1;
const PATH_WORDS: [&str; PATH_COUNT] = [
    "title slots as the title wrote them",
    "title slots made at a draw",
    "list views",
    "views bound at the root",
];

/// Buffer views made null since the last line, by path, then by code.
static NULLS_BY_PATH: [[AtomicU64; REASONS]; PATH_COUNT] =
    [const { [const { AtomicU64::new(0) }; REASONS] }; PATH_COUNT];

/// Typed buffer views made since the last line: those off an element of
/// their copy that were made on a grid buffer holding the same bytes
/// (`crate::shadow::Shadow::on_element`), all of them and those of 12-byte
/// elements; and typeless typed views made as their float format.
pub(crate) static BUFFER_VIEWS_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) const MADE_GRIDDED: usize = 0;
pub(crate) const MADE_ON_GRID_12: usize = MADE_GRIDDED + 1;
pub(crate) const MADE_AS_FLOAT: usize = MADE_ON_GRID_12 + 1;

/// Buffer views made (not null) since the last line, for shader views
/// (index 0) and unordered access views (index 1), by how:
/// - a structured view made raw from the 16 bytes at or below its start,
///   by how far it starts early (0, 4, 8 or 12 bytes; four counters from
///   [`HOW_RAW_OF_STRUCTURED`], `crate::descriptor::host` `raw_window`), and
///   the title's own raw views the same way (from [`HOW_RAW`]);
/// - a structured view left so because its bytes do not start on 16
///   ([`MISMATCH`]; there should be none, as any start on 4 is made raw);
/// - a structured view left so for its stride or size;
/// - a typed view.
pub(crate) static BUFFER_HOW: [[AtomicU64; HOWS]; 2] =
    [const { [const { AtomicU64::new(0) }; HOWS] }; 2];
/// The counters of each early start, one per 4 bytes.
const EARLY_STARTS: usize = 4;
pub(crate) const HOW_RAW_OF_STRUCTURED: usize = 0;
pub(crate) const HOW_RAW: usize = HOW_RAW_OF_STRUCTURED + EARLY_STARTS;
pub(crate) const HOW_STRUCTURED_OFF_16: usize = HOW_RAW + EARLY_STARTS;
pub(crate) const HOW_STRUCTURED_OTHER: usize = HOW_STRUCTURED_OFF_16 + 1;
pub(crate) const HOW_TYPED: usize = HOW_STRUCTURED_OTHER + 1;
const HOWS: usize = HOW_TYPED + 1;

/// The words for each counter of [`BUFFER_HOW`].
fn how_words(counter: usize) -> String {
    match counter {
        HOW_STRUCTURED_OFF_16 => "structured, off 16 bytes".to_owned(),
        HOW_STRUCTURED_OTHER => "structured (for stride or size)".to_owned(),
        HOW_TYPED => "typed".to_owned(),
        early if early < HOW_RAW => format!("structured made raw, {} early", 4 * early),
        early => format!("title's raw, {} early", 4 * (early - HOW_RAW)),
    }
}

/// A texture entry of the current stage bind that reads a null view.
struct NullEntry {
    code: u8,
    /// Its root parameter, and its dword offset in the table.
    root: u8,
    offset: u32,
    view: View,
}

/// Texture entries kept per stage bind.
const KEPT_PER_BIND: usize = 64;

thread_local! {
    /// The code of the last view this thread made (0: it shows something).
    /// Kept apart from [`NOTES`], with no destructor, as it is touched for
    /// every view made.
    static OUTCOME: Cell<u8> = const { Cell::new(0) };
    /// The path this thread makes views for now.
    static MAKING_FOR: Cell<u8> = const { Cell::new(PATH_BY_WRITE) };
}

/// What one thread has noted of its stage bind.
struct ThreadNotes {
    /// The current stage bind: its null texture entries, its null buffer
    /// entries by code, and its entries read raw through a structured view.
    textures: RefCell<Vec<NullEntry>>,
    buffers: RefCell<[u64; REASONS]>,
    mismatched: Cell<u64>,
}

thread_local! {
    static NOTES: ThreadNotes = const {
        ThreadNotes {
            textures: RefCell::new(Vec::new()),
            buffers: RefCell::new([0; REASONS]),
            mismatched: Cell::new(0),
        }
    };
}

/// The index a code is kept at.
fn reason_index(why: u8) -> usize {
    usize::from(why).min(REASONS - 1)
}

/// The view being made shows nothing, for `code` (0: it shows its texture).
pub(crate) fn made(code: u8) {
    OUTCOME.set(code);
}

/// The buffer view being made shows nothing, for `code` (a `buffer_null`
/// code): noted as [`made`] does, and counted for the path making it
/// ([`path`]).
pub(crate) fn made_null(code: u8) {
    OUTCOME.set(code);
    let path = MAKING_FOR.get();
    let path = usize::from(path).min(PATH_COUNT - 1);
    NULLS_BY_PATH[path][reason_index(code)].fetch_add(1, Relaxed);
}

/// The views this thread makes from now on are made for `making_for`.
pub(crate) fn path(making_for: u8) {
    MAKING_FOR.set(making_for);
}

/// Forgets the last outcome, before making a view whose outcome [`last`]
/// will be asked for.
pub(crate) fn forget_note() {
    made(0);
}

/// Why the view made since [`clear`] shows nothing; 0 if it shows
/// something or none was made.
pub(crate) fn last_note() -> u8 {
    OUTCOME.get()
}

/// `code` when it is a buffer view's, else 0. The list path notes only
/// buffer views; placed textures read through lists are not counted here.
pub(crate) fn buffer_why(code: u8) -> u8 {
    match code {
        BUF_FIRST.. => code,
        _ => 0,
    }
}

/// The words for `code` ([`NULL_NO_RECORD`] and the rest).
pub(crate) fn name(code: u8) -> &'static str {
    words(code)
}

/// A stage bind is about to make its tables.
pub(crate) fn start_command() {
    NOTES.with(|n| {
        n.textures.borrow_mut().clear();
        *n.buffers.borrow_mut() = [0; REASONS];
        n.mismatched.set(0);
    });
}

/// A table entry of the current stage bind (root parameter `root`, dword
/// `dword`) holds `holding`, whose host slot shows nothing for `code` (0:
/// nothing to count). A buffer view's code is counted apart from textures'
/// ([`line`]'s buffer line), for title slots and lists alike; a texture
/// entry counts only for a placed shader view of a texture.
pub(crate) fn note(code: u8, root: u8, dword: u32, holding: &View) {
    NOTES.with(|n| {
        if code == MISMATCH {
            n.mismatched.set(n.mismatched.get() + 1);
        } else if code >= BUF_FIRST {
            n.buffers.borrow_mut()[reason_index(code)] += 1;
        } else if code != 0
            && let View::Placed(false, resource, _) = holding
            && resource[0] != 1
        {
            let mut kept = n.textures.borrow_mut();
            if kept.len() < KEPT_PER_BIND {
                kept.push(NullEntry {
                    code,
                    root,
                    offset: dword,
                    view: holding.clone(),
                });
            }
        }
    });
}

/// Per-program tallies of a kind of null entry.
#[derive(Default)]
struct Tally {
    /// Entries by code, and stage binds with at least one, by code.
    per_code: [u64; REASONS],
    binds_with: [u64; REASONS],
    /// Entries by program (stage and hash), by code.
    by_program: HashMap<String, [u64; REASONS]>,
}

impl Tally {
    /// Adds one stage bind of `program` that read `counts` entries by code.
    fn add_bind(&mut self, program: String, counts: &[u64; REASONS]) {
        let of_program = self.by_program.entry(program).or_default();
        for code in 0..REASONS {
            of_program[code] += counts[code];
            self.per_code[code] += counts[code];
            self.binds_with[code] += u64::from(counts[code] != 0);
        }
    }
}

/// Null texture entries: the tally since the last line, and the entries
/// logged in full since the start, in all and per program.
#[derive(Default)]
struct Textures {
    tally: Tally,
    logged_in_all: u64,
    logged_per_program: HashMap<String, u64>,
}

static TEXTURES: Mutex<Option<Textures>> = Mutex::new(None);
/// Null buffer entries since the last line.
static BUFFERS: Mutex<Option<Tally>> = Mutex::new(None);
/// Since the last line: entries read raw through a structured view, by
/// program; root views made null, by program and code.
static MISMATCHED: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
static ROOTS: Mutex<Option<HashMap<String, [u64; REASONS]>>> = Mutex::new(None);
/// Stage binds since the last line.
static STAGE_BINDS: AtomicU64 = AtomicU64::new(0);

/// Takes `m`'s lock, taking over a poisoned one as it stands.
fn hold<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A view that a stage bind of `stage_name`'s program `shader_hash` binds as a root
/// view was just made, and made null (the outcome since [`clear`]):
/// counted for the program.
pub(crate) fn root_made(stage_name: &str, shader_hash: &str) {
    let code = last_note();
    if code < BUF_FIRST {
        return;
    }
    let mut roots = hold(&ROOTS);
    let of_program = roots
        .get_or_insert_with(HashMap::new)
        .entry(format!("{stage_name} {shader_hash}"))
        .or_insert([0; REASONS]);
    of_program[reason_index(code)] += 1;
}

/// The texture entries logged in full at most, in all and per program.
const LOG_AT_MOST: u64 = 64;
const LOG_PER_PROGRAM: u64 = 3;

/// The stage bind has made its tables: its null entries count for the
/// program `shader_hash` of stage `stage_name`.
pub(crate) fn end(stage_name: &str, shader_hash: &str) {
    STAGE_BINDS.fetch_add(1, Relaxed);
    let (mismatched, buffers, textures) = NOTES.with(|n| {
        (
            n.mismatched.replace(0),
            std::mem::replace(&mut *n.buffers.borrow_mut(), [0; REASONS]),
            std::mem::take(&mut *n.textures.borrow_mut()),
        )
    });
    let program = || format!("{stage_name} {shader_hash}");
    if mismatched != 0 {
        *hold(&MISMATCHED)
            .get_or_insert_with(HashMap::new)
            .entry(program())
            .or_insert(0) += mismatched;
    }
    if buffers.iter().any(|&n| n != 0) {
        hold(&BUFFERS)
            .get_or_insert_with(Tally::default)
            .add_bind(program(), &buffers);
    }
    if textures.is_empty() {
        return;
    }
    let of_name = program();
    let mut counts = [0u64; REASONS];
    for seen in &textures {
        counts[reason_index(seen.code)] += 1;
    }
    let mut held = hold(&TEXTURES);
    let gathered = held.get_or_insert_with(Textures::default);
    gathered.tally.add_bind(of_name.clone(), &counts);
    let of_program = gathered
        .logged_per_program
        .entry(of_name.clone())
        .or_insert(0);
    for seen in &textures {
        if gathered.logged_in_all >= LOG_AT_MOST || *of_program >= LOG_PER_PROGRAM {
            continue;
        }
        gathered.logged_in_all += 1;
        *of_program += 1;
        if let View::Placed(_, resource, desc) = &seen.view {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let first_ten = &desc[..10];
            tracing::warn!(
                program = %of_name,
                root = seen.root,
                offset = seen.offset,
                why = words(reason_index(seen.code) as u8),
                address = format_args!("{address:#x}"),
                view = ?first_ten,
                resource = ?resource,
                "placed texture view: a draw reads one that was made null"
            );
        }
    }
}

/// `counts` by code as text, each per `per`, codes with none left out.
fn by_why(counts: &[u64; REASONS], per: f64) -> String {
    let mut text = String::new();
    let mut separator = "";
    for (code, &seen_count) in counts.iter().enumerate().skip(1) {
        if seen_count != 0 {
            let _ = write!(
                text,
                "{separator}{} {:.1}",
                words(code as u8),
                seen_count as f64 / per
            );
            separator = ", ";
        }
    }
    text
}

/// The programs of `map` with the most first (ties by name), how many
/// there are, and the first 16 as text by `describe`.
fn ranked<V>(
    map: HashMap<String, V>,
    total: impl Fn(&V) -> u64,
    describe: impl Fn(&V) -> String,
) -> (usize, String) {
    let mut all: Vec<(String, V)> = map.into_iter().collect();
    let programs = all.len();
    all.sort_unstable_by(|(a, x), (b, y)| total(y).cmp(&total(x)).then_with(|| a.cmp(b)));
    all.truncate(16);
    let shown: Vec<String> = all
        .iter()
        .map(|(program, v)| format!("{program}: {}", describe(v)))
        .collect();
    (programs, shown.join("; "))
}

/// The lines, per frame, in every report.
pub(crate) fn line(frames: f64) {
    let binds = STAGE_BINDS.swap(0, Relaxed) as f64 / frames;
    let sum = |v: &[u64; REASONS]| v.iter().sum::<u64>();
    let per_frame = |v: &[u64; REASONS]| by_why(v, frames);

    // The logged counts stay: their caps hold for the whole run.
    let textures = std::mem::take(&mut hold(&TEXTURES).get_or_insert_with(Textures::default).tally);
    let (programs, top) = ranked(textures.by_program, sum, per_frame);
    tracing::debug!(
        "  null placed texture views read by draws, per frame ({binds:.0} stage binds): entries by reason [{}]; \
         stage binds with any, by reason [{}]; by program, most first ({programs} programs) [{top}]",
        by_why(&textures.per_code, frames),
        by_why(&textures.binds_with, frames),
    );

    let buffers = hold(&BUFFERS).take().unwrap_or_default();
    let (programs, top) = ranked(buffers.by_program, sum, per_frame);
    // In the order of MADE_ON_GRID, MADE_ON_GRID_12 and MADE_AS_FLOAT.
    let [on_grid, on_grid_12, as_float]: [f64; 3] =
        std::array::from_fn(|i| BUFFER_VIEWS_MADE[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  null buffer views read by stages, per frame: entries by reason [{}]; stage binds with any, by reason \
         [{}]; by program, most first ({programs} programs) [{top}]; typed views off their copy's elements made \
         on a grid buffer {:.1} (of 12-byte elements {:.1}), typeless typed views made as their float format \
         {:.1}",
        by_why(&buffers.per_code, frames),
        by_why(&buffers.binds_with, frames),
        on_grid,
        on_grid_12,
        as_float,
    );

    let mismatched = hold(&MISMATCHED).take().unwrap_or_default();
    let raw_reads: u64 = mismatched.values().sum();
    let (programs, top) = ranked(mismatched, |&n| n, |&n| format!("{:.1}", n as f64 / frames));
    tracing::debug!(
        "  buffer views read as raw through a structured view off 16 bytes, per frame: entries {:.1}; by \
         program, most first ({programs} programs) [{top}]",
        raw_reads as f64 / frames,
    );

    let hows = |unordered: usize| -> String {
        let listed: Vec<String> = BUFFER_HOW[unordered]
            .iter()
            .enumerate()
            .map(|(how, n)| {
                format!(
                    "{} {:.1}",
                    how_words(how),
                    n.swap(0, Relaxed) as f64 / frames
                )
            })
            .collect();
        listed.join(", ")
    };
    let shader = hows(0);
    let unordered = hows(1);
    let by_path: Vec<String> = NULLS_BY_PATH
        .iter()
        .zip(PATH_WORDS)
        .map(|(counters, words)| {
            let counts: [u64; REASONS] = std::array::from_fn(|i| counters[i].swap(0, Relaxed));
            format!("{words} [{}]", by_why(&counts, frames))
        })
        .collect();
    let roots = hold(&ROOTS).take().unwrap_or_default();
    let (programs, top) = ranked(roots, sum, per_frame);
    tracing::debug!(
        "  buffer views made per frame, by how: shader views [{shader}]; unordered access views [{unordered}]; \
         made null, by path and reason: {}; root views made null, by program ({programs} programs) [{top}]",
        by_path.join("; "),
    );
}

#[cfg(test)]
mod pinned {
    //! Pinned against the code before the rewrite. The tallies are read
    //! per program, under a program name no other test uses.
    use super::*;

    #[test]
    fn codes_paths_and_hows() {
        assert_eq!(
            (NULL_NO_RECORD, OTHER_DESC, NO_MEMORY, REFUSED, NOT_FILLED),
            (1, 2, 3, 4, 5)
        );
        assert_eq!(
            (OLD_NO_RESOURCE, OLD_NO_HOST, OLD_REFUSED, CREATION),
            (6, 7, 8, 9)
        );
        assert_eq!((BUF_FIRST, MISMATCH), (10, 19));
        assert_eq!(
            (PATH_BY_WRITE, PATH_DRAW, PATH_LIST, PATH_ROOT),
            (0, 1, 2, 3)
        );
        assert_eq!(
            (
                HOW_RAW_OF_STRUCTURED,
                HOW_RAW,
                HOW_STRUCTURED_OFF_16,
                HOW_STRUCTURED_OTHER,
                HOW_TYPED
            ),
            (0, 4, 8, 9, 10)
        );
        assert_eq!((MADE_GRIDDED, MADE_ON_GRID_12, MADE_AS_FLOAT), (0, 1, 2));
        assert_eq!(name(0), "");
        let unknown = name(21);
        assert_eq!(name(255), unknown);
        let mut seen = std::collections::HashSet::new();
        for why in 1..=20 {
            assert!(!name(why).is_empty() && name(why) != unknown, "why {why}");
            assert!(seen.insert(name(why)), "why {why} has another's words");
        }
        for why in 0..=255u8 {
            assert_eq!(buffer_why(why), if why >= 10 { why } else { 0 });
        }
    }

    #[test]
    fn the_last_outcome_is_the_threads() {
        forget_note();
        assert_eq!(last_note(), 0);
        made(NULL_NO_RECORD);
        assert_eq!(last_note(), 1);
        forget_note();
        assert_eq!(last_note(), 0);
        path(PATH_ROOT);
        made_null(17);
        assert_eq!(last_note(), 17);
        path(PATH_BY_WRITE);
        forget_note();
    }

    fn texture_counts(program: &str) -> Vec<(usize, u64)> {
        let t = TEXTURES.lock().unwrap();
        let counts = t.as_ref().unwrap().tally.by_program[program];
        (0..REASONS)
            .filter(|&w| counts[w] != 0)
            .map(|w| (w, counts[w]))
            .collect()
    }

    fn buffer_counts(program: &str) -> Vec<(usize, u64)> {
        let t = BUFFERS.lock().unwrap();
        let counts = t.as_ref().unwrap().by_program[program];
        (0..REASONS)
            .filter(|&w| counts[w] != 0)
            .map(|w| (w, counts[w]))
            .collect()
    }

    #[test]
    fn a_stage_binds_nulls_are_counted_for_its_program() {
        let texture = View::Placed(false, [2; 14], [0; 16]);
        let unordered = View::Placed(true, [2; 14], [0; 16]);
        let of_buffer = View::Placed(false, [1; 14], [0; 16]);
        start_command();
        note(MISMATCH, 0, 0, &texture);
        note(MISMATCH, 0, 4, &of_buffer);
        note(10, 1, 4, &texture);
        note(10, 1, 8, &unordered);
        note(12, 1, 12, &texture);
        note(NULL_NO_RECORD, 2, 8, &texture);
        note(REFUSED, 2, 12, &texture);
        note(REFUSED, 2, 16, &texture);
        note(NULL_NO_RECORD, 2, 20, &unordered);
        note(NULL_NO_RECORD, 2, 24, &of_buffer);
        note(0, 2, 28, &texture);
        end("ps", "pin-nullviews-a");
        assert_eq!(texture_counts("ps pin-nullviews-a"), vec![(1, 1), (4, 2)]);
        assert_eq!(buffer_counts("ps pin-nullviews-a"), vec![(10, 2), (12, 1)]);
        let mismatched = MISMATCHED.lock().unwrap().as_ref().unwrap()["ps pin-nullviews-a"];
        assert_eq!(mismatched, 2);

        // Texture entries are kept up to 64 a bind; buffer ones are not capped.
        start_command();
        for i in 0..70 {
            note(OTHER_DESC, 0, i, &texture);
            note(16, 0, i, &texture);
        }
        end("cs", "pin-nullviews-b");
        assert_eq!(texture_counts("cs pin-nullviews-b"), vec![(2, 64)]);
        assert_eq!(buffer_counts("cs pin-nullviews-b"), vec![(16, 70)]);
    }

    #[test]
    fn root_views_made_null_are_counted_for_their_program() {
        forget_note();
        made_null(20);
        root_made("vs", "pin-nullviews-root");
        root_made("vs", "pin-nullviews-root");
        made(NOT_FILLED);
        root_made("vs", "pin-nullviews-root");
        forget_note();
        root_made("vs", "pin-nullviews-root");
        let counts = ROOTS.lock().unwrap().as_ref().unwrap()["vs pin-nullviews-root"];
        let nonzero: Vec<(usize, u64)> = (0..REASONS)
            .filter(|&w| counts[w] != 0)
            .map(|w| (w, counts[w]))
            .collect();
        assert_eq!(nonzero, vec![(20, 2)]);
    }
}
