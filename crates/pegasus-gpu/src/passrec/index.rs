//! The text files of a record folder: `index.txt`, and the constants pack
//! with its lines of `packs.txt`.

use std::fmt::Write as _;

use super::records::{Exec, Fate, Frame, Spot};
use super::settings::Watch;

/// The head of an index file: what kind of record, why it was made, and
/// the programs watched.
pub(super) struct Heading<'a> {
    pub(super) kind: &'a str,
    pub(super) reason: &'a str,
    pub(super) programs: &'a [Watch],
}

/// Where a copy's bytes ended up, for the index. `valid` (the ring's saves)
/// says whether a ring position still holds its copy; `dropped` (continuous
/// recording) lists the frames, as recorded, whose copies were dropped.
struct Fates<'a> {
    valid: Option<&'a dyn Fn(u64) -> bool>,
    dropped: &'a [u64],
}

const DROPPED: &str = "- dropped (the frame's copies were dropped)";
const LOST: &str =
    "- lost (overwritten in the ring, or recorded for continuous recording that had ended)";
const UNREADABLE: &str = "- (not readable)";

impl Fates<'_> {
    /// The copy's file in the folder, or a `-` and why there is none.
    fn name(&self, exec: &Exec, spot: Spot, tail: &str) -> String {
        if self.dropped.contains(&exec.recorded_at) {
            return DROPPED.to_owned();
        }
        let kept = match (spot, self.valid) {
            (_, None) => true,
            (Spot::Ring { at, .. }, Some(still_there)) => still_there(at),
            // Recorded for continuous recording that ended before the list
            // went in: never written.
            (Spot::Pool { .. }, Some(_)) => false,
        };
        match kept {
            true => format!("f{}-{tail}", exec.frame),
            false => LOST.to_owned(),
        }
    }
}

/// The index text of `frames`, with `heading` first when given.
pub(super) fn index(
    frames: &[Frame],
    heading: Option<Heading<'_>>,
    valid: Option<&dyn Fn(u64) -> bool>,
    dropped: &[u64],
) -> String {
    let mut text = String::new();
    if let Some(h) = heading {
        head(&mut text, &h);
    }
    let fates = Fates { valid, dropped };
    for each in frames {
        frame_lines(&mut text, each, &fates);
    }
    text
}

fn head(text: &mut String, h: &Heading<'_>) {
    let watched: Vec<String> = h.programs.iter().map(Watch::label).collect();
    let _ = writeln!(text, "# pass record: {}; {}", h.kind, h.reason);
    let _ = writeln!(text, "# watched: {}", watched.join(" "));
    text.push_str(
        "# lines: frame <n> flips <ordinals> present <ordinal> host-present <ordinal>; exec <id> frame <n> \
         submission <ordinal> list-in-submission <k> list <id> pos <p> recorded-at-frame <n> program \
         <stage:hash,...> what <command> (a clear by the title: program clear:<title resource>, what its value); \
         copy (file <name>|same-as exec <id> place <place>|refused <why>) role in|out place <place> resource \
         <title> host <host texture> format <texture format> footprint <format> size <w>x<h>x<d> box \
         <x>,<y>,<w>,<h> pitch <p> rows <r> state <hex>; constants place <place> address <hex> bytes <kept> view \
         <size> bind <file|-> submission <file|-> card (<file>|- <why>); counted <program> <count> submissions \
         <first>..<last>\n",
    );
    text.push_str(
        "# files: a name that is no file of the folder is a line of packs.txt: <name> <file> <first byte> \
         <bytes>, and for a texture <box w> <box h> <footprint format> <pitch> <rows>\n",
    );
}

/// An ordinal, or `-` for none.
fn or_dash(ordinal: Option<u64>) -> String {
    ordinal.map_or_else(|| String::from("-"), |n| n.to_string())
}

fn frame_lines(text: &mut String, fr: &Frame, fates: &Fates<'_>) {
    let mut flips = String::new();
    for (i, ordinal) in fr.flips.iter().enumerate() {
        let comma = if i == 0 { "" } else { "," };
        let _ = write!(flips, "{comma}{ordinal}");
    }
    if flips.is_empty() {
        flips.push('-');
    }
    let _ = writeln!(
        text,
        "frame {} flips {flips} present {} host-present {}",
        fr.number,
        or_dash(fr.title_present),
        or_dash(fr.after_host)
    );
    let mut by_submission: Vec<&Exec> = fr.execs.iter().collect();
    by_submission.sort_by_key(|run| (run.sent_as, run.list_no, run.nth));
    for run in by_submission {
        exec_lines(text, run, fates);
    }
    for tally in &fr.counted {
        let _ = writeln!(
            text,
            "counted {} {} submissions {}..{}",
            tally.name, tally.times, tally.first, tally.last
        );
    }
}

fn exec_lines(text: &mut String, run: &Exec, fates: &Fates<'_>) {
    let _ = writeln!(
        text,
        "exec {} frame {} submission {} list-in-submission {} list {} pos {} recorded-at-frame {} program {} \
         what {}",
        run.id,
        run.frame,
        run.sent_as,
        run.list_no,
        run.list_id,
        run.nth,
        run.recorded_at,
        run.name,
        run.words
    );
    for tc in &run.textures {
        let source = match &tc.fate {
            Fate::Copied(spot) => {
                let file = fates.name(run, *spot, &tc.file_tail(run.id));
                match file.starts_with('-') {
                    true => file,
                    false => format!("file {file}"),
                }
            }
            Fate::Earlier { by, at } => format!("same-as exec {by} place {at}"),
            Fate::Declined(why) => format!("refused {why}"),
        };
        let [w, h, d] = tc.size;
        let [x, y, bw, bh] = tc.area;
        let _ = writeln!(
            text,
            "  copy {source} role {} place {} resource {:#x} host {:#x} format {} footprint {} size {w}x{h}x{d} \
             box {x},{y},{bw},{bh} pitch {} rows {} state {:#x}",
            tc.side,
            tc.at,
            tc.title,
            tc.ours,
            tc.format,
            tc.laid_format,
            tc.row_pitch,
            tc.row_total,
            tc.state
        );
    }
    for (slot_no, cv) in run.constants.iter().enumerate() {
        let card = match cv.card {
            Ok(spot) => fates.name(run, spot, &card_tail(run.id, slot_no)),
            Err(reason) => format!("- {reason}"),
        };
        let bind = match cv.at_bind.is_empty() {
            true => UNREADABLE.to_owned(),
            false => const_file(run, slot_no, "bind"),
        };
        let submit = match cv.at_submit {
            Some(_) => const_file(run, slot_no, "submit"),
            None => UNREADABLE.to_owned(),
        };
        let _ = writeln!(
            text,
            "  constants place {} address {:#x} bytes {} view {} bind {bind} submission {submit} card {card}",
            cv.at, cv.address, cv.kept, cv.view
        );
    }
}

/// The name of the card's copy of constant view `slot_no` of execution
/// `exec_id`, after the frame's `f<n>-`.
pub(super) fn card_tail(exec_id: u64, slot_no: usize) -> String {
    format!("e{exec_id}-c{slot_no}-card.bin")
}

/// The name of the title's bytes of constant view `slot_no` of `run`, at
/// the bind or at the submission.
fn const_file(run: &Exec, slot_no: usize, when: &str) -> String {
    format!("f{}-e{}-c{slot_no}-{when}.bin", run.frame, run.id)
}

/// The title's constant bytes of frame `fr`'s executions (at the bind and
/// at the submission) packed into one file: its name, its bytes and its
/// lines of `packs.txt` (`<name> <file> <first byte> <bytes>`). None for
/// none.
pub(super) fn constant_pack(fr: &Frame) -> Option<(String, Vec<u8>, String)> {
    let file = format!("f{}-consts.bin", fr.number);
    let mut packed: Vec<u8> = Vec::new();
    let mut listing = String::new();
    for run in &fr.execs {
        for (slot_no, cv) in run.constants.iter().enumerate() {
            let parts = [
                ("bind", Some(&cv.at_bind).filter(|b| !b.is_empty())),
                ("submit", cv.at_submit.as_ref()),
            ];
            for (when, held) in parts {
                let Some(held) = held else { continue };
                let name = const_file(run, slot_no, when);
                let _ = writeln!(listing, "{name} {file} {} {}", packed.len(), held.len());
                packed.extend_from_slice(held);
            }
        }
    }
    (!packed.is_empty()).then_some((file, packed, listing))
}
