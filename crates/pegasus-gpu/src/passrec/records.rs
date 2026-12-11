//! What the recorder keeps of an execution and of a frame, in memory, and
//! the bookkeeping on those records that needs no card.

use std::collections::{HashMap, VecDeque};

use super::settings::{GIVE_UP, RING_FRAMES};

/// Where the bytes of a copy are on the card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Spot {
    /// At stream position `at` of the ring (the byte in the ring is
    /// `at % cap`), `bytes` long.
    Ring { at: u64, bytes: u64 },
    /// At byte `start` of chunk `chunk_no` of the continuous recording's
    /// pool.
    Pool { chunk_no: usize, start: u64 },
}

/// What became of a texture copy.
#[derive(Debug, PartialEq)]
pub(super) enum Fate {
    Copied(Spot),
    /// Not copied again: an earlier copy (this frame as an input, or this
    /// session as a texture the title fills) holds it. That copy's
    /// execution and place.
    Earlier {
        by: u64,
        at: String,
    },
    Declined(&'static str),
}

/// One texture copy of an execution.
pub(super) struct TextureCopy {
    /// `in` before the execution, `out` after it.
    pub(super) side: &'static str,
    /// Where the execution names the texture (`ps t2+0 srv`, `target 1`).
    pub(super) at: String,
    /// The title's resource and our texture for it, as addresses.
    pub(super) title: usize,
    pub(super) ours: usize,
    pub(super) format: u32,
    /// The format of the placed footprint.
    pub(super) laid_format: u32,
    /// Width, height and depth (or slices) of the texture.
    pub(super) size: [u32; 3],
    /// The part copied, in texels: left, top, width, height.
    pub(super) area: [u32; 4],
    pub(super) row_pitch: u32,
    pub(super) row_total: u32,
    /// The state the list last used the texture in.
    pub(super) state: u32,
    pub(super) fate: Fate,
}

impl TextureCopy {
    /// The copy's file name after the frame's `f<n>-`.
    pub(super) fn file_tail(&self, exec_id: u64) -> String {
        let word = file_word(&self.at);
        format!("e{exec_id}-{}-{word}.prb", self.side)
    }

    /// The five words of the copy's `PRB1` header: the part's width and
    /// height, the footprint's format, the row pitch and the rows.
    pub(super) fn prb_words(&self) -> [u32; 5] {
        let [_, _, wide, high] = self.area;
        [wide, high, self.laid_format, self.row_pitch, self.row_total]
    }
}

/// A place as a file name takes it: every character but ASCII letters and
/// digits made a `-`.
pub(super) fn file_word(at: &str) -> String {
    at.chars()
        .map(|c| match c.is_ascii_alphanumeric() {
            true => c,
            false => '-',
        })
        .collect()
}

/// One constant view an execution's tables name.
pub(super) struct ConstRange {
    /// Where the execution names it (`vs t1+0 cbv`).
    pub(super) at: String,
    pub(super) address: u64,
    /// The bytes kept, and the view's own size.
    pub(super) kept: u32,
    pub(super) view: u32,
    /// The title's bytes when the view was bound (empty: not readable), and
    /// when the list went in.
    pub(super) at_bind: Vec<u8>,
    pub(super) at_submit: Option<Vec<u8>>,
    /// The copy of the card's bytes, or why there is none.
    pub(super) card: Result<Spot, &'static str>,
}

/// A watched execution, or a clear by the title.
pub(super) struct Exec {
    pub(super) id: u64,
    /// `stage:hash` of each stage, joined by commas (`clear:<resource>`
    /// for a clear).
    pub(super) name: String,
    /// The command as recorded.
    pub(super) words: String,
    pub(super) list_id: u64,
    /// Its place among the recorded executions of its list.
    pub(super) nth: u32,
    pub(super) recorded_at: u64,
    /// Recorded while continuous recording was on.
    pub(super) continuous: bool,
    /// Known at the list's submission: the run's submission ordinal, the
    /// list's place in that submission, the frame.
    pub(super) sent_as: u64,
    pub(super) list_no: u32,
    pub(super) frame: u64,
    /// Recorded in full; else only counted.
    pub(super) whole: bool,
    pub(super) textures: Vec<TextureCopy>,
    pub(super) constants: Vec<ConstRange>,
}

impl Exec {
    /// A record not submitted yet, in full, with nothing copied.
    pub(super) fn new(
        id: u64,
        name: String,
        words: String,
        list_id: u64,
        recorded_at: u64,
    ) -> Exec {
        Exec {
            id,
            name,
            words,
            list_id,
            recorded_at,
            nth: 0,
            continuous: false,
            sent_as: 0,
            list_no: 0,
            frame: 0,
            whole: true,
            textures: Vec::new(),
            constants: Vec::new(),
        }
    }
}

/// A program's executions in a frame that were counted, not recorded.
pub(super) struct Counted {
    pub(super) name: String,
    pub(super) times: u64,
    /// The first and the last submission they were in.
    pub(super) first: u64,
    pub(super) last: u64,
}

/// One frame's records.
#[derive(Default)]
pub(super) struct Frame {
    pub(super) number: u64,
    /// The run's submission ordinal (`crate::host::started_through`) at each heap
    /// flip of the title, at its present, and once the host's present was
    /// sent too.
    pub(super) flips: Vec<u64>,
    pub(super) title_present: Option<u64>,
    pub(super) after_host: Option<u64>,
    pub(super) execs: Vec<Exec>,
    pub(super) counted: Vec<Counted>,
}

impl Frame {
    /// Adds a submitted execution: in full, or to its program's count.
    fn take(&mut self, exec: Exec, sent_as: u64) {
        if exec.whole {
            self.execs.push(exec);
            return;
        }
        match self.counted.iter_mut().find(|c| c.name == exec.name) {
            Some(tally) => {
                tally.times += 1;
                tally.last = sent_as;
            }
            None => self.counted.push(Counted {
                name: exec.name,
                times: 1,
                first: sent_as,
                last: sent_as,
            }),
        }
    }
}

/// The frames of records, in frame order: the ring's, and those of
/// continuous recording waiting to be written.
#[derive(Default)]
pub(super) struct Frames {
    pub(super) ring: VecDeque<Frame>,
    pub(super) session: VecDeque<Frame>,
}

impl Frames {
    pub(super) const fn new() -> Frames {
        Frames {
            ring: VecDeque::new(),
            session: VecDeque::new(),
        }
    }

    /// Continuous recording's frames when `continuous`, else the ring's.
    pub(super) fn side(&mut self, continuous: bool) -> &mut VecDeque<Frame> {
        if continuous {
            &mut self.session
        } else {
            &mut self.ring
        }
    }

    /// The ring keeps [`RING_FRAMES`] frames and the one in hand.
    pub(super) fn trim_ring(&mut self) {
        let over = self.ring.len().saturating_sub(RING_FRAMES + 1);
        self.ring.drain(..over);
    }

    /// Frame `number` was presented: the submission ordinals at the title's
    /// present and after the host's.
    pub(super) fn presented(&mut self, continuous: bool, number: u64, title: u64, after_host: u64) {
        let f = frame_slot(self.side(continuous), number);
        (f.title_present, f.after_host) = (Some(title), Some(after_host));
        self.trim_ring();
    }

    /// A list's executions, submitted as `sent_as` in frame `number`.
    pub(super) fn file(&mut self, execs: Vec<Exec>, number: u64, sent_as: u64) {
        for exec in execs {
            frame_slot(self.side(exec.continuous), number).take(exec, sent_as);
        }
        self.trim_ring();
    }
}

/// Frame `number` of `kept`, added in order if it is not there.
pub(super) fn frame_slot(kept: &mut VecDeque<Frame>, number: u64) -> &mut Frame {
    let index = match kept.binary_search_by_key(&number, |f| f.number) {
        Ok(found) => found,
        Err(gap) => {
            let fresh = Frame {
                number,
                ..Frame::default()
            };
            kept.insert(gap, fresh);
            gap
        }
    };
    &mut kept[index]
}

/// Whether an execution of watched entry `entry`, recorded for `frame`, is
/// one of the first `first` of that entry in the frame. `seen` holds per
/// entry the frame counted and the executions so far; a thread still
/// recording for an older frame counts into the newer one.
pub(super) fn in_full(
    seen: &mut Vec<(u64, u32)>,
    entries: usize,
    entry: usize,
    frame: u64,
    first: u32,
) -> bool {
    if seen.len() < entries {
        seen.resize(entries, (0, 0));
    }
    let (counted_frame, so_far) = &mut seen[entry];
    if *counted_frame < frame {
        (*counted_frame, *so_far) = (frame, 0);
    }
    *so_far += 1;
    *so_far <= first
}

/// Drops the executions of lists not submitted for [`GIVE_UP`] frames after
/// their last one was recorded (and lists left with none), at the present of
/// `frame`. How many were dropped.
pub(super) fn give_up(unsent: &mut HashMap<u64, Vec<Exec>>, frame: u64) -> u64 {
    let mut gone = 0;
    unsent.retain(|_, on_list| {
        let stale = match on_list.last() {
            Some(newest) => newest.recorded_at + GIVE_UP < frame,
            None => true,
        };
        if stale {
            gone += on_list.len() as u64;
        }
        !stale
    });
    gone
}

/// The list's place in submission `sent_as`: `counting` holds the
/// submission counted and its lists so far.
pub(super) fn in_submission(counting: &mut (u64, u32), sent_as: u64) -> u32 {
    let (submission, lists) = counting;
    if *submission != sent_as {
        (*submission, *lists) = (sent_as, 0);
    }
    *lists += 1;
    *lists - 1
}
