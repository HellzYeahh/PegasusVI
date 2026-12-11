//! The recorder's counters and its report line.

use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a counter counts. The order is the order the counters are stored
/// in; the report names them in its own order.
#[derive(Clone, Copy)]
pub(super) enum Tally {
    /// Executions of a watched program.
    Watched,
    /// Of them, recorded in full, and counted only.
    Full,
    Counted,
    /// Texture copies made, and their bytes.
    Copies,
    CopyBytes,
    /// Texture copies refused: the frame's cap, no room, the ring being
    /// saved, the list had no use of the texture, a kind not copied, the
    /// frame's copies dropped.
    AtCap,
    NoRoom,
    WhileSaving,
    NoUse,
    OtherKind,
    DroppedWithFrame,
    /// Copies not made because one was made before: this frame as an input,
    /// this session as a texture the title fills.
    SameFrame,
    SameSession,
    /// Constant views read, refused at the frame's cap, cut to
    /// [`super::settings::CONST_MAX`], read on the card, not read there.
    Consts,
    ConstsCapped,
    ConstsCut,
    ReadOnCard,
    NotOnCard,
    /// Executions on lists never submitted, given up.
    NeverSubmitted,
    /// The flash detector: presents whose rows were copied, presents with
    /// no free slot.
    RowsRead,
    RowsBusy,
    /// Continuous recording: frames closed, frames whose copies were dropped,
    /// bytes handed to the writer and written, copies lost.
    FramesClosed,
    FramesDropped,
    Queued,
    WrittenBytes,
    Lost,
    /// Bytes put into the ring.
    RingBytes,
}

pub(super) const KINDS: usize = Tally::RingBytes as usize + 1;

/// The counters. One set is global; tests make their own.
pub(super) struct Tallies {
    /// Counted since the report before.
    since: [AtomicU64; KINDS],
    /// Since the start: flashes found, triggers not saved (no saves left,
    /// not re-armed, or continuous recording on), saves written.
    pub(super) flashes: AtomicU64,
    pub(super) unsaved: AtomicU64,
    pub(super) saves: AtomicU64,
    /// Bytes handed to the writer and not written yet.
    pub(super) queued: AtomicU64,
    /// The highest flash score since the last report, as f32 bits.
    best: AtomicU32,
    /// Bytes the current continuous recording has written.
    pub(super) session_written: AtomicU64,
}

impl Tallies {
    pub(super) const fn new() -> Tallies {
        Tallies {
            since: [const { AtomicU64::new(0) }; KINDS],
            flashes: AtomicU64::new(0),
            unsaved: AtomicU64::new(0),
            saves: AtomicU64::new(0),
            queued: AtomicU64::new(0),
            best: AtomicU32::new(0),
            session_written: AtomicU64::new(0),
        }
    }

    pub(super) fn add(&self, what: Tally, n: u64) {
        self.since[what as usize].fetch_add(n, Relaxed);
    }

    pub(super) fn bump(&self, what: Tally) {
        self.add(what, 1);
    }

    #[cfg(test)]
    pub(super) fn set(&self, what: usize, n: u64) {
        self.since[what].store(n, Relaxed);
    }

    #[cfg(test)]
    pub(super) fn peek(&self, what: Tally) -> u64 {
        self.since[what as usize].load(Relaxed)
    }

    /// Raises the highest score seen to `score`.
    pub(super) fn score(&self, score: f32) {
        if score > f32::from_bits(self.best.load(Relaxed)) {
            self.best.store(score.to_bits(), Relaxed);
        }
    }

    /// The counters since the last report, set back to zero.
    pub(super) fn take(&self) -> [u64; KINDS] {
        let mut out = [0; KINDS];
        for (slot, counter) in out.iter_mut().zip(&self.since) {
            *slot = counter.swap(0, Relaxed);
        }
        out
    }

    /// The highest score since the last report, set back to zero.
    pub(super) fn take_best(&self) -> f32 {
        f32::from_bits(self.best.swap(0, Relaxed))
    }
}

/// The report line's values. Shown per frame, except the totals since the
/// start, the toggle and the frames dropped (a count).
pub(super) struct Report {
    pub(super) per_kind: [u64; KINDS],
    pub(super) frames: f64,
    pub(super) best: f32,
    pub(super) triggers: [u64; 3],
    pub(super) continuous: bool,
    /// Bytes queued to the writer plus those in sealed chunks waiting for it.
    pub(super) backlog: u64,
    pub(super) ring_mib: u64,
}

impl Report {
    fn per_frame(&self, what: Tally) -> f64 {
        self.per_kind[what as usize] as f64 / self.frames
    }

    fn mib_per_frame(&self, what: Tally) -> f64 {
        self.per_frame(what) / MIB
    }
}

const MIB: f64 = (1u64 << 20) as f64;

impl fmt::Display for Report {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Tally::*;
        let p = |what| self.per_frame(what);
        write!(
            out,
            "  pass recorder, per frame: {:.1} watched executions, {:.1} in full, {:.1} counted only; ",
            p(Watched),
            p(Full),
            p(Counted)
        )?;
        write!(
            out,
            "texture copies {:.1} ({:.1} MiB), refused {:.2} at the frame's cap, {:.2} for room, {:.2} while \
             saving, {:.2} the list had no use of, {:.2} multisampled or other, {:.2} dropped with their frame; ",
            p(Copies),
            self.mib_per_frame(CopyBytes),
            p(AtCap),
            p(NoRoom),
            p(WhileSaving),
            p(NoUse),
            p(OtherKind),
            p(DroppedWithFrame)
        )?;
        write!(
            out,
            "{:.1} inputs copied before this frame, {:.1} asset textures copied before this session; ",
            p(SameFrame),
            p(SameSession)
        )?;
        write!(
            out,
            "constant ranges {:.1} ({:.2} over the cap, {:.2} cut short), {:.1} read on the card, {:.1} not; ",
            p(Consts),
            p(ConstsCapped),
            p(ConstsCut),
            p(ReadOnCard),
            p(NotOnCard)
        )?;
        write!(
            out,
            "ring {:.1} MiB a frame of {} MiB; {:.2} executions on lists never submitted; ",
            self.mib_per_frame(RingBytes),
            self.ring_mib,
            p(NeverSubmitted)
        )?;
        write!(
            out,
            "flash detector: {:.2} frames read, {:.2} with no free slot, largest score {:.3}; ",
            p(RowsRead),
            p(RowsBusy),
            self.best
        )?;
        let [flashes, unsaved, saves] = self.triggers;
        write!(
            out,
            "triggers since the start: {flashes} flashes, {unsaved} not saved, {saves} saves written; "
        )?;
        write!(
            out,
            "toggle {}: {:.2} frames closed, {} dropped, {:.1} MiB queued to the writer and {:.1} written, \
             backlog {:.1} MiB, {:.2} copies lost",
            if self.continuous { "on" } else { "off" },
            p(FramesClosed),
            self.per_kind[FramesDropped as usize],
            self.mib_per_frame(Queued),
            self.mib_per_frame(WrittenBytes),
            self.backlog as f64 / MIB,
            p(Lost)
        )
    }
}
