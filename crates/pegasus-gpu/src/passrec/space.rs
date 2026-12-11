//! Room on the card for the copies: the ring, the continuous recording's
//! pool of read-back chunks, and the per-frame caps. Only bookkeeping is
//! here; the buffers are made by the caller (`B` is a buffer on the card,
//! or anything in tests).

use std::collections::HashMap;
use std::path::PathBuf;

use super::records::Spot;
use super::settings::{ALIGN, GIVE_UP};
use super::tally::{Tallies, Tally};

/// The ring: one buffer whose copies are written as a stream that wraps.
pub(super) struct Ring<B> {
    pub(super) buffer: B,
    pub(super) cap: u64,
    /// The stream position after the last copy.
    pub(super) head: u64,
}

/// A copy in a pool chunk.
pub(super) struct Entry {
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) recorded_at: u64,
    /// The file name after the frame's `f<n>-`, and the `PRB1` words when
    /// the copy is of a texture.
    pub(super) tail: String,
    pub(super) head: Option<[u32; 5]>,
    /// Set at the list's submission: its ordinal, and the copy's name in
    /// the session's folder.
    pub(super) sent_as: Option<u64>,
    pub(super) path: Option<PathBuf>,
    /// Its frame's copies were dropped.
    pub(super) dropped: bool,
}

pub(super) struct Chunk<B> {
    pub(super) buffer: B,
    pub(super) used: u64,
    /// Taken from the free chunks and not given back yet.
    pub(super) busy: bool,
    /// The present it was sealed at; nothing goes in after.
    pub(super) sealed: Option<u64>,
    /// The writer has it.
    pub(super) writing: bool,
    pub(super) entries: Vec<Entry>,
}

/// Why a copy got no room. Its words go into the index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Denied {
    /// The frame's texture copies were at their cap.
    Cap,
    /// The ring was being read back.
    Frozen,
    /// Continuous recording dropped the frame's copies.
    Dropped(&'static str),
    /// No room of the right kind.
    Room(&'static str),
}

impl Denied {
    /// The words the index gives.
    pub(super) fn why(self) -> &'static str {
        match self {
            Denied::Cap => "the frame's copies were at the cap",
            Denied::Frozen => "the ring was being saved",
            Denied::Dropped(why) | Denied::Room(why) => why,
        }
    }

    /// The counter of a refused texture copy.
    pub(super) fn tally(self) -> Tally {
        match self {
            Denied::Cap => Tally::AtCap,
            Denied::Frozen => Tally::WhileSaving,
            Denied::Dropped(_) => Tally::DroppedWithFrame,
            Denied::Room(_) => Tally::NoRoom,
        }
    }
}

const FRAME_DROPPED: Denied = Denied::Dropped("the frame's copies were dropped");
const WRITER_BEHIND: Denied = Denied::Dropped("the writer was behind");
const POOL_EMPTY: Denied = Denied::Dropped("the pool was empty");

/// What a copy asks for.
pub(super) struct Ask {
    pub(super) len: u64,
    /// The frame it is recorded for.
    pub(super) recorded_at: u64,
    pub(super) tail: String,
    pub(super) head: Option<[u32; 5]>,
}

/// The settings and the state a placement depends on.
#[derive(Clone, Copy)]
pub(super) struct Terms {
    pub(super) ring: u64,
    pub(super) chunk: u64,
    pub(super) backlog: u64,
    /// Copies go to the pool, not the ring.
    pub(super) continuous: bool,
    /// Bytes waiting in the writer's queue.
    pub(super) queued: u64,
}

/// A texture copy's own part of a placement: what the per-frame input rule
/// and the session's asset rule note once it has room.
pub(super) struct Noting<'a> {
    pub(super) host: usize,
    pub(super) input: bool,
    /// The title's resource, for a texture the title fills while continuous
    /// recording is on.
    pub(super) asset: Option<usize>,
    pub(super) exec: u64,
    pub(super) place: &'a str,
}

pub(super) struct Space<B> {
    /// The present count now (`crate::queue::presented` outside tests).
    clock: fn() -> u64,
    /// The frame (as recorded) the per-frame caps and inputs belong to.
    frame: u64,
    textures_now: u32,
    constants_now: u32,
    /// Our textures copied as inputs this frame: the execution and place.
    copied_in: HashMap<usize, (u64, String)>,
    ring: Option<Ring<B>>,
    /// Making the ring failed once; it is not tried again.
    no_ring: bool,
    pub(super) frozen: bool,
    pub(super) chunks: Vec<Chunk<B>>,
    /// The chunk copies go into now.
    filling: Option<usize>,
    /// The current frame's continuous copies are dropped.
    dropping: bool,
    /// Frames (as recorded) whose continuous copies were dropped.
    pub(super) dropped: Vec<u64>,
    /// Textures the title fills, copied this session: by (resource, our
    /// texture), the execution and place.
    filled_by_title: HashMap<(usize, usize), (u64, String)>,
}

impl<B: Clone> Space<B> {
    pub(super) fn new(clock: fn() -> u64) -> Space<B> {
        Space {
            clock,
            frame: 0,
            textures_now: 0,
            constants_now: 0,
            copied_in: HashMap::new(),
            ring: None,
            no_ring: false,
            frozen: false,
            chunks: Vec::new(),
            filling: None,
            dropping: false,
            dropped: Vec::new(),
            filled_by_title: HashMap::new(),
        }
    }

    /// The caps, the inputs and the chunk in use are per frame: a newer
    /// `frame` starts them again. A thread still recording for an older
    /// frame (lists straddle a present) counts into the newer one.
    pub(super) fn turn(&mut self, frame: u64) {
        if frame <= self.frame {
            return;
        }
        self.frame = frame;
        (self.textures_now, self.constants_now) = (0, 0);
        self.copied_in.clear();
        self.dropping = false;
        self.seal();
    }

    /// The chunk in use takes no more copies.
    pub(super) fn seal(&mut self) {
        if let Some(open) = self.filling.take() {
            self.chunks[open].sealed = Some((self.clock)());
        }
    }

    /// An earlier copy that stands for this one: this session's copy of a
    /// texture the title fills (`asset`: the resource), or this frame's
    /// copy of an input. Whether it was the asset's.
    pub(super) fn earlier(
        &mut self,
        frame: u64,
        host: usize,
        asset: Option<usize>,
        input: bool,
    ) -> Option<(u64, String, bool)> {
        self.turn(frame);
        let by_title = asset.and_then(|title| self.filled_by_title.get(&(title, host)));
        if let Some((by, at)) = by_title {
            return Some((*by, at.clone(), true));
        }
        let as_input = self.copied_in.get(&host).filter(|_| input);
        as_input.map(|(by, at)| (*by, at.clone(), false))
    }

    /// A constant view of the frame, if under `cap`.
    pub(super) fn count_const(&mut self, frame: u64, cap: u32) -> bool {
        self.turn(frame);
        let under = self.constants_now < cap;
        if under {
            self.constants_now += 1;
        }
        under
    }

    /// Room for a texture copy under the frame's cap of `cap` copies, and
    /// the notes the input and asset rules keep of it.
    pub(super) fn texture_room(
        &mut self,
        terms: Terms,
        cap: u32,
        wanted: Ask,
        noting: Noting<'_>,
        make_ring: impl FnOnce(u64) -> Option<B>,
        tally: &Tallies,
    ) -> Result<(B, u64, Spot), Denied> {
        self.turn(wanted.recorded_at);
        if self.textures_now >= cap {
            return Err(Denied::Cap);
        }
        let granted = self.room(terms, wanted, make_ring, tally)?;
        self.textures_now += 1;
        let note = || (noting.exec, noting.place.to_owned());
        // A texture copied after a watched execution wrote it is an input
        // to copy again.
        if noting.input {
            self.copied_in.insert(noting.host, note());
        } else {
            self.copied_in.remove(&noting.host);
        }
        if let Some(title) = noting.asset {
            self.filled_by_title.insert((title, noting.host), note());
        }
        Ok(granted)
    }

    /// Room for `wanted.len` bytes: in the pool's chunk in use while
    /// continuous recording is on, else in the ring (made at the first use
    /// with `make_ring`). The buffer, the byte the copy goes to in it, and
    /// where that is.
    pub(super) fn room(
        &mut self,
        terms: Terms,
        wanted: Ask,
        make_ring: impl FnOnce(u64) -> Option<B>,
        tally: &Tallies,
    ) -> Result<(B, u64, Spot), Denied> {
        if self.frozen {
            return Err(Denied::Frozen);
        }
        match terms.continuous {
            true => self.pool_room(terms, wanted, tally),
            false => self.ring_room(terms, wanted.len, make_ring, tally),
        }
    }

    fn pool_room(
        &mut self,
        terms: Terms,
        wanted: Ask,
        tally: &Tallies,
    ) -> Result<(B, u64, Spot), Denied> {
        if self.dropping {
            return Err(FRAME_DROPPED);
        }
        if wanted.len > terms.chunk {
            return Err(Denied::Room("larger than a chunk of the pool"));
        }
        let behind = self.waiting() + terms.queued > terms.backlog;
        let fits = self.filling.is_some_and(|open| {
            self.chunks[open].used.next_multiple_of(ALIGN) + wanted.len <= terms.chunk
        });
        if fits && behind {
            self.drop_frame(wanted.recorded_at, tally);
            return Err(WRITER_BEHIND);
        }
        if !fits {
            self.seal();
            let free = match behind {
                true => None,
                false => self.chunks.iter().position(|c| !c.busy),
            };
            let Some(free) = free else {
                self.drop_frame(wanted.recorded_at, tally);
                return Err(if behind { WRITER_BEHIND } else { POOL_EMPTY });
            };
            let taken = &mut self.chunks[free];
            (taken.busy, taken.used) = (true, 0);
            self.filling = Some(free);
        }
        let chunk_no = self.filling.ok_or(Denied::Room("no chunk"))?;
        let chunk = &mut self.chunks[chunk_no];
        let start = chunk.used.next_multiple_of(ALIGN);
        chunk.used = start + wanted.len;
        chunk.entries.push(Entry {
            offset: start,
            len: wanted.len,
            recorded_at: wanted.recorded_at,
            tail: wanted.tail,
            head: wanted.head,
            sent_as: None,
            path: None,
            dropped: false,
        });
        Ok((chunk.buffer.clone(), start, Spot::Pool { chunk_no, start }))
    }

    fn ring_room(
        &mut self,
        terms: Terms,
        bytes: u64,
        make_ring: impl FnOnce(u64) -> Option<B>,
        tally: &Tallies,
    ) -> Result<(B, u64, Spot), Denied> {
        if self.ring.is_none() && !self.no_ring {
            match make_ring(terms.ring) {
                Some(buffer) => {
                    self.ring = Some(Ring {
                        buffer,
                        cap: terms.ring,
                        head: 0,
                    })
                }
                None => {
                    self.no_ring = true;
                    tracing::warn!(
                        "pass recorder: no ring of {} MiB on the card; nothing is recorded into it",
                        terms.ring >> 20
                    );
                }
            }
        }
        let Some(ring) = self.ring.as_mut() else {
            return Err(Denied::Room("no ring"));
        };
        let lap = ring.cap;
        if bytes > lap / 2 {
            return Err(Denied::Room("larger than half the ring"));
        }
        // A copy does not straddle the ring's end: it moves to the start of
        // the next lap.
        let aligned = ring.head.next_multiple_of(ALIGN);
        let at = match aligned % lap + bytes > lap {
            true => aligned.next_multiple_of(lap),
            false => aligned,
        };
        ring.head = at + bytes;
        tally.add(Tally::RingBytes, bytes);
        Ok((ring.buffer.clone(), at % lap, Spot::Ring { at, bytes }))
    }

    /// Continuous recording drops the copies of the frame recorded as
    /// `recorded_at`, those in chunks already and those to come.
    fn drop_frame(&mut self, recorded_at: u64, tally: &Tallies) {
        self.dropping = true;
        if !self.dropped.contains(&recorded_at) {
            self.dropped.push(recorded_at);
            tally.bump(Tally::FramesDropped);
        }
        let busy = self.chunks.iter_mut().filter(|c| c.busy);
        for entry in busy.flat_map(|c| c.entries.iter_mut()) {
            if entry.recorded_at == recorded_at {
                entry.dropped = true;
            }
        }
    }

    /// Bytes in sealed chunks the writer has not given back.
    pub(super) fn waiting(&self) -> u64 {
        self.chunks
            .iter()
            .filter(|c| c.busy && c.sealed.is_some())
            .map(|c| c.used)
            .sum()
    }

    /// At a list's submission as `sent_as`: a pool copy learns it and its
    /// file name (`name` of the copy's tail).
    pub(super) fn submitted(
        &mut self,
        spot: Spot,
        sent_as: u64,
        name: impl FnOnce(&str) -> PathBuf,
    ) {
        let Spot::Pool { chunk_no, start } = spot else {
            return;
        };
        let Some(c) = self.chunks.get_mut(chunk_no) else {
            return;
        };
        if let Some(entry) = c.entries.iter_mut().find(|e| e.offset == start) {
            entry.sent_as = Some(sent_as);
            entry.path = Some(name(&entry.tail));
        }
    }

    /// The sealed chunks whose copies have all run on the card (submission
    /// ordinals up to `finished`), or whose lists were given up [`GIVE_UP`]
    /// presents after sealing (`now` presents): taken for writing, each
    /// with its index, buffer, bytes used and copies.
    pub(super) fn ready(&mut self, finished: u64, now: u64) -> Vec<(usize, B, u64, Vec<Entry>)> {
        let mut out = Vec::new();
        for (chunk_no, c) in self.chunks.iter_mut().enumerate() {
            let Some(sealed_at) = c.sealed else { continue };
            if !c.busy || c.writing {
                continue;
            }
            let abandoned = now > sealed_at + GIVE_UP;
            // A dropped copy still belongs to the card until its list ran.
            let ran = |e: &Entry| match e.sent_as {
                Some(o) => o <= finished,
                None => abandoned,
            };
            if c.entries.iter().all(ran) {
                c.writing = true;
                out.push((
                    chunk_no,
                    c.buffer.clone(),
                    c.used,
                    std::mem::take(&mut c.entries),
                ));
            }
        }
        out
    }

    /// A chunk written: free again.
    pub(super) fn give_back(&mut self, chunk_no: usize) {
        let c = &mut self.chunks[chunk_no];
        c.used = 0;
        c.busy = false;
        c.sealed = None;
        c.writing = false;
    }

    /// Continuous recording starts: the pool grown to `want` chunks with
    /// `make` (as far as it can), the session's notes cleared. The chunks.
    pub(super) fn open_pool(&mut self, want: usize, mut make: impl FnMut() -> Option<B>) -> usize {
        while self.chunks.len() < want {
            let Some(buffer) = make() else { break };
            self.chunks.push(Chunk {
                buffer,
                used: 0,
                busy: false,
                sealed: None,
                writing: false,
                entries: Vec::new(),
            });
        }
        self.filled_by_title.clear();
        self.dropped.clear();
        self.dropping = false;
        self.chunks.len()
    }

    /// Freezes the ring for a save (no copy goes in until `frozen` is
    /// cleared): its buffer, stream head and size, or none without a ring.
    pub(super) fn freeze(&mut self) -> Option<(B, u64, u64)> {
        self.frozen = true;
        let ring = self.ring.as_ref()?;
        Some((ring.buffer.clone(), ring.head, ring.cap))
    }
}
