//! Saving the ring: when a trigger fires, the ring's frames are read back
//! from the card and written into a folder of their own.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;

use super::index::{Heading, card_tail, index};
use super::records::{Fate, Frame, Spot};
use super::settings::{ALIGN, MOST_SAVES, REARM, STAGING, Watch};
use super::writer::{Job, base, constant_files, send};
use super::{CONTINUOUS, FRAMES, TALLY, device, lock, with_space};
use crate::host::HostList;

/// Saves made so far and the frame from which the next may be made.
pub(super) struct Saves {
    pub(super) written: u32,
    pub(super) armed_at: u64,
}

impl Saves {
    pub(super) const fn new() -> Saves {
        Saves {
            written: 0,
            armed_at: 0,
        }
    }

    /// Whether a trigger at `frame` may save (not while continuous recording
    /// is on, at most [`MOST_SAVES`], [`REARM`] frames apart): the save's
    /// number if so.
    pub(super) fn allow(&mut self, frame: u64, continuous: bool) -> Option<u32> {
        if continuous || self.written >= MOST_SAVES || frame < self.armed_at {
            return None;
        }
        self.written += 1;
        self.armed_at = frame + REARM;
        Some(self.written)
    }
}

pub(super) static SAVES: Mutex<Saves> = Mutex::new(Saves::new());

/// A trigger at the present of `frame` (`why` says what it was), naming
/// frame `named`: the ring saved if allowed.
pub(super) fn trigger(watch: &[Watch], frame: u64, why: String, named: u64) {
    let number = lock(&SAVES).allow(frame, CONTINUOUS.load(Relaxed));
    if let Some(n) = number {
        save(watch, frame, named, n, &why);
        return;
    }
    // The first 16 are said.
    if TALLY.unsaved.fetch_add(1, Relaxed) < 16 {
        tracing::debug!(
            "pass recorder: {why}; not saved (no saves left, not re-armed, or continuous recording on)"
        );
    }
}

/// The list a save reads the ring back with, and its read-back buffer.
struct Reader {
    own: HostList,
    landing: ID3D12Resource,
}

// SAFETY: the host's D3D12 objects are free-threaded (as the host's own,
// which holds lists likewise); the list is used under `READER` alone.
unsafe impl Send for Reader {}

static READER: Mutex<Option<Reader>> = Mutex::new(None);

/// One copy to read back: its byte in the ring, its length, its file and
/// its `PRB1` words.
type Read = (u64, u64, PathBuf, Option<[u32; 5]>);

fn save(watch: &[Watch], frame: u64, named: u64, n: u32, why: &str) {
    let started = Instant::now();
    let saved: Vec<Frame> = {
        let mut book = lock(&FRAMES);
        let upto = book.ring.iter().take_while(|f| f.number <= frame).count();
        book.ring.drain(..upto).collect()
    };
    let Some((ring, head, cap)) = with_space(|sp| sp.freeze()) else {
        with_space(|sp| sp.frozen = false);
        tracing::debug!("pass recorder: {why}; nothing in the ring to save");
        return;
    };
    let dir = base().join(format!("record-{named}-{n}"));
    if let Err(failed) = std::fs::create_dir_all(&dir) {
        with_space(|sp| sp.frozen = false);
        tracing::warn!(error = %failed, folder = %dir.display(), "pass recorder: no folder for the save");
        return;
    }
    // A position still holds its copy while the stream has not lapped it.
    let still_there = |at: u64| head <= at + cap;
    let reads = ring_reads(&saved, &dir, cap, &still_there);
    let total_bytes: u64 = reads.iter().map(|r| r.1).sum();
    let read_count = read_back(&ring, &reads);
    with_space(|sp| sp.frozen = false);
    let heading = Heading {
        kind: "ring save",
        reason: why,
        programs: watch,
    };
    let text = index(&saved, Some(heading), Some(&still_there), &[]);
    send(Job::Whole(dir.join("index.txt"), None, text.into_bytes()));
    for one in &saved {
        constant_files(&dir, one);
    }
    TALLY.saves.fetch_add(1, Relaxed);
    let (first, last) = match (saved.first(), saved.last()) {
        (Some(a), Some(b)) => (a.number, b.number),
        _ => (0, 0),
    };
    let frame_count = saved.len();
    let copy_count = reads.len();
    let mib = total_bytes >> 20;
    let held_ms = started.elapsed().as_secs_f64() * 1e3;
    tracing::debug!(
        "pass recorder: {why}: saved {frame_count} frames ({first}..{last}) to {}: {read_count} of {copy_count} \
         copies read back from the ring ({mib} MiB), the title held {held_ms:.1} ms",
        dir.display(),
    );
}

/// The copies of `saved` the ring still holds, to read back into `dir`.
fn ring_reads(
    saved: &[Frame],
    dir: &std::path::Path,
    lap: u64,
    still_there: &dyn Fn(u64) -> bool,
) -> Vec<Read> {
    let mut out: Vec<Read> = Vec::new();
    let runs = saved.iter().flat_map(|one| one.execs.iter());
    for run in runs {
        let file = |tail: String| dir.join(format!("f{}-{tail}", run.frame));
        for t in &run.textures {
            if let Fate::Copied(Spot::Ring { at, bytes }) = t.fate
                && still_there(at)
            {
                out.push((
                    at % lap,
                    bytes,
                    file(t.file_tail(run.id)),
                    Some(t.prb_words()),
                ));
            }
        }
        for (slot_no, cv) in run.constants.iter().enumerate() {
            if let Ok(Spot::Ring { at, bytes }) = cv.card
                && still_there(at)
            {
                out.push((at % lap, bytes, file(card_tail(run.id, slot_no)), None));
            }
        }
    }
    out
}

/// The end of the batch of reads starting at `from`: as many as fit the
/// staging buffer one after another, each on [`ALIGN`] (none if the first
/// is larger than the buffer).
fn batch_end(reads: &[Read], from: usize) -> usize {
    let mut end = from;
    let mut filled = 0u64;
    while let Some(r) = reads.get(end) {
        let next = filled.next_multiple_of(ALIGN) + r.1;
        if next > STAGING {
            break;
        }
        filled = next;
        end += 1;
    }
    end
}

/// Reads `reads` back from `ring` in batches through the staging buffer
/// (a copy larger than it through a buffer of its own), each batch one
/// list run and waited for, and hands the bytes to the writer. The copies
/// read back.
fn read_back(ring: &ID3D12Resource, reads: &[Read]) -> usize {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    let mut held = lock(&READER);
    if held.is_none() {
        let own = host.new_closed_list_for(false).ok();
        let landing = device::buffer(
            D3D12_HEAP_TYPE_READBACK,
            STAGING,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        if let (Some(own), Some(landing)) = (own, landing) {
            *held = Some(Reader { own, landing });
        }
    }
    let Some(reader) = held.as_ref() else {
        tracing::warn!("pass recorder: no list or read-back buffer for a save");
        return 0;
    };
    let mut sent_count = 0;
    let mut at = 0;
    while at < reads.len() {
        let mut end = batch_end(reads, at);
        let mut alone = None;
        if end == at {
            // Larger than the staging buffer: alone, through its own.
            alone = device::buffer(
                D3D12_HEAP_TYPE_READBACK,
                reads[at].1,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            end = at + 1;
            if alone.is_none() {
                at = end;
                continue;
            }
        }
        let landing = alone.as_ref().unwrap_or(&reader.landing);
        let batch = &reads[at..end];
        reader.own.reset();
        let mut offsets = Vec::with_capacity(batch.len());
        let mut filled = 0u64;
        for &(from, len, _, _) in batch {
            filled = filled.next_multiple_of(ALIGN);
            // SAFETY: the list is open; both buffers are alive; the ranges
            // are inside them.
            unsafe {
                reader
                    .own
                    .d3d_list()
                    .CopyBufferRegion(landing, filled, ring, from, len)
            };
            offsets.push(filled);
            filled += len;
        }
        reader.own.close();
        host.execute(&[&reader.own]);
        let mut data = std::ptr::null_mut();
        let span = D3D12_RANGE {
            Begin: 0,
            End: filled as usize,
        };
        // SAFETY: the list ran and was waited for; the range spans its copies.
        let mapped = unsafe { landing.Map(0, Some(&span), Some(&mut data)) };
        if mapped.is_ok() && !data.is_null() {
            for ((_, len, file, words), &offset) in batch.iter().zip(&offsets) {
                // SAFETY: the bytes lie inside the range mapped.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        data.cast::<u8>().add(offset as usize),
                        *len as usize,
                    )
                };
                send(Job::Whole(file.clone(), *words, bytes.to_vec()));
                sent_count += 1;
            }
            let nothing_written = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: mapped above.
            unsafe { landing.Unmap(0, Some(&nothing_written)) };
        }
        at = end;
    }
    sent_count
}
