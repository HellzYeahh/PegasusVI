//! Uploads of title memory to copies that live only in the card's memory
//! (GPU-heap buffers of `crate::wcheap`, buffer objects of `crate::bufobj`,
//! readback objects of `crate::copyback`). The CPU cannot write those
//! copies, so their bytes are read from title memory into upload memory and
//! queued; the next submission copies them on the card ahead of its own
//! lists ([`owned_sends`]).
//!
//! The queue's lock covers cutting the upload memory, reading title memory
//! into it and queueing it, so a later upload always carries later bytes.
//! Upload memory that has to be made first is made with the lock let go:
//! the submitting thread waits on this lock.

use std::sync::atomic::AtomicBool;
use std::sync::{MutexGuard, PoisonError};

use crate::staging::{self, ArenaAsk, MadeUpload, UploadPiece};

use super::*;

/// What sends a GPU-only copy's bytes up from title memory.
#[derive(Clone, Copy)]
pub(super) enum Upload {
    /// The copy was just made: initial data, or a write lock that closed
    /// before it existed (for a buffer object, its first use).
    FirstFill,
    /// The title closed a write lock on it.
    LockClosed,
    /// A CPU write to a readback object, found when a lock closed
    /// (`crate::copyback` counts these itself).
    ReadbackWrite,
}

/// Where an upload is counted in [`OWNED_UPLOADS`]: the count's index, the
/// bytes' one after it.
fn tally_index(reason: Upload) -> Option<usize> {
    match reason {
        Upload::FirstFill => Some(0),
        Upload::LockClosed => Some(2),
        Upload::ReadbackWrite => None,
    }
}

/// One queued upload: the submission copies `len` bytes at `offset` in
/// `upload` to the start of `copy`, ahead of its own lists.
pub(crate) struct QueuedUpload {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) source: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    /// The arena of upload memory it was cut from (`crate::staging`);
    /// `None` for a buffer made for it alone.
    from_arena: Option<usize>,
}

impl QueuedUpload {
    /// Whether `upload` was made for this upload alone; the caller retires
    /// it once the copy is on the queue.
    pub(crate) fn source_owned(&self) -> bool {
        self.from_arena.is_none()
    }
}

/// The queued uploads and the upload memory they are cut from.
pub(super) struct Queue {
    waiting: Vec<QueuedUpload>,
    memory: staging::Staging,
}

const MEMORY_LABEL: &str = "upload memory of buffer objects and taken buffers";

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    waiting: Vec::new(),
    memory: staging::Staging::new(MEMORY_LABEL, crate::bufobj::upload_memory),
});

/// Set whenever something may be queued; every submission checks it before
/// taking the lock ([`owned_uploads_pending`]).
static ANY_QUEUED: AtomicBool = AtomicBool::new(false);

/// Uploads of GPU-heap buffers since the start: count and bytes for first
/// fills (0, 1) and closed locks (2, 3), then those that found no upload
/// memory (4).
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Hands idle upload arenas back, unless a thread is using the queue right
/// now (then the next call does it).
pub(crate) fn trim_uploads(done_through: u64, now_ms: u64) {
    let Ok(mut held) = QUEUE.try_lock() else {
        return;
    };
    let released = held.memory.trim(done_through, now_ms);
    // The arenas go with the lock let go.
    drop(held);
    let count = released.len();
    if count > 0 {
        tracing::debug!(
            arenas = count,
            "buffer objects: released idle upload arenas"
        );
    }
}

/// The queue's lock with `len` bytes of upload memory cut under it, for an
/// upload about to be queued ([`enqueue`]). `Err` when upload memory has to
/// be made first: nothing is held then, and the caller makes it
/// ([`refill`]) with every lock let go and tries again.
///
/// A lookup storing a copy whose first fill must go up calls this with the
/// table's write lock held, the one place the two locks nest (table first),
/// so that no other thread can find the copy before its first fill is
/// queued. Nothing done under the queue's lock takes the table's lock or
/// makes memory on the host.
///
/// The "uploads waiting" flag goes up here, before the copy's bytes are
/// read: a submission that starts meanwhile waits for this lock and carries
/// the first fill.
pub(super) fn first_sends(
    len: u64,
    spare: &mut Option<MadeUpload>,
) -> Result<(MutexGuard<'static, Queue>, UploadPiece), ArenaAsk> {
    let cut = cut_locked(len, spare)?;
    ANY_QUEUED.store(true, Ordering::Release);
    Ok(cut)
}

/// The queue's lock and a cut of `len` bytes under it, with the "uploads
/// waiting" flag left as it is.
fn cut_locked(
    len: u64,
    spare: &mut Option<MadeUpload>,
) -> Result<(MutexGuard<'static, Queue>, UploadPiece), ArenaAsk> {
    let mut held = queue();
    let piece = held.memory.cut_from(len, spare)?;
    Ok((held, piece))
}

/// Makes the upload memory `want` asks for, with no lock held, into
/// `spare` (whatever `spare` held before goes first). False when it could
/// not be made.
pub(super) fn refill(spare: &mut Option<MadeUpload>, want: ArenaAsk) -> bool {
    drop(spare.take());
    *spare = want.allocate();
    spare.is_some()
}

/// Sends the bytes of title memory under `copy` up to it ahead of the next
/// submission ([`owned_sends`]; `Host::small_send`).
///
/// Unlike a first fill, the "uploads waiting" flag goes up only once the
/// upload is queued ([`enqueue`]): a submission that starts while the title
/// memory is being read goes on without waiting for this lock, and the next
/// one carries the upload.
pub(super) fn owned_upload(copy: &Arc<Shadow>, why: Upload) {
    let mut spare: Option<MadeUpload> = None;
    loop {
        match cut_locked(copy.len, &mut spare) {
            Ok((held, piece)) => {
                enqueue(held, piece, copy, why);
                break;
            }
            Err(needed) => {
                if !refill(&mut spare, needed) {
                    no_upload(copy);
                    break;
                }
            }
        }
    }
    // Memory made for another length, if any, goes here with no lock held.
    drop(spare.take());
}

/// No upload memory could be made, so `copy`'s bytes did not go up
/// (counted; the first time is logged).
pub(super) fn no_upload(copy: &Shadow) {
    if copy.buffer_object.is_some() {
        return crate::bufobj::upload_memory_lacking();
    }
    if OWNED_UPLOADS[4].fetch_add(1, Ordering::Relaxed) == 0 {
        let message = "taken buffer: its bytes could not go up to its copy, no upload buffer";
        tracing::warn!(
            start = format_args!("{:#x}", copy.start),
            len = copy.len,
            "{message}"
        );
    }
}

/// Reads title memory at `from` into `dest`; what cannot be read reads as
/// zeros. For ReBAR `GPU_UPLOAD` BAR destinations (`is_bar`), routes strictly
/// through `bar_memory::copy_title_to_bar` (RAM-buffered fallback + WC fence).
fn read_or_zero(from: *const u8, dest: &mut [u8], is_bar: bool) {
    if is_bar {
        crate::bar_memory::copy_title_to_bar(from, dest.as_mut_ptr(), dest.len());
        return;
    }
    let readable = crate::host::read_title(from, dest);
    if !readable {
        dest.fill(0);
    }
}

/// [`read_or_zero`] into a buffer of our own, then copied into `dest`: for
/// when the bytes must also be looked at, since `dest` is write-combined
/// upload memory the CPU must not read.
fn read_beside(from: *const u8, dest: &mut [u8], is_bar: bool) -> Vec<u8> {
    let mut beside = vec![0u8; dest.len()];
    read_or_zero(from, &mut beside, false);
    dest.copy_from_slice(&beside);
    if is_bar {
        crate::bar_memory::flush_wc();
    }
    beside
}

/// Fills `piece` (cut under `held`, at least `target.len` bytes) from title
/// memory and queues it for `target`.
pub(super) fn enqueue(
    mut held: MutexGuard<'static, Queue>,
    piece: UploadPiece,
    target: &Arc<Shadow>,
    reason: Upload,
) {
    let bytes = target.len;
    let UploadPiece {
        buffer,
        offset,
        cpu_ptr: data,
        arena_index: arena,
        is_bar,
    } = piece;
    // SAFETY: `data` maps the piece, which was cut for at least `bytes`.
    let dest = unsafe { std::slice::from_raw_parts_mut(data, bytes as usize) };
    let title = target.start as *const u8;
    if let Some(object) = &target.buffer_object {
        let sent = match reason {
            Upload::FirstFill => crate::bufobj::UploadTrigger::First,
            Upload::LockClosed | Upload::ReadbackWrite => crate::bufobj::UploadTrigger::Close,
        };
        // The diagnostics check hashes what goes up, so it reads beside.
        #[cfg(feature = "diagnostics")]
        crate::bufobj::sent(object, sent, &read_beside(title, dest, is_bar));
        #[cfg(not(feature = "diagnostics"))]
        {
            read_or_zero(title, dest, is_bar);
            crate::bufobj::sent(object, sent, dest);
        }
    } else {
        match &target.copyback {
            // What goes up is what the layer left on the card; hashed beside.
            Some(readback) => {
                crate::copyback::readbacks::sent_up(readback, &read_beside(title, dest, is_bar))
            }
            None => read_or_zero(title, dest, is_bar),
        }
        if let Some(at) = tally_index(reason) {
            OWNED_UPLOADS[at].fetch_add(1, Ordering::Relaxed);
            OWNED_UPLOADS[at + 1].fetch_add(bytes, Ordering::Relaxed);
        }
    }
    let send = QueuedUpload {
        shadow: Arc::clone(target),
        source: buffer,
        offset,
        bytes,
        from_arena: arena,
    };
    held.waiting.push(send);
    ANY_QUEUED.store(true, Ordering::Release);
}

/// Whether uploads may be waiting for a submission ([`owned_sends`]).
pub(crate) fn owned_uploads_pending() -> bool {
    ANY_QUEUED.load(Ordering::Acquire)
}

/// Every queued upload, oldest first, for submission `number`: the caller
/// copies each ahead of the submission's lists and retires the buffers made
/// for one upload alone once they are on the queue. The arenas they came
/// from are reused once that submission has finished.
pub(crate) fn owned_sends(submission: u64) -> Vec<QueuedUpload> {
    let mut held = queue();
    ANY_QUEUED.store(false, Ordering::Release);
    let queued = std::mem::take(&mut held.waiting);
    for send in &queued {
        held.memory.taken(send.from_arena, submission);
    }
    queued
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lock and a cut of `len` bytes from `how`, making upload memory
    /// as often as it is asked for.
    fn cut_through(
        how: fn(
            u64,
            &mut Option<MadeUpload>,
        ) -> Result<(MutexGuard<'static, Queue>, UploadPiece), ArenaAsk>,
        len: u64,
    ) -> (MutexGuard<'static, Queue>, UploadPiece) {
        let mut spare = None;
        loop {
            match how(len, &mut spare) {
                Ok(cut) => return cut,
                Err(want) => assert!(refill(&mut spare, want), "no upload memory"),
            }
        }
    }

    /// The old code raised "uploads waiting" in the first-fill cut only. An
    /// upload for a closed lock raised it after its bytes were queued, so a
    /// submission starting while title memory was read went on without it.
    /// `owned_upload` cuts through `cut_locked`.
    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn only_a_first_fill_raises_the_waiting_flag_before_its_bytes_are_read() {
        let _alone = super::super::pins::serial();
        drop(owned_sends(0));
        assert!(!owned_uploads_pending());

        let (held, piece) = cut_through(cut_locked, 256);
        assert!(!owned_uploads_pending(), "a lock-close cut raised the flag");
        drop(held);
        drop(piece);

        let (held, piece) = cut_through(first_sends, 256);
        assert!(
            owned_uploads_pending(),
            "a first-fill cut left the flag down"
        );
        drop(held);
        drop(piece);
        drop(owned_sends(0));
        assert!(!owned_uploads_pending());
    }
}
