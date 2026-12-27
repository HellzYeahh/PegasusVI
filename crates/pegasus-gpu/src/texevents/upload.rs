//! Upload memory, the queue of uploads waiting for a submission, and the
//! reads of title memory that fill them.
//!
//! An event's bytes need not be read inside the title's call: the title
//! leaves the memory a view names untouched from the view's write until it
//! releases the memory (the console's GPU reads it there at every draw). A
//! reader thread reads and detiles them ([`read_into_upload`]), or the drain
//! that reaches the upload first. A release marks the upload before the
//! memory goes: a read that ends after the mark is thrown away and none
//! starts.
//!
//! The queue's lock guards the queue only. Upload memory is created with no
//! lock held and installed under the lock afterwards, deciding again what
//! was decided before ([`upload_then`]).

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATES, ID3D12Resource};

use super::hash_checks_on;
use super::hosted::{FirstNeed, RegistryTexture};
use super::objects::{SubresourceCopies, TitleObjectUpload};
use super::registry::{restage, with_placements};
use super::shape::{LevelShape, PLACEMENT, Piece, hash_pieces};
use super::tally::*;

/// Most upload bytes the reader thread lets wait for a submission; past it
/// an event's bytes are read and detiled at the drain instead.
const READ_AHEAD_LIMIT: u64 = 256 << 20;
/// Reduced read-ahead limit on `< 10 GiB` GPUs to bound WDDM-committed upload staging.
const READ_AHEAD_LIMIT_LOW_VRAM: u64 = 64 << 20;
/// Upload memory comes from slabs of this size; anything over
/// [`OWN_BUFFER_ABOVE`] gets a buffer of its own.
const SLAB_BYTES: u64 = 32 << 20;
/// Reduced upload slab size on `< 10 GiB` GPUs (still >= 2x `OWN_BUFFER_ABOVE`).
const SLAB_BYTES_LOW_VRAM: u64 = 16 << 20;
const OWN_BUFFER_ABOVE: u64 = 8 << 20;

#[inline]
fn slab_bytes() -> u64 {
    if crate::low_vram::is_active() {
        SLAB_BYTES_LOW_VRAM
    } else {
        SLAB_BYTES
    }
}

/// How far a deferred upload's bytes have got.
enum Progress {
    /// Nobody has read them.
    Unread,
    /// A reader is busy with them.
    InHand,
    /// Read: where they sit in upload memory (none: they could not be
    /// detiled, so no copy), and the bytes they count against
    /// [`READ_AHEAD_LIMIT`].
    Done {
        landed: Option<(ID3D12Resource, u64)>,
        held: u64,
    },
    /// The memory was released first: no copy, only the state move.
    ReleasedFirst,
}

/// An upload whose bytes are read after the event.
pub(super) struct Deferred {
    pub(super) target: Arc<RegistryTexture>,
    levels: Arc<LevelShape>,
    pub(super) address: u64,
    progress: Mutex<Progress>,
    /// Woken when a read ends or the upload is dropped (a drain waits for a
    /// read the reader thread is in).
    settled: Condvar,
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for Deferred {}
// SAFETY: as above; the rest is behind the mutex.
unsafe impl Sync for Deferred {}

impl Deferred {
    pub(super) fn new(
        target: Arc<RegistryTexture>,
        levels: Arc<LevelShape>,
        address: u64,
    ) -> Arc<Deferred> {
        let progress = Mutex::new(Progress::Unread);
        let settled = Condvar::new();
        Arc::new(Deferred {
            target,
            levels,
            address,
            progress,
            settled,
        })
    }

    fn progress(&self) -> MutexGuard<'_, Progress> {
        self.progress
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn unread(&self) -> bool {
        matches!(*self.progress(), Progress::Unread | Progress::InHand)
    }

    /// Ends a read with `outcome` if the upload is still being read by this
    /// reader (no release came meanwhile), waking any waiting drain.
    fn finish(&self, outcome: Progress) -> bool {
        let mut state_now = self.progress();
        let still_mine = matches!(*state_now, Progress::InHand);
        if still_mine {
            *state_now = outcome;
        }
        drop(state_now);
        self.settled.notify_all();
        still_mine
    }
}

/// An upload in the queue and the frame of its event.
struct QueuedJob {
    job: Arc<Deferred>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    event_frame: u64,
}

/// A mapped upload buffer that pieces are cut from front to back.
struct Slab {
    buffer: ID3D12Resource,
    base: *mut u8,
    bytes_cut: u64,
    capacity: u64,
    is_bar: bool,
}

/// What a drain takes, plus the upload memory being cut.
#[derive(Default)]
pub(super) struct Outbox {
    uploads: Vec<QueuedJob>,
    /// Slots the events wrote, made at the drain.
    pub(super) mirrors: Vec<u64>,
    /// Slots nulled at the drain if they still show that texture (its
    /// memory was released).
    pub(super) unbind: Vec<(u64, Arc<RegistryTexture>)>,
    /// Bytes of uploads read ahead and waiting.
    waiting_bytes: u64,
    /// L0 `UPLOAD` slab used by callers that may CPU-read mapped upload bytes (`mips/detile.rs`).
    slab: Option<Slab>,
    /// Strictly write-only ReBAR `GPU_UPLOAD` slab used only by deferred `texevents` detile writes.
    bar_slab: Option<Slab>,
    /// Uploads into title texture objects' host copies, in event order, read
    /// at the event (`object_uploads_waiting`).
    pub(super) objects: Vec<TitleObjectUpload>,
}
// SAFETY: D3D12 objects may be used from any thread; a slab's mapping is
// only written through pieces cut under the lock, one writer each.
unsafe impl Send for Outbox {}

/// Upload memory a cut lacks, or the memory created for it outside the
/// lock: a buffer of its own of the asked size, or a fresh slab.
enum Supply<Own, Fresh> {
    OwnBuffer(Own),
    NewSlab(Fresh),
}
type Lacking = Supply<u64, ()>;
type Created = Supply<(ID3D12Resource, *mut u8, bool), Slab>;

/// A piece of upload memory: buffer, offset, CPU pointer to write at.
type UploadPiece = (ID3D12Resource, u64, *mut u8);

/// Creates what `lacking` asks for. Never called under a lock: creation is
/// a driver call. When `write_only_bar` is true and Resident Mode has normal
/// VRAM headroom, allocates in ReBAR `GPU_UPLOAD` VRAM to eliminate L0 `SHARED`
/// traffic; callers that CPU-read mapped upload bytes pass `write_only_bar = false`.
fn create(lacking: Lacking, write_only_bar: bool) -> Option<Created> {
    let host = crate::host::host()?;
    let size = match lacking {
        Supply::OwnBuffer(size) => size,
        Supply::NewSlab(()) => slab_bytes(),
    };
    let (buffer, base, is_bar) = if write_only_bar
        && crate::resident::use_bar_upload(size)
        && let Some((buf, ptr)) = host.card_mapped_buffer(crate::hostmem::HostPool::Upload, size)
    {
        crate::resident::note_bar_upload(size);
        (buf, ptr, true)
    } else {
        let (buf, ptr) = host.upload_buffer(crate::hostmem::HostPool::Upload, size)?;
        (buf, ptr, false)
    };
    Some(match lacking {
        Supply::OwnBuffer(_) => Supply::OwnBuffer((buffer, base, is_bar)),
        Supply::NewSlab(()) => {
            crate::host::name(&buffer, || {
                if is_bar {
                    String::from("texture events' BAR upload memory")
                } else {
                    String::from("texture events' upload memory")
                }
            });
            Supply::NewSlab(Slab {
                buffer,
                base,
                bytes_cut: 0,
                capacity: size,
                is_bar,
            })
        }
    })
}

/// Lock-free item counts mirroring [`Outbox`] so idle submissions skip
/// locking [`OUTBOX`] completely when no uploads, mirrors, unbinds, or object
/// uploads are queued.
static PENDING_DRAIN_ITEMS: AtomicUsize = AtomicUsize::new(0);
static PENDING_OBJECT_UPLOADS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn sync_outbox_counts(book: &Outbox) {
    PENDING_DRAIN_ITEMS.store(
        book.uploads.len() + book.mirrors.len() + book.unbind.len(),
        Ordering::Release,
    );
    PENDING_OBJECT_UPLOADS.store(book.objects.len(), Ordering::Release);
}

impl Outbox {
    /// Queues `job` for the next drain, from an event in `frame`.
    pub(super) fn enqueue(&mut self, job: Arc<Deferred>, frame: u64) {
        self.uploads.push(QueuedJob {
            job,
            event_frame: frame,
        });
    }

    /// Queues a title view slot to be remade after this submission's texture uploads.
    pub(super) fn push_mirror(&mut self, slot: u64) {
        self.mirrors.push(slot);
    }

    /// Queues slots whose released textures should enter linger on the next drain.
    pub(super) fn extend_unbind(&mut self, slots: Vec<(u64, Arc<RegistryTexture>)>) {
        if slots.is_empty() {
            return;
        }
        self.unbind.extend(slots);
    }

    /// Queues an upload into a title texture object's host copy.
    pub(super) fn push_object(&mut self, upload: TitleObjectUpload) {
        self.objects.push(upload);
    }

    /// Releases `bytes` previously counted in `waiting_bytes`, e.g. when a
    /// reader thread's in-flight detile is discarded after `drop_uploads_in`
    /// already transitioned the upload from `InHand` to `ReleasedFirst`.
    fn release_waiting_bytes(&mut self, bytes: u64) {
        self.waiting_bytes = self.waiting_bytes.saturating_sub(bytes);
    }

    /// Drops queued uploads of memory in `[start, end)`, which is being
    /// released: a running read is thrown away when it ends, none starts,
    /// and bytes already read stop counting against the limit.
    pub(super) fn drop_uploads_in(&mut self, start: u64, end: u64) {
        let mut freed_bytes = 0;
        for pending in &self.uploads {
            if !(start..end).contains(&pending.job.address) {
                continue;
            }
            let was = std::mem::replace(&mut *pending.job.progress(), Progress::ReleasedFirst);
            if let Progress::ReleasedFirst = was {
                continue;
            }
            if let Progress::Done { held, .. } = was {
                freed_bytes += held;
            }
            pending.job.settled.notify_all();
            add(UPLOADS_DROPPED, 1);
        }
        self.waiting_bytes = self.waiting_bytes.saturating_sub(freed_bytes);
    }

    /// `len` bytes on [`PLACEMENT`], from the slab or a buffer of their
    /// own; or what must be created first. `created` was made for an earlier
    /// lack of the same `len`: an own buffer is used as is; a slab replaces
    /// the current one only if that still lacks room. What ends up unused
    /// (the new slab, or the one replaced) is returned to be let go after
    /// the lock.
    fn cut(
        &mut self,
        len: u64,
        write_only_bar: bool,
        created: Option<Created>,
    ) -> Result<((UploadPiece, bool), Option<Created>), Lacking> {
        if len > OWN_BUFFER_ABOVE {
            return match created {
                Some(Supply::OwnBuffer((buffer, base, is_bar))) => {
                    Ok((((buffer, 0, base), is_bar), None))
                }
                _ => Err(Supply::OwnBuffer(len)),
            };
        }
        let rounded = len.next_multiple_of(PLACEMENT);
        let slot = if write_only_bar {
            &mut self.bar_slab
        } else {
            &mut self.slab
        };
        let has_room = matches!(slot, Some(slab) if slab.bytes_cut + rounded <= slab.capacity);
        let unused = match (has_room, created) {
            (true, spare) => spare,
            (false, Some(Supply::NewSlab(slab))) => slot.replace(slab).map(Supply::NewSlab),
            (false, _) => return Err(Supply::NewSlab(())),
        };
        let Some(slab) = slot.as_mut() else {
            return Err(Supply::NewSlab(()));
        };
        let offset = slab.bytes_cut;
        slab.bytes_cut += rounded;
        // SAFETY: within the slab's mapping of `slab.capacity` bytes.
        let write_at = unsafe { slab.base.add(offset as usize) };
        Ok((
            ((slab.buffer.clone(), offset, write_at), slab.is_bar),
            unused,
        ))
    }
}

static OUTBOX: Mutex<Option<Outbox>> = Mutex::new(None);

fn outbox() -> MutexGuard<'static, Option<Outbox>> {
    OUTBOX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Runs `work` on the queue under its lock, for the closure only.
pub(super) fn with_queue<R>(work: impl FnOnce(&mut Outbox) -> R) -> R {
    let mut guard = outbox();
    let book = guard.get_or_insert_default();
    let result = work(book);
    sync_outbox_counts(book);
    result
}

/// `len` bytes of upload memory cut under the queue's lock, and `then` run
/// on the queue with the piece in the same lock section; `allow` decides
/// under the lock whether to cut at all (`None` if not). Memory that must
/// be created is created with the lock let go, so drains are not held up by
/// a creation; then the lock is taken again, `allow` asked again, and the
/// cut made with the new memory (a spare is let go after the lock).
pub(super) fn upload_then<R, Allow, Then>(len: u64, allow: Allow, then: Then) -> Option<R>
where
    Allow: Fn(&Outbox) -> bool,
    Then: FnOnce(&mut Outbox, UploadPiece) -> R,
{
    upload_then_kind(len, false, allow, |book, piece, _| then(book, piece))
}

/// Internal upload-cut helper selecting either L0 `UPLOAD` (`write_only_bar = false`, safe for
/// CPU readers such as `mips/detile.rs`) or ReBAR `GPU_UPLOAD` (`write_only_bar = true`, strictly
/// CPU-write-only with boundary `flush_wc()`).
pub(super) fn upload_then_kind<R, Allow, Then>(
    len: u64,
    write_only_bar: bool,
    allow: Allow,
    then: Then,
) -> Option<R>
where
    Allow: Fn(&Outbox) -> bool,
    Then: FnOnce(&mut Outbox, UploadPiece, bool) -> R,
{
    let lacking = {
        let mut first = outbox();
        let book = first.get_or_insert_default();
        if !allow(book) {
            return None;
        }
        match book.cut(len, write_only_bar, None) {
            Ok(((piece, is_bar), _)) => {
                let result = then(book, piece, is_bar);
                sync_outbox_counts(book);
                return Some(result);
            }
            Err(lacking) => lacking,
        }
    };
    let created = create(lacking, write_only_bar)?;
    let mut relocked = outbox();
    let book = relocked.get_or_insert_default();
    if !allow(book) {
        drop(relocked);
        drop(created);
        return None;
    }
    let ((piece, is_bar), unused) = book.cut(len, write_only_bar, Some(created)).ok()?;
    let result = then(book, piece, is_bar);
    sync_outbox_counts(book);
    drop(relocked);
    drop(unused);
    Some(result)
}

/// `len` bytes of L0 `UPLOAD` memory registry copies are cut from: buffer,
/// offset, CPU pointer (`crate::mips`). Kept strictly on L0 `UPLOAD` because
/// `mips/detile.rs` and `mips/loaded.rs` CPU-read mapped upload bytes.
pub(crate) fn upload_memory(len: u64) -> Option<UploadPiece> {
    upload_then(len, |_| true, |_, piece| piece)
}

/// Who reads title memory through [`with_runs`] (pages found absent are
/// counted per reader, in this order): an entry's read by the reader
/// thread, by a drain, a texture object's host copy at its event or making,
/// the check.
#[derive(Clone, Copy)]
pub(super) enum Reader {
    TextureThread,
    AtDrain,
    Object,
    #[cfg(feature = "diagnostics")]
    HashCheck,
}

thread_local! {
    /// Each thread's staging for title bytes read in pieces.
    static STAGING: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` on `size` bytes from `address`, of which only `pieces` are read
/// from title memory (through `crate::safecopy`, then the host's title
/// read; absent pages read as zeros and are counted for `reader`). Bytes
/// between pieces are stale and must not be looked at. Also returns, in
/// diagnostics builds, how many bytes of the pieces were absent (by 64 KiB
/// block, `crate::texture::mapped_bytes`; else 0).
pub(super) fn with_runs<R>(
    address: u64,
    size: usize,
    pieces: &[Piece],
    reader: Reader,
    f: impl FnOnce(&[u8]) -> R,
) -> (R, u64) {
    STAGING.with_borrow_mut(|staging| {
        if staging.len() < size {
            staging.resize(size, 0);
        }
        let window = &mut staging[..size];
        #[cfg_attr(not(feature = "diagnostics"), allow(unused_mut))]
        let mut absent = 0u64;
        for &(offset, len) in pieces {
            let (offset, len) = (offset as usize, len as usize);
            let Some(dest) = window.get_mut(offset..offset + len) else {
                continue;
            };
            let source = (address + offset as u64) as *const u8;
            let copied = crate::safecopy::copy_known(source, dest.as_mut_ptr(), len)
                || crate::host::read_title(source, dest);
            if copied {
                continue;
            }
            add(UNREADABLE_BY + reader as usize, 1);
            #[cfg(feature = "diagnostics")]
            {
                absent += (len as u64).saturating_sub(crate::texture::mapped_bytes(source, len));
            }
            // The page-wise copy skips what is absent: zero first, so no
            // bytes of an earlier read on this thread show through.
            dest.fill(0);
            crate::host::copy_mapped(dest.as_mut_ptr(), source, len, false);
        }
        (f(window), absent)
    })
}

/// Which of the two readers of deferred uploads is reading.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadBy {
    /// The reader thread, which leaves an upload over the read-ahead limit
    /// to the drain.
    ReaderWorker,
    /// A drain, which reads whatever the reader thread has not reached and
    /// waits for one it is in.
    Submission,
}

impl ReadBy {
    fn maker(self) -> FirstNeed {
        match self {
            ReadBy::ReaderWorker => FirstNeed::ReaderThread,
            ReadBy::Submission => FirstNeed::DrainUpload,
        }
    }

    fn reader(self) -> Reader {
        match self {
            ReadBy::ReaderWorker => Reader::TextureThread,
            ReadBy::Submission => Reader::AtDrain,
        }
    }

    /// The counts of this side's reading time and of the bytes it read.
    fn time_and_bytes(self) -> (usize, usize) {
        match self {
            ReadBy::ReaderWorker => (THREAD_MICROS, THREAD_READ_BYTES),
            ReadBy::Submission => (DRAIN_READ_MICROS, DRAIN_READ_BYTES),
        }
    }

    /// Bytes read ahead by the thread count against the limit until a drain
    /// takes them; a drain's own reads go out at once.
    fn held_back(self, total: u64) -> u64 {
        match self {
            ReadBy::ReaderWorker => total,
            ReadBy::Submission => 0,
        }
    }
}

/// Settles a finished read on `job` and gives back its read-ahead bytes if a
/// concurrent release already moved `job` out of `InHand` (in which case
/// `drop_uploads_in` saw `InHand`, not `Done`, and could not subtract `held`).
fn complete_read(
    job: &Deferred,
    landed: Option<(ID3D12Resource, u64)>,
    side: ReadBy,
    total: u64,
    release_waiting: impl FnOnce(u64),
) -> bool {
    let held = side.held_back(total);
    if job.finish(Progress::Done { landed, held }) {
        return true;
    }
    if held != 0 {
        release_waiting(held);
    }
    false
}

/// Reads and detiles `job`'s bytes unless done, being done by the other
/// reader (a drain then waits for it), or no longer wanted.
fn read_into_upload(job: &Deferred, side: ReadBy) {
    {
        let mut progress = job.progress();
        while side == ReadBy::Submission && matches!(*progress, Progress::InHand) {
            progress = job
                .settled
                .wait(progress)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if !matches!(*progress, Progress::Unread) {
            return;
        }
        *progress = Progress::InHand;
    }
    let _zone = pegasus_tracy::zone!("texture events: detile");
    let _drain_stall = (side == ReadBy::Submission)
        .then(|| crate::stall_prof::scope(crate::stall_prof::StallBucket::TexReaderDrain));
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // The host texture, if nobody needed it yet: on the reader thread for
    // nearly all. One the host has no memory for gets no copy, and its
    // entry goes: its views read null.
    if job.target.texture(side.maker()).is_none() {
        let refused = Progress::Done {
            landed: None,
            held: 0,
        };
        if job.finish(refused) {
            add(HOST_REFUSED, 1);
            drop_refused(job);
        }
        return;
    }
    let read_ahead_limit = if crate::low_vram::is_active() {
        READ_AHEAD_LIMIT_LOW_VRAM
    } else if crate::resident::is_active() {
        crate::resident::tex_read_ahead_limit(crate::host::available_physical_ram())
    } else {
        READ_AHEAD_LIMIT
    };
    let plan = job.levels.plan(job.target.host_description());
    let memory = plan.and_then(|p| {
        let room = |book: &Outbox| {
            side == ReadBy::Submission
                || book.waiting_bytes == 0
                || book.waiting_bytes + p.total <= read_ahead_limit
        };
        // `read_into_upload` reads title memory into system-RAM `STAGING`, hashes `STAGING`,
        // and strictly writes detiled texels into `write_at`, making ReBAR `GPU_UPLOAD` safe.
        upload_then_kind(p.total, true, room, |book, piece, is_bar| {
            book.waiting_bytes += side.held_back(p.total);
            (piece, is_bar)
        })
    });
    let (Some(plan), Some(((buffer, offset, write_at), is_bar))) = (plan, memory) else {
        // No upload memory: left to the drain, which goes without the copy.
        job.finish(match side {
            ReadBy::Submission => Progress::Done {
                landed: None,
                held: 0,
            },
            ReadBy::ReaderWorker => Progress::Unread,
        });
        return;
    };
    let mut digest = None;
    let (laid_out, _absent) = with_runs(
        job.address,
        job.levels.read_span(),
        job.levels.pieces(),
        side.reader(),
        |tiled| {
            if hash_checks_on() {
                digest = Some(hash_pieces(tiled, job.levels.pieces()));
            }
            let ok = crate::texture::detile_into(job.levels.layout(), tiled, write_at, &plan.parts);
            if ok && is_bar {
                crate::bar_memory::flush_wc();
            }
            ok
        },
    );
    let landed = laid_out.then_some((buffer, offset));
    if !complete_read(job, landed, side, plan.total, |bytes| {
        with_queue(|book| book.release_waiting_bytes(bytes));
    }) {
        // Released while being read: the bytes may be anything.
        add(READ_DISCARDED, 1);
        return;
    }
    let (_time_count, bytes_count) = side.time_and_bytes();
    #[cfg(feature = "diagnostics")]
    add(_time_count, began.elapsed().as_micros() as u64);
    if !laid_out {
        add(DETILE_FAILED, 1);
        return;
    }
    let first_read = job.levels.first_read();
    let total_mips = job.levels.layout().desc.mips;
    job.target
        .record_filled_range(first_read, total_mips.saturating_sub(first_read));
    add(bytes_count, plan.total);
    if side == ReadBy::Submission {
        add(DRAIN_READS, 1);
    }
    #[cfg(feature = "diagnostics")]
    job.target.read_for_copy(job.address, &job.levels, _absent);
    // (Absent bytes are only counted in diagnostics builds.)
    if digest.is_some() || _absent > 0 {
        note_read(job, digest, side, _absent);
    }
}

/// A job's texture was refused memory: its entry goes if it still has that
/// texture, and a staged view of it is rebuilt.
fn drop_refused(job: &Deferred) {
    let removed = with_placements(|book| {
        let current = book.entries.get(&job.address);
        let still_its = current.is_some_and(|entry| Arc::ptr_eq(&entry.hosted, &job.target));
        if still_its {
            book.unplace(job.address);
        }
        still_its
    });
    if removed {
        restage(job.address);
    }
}

/// Notes a finished read on its entry, if the entry still has the job's
/// texture: the bytes' hash for the check, and (diagnostics) levels found
/// absent, followed as a doubt.
fn note_read(job: &Deferred, digest: Option<blake3::Hash>, _side: ReadBy, _absent: u64) {
    with_placements(|placements| {
        let Some(entry) = placements.entries.get_mut(&job.address) else {
            return;
        };
        if !Arc::ptr_eq(&entry.hosted, &job.target) {
            return;
        }
        if digest.is_some() {
            entry.hash = digest;
        }
        #[cfg(feature = "diagnostics")]
        {
            let doubted = (job.address, entry.serial);
            let at_drain = _side == ReadBy::Submission;
            super::doubts::not_there(
                placements,
                doubted,
                &job.levels,
                _absent,
                at_drain,
                crate::frame::frame_index(),
            );
        }
    });
}

struct ReaderMailbox {
    queue: Mutex<crate::texheap::PriorityUploadQueue<Arc<Deferred>>>,
    ready: Condvar,
}

static READER_MAILBOX: OnceLock<Option<Arc<ReaderMailbox>>> = OnceLock::new();

fn reader_mailbox() -> Option<&'static Arc<ReaderMailbox>> {
    READER_MAILBOX
        .get_or_init(|| {
            let mailbox = Arc::new(ReaderMailbox {
                queue: Mutex::new(crate::texheap::PriorityUploadQueue::new()),
                ready: Condvar::new(),
            });
            let worker_box = Arc::clone(&mailbox);
            let spawn_result = std::thread::Builder::new()
                .name("pegasus-tex-reader".into())
                .spawn(move || {
                    crate::host::mark_frame_thread();
                    // Keep `pegasus-tex-reader` at `NORMAL` priority (strictly below realtime
                    // `THREAD_PRIORITY_TIME_CRITICAL` + MMCSS `"Pro Audio"` audio threads): lowering
                    // live texture streaming reads to `BELOW_NORMAL` on 6C/8C/16T CPUs starves the
                    // reader under city CPU load and forces synchronous fallback reads on submission.
                    loop {
                        let next = {
                            let mut q = worker_box
                                .queue
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            loop {
                                if let Some((job, _prio)) = q.pop_next() {
                                    break job;
                                }
                                q = worker_box
                                    .ready
                                    .wait(q)
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                            }
                        };
                        read_into_upload(&next, ReadBy::ReaderWorker);
                    }
                });
            if let Err(why) = spawn_result {
                tracing::warn!(
                    "texture events: no reader thread, drains read the textures' bytes: {why}"
                );
                return None;
            }
            Some(mailbox)
        })
        .as_ref()
}

/// Promotes any queued bulk upload targeting `address` straight to the front of the
/// critical upload lane on `pegasus-tex-reader` (`crate::texheap::lend` / `lend_upload`).
pub(crate) fn promote_critical_upload(address: u64) -> bool {
    let Some(Some(mailbox)) = READER_MAILBOX.get() else {
        return false;
    };
    let promoted = {
        let mut q = mailbox
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        q.promote(|job| job.address == address)
    };
    if promoted > 0 {
        mailbox.ready.notify_one();
    }
    promoted > 0
}

/// Hands `job` to the reader thread, started with the first job. Without
/// the thread, drains read everything.
pub(super) fn hand_to_reader(job: &Arc<Deferred>) {
    let Some(mailbox) = reader_mailbox() else {
        return;
    };
    let priority = if crate::texheap::is_priority_lent(job.address) {
        crate::texheap::UploadPriority::Critical
    } else {
        crate::texheap::UploadPriority::Bulk
    };
    {
        let mut q = mailbox
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        q.push(Arc::clone(job), priority);
    }
    mailbox.ready.notify_one();
}

/// The uploads into title texture objects' host copies that wait
/// (`Host::object_send`, ahead of the submission's lists: their copy moves
/// each texture from the layouts the lists left it in and back).
/// Takes zero locks when no object uploads are queued.
pub(crate) fn object_uploads_waiting() -> Vec<TitleObjectUpload> {
    if PENDING_OBJECT_UPLOADS.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    with_queue(|book| std::mem::take(&mut book.objects))
}

/// One upload a drain puts on the queue.
pub(crate) struct DrainedUpload {
    pub(crate) target: Arc<RegistryTexture>,
    /// Upload memory and offset, with the shape laying the bytes out; none:
    /// no copy.
    source: Option<(ID3D12Resource, u64, Arc<LevelShape>)>,
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for DrainedUpload {}

impl DrainedUpload {
    /// The upload memory it copies from, kept until its submission finished.
    pub(crate) fn upload_buffer(&self) -> Option<ID3D12Resource> {
        self.source
            .as_ref()
            .map(|(upload_buffer, _, _)| upload_buffer.clone())
    }

    /// The upload buffer and, per host subresource, its bytes' footprint.
    pub(crate) fn copies(&self) -> Option<(&ID3D12Resource, SubresourceCopies)> {
        let (upload_buffer, offset, levels) = self.source.as_ref()?;
        let footprints = levels.planned()?.copies_at(*offset);
        Some((upload_buffer, footprints))
    }
}

/// Everything a submission sends before its lists ([`take_for_submission`]).
pub(crate) struct DrainTake {
    /// Slots showing that texture, whose memory was released: nulled, if
    /// they still show it, once the lists sent by then have finished
    /// (`super::linger`).
    pub(crate) slots_to_null: Vec<(u64, Arc<RegistryTexture>)>,
    pub(crate) copies: Vec<DrainedUpload>,
    pub(crate) slots_to_make: Vec<u64>,
}

/// What one look at the queue found for a drain.
enum Sweep {
    /// An upload is still unread: read it and look again.
    Unread,
    /// Nothing waits.
    Empty,
    /// Everything waiting, taken: uploads, slots to make, slots to null.
    Taken(Vec<QueuedJob>, Vec<u64>, Vec<(u64, Arc<RegistryTexture>)>),
}

/// Takes everything waiting if every upload has its bytes.
/// Deduplicates and sorts `mirrors` for batched cache-friendly slot remakes.
fn sweep(book: &mut Outbox) -> Sweep {
    if book.uploads.iter().any(|pending| pending.job.unread()) {
        return Sweep::Unread;
    }
    if book.uploads.is_empty() && book.mirrors.is_empty() && book.unbind.is_empty() {
        return Sweep::Empty;
    }
    book.waiting_bytes = 0;
    let uploads = std::mem::take(&mut book.uploads);
    let mut mirrors = std::mem::take(&mut book.mirrors);
    if mirrors.len() > 1 {
        mirrors.sort_unstable();
        mirrors.dedup();
    }
    let unbind = std::mem::take(&mut book.unbind);
    Sweep::Taken(uploads, mirrors, unbind)
}

/// Turns a taken upload into what the submission copies.
fn send_one(pending: QueuedJob, #[cfg(feature = "diagnostics")] drained_in: u64) -> DrainedUpload {
    let job = pending.job;
    job.target.one_less_queued();
    #[cfg(feature = "diagnostics")]
    waited(
        drained_in.saturating_sub(pending.event_frame),
        job.target.has_drained(),
    );
    let settled = std::mem::replace(&mut *job.progress(), Progress::ReleasedFirst);
    let source = match settled {
        Progress::Done {
            landed: Some((upload_buffer, offset)),
            ..
        } => Some((upload_buffer, offset, Arc::clone(&job.levels))),
        _ => None,
    };
    if let Some(plan) = source.as_ref().and_then(|(_, _, levels)| levels.planned()) {
        add(SUBRESOURCE_COPIES, plan.parts.len() as u64);
    }
    DrainedUpload {
        target: Arc::clone(&job.target),
        source,
    }
}

/// Everything waiting for the submission about to start
/// (`Host::texture_send`): uploads in event order, any not read yet read
/// and detiled now. `None` if nothing waits.
pub(crate) fn take_for_submission() -> Option<DrainTake> {
    let _zone = pegasus_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static LAST_FRAME: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(u64::MAX);
        let frame = crate::frame::frame_index();
        if LAST_FRAME.swap(frame, std::sync::atomic::Ordering::Relaxed) != frame {
            super::doubts::settle(frame);
            super::doubts::check(frame);
            super::mips::sample_frame();
        }
    }
    if PENDING_DRAIN_ITEMS.load(Ordering::Acquire) == 0 {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Every upload has its bytes before it leaves the queue, where a
    // release can still find it: the drain reads those the reader thread
    // has not reached and waits for one it is in.
    let (taken, mirrors, unbind) = loop {
        let unread: Vec<Arc<Deferred>> = with_queue(|book| {
            let waiting = book.uploads.iter().filter(|pending| pending.job.unread());
            waiting.map(|pending| Arc::clone(&pending.job)).collect()
        });
        for job in &unread {
            read_into_upload(job, ReadBy::Submission);
        }
        match with_queue(sweep) {
            Sweep::Unread => continue,
            Sweep::Empty => return None,
            Sweep::Taken(uploads, mirrors, unbind) => break (uploads, mirrors, unbind),
        }
    };
    add(DRAINS_TAKEN, 1);
    #[cfg(feature = "diagnostics")]
    let drained_in = crate::frame::frame_index();
    let sent: Vec<DrainedUpload> = taken
        .into_iter()
        .map(|pending| {
            send_one(
                pending,
                #[cfg(feature = "diagnostics")]
                drained_in,
            )
        })
        .collect();
    #[cfg(feature = "diagnostics")]
    add(DRAIN_MICROS, began.elapsed().as_micros() as u64);
    Some(DrainTake {
        slots_to_null: unbind,
        copies: sent,
        slots_to_make: mirrors,
    })
}

/// The state registry textures are in after a drain.
pub(crate) fn resting_shader_read() -> D3D12_RESOURCE_STATES {
    super::SHADER_READ
}

/// Report data: uploads waiting for a drain, and their megabytes.
#[cfg(feature = "diagnostics")]
pub(super) fn queue_size() -> (usize, f64) {
    with_queue(|book| (book.uploads.len(), book.waiting_bytes as f64 / 1e6))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texevents::shape::shape;

    fn dummy_job(address: u64) -> Arc<Deferred> {
        let mut resource = [0u32; 14];
        resource[0] = 3; // Texture2D
        resource[2] = 0x1_0000;
        resource[4] = 64;
        resource[6] = 64;
        resource[7] = 1 | (1 << 16);
        resource[8] = 28; // R8G8B8A8_UNORM
        resource[9] = 1;
        let levels = shape(&resource, 0, false).expect("valid 2D texture shape");
        let target = RegistryTexture::unhosted(&levels);
        Deferred::new(target, levels, address)
    }

    #[test]
    fn concurrent_release_during_in_hand_returns_waiting_bytes_to_zero() {
        let mut outbox = Outbox::default();
        let chunk = 4u64 << 20;

        // Repeat past READ_AHEAD_LIMIT (256 MiB) to prove zero drift.
        for i in 0..80u64 {
            let addr = 0x1000_0000 + i * 0x1_0000;
            let job = dummy_job(addr);
            outbox.enqueue(Arc::clone(&job), i);

            // ReaderWorker claims the job and reserves read-ahead bytes.
            *job.progress() = Progress::InHand;
            outbox.waiting_bytes += ReadBy::ReaderWorker.held_back(chunk);
            assert_eq!(outbox.waiting_bytes, chunk);

            // Title releases the memory while detiling is in flight:
            // `drop_uploads_in` sees `InHand` (not `Done`), so `waiting_bytes`
            // still holds `chunk` until `complete_read` reconciles it.
            outbox.drop_uploads_in(addr, addr + 0x1000);
            assert!(matches!(*job.progress(), Progress::ReleasedFirst));
            assert_eq!(outbox.waiting_bytes, chunk);

            let kept = complete_read(&job, None, ReadBy::ReaderWorker, chunk, |bytes| {
                outbox.release_waiting_bytes(bytes);
            });
            assert!(!kept);
            assert_eq!(outbox.waiting_bytes, 0);
        }
    }

    #[test]
    fn concurrent_release_preserves_other_done_jobs_and_handles_sweep_and_submission() {
        let mut outbox = Outbox::default();
        let addr_done = 0x2000_0000;
        let addr_in_hand = 0x2010_0000;
        let addr_submit = 0x2020_0000;

        let job_done = dummy_job(addr_done);
        let job_in_hand = dummy_job(addr_in_hand);
        let job_submit = dummy_job(addr_submit);
        outbox.enqueue(Arc::clone(&job_done), 1);
        outbox.enqueue(Arc::clone(&job_in_hand), 1);
        outbox.enqueue(Arc::clone(&job_submit), 1);

        // First job finishes normally as ReaderWorker (10 MiB held).
        *job_done.progress() = Progress::InHand;
        outbox.waiting_bytes += ReadBy::ReaderWorker.held_back(10 << 20);
        assert!(complete_read(
            &job_done,
            None,
            ReadBy::ReaderWorker,
            10 << 20,
            |bytes| outbox.release_waiting_bytes(bytes),
        ));
        assert_eq!(outbox.waiting_bytes, 10 << 20);

        // Second job is InHand (6 MiB reserved), third is InHand by Submission (0 held).
        *job_in_hand.progress() = Progress::InHand;
        outbox.waiting_bytes += ReadBy::ReaderWorker.held_back(6 << 20);
        *job_submit.progress() = Progress::InHand;
        outbox.waiting_bytes += ReadBy::Submission.held_back(8 << 20);
        assert_eq!(outbox.waiting_bytes, 16 << 20);

        // Drop only the two InHand jobs.
        outbox.drop_uploads_in(addr_in_hand, addr_submit + 0x1000);
        // Submission discarding must NOT touch ReaderWorker's `waiting_bytes`.
        assert!(!complete_read(
            &job_submit,
            None,
            ReadBy::Submission,
            8 << 20,
            |bytes| outbox.release_waiting_bytes(bytes),
        ));
        assert_eq!(outbox.waiting_bytes, 16 << 20);

        // ReaderWorker discarding releases exactly its 6 MiB, preserving job_done's 10 MiB.
        assert!(!complete_read(
            &job_in_hand,
            None,
            ReadBy::ReaderWorker,
            6 << 20,
            |bytes| outbox.release_waiting_bytes(bytes),
        ));
        assert_eq!(outbox.waiting_bytes, 10 << 20);

        // Dropping job_done frees its 10 MiB; a repeated drop is a no-op.
        outbox.drop_uploads_in(addr_done, addr_done + 0x1000);
        assert_eq!(outbox.waiting_bytes, 0);
        outbox.drop_uploads_in(addr_done, addr_done + 0x1000);
        assert_eq!(outbox.waiting_bytes, 0);

        // If `sweep` already zeroed `waiting_bytes` before a discarded reader finishes,
        // `release_waiting_bytes` saturates cleanly at 0.
        let addr_swept = 0x2030_0000;
        let job_swept = dummy_job(addr_swept);
        outbox.enqueue(Arc::clone(&job_swept), 2);
        *job_swept.progress() = Progress::InHand;
        outbox.waiting_bytes += ReadBy::ReaderWorker.held_back(12 << 20);
        outbox.drop_uploads_in(addr_swept, addr_swept + 0x1000);
        assert!(matches!(sweep(&mut outbox), Sweep::Taken(..)));
        assert_eq!(outbox.waiting_bytes, 0);
        assert!(!complete_read(
            &job_swept,
            None,
            ReadBy::ReaderWorker,
            12 << 20,
            |bytes| outbox.release_waiting_bytes(bytes),
        ));
        assert_eq!(outbox.waiting_bytes, 0);
    }

    #[test]
    fn sweep_batches_and_deduplicates_mirror_slot_remakes_in_sorted_order() {
        let mut outbox = Outbox::default();
        for &slot in &[0x3000u64, 0x1000, 0x3000, 0x2000, 0x1000, 0x2000] {
            outbox.push_mirror(slot);
        }
        match sweep(&mut outbox) {
            Sweep::Taken(uploads, mirrors, unbind) => {
                assert!(uploads.is_empty());
                assert!(unbind.is_empty());
                assert_eq!(mirrors, vec![0x1000, 0x2000, 0x3000]);
            }
            _ => panic!("expected Taken"),
        }
        assert!(matches!(sweep(&mut outbox), Sweep::Empty));
    }
}
