//! Files: the writer thread, continuous recording (F8) and the folder
//! records go under.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;

use super::index::{Heading, constant_pack, index};
use super::records::Frame;
use super::settings::Settings;
use super::tally::Tally;
use super::{CONTINUOUS, FRAMES, TALLY, device, lock, with_space};

/// Where records are saved: under `PEGASUS_CAPTURE`'s folder when set,
/// then `PEGASUS_DATA_DIR`, then the working folder.
pub(super) fn base() -> PathBuf {
    if let Some(capture) = crate::capture::capture_dir() {
        return capture.clone();
    }
    match pegasus_core::env::var_os("PEGASUS_DATA_DIR") {
        Some(data) => PathBuf::from(data),
        None => PathBuf::from("."),
    }
}

/// Work for the writer thread.
pub(super) enum Job {
    /// A whole file: an optional `PRB1` header, then the bytes.
    Whole(PathBuf, Option<[u32; 5]>, Vec<u8>),
    /// Text added at a file's end.
    Tail(PathBuf, String),
}

impl Job {
    /// The bytes it puts on disk (headers aside).
    fn size(&self) -> u64 {
        let n = match self {
            Job::Whole(_, _, data) => data.len(),
            Job::Tail(_, text) => text.len(),
        };
        n as u64
    }
}

/// The writer's queue; the thread starts at the first use.
fn queue() -> &'static Mutex<Sender<Job>> {
    static QUEUE: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    QUEUE.get_or_init(|| {
        let (into, out) = std::sync::mpsc::channel::<Job>();
        let thread = std::thread::Builder::new().name("pass recorder".into());
        if let Err(e) = thread.spawn(move || work(&out)) {
            tracing::warn!(error = %e, "pass recorder: no writer thread; nothing is saved");
        }
        Mutex::new(into)
    })
}

/// Hands `job` to the writer.
pub(super) fn send(job: Job) {
    let size = job.size();
    TALLY.queued.fetch_add(size, Relaxed);
    TALLY.add(Tally::Queued, size);
    if lock(queue()).send(job).is_err() {
        TALLY.queued.fetch_sub(size, Relaxed);
    }
}

/// A `PRB1` file's header: the tag, then the part's width and height, the
/// footprint's format, the row pitch and the rows, little-endian.
pub(super) fn prb_header(words: [u32; 5]) -> [u8; 24] {
    let mut head = [0u8; 24];
    head[..4].copy_from_slice(b"PRB1");
    for (slot, word) in head[4..].chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    head
}

/// Writes a file; the bytes written (0 if it failed).
fn write_file(target: &Path, header: Option<[u32; 5]>, data: &[u8]) -> u64 {
    let result = std::fs::File::create(target).and_then(|mut file| {
        if let Some(words) = header {
            file.write_all(&prb_header(words))?;
        }
        file.write_all(data)
    });
    if let Err(e) = result {
        static WARNED: AtomicU64 = AtomicU64::new(0);
        if WARNED.fetch_add(1, Relaxed) < 8 {
            tracing::warn!(error = %e, path = %target.display(), "pass recorder: a file was not written");
        }
        return 0;
    }
    let header_bytes = if header.is_some() { 24 } else { 0 };
    let put = data.len() as u64 + header_bytes;
    TALLY.add(Tally::WrittenBytes, put);
    TALLY.session_written.fetch_add(put, Relaxed);
    put
}

fn add_to(target: &Path, text: &str) {
    let opened = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(target);
    let _ = opened.and_then(|mut file| file.write_all(text.as_bytes()));
}

fn carry_out(job: Job) {
    let size = job.size();
    match job {
        Job::Whole(target, header, data) => {
            write_file(&target, header, &data);
        }
        Job::Tail(target, text) => add_to(&target, &text),
    }
    TALLY.queued.fetch_sub(size, Relaxed);
}

/// The writer thread: all queued jobs first (so a frame's index lines do not
/// wait behind the chunks of the frames before it), then the chunks ready.
fn work(out: &Receiver<Job>) {
    loop {
        match out.recv_timeout(Duration::from_millis(4)) {
            Ok(first) => {
                carry_out(first);
                out.try_iter().for_each(carry_out);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        store_ready_chunks();
    }
}

/// Continuous recording's chunks whose copies have run on the card (or
/// whose lists were given up): written and given back to the pool. A chunk
/// is one file, `pack-<n>.bin`; each copy in it is a line of the folder's
/// `packs.txt` with its name as the index has it, the pack, its first byte
/// and length there, and for a texture the five words of a `PRB1` header.
/// (One file per copy was some two hundred files a frame, more than the
/// writer made under Proton: the pool stood full and most frames were
/// dropped.)
fn store_ready_chunks() {
    static PACK_NO: AtomicU64 = AtomicU64::new(0);
    let done_upto = crate::host::finished_through();
    let now = crate::queue::presented();
    let ready = with_space(|sp| sp.ready(done_upto, now));
    for (chunk_no, buffer, used, entries) in ready {
        let mut data = std::ptr::null_mut();
        let span = D3D12_RANGE {
            Begin: 0,
            End: used as usize,
        };
        // SAFETY: a read-back buffer whose copies have all run.
        let map_result = unsafe { buffer.Map(0, Some(&span), Some(&mut data)) };
        let is_mapped = map_result.is_ok() && !data.is_null();
        let pack = format!("pack-{}.bin", PACK_NO.fetch_add(1, Relaxed));
        let mut listing = String::new();
        let mut dir: Option<&Path> = None;
        for entry in &entries {
            let delivered =
                is_mapped && !entry.dropped && entry.sent_as.is_some_and(|o| o <= done_upto);
            let Some(file) = entry.path.as_deref().filter(|_| delivered) else {
                TALLY.add(Tally::Lost, u64::from(!entry.dropped));
                continue;
            };
            let short = file.file_name().unwrap_or_default().to_string_lossy();
            let _ = write!(listing, "{short} {pack} {} {}", entry.offset, entry.len);
            for word in entry.head.into_iter().flatten() {
                let _ = write!(listing, " {word}");
            }
            listing.push('\n');
            dir = dir.or(file.parent());
        }
        if let Some(dir) = dir {
            // SAFETY: mapped (a line is written only then), `used` bytes.
            let whole = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), used as usize) };
            if write_file(&dir.join(&pack), None, whole) > 0 {
                add_to(&dir.join("packs.txt"), &listing);
            }
        }
        if is_mapped {
            let nothing_written = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: mapped above.
            unsafe { buffer.Unmap(0, Some(&nothing_written)) };
        }
        with_space(|sp| sp.give_back(chunk_no));
    }
}

/// The constants of frame `one` written into `dir` (see
/// [`constant_pack`]).
pub(super) fn constant_files(dir: &Path, one: &Frame) {
    let Some((file, packed, listing)) = constant_pack(one) else {
        return;
    };
    send(Job::Whole(dir.join(file), None, packed));
    send(Job::Tail(dir.join("packs.txt"), listing));
}

/// A continuous recording under way: its folder and first frame.
struct Running {
    dir: PathBuf,
    first_frame: u64,
}

static RUNNING: Mutex<Option<Running>> = Mutex::new(None);

/// The folder of the continuous recording under way.
pub(super) fn session_folder() -> Option<PathBuf> {
    let running = lock(&RUNNING);
    running.as_ref().map(|r| r.dir.clone())
}

/// F8 at the present of `frame`: continuous recording from the next frame
/// on, into `record-toggle-<frame+1>`.
pub(super) fn toggle_on(s: &Settings, frame: u64) {
    let from = frame + 1;
    let dir = base().join(format!("record-toggle-{from}"));
    if let Err(failed) = std::fs::create_dir_all(&dir) {
        tracing::warn!(error = %failed, folder = %dir.display(), "pass recorder: no folder for continuous recording");
        return;
    }
    let want = (s.pool / s.chunk).max(2) as usize;
    let chunk_bytes = s.chunk;
    let make = || {
        device::buffer(
            D3D12_HEAP_TYPE_READBACK,
            chunk_bytes,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
    };
    let chunks = with_space(|sp| sp.open_pool(want, make));
    if chunks == 0 {
        tracing::warn!("pass recorder: no read-back buffers for continuous recording");
        return;
    }
    TALLY.session_written.store(0, Relaxed);
    let why = format!("from frame {from}");
    let heading = Heading {
        kind: "continuous recording",
        reason: &why,
        programs: &s.programs,
    };
    let head = index(&[], Some(heading), None, &[]);
    send(Job::Whole(dir.join("index.txt"), None, head.into_bytes()));
    let shown = dir.display().to_string();
    *lock(&RUNNING) = Some(Running {
        dir,
        first_frame: from,
    });
    // The writer runs before any chunk is sealed.
    let _ = queue();
    CONTINUOUS.store(true, Relaxed);
    let chunk_mib = s.chunk >> 20;
    tracing::debug!(
        "pass recorder: continuous recording on from frame {from} into {shown} ({chunks} read-back chunks of \
         {chunk_mib} MiB)"
    );
}

/// Continuous recording ends at the present of `frame`, for `why`.
pub(super) fn toggle_off(frame: u64, why: &str) {
    CONTINUOUS.store(false, Relaxed);
    with_space(|sp| sp.seal());
    // The frames left were recorded while it was on: closed as they are.
    close_session_frames(u64::MAX);
    let Some(ended) = lock(&RUNNING).take() else {
        return;
    };
    let mib = TALLY.session_written.load(Relaxed) >> 20;
    tracing::debug!(
        "pass recorder: continuous recording off at frame {frame} ({why}): frames {}..{frame} in {}, {mib} MiB \
         written so far (the writer finishes the rest)",
        ended.first_frame,
        ended.dir.display(),
    );
}

/// Continuous recording's frames up to `upto` (their lists all submitted):
/// their lines added to the session's index, their constants written.
pub(super) fn close_session_frames(upto: u64) {
    let Some(dir) = session_folder() else {
        return;
    };
    let finished_frames: Vec<Frame> = {
        let mut book = lock(&FRAMES);
        let ready = book.session.iter().take_while(|f| f.number <= upto).count();
        book.session.drain(..ready).collect()
    };
    if finished_frames.is_empty() {
        return;
    }
    TALLY.add(Tally::FramesClosed, finished_frames.len() as u64);
    let dropped = with_space(|sp| sp.dropped.clone());
    let lines = index(&finished_frames, None, None, &dropped);
    send(Job::Tail(dir.join("index.txt"), lines));
    for one in &finished_frames {
        constant_files(&dir, one);
    }
}
