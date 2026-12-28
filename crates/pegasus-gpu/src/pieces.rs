//! Streamed buffers served from the card: each buffer object whose memory
//! lies in the streaming arena gets a "piece", a range of a buffer of ours,
//! and an address of its own that stands for it.
//!
//! **The title's side.** A title buffer object (`rage_gpu_buffer`) keeps its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4,
//! a constant-view record built from it). Both are written by
//! `gbuf_create_resource`, for buffers it makes and for those placed inside
//! a streamed resource; on the console they are the same bytes. The arena
//! (`crate::pager`) holds every streamed buffer's system copy: the bytes the
//! loader read, unchanged until release (`crate::streamed`), and a vertex
//! copy's bytes, rewritten at each fill.
//!
//! **Our side.** The front end replaces `gbuf_create_resource` (its own
//! `pieces.rs`). An object over arena memory gets a piece ([`make`]); its
//! +0x18 keeps pointing at the system copy and its +0x38 receives the
//! piece's address, so every title path that takes +0x38 as a GPU address
//! (root view setters, ray-tracing geometry, views and resource objects the
//! title builds from it) names the piece. Title reads of +0x18 as a GPU
//! address are rewritten to read +0x38.
//!
//! - **Addresses.** The front end reserves a range next to the arena at
//!   start-up and never commits it ([`open`]). A piece address is an ordinary
//!   number below the title's 40 bits, so it can sit anywhere a title address
//!   sits (views, records, the raw-view directory); [`holds`] tells it apart
//!   by range, and a CPU touch through it faults at once. The range is cut
//!   into slots of [`LARGE`] bytes, each a large buffer's or part of an own
//!   buffer's.
//! - **Buffers.** Large buffers are [`LARGE`]-byte UAV buffers on the card
//!   (one raw-view section, `crate::memory`) made on demand; shaders may write
//!   them (the compute graph writes its constants). Pieces use all but the
//!   last [`PAD`] bytes, so a read rounded up past a piece at the end (a
//!   constant view sized up to 256, the packed-index estimate) stays inside.
//!   A piece bigger than [`SPLIT`] gets a committed buffer of its own, its
//!   size plus the pad.
//! - **Memory under a large buffer.** It is a reserved buffer
//!   (`crate::sparse`, class `Geometry`) mapped in [`CHUNK`] steps: a piece
//!   keeps the chunks under it mapped from its making until its space is
//!   free again, and chunks nothing keeps are unmapped after the reserved
//!   buffers' idle time. So the card holds about the pieces' bytes, not whole
//!   buffers (one Series S drive: 611 MB of pieces in four large buffers,
//!   1,024 MB). First-fit placement keeps pieces low and chunks few. Where
//!   the host cannot reserve (`crate::sparse` explains the tiers) a large
//!   buffer is committed whole.
//! - **A piece** starts on 256 bytes (constant-view alignment) and its size
//!   is the object's count times stride rounded up to 256. Each large
//!   buffer tracks its free 256-byte units, placed first fit.
//! - **Getting the bytes up.** At the making the system copy is copied into
//!   upload memory on the making thread (a placed buffer's bytes are final
//!   by then); a vertex copy's bytes go up again at every fill ([`filled`]).
//!   Shared stores upload on the graphics queue with their tile mappings.
//!   Dedicated stores upload on the copy queue ([`take`]). Queued upload
//!   bytes are capped ([`QUEUE_CAP`]); a making over the cap waits up to a
//!   second for a submission to take them. Upload memory is created with no
//!   lock held and cut under the table's lock (`staging`).
//! - **Lifetime.** A piece lives as long as its object: made where the
//!   title makes the object's resource, ended at `gbuf_release` (reached by
//!   every buffer class's destructor while the object has memory or a
//!   resource, and called by the title before it remakes an object;
//!   [`ended`], via the front end's detour). Some placed objects are never
//!   ended (their headers are file data, gone when the chunk is reused), so
//!   a piece also ends when the streaming allocator takes back memory its
//!   system copy touches, a block or a small page's slots (`crate::pager`,
//!   [`released`]). The space of an ended piece, or an own buffer's slots,
//!   is reused only after the host submissions started before the end have
//!   finished. The title frees memory without waiting for the GPU and ties
//!   no free to the lists that use the buffer; a list recorded before and
//!   sent after a free reads whatever the space holds then, as the
//!   console's GPU reads memory the title has freed.
//! - **Objects sharing bytes.** The title makes several objects over one
//!   range or over part of another's (a geometry's vertex buffer and its
//!   meshlet descriptor buffers; map data instance lists inside data another
//!   object holds). Each gets its own piece with the bytes as of its making;
//!   nothing is inferred from two objects meeting, as nothing says whether
//!   the earlier one is still in use. The title's CPU code does not write a
//!   placed buffer after loading, so the copies agree; a shader write
//!   through one object is not visible through another (the compute graph's
//!   constants, the one case, name their source's piece: [`alias_source`]).
//!   Makings over a live piece's bytes are counted.
//! - **Lookups** by address (binds, our reads: [`system`]), by system range
//!   (ends, fills), and by object (the compute graph: [`alias_source`]).
//!
//! **Binds.** Each buffer has one host copy object (`Shadow::pieces`), owned
//! (the card's memory is the only holder) and never refreshed; `crate::shadow`
//! `found` asks [`answer`] before anything else, so every path that reaches
//! the card through a title address serves pieces unchanged. A declared
//! shader write into a piece marks it ([`gpu_written`]): from then on its
//! bytes are the GPU's, and nothing is copied back.
//!
//! **Our own CPU access at a given address.** A piece address is not memory.
//! Reads are sent to the system copy ([`readable`]) and counted when a
//! shader was declared to write the piece; writes are refused and counted
//! ([`refused`]); neither is expected. Copies to or from a piece are made on
//! the card (`crate::list` `copy_owned`).
//!
//! Diagnostics builds report all of it per frame (`report`), together with
//! the assumptions about the title the design depends on.

mod gaps;
mod ledger;
mod slots;
mod tally;
mod upload_memory;

use std::cell::RefCell;
use std::sync::atomic::Ordering::{self, Relaxed};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex, Once, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use crate::host::{SendKind, UploadCopy, submission_marks};
use crate::shadow::Shadow;
use crate::uma_reclaim::{AssetClass, FenceVerifiedCandidate, OS_PAGE, ReclaimCandidate};
use ledger::{Ledger, Record, Retired};
use tally::{count, warn_once};

/// Minimum static `Kind::Placed` / `Kind::VertexCopy` piece size eligible for post-upload DDR5 reclamation.
/// Small pieces (< 8 KiB) are left untouched to preserve any tiny rect/header/fill readers.
const RECLAIM_MIN_BYTES: usize = 2 * OS_PAGE;
/// Conservative GPU submission settle margin for `Kind::VertexCopy` buffers so any dynamic
/// vertex copy refilled shortly after creation is caught by `pieces::filled` and disqualified.
const VERTEX_IMMUTABLE_SETTLE_SUBMISSIONS: u64 = 4;
/// Maximum per-thread queued piece spans before oldest entries drop (bounds non-placing threads).
const PLACED_PIECES_LIMIT: usize = 4096;

thread_local! {
    /// Static read-only `Kind::Placed` / candidate `Kind::VertexCopy` pieces created on this
    /// placing thread since its last `streamed::placed` call: `(piece_address, system_memory, bytes, kind)`.
    static PLACED_PIECES_HERE: RefCell<Vec<(u64, usize, usize, Kind)>> = const { RefCell::new(Vec::new()) };
}

static SAID_RECLAIMED_CPU_READ: Once = Once::new();

/// Fast sampled BLAKE3 content digest over `[memory, memory + bytes)` while hot in L1/L2 cache.
/// Samples up to 256 bytes each from head, middle, and tail plus `(bytes, bind)` so `rt::vault`
/// obtains collision-safe geometry identity without ever re-reading reclaimed DDR5 pages.
fn sample_piece_hash(memory: usize, bytes: usize, bind: u16) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(bytes as u64).to_le_bytes());
    hasher.update(&bind.to_le_bytes());
    if bytes > 0 && memory >= 0x10000 {
        let mut buf = [0u8; 256];
        let mut sample_at = |offset: usize, len: usize| {
            let take = len.min(buf.len());
            if take == 0 {
                return;
            }
            if crate::safecopy::copy_known((memory + offset) as *const u8, buf.as_mut_ptr(), take) {
                hasher.update(&(offset as u64).to_le_bytes());
                hasher.update(&buf[..take]);
            }
        };
        if bytes <= 256 {
            sample_at(0, bytes);
        } else {
            sample_at(0, 256);
            if bytes > 512 {
                sample_at((bytes / 2).saturating_sub(128), 256);
            }
            sample_at(bytes - 256, 256);
        }
    }
    let out = hasher.finalize();
    let b = out.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Bytes of a large buffer, and of one slot of the range.
pub(crate) const LARGE: u64 = 1 << 28;
/// Bytes left free at the end of every buffer.
const PAD: u64 = 1 << 20;
/// A piece's alignment and size step.
const UNIT: u64 = 0x100;
/// Units of a large buffer that pieces may use.
const LARGE_UNITS: u32 = ((LARGE - PAD) / UNIT) as u32;
/// Pieces above this size get a buffer of their own.
const SPLIT: u64 = LARGE / 2;
/// The mapping step of a large buffer's memory: big enough that pieces made
/// and ended each frame seldom map or unmap on the graphics queue,
/// small next to a buffer.
const CHUNK: u64 = 1 << 22;
/// Upload bytes allowed to queue for a submission before a making waits.
const QUEUE_CAP: u64 = 256 << 20;

/// The reserved range's base and usable length (whole slots); length 0
/// until [`open`].
static BASE: AtomicU64 = AtomicU64::new(0);
static SIZE: AtomicU64 = AtomicU64::new(0);

fn range_len() -> u64 {
    SIZE.load(Relaxed)
}

/// Slots in `len` bytes of range.
fn slots(len: u64) -> usize {
    (len / LARGE) as usize
}

/// The first address of `slot`.
fn slot_start(slot: u32) -> u64 {
    BASE.load(Relaxed) + u64::from(slot) * LARGE
}

/// The slot holding `address`, an address inside the range.
fn slot_holding(address: u64) -> u32 {
    ((address - BASE.load(Relaxed)) / LARGE) as u32
}

/// The front end reserved `[base, base + len)` for piece addresses, next to
/// the arena, before the title runs. Only whole slots are used.
pub fn open(start: usize, bytes: usize) {
    let count = slots(bytes as u64);
    let usable = count as u64 * LARGE;
    BASE.store(start as u64, Relaxed);
    SIZE.store(usable, Relaxed);
    slots::reset(count);
    tracing::debug!(
        start = format_args!("{start:#x}"),
        usable = format_args!("{usable:#x}"),
        slots = count,
        "pieces: streamed buffers get addresses in this range"
    );
}

/// The front end could not reserve the range: no buffer will get a piece.
pub fn not_reserved(bytes: usize) {
    tracing::warn!(
        bytes = format_args!("{bytes:#x}"),
        "pieces: no address range could be reserved for them; streamed buffers stay in title memory"
    );
}

/// Whether `address` (the start of `_bytes` bytes) is a piece address, i.e. inside
/// the reserved range. Only the start is tested.
#[inline]
pub fn holds(address: u64, _bytes: u64) -> bool {
    address.wrapping_sub(BASE.load(Relaxed)) < SIZE.load(Relaxed)
}

/// Whether `[lo, hi)` shares any byte with the reserved pieces address range.
#[inline]
pub(crate) fn overlaps(lo: u64, hi: u64) -> bool {
    let size = SIZE.load(Relaxed);
    if size == 0 || lo >= hi {
        return false;
    }
    let base = BASE.load(Relaxed);
    let end = base.saturating_add(size);
    lo < end && hi > base
}

/// Resolves every backing host `ID3D12Resource` covering the pieces span
/// `[lo, hi)` (up to `max_slots` consecutive piece slots). Returns `None`
/// (fail-closed) if any byte falls outside the reserved range, spans more than
/// `max_slots` slots, or hits an unbacked slot.
pub(crate) fn barrier_resources(
    lo: u64,
    hi: u64,
    max_slots: usize,
) -> Option<Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource>> {
    if lo >= hi || !holds(lo, 1) || !holds(hi - 1, 1) {
        return None;
    }
    let first = slot_holding(lo);
    let last = slot_holding(hi - 1);
    let span = (last - first) as usize + 1;
    if span > max_slots {
        return None;
    }
    let mut out: Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource> =
        Vec::with_capacity(span);
    for slot in first..=last {
        let shadow = slots::shadow_of(slot)?;
        let raw = windows::core::Interface::as_raw(&shadow.buffer);
        if !out
            .iter()
            .any(|existing| windows::core::Interface::as_raw(existing) == raw)
        {
            out.push(shadow.buffer.clone());
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Vtables of the two buffer classes pieces are counted by: a buffer placed
/// in a streamed resource (`gbuf_place_from_resource`) and a vertex buffer
/// (`gbuf_vertex_buffer_create`; in the arena, a vertex copy's).
static PLACED_CLASS: AtomicUsize = AtomicUsize::new(0);
static VERTEX_CLASS: AtomicUsize = AtomicUsize::new(0);

/// Set by the front end before the title runs.
pub fn classes(placed_vtable: usize, vertex_vtable: usize) {
    PLACED_CLASS.store(placed_vtable, Relaxed);
    VERTEX_CLASS.store(vertex_vtable, Relaxed);
}

/// What kind of object a piece belongs to, for counting. The placed class
/// is also the class of plain title buffers with no vertex, index or
/// constant bind bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Placed,
    VertexCopy,
    Other,
}

#[cfg(feature = "diagnostics")]
const KIND_NAMES: [&str; 3] = ["placed", "vertex copy", "other"];

fn kind_of(class: usize) -> Kind {
    match class {
        0 => Kind::Other,
        v if v == PLACED_CLASS.load(Relaxed) => Kind::Placed,
        v if v == VERTEX_CLASS.load(Relaxed) => Kind::VertexCopy,
        _ => Kind::Other,
    }
}

static LEDGER: RwLock<Option<Ledger>> = RwLock::new(None);
/// Upload bytes currently queued or being staged for submission; strictly never
/// nested with [`LEDGER`].
static QUEUE_BYTES: Mutex<u64> = Mutex::new(0);
/// Set when copies are queued, so [`take`] can skip the lock when idle.
static COPIES_QUEUED: AtomicBool = AtomicBool::new(false);
/// The soonest submission count anything in `Ledger::waiting` waits for.
static SOONEST_WAIT: AtomicU64 = AtomicU64::new(u64::MAX);
/// The soonest GPU upload fence any pending guest page trim waits for.
static SOONEST_TRIM_FENCE: AtomicU64 = AtomicU64::new(u64::MAX);
/// Notified when a submission takes or unreserves queued upload bytes.
static TAKEN: Condvar = Condvar::new();

fn ledger_read() -> RwLockReadGuard<'static, Option<Ledger>> {
    LEDGER.read().unwrap_or_else(|e| e.into_inner())
}

fn ledger_write() -> RwLockWriteGuard<'static, Option<Ledger>> {
    LEDGER.write().unwrap_or_else(|e| e.into_inner())
}

/// `gbuf_create_resource` (replaced by the front end): the title makes
/// buffer object `object`, of vtable `class` and bind flags `bind`, over
/// `bytes` of memory at `memory`. Arena memory gets a piece: its address is returned (the
/// object's +0x38 from now on) and its bytes are queued to go up. `None` for
/// memory outside the arena, and (counted) when the range or the card has
/// no room, in which case the buffer is served from title memory.
pub fn make(object: usize, class: usize, memory: usize, bytes: usize, bind: u16) -> Option<u64> {
    if range_len() == 0 {
        return None;
    }
    if !crate::pager::in_arena(memory, bytes.max(1)) {
        // The object had a piece over arena memory and was not ended since:
        // that piece is no longer its.
        let had_piece = ledger_read()
            .as_ref()
            .is_some_and(|l| l.by_owner.contains_key(&object));
        if had_piece
            && let Some(l) = ledger_write().as_mut()
            && let Some(&earlier) = l.by_owner.get(&object)
        {
            l.remove(earlier);
            count!(remade, 1);
        }
        return None;
    }
    let _zone = pegasus_tracy::zone!("pieces: made");
    #[cfg(feature = "diagnostics")]
    let started = Instant::now();
    let kind = kind_of(class);
    let size = (bytes as u64).max(1).next_multiple_of(UNIT);
    let content_hash = sample_piece_hash(memory, bytes, bind);
    let retired: Vec<Retired>;
    let (address, making) = {
        let mut held = ledger_write();
        let l = held.get_or_insert_with(Ledger::default);
        retired = l.reclaim();
        // Made again with no end in between: the old piece is not the
        // title's any more.
        if let Some(&earlier) = l.by_owner.get(&object) {
            l.remove(earlier);
            count!(remade, 1);
        }
        let overlapped = l.touching(memory, memory + bytes.max(1));
        if !overlapped.is_empty() {
            count!(overlapping, 1);
            let mut most = 0usize;
            for start in &overlapped {
                if let Some(p) = l.live.get(start) {
                    let shared = (memory + bytes)
                        .min(p.source + p.source_len)
                        .saturating_sub(memory.max(p.source));
                    most = most.max(shared);
                }
            }
            count!(overlap_bytes, most);
            #[cfg(feature = "diagnostics")]
            for start in &overlapped {
                if let Some(p) = l.live.get(start) {
                    tally::overlap(*start, p, l.makings, object, class, memory, bytes, bind);
                }
            }
        }
        let Some((slot, offset, chunks)) = l.room_for(size) else {
            count!(refused, 1);
            return None;
        };
        l.makings += 1;
        let making = l.makings;
        let address = slot_start(slot) + offset;
        l.insert(
            address,
            Record {
                making,
                slot,
                offset,
                size,
                source: memory,
                source_len: bytes,
                owner: object,
                bind,
                kind,
                gpu_owned: false,
                ddr5_reclaimed: false,
                upload_mark: 0,
                dirty_refilled: false,
                content_hash,
                chunks,
                #[cfg(feature = "diagnostics")]
                looked_up: false,
            },
        );
        (address, making)
    };
    if !retired.is_empty() {
        crate::host::reap_now(0, retired);
    }
    count!(made[kind as usize], 1);
    #[cfg(feature = "diagnostics")]
    tally::made_with(bind, kind, class);
    send_up(address, making, memory, bytes, 0);
    // Record eligible static read-only placed geometry & immutable vertex copies (non-UAV,
    // non-CBV, >= 8 KiB) for GPU-fence-verified DDR5 reclamation in `streamed::placed`.
    // Pages are NEVER discarded until GPU upload submission completes (`completed_fence >= upload_fence`).
    if matches!(kind, Kind::Placed | Kind::VertexCopy)
        && (bind & 0x20) == 0
        && (bind & 4) == 0
        && bytes >= RECLAIM_MIN_BYTES
    {
        PLACED_PIECES_HERE.with(|cell| {
            let mut list = cell.borrow_mut();
            if list.len() >= PLACED_PIECES_LIMIT {
                list.clear();
            }
            list.push((address, memory, bytes, kind));
        });
    }
    count!(made_bytes, bytes);
    #[cfg(feature = "diagnostics")]
    count!(made_micros, started.elapsed().as_micros());
    Some(address)
}

/// The piece just made at `piece` went unused (the title's creation failed
/// after it): it ends now.
pub fn unmade(piece: u64) {
    if let Some(l) = ledger_write().as_mut() {
        l.remove(piece);
    }
}

/// The title ends buffer object `object` with memory at `memory`
/// (`gbuf_release`, before it runs): its piece ends. An arena object with
/// no piece is counted (refused one, or one made over a piece address: the
/// compute graph's).
pub fn ended(object: usize, memory: usize) {
    if range_len() == 0 {
        return;
    }
    let mut held = ledger_write();
    let Some(l) = held.as_mut() else { return };
    if let Some(&address) = l.by_owner.get(&object) {
        l.remove(address);
        count!(ended, 1);
    } else if crate::pager::in_arena(memory, 1) {
        count!(ended_unmatched, 1);
    }
}

/// Stable order within each store. The allocator stays present even
/// when full, and on committed fallback where there is no reservation.
pub(crate) struct Uploads<T = UploadCopy> {
    pub(crate) shared: Vec<T>,
    pub(crate) dedicated: Vec<T>,
}

impl<T> Default for Uploads<T> {
    fn default() -> Self {
        Self {
            shared: Vec::new(),
            dedicated: Vec::new(),
        }
    }
}

impl<T> Uploads<T> {
    fn push(&mut self, allocator: Option<&gaps::Gaps>, copy: T) {
        if allocator.is_some() {
            self.shared.push(copy);
        } else {
            self.dedicated.push(copy);
        }
    }
}

#[test]
fn mixed_uploads_keep_full_shared_stores_off_the_dedicated_queue() {
    let mut full = gaps::Gaps::spanning(1);
    assert_eq!(full.claim(1), Some(0));
    let mut batch = Uploads::default();
    batch.push(None, 1);
    batch.push(Some(&full), 2);
    batch.push(None, 3);
    batch.push(Some(&full), 4);
    let taken = std::mem::take(&mut batch);
    assert_eq!(taken.shared, [2, 4]);
    assert_eq!(taken.dedicated, [1, 3]);
    assert!(batch.shared.is_empty() && batch.dedicated.is_empty());
}

/// Queues `len` system bytes at `memory` to be copied `at` bytes into the
/// piece of making `making` at `address`, for the next submission. Nothing
/// is queued if that piece has ended by the time the bytes are staged.
fn send_up(address: u64, making: u64, memory: usize, len: usize, at: u64) {
    if len == 0 {
        return;
    }
    let bytes = len as u64;
    reserve_queue(bytes);
    let Some((upload, upload_offset, cpu, is_bar)) = upload_memory::slice(bytes) else {
        count!(no_staging, 1);
        warn_once(
            &tally::SAID_NO_STAGING,
            "pieces: no upload memory; a piece's bytes were not sent up (said once; counted)",
        );
        unreserve_queue(bytes);
        return;
    };
    let copied = if is_bar {
        crate::bar_memory::copy_title_to_bar(memory as *const u8, cpu, len)
    } else {
        // SAFETY: `cpu` is the start of `len` mapped bytes cut for this request.
        let target = unsafe { std::slice::from_raw_parts_mut(cpu, len) };
        crate::safecopy::copy_known(memory as *const u8, cpu, len)
            || crate::host::read_title(memory as *const u8, target)
    };
    if !copied {
        count!(unreadable, 1);
    }
    let mut held = ledger_write();
    let l = held.get_or_insert_with(Ledger::default);
    let mut destination = None;
    if let Some(p) = l.live.get(&address)
        && p.making == making
        && let Some(store) = l.stores.get(&p.slot)
    {
        destination = Some((store, p.offset));
    }
    let Some((store, piece_offset)) = destination else {
        drop(held);
        unreserve_queue(bytes);
        return;
    };
    l.queued.push(
        store.gaps.as_ref(),
        UploadCopy {
            dest: store.resource.clone(),
            dest_at: piece_offset + at,
            source: upload,
            offset: upload_offset,
            bytes,
            class: SendKind::Pieces,
        },
    );
    l.queued_pieces.push((address, making));
    COPIES_QUEUED.store(true, Ordering::Release);
}

/// Adds `bytes` to the queued upload bytes, first waiting (up to a second,
/// counted) while the queue is non-empty and the addition would pass
/// [`QUEUE_CAP`]. Never nests with [`LEDGER`].
fn reserve_queue(bytes: u64) {
    let queue_cap = if crate::resident::is_active() {
        crate::resident::pieces_queue_cap()
    } else {
        QUEUE_CAP
    };
    let mut qb = QUEUE_BYTES.lock().unwrap_or_else(|e| e.into_inner());
    if *qb > 0 && qb.saturating_add(bytes) > queue_cap {
        count!(waits, 1);
        let deadline = Instant::now() + Duration::from_secs(1);
        while *qb > 0 && qb.saturating_add(bytes) > queue_cap {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining == Duration::ZERO {
                count!(waits_given_up, 1);
                break;
            }
            qb = TAKEN
                .wait_timeout(qb, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
    *qb = qb.saturating_add(bytes);
}

fn unreserve_queue(bytes: u64) {
    let mut qb = QUEUE_BYTES.lock().unwrap_or_else(|e| e.into_inner());
    *qb = qb.saturating_sub(bytes);
    drop(qb);
    TAKEN.notify_all();
}

/// The copies queued for the submission about to start (`Host::pieces_send`,
/// ahead of its lists). A queued destination retains its route and COM
/// reference even if its piece ended while waiting for submission.
pub(crate) fn take() -> Uploads {
    let (started, done) = submission_marks();
    let idle = !COPIES_QUEUED.load(Ordering::Acquire)
        && SOONEST_WAIT.load(Ordering::Acquire) > done
        && SOONEST_TRIM_FENCE.load(Ordering::Acquire) > done;
    if idle {
        return Uploads::default();
    }
    let (outgoing, retired, placed_pages, vertex_pages) = {
        let mut held = ledger_write();
        let Some(l) = held.as_mut() else {
            return Uploads::default();
        };
        let retired = l.reclaim();
        let outgoing = std::mem::take(&mut l.queued);
        let has_uploads = !outgoing.shared.is_empty() || !outgoing.dedicated.is_empty();
        if has_uploads || !l.queued_pieces.is_empty() {
            // Conservative fence stamp: `started + 1` guarantees this submission has
            // fully executed on the GPU once `finished >= upload_fence`, even if
            // `STARTED` has not yet incremented for the current submission.
            l.stamp_submitted_uploads(started.saturating_add(1));
        }
        let (placed_pages, vertex_pages) = l.drain_verified_trims(done);
        COPIES_QUEUED.store(false, Ordering::Release);
        (outgoing, retired, placed_pages, vertex_pages)
    };
    let drained_bytes: u64 = outgoing
        .shared
        .iter()
        .chain(&outgoing.dedicated)
        .map(|c| c.bytes)
        .sum();
    if drained_bytes > 0 {
        unreserve_queue(drained_bytes);
    }
    if !placed_pages.is_empty() {
        crate::uma_reclaim::reclaim_fenced_runs(AssetClass::PlacedGeometry, &placed_pages);
    }
    if !vertex_pages.is_empty() {
        crate::uma_reclaim::reclaim_fenced_runs(AssetClass::StaticVertexBuffer, &vertex_pages);
    }
    if !retired.is_empty() {
        crate::host::reap_now(0, retired);
    }
    outgoing
}

/// `crate::streamed::filled`: the title has rewritten a vertex copy, whose
/// vertex buffer uses `bytes` at `memory`; every piece made over those bytes
/// gets them sent up again.
pub(crate) fn filled(memory: usize, bytes: usize) {
    if range_len() == 0 || bytes == 0 {
        return;
    }
    let (low, high) = (memory, memory + bytes);
    // Per piece: address, making, first memory byte, bytes, offset in piece.
    let refills: Vec<(u64, u64, usize, usize, u64)> = {
        let mut held = ledger_write();
        let Some(l) = held.as_mut() else { return };
        let _ = l.pending_trim.invalidate_range(low, high);
        l.publish_trim_wait();
        let overlapped = l.touching(low, high);
        let refill = |address: u64| {
            let p = l.live.get_mut(&address)?;
            p.dirty_refilled = true;
            #[cfg(feature = "diagnostics")]
            if std::mem::take(&mut p.looked_up) {
                count!(refilled_after_bind, 1);
            }
            let from = low.max(p.source);
            let to = high.min(p.source + p.source_len);
            (to > from).then(|| (address, p.making, from, to - from, (from - p.source) as u64))
        };
        // Collected like the old filter (no buffer when nothing survives).
        overlapped.into_iter().filter_map(refill).collect()
    };
    if refills.is_empty() {
        count!(fills_unmatched, 1);
    }
    for (address, making, from, n, at) in refills {
        send_up(address, making, from, n, at);
        count!(fills, 1);
        count!(fill_bytes, n);
    }
}

/// The streaming allocator takes back `bytes` at `memory`
/// (`crate::pager`): every piece whose system copy touches it ends.
pub(crate) fn released(memory: usize, bytes: usize) {
    if range_len() == 0 {
        return;
    }
    let mut held = ledger_write();
    let Some(l) = held.as_mut() else { return };
    let _ = l
        .pending_trim
        .invalidate_range(memory, memory.saturating_add(bytes.max(1)));
    l.publish_trim_wait();
    for address in l.touching(memory, memory + bytes.max(1)) {
        l.remove(address);
        count!(released, 1);
    }
}

/// The host copy object of the buffer behind piece address `at`
/// (`crate::shadow` `found`, asked first); `None` outside the range or for
/// a slot with no buffer.
#[track_caller]
pub(crate) fn answer(at: u64) -> Option<Arc<Shadow>> {
    if !holds(at, 1) {
        return None;
    }
    let shadow = slots::shadow_of(slot_holding(at));
    #[cfg(feature = "diagnostics")]
    {
        tally::LOOKUPS.note(std::panic::Location::caller(), 1);
        if let Some(l) = ledger_write().as_mut()
            && let Some(start) = l.holding(at).map(|(start, _)| start)
            && let Some(p) = l.live.get_mut(&start)
        {
            p.looked_up = true;
        }
    }
    shadow
}

/// Diagnostics: an arena address reached the card with no piece behind it
/// (`crate::shadow` `found`); it is served as title memory and counted by
/// the asking place.
#[cfg(feature = "diagnostics")]
pub(crate) fn arena_asked(at_address: u64, asker: &'static std::panic::Location<'static>) {
    tally::ARENA_MISSES.note(asker, 1);
    let block = at_address >> 16;
    let mut blocks = tally::MISSED_BLOCKS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if blocks.len() < 8 && !blocks.contains(&block) {
        blocks.push(block);
    }
}

/// Where the CPU finds the bytes piece address `at` was made from;
/// `None` when no live piece holds it.
pub fn system(at: u64) -> Option<u64> {
    if holds(at, 1) {
        in_system_copy(at).map(|(copy, ..)| copy)
    } else {
        None
    }
}

/// Under the table's lock: the system-copy byte matching piece address `at`, whether a shader
/// was declared to write that piece, and whether its DDR5 pages were reclaimed; `None` when no
/// live piece holds `at`.
fn in_system_copy(at: u64) -> Option<(u64, bool, bool)> {
    let held = ledger_read();
    let (start, p) = held.as_ref()?.holding(at)?;
    Some((
        p.source as u64 + (at - start),
        p.gpu_owned,
        p.ddr5_reclaimed,
    ))
}

/// Content digest `(content_hash, offset_in_piece, piece_source_len)` for a live piece address
/// `at`, computed during `pieces::make` before any DDR5 reclamation.
pub(crate) fn content_digest(at: u64) -> Option<(u64, u64, u64)> {
    if !holds(at, 1) {
        return None;
    }
    let held = ledger_read();
    let (start, p) = held.as_ref()?.holding(at)?;
    Some((p.content_hash, at - start, p.source_len as u64))
}

/// When `at` is inside a live piece whose DDR5 pages have been reclaimed, returns the remaining
/// byte count from `at` to the end of that piece so `bvh::packed_indices` never re-reads
/// discarded zeroed DDR5 pages. Returns `None` for non-pieces or unreclaimed pieces.
pub(crate) fn reclaimed_remaining(at: u64) -> Option<u64> {
    if !holds(at, 1) {
        return None;
    }
    let held = ledger_read();
    let (start, p) = held.as_ref()?.holding(at)?;
    if !p.ddr5_reclaimed {
        return None;
    }
    let offset = (at - start) as usize;
    let rem = p.source_len.saturating_sub(offset) as u64;
    (rem >= 12).then_some(rem)
}

/// Called from `streamed::placed` on the placing thread once all place constructors finish:
/// drains eligible read-only `Kind::Placed` and static `Kind::VertexCopy` pieces created during
/// this placement, validates each lies wholly inside `placed_chunks` and the streaming arena,
/// and stages them into `Ledger::pending_trim` gated strictly on GPU upload completion
/// (`completed_fence >= upload_fence`, never discarding GPU-unread, dirty, or writable pages).
pub(crate) fn reclaim_placed(placed_chunks: &[(usize, usize)]) {
    let from_here = PLACED_PIECES_HERE.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if from_here.is_empty() || !crate::perf_flags::opt_uma_reclaim() {
        return;
    }
    let (_, done) = submission_marks();
    let (placed_pages, vertex_pages) = {
        let mut held = ledger_write();
        let Some(l) = held.as_mut() else {
            return;
        };
        for (piece_addr, at, len, kind) in from_here {
            if !crate::pager::in_arena(at, len.max(1)) {
                continue;
            }
            let Some(end) = at.checked_add(len) else {
                continue;
            };
            let in_chunk = placed_chunks.iter().any(|&(start, size)| {
                start
                    .checked_add(size)
                    .is_some_and(|chunk_end| at >= start && end <= chunk_end)
            });
            if !in_chunk {
                continue;
            }
            let Some((making, upload_mark, dirty_refilled, gpu_owned, bind)) =
                l.live.get(&piece_addr).and_then(|p| {
                    (p.source == at && p.source_len == len && p.kind == kind).then_some((
                        p.making,
                        p.upload_mark,
                        p.dirty_refilled,
                        p.gpu_owned,
                        p.bind,
                    ))
                })
            else {
                continue;
            };
            let (class, settle_submissions) = match kind {
                Kind::Placed => (AssetClass::PlacedGeometry, 0),
                Kind::VertexCopy => (
                    AssetClass::StaticVertexBuffer,
                    VERTEX_IMMUTABLE_SETTLE_SUBMISSIONS,
                ),
                Kind::Other => continue,
            };
            let candidate = FenceVerifiedCandidate {
                candidate: ReclaimCandidate {
                    base: at,
                    len,
                    class,
                    writable: gpu_owned || (bind & 0x20) != 0,
                    shadow_fed: false,
                    cpu_read_needed: (bind & 4) != 0,
                    window_evictable: false,
                },
                upload_fence: upload_mark,
                settle_submissions,
                dirty: dirty_refilled,
                dynamic: false,
                readback: false,
            };
            let _ = l.pending_trim.enqueue(piece_addr, making, candidate);
        }
        l.publish_trim_wait();
        l.drain_verified_trims(done)
    };
    if !placed_pages.is_empty() {
        crate::uma_reclaim::reclaim_fenced_runs(AssetClass::PlacedGeometry, &placed_pages);
    }
    if !vertex_pages.is_empty() {
        crate::uma_reclaim::reclaim_fenced_runs(AssetClass::StaticVertexBuffer, &vertex_pages);
    }
}

/// Which of our reads asks [`readable`].
#[derive(Clone, Copy)]
pub(crate) enum PieceReader {
    /// Filling constants or a list's scratch memory (`HostList::defer_fill`).
    Fill,
    /// A table's constant view not on 256 bytes inside a piece (`crate::draw`).
    Constants,
    /// `crate::draw` expanding rectangles.
    RectExpand,
    /// `crate::rt` reading the header in front of a vertex buffer.
    VertexHeader,
    /// Format 53's packed indices (`crate::bvh`).
    PackedIndices,
    /// `Map` of a resource object at a piece (`crate::resource`).
    ObjectMap,
}

#[cfg(feature = "diagnostics")]
const READER_NAMES: [&str; 6] = [
    "fills",
    "constant views",
    "rectangles",
    "vertex headers",
    "packed indices",
    "maps",
];

/// Where to read `bytes` at `address`, an address we were handed: for a
/// piece address, the matching byte of its system copy (counted by reader,
/// and separately when a shader was declared to write the piece, as the
/// card's bytes then differ); otherwise `address` unchanged.
pub(crate) fn readable(address: u64, bytes: u64, who: PieceReader) -> u64 {
    if !holds(address, bytes) {
        address
    } else if let Some((translated, gpu_owned, reclaimed)) = in_system_copy(address) {
        count!(reads[who as usize], 1);
        if gpu_owned {
            count!(reads_of_gpu_owned[who as usize], 1);
        }
        if reclaimed
            && matches!(
                who,
                PieceReader::RectExpand | PieceReader::Fill | PieceReader::ObjectMap
            )
        {
            warn_once(
                &SAID_RECLAIMED_CPU_READ,
                "pieces: CPU reader touched a DDR5-reclaimed static piece (check PEGASUS_UMA_RECLAIM)",
            );
        }
        translated
    } else {
        count!(reads_unmatched, 1);
        address
    }
}

/// As [`readable`], but `None` for a piece a shader was declared to write
/// or whose DDR5 system copy was reclaimed (forcing callers to read the GPU copy).
pub(crate) fn readable_unwritten(address: u64, bytes: u64, who: PieceReader) -> Option<u64> {
    if !holds(address, bytes) {
        return Some(address);
    }
    match in_system_copy(address) {
        None => {
            count!(reads_unmatched, 1);
            Some(address)
        }
        Some((_, true, _)) | Some((_, _, true)) => None,
        Some((translated, false, false)) => {
            count!(reads[who as usize], 1);
            Some(translated)
        }
    }
}

/// Shaders were declared to write `bytes` from `start_address`, at piece
/// addresses (`Shadow::gpu_writes`): the piece belongs to the GPU from now
/// on. Counted by asking place, kind and bind.
#[track_caller]
pub(crate) fn gpu_written(start_address: u64, bytes: u64) {
    let mut held = ledger_write();
    let Some(l) = held.as_mut() else { return };
    let Some(start) = l.holding(start_address).map(|(start, _)| start) else {
        count!(writes_unmatched, 1);
        return;
    };
    let Some(p) = l.live.get_mut(&start) else {
        return;
    };
    p.gpu_owned = true;
    #[cfg(feature = "diagnostics")]
    let (piece_kind, flags) = (p.kind, p.bind);
    let _ = l.pending_trim.invalidate_id(start);
    l.publish_trim_wait();
    #[cfg(feature = "diagnostics")]
    {
        tally::WRITERS.note(std::panic::Location::caller(), 1);
        count!(writes[piece_kind as usize], 1);
        count!(write_bytes, bytes);
        drop(held);
        let mut binds = tally::WRITTEN_BINDS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *binds.entry(flags).or_insert(0) += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = bytes;
}

/// A write we would make ourselves at a piece address.
#[derive(Clone, Copy)]
pub(crate) enum RefusedWrite {
    /// `crate::rt` writing a structure's size after its build.
    PostBuild,
    /// A list's value write (`crate::list` `defer_write_on`).
    ListWrite,
    /// `crate::host` `copy_mapped` doing a title copy, to or from a piece,
    /// on the CPU.
    TitleCopy,
}

const REFUSAL_NAMES: [&str; 3] = ["post-build sizes", "list writes", "title copies in memory"];

/// Our write at a piece address is refused: counted, and the first of each
/// kind logged.
pub(crate) fn refused(kind: RefusedWrite, address: u64, bytes: u64) {
    count!(refusals[kind as usize], 1);
    static LOGGED: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
    LOGGED[kind as usize].call_once(|| {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            bytes,
            "pieces: refused one of our own writes address a piece address ({}; logged once per kind, counted)",
            REFUSAL_NAMES[kind as usize]
        )
    });
}

/// One of our writes into title memory made for the card's work.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(crate) enum OwnWrite {
    /// `crate::queue` writing a value once a list's work is done.
    BottomOfPipe,
    /// `crate::host` `copy_mapped` doing a title copy on the CPU.
    TitleCopy,
}

/// Diagnostics: counts our write of `bytes` at `start` when it touches a
/// live piece's system copy (not expected: the piece would not see it).
#[cfg(feature = "diagnostics")]
pub(crate) fn ours(start: usize, bytes: usize, which: OwnWrite) {
    if range_len() == 0 || !crate::pager::in_arena(start, bytes.max(1)) {
        return;
    }
    let touches = ledger_read()
        .as_ref()
        .is_some_and(|l| !l.touching(start, start + bytes.max(1)).is_empty());
    if touches {
        count!(ours[which as usize], 1);
    }
}

/// `gbuf_uav_alias_slot_create_q` (replaced by the front end): the compute
/// graph asks for `bytes` over the buffer of its source object `source`. The
/// answer is its piece's address, where the title's new buffer is made.
/// `None` (counted) for a source without a piece; a size reaching past the
/// piece is counted but the address still given.
pub fn alias_source(source: usize, bytes: u64) -> Option<u64> {
    if range_len() == 0 {
        return None;
    }
    let held = ledger_read();
    let l = held.as_ref()?;
    let Some(&address) = l.by_owner.get(&source) else {
        count!(alias_unmatched, 1);
        return None;
    };
    if let Some((start, p)) = l.holding(address)
        && address - start + bytes > p.size
    {
        count!(alias_past_end, 1);
    }
    Some(address)
}

/// Diagnostics count: the ray-tracing input reads the 32 bytes in front of
/// the vertex buffer at `vertices` from `header_at` (`crate::rt`); counted
/// when `vertices` is a piece address and `header_at` lies outside its
/// piece (the format's header is shorter than what the input reads).
pub(crate) fn header(header_at: u64, vertices: u64) {
    #[cfg(not(feature = "diagnostics"))]
    let _ = (header_at, vertices);
    #[cfg(feature = "diagnostics")]
    {
        if !holds(vertices, 1) {
            return;
        }
        let held = ledger_read();
        let Some(l) = held.as_ref() else { return };
        let header_piece = l.holding(header_at).map(|(start, _)| start);
        let vb_piece = l.holding(vertices).map(|(start, _)| start);
        if header_piece.is_none() || header_piece != vb_piece {
            count!(header_outside, 1);
        }
    }
}

/// The copy queue was made to wait for tile mappings of the pieces' buffers
/// before a submission's copies (`Host::copies_wait_for_tiles`).
pub(crate) fn copy_queue_waited() {
    count!(copy_waits, 1);
}

/// Rectangle expansion found a piece's system copy gone at submission
/// (`crate::draw`), and zeroed its vertices.
pub(crate) fn rect_copy_gone() {
    count!(rects_gone, 1);
}

/// `Host::pieces_send` sent `batch` up ahead of a submission.
pub(crate) fn sent(batch: &[UploadCopy]) {
    count!(sent, batch.len());
    count!(sent_bytes, batch.iter().map(|c| c.bytes).sum::<u64>());
}

/// The per-frame lines of diagnostics builds, once the range is open.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    tally::report(frame_count);
}

#[cfg(test)]
mod pins;

#[cfg(test)]
mod fence_trim_tests {
    use super::*;

    fn make_test_record(
        making: u64,
        source: usize,
        source_len: usize,
        kind: Kind,
        bind: u16,
    ) -> Record {
        Record {
            making,
            slot: 0,
            offset: 0,
            size: (source_len as u64).next_multiple_of(UNIT),
            source,
            source_len,
            owner: 0x1000 + making as usize,
            bind,
            kind,
            gpu_owned: false,
            ddr5_reclaimed: false,
            upload_mark: 0,
            dirty_refilled: false,
            content_hash: 0,
            chunks: None,
            #[cfg(feature = "diagnostics")]
            looked_up: false,
        }
    }

    #[test]
    fn ledger_fence_verified_trim_blocks_premature_reclaim_and_invalidates_dirty_buffers() {
        let mut ledger = Ledger::default();
        let placed_va = 0x5000_0000usize;
        let vertex_va = 0x5004_0000usize;
        let dirty_vb_va = 0x5008_0000usize;
        let len = 4 * OS_PAGE;

        ledger.insert(
            0x40_0000_0000,
            make_test_record(1, placed_va, len, Kind::Placed, 0),
        );
        ledger.insert(
            0x40_0001_0000,
            make_test_record(2, vertex_va, len, Kind::VertexCopy, 0),
        );
        ledger.insert(
            0x40_0002_0000,
            make_test_record(3, dirty_vb_va, len, Kind::VertexCopy, 0),
        );
        ledger.queued_pieces.push((0x40_0000_0000, 1));
        ledger.queued_pieces.push((0x40_0001_0000, 2));
        ledger.queued_pieces.push((0x40_0002_0000, 3));

        for (id, making, base, class, settle) in [
            (
                0x40_0000_0000u64,
                1u64,
                placed_va,
                AssetClass::PlacedGeometry,
                0u64,
            ),
            (
                0x40_0001_0000,
                2,
                vertex_va,
                AssetClass::StaticVertexBuffer,
                VERTEX_IMMUTABLE_SETTLE_SUBMISSIONS,
            ),
            (
                0x40_0002_0000,
                3,
                dirty_vb_va,
                AssetClass::StaticVertexBuffer,
                VERTEX_IMMUTABLE_SETTLE_SUBMISSIONS,
            ),
        ] {
            let cand = FenceVerifiedCandidate {
                candidate: ReclaimCandidate {
                    base,
                    len,
                    class,
                    writable: false,
                    shadow_fed: false,
                    cpu_read_needed: false,
                    window_evictable: false,
                },
                upload_fence: 0,
                settle_submissions: settle,
                dirty: false,
                dynamic: false,
                readback: false,
            };
            assert!(ledger.pending_trim.enqueue(id, making, cand));
        }

        // Before GPU upload submission (upload_fence == 0): ZERO pages reclaimed!
        assert_eq!(ledger.drain_verified_trims(500), (vec![], vec![]));
        assert!(!ledger.live[&0x40_0000_0000].ddr5_reclaimed);

        // Submission #20 takes the upload batch.
        ledger.stamp_submitted_uploads(20);
        assert_eq!(ledger.live[&0x40_0000_0000].upload_mark, 20);
        assert_eq!(ledger.live[&0x40_0001_0000].upload_mark, 20);

        // Before fence 20 completes (done = 19): STILL zero pages reclaimed!
        assert_eq!(ledger.drain_verified_trims(19), (vec![], vec![]));

        // Simulate `pieces::filled` marking `dirty_vb_va` dirty before settle fence 24.
        ledger.live.get_mut(&0x40_0002_0000).unwrap().dirty_refilled = true;
        let _ = ledger
            .pending_trim
            .invalidate_range(dirty_vb_va, dirty_vb_va + len);

        // At fence 20: ONLY the static placed buffer drains; static vertex waits for 20 + 4 = 24.
        let (placed_20, vertex_20) = ledger.drain_verified_trims(20);
        assert_eq!(placed_20, vec![(placed_va, placed_va + len)]);
        assert!(vertex_20.is_empty());
        assert!(ledger.live[&0x40_0000_0000].ddr5_reclaimed);
        assert!(!ledger.live[&0x40_0001_0000].ddr5_reclaimed);
        assert!(!ledger.live[&0x40_0002_0000].ddr5_reclaimed);

        // At fence 23: static vertex still parked.
        assert_eq!(ledger.drain_verified_trims(23), (vec![], vec![]));

        // At fence 24: immutable static vertex buffer drains; dirty refilled vertex NEVER trims!
        let (placed_24, vertex_24) = ledger.drain_verified_trims(24);
        assert!(placed_24.is_empty());
        assert_eq!(vertex_24, vec![(vertex_va, vertex_va + len)]);
        assert!(ledger.live[&0x40_0001_0000].ddr5_reclaimed);
        assert!(!ledger.live[&0x40_0002_0000].ddr5_reclaimed);
    }

    #[test]
    fn rwlock_ledger_allows_concurrent_readers_and_queue_bytes_backpressure_wakes() {
        // 1. Holding a shared read lock on this thread proves pure read queries
        //    acquire `ledger_read()` concurrently without blocking.
        {
            let _reader = ledger_read();
            let _ = in_system_copy(0);
            let _ = content_digest(0);
            let _ = reclaimed_remaining(0);
            let _ = alias_source(0, 64);
        }

        // 2. On non-diagnostics release builds, `header` is a pure no-op and never
        //    locks `LEDGER` even if a write guard is held on this thread.
        #[cfg(not(feature = "diagnostics"))]
        {
            let _writer = ledger_write();
            header(0, 0);
        }

        // 3. Decoupled `QUEUE_BYTES` enforces cap backpressure and wakes promptly on
        //    `unreserve_queue`, with exact accounting even under concurrent waiters.
        let cap = if crate::resident::is_active() {
            crate::resident::pieces_queue_cap()
        } else {
            QUEUE_CAP
        };
        let extra = 4096u64;
        reserve_queue(cap);
        assert_eq!(*QUEUE_BYTES.lock().unwrap(), cap);

        let started = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let started_bg = Arc::clone(&started);
        let finished_bg = Arc::clone(&finished);
        let waiter = std::thread::spawn(move || {
            started_bg.store(true, Ordering::Release);
            reserve_queue(extra);
            finished_bg.store(true, Ordering::Release);
        });

        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(25));
        assert!(
            !finished.load(Ordering::Acquire),
            "reserve_queue must wait while queue is at cap"
        );

        let release_at = Instant::now();
        unreserve_queue(cap);
        waiter.join().unwrap();
        assert!(
            release_at.elapsed() < Duration::from_millis(500),
            "unreserve_queue must wake waiting reserver promptly"
        );
        assert_eq!(*QUEUE_BYTES.lock().unwrap(), extra);
        unreserve_queue(extra);
        assert_eq!(*QUEUE_BYTES.lock().unwrap(), 0);
    }
}
