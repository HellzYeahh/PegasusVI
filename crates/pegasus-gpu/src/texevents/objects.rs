//! Texture objects the title fills (object objects created at an address,
//! committed or in a heap, with no target, depth or unordered-access flag),
//! and textures placed views show over such an object's memory: their host
//! copies take their contents from the title's events.
//!
//! A host copy is filled whole from the texture's memory when it is made,
//! once an event has said the memory is written ([`object_made`]), and
//! again at every event: the last Unmap closing Maps of which a lock may
//! have written ([`object_unmapped`]), and the video player's write-back of
//! a decoded set ([`video_written`]). Each upload goes into every host copy
//! of a title-filled texture at the address, ahead of the next submission's
//! lists (`Host::object_send`, `super::take_objects`). Until its first
//! event a host copy holds zeros.
//!
//! A texture whose contents are the host's (target or unordered-access
//! flag, or written by a host copy or resolve) is never refilled from title
//! memory, except by the title's own lock that writes it: the last Unmap of
//! such a lock says the memory holds its contents then, and it goes into
//! the texture's own host copy ([`lock_written`]).

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Weak};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Resource};

use super::hash_checks_on;
use super::shape::{CopyPlan, Piece, copy_plan_for, hash_pieces, join_pieces, level_pieces};
use super::tally::*;
use super::upload::{Reader, upload_then_kind, with_queue, with_runs};
use crate::object::This;
use crate::resource::{HostTexture, TextureAt};

/// The reason a video write-back (`tex_bink_writeback_frame_planes`) did
/// nothing, as the front end's detour reads it after the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoIdle {
    /// The player owns no plane textures (player+408 nonzero), so it
    /// decodes nothing and nothing is drawn.
    NoPlanes,
    /// The player is not playing (byte player+452 is not 9).
    Stopped,
    /// The set index (player+108) is past the player's sets.
    BadSet,
}

/// The write-back did nothing, for `reason` (counted).
pub fn video_skipped(reason: VideoIdle) {
    let which = match reason {
        VideoIdle::NoPlanes => VIDEO_IDLE_NO_PLANES,
        VideoIdle::Stopped => VIDEO_IDLE_STOPPED,
        VideoIdle::BadSet => VIDEO_IDLE_BAD_SET,
    };
    add(which, 1);
}

/// Per host subresource, the footprint of its bytes in upload memory.
pub(crate) type SubresourceCopies = Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>;

/// An upload into a title texture object's host copy; the lists'
/// state tracking moves (`super::take_objects`).
pub(crate) struct TitleObjectUpload {
    pub(crate) host: Arc<HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: SubresourceCopies,
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for TitleObjectUpload {}

/// The last thing that filled the host copies at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Fill {
    /// A host copy was made and filled from the memory as it was.
    #[default]
    AtMaking,
    /// The last Unmap after locks where at least one may have written.
    LastUnmap,
    /// A video write-back: plane `plane` (Y, cR, cB, A, H) of set `set`.
    VideoPlane { plane: u32, set: u32 },
}

/// Texture memory at a window-B address: what its last event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Statement {
    last: Fill,
    /// A title event (an Unmap after a write, a video write-back) has said
    /// the memory filled: only then does a host copy made later take its
    /// contents from it and count as fed.
    said_filled: bool,
    /// The first title level the last event covered (0: all) and the pieces
    /// of memory holding them (none: the whole `span`).
    first_level: u32,
    pieces: Vec<Piece>,
    /// Events here so far.
    event_count: u64,
    /// Bytes the last event's textures take, the hash of what was read
    /// (with the check), the event's frame, and the frame of the last check
    /// at a use.
    span: usize,
    digest: Option<blake3::Hash>,
    event_frame: u64,
    checked_in: u64,
}

impl Statement {
    /// Event `event` read `pieces` (`span` bytes, hashed as `digest`) for
    /// levels from `first_level`, in `frame`. Any event but a making says
    /// the memory filled; a making leaves that as it was.
    fn restate(
        &mut self,
        event: Fill,
        first_level: u32,
        pieces: Vec<Piece>,
        span: usize,
        digest: Option<blake3::Hash>,
        frame: u64,
    ) {
        self.last = event;
        self.said_filled |= event != Fill::AtMaking;
        self.first_level = first_level;
        self.pieces = pieces;
        self.event_count += 1;
        self.span = span;
        self.digest = digest;
        self.event_frame = frame;
        self.checked_in = 0;
    }
}

/// How a title texture detiles into the host copy it was worked out for.
struct Detiling {
    host: Weak<HostTexture>,
    layout: pegasus_formats::texture::Layout,
    /// Copy plans by the first level uploaded (0: all).
    plans: Vec<(u32, Arc<CopyPlan>)>,
}

/// A title texture's Maps not closed yet: their frames (oldest first; an
/// Unmap closes the newest), whether a lock among them may have written,
/// and whether one stated a writing mode (an Unmap with no mode counts as a
/// write only for a texture the title fills).
#[derive(Default)]
pub(super) struct OpenMaps {
    pub(super) frames: Vec<u64>,
    may_have_written: bool,
    mode_stated: bool,
}

/// Frames after which a Map left open is one its title keeps (a pointer
/// kept for reading): an Unmap after a write whose other open Maps are all
/// older is the event though they stay open (counted).
const KEPT_AFTER_FRAMES: u64 = 2;

impl OpenMaps {
    /// Whether the newest open Map is recent, not one kept by its title.
    pub(super) fn recent(&self, frame: u64) -> bool {
        match self.frames.last() {
            Some(&newest) => frame <= newest + KEPT_AFTER_FRAMES,
            None => false,
        }
    }
}

/// Everything kept about title texture objects, under one lock.
#[derive(Default)]
struct ObjectBook {
    /// By window-B address.
    statements: BTreeMap<u64, Statement>,
    /// By object.
    detiling: crate::host::FastMap<usize, Detiling>,
    open_maps: crate::host::FastMap<usize, OpenMaps>,
    /// The set each video player wrote back last.
    video_sets: crate::host::FastMap<usize, u32>,
    /// Diagnostics: what is known of each title texture, by object.
    #[cfg(feature = "diagnostics")]
    known: crate::host::FastMap<usize, Known>,
}

static TITLE_OBJECTS: Mutex<Option<ObjectBook>> = Mutex::new(None);

/// Runs `work` on the book under its lock, for the closure only.
fn with_book<R>(work: impl FnOnce(&mut ObjectBook) -> R) -> R {
    let mut guard = TITLE_OBJECTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    work(guard.get_or_insert_default())
}

/// Whether any host copy was ever fed: until then [`serves`] answers with
/// no lock.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
static EVER_FED: AtomicBool = AtomicBool::new(false);

/// The read-only lock mode at `rage_tex_lock` +60 (`tex_lock` keeps it
/// from Map).
const READ_ONLY_LOCK: u8 = 1;

thread_local! {
    /// The mode of the lock `tex_unlock` is closing on this thread (0: none),
    /// left by the front end's detour for the Unmap the function makes.
    static CLOSING_LOCK: Cell<u8> = const { Cell::new(0) };
}

/// The calling thread enters `tex_unlock` 0x144E8ABE0 with a lock of `mode`
/// (`rage_tex_lock` +60: 1 read, 2 write, 3 read-write, 4 discard, 5 no
/// overwrite), or (`None`) leaves it. Its Unmap takes the mode
/// ([`object_unmapped`]).
pub fn unlocking(lock_mode: Option<u8>) {
    CLOSING_LOCK.set(lock_mode.unwrap_or(0));
}

/// Diagnostics: what is known of a title texture.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Known {
    made_as: Option<crate::resource::MadeBy>,
    /// The title's call chain when it was created.
    creation_chain: [u64; crate::writers::CHAIN_DEPTH],
    map_count: u64,
    /// Unmaps after a read lock, after a writing lock, and with no mode.
    unmaps_by_mode: [u64; 3],
    /// Uploads at its events (its making included) and the last one's
    /// frame.
    event_uploads: u64,
    last_upload_frame: u64,
    /// Bytes absent at its last fill's read.
    absent_at_last: u64,
}

/// Diagnostics: a title texture as far as it is known.
#[cfg(feature = "diagnostics")]
pub(crate) fn seen(object: This) -> String {
    let frame = crate::frame::frame_index();
    with_book(|book| {
        let Some(known) = book.known.get(&(object as usize)) else {
            return "nothing seen of it".to_owned();
        };
        let still_open = book
            .open_maps
            .get(&(object as usize))
            .map_or(0, |open| open.frames.len());
        let frames_ago = match known.event_uploads {
            0 => 0,
            _ => frame.saturating_sub(known.last_upload_frame),
        };
        let created = match known.made_as {
            Some(kind) => kind.words(),
            None => "before the texture events",
        };
        let [read_locks, writing_locks, modeless] = known.unmaps_by_mode;
        format!(
            "created {created} (return chain {}); {} maps ({still_open} open); unmaps of read locks {read_locks}, \
             of writing locks {writing_locks}, without a mode {modeless}; {} uploads at its events (last \
             {frames_ago} frames ago)",
            crate::writers::chain_text(&known.creation_chain),
            known.map_count,
            known.event_uploads,
        )
    })
}

/// A title texture was created as `kind`; counted if the title fills it.
pub(crate) fn object_created(object: This, kind: crate::resource::MadeBy) {
    if crate::resource::title_fills(object) {
        add(OBJECTS_BORN + kind.slot(), 1);
    }
    // A new object at this memory: what earlier objects' events said of
    // the bytes says nothing of this one's (in a run, streamed textures
    // created where another had been filled were taken as filled at their
    // making).
    if kind != crate::resource::MadeBy::PlacedView
        && let Some((memory, _)) = crate::resource::texture_memory(object)
    {
        with_book(|book| book.statements.remove(&(memory as u64)));
    }
    #[cfg(feature = "diagnostics")]
    {
        let known = Known {
            made_as: Some(kind),
            creation_chain: crate::writers::caller_chain(),
            ..Known::default()
        };
        with_book(|book| book.known.insert(object as usize, known));
    }
}

/// The title released texture `object`: what was kept for it goes.
pub(crate) fn object_released(object: This) {
    let key = object as usize;
    with_book(|book| {
        book.detiling.remove(&key);
        book.open_maps.remove(&key);
        #[cfg(feature = "diagnostics")]
        book.known.remove(&key);
    });
}

/// A Map of texture `object` handed the title its memory.
pub(crate) fn object_mapped(object: This) {
    let frame = crate::frame::frame_index();
    with_book(|book| {
        let open = book.open_maps.entry(object as usize).or_default();
        open.frames.push(frame);
        #[cfg(feature = "diagnostics")]
        if let Some(known) = book.known.get_mut(&(object as usize)) {
            known.map_count += 1;
        }
    });
}

/// What an Unmap closing open Maps found of them: whether a lock among them
/// may have written, and whether one stated a writing mode.
#[derive(Clone, Copy)]
struct Closed {
    may_have_written: bool,
    mode_stated: bool,
}

/// The title unmapped texture `object`. The last Unmap of the open Maps,
/// if a lock among them may have written (any mode but read; an Unmap with
/// no mode, not made by `tex_unlock`, counts as a write for a texture the
/// title fills), is the event: the memory goes up whole into every host
/// copy of a title-filled texture there (its own, and for an object at an
/// address those of the textures placed views of its memory show), ahead of
/// the next submission. Neither Map nor Unmap says what was written (the
/// Scaleform path maps every level as subresource 0), so the whole texture
/// goes. A host-owned texture goes into its own copy if a lock among them
/// stated a writing mode ([`lock_written`]); with no mode stated it is not
/// uploaded (counted).
pub(crate) fn object_unmapped(object: This) {
    let mode = CLOSING_LOCK.get();
    let by_flags = !crate::resource::title_fills(object);
    let by_host_write = crate::texture::host_wrote(object as usize);
    let host_owned = by_flags || by_host_write;
    add(UNMAPS_ALL, 1);
    match mode {
        0 => add(UNMAPS_MODELESS + usize::from(host_owned), 1),
        READ_ONLY_LOCK => add(UNMAPS_READ_LOCK, 1),
        _ => {}
    }
    let this_unmap = Closed {
        may_have_written: mode != READ_ONLY_LOCK,
        mode_stated: mode != READ_ONLY_LOCK && mode != 0,
    };
    let frame = crate::frame::frame_index();
    let closing = with_book(|book| {
        // Columns: read lock, writing lock, no mode.
        #[cfg(feature = "diagnostics")]
        if let Some(known) = book.known.get_mut(&(object as usize)) {
            let column = usize::from(mode != READ_ONLY_LOCK) + usize::from(mode == 0);
            known.unmaps_by_mode[column] += 1;
        }
        close_map(book, object as usize, this_unmap, frame)
    });
    let Some(closed) = closing else {
        add(UNMAPS_STILL_OPEN, 1);
        return;
    };
    if !closed.may_have_written {
        return;
    }
    if host_owned {
        add(UNMAPS_HOST_OWNED, 1);
        if closed.mode_stated {
            lock_written(object, mode, by_flags, by_host_write);
        }
        return;
    }
    if !crate::resource::evented(object) {
        add(UNMAPS_NOT_FOLLOWED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(object) else {
        return;
    };
    add(UNMAPS_WRITING, 1);
    let at = memory as u64;
    let targets = if crate::resource::addressed(object) {
        crate::resource::textures_at(at)
    } else {
        let copy = crate::resource::host_copy_made(object);
        vec![own_target(object, false, desc, copy)]
    };
    if feed(at, targets, Fill::LastUnmap, &UNMAP_COUNTS, 0) == 0 {
        add(UNMAPS_NO_COPY, 1);
    }
}

/// Closes the newest open Map of `key` with an Unmap that found
/// `this_unmap`: what the closed Maps add up to when this Unmap is the
/// event, `None` while recent Maps stay open. An Unmap with no Map seen
/// closes everything.
fn close_map(book: &mut ObjectBook, key: usize, this_unmap: Closed, frame: u64) -> Option<Closed> {
    let Some(open) = book.open_maps.get_mut(&key) else {
        return Some(this_unmap);
    };
    open.frames.pop();
    open.may_have_written |= this_unmap.may_have_written;
    open.mode_stated |= this_unmap.mode_stated;
    let together = Closed {
        may_have_written: open.may_have_written,
        mode_stated: open.mode_stated,
    };
    if open.frames.is_empty() {
        book.open_maps.remove(&key);
        return Some(together);
    }
    if !together.may_have_written || open.recent(frame) {
        return None;
    }
    // The Maps left open are older ones its title keeps: not part of this
    // write.
    add(UNMAPS_PAST_KEPT, 1);
    open.may_have_written = false;
    open.mode_stated = false;
    Some(together)
}

/// A target for [`feed`] built here rather than found at the address.
fn own_target(
    object: This,
    placed_view: bool,
    desc: crate::resource::ResourceDesc,
    copy: Option<Arc<HostTexture>>,
) -> TextureAt {
    TextureAt {
        resource: object,
        for_views: placed_view,
        desc,
        host: copy,
    }
}

/// The last Unmap of host-owned texture `object` after a lock whose mode
/// may write (`mode`, the closing lock's): owned by its flags (`by_flags`:
/// target or unordered access) or because a host copy or resolve wrote it
/// (`by_host_write`). The lock is the title saying its memory holds the
/// contents now, whoever wrote them before: the memory goes up whole into
/// the texture's own host copy ahead of the next submission
/// (`Host::object_send` moves the copy into the copy state and back), and a
/// host copy made after such an event is filled from the memory at its
/// making (`crate::resource::follow_locks`). The texture stays the host's
/// otherwise (a copy into it recorded before this Unmap and submitted after
/// it lands after this upload, as on the console).
///
/// Which bytes the lock wrote cannot be known: bytes a GPU writer wrote
/// that the CPU did not write again are replaced by what the memory held.
/// Counted with diagnostics as a list that recorded the texture in a write
/// state since its last such upload. Depth and multisampled textures are
/// left out ([`crate::resource::lock_excluded`]).
fn lock_written(object: This, mode: u8, by_flags: bool, by_host_write: bool) {
    let Some((memory, desc)) = crate::resource::texture_memory(object) else {
        return;
    };
    if let Some(why) = crate::resource::lock_excluded(object) {
        add(LOCK_EXCLUDED_KIND, 1);
        static EXCLUDED_LOGGED: AtomicU64 = AtomicU64::new(0);
        if EXCLUDED_LOGGED.fetch_add(1, Relaxed) < 16 {
            tracing::debug!(
                object = ?object,
                shape = %crate::resource::shape(object),
                mode,
                "texture events: a lock wrote a {why} texture the host owns; left out by design, not uploaded"
            );
        }
        return;
    }
    let first_time = crate::resource::follow_locks(object);
    let at = memory as u64;
    // Noted before the host copy is looked up: one made from now on fills
    // from this memory at its making (`object_made`).
    with_book(|book| {
        let statement = book.statements.entry(at).or_default();
        statement.last = Fill::LastUnmap;
        statement.said_filled = true;
    });
    let copy = crate::resource::host_copy_made(object);
    if by_host_write {
        add(LOCK_AFTER_HOST_COPY, 1);
    }
    #[cfg(feature = "diagnostics")]
    let gpu_wrote = copy.as_ref().is_some_and(|made| made.take_list_wrote());
    #[cfg(not(feature = "diagnostics"))]
    let gpu_wrote = false;
    if first_time {
        first_lock_named(object, at, mode, by_flags, by_host_write, copy.as_ref());
    }
    if gpu_wrote {
        add(LOCK_AFTER_GPU_WRITE, 1);
        static GPU_WRITE_LOGGED: AtomicU64 = AtomicU64::new(0);
        if GPU_WRITE_LOGGED.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                object = ?object,
                shape = %crate::resource::shape(object),
                host_wrote = by_host_write,
                mode,
                "texture events: a lock wrote a texture a list recorded in a write state since its last lock upload \
                 (or since its host copy was made): GPU-written bytes the lock left alone are replaced by memory"
            );
        }
    }
    let Some(made) = copy else {
        add(LOCK_NO_COPY, 1);
        return;
    };
    let target = own_target(object, false, desc, Some(made));
    feed(at, vec![target], Fill::LastUnmap, &LOCK_COUNTS, 0);
}

/// The first writing lock of a host-owned texture, named in the log (the
/// first 64).
fn first_lock_named(
    object: This,
    at: u64,
    mode: u8,
    by_flags: bool,
    by_host_write: bool,
    copy: Option<&Arc<HostTexture>>,
) {
    static FIRST_LOCKS_LOGGED: AtomicU64 = AtomicU64::new(0);
    if FIRST_LOCKS_LOGGED.fetch_add(1, Relaxed) >= 64 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let history = seen(object);
    #[cfg(not(feature = "diagnostics"))]
    let history = "(creation chain in diagnostics builds)";
    // Who owns the texture, without an allocation.
    let owned_by: &str = if by_flags && by_host_write {
        "its flags (target or unordered access) and a host copy or resolve into it"
    } else if by_flags {
        "its flags (target or unordered access)"
    } else {
        "a host copy or resolve into it"
    };
    let copy_state = match copy {
        Some(made) => format!("made, host layouts {:?}", made.barrier_ranges()),
        None => "none yet (filled at its making)".to_owned(),
    };
    tracing::debug!(
        object = ?object,
        at = format_args!("{at:#x}"),
        shape = %crate::resource::shape(object),
        owned_by,
        mode,
        host_copy = %copy_state,
        seen = %history,
        "texture events: first writing lock of a texture the host owns; its lock writes go into its host \
         copy from now on"
    );
}

/// The host copy `host` of title-filled texture `object` was just made
/// (`crate::resource` `hosted`, under its lock): filled whole from the
/// memory, which holds what the last event left, ahead of the next
/// submission, and fed from then on. One the host wrote is the host's.
pub(crate) fn object_made(object: This, host: &Arc<HostTexture>) {
    if crate::texture::host_wrote(object as usize) {
        add(MAKE_HOST_OWNED, 1);
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(object) else {
        return;
    };
    // Until an event has said this memory filled, its making says nothing
    // of when the bytes are complete (in a run, streamed textures for placed
    // views filled at making changed some 70 frames later with no event):
    // the copy holds zeros until the first event.
    let said_from = with_book(|book| {
        let statement = book.statements.get(&(memory as u64))?;
        statement.said_filled.then_some(statement.first_level)
    });
    let Some(first_level) = said_from else { return };
    let kind = crate::resource::creation(object);
    add(OBJECT_COPIES_FILLED + kind.slot(), 1);
    let is_placed_view = kind == crate::resource::MadeBy::PlacedView;
    let target = own_target(object, is_placed_view, desc, Some(Arc::clone(host)));
    feed(
        memory as u64,
        vec![target],
        Fill::AtMaking,
        &MADE_COUNTS,
        first_level,
    );
}

/// Where one kind of event counts its uploads (each a pair: textures placed
/// views show, the title's own objects), and whether host-written textures
/// are uploaded too (a lock's write).
struct EventCounts {
    fed: usize,
    fed_bytes: usize,
    skipped: usize,
    host_written_too: bool,
}

const VIDEO_COUNTS: EventCounts = EventCounts {
    fed: VIDEO_FED,
    fed_bytes: VIDEO_FED_BYTES,
    skipped: VIDEO_SKIPPED,
    host_written_too: false,
};
const UNMAP_COUNTS: EventCounts = EventCounts {
    fed: UNMAP_FED,
    fed_bytes: UNMAP_FED_BYTES,
    skipped: UNMAP_SKIPPED,
    host_written_too: false,
};
const MADE_COUNTS: EventCounts = EventCounts {
    fed: MAKE_FED,
    fed_bytes: MAKE_FED_BYTES,
    skipped: MAKE_SKIPPED,
    host_written_too: false,
};
const LOCK_COUNTS: EventCounts = EventCounts {
    fed: LOCK_FED,
    fed_bytes: LOCK_FED_BYTES,
    skipped: LOCK_SKIPPED,
    host_written_too: true,
};

/// The memory at window-B `at` goes up whole, read once, into the host copy
/// of every texture in `targets` (title-filled textures starting there,
/// each detiled in its own layout), ahead of the next submission
/// (`super::take_objects`): at the event, never deferred, no event skipped
/// as a repeat. Each copy uploaded is fed from then on ([`serves`]).
/// Skipped (counted): no host copy (its making fills it), host-written
/// (unless `counts` takes those), no layout, a placed view's texture that
/// does not follow this memory's events. With `first` above 0 only the
/// levels from it of each slice go, and only their pieces are read (a
/// texture whose slices are not the title's goes whole). Returns how many
/// were uploaded.
///
/// A target with no host copy but slots waiting for one (`crate::descriptor`
/// `WAITING`) gets its copy made here, after the statement is recorded and
/// with no objects lock held: its making fills it ([`object_made`]).
fn feed(at: u64, targets: Vec<TextureAt>, event: Fill, counts: &EventCounts, first: u32) -> usize {
    feed_inner(at, targets, event, counts, first, false).0
}

/// Fallback Y-plane texture description kept on the stack when resolving luma
/// dimensions for [`video_plane`] (zero heap allocations).
enum FallbackLumaDesc {
    None,
    /// Live title-owned `ID3D12Resource` (`!for_views`) at this address; takes
    /// precedence over long-lived placed views (`for_views == true`).
    TitleObject(crate::resource::ResourceDesc),
    /// Single placed view (`for_views == true`) with no title object present.
    SinglePlaced(crate::resource::ResourceDesc),
    /// Multiple placed views with no title object; fail open if jobs disagree.
    AmbiguousPlaced,
}

/// Pure luma-dimension selector shared by [`resolve_luma_dims`] and unit tests.
///
/// Prefers the newest live title-owned object (`is_title_object == true`,
/// matching `ADDRESSED` insertion order) over long-lived placed views (`PLACED`
/// entries stay registered for the entire run). When only placed views exist,
/// accepts their dimensions only if every active view agrees; otherwise returns
/// `None` so unknown/recycled addresses fail open to [`MovieClass::InWorldKeepFg`].
pub(super) fn select_luma_dims<F1, F2>(
    job_candidates: impl DoubleEndedIterator<Item = (bool, (u32, u32))> + Clone,
    resolve_title_fallback: F1,
    resolve_single_placed: F2,
) -> Option<(u32, u32)>
where
    F1: FnOnce() -> Option<(u32, u32)>,
    F2: FnOnce() -> Option<(u32, u32)>,
{
    // 1. Live title-owned `ID3D12Resource` already planned as a job (0 extra work).
    if let Some((_, dims)) = job_candidates.clone().rev().find(|&(is_title, _)| is_title) {
        return Some(dims);
    }
    // 2. Live title-owned `ID3D12Resource` present at this address without a host
    //    copy yet (RAGE draws planes via placed views): overrides any stale placed
    //    view left behind by an earlier movie at a recycled address.
    if let Some(dims) = resolve_title_fallback() {
        return Some(dims);
    }
    // 3. No live title object: accept placed-view jobs iff they unanimously agree.
    let mut iter = job_candidates;
    if let Some((_, first)) = iter.next() {
        return iter.all(|(_, dims)| dims == first).then_some(first);
    }
    // 4. Frame 0 before any host copy exists for a placed-only texture.
    resolve_single_placed()
}

fn fallback_desc_for_luma(targets: &[TextureAt]) -> FallbackLumaDesc {
    if let Some(own) = targets.iter().rev().find(|t| !t.for_views) {
        FallbackLumaDesc::TitleObject(own.desc)
    } else if targets.len() == 1 {
        FallbackLumaDesc::SinglePlaced(targets[0].desc)
    } else {
        FallbackLumaDesc::AmbiguousPlaced
    }
}

fn dims_from_desc(desc: &crate::resource::ResourceDesc) -> Option<(u32, u32)> {
    let laid = crate::resource::texture_layout(desc)?;
    let plane0 = laid.planes.first()?;
    Some((plane0.layout.desc.width, plane0.layout.desc.height))
}

fn resolve_luma_dims(jobs: &[Job], fallback: FallbackLumaDesc) -> Option<(u32, u32)> {
    let candidates = jobs.iter().map(|job| {
        (
            job.side == 1,
            (job.layout.desc.width, job.layout.desc.height),
        )
    });
    select_luma_dims(
        candidates,
        || match fallback {
            FallbackLumaDesc::TitleObject(desc) => dims_from_desc(&desc),
            _ => None,
        },
        || match fallback {
            FallbackLumaDesc::SinglePlaced(desc) => dims_from_desc(&desc),
            _ => None,
        },
    )
}

fn feed_inner(
    at: u64,
    targets: Vec<TextureAt>,
    event: Fill,
    counts: &EventCounts,
    first: u32,
    capture_luma_dims: bool,
) -> (usize, Option<(u32, u32)>) {
    let fallback = if capture_luma_dims {
        fallback_desc_for_luma(&targets)
    } else {
        FallbackLumaDesc::None
    };
    let mut copyless = Vec::new();
    let jobs = plan_jobs(targets, counts, first, &mut copyless);
    let luma_dims = if capture_luma_dims {
        resolve_luma_dims(&jobs, fallback)
    } else {
        None
    };
    let fed_count = upload_jobs(at, jobs, event, counts, first);
    for object in copyless {
        let made_now = crate::resource::host_copy_stated(object);
        #[cfg(feature = "diagnostics")]
        if made_now {
            crate::descriptor::STATEMENT_MAKINGS[crate::descriptor::COPY_FOR_WAITING_SLOTS]
                .fetch_add(1, Relaxed);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = made_now;
    }
    (fed_count, luma_dims)
}

/// One target worked out for an upload.
struct Job {
    object: This,
    /// 0: a placed view's texture; 1: the title's object.
    side: usize,
    host: Arc<HostTexture>,
    layout: pegasus_formats::texture::Layout,
    plan: Arc<CopyPlan>,
    pieces: Vec<Piece>,
}

/// The title layout of `target` as detiled into `copy`: kept per object
/// for the copy it was worked out for. `None` for a texture with no single
/// layout or an XOR swizzle.
fn layout_for(
    key: usize,
    target: &TextureAt,
    copy: &Arc<HostTexture>,
) -> Option<pegasus_formats::texture::Layout> {
    let for_this_copy =
        |detiling: &&Detiling| std::ptr::eq(detiling.host.as_ptr(), Arc::as_ptr(copy));
    let known = with_book(|book| {
        let detiling = book.detiling.get(&key).filter(for_this_copy)?;
        Some(detiling.layout.clone())
    });
    if let Some(same_copy) = known {
        return Some(same_copy);
    }
    let planes = crate::resource::texture_layout(&target.desc)?.planes;
    let worked_layout = planes.first()?.layout.clone();
    if worked_layout.desc.swizzle.xor() {
        return None;
    }
    let worked_out = Detiling {
        host: Arc::downgrade(copy),
        layout: worked_layout.clone(),
        plans: Vec::new(),
    };
    with_book(|book| book.detiling.insert(key, worked_out));
    Some(worked_layout)
}

/// The detiling of `target`'s host copy `copy` (worked out once per copy)
/// and the copy plan for levels from `first_level`, with the pieces of
/// memory to read.
fn job_for(
    target: &TextureAt,
    copy: &Arc<HostTexture>,
    first_level: u32,
) -> Option<(pegasus_formats::texture::Layout, Arc<CopyPlan>, Vec<Piece>)> {
    let key = target.resource as usize;
    let layout = layout_for(key, target, copy)?;
    if first_level >= layout.desc.mips {
        return None;
    }
    // Levels from `first_level` of each slice where the slices are the
    // title's; else everything.
    let (plan_from, pieces) = level_pieces(&layout, first_level)
        .map(|pieces| (first_level, pieces))
        .unwrap_or_else(|| (0, vec![(0, layout.size)]));
    let cached = with_book(|book| {
        let detiling = book.detiling.get(&key)?;
        let found = detiling.plans.iter().find(|(level, _)| *level == plan_from);
        found.map(|(_, plan)| Arc::clone(plan))
    });
    let plan = if let Some(plan) = cached {
        plan
    } else {
        // SAFETY: the host texture is alive here.
        let host_desc = unsafe { copy.texture.GetDesc() };
        let fresh = Arc::new(copy_plan_for(&host_desc, plan_from)?);
        with_book(|book| {
            if let Some(detiling) = book.detiling.get_mut(&key) {
                detiling.plans.push((plan_from, Arc::clone(&fresh)));
            }
        });
        fresh
    };
    Some((layout, plan, pieces))
}

/// The upload jobs for `targets`, each skip counted; targets with no host
/// copy go to `copyless`.
fn plan_jobs(
    targets: Vec<TextureAt>,
    counts: &EventCounts,
    first_level: u32,
    copyless: &mut Vec<This>,
) -> Vec<Job> {
    let mut jobs = Vec::with_capacity(targets.len());
    for found in targets {
        let side = usize::from(!found.for_views);
        let skip = || add(counts.skipped + side, 1);
        let Some(copy) = found.host.clone() else {
            skip();
            copyless.push(found.resource);
            continue;
        };
        let host_written = crate::texture::host_wrote(found.resource as usize);
        let unfollowed_view = found.for_views && !crate::resource::evented(found.resource);
        if (host_written && !counts.host_written_too) || unfollowed_view {
            skip();
            continue;
        }
        let Some((layout, plan, pieces)) = job_for(&found, &copy, first_level) else {
            skip();
            continue;
        };
        jobs.push(Job {
            object: found.resource,
            side,
            host: copy,
            layout,
            plan,
            pieces,
        });
    }
    jobs
}

/// Reads the memory at `at` once for every job and queues each job's
/// upload; then records the event's statement. Returns how many were
/// uploaded.
fn upload_jobs(at: u64, jobs: Vec<Job>, event: Fill, counts: &EventCounts, first: u32) -> usize {
    if jobs.is_empty() {
        stated(at, event, first);
        return 0;
    }
    let span = jobs
        .iter()
        .map(|job| job.layout.size as usize)
        .max()
        .unwrap_or(0);
    let all_pieces: Vec<Piece> = jobs
        .iter()
        .flat_map(|job| job.pieces.iter().copied())
        .collect();
    let pieces = join_pieces(all_pieces);
    let mut digest = None;
    let mut fed: Vec<(This, Arc<HostTexture>)> = Vec::with_capacity(jobs.len());
    let ((), _absent) = with_runs(at, span, &pieces, Reader::Object, |tiled| {
        if hash_checks_on() {
            digest = Some(hash_pieces(tiled, &pieces));
        }
        for job in jobs {
            if let Some(object) = upload_one(job, tiled, counts) {
                fed.push(object);
            }
        }
    });
    if fed.is_empty() {
        stated(at, event, first);
        return 0;
    }
    let fed_count = fed.len();
    let frame = crate::frame::frame_index();
    for (_object, copy) in fed {
        if !copy.start_feeding() {
            EVER_FED.store(true, Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        with_book(|book| {
            if let Some(known) = book.known.get_mut(&(_object as usize)) {
                known.event_uploads += 1;
                known.last_upload_frame = frame;
                known.absent_at_last = _absent;
            }
        });
    }
    with_book(|book| {
        let statement = book.statements.entry(at).or_default();
        statement.restate(event, first, pieces, span, digest, frame);
    });
    fed_count
}

/// Detiles one job's bytes from `tiled` into fresh upload memory and queues
/// the upload; the object and copy it fed, or `None` (counted).
fn upload_one(job: Job, tiled: &[u8], counts: &EventCounts) -> Option<(This, Arc<HostTexture>)> {
    // A fed copy that misses an event keeps the last one's contents:
    // counted apart. `detile_into` strictly writes `write_at`, so ReBAR `GPU_UPLOAD` is safe.
    let Some(((buffer, offset, write_at), is_bar)) = upload_then_kind(
        job.plan.total,
        true,
        |_| true,
        |_, piece, is_bar| (piece, is_bar),
    ) else {
        let missed = if job.host.event_fed() {
            FED_MISSED
        } else {
            counts.skipped + job.side
        };
        add(missed, 1);
        return None;
    };
    let source = &tiled[..job.layout.size as usize];
    if !crate::texture::detile_into(&job.layout, source, write_at, &job.plan.parts) {
        add(DETILE_FAILED, 1);
        if job.host.event_fed() {
            add(FED_MISSED, 1);
        }
        return None;
    }
    if is_bar {
        crate::bar_memory::flush_wc();
    }
    add(counts.fed + job.side, 1);
    add(counts.fed_bytes + job.side, job.plan.total);
    // Queued before the copy counts as fed: a list that finds it fed is
    // submitted after this upload's drain.
    let upload = TitleObjectUpload {
        host: Arc::clone(&job.host),
        buffer,
        copies: job.plan.copies_at(offset),
    };
    with_queue(|outbox| outbox.objects.push(upload));
    Some((job.object, job.host))
}

/// Whether a title event has said the memory of `object` filled: a host
/// copy made from now on is filled from it ([`object_made`]).
pub(crate) fn object_told(object: This) -> bool {
    let Some((memory, _)) = crate::resource::texture_memory(object) else {
        return false;
    };
    let at = memory as u64;
    with_book(|book| {
        book.statements
            .get(&at)
            .is_some_and(|statement| statement.said_filled)
    })
}

/// A title event (`fill`, from level `first_level`) said the memory at `at`
/// filled and nothing there was uploaded (no host copy yet, or none could
/// take it). The statement stands: a host copy made from now on is filled
/// from the memory at its making ([`object_made`]), as after an upload (a
/// texture the title makes, locks, fills and unlocks before its first use).
/// Nothing was read, so the check has no hash for it.
fn stated(at: u64, fill: Fill, first_level: u32) {
    if fill == Fill::AtMaking {
        return;
    }
    let frame = crate::frame::frame_index();
    with_book(|book| {
        let statement = book.statements.entry(at).or_default();
        statement.restate(fill, first_level, Vec::new(), 0, None, frame);
    });
}

/// Bink2 `BINKFRAMEPLANESET` plane index for full-resolution luma (`YPlane`),
/// always allocated (`Allocate = 1`). Verified against
/// `Bink2Scarlett.dll!BinkGetFrameBuffersInfo` (`RVA 0x3140`) and
/// `game_scarlett_master.exe` (`0x14532F140`).
pub(super) const BINK_PLANE_Y: u32 = 0;

/// Bink2 `BINKFRAMEPLANESET` plane index for full-resolution alpha (`APlane`),
/// allocated iff `BINKALPHA` (`0x0010_0000`, bit 20) is set. Verified against
/// `Bink2Scarlett.dll!BinkGetFrameBuffersInfo` (`shr ecx, 20; and ecx, 1`) and
/// `game_scarlett_master.exe` (`0x14442EC22`, `[rdi + 0xA8]` -> `player + 0x201`).
pub(super) const BINK_PLANE_ALPHA: u32 = 3;

/// Deterministic Frame Generation classification for a decoded Bink2 clip
/// (Tray 14 exhaustive 515-clip `movies.rpf` census).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MovieClass {
    /// Opaque fullscreen 16:9 pre-rendered 30 FPS FMV (`131 / 515` clips:
    /// `116` FHD `1920×1080`, `14` QHD `2560×1440`, `1` UHD `3840×2160`) ->
    /// suppress Multi-FG to avoid motion-vector-less 30 FPS FMV smearing.
    FullscreenSuppressFg,
    /// In-world TV (`246` `1280×720`), vertical 9:16 phone/social reel
    /// (`67` `720×1280`), square/panoramic billboard (`31`), or `BINKALPHA`
    /// transparent HUD/transition wipe (`40`, incl. `14` `1920×1080` wipes)
    /// (`384 / 515` clips) -> keep Multi-FG active.
    InWorldKeepFg,
}

/// Classifies a decoded Bink2 frame from its Y-plane luma dimensions and
/// whether an active alpha plane ([`BINK_PLANE_ALPHA`], index `3`) is present.
///
/// `Bink2Scarlett.dll!BinkGetFrameBuffersInfo` (`RVA 0x3140`, helper `0x23350`)
/// rounds `YABufferWidth` up to a multiple of 32 and `YABufferHeight` up to a
/// multiple of 16 for every `KB2f..KB2n` stream (`515/515` clips in `movies.rpf`).
/// That pads `1920×1080` to `1920×1088` while leaving `2560×1440` and
/// `3840×2160` exact; zero other clips in `movies.rpf` map to `(1920, 1088)`,
/// so accepting both `(1920, 1080)` and `(1920, 1088)` preserves the exact
/// `131` suppress / `384` keep-FG split with zero false positives.
#[inline]
pub(super) const fn classify_bink_movie_planes(
    luma_width: u32,
    luma_height: u32,
    has_alpha_plane: bool,
) -> MovieClass {
    if has_alpha_plane {
        return MovieClass::InWorldKeepFg;
    }
    match (luma_width, luma_height) {
        (1920, 1080) | (1920, 1088) | (2560, 1440) | (3840, 2160) => {
            MovieClass::FullscreenSuppressFg
        }
        _ => MovieClass::InWorldKeepFg,
    }
}

/// Whether the write-back plane list carries an active alpha plane (`APlane`).
#[inline]
pub(super) fn has_bink_alpha_plane(planes: &[(u32, usize)]) -> bool {
    planes.iter().any(|&(plane, _)| plane == BINK_PLANE_ALPHA)
}

/// Milliseconds since the first ask, plus one (0 stays "never").
fn video_clock_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let since = EPOCH.get_or_init(std::time::Instant::now).elapsed();
    since.as_millis() as u64 + 1
}

/// When any video set was last written back ([`video_clock_ms`]; 0 never).
static LAST_VIDEO_MS: AtomicU64 = AtomicU64::new(0);

/// When an opaque fullscreen 16:9 Bink2 FMV ([`MovieClass::FullscreenSuppressFg`])
/// was last written back ([`video_clock_ms`]; 0 never).
static LAST_FULLSCREEN_FMV_MS: AtomicU64 = AtomicU64::new(0);

/// Records write-back timestamps into `(any_ms, fmv_ms)`: always stamps `any_ms`,
/// and stamps `fmv_ms` only when `luma_dims` classifies as
/// [`MovieClass::FullscreenSuppressFg`] (failing open to [`MovieClass::InWorldKeepFg`]
/// when luma dimensions are unknown).
pub(super) fn record_bink_writeback_clocks(
    any_ms: &AtomicU64,
    fmv_ms: &AtomicU64,
    now_ms: u64,
    luma_dims: Option<(u32, u32)>,
    has_alpha_plane: bool,
) -> MovieClass {
    any_ms.store(now_ms, Relaxed);
    let class = luma_dims.map_or(MovieClass::InWorldKeepFg, |(w, h)| {
        classify_bink_movie_planes(w, h, has_alpha_plane)
    });
    if class == MovieClass::FullscreenSuppressFg {
        fmv_ms.store(now_ms, Relaxed);
    }
    class
}

/// Whether a write-back at `last_ms` (0: none) lies within `window_ms` of
/// `now_ms`.
pub(super) fn bink_active_at(last_ms: u64, now_ms: u64, window_ms: u64) -> bool {
    last_ms > 0 && now_ms.saturating_sub(last_ms) <= window_ms
}

/// Whether [`video_written`] saw any Bink frame within `window_ms`
/// (diagnostics and legacy blanket movie gate).
pub(crate) fn bink_written_within(window_ms: u64) -> bool {
    bink_active_at(LAST_VIDEO_MS.load(Relaxed), video_clock_ms(), window_ms)
}

/// Whether [`video_written`] saw an opaque fullscreen 16:9 Bink2 FMV
/// ([`MovieClass::FullscreenSuppressFg`]) within `window_ms` (default surgical
/// Frame Generation movie gate).
pub(crate) fn bink_fullscreen_fmv_within(window_ms: u64) -> bool {
    bink_active_at(
        LAST_FULLSCREEN_FMV_MS.load(Relaxed),
        video_clock_ms(),
        window_ms,
    )
}

#[cfg(test)]
pub(super) fn set_bink_test_clocks(any_ms: u64, fmv_ms: u64) -> (u64, u64) {
    (
        LAST_VIDEO_MS.swap(any_ms, Relaxed),
        LAST_FULLSCREEN_FMV_MS.swap(fmv_ms, Relaxed),
    )
}

#[cfg(test)]
pub(super) fn current_video_clock_ms() -> u64 {
    video_clock_ms()
}

/// The video player wrote back set `set` of `player`
/// (`tex_bink_writeback_frame_planes` 0x14532F140, which ends
/// `tex_bink_decode_frame` once the decode was waited for): `planes` are
/// its present planes, (index in the set, window-A pointer). Each plane is
/// read whole at its window-B address, where the title created its texture,
/// and detiled for every title texture there with a host copy (the title's
/// object, and textures placed views of its memory show); the copies go
/// ahead of the next submission (`super::take_objects`). No event is
/// skipped as a repeat.
pub fn video_written(
    windows: crate::streamed::PagerWindows,
    player: usize,
    set: u32,
    planes: &[(u32, usize)],
) {
    let _zone = pegasus_tracy::zone!("texture events: video planes written back");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let now_ms = video_clock_ms();
    LAST_VIDEO_MS.store(now_ms, Relaxed);
    add(VIDEO_SETS, 1);
    if with_book(|book| book.video_sets.insert(player, set)) == Some(set) {
        add(VIDEO_REPEAT_SET, 1);
    }
    let has_alpha_plane = has_bink_alpha_plane(planes);
    let mut luma_dims: Option<(u32, u32)> = None;
    for &(plane, window_a) in planes {
        let window_b = windows.bound(window_a) as u64;
        let capture_luma_dims = plane == BINK_PLANE_Y && !has_alpha_plane;
        let plane_dims = video_plane(window_b, window_a, plane, set, capture_luma_dims);
        if capture_luma_dims {
            luma_dims = plane_dims;
        }
    }
    let _ = record_bink_writeback_clocks(
        &LAST_VIDEO_MS,
        &LAST_FULLSCREEN_FMV_MS,
        now_ms,
        luma_dims,
        has_alpha_plane,
    );
    #[cfg(feature = "diagnostics")]
    add(VIDEO_MICROS, began.elapsed().as_micros() as u64);
}

/// One plane of [`video_written`], at window-B `at` (window-A `window_a`).
/// When `capture_luma_dims` is true, returns the Y-plane texture's `(width, height)`
/// resolved from the same `textures_at(at)` lookup without extra table queries.
fn video_plane(
    at: u64,
    window_a: usize,
    plane: u32,
    set: u32,
    capture_luma_dims: bool,
) -> Option<(u32, u32)> {
    let targets = crate::resource::textures_at(at);
    if targets.is_empty() {
        add(VIDEO_NOWHERE, 1);
        static NOWHERE_LOGGED: AtomicU64 = AtomicU64::new(0);
        if NOWHERE_LOGGED.fetch_add(1, Relaxed) < 16 {
            tracing::warn!(
                window_b = format_args!("{at:#x}"),
                window_a = format_args!("{window_a:#x}"),
                plane,
                set = set,
                object_at_window_a = !crate::resource::textures_at(window_a as u64).is_empty(),
                "texture events: a video plane was written back with no title-filled texture at its address"
            );
        }
        return None;
    }
    let fill = Fill::VideoPlane { plane, set };
    let (fed_count, luma_dims) = feed_inner(at, targets, fill, &VIDEO_COUNTS, 0, capture_luma_dims);
    if fed_count > 0 {
        add(VIDEO_PLANES_FED, 1);
    }
    luma_dims
}

/// Whether `object`'s host copy is fed by the title's events ([`feed`]),
/// asked at a use (`crate::texture::used`). Counted; with the check its
/// memory is compared, at most once a frame, with its hash at the
/// address's last event.
#[cfg(feature = "diagnostics")]
pub(crate) fn serves(object: This) -> bool {
    let fed = EVER_FED.load(Relaxed)
        && crate::resource::host_copy_made(object).is_some_and(|h| h.event_fed());
    if fed {
        add(FED_USES, 1);
        if hash_checks_on() {
            fed_check(object);
        }
    }
    fed
}

/// Fed textures seen changed after their event at a use, in all:
/// video planes, other objects.
#[cfg(feature = "diagnostics")]
static DRIFTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Report data: fed textures found changed after their event since the
/// start (video planes, other objects).
#[cfg(feature = "diagnostics")]
pub(super) fn changed_since_start() -> (u64, u64) {
    (DRIFTED[0].load(Relaxed), DRIFTED[1].load(Relaxed))
}

/// What a check at a use reads: the bytes, the pieces of them to hash, the
/// hash at the event, which event that was, and what it was.
#[cfg(feature = "diagnostics")]
struct CheckDue {
    span: usize,
    pieces: Vec<Piece>,
    at_event: blake3::Hash,
    event_count: u64,
    event: Fill,
}

/// Checks a fed texture at a use: hashes its memory and compares with the
/// hash from the address's last event, once a frame per address at most. A
/// difference is a write after the event with no event after it: counted
/// once per change, the first 16 of each kind named. A texture with a Map
/// open is skipped (its event, the Unmap, is still to come). Other than
/// video planes, at most `BUDGET` bytes are hashed a frame.
#[cfg(feature = "diagnostics")]
fn fed_check(object: This) {
    const BUDGET: u64 = 64 << 20;
    static BUDGET_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static HASHED_THIS_FRAME: AtomicU64 = AtomicU64::new(0);
    let Some((memory, _)) = crate::resource::texture_memory(object) else {
        return;
    };
    let at = memory as u64;
    let frame = crate::frame::frame_index();
    if BUDGET_FRAME.swap(frame, Relaxed) != frame {
        HASHED_THIS_FRAME.store(0, Relaxed);
    }
    let due = with_book(|book| {
        let mapped = book.open_maps.get(&(object as usize));
        if mapped.is_some_and(|open| open.recent(frame)) {
            add(CHECK_SKIP_MAPPED, 1);
            return None;
        }
        let statement = book.statements.get_mut(&at)?;
        if statement.checked_in == frame {
            return None;
        }
        let is_video = matches!(statement.last, Fill::VideoPlane { .. });
        let over_budget = HASHED_THIS_FRAME.load(Relaxed) + statement.span as u64 > BUDGET;
        if !is_video && over_budget {
            add(CHECK_SKIP_BUDGET, 1);
            return None;
        }
        statement.checked_in = frame;
        let pieces = match statement.pieces.is_empty() {
            true => vec![(0, statement.span as u64)],
            false => statement.pieces.clone(),
        };
        Some(CheckDue {
            span: statement.span,
            pieces,
            at_event: statement.digest?,
            event_count: statement.event_count,
            event: statement.last,
        })
    });
    let Some(due) = due else {
        return;
    };
    let is_video = matches!(due.event, Fill::VideoPlane { .. });
    if !is_video {
        HASHED_THIS_FRAME.fetch_add(due.span as u64, Relaxed);
    }
    let began = std::time::Instant::now();
    let (now, _) = with_runs(at, due.span, &due.pieces, Reader::HashCheck, |bytes| {
        hash_pieces(bytes, &due.pieces)
    });
    add(CHECK_HASHED, due.pieces.iter().map(|&(_, len)| len).sum());
    let checks = if is_video {
        VIDEO_CHECKS
    } else {
        OBJECT_CHECKS
    };
    add(checks, 1);
    if now != due.at_event {
        drifted(object, at, &due, now, frame, is_video);
    }
    add(CHECK_MICROS, began.elapsed().as_micros() as u64);
}

/// A check found the bytes at `at` hashing to `now`, not to their event's
/// hash: counted once per change (the new hash stands for the event's) if
/// no event came meanwhile, and the first 16 of each kind named.
#[cfg(feature = "diagnostics")]
fn drifted(object: This, at: u64, due: &CheckDue, now: blake3::Hash, frame: u64, is_video: bool) {
    let frames_after = with_book(|book| {
        let statement = book.statements.get_mut(&at)?;
        if statement.event_count != due.event_count {
            return None;
        }
        statement.digest = Some(now);
        Some(frame.saturating_sub(statement.event_frame))
    });
    let Some(frames_after) = frames_after else {
        return;
    };
    let kind = usize::from(!is_video);
    add(if is_video { VIDEO_DRIFT } else { OBJECT_DRIFT }, 1);
    DRIFTED[kind].fetch_add(1, Relaxed);
    static DRIFT_LOGGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    if DRIFT_LOGGED[kind].fetch_add(1, Relaxed) >= 16 {
        return;
    }
    let size = due.span;
    match due.event {
        Fill::VideoPlane { plane, set } => tracing::warn!(
            address = format_args!("{at:#x}"),
            size,
            plane,
            set = set,
            frames_since_event = frames_after,
            "texture events: a video plane changed after its write-back with none since (its bytes at a \
             use differ from those uploaded)"
        ),
        other => tracing::warn!(
            address = format_args!("{at:#x}"),
            size,
            event = ?other,
            frames_since_event = frames_after,
            texture = %crate::resource::describe_at(at, Some(object)),
            "texture events: a texture object changed after its event with none since (a writer with no \
             event)"
        ),
    }
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of texture
/// object `object`; for a host copy the title's events feed, whether
/// pages were absent at its last fill (`crate::texlevels`). A use of one no
/// statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(object: This) {
    if object.is_null() || !crate::resource::evented(object) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(object) else {
        return;
    };
    let absent = with_book(|book| {
        book.known
            .get(&(object as usize))
            .map_or(0, |known| known.absent_at_last)
    });
    if crate::resource::host_copy_fed(object) != Some(true) {
        return;
    }
    let finding = if absent > 0 {
        crate::texlevels::OBJ_MISSING
    } else {
        crate::texlevels::OBJ_FED
    };
    let (w, h, layer_count, level_count, format) = desc.brief();
    let size = crate::resource::texture_layout(&desc)
        .and_then(|t| t.planes.first().map(|p| p.layout.size))
        .unwrap_or(0);
    let describe = || crate::texlevels::TexKey {
        addr: memory as u64,
        size,
        wide: w,
        high: h,
        layers: layer_count,
        levels: level_count,
        dxgi: format,
        in_registry: false,
    };
    crate::texlevels::bound(finding, false, describe, (0, level_count), 0, 0);
}
