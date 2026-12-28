//! Getting what the card wrote back to where the title's CPU reads it.
//!
//! Two kinds of guest data need this.
//!
//! **Textures the CPU reads** ([`buffers`]). Each gets a mirror, a
//! readback buffer of the layer's that the title reads in place of the
//! texture's memory. A copy behind every submission that wrote the texture
//! refills it ([`behind`]); an item's shelf is copied in the title's own
//! list instead. The texture's guest memory keeps what it held: the host's
//! writes stay on the host and nothing lands there. The title reaches a
//! mirror either by address (the water code's targets and the readback
//! items over a card-written texture, whose functions the front end
//! replaces) or through a read Map ([`mapped`]): exposure targets, the
//! trail map's byte grids and the 1k block are Mapped with a read lock,
//! and the Map hands back the mirror's address.
//!
//! No read waits for a copy. The title reads a Mapped target a frame after
//! recording its write and fences nothing (the exposure targets and the
//! byte grids alternate between two targets, so on the console it reads
//! the previous write of the same one); waiting at the Map would stall the
//! recording thread until the card had finished the frame before.
//!
//! With diagnostics, the title's read points (a read Map, the water
//! samplers, the query step) have their mirror judged: had a copy into it
//! run yet, and is one sent two or more frames ago still running
//! ([`check`], `buffers::judge_read`).
//!
//! **Readback objects** ([`readbacks`]). Buffers the title creates with the
//! readback mark and a GPU-write bind, in either heap (the rings of
//! `gbuf_readback_create`), belong to the card from creation
//! (`crate::wcheap::registering`): one card buffer, never refreshed from,
//! asked about, snapshotted or compared with guest memory. The ranges a
//! list declares written in one (shader writes and copies,
//! `crate::shadow::Shadow::gpu_writes`) are copied behind the submission in
//! the same list as the textures' copies, and land at the guest address
//! once it has run. The title's read lock (`gbuf_readback_try_lock`, two to
//! three frames after the mark, no fence) waits for nothing and sees the
//! newest landing. When a lock closes, guest memory is compared with what
//! the layer last left: a CPU write (the vfx triangle collection's seed)
//! goes up whole to the card.

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::Host as LayerHost;
use crate::host::HostList;
use tally::Tally;

/// Logs a warning the first time this call site is reached.
macro_rules! warn_first_time {
    ($($what:tt)*) => {{
        static ONCE_HERE: std::sync::Once = std::sync::Once::new();
        ONCE_HERE.call_once(|| tracing::warn!($($what)*));
    }};
}

pub mod buffers;
pub(crate) mod readbacks;
mod tally;

#[cfg(test)]
mod pins;

/// Whether host resource state `host_state` writes the texture: render target,
/// unordered access, depth write, or the destination of a copy or resolve.
pub(crate) fn writes(host_state: u32) -> bool {
    const WRITING: u32 = (D3D12_RESOURCE_STATE_RENDER_TARGET.0
        | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
        | D3D12_RESOURCE_STATE_DEPTH_WRITE.0
        | D3D12_RESOURCE_STATE_COPY_DEST.0
        | D3D12_RESOURCE_STATE_RESOLVE_DEST.0) as u32;
    host_state & WRITING != 0
}

/// A mirror copy recorded behind a submission and sent in frame `frame_sent`;
/// counted once the submission has run ([`ran`]).
pub(crate) struct Back {
    mirror: Arc<buffers::Mirror>,
    frame_sent: u64,
}

// ----- Counters -----

/// Texture Maps by how they were sorted: a read lock of a texture the host
/// writes or wrote; a read lock of one the title fills and the host never
/// wrote (left alone); a lock that may write; an out pointer that is not a
/// `tex_lock` lock of this resource (mode unknown, left alone).
const MAPS_READ: usize = 0;
const MAPS_READ_TITLE_ONLY: usize = 1;
const MAPS_MAY_WRITE: usize = 2;
const MAPS_UNKNOWN_LOCK: usize = 3;
/// Read Maps of a texture the host writes or wrote, by answer: the mirror;
/// guest memory because no mirror could be had; guest memory because the
/// lock's subresource offset is not 0 (a premise).
const MAPS_GIVEN_MIRROR: usize = 4;
const MAPS_NO_MIRROR: usize = 5;
const MAPS_WITH_OFFSET: usize = 6;
/// Water sampler calls the check saw, per set (+0 A, +1 B); and those of
/// set B on a slot whose written flag is clear (the title reads zeros by
/// its own rule).
#[cfg(feature = "diagnostics")]
const WATER_SAMPLES: usize = 7;
#[cfg(feature = "diagnostics")]
const WATER_SLOT_UNWRITTEN: usize = 9;
const CELLS: usize = 10;

static TALLY: Tally<CELLS> = Tally::new();

// ----- Maps the title takes of textures -----

/// `N` bytes at `at`, read with the fault-guarded copier and, failing
/// that, the title reader.
fn peek<const N: usize>(at: *const u8) -> Option<[u8; N]> {
    let mut bytes = [0u8; N];
    let read = crate::safecopy::copy_known(at, bytes.as_mut_ptr(), N)
        || crate::host::read_title(at, &mut bytes);
    read.then_some(bytes)
}

/// The mode of the title's lock that this Map of `texture` serves, if
/// `lock_out` is such a lock. `tex_lock` (0x145121690) maps a texture with
/// subresource 0, the subresource's range and the lock itself as out
/// pointer (`r9 = rsi = lock` at 0x145121863). So `lock_out` points at a
/// `rage_tex_lock`: its +0x30 is the title's texture, that texture's +0x20
/// is this resource, and its +0x3C is the mode the caller asked for (1 read,
/// 2 write, 3 read-write, 4 discard, 5 no-overwrite) [V]. Anything else
/// gives `None`.
fn lock_mode(texture: crate::object::This, lock_out: *mut *mut u8) -> Option<u8> {
    const TEXTURE_AT: usize = 0x30;
    const RESOURCE_AT: usize = 0x20;
    const MODE_AT: usize = 0x3C;
    if lock_out.is_null() {
        return None;
    }
    let lock: [u8; 64] = peek(lock_out.cast_const().cast())?;
    let texture_object = usize::from_le_bytes(lock[TEXTURE_AT..TEXTURE_AT + 8].try_into().ok()?);
    if texture_object == 0 {
        return None;
    }
    let named: [u8; 8] = peek(texture_object.wrapping_add(RESOURCE_AT) as *const u8)?;
    (usize::from_le_bytes(named) == texture as usize).then_some(lock[MODE_AT])
}

/// The title Maps `texture` with read range `read_range` and out pointer
/// `lock_out` (`crate::resource`'s `map`). Returns the address to hand back
/// in place of the texture's memory, or `None` to keep that memory.
///
/// A read lock (mode 1) of a texture the host writes or wrote means the
/// title's CPU is about to read what the card wrote there (the exposure
/// targets, the trail map's byte grids, the 1k block). It gets the
/// texture's mirror ([`buffers`], [`buffers::ReadbackCase::ReadMap`]), made at the
/// first such Map and refilled behind every submission writing the texture,
/// and once behind the next one for a write sent before the mirror existed.
/// `tex_lock` adds the subresource's offset in its layout to the answer,
/// which is the read range's start (0 for these: one level, one slice). A
/// mirror holds subresource 0 at its start, so a Map with any other offset
/// keeps guest memory (counted, said once). So does a texture `buffers`
/// refuses, with no copies (counted, said once with the reason). Every
/// other Map keeps the texture's memory.
pub(crate) fn map_target(
    texture: crate::object::This,
    read_range: *const std::ffi::c_void,
    lock_out: *mut *mut u8,
) -> Option<*mut u8> {
    let address = can_mirror_map(texture, read_range, lock_out)
        .then(|| buffers::texture_buffer(texture as usize, buffers::ReadbackCase::ReadMap))?
        .inspect_err(|&reason| {
            TALLY.bump(MAPS_NO_MIRROR);
            warn_first_time!(
                resource = texture as usize,
                why = reason,
                "copyback: read Map on a card-written texture found no readback buffer; title memory returned, without the card's texels"
            );
        }).ok()?;
    TALLY.bump(MAPS_GIVEN_MIRROR);
    #[cfg(feature = "diagnostics")]
    buffers::judge_read(address);
    Some(address as *mut u8)
}

fn can_mirror_map(
    texture: crate::object::This,
    read_range: *const std::ffi::c_void,
    lock_out: *mut *mut u8,
) -> bool {
    const MODE_READ: u8 = 1;
    let category = match lock_mode(texture, lock_out) {
        None => MAPS_UNKNOWN_LOCK,
        Some(MODE_READ)
            if crate::resource::title_fills(texture) && !crate::resource::host_wrote(texture) =>
        {
            MAPS_READ_TITLE_ONLY
        }
        Some(MODE_READ) => MAPS_READ,
        Some(_) => MAPS_MAY_WRITE,
    };
    TALLY.bump(category);
    if category != MAPS_READ {
        return false;
    }
    // `D3D12_RANGE::Begin` of the read range: what the title adds to the
    // answer. No range, or none readable, counts as 0.
    let offset = (!read_range.is_null())
        .then(|| peek::<8>(read_range.cast()))
        .flatten()
        .map_or(0, usize::from_le_bytes);
    match offset {
        0 => true,
        _ => {
            TALLY.bump(MAPS_WITH_OFFSET);
            warn_first_time!(
                resource = texture as usize,
                offset = offset,
                "copyback: read Map with an offset on a card-written texture; title memory returned, without the card's texels"
            );
            false
        }
    }
}

// ----- The list behind a submission -----

/// The barriers taking every host texture of `fills` (each once) to where
/// a copy reads it and back again, from the layouts the runs left it in.
/// A texture that needed moving goes into `moved_out`, by host copy address.
fn brackets(
    fills: &[(Arc<buffers::Mirror>, Arc<crate::resource::HostTexture>)],
    compute: bool,
    moved_out: &mut Vec<usize>,
) -> (
    Vec<crate::barriers::TextureBarrier>,
    Vec<crate::barriers::TextureBarrier>,
) {
    let mut seen: Vec<*const crate::resource::HostTexture> = Vec::new();
    let (mut to_source, mut from_source) = (Vec::new(), Vec::new());
    for (_, host_side) in fills {
        let key = Arc::as_ptr(host_side);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let (go, come) =
            crate::barriers::bracket_for(host_side, crate::barriers::ACCESS_COPY_SOURCE, compute);
        if !go.is_empty() {
            moved_out.push(key as usize);
        }
        to_source.extend(go);
        from_source.extend(come);
    }
    (to_source, from_source)
}

/// The list to run behind submission `submission_no` of `lists`. It copies each
/// mirrored texture the runs' lists wrote (and each mirror owed a copy
/// since the last submission) into its mirror, and the ranges of readback
/// objects the lists declared written into staging buffers, leaving every
/// texture in the layouts it had. Called once the runs' layouts are applied
/// (`crate::host`'s `HostList::layouts_submitted`), so each host texture is
/// in the layouts the runs leave it in. Textures moved to the copy layout
/// and back are added to `moved_out` (by host copy) for ordering between
/// the host queues.
pub(crate) fn copy_list_behind(
    layer: &LayerHost,
    lists: &[&HostList],
    submission_no: u64,
    moved_out: &mut Vec<usize>,
) -> Option<ID3D12CommandList> {
    let closing = lists.last()?;
    // Mirrors first: this takes the owed copies.
    let fills = buffers::written(lists);
    let outbound = readbacks::copies(layer, lists, submission_no);
    if fills.is_empty() && outbound.is_empty() {
        return None;
    }
    let frame = crate::frame::frame_index();
    let compute = closing.is_compute_type();
    let (to_copy, back_again) = brackets(&fills, compute, moved_out);
    let recorded = closing.record_behind(|list| {
        // The textures are alive: the runs and `fills` hold them.
        crate::barriers::record_textures(list, &to_copy);
        buffers::record(list, &fills);
        crate::barriers::record_textures(list, &back_again);
        readbacks::record(list, &outbound, compute);
    });
    let Some(copy_list) = recorded else {
        buffers::not_recorded(&fills);
        readbacks::not_recorded(&outbound);
        return None;
    };
    readbacks::recorded(closing, outbound, frame);
    buffers::sent(&fills, frame);
    if !fills.is_empty() {
        let pending = fills
            .into_iter()
            .map(|(mirror, _)| Back {
                mirror,
                frame_sent: frame,
            })
            .collect();
        closing.defer_texture_backs(pending);
    }
    Some(copy_list)
}

/// The mirror copies of a submission that has run: counted
/// (`buffers::ran`), nothing more.
pub(crate) fn ran(arrived: Vec<Back>) {
    for copy in arrived {
        buffers::ran(&copy.mirror, copy.frame_sent);
    }
}

// ----- Judging the title's reads (diagnostics) -----

#[cfg(feature = "diagnostics")]
pub mod check {
    use super::{TALLY, WATER_SAMPLES, WATER_SLOT_UNWRITTEN, buffers};

    /// The water query step reads its target through the mirror at
    /// `mirror_address`.
    pub fn read_buffer(mirror_address: usize) {
        buffers::judge_read(mirror_address);
    }

    /// `tex_water_region_map_sample_q(query_object, ..)` starts: the number of
    /// views is at query+12 and their addresses at +24 and +120, 32 bytes
    /// apart per view, each a region map's mirror.
    pub fn read_views(query_object: usize) {
        const COUNT_AT: usize = 12;
        const FIRST_SET_AT: usize = 24;
        const SECOND_SET_AT: usize = 120;
        const STRIDE: usize = 32;
        if query_object == 0 {
            return;
        }
        let base = query_object as *const u8;
        // SAFETY: the title's query object, which the sampler is reading.
        unsafe {
            let views = base.add(COUNT_AT).cast::<u32>().read_unaligned().min(3) as usize;
            for view in 0..views {
                for at in [FIRST_SET_AT + STRIDE * view, SECOND_SET_AT + STRIDE * view] {
                    buffers::judge_read(base.add(at).cast::<usize>().read_unaligned());
                }
            }
        }
    }

    /// The water set a sampler reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    /// Its value is its counter slot: A 0, B 1.
    pub enum WaterSlot {
        /// Set A, the shallow-water composite, sampled by
        /// `tex_water_query_sample_set_a_q`.
        A,
        /// Set B, the ring of compressed height fields, sampled by
        /// `tex_water_set_b_sample_cpu`.
        B,
    }

    /// A CPU water sampler reads the targets at `targets` (set B: the ring
    /// slot it reads; set A: the current and previous slots), each a
    /// mirror. `slot_written` is set B's slot flag (record+0x30 == 1), `None` for
    /// set A. Every call is counted and every target judged
    /// (`buffers::judge_read`), unless the title reads zeros by its own rule.
    pub fn read_water(which: WaterSlot, targets: &[usize], slot_written: Option<bool>) {
        TALLY.bump(WATER_SAMPLES + which as usize);
        if let Some(false) = slot_written {
            TALLY.bump(WATER_SLOT_UNWRITTEN);
            return;
        }
        targets
            .iter()
            .for_each(|&mirror| buffers::judge_read(mirror));
    }
}

// ----- Frame report (diagnostics) -----

/// The periodic report's copy-back lines, `frames_since` being the frames
/// since the last one (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames_since: f64) {
    use tally::Line;
    let w = TALLY.window();
    let rate = |cell: usize| w.per_frame(cell, frames_since);
    tracing::debug!(
        "{}",
        Line::new(
            "  texture Maps per frame: of a read lock of a texture the host writes or wrote "
        )
        .real(rate(MAPS_READ), 2)
        .say(": answered with its readback buffer ")
        .real(rate(MAPS_GIVEN_MIRROR), 2)
        .say(", with title memory as the buffer was refused ")
        .real(rate(MAPS_NO_MIRROR), 2)
        .say(", as the lock's offset is not 0 ")
        .real(rate(MAPS_WITH_OFFSET), 2)
        .say("; of a read lock of one the title fills and the host never wrote, left alone ")
        .real(rate(MAPS_READ_TITLE_ONLY), 2)
        .say("; of a lock that may write ")
        .real(rate(MAPS_MAY_WRITE), 2)
        .say("; not through a lock of tex_lock's, mode not known ")
        .real(rate(MAPS_UNKNOWN_LOCK), 2)
        .say("; since the start answered with the buffer ")
        .count(w.totals[MAPS_GIVEN_MIRROR])
        .say(", refused ")
        .count(w.totals[MAPS_NO_MIRROR])
        .say(", an offset ")
        .count(w.totals[MAPS_WITH_OFFSET])
        .say("; the Map waits for no copy (0 ms)")
        .finish()
    );
    buffers::report(frames_since);
    readbacks::report(frames_since);
    let set_a = WATER_SAMPLES + check::WaterSlot::A as usize;
    let set_b = WATER_SAMPLES + check::WaterSlot::B as usize;
    tracing::debug!("{}", Line::new("  copies back checked, the CPU water query's samplers per frame: set B (the height fields' ring) ")
        .real(rate(set_b), 1)
        .say(", of them of a slot whose written flag is not set ")
        .real(rate(WATER_SLOT_UNWRITTEN), 2)
        .say(" (zeros by the title's rule); set A (the composite) ")
        .real(rate(set_a), 1)
        .say("; since the start ")
        .count(w.totals[set_b])
        .say(" / ")
        .count(w.totals[set_a])
        .finish());
}
