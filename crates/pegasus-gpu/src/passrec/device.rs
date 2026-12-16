//! The copies recorded on the title's lists: buffers of ours, the textures
//! an execution reads and writes, and its constant views as the card reads
//! them.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::records::{ConstRange, Exec, Fate, Spot, TextureCopy};
use super::settings::{CONST_MAX, CROP_MIN, Settings};
use super::space::{Ask, Denied, Noting, Terms};
use super::tally::Tally;
use super::{CONTINUOUS, TALLY, TableView, with_space};
use crate::barriers::OwnWait;
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::resource::HostTexture;

/// The resource flag of a depth texture.
const DEPTH_FLAG: u32 = 0x2;

/// A committed buffer of ours on heap `kind`, in `state`, counted as
/// diagnostics memory.
pub(super) fn buffer(
    kind: D3D12_HEAP_TYPE,
    size: u64,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: the descriptions live through the call; `out` receives the
    // new resource.
    let created = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut out,
        )
    };
    created.ok()?;
    let fresh = out?;
    crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &heap, &fresh);
    Some(fresh)
}

/// The settings and counters a placement reads now.
fn terms(s: &Settings) -> Terms {
    Terms {
        ring: s.ring,
        chunk: s.chunk,
        backlog: s.backlog,
        continuous: CONTINUOUS.load(Relaxed),
        queued: TALLY.queued.load(Relaxed),
    }
}

fn make_ring(cap: u64) -> Option<ID3D12Resource> {
    buffer(D3D12_HEAP_TYPE_DEFAULT, cap, D3D12_RESOURCE_STATE_COMMON)
}

/// A texture an execution reads or writes: ours, where the execution names
/// it, and the title's resource.
pub(super) struct Seen {
    ours: Arc<HostTexture>,
    named_at: String,
    title: usize,
}

fn listed(seen: &[Seen], ours: &Arc<HostTexture>) -> bool {
    seen.iter().any(|s| Arc::ptr_eq(&s.ours, ours))
}

/// The texture a view shows: the title's resource, and whether the view is
/// unordered access. Buffers are left out.
fn shown_texture(asked: &View) -> Option<(usize, bool)> {
    let placed = crate::descriptor::host::placed_texture(asked);
    let direct = placed.as_ref().unwrap_or(asked);
    let (title, unordered) = match *direct {
        View::Shader(r, _) => (r, false),
        View::Unordered(r, _, _) => (r, true),
        _ => return None,
    };
    let is_buffer = crate::resource::buffer_bytes(title as This).is_some();
    (!is_buffer).then_some((title, unordered))
}

/// Our texture a use of title texture `title` reaches: for unordered access
/// to a depth texture, its colour twin.
fn our_texture(title: usize, unordered: bool) -> Option<Arc<HostTexture>> {
    let ours = crate::resource::host_copy_made(title as This)?;
    let is_depth = ours.bind_flags() & DEPTH_FLAG != 0;
    if !(unordered && is_depth) {
        return Some(ours);
    }
    match crate::resource::host_side(title as This) {
        Some((_, Some(twin))) => Some(Arc::clone(&twin.colour)),
        _ => Some(ours),
    }
}

/// What an execution reads, recorded before it: each distinct constant
/// view, then (if `with_textures`) a copy of each texture it reads. Returns
/// the textures it writes, which [`super::after`] copies.
#[allow(clippy::too_many_arguments)]
pub(super) fn reads(
    own: &HostList,
    s: &Settings,
    exec: &mut Exec,
    bound: &[TableView],
    with_textures: bool,
    colour_targets: &[usize],
    depth_target: Option<(usize, bool)>,
) -> Vec<Seen> {
    let mut card_read = false;
    let mut ranges: Vec<(u64, u32)> = Vec::new();
    for b in bound {
        let View::Constant(address, view_bytes) = b.title_view else {
            continue;
        };
        if ranges.contains(&(address, view_bytes)) {
            continue;
        }
        ranges.push((address, view_bytes));
        let at = format!("{} t{}+{} cbv", b.stage, b.root_param, b.table_index);
        constants(own, s, exec, at, address, view_bytes, &mut card_read);
    }
    if card_read {
        // The execution may write the bytes the copies above read.
        crate::barriers::wait(own, OwnWait::BehindCopy);
    }
    let mut outs: Vec<Seen> = Vec::new();
    if !with_textures {
        return outs;
    }
    let mut read: Vec<Seen> = Vec::new();
    for b in bound {
        let Some((title, unordered)) = shown_texture(&b.title_view) else {
            continue;
        };
        let Some(ours) = our_texture(title, unordered) else {
            continue;
        };
        let access = if unordered { "uav" } else { "srv" };
        let named_at = format!("{} t{}+{} {access}", b.stage, b.root_param, b.table_index);
        if !listed(&read, &ours) {
            let seen = Seen {
                ours: Arc::clone(&ours),
                named_at: named_at.clone(),
                title,
            };
            read.push(seen);
        }
        if unordered && !listed(&outs, &ours) {
            outs.push(Seen {
                ours,
                named_at,
                title,
            });
        }
    }
    for (n, &target) in colour_targets.iter().enumerate() {
        if target == 0 {
            continue;
        }
        if let Some(ours) = crate::resource::host_copy_made(target as This) {
            let named_at = format!("target {n}");
            outs.push(Seen {
                ours,
                named_at,
                title: target,
            });
        }
    }
    if let Some((title, writes_it)) = depth_target
        && title != 0
        && let Some(ours) = crate::resource::host_copy_made(title as This)
    {
        let (into, named) = match writes_it {
            true => (&mut outs, "depth"),
            false => (&mut read, "depth (tested)"),
        };
        into.push(Seen {
            ours,
            named_at: named.to_owned(),
            title,
        });
    }
    for seen in read {
        let from = (&seen.ours, seen.title, seen.named_at);
        let before_copy = texture(own, s, from, "in", exec.id, exec.recorded_at);
        exec.textures.push(before_copy);
    }
    outs
}

/// What an execution wrote, recorded after it.
pub(super) fn writes(
    own: &HostList,
    s: &Settings,
    written: &[Seen],
    exec_id: u64,
    recorded_at: u64,
) -> Vec<TextureCopy> {
    let after_copy = |seen: &Seen| {
        let from = (&seen.ours, seen.title, seen.named_at.clone());
        texture(own, s, from, "out", exec_id, recorded_at)
    };
    written.iter().map(after_copy).collect()
}

/// Block-compressed formats (blocks of 4x4 texels).
pub(super) fn compressed(format: u32) -> bool {
    (70..=84).contains(&format) || (94..=99).contains(&format)
}

/// The part of a `w` x `h` texture the crop takes: left, top, width,
/// height. Depth textures and textures under [`CROP_MIN`] a side are taken
/// whole; a block-compressed part keeps to whole blocks.
pub(super) fn crop_box(s: &Settings, w: u32, h: u32, block: bool, depth: bool) -> [u32; 4] {
    let whole = [0, 0, w, h];
    let Some([fx, fy, fw, fh]) = s.crop else {
        return whole;
    };
    if depth || w.min(h) < CROP_MIN {
        return whole;
    }
    let x0 = ((fx * w as f32) as u32).min(w - 1);
    let y0 = ((fy * h as f32) as u32).min(h - 1);
    let wide = ((fw * w as f32).ceil() as u32).clamp(1, w - x0);
    let high = ((fh * h as f32).ceil() as u32).clamp(1, h - y0);
    if !block {
        return [x0, y0, wide, high];
    }
    let (x0, y0) = (x0 & !3, y0 & !3);
    [
        x0,
        y0,
        wide.next_multiple_of(4).min(w - x0),
        high.next_multiple_of(4).min(h - y0),
    ]
}

/// Records a copy of subresource 0 of a texture on `own` (`from`: ours, the
/// title's resource, and where the execution names it), into the ring or
/// the pool (`side`: `in` before the execution, `out` after). The
/// copy takes the texture from the layout the list's last use of it needs
/// to the copy source's and back (`crate::barriers::read_first`).
fn texture(
    own: &HostList,
    s: &Settings,
    from: (&Arc<HostTexture>, usize, String),
    side: &'static str,
    exec_id: u64,
    recorded_at: u64,
) -> TextureCopy {
    let (tex, title, named_at) = from;
    let ours = Arc::as_ptr(tex) as usize;
    // SAFETY: the texture is alive (`tex` holds it).
    let desc = unsafe { tex.texture.GetDesc() };
    let volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if volume {
        u32::from(desc.DepthOrArraySize)
    } else {
        1
    };
    let (wide, high) = (desc.Width as u32, desc.Height);
    let mut record = TextureCopy {
        side,
        at: named_at,
        title,
        ours,
        format: desc.Format.0 as u32,
        laid_format: 0,
        size: [wide, high, u32::from(desc.DepthOrArraySize)],
        area: [0, 0, wide, high],
        row_pitch: 0,
        row_total: 0,
        state: 0,
        fate: Fate::Declined("not copied"),
    };
    let declined = |mut record: TextureCopy, why: &'static str, counter: Tally| {
        TALLY.bump(counter);
        record.fate = Fate::Declined(why);
        record
    };
    if desc.SampleDesc.Count > 1 || desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return declined(record, "multisampled or a buffer", Tally::OtherKind);
    }
    let Some(last_state) = own.last_use(tex) else {
        return declined(record, "the list has no use of it", Tally::NoUse);
    };
    record.state = last_state;
    // While continuous recording is on, a texture the title fills is copied
    // once a session; an input is copied once a frame.
    let asset = (CONTINUOUS.load(Relaxed) && tex.title_fills()).then_some(title);
    let input = side == "in";
    let earlier = with_space(|sp| sp.earlier(recorded_at, ours, asset, input));
    if let Some((by, at, was_asset)) = earlier {
        let counter = match was_asset {
            true => Tally::SameSession,
            false => Tally::SameFrame,
        };
        TALLY.bump(counter);
        record.fate = Fate::Earlier { by, at };
        return record;
    }
    let is_depth = desc.Flags.0 as u32 & DEPTH_FLAG != 0;
    // A depth texture is copied whole, tens of megabytes a copy; left out
    // with `PEGASUS_RECORD_DEPTH=0`.
    if is_depth && !s.depth {
        return declined(record, "depth textures are left out", Tally::OtherKind);
    }
    record.area = crop_box(s, wide, high, compressed(record.format), is_depth);
    let whole = record.area == [0, 0, wide, high];
    let Some(dev_host) = crate::host::host() else {
        return declined(record, "no host", Tally::OtherKind);
    };
    let [x0, y0, part_w, part_h] = record.area;
    let part_desc = D3D12_RESOURCE_DESC {
        Width: u64::from(part_w),
        Height: part_h,
        DepthOrArraySize: if volume { desc.DepthOrArraySize } else { 1 },
        MipLevels: 1,
        Alignment: 0,
        ..desc
    };
    let mut laid = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut row_count = 0u32;
    let mut row_size = 0u64;
    let mut total = 0u64;
    // SAFETY: one subresource of a valid description; every output is a
    // local of the right type.
    unsafe {
        dev_host.device.GetCopyableFootprints(
            &part_desc,
            0,
            1,
            0,
            Some(&mut laid),
            Some(&mut row_count),
            Some(&mut row_size),
            Some(&mut total),
        )
    };
    if row_count == 0 || total == 0 || total == u64::MAX {
        return declined(record, "no footprint", Tally::OtherKind);
    }
    record.laid_format = laid.Footprint.Format.0 as u32;
    record.row_pitch = laid.Footprint.RowPitch;
    record.row_total = row_count * slices;
    let bytes = u64::from(record.row_pitch) * u64::from(record.row_total);
    let ask = Ask {
        len: bytes,
        recorded_at,
        tail: record.file_tail(exec_id),
        head: Some(record.prb_words()),
    };
    let noting = Noting {
        host: ours,
        input,
        asset,
        exec: exec_id,
        place: &record.at,
    };
    let placed =
        with_space(|sp| sp.texture_room(terms(s), s.copies, ask, noting, make_ring, &TALLY));
    let (dest_buf, offset, spot) = match placed {
        Ok(room) => room,
        Err(no) => return declined(record, no.why(), no.tally()),
    };
    laid.Offset = offset;
    let source_part = D3D12_BOX {
        left: x0,
        top: y0,
        front: 0,
        right: x0 + part_w,
        bottom: y0 + part_h,
        back: slices,
    };
    let into = own.d3d_list();
    let source = &tex.texture;
    // Where the list's last use left the texture in a layout a copy cannot
    // read, it goes to the copy source layout and back around the copy.
    let around = crate::barriers::read_first(source, last_state, is_depth);
    // SAFETY: the list is open; both resources are alive; the destination
    // range is the copy's own (`texture_room`), the part inside the
    // subresource.
    unsafe {
        if let Some([there, _]) = &around {
            crate::barriers::record_textures(into, std::slice::from_ref(there));
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&dest_buf),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: laid,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(source),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let cut: Option<*const D3D12_BOX> = match whole {
            true => None,
            false => Some(&source_part),
        };
        into.CopyTextureRegion(&to, 0, 0, 0, &from, cut);
        if let Some([_, back]) = &around {
            crate::barriers::record_textures(into, std::slice::from_ref(back));
        }
    }
    TALLY.bump(Tally::Copies);
    TALLY.add(Tally::CopyBytes, bytes);
    record.fate = Fate::Copied(spot);
    record
}

/// A constant view of `view_bytes` at `address`: the title's bytes now,
/// and if the view is in the fed heap, a copy of the card's bytes as the
/// execution reads them (behind one wait for everything before it, the
/// first time an execution copies, `card_read`).
fn constants(
    own: &HostList,
    s: &Settings,
    exec: &mut Exec,
    at: String,
    address: u64,
    view_bytes: u32,
    card_read: &mut bool,
) {
    if !with_space(|sp| sp.count_const(exec.recorded_at, s.consts)) {
        TALLY.bump(Tally::ConstsCapped);
        return;
    }
    TALLY.bump(Tally::Consts);
    let held = view_bytes.min(CONST_MAX);
    TALLY.add(Tally::ConstsCut, u64::from(held < view_bytes));
    let mut at_bind = vec![0u8; held as usize];
    if !crate::host::read_title(address as *const u8, &mut at_bind) {
        at_bind.clear();
    }
    let slot_no = exec.constants.len();
    let card = card_copy(own, s, exec, slot_no, address, held, card_read);
    TALLY.bump(match card {
        Ok(_) => Tally::ReadOnCard,
        Err(_) => Tally::NotOnCard,
    });
    exec.constants.push(ConstRange {
        at,
        address,
        kept: held,
        view: view_bytes,
        at_bind,
        at_submit: None,
        card,
    });
}

/// The card's copy of `held` bytes at `address`, for constant view
/// `slot_no` of `exec`, or why there is none.
fn card_copy(
    own: &HostList,
    s: &Settings,
    exec: &Exec,
    slot_no: usize,
    address: u64,
    held: u32,
    card_read: &mut bool,
) -> Result<Spot, &'static str> {
    if held == 0 {
        return Err("no bytes");
    }
    let wanted = u64::from(held);
    let fed = crate::heapfeed::holding(address, wanted).ok_or("not in the fed heap")?;
    let from = fed
        .offset_in(address)
        .ok_or("not in the fed heap's card buffer")?;
    if fed.left(address) < wanted {
        return Err("past the fed heap's card buffer");
    }
    let ask = Ask {
        len: wanted,
        recorded_at: exec.recorded_at,
        tail: super::index::card_tail(exec.id, slot_no),
        head: None,
    };
    let (dest_buf, dest_at, spot) =
        with_space(|sp| sp.room(terms(s), ask, make_ring, &TALLY)).map_err(Denied::why)?;
    if !*card_read {
        // What wrote the bytes before finishes before the copy reads them.
        crate::barriers::wait(own, OwnWait::AheadOfDump);
        *card_read = true;
    }
    // SAFETY: the list is open; both buffers are alive and the ranges are
    // inside them (checked above; the destination is the copy's own).
    unsafe {
        own.d3d_list()
            .CopyBufferRegion(&dest_buf, dest_at, &fed.buffer, from, wanted)
    };
    Ok(spot)
}
