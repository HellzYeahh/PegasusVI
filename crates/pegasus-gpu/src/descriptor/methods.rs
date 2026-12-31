//! The device methods that write views and samplers into descriptor slots,
//! and that copy descriptors.

use super::host::MirrorCause;
use super::records::{record, writing};
use super::routes::{
    NativeCopyTarget, apart_from_makings, invalidate_native_slot, mirror, mirror_copy_range_from,
    native_copy_target,
};
use super::table::{normalize_placed_desc, words_for, words_for_placed_normalized};
use super::{VIEWS_KIND, View, increment, stage, write_words};
use crate::object::This;

/// The description of `N` words at `desc`, when the title passes one.
#[inline(always)]
fn given<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    if desc.is_null() {
        return None;
    }
    // SAFETY: not null: the title's description.
    Some(unsafe { desc.read_unaligned() })
}

/// Device method: a constant buffer view.
pub(crate) extern "system" fn create_cbv(_device: This, desc: *const [u32; 4], at: u64) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title writes a view");
    let Some([low, high, size, _]) = given(desc) else {
        return;
    };
    record(
        at,
        View::Constant(u64::from(high) << 32 | u64::from(low), size),
    );
}

/// Device method: a shader view of a resource.
pub(crate) extern "system" fn create_srv(
    _device: This,
    resource: This,
    desc: *const [u32; 10],
    at: u64,
) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title writes a view");
    record(at, View::Shader(resource as usize, given(desc)));
}

/// Device method: an unordered view of a resource, with its counter.
pub(crate) extern "system" fn create_uav(
    _device: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    at: u64,
) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title writes a view");
    record(
        at,
        View::Unordered(resource as usize, counter as usize, given(desc)),
    );
}

/// The resource and view descriptions of a placed view, made alike so that
/// identical views compare equal.
#[inline]
fn placed_parts(
    unordered: bool,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
) -> Option<([u32; 14], [u32; 16])> {
    let (resource, desc) = (given(resource)?, given(desc)?);
    Some((
        crate::resource::placed_desc_key(&resource),
        normalize_placed_desc(unordered, &desc),
    ))
}

/// Device method 0x230: a shader view of memory the title placed itself,
/// `(resource desc, view desc, handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _device: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    at: u64,
) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title writes a view");
    let Some((resource, desc)) = placed_parts(false, resource, desc) else {
        return;
    };
    // A mip handle where the address goes: the view of the handle's texture
    // (`crate::mips`; the title's view writers call it directly).
    if crate::mips::is_handle(u64::from(desc[11]) << 32 | u64::from(desc[10])) {
        crate::mips::view_of(&resource, &desc, at, true);
        return;
    }
    // Placed buffer SRVs (`resource[0] == 1`) are never tracked by `texevents`
    // (`Placement::shader_texture` rejects buffers unconditionally); fast-path them
    // directly into `write_placed_record` under `PEGASUS_BIND_OPT=1`.
    if resource[0] == 1 && crate::draw::bind_opt_enabled() {
        write_placed_record(at, View::Placed(false, resource, desc));
        return;
    }
    let placed = View::Placed(false, resource, desc);
    if !crate::texevents::takes(&placed) {
        crate::texevents::left(&placed);
        write_placed_record(at, placed);
        return;
    }
    // A registry texture (`crate::texevents`): its levels are uploaded now
    // and the slot is built after that copy, at the next submission.
    crate::texevents::placed(&placed);
    if at > 0 {
        write_event_record(at, placed);
    }
}

/// Device method 0x238: an unordered view of memory the title placed
/// itself, as [`create_placed_srv`].
pub(crate) extern "system" fn create_placed_uav(
    _device: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    at: u64,
) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title writes a view");
    if let Some((resource, desc)) = placed_parts(true, resource, desc) {
        write_placed_record(at, View::Placed(true, resource, desc));
    }
}

/// Writes `view`, a view of a mip handle (`crate::mips`), at the title
/// slot `at`, as a texture event's record ([`write_event_record`]).
pub(crate) fn write_mip_view(at: u64, view: View) {
    write_event_record(at, view);
}

/// Stores the record for a texture event's `view` (a placed texture the
/// registry, `crate::texevents`, tracks, or a mip handle view) in title
/// slot `at`. The host slot is built at the next drain, once the texture's
/// copies are out.
///
/// The record is marked as the slot's own (`crate::texevents::slot_writing`).
/// When a build later judges a registry record it asks whether the record
/// is the slot's own or was copied in (`crate::texevents::hold`), so the
/// record it reads and the "own" note it compares against must belong to
/// the same moment. Builds hold the host heap's per-slot lock from reading
/// the record until they have judged it (`host::HostHeap::mirror_by`), and
/// both the record and the note are written under that same lock here
/// ([`apart_from_makings`]); a build therefore sees both from before this
/// write or both from after.
fn write_event_record(at: u64, view: View) {
    let [index, generation_word] = match view {
        View::Placed(..) => words_for_placed_normalized(&view),
        _ => words_for(view.clone()),
    };
    let carried = stage::carry(&view, index, generation_word);
    #[cfg(feature = "diagnostics")]
    super::RECORDS[super::records::EVENT_WRITES].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let key = u64::from(index) | u64::from(generation_word) << 32;
    apart_from_makings(at, || {
        crate::texevents::slot_writing(at, key);
        write_words(at, index, generation_word, Some(carried));
    });
    crate::texevents::slot_written(at);
}

/// [`record`] for views of placed memory. A view of per-frame memory gets
/// its host view built right here on the calling thread and the record
/// carries that slot; a view reading fed heap bytes gets their position in
/// the record instead ([`super::SlotRecord::carried_words`], `stage::carry`).
fn write_placed_record(at: u64, view: View) {
    if at == 0 {
        return;
    }
    let [index, generation_word] = words_for_placed_normalized(&view);
    let carried = stage::carry_owned(view, index, generation_word);
    write_words(at, index, generation_word, Some(carried));
    mirror(at, MirrorCause::Write);
}

/// Device method: a sampler.
pub(crate) extern "system" fn create_sampler(_device: This, desc: *const [u32; 13], at: u64) {
    if let Some(words) = given(desc) {
        record(at, View::Sampler(words));
    }
}

/// Device method 0x1e8: a sampler in the console's own description.
pub(crate) extern "system" fn create_sampler_x(_device: This, desc: *const [u32; 27], at: u64) {
    if let Some(words) = given(desc) {
        record(at, View::ConsoleSampler(words));
    }
}

/// Device method: `count` descriptors of heap type `heap_type` from `src` to
/// `dst`.
pub(crate) extern "system" fn copy_simple(
    _device: This,
    count: u32,
    dst: u64,
    src: u64,
    heap_type: u32,
) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title copies descriptors");
    if dst == 0 || src == 0 {
        return;
    }
    let step = u64::from(increment(heap_type).unwrap_or(0));
    let slots = u64::from(count);
    let bytes = step * slots;
    // Resolve the destination shader-visible heap mapping once before copying so each
    // slot invalidation runs while `_counted = writing(dst + offset)` is still held,
    // preserving linearizable seqlock + block-epoch ordering with `write_words`.
    let dst_native = native_copy_target(dst, count, step);
    // Slot by slot, each write counted in its stripe ([`writing`]); from the
    // last slot down when the destination starts inside the source, as a
    // copy of the whole range would.
    let downwards = src < dst && dst < src + bytes;
    for k in 0..slots {
        let slot = if downwards { slots - 1 - k } else { k };
        let offset = slot * step;
        let _counted = writing(dst + offset);
        // SAFETY: both are descriptor slots the title owns.
        unsafe {
            std::ptr::copy(
                (src + offset) as *const u8,
                (dst + offset) as *mut u8,
                step as usize,
            )
        };
        match dst_native {
            NativeCopyTarget::None => {}
            NativeCopyTarget::SingleHeap(_, dst_map, dst_first) => {
                dst_map.invalidate_slot(dst_first + slot as u32);
            }
            NativeCopyTarget::PerSlot => invalidate_native_slot(dst + offset),
        }
    }
    mirror_copy_range_from(dst, src, count, step, dst_native);
    // Copies into a view heap are the only way the title fills its
    // persistent tables, so the table fill tracker hears of each one.
    if heap_type == VIEWS_KIND {
        crate::tablefill::written(dst, bytes);
    }
}

/// Reads `n` ranges as (start, count); a null size array means one
/// descriptor per range.
fn read_ranges(n: u32, starts: *const u64, sizes: *const u32) -> Vec<(u64, u32)> {
    let mut ranges = Vec::with_capacity(n as usize);
    for k in 0..n as usize {
        // SAFETY: the title passes `n` starts and `n` sizes (or no sizes).
        let range = unsafe {
            (
                *starts.add(k),
                if sizes.is_null() { 1 } else { *sizes.add(k) },
            )
        };
        ranges.push(range);
    }
    ranges
}

/// Device method: ranges of descriptors (a start and a count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _device: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    heap_type: u32,
) {
    let _zone = pegasus_tracy::zone_fine!("descriptor: title copies descriptors");
    let Some(step) = increment(heap_type) else {
        return;
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let sources = read_ranges(src_ranges, src_starts, src_sizes);
    let mut targets = read_ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = targets.next().unwrap_or_default();
    for (mut from, mut left) in sources {
        while left != 0 {
            if room == 0 {
                let Some(next) = targets.next() else { return };
                (to, room) = next;
                continue;
            }
            let moved = room.min(left);
            copy_simple(std::ptr::null_mut(), moved, to, from, heap_type);
            let bytes = u64::from(step) * u64::from(moved);
            to += bytes;
            from += bytes;
            room -= moved;
            left -= moved;
        }
    }
}
