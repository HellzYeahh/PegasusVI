//! Buffer views: the title memory they read, the host copy they are made
//! on, and the checks that keep the host from removing the device over one.
//!
//! The console is lax about buffer views: the title's heap holds views past
//! their memory's end, of no elements, of typeless formats without the raw
//! flag, with strides the host has no structured buffers for. Every buffer
//! view of the heap is made for shaders that pick views by index, and the
//! host removes the device for a view it does not accept, so each one is
//! checked first and left null when it would be refused.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::classify::{BUFFER, Fields, placed_at, placed_width, plain};
use super::make::MadeView;
use super::{View, buffer_null_notes};

/// Logs a warning the first time this call site is reached.
macro_rules! warn_once {
    ($($what:tt)*) => {{
        static FIRST_TIME: std::sync::Once = std::sync::Once::new();
        FIRST_TIME.call_once(|| tracing::warn!($($what)*));
    }};
}
pub(super) use warn_once;

/// The title's description words read as the host description `D`, the
/// format renamed as the host names it.
fn host_desc<D: Copy>(words: &[u32; 10]) -> D {
    const { assert!(size_of::<D>() <= size_of::<[u32; 10]>()) };
    let mut renamed = *words;
    renamed[0] = crate::resource::pc_format(words[0]);
    // SAFETY: plain data no larger than the words, in the words' layout.
    unsafe { renamed.as_ptr().cast::<D>().read_unaligned() }
}

/// A shader view description from the title's words.
pub(super) fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    host_desc(words)
}

/// An unordered view description from the title's words.
pub(super) fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    host_desc(words)
}

/// The title memory a buffer shader view or unordered view reads: its
/// address and its length in bytes.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let object_base = |object: &usize| {
        crate::resource::buffer_bytes(*object as crate::object::This).map(|(data, _)| data as u64)
    };
    let (base, fields, unordered) = match view {
        View::Shader(object, Some(words)) => {
            (object_base(object)?, Fields::read(words, false), false)
        }
        View::Unordered(object, _, Some(words)) => {
            (object_base(object)?, Fields::read(words, true), true)
        }
        View::Placed(unordered, resource, words) if resource[0] == BUFFER => (
            placed_at(words),
            Fields::read(&plain(words), *unordered),
            *unordered,
        ),
        _ => return None,
    };
    // A typed shader view of a format with no size reads nothing; an
    // unordered one has no range at all.
    let unit = match fields.unit() {
        Some(bytes) => bytes,
        None if unordered => return None,
        None => 0,
    };
    Some((base + fields.first * unit, u64::from(fields.count) * unit))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which [`super::make`]
/// finds the host copy by. [`buffer_range`] is the part of it the view
/// reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(object, Some(_)) | View::Unordered(object, _, Some(_)) => {
            let (data, bytes) = crate::resource::buffer_bytes(*object as crate::object::This)?;
            Some((data as u64, bytes))
        }
        // Start from the width the resource description gives, then trim it
        // to the buffer that width only pads out (`crate::shadow::view_extent`).
        View::Placed(_, resource, words) if resource[0] == BUFFER => {
            let start = placed_at(words);
            let width = placed_width(resource);
            let read_end = match buffer_range(view) {
                Some((from, bytes)) => from.saturating_add(bytes),
                None => start.saturating_add(width),
            };
            Some((start, crate::shadow::view_extent(start, width, read_end)))
        }
        _ => None,
    }
}

/// The host copy buffer view `view` reads, with the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`super::make`] finds it by
/// the whole buffer the view is of ([`buffer_extent`]). Looked up by the
/// range the view reads instead, it would be another copy wherever the two
/// lookups disagree (outside buffer objects, a part of a buffer that
/// crosses a window line; in buffer objects, a part that also lies in a
/// smaller buffer object): the slot would show a copy nothing brought up to
/// date, and shader writes through it would be looked for in the other.
pub(crate) fn buffer_copy(asked: &View) -> Option<(crate::shadow::Found, u64, u64)> {
    buffer_copy_by(asked).map(|(found, _)| found)
}

/// Like [`buffer_copy`], but also returns the title range (address, bytes)
/// that was looked up: either the whole buffer or just what the view reads.
pub(crate) fn buffer_copy_by(
    view: &View,
) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    buffer_copy_and_watch(view).and_then(|(copy, _)| copy)
}

/// The host copy as [`buffer_copy_by`] finds it, if the view's memory has
/// one, with the title memory `[start, end)` whose copies decide that: the
/// range the view reads joined with the whole buffer it is of. The answer
/// stands while no change of the copies there is told
/// (`super::super::stage::changed`). `None` for other views and empty
/// ranges.
#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_and_watch(
    view: &View,
) -> Option<(
    Option<((crate::shadow::Found, u64, u64), (u64, u64))>,
    (u64, u64),
)> {
    let (from, bytes) = buffer_range(view)?;
    if bytes == 0 {
        return None;
    }
    let read_end = from.saturating_add(bytes);
    let whole = buffer_extent(view);
    let watched = match whole {
        Some((start, width)) => (
            start.min(from),
            start.saturating_add(width.max(1)).max(read_end),
        ),
        None => (from, read_end),
    };
    // By the whole buffer when the view begins inside it (the console lets
    // a view begin past its buffer's end), else by the range it reads.
    let by_whole = whole
        .filter(|&(start, width)| from >= start && from - start < width.max(1))
        .and_then(|(start, width)| {
            Some((
                (crate::shadow::found(start, width)?, from, bytes),
                (start, width),
            ))
        });
    let copy = by_whole.or_else(|| {
        crate::shadow::found(from, bytes).map(|found| ((found, from, bytes), (from, bytes)))
    });
    Some((copy, watched))
}

/// Recasts an untyped buffer view as a raw one. The view covers `count`
/// elements of `bytes_each` bytes starting at element `first`, `offset`
/// bytes into its host copy (a structured view passes its stride, the
/// title's raw view passes 4). Returns the raw view's first dword, its
/// length in dwords, and how many bytes (0, 4, 8 or 12) it starts ahead of
/// the title's view.
///
/// Why: translated shaders access every untyped buffer through raw handles
/// (a structured access becomes `element * stride + offset`), and D3D12
/// does not define raw reads through a structured view. D3D12 also wants a
/// raw view to start on a 16-byte boundary of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`), whereas the console's untyped views
/// may start on any dword; the instance culling's index lists start 4 bytes
/// in. The raw view therefore starts at the 16-byte boundary at or below the
/// title's start, and the shader adds the difference to each byte offset it
/// uses through that slot and subtracts it from any size it reports
/// (`pegasus_shader::emit::SLOT_SHIFTS`, [`super::HostHeap::set_shift`]).
/// `None` if the start is not dword-aligned or the length is not a whole
/// number of dwords. With zero elements the result has zero dwords; the
/// host refuses that view, so it stays null, which matches the console
/// reading nothing from a descriptor with no records.
pub(super) fn raw_window(
    offset: u64,
    first: u64,
    count: u32,
    bytes_each: u32,
) -> Option<(u64, u32, u32)> {
    let size = u64::from(bytes_each);
    if size == 0 {
        return None;
    }
    let begin = size.checked_mul(first)?.checked_add(offset)?;
    let length = size * u64::from(count);
    if begin % 4 != 0 || length % 4 != 0 {
        return None;
    }
    let lead = begin & 15;
    let dwords = if length == 0 {
        0
    } else {
        u32::try_from((lead + length) >> 2).ok()?
    };
    Some(((begin - lead) >> 2, dwords, lead as u32))
}

/// A view heap's table of raw view shifts ([`super::HostHeap::set_shift`]):
/// its mapping, and what each of its dwords holds, kept in memory of ours.
///
/// The mapping is write-combined memory (video memory reached over the bus,
/// or an upload buffer). A store to it waits in the processor's write-combining
/// buffer, and the next locked instruction (the unlock of the lock the
/// view's maker holds, at every view made) waits until that has gone out.
/// So a dword is stored only when its slot's shift changes, and the table
/// is never read back.
pub(crate) struct ShiftTable {
    mapped: *mut u32,
    /// Our copy of every dword's shift (0, 4, 8 or 12, [`raw_window`]), so
    /// the write-combined table never has to be read.
    cached: Box<[std::sync::atomic::AtomicU8]>,
}

// SAFETY: the mapping lives as long as the run; a slot's dword has one
// writer at a time ([`write_shift`]).
unsafe impl Send for ShiftTable {}
// SAFETY: as above.
unsafe impl Sync for ShiftTable {}

impl ShiftTable {
    /// Over a table of `SLOT_STRIDES_COUNT` zeroed dwords mapped at `mapped`.
    pub(super) fn new(mapped: *mut u32) -> Self {
        let dwords = pegasus_shader::emit::SLOT_STRIDES_COUNT as usize;
        ShiftTable {
            mapped,
            cached: std::iter::repeat_with(Default::default)
                .take(dwords)
                .collect(),
        }
    }

    /// Returns the cached raw-view byte shift (`0..=12`) for host slot `index`.
    #[inline]
    pub(super) fn shift_of(&self, index: u32) -> Option<u32> {
        self.cached
            .get(index as usize)
            .map(|byte| u32::from(byte.load(std::sync::atomic::Ordering::Relaxed)))
    }
}

/// Diagnostics: shifts stored to a table, then those that were left as the
/// slot already held them.
#[cfg(feature = "diagnostics")]
static SHIFT_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Host slot `index` of the heap whose table is `table` (none: the heap has
/// none) now holds a view that begins `shift` bytes early
/// ([`super::HostHeap::set_shift`]). Called by the slot's one maker at a
/// time: the thread a staging slot belongs to, a list for its own slot, the
/// title's writer of a title slot.
pub(in super::super) fn write_shift(table: Option<&ShiftTable>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(table) = table else { return };
    let Some(cached) = table.cached.get(index as usize) else {
        return;
    };
    // (A shift wider than a byte never equals what is held: it is stored.)
    let unchanged = shift == u32::from(cached.load(Relaxed));
    #[cfg(feature = "diagnostics")]
    SHIFT_WRITES[usize::from(unchanged)].fetch_add(1, Relaxed);
    if unchanged {
        return;
    }
    cached.store(shift as u8, Relaxed);
    // SAFETY: a dword inside the mapping. Shaders may read it meanwhile; it
    // is written with the slot's descriptor, which they read the same way.
    unsafe { table.mapped.add(index as usize).write_volatile(shift) };
}

/// Diagnostics: the report's line of shift writes.
#[cfg(feature = "diagnostics")]
pub(in super::super) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, unchanged] = SHIFT_WRITES
        .each_ref()
        .map(|count| count.swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} written to a heap's table, {unchanged:.0} already as the slot had them"
    );
}

/// Whether a dimension's family code `format` is typeless: every family has
/// more than one member, its typeless one first.
pub(super) fn is_typeless(format: u32) -> bool {
    use crate::resource::family;
    family(format) == format && family(format + 1) == format
}

/// Whether the host takes a buffer view with these fields of a buffer of
/// `width` bytes (it removes the device for one it does not).
pub(super) fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
) -> bool {
    let code = format.0 as u32;
    let unit = if raw {
        // R32 typeless, counted in dwords, beginning on 16 bytes.
        (format == DXGI_FORMAT_R32_TYPELESS && stride == 0 && first.is_multiple_of(4)).then_some(4)
    } else if stride != 0 {
        // Structured: no format, a stride of whole dwords the host takes.
        (format == DXGI_FORMAT_UNKNOWN && stride.is_multiple_of(4) && stride <= 2048)
            .then_some(u64::from(stride))
    } else {
        // Typed: a format of one texel per element that is not typeless.
        match crate::resource::element(code) {
            Some((bytes, 1)) if bytes != 0 && code != 0 && !is_typeless(code) => Some(bytes),
            _ => None,
        }
    };
    let Some(unit) = unit else { return false };
    let end = first
        .checked_add(u64::from(count))
        .and_then(|elements| elements.checked_mul(unit));
    count != 0 && end.is_some_and(|bytes| bytes <= width)
}

/// How many of `count` elements of `element` bytes from `first` lie inside
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (which left every read of the slot zero). A view with
/// no element inside keeps its count, and is refused.
pub(super) fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    if room == 0 || room > u64::from(u32::MAX) {
        count
    } else {
        count.min(room as u32)
    }
}

/// Which of [`buffer_view_ok`]'s refusals a view met.
pub(super) fn refusal(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    raw_flag: bool,
    unit: u64,
    width: u64,
) -> u8 {
    use buffer_null_notes as why;
    let code = format.0 as u32;
    if count == 0 {
        return why::EMPTY_RANGE;
    }
    if first.saturating_mul(unit.max(1)) >= width {
        return why::PAST_END;
    }
    if raw_flag {
        return why::RAW_REFUSED;
    }
    if code != 0 && is_typeless(code) {
        why::TYPELESS
    } else {
        why::REFUSED
    }
}

/// The float format a typed shader view of a typeless format of 32-bit
/// channels is made in (R32G32B32A32, R32G32B32, R32G32, R32). The host
/// takes no typeless typed view; translated shaders declare every typed
/// buffer with float channels (the shader crate's `emit/lower.rs`,
/// `buffer_load_format_*`), and a load of 32-bit channels converts nothing,
/// so the float format hands the shader the title's bits as any member of
/// the family would. Narrower typeless formats, whose number format changes
/// the values, stay refused.
pub(super) fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    const AS_FLOAT: [(DXGI_FORMAT, DXGI_FORMAT); 4] = [
        (
            DXGI_FORMAT_R32G32B32A32_TYPELESS,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        ),
        (DXGI_FORMAT_R32G32B32_TYPELESS, DXGI_FORMAT_R32G32B32_FLOAT),
        (DXGI_FORMAT_R32G32_TYPELESS, DXGI_FORMAT_R32G32_FLOAT),
        (DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT),
    ];
    AS_FLOAT
        .iter()
        .find(|(typeless, _)| *typeless == format)
        .map(|&(_, float)| float)
}

/// The reason [`fed_bytes`] turned a placed buffer shader view away.
pub(in super::super) enum NotFed {
    /// The view has a format, so it is typed.
    Typed,
    /// The view reads no bytes, or its buffer or the bytes it reads are not
    /// entirely inside the fed heap (including when nothing is fed yet or
    /// the fed heap's card buffer does not exist yet).
    BeyondHeap,
}

/// The bytes the placed shader view of a buffer `resource`, `words` reads,
/// their address and length, when the title describes it as raw or
/// structured and its buffer and those bytes lie in the graphics heap fed
/// in the card's memory (`crate::heapfeed`).
///
/// Every title buffer in the fed heap answers with the fed heap's one copy
/// (`crate::shadow`'s lookup; a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run: the other
/// classes a lookup answers first lie in other reservations of the title's,
/// and the heap's own title buffer, registered over all of it, holds the
/// view's buffer. So such a view's bytes are that copy's, at their place in
/// it, whatever the title registers or releases meanwhile, and a list names
/// them by their place in the heap view
/// (`pegasus_shader::emit::BYTES_IN_HEAP`, `crate::draw`) with no view made
/// and no lookup.
///
/// Typed views are left to [`super::make`]: shaders read them through
/// typed handles. The views the title makes at every draw are the raw ones
/// of a table's fill; its address binders' are raw, structured or typed as
/// their caller says.
pub(in super::super) fn fed_bytes(
    resource: &[u32; 14],
    words: &[u32; 16],
) -> Result<(u64, u32), NotFed> {
    let fields = Fields::read(&plain(words), false);
    let raw = fields.raw && fields.format == DXGI_FORMAT_R32_TYPELESS.0 as u32;
    let structured = fields.stride != 0 && fields.format == DXGI_FORMAT_UNKNOWN.0 as u32;
    // Only raw and structured views qualify; anything with a format is typed.
    (raw || structured).then_some(()).ok_or(NotFed::Typed)?;
    let start = placed_at(words);
    let unit = fields.unit().unwrap_or(0);
    let from = start.saturating_add(unit.saturating_mul(fields.first));
    let length = unit * u64::from(fields.count);
    let Ok(bytes) = u32::try_from(length) else {
        return Err(NotFed::BeyondHeap);
    };
    if bytes == 0
        || crate::heapfeed::copy_holding(start, placed_width(resource).max(1)).is_none()
        || !crate::heapfeed::holds(from, length)
    {
        return Err(NotFed::BeyondHeap);
    }
    Ok((from, bytes))
}

/// Diagnostics: records a buffer view that was left null and the reason
/// (one of [`buffer_null_notes`], spelled out by `crate::nullviews`). A warning
/// goes out each time the number of distinct views nulled for the same
/// reason reaches a power of two.
#[cfg(feature = "diagnostics")]
fn left_null(reason: u8, unordered: bool, address: u64, len: u64, element: u64, first: u64) {
    use std::collections::{BTreeMap, HashSet};
    type Seen = BTreeMap<(u8, bool, u64), HashSet<(u64, u64)>>;
    static SEEN: std::sync::Mutex<Seen> = std::sync::Mutex::new(BTreeMap::new());
    let mut seen = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let distinct = seen.entry((reason, unordered, element)).or_default();
    let fresh = distinct.insert((address, len));
    if fresh && distinct.len().is_power_of_two() {
        tracing::warn!(
            distinct_views = distinct.len(),
            unordered,
            element,
            first,
            len,
            address = format_args!("{address:#x}"),
            "null buffer views, reason: {}",
            crate::nullviews::name(reason)
        );
    }
}

/// Without diagnostics nothing is recorded.
#[cfg(not(feature = "diagnostics"))]
fn left_null(_: u8, _: bool, _: u64, _: u64, _: u64, _: u64) {}

/// Diagnostics: tells `crate::nullviews` why the buffer view now being made
/// reads nothing, counted under the path that is making it.
#[cfg(feature = "diagnostics")]
fn note_null(reason: u8) {
    crate::nullviews::made_null(reason);
}

/// Without diagnostics nothing is counted.
#[cfg(not(feature = "diagnostics"))]
fn note_null(_: u8) {}

/// Diagnostics: how a buffer view was made (`crate::nullviews::BUFFER_HOW`),
/// from the title's fields `title` and format `format`: as a raw window
/// (`shift` its lead), a structured view's apart from the title's raw
/// view's; else structured or typed as described. A structured view left
/// structured for its start alone (none is: [`raw_window`] takes any start
/// on a dword) is noted as read through raw handles for the stage that
/// reads it (`crate::nullviews::MISMATCH`).
#[cfg(feature = "diagnostics")]
fn count_made(
    unordered: bool,
    format: DXGI_FORMAT,
    title: &Fields,
    title_raw: bool,
    shift: Option<u32>,
    offset: u64,
) {
    use crate::nullviews as nv;
    let how = match shift {
        Some(lead) => {
            let first_of_kind = if title_raw {
                nv::HOW_RAW
            } else {
                nv::HOW_RAW_OF_STRUCTURED
            };
            first_of_kind + (lead / 4) as usize
        }
        None if format == DXGI_FORMAT_UNKNOWN && title.stride != 0 => {
            let length = u64::from(title.count) * u64::from(title.stride);
            let begin = title
                .first
                .checked_mul(u64::from(title.stride))
                .and_then(|b| b.checked_add(offset));
            let off_16 = length % 4 == 0
                && length / 4 <= u64::from(u32::MAX)
                && begin.is_some_and(|b| b % 16 != 0);
            if off_16 {
                nv::made(nv::MISMATCH);
                nv::HOW_STRUCTURED_OFF_16
            } else {
                nv::HOW_STRUCTURED_OTHER
            }
        }
        None => nv::HOW_TYPED,
    };
    let row = &nv::BUFFER_HOW[usize::from(unordered)];
    row[how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The fields of a buffer view as the host takes them, a view description's
/// buffer member read and written alike for shader and unordered views.
#[derive(Clone, Copy)]
struct Elements {
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
}

impl Elements {
    fn of_srv(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Self {
        // SAFETY: the buffer member, which every caller's view describes.
        let member = unsafe { desc.Anonymous.Buffer };
        Elements {
            first: member.FirstElement,
            count: member.NumElements,
            stride: member.StructureByteStride,
            raw: member.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
        }
    }

    fn of_uav(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Self {
        // SAFETY: as above.
        let member = unsafe { desc.Anonymous.Buffer };
        Elements {
            first: member.FirstElement,
            count: member.NumElements,
            stride: member.StructureByteStride,
            raw: member.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
        }
    }

    /// The raw window [`raw_window`] gave, as the fields the host view takes.
    fn window(first: u64, dwords: u32) -> Self {
        Elements {
            first,
            count: dwords,
            stride: 0,
            raw: true,
        }
    }

    /// As [`Fields`] for the diagnostics.
    #[cfg(feature = "diagnostics")]
    fn fields(&self, format: DXGI_FORMAT) -> Fields {
        Fields {
            format: format.0 as u32,
            first: self.first,
            count: self.count,
            stride: self.stride,
            raw: self.raw,
        }
    }
}

/// The step common to shader and unordered buffer views: an untyped view
/// (the title's raw view, or a structured one) `offset` bytes into its copy
/// becomes a raw window ([`raw_window`]) when its bytes allow one.
fn window_of(
    format: DXGI_FORMAT,
    title: &Elements,
    offset: u64,
) -> (bool, Option<(u64, u32, u32)>) {
    let title_raw = title.raw && format == DXGI_FORMAT_R32_TYPELESS;
    let untyped = if title_raw {
        4
    } else if format == DXGI_FORMAT_UNKNOWN {
        title.stride
    } else {
        0
    };
    (
        title_raw,
        raw_window(offset, title.first, title.count, untyped),
    )
}

/// Checks a view's final fields against the host's rules: counted, said
/// and left null when the host would refuse it.
#[allow(clippy::too_many_arguments)]
fn refused(
    unordered: bool,
    format: DXGI_FORMAT,
    fit: &Elements,
    unit: u64,
    width: u64,
    address: u64,
    len: u64,
    element: u64,
) -> bool {
    if buffer_view_ok(format, fit.first, fit.count, fit.stride, fit.raw, width) {
        return false;
    }
    super::REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let reason = refusal(format, fit.first, fit.count, fit.raw, unit, width);
    left_null(reason, unordered, address, len, element, fit.first);
    note_null(reason);
    let Elements {
        first,
        count,
        stride,
        raw,
    } = *fit;
    if unordered {
        warn_once!(
            format = format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view: refused by the host, made null"
        );
    } else {
        warn_once!(
            format = format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view: refused by the host, made null"
        );
    }
    true
}

/// The host copy of `[address, address + len)`; with none, the view being
/// made is counted as left null for that reason.
fn copy_or_null(address: u64, len: u64) -> Option<crate::shadow::Found> {
    crate::shadow::found(address, len).or_else(|| {
        note_null(buffer_null_notes::NO_COPY);
        None
    })
}

/// The bytes of one element as the host counts them for `fit`: 4 for a raw
/// view, the stride for a structured one, else the size of a texel of
/// `format` (0 for a format with none).
fn element_bytes(fit: &Elements, format: DXGI_FORMAT) -> u64 {
    match (fit.stride, fit.raw) {
        (0, true) => 4,
        (0, false) => crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes),
        (stride, _) => u64::from(stride),
    }
}

/// A shader view of title buffer memory `[address, address + len)` on its
/// host copy, made at `at` from the title's description `title_desc`: the
/// host buffer it shows and the bytes its raw view begins early by.
pub(super) fn buffer_srv(
    address: u64,
    len: u64,
    title_desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    let copy = copy_or_null(address, len)?;
    let (shown, lead) = srv_on(&copy, address, len, title_desc, at)?;
    Some((Some(shown.unwrap_or_else(|| copy.buffer.clone())), lead))
}

/// [`buffer_srv`] once the host copy `copy` of the title buffer at
/// `address` is known. Gives back the host buffer the view ended up on when
/// it is not the copy itself (a typed view that does not line up with the
/// copy's elements goes on a buffer laid out on its element grid,
/// `crate::shadow::Shadow::on_element`), plus the raw view's lead in bytes.
fn srv_on(
    copy: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    mut view_desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    let offset = copy.offset(address);
    #[cfg(feature = "diagnostics")]
    let asked_format = view_desc.Format;
    let title = Elements::of_srv(&view_desc);
    let (_title_raw, window) = window_of(view_desc.Format, &title, offset);
    let mut fit = title;
    if let Some((first, dwords, _)) = window {
        view_desc.Format = DXGI_FORMAT_R32_TYPELESS;
        fit = Elements::window(first, dwords);
    } else if fit.stride == 0 && !fit.raw {
        // A typed view of a typeless format: in its float format, when it
        // has one shaders can read ([`typeless_as_float`]).
        if let Some(as_float) = typeless_as_float(view_desc.Format) {
            view_desc.Format = as_float;
            #[cfg(feature = "diagnostics")]
            crate::nullviews::BUFFER_VIEWS_MADE[crate::nullviews::MADE_AS_FLOAT]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let lead = window.map_or(0, |(_, _, lead)| lead);
    let element = element_bytes(&fit, view_desc.Format);
    // Pick the host buffer to build the view on. Normally that is the copy.
    // A typed view whose start falls between the copy's elements instead
    // needs a buffer with the same bytes laid out on that element's grid,
    // if the copy can supply one (title memory in place, the fed heap); its
    // width comes along.
    let mut grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut begin = offset;
        if element == 0 || !offset.is_multiple_of(element) {
            let Some((buffer, start, bytes)) = (element != 0)
                .then(|| copy.on_element(address, element))
                .flatten()
            else {
                warn_once!(
                    offset,
                    element,
                    "buffer view: off the elements of its host copy, made null"
                );
                let reason = if element == 0 {
                    buffer_null_notes::REFUSED
                } else if copy.has_grids() {
                    buffer_null_notes::OFF_ELEMENT_NO_ALIAS
                } else {
                    buffer_null_notes::OFF_ELEMENT
                };
                left_null(reason, false, address, len, element, fit.first);
                note_null(reason);
                return None;
            };
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as nv;
                use std::sync::atomic::Ordering::Relaxed;
                nv::BUFFER_VIEWS_MADE[nv::MADE_GRIDDED].fetch_add(1, Relaxed);
                nv::BUFFER_VIEWS_MADE[nv::MADE_ON_GRID_12]
                    .fetch_add(u64::from(element == 12), Relaxed);
            }
            begin = start;
            grid = Some((buffer, bytes));
        }
        fit.first += begin / element;
    }
    let width = match &grid {
        Some((_, bytes)) => *bytes,
        None => copy.host_shape().0,
    };
    let unit = if window.is_some() { 4 } else { element };
    fit.count = elements_inside(fit.first, fit.count, unit, width);
    if refused(
        false,
        view_desc.Format,
        &fit,
        unit,
        width,
        address,
        len,
        element,
    ) {
        return None;
    }
    // SAFETY: the buffer member, which this view describes.
    unsafe {
        let member = &mut view_desc.Anonymous.Buffer;
        member.FirstElement = fit.first;
        member.NumElements = fit.count;
        if window.is_some() {
            member.StructureByteStride = 0;
            member.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        }
    }
    // The console has no component mapping: the host's default.
    view_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    let layer = crate::host::host()?;
    let grid = grid.map(|(buffer, _)| buffer);
    crate::byteviews::srv(
        &layer.device,
        grid.as_ref().unwrap_or(&copy.buffer),
        &view_desc,
        element,
        at,
    );
    #[cfg(feature = "diagnostics")]
    count_made(
        false,
        asked_format,
        &title.fields(asked_format),
        _title_raw,
        window.map(|(_, _, lead)| lead),
        offset,
    );
    Some((grid, lead))
}

/// An unordered view of title buffer memory `[address, address + len)` on
/// its host copy, as [`buffer_srv`]; none when shaders cannot write the
/// copy (upload memory).
/// Known gap: shader writes land only in the host copy. Title memory never
/// receives them, so the CPU and any copy the layer runs on the CPU still
/// see the old bytes.
pub(super) fn buffer_uav(
    address: u64,
    len: u64,
    mut view_desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    let copy = copy_or_null(address, len)?;
    if copy.host_shape().1.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        warn_once!("unordered buffer view: its host copy is not writable by shaders, made null");
        note_null(buffer_null_notes::NOT_WRITABLE);
        return None;
    }
    let asked_format = view_desc.Format;
    let title = Elements::of_uav(&view_desc);
    // Element size in the title's own terms.
    let element = element_bytes(&title, asked_format);
    let offset = copy.offset(address);
    let (_title_raw, window) = window_of(asked_format, &title, offset);
    let mut fit = title;
    match window {
        Some((first, dwords, _)) => fit = Elements::window(first, dwords),
        None if element == 0 || offset % element != 0 => {
            warn_once!(
                offset,
                element,
                "unordered buffer view: off the elements of its host copy, made null"
            );
            left_null(
                buffer_null_notes::OFF_ELEMENT,
                true,
                address,
                len,
                element,
                fit.first,
            );
            note_null(buffer_null_notes::OFF_ELEMENT);
            return None;
        }
        None => fit.first += offset / element,
    }
    let width = copy.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    fit.count = elements_inside(fit.first, fit.count, unit, width);
    if window.is_some() {
        // A raw window needs the raw format; an earlier version kept the
        // title's, and the host then refused every structured unordered view.
        view_desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if refused(
        true,
        view_desc.Format,
        &fit,
        unit,
        width,
        address,
        len,
        element,
    ) {
        return None;
    }
    // SAFETY: the buffer member, which this view describes.
    unsafe {
        let member = &mut view_desc.Anonymous.Buffer;
        member.FirstElement = fit.first;
        member.NumElements = fit.count;
        member.CounterOffsetInBytes = 0;
        if window.is_some() {
            member.StructureByteStride = 0;
            member.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        }
    }
    let layer = crate::host::host()?;
    // SAFETY: a live buffer and a slot of one of our heaps.
    unsafe {
        layer.device.CreateUnorderedAccessView(
            &copy.buffer,
            None::<&ID3D12Resource>,
            Some(&view_desc),
            at,
        )
    };
    crate::shows::wrote(at, Some(&copy.buffer), "as an unordered buffer view");
    #[cfg(feature = "diagnostics")]
    count_made(
        true,
        asked_format,
        &title.fields(asked_format),
        _title_raw,
        window.map(|(_, _, lead)| lead),
        offset,
    );
    Some((
        Some(copy.buffer.clone()),
        window.map_or(0, |(_, _, lead)| lead),
    ))
}

/// The bytes of the host's constant view for a title's of `size`: whole
/// 256s, at most the 64 KiB a shader can index. The host removes the device
/// for a larger view, and the title's heap holds such sizes in slots it
/// does not use.
pub(super) fn constant_bytes(size: u32) -> u32 {
    const MOST: u32 = 65_536;
    size.min(MOST).next_multiple_of(256)
}
