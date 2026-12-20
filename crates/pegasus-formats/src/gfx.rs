//! Uncompressed Scaleform GFx / SWF container parser and solid-fill vector
//! shape encoder (`DefineShape3`).
//!
//! Organized into three pure sub-layers:
//! - `geometry`: 2D twip coordinates, Bezier segments, closed contours, and
//!   SWF `DefineShape3` bitstream encoding/unpacking.
//! - `timeline`: display-list placement records, depth layers, sprite timelines,
//!   and shape bounding-box/fill summaries.
//! - `container`: uncompressed `GFX` header verification, SWF tag indexing,
//!   `SymbolClass` decoding, and in-place shape replacement.

pub use container::{GfxMovie as Movie, HEADER_BYTES, names_movie};
pub use geometry::{
    SolidShapeParts, SwfContour as Contour, SwfEdge as Edge, SwfPoint as Point,
    SwfShapeBody as ShapeBody, shape,
};
pub use timeline::{
    LayerDepth as Depth, ShapeSummary as ShapeLook, SpriteTimeline as Sprite,
    TimelineEvent as Placement, TimelineOp as Change,
};

/// Maximum signed bit width representable in a 5-bit SWF `RECT` or `MoveTo` field.
const MAX_RECT_FIELD_BITS: u32 = 31;
/// Maximum signed bit width representable in a SWF edge delta (`NumBits` is 4-bit + 2).
const MAX_EDGE_DELTA_BITS: u32 = 17;
/// Sentinel 6-bit tag length indicating an extended LE `u32` payload size follows.
const EXTENDED_TAG_LEN: u16 = 0x3f;

// Standard SWF tag identifiers handled by this codec.
const TAG_END: u16 = 0;
const TAG_SHOW_FRAME: u16 = 1;
const TAG_PLACE_OBJECT: u16 = 4;
const TAG_REMOVE_OBJECT: u16 = 5;
const TAG_DEFINE_BUTTON: u16 = 7;
const TAG_PLACE_OBJECT2: u16 = 26;
const TAG_REMOVE_OBJECT2: u16 = 28;
const TAG_DEFINE_SHAPE3: u16 = 32;
const TAG_DEFINE_BUTTON2: u16 = 34;
const TAG_DEFINE_SPRITE: u16 = 39;
const TAG_PLACE_OBJECT3: u16 = 70;
const TAG_SYMBOL_CLASS: u16 = 76;

/// Internal axis-aligned SWF `RECT` record in twips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SwfRect {
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
}

impl SwfRect {
    fn byte_len_from_first_byte(first_byte: u8) -> usize {
        let field_bits = usize::from(first_byte >> 3);
        (5 + 4 * field_bits).div_ceil(8)
    }
}

/// Safe checked sequential reader over a byte slice.
struct ByteCursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    const fn pos(&self) -> usize {
        self.offset
    }

    const fn is_eof(&self) -> bool {
        self.offset >= self.data.len()
    }

    fn rest(&self) -> &'a [u8] {
        self.data.get(self.offset..).unwrap_or(&[])
    }

    fn read_u8(&mut self) -> Option<u8> {
        let val = *self.data.get(self.offset)?;
        self.offset += 1;
        Some(val)
    }

    fn read_array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let end = self.offset.checked_add(N)?;
        let slice = self.data.get(self.offset..end)?;
        self.offset = end;
        slice.try_into().ok()
    }

    fn read_u16_le(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.read_array()?))
    }

    fn read_u32_le(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.read_array()?))
    }

    fn take_slice(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(len)?;
        let slice = self.data.get(self.offset..end)?;
        self.offset = end;
        Some(slice)
    }

    fn read_nul_terminated(&mut self) -> Option<&'a [u8]> {
        let tail = self.data.get(self.offset..)?;
        let nul_pos = tail.iter().position(|&b| b == 0)?;
        let out = &tail[..nul_pos];
        self.offset += nul_pos + 1;
        Some(out)
    }
}

/// MSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    bit_offset: usize,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_offset: 0,
        }
    }

    fn read_unsigned(&mut self, count: u32) -> Option<u32> {
        if count > 32 {
            return None;
        }
        let mut acc = 0u32;
        for _ in 0..count {
            let byte_idx = self.bit_offset >> 3;
            let shift = 7 - (self.bit_offset & 7);
            let byte = *self.data.get(byte_idx)?;
            acc = (acc << 1) | u32::from((byte >> shift) & 1);
            self.bit_offset += 1;
        }
        Some(acc)
    }

    fn read_signed(&mut self, count: u32) -> Option<i32> {
        if count == 0 {
            return Some(0);
        }
        let raw = self.read_unsigned(count)?;
        let pad = 32 - count;
        Some(((raw << pad) as i32) >> pad)
    }

    const fn bytes_consumed(&self) -> usize {
        self.bit_offset.div_ceil(8)
    }
}

/// MSB-first bit writer backed by a 64-bit shift accumulator.
struct BitWriter {
    out: Vec<u8>,
    bit_acc: u64,
    bit_len: u32,
}

impl BitWriter {
    fn with_prefix(prefix: &[u8]) -> Self {
        Self {
            out: prefix.to_vec(),
            bit_acc: 0,
            bit_len: 0,
        }
    }

    fn write_unsigned(&mut self, value: u32, bits: u32) {
        debug_assert!(bits <= 32);
        if bits == 0 {
            return;
        }
        let mask = if bits == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bits) - 1
        };
        self.bit_acc = (self.bit_acc << bits) | (u64::from(value) & mask);
        self.bit_len += bits;
        while self.bit_len >= 8 {
            self.bit_len -= 8;
            self.out.push((self.bit_acc >> self.bit_len) as u8);
        }
        if self.bit_len == 0 {
            self.bit_acc = 0;
        } else {
            self.bit_acc &= (1u64 << self.bit_len) - 1;
        }
    }

    fn write_signed(&mut self, value: i32, bits: u32) {
        self.write_unsigned(value as u32, bits);
    }

    fn align_byte(&mut self) {
        if self.bit_len > 0 {
            let pad = 8 - self.bit_len;
            self.out.push((self.bit_acc << pad) as u8);
            self.bit_acc = 0;
            self.bit_len = 0;
        }
    }

    fn write_raw_bytes(&mut self, bytes: &[u8]) {
        self.align_byte();
        self.out.extend_from_slice(bytes);
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.out
    }
}

/// Computes the minimum two's-complement bit count required to represent `val`.
const fn min_signed_bits_one(val: i32) -> u32 {
    let folded = if val < 0 { !val } else { val };
    33 - folded.leading_zeros()
}

/// Computes the smallest signed field width covering all values in `slice`.
fn min_signed_bits(slice: &[i32]) -> u32 {
    let mut widest = 1u32;
    for &v in slice {
        let needed = min_signed_bits_one(v);
        if needed > widest {
            widest = needed;
        }
    }
    widest
}

fn decode_rect_from_cursor(cursor: &mut ByteCursor<'_>) -> Option<SwfRect> {
    let mut bits = BitReader::new(cursor.rest());
    let nbits = bits.read_unsigned(5)?;
    if nbits > MAX_RECT_FIELD_BITS {
        return None;
    }
    let x_min = bits.read_signed(nbits)?;
    let x_max = bits.read_signed(nbits)?;
    let y_min = bits.read_signed(nbits)?;
    let y_max = bits.read_signed(nbits)?;
    let consumed = bits.bytes_consumed();
    cursor.take_slice(consumed)?;
    Some(SwfRect {
        x_min,
        x_max,
        y_min,
        y_max,
    })
}

mod geometry {
    use super::{
        BitWriter, ByteCursor, MAX_EDGE_DELTA_BITS, MAX_RECT_FIELD_BITS, SwfRect,
        decode_rect_from_cursor, min_signed_bits,
    };

    const STYLE_FLAG_MOVE_TO: u32 = 0x01;
    const STYLE_FLAG_FILL0: u32 = 0x02;

    /// Two-dimensional integer coordinate in SWF twips (1/20 px, Y pointing downward).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SwfPoint {
        /// Horizontal offset in twips.
        pub x: i32,
        /// Vertical offset in twips (increasing downward).
        pub y: i32,
    }

    /// Directed vector segment continuing from the previous endpoint.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SwfEdge<P = SwfPoint> {
        /// Straight segment terminating at the given point.
        Line(P),
        /// Quadratic Bezier segment defined by an off-curve control point and end anchor.
        Curve {
            /// Quadratic Bezier control point.
            control: P,
            /// On-curve terminal anchor point.
            to: P,
        },
    }

    impl<P> SwfEdge<P>
    where
        P: Copy,
    {
        /// Returns `[control, end]` for curves, or `[end, end]` for straight lines.
        #[must_use]
        pub fn points(self) -> [P; 2] // [control_or_end, end]
        {
            match self {
                SwfEdge::Line(end) => [end, end],
                SwfEdge::Curve { control: c, to: t } => [c, t],
            }
        }

        /// Transforms every vertex carried by this edge via `transform`.
        #[must_use]
        pub fn map<Q>(self, transform: impl Fn(P) -> Q) -> SwfEdge<Q> {
            match self {
                SwfEdge::Line(end) => SwfEdge::Line(transform(end)),
                SwfEdge::Curve { control: c, to: t } => SwfEdge::Curve {
                    control: transform(c),
                    to: transform(t),
                },
            }
        }

        fn end_point(self) -> P {
            match self {
                SwfEdge::Line(end) | SwfEdge::Curve { to: end, .. } => end,
            }
        }
    }

    /// Closed vector path composed of an initial pen position and sequential edges.
    #[derive(PartialEq, Eq, Clone, Debug)]
    pub struct SwfContour<P = SwfPoint> {
        /// Initial pen vertex where the closed path begins and ends.
        pub start: P,
        /// Ordered sequence of line and quadratic curve segments.
        pub edges: std::vec::Vec<SwfEdge<P>>,
    }

    impl<P> SwfContour<P>
    where
        P: Copy,
    {
        /// Iterates over the initial vertex followed by every edge's control and end points.
        pub fn points<'a>(&'a self) -> impl Iterator<Item = P> + 'a {
            let head = std::iter::once(self.start);
            head.chain(self.edges.iter().flat_map(|seg| seg.points()))
        }

        /// Produces a transformed contour by applying `transform` to each point.
        #[must_use]
        pub fn map<Q>(&self, transform: impl Fn(P) -> Q) -> SwfContour<Q> {
            let mapped_edges = self.edges.iter().map(|seg| seg.map(&transform)).collect();
            SwfContour {
                start: transform(self.start),
                edges: mapped_edges,
            }
        }

        fn is_closed(&self) -> bool
        where
            P: PartialEq,
        {
            matches!(self.edges.last(), Some(last) if last.end_point() == self.start)
        }
    }

    /// Encoded payload of a SWF `DefineShape3` tag along with its character ID.
    #[derive(PartialEq, Eq, Clone, Debug)]
    pub struct SwfShapeBody {
        pub(super) char_id: u16,
        pub(super) payload: Vec<u8>,
    }

    /// Unpacked components of a single solid-fill `DefineShape3` payload for native
    /// Scaleform render-tree construction.
    #[derive(PartialEq, Eq, Clone, Debug)]
    pub struct SolidShapeParts {
        /// SWF character identifier.
        pub id: u16,
        /// `[x_min, y_min, x_max, y_max]` in twips.
        pub bounds_twips: [i32; 4],
        /// Solid fill color `[r, g, b, a]`.
        pub rgba: [u8; 4],
        /// Raw SWF shape-record bitstream beginning at `NumFillBits | NumLineBits` (`0x10`).
        pub path_bytes: Vec<u8>,
    }

    impl SwfShapeBody {
        /// Returns the SWF character ID associated with this shape definition.
        #[must_use = "returns the shape character id"]
        pub const fn id(&self) -> u16 {
            self.char_id
        }

        /// Extracts bounds, single solid RGBA fill, and raw shape-record bitstream
        /// from a `DefineShape3` payload built with one solid fill and zero strokes.
        #[must_use = "returns the decoded solid-fill shape parts"]
        pub fn solid_parts(&self) -> Option<SolidShapeParts> {
            let mut cursor = ByteCursor::new(&self.payload);
            let embedded_id = cursor.read_u16_le()?;
            if embedded_id != self.char_id {
                return None;
            }
            let rect = decode_rect_from_cursor(&mut cursor)?;
            let fill_count = cursor.read_u8()?;
            let fill_type = cursor.read_u8()?;
            if fill_count != 1 || fill_type != 0 {
                return None;
            }
            let rgba: [u8; 4] = cursor.read_array()?;
            let line_count = cursor.read_u8()?;
            if line_count != 0 {
                return None;
            }
            let remaining = cursor.rest();
            if remaining.len() < 2 {
                return None;
            }
            Some(SolidShapeParts {
                id: self.char_id,
                bounds_twips: [rect.x_min, rect.y_min, rect.x_max, rect.y_max],
                rgba,
                path_bytes: remaining.to_vec(),
            })
        }
    }

    fn compute_bounds(paths: &[SwfContour]) -> SwfRect {
        let mut iter = paths.iter().flat_map(SwfContour::points);
        let Some(first) = iter.next() else {
            return SwfRect {
                x_min: 0,
                x_max: 0,
                y_min: 0,
                y_max: 0,
            };
        };
        let mut rect = SwfRect {
            x_min: first.x,
            x_max: first.x,
            y_min: first.y,
            y_max: first.y,
        };
        for pt in iter {
            rect.x_min = rect.x_min.min(pt.x);
            rect.x_max = rect.x_max.max(pt.x);
            rect.y_min = rect.y_min.min(pt.y);
            rect.y_max = rect.y_max.max(pt.y);
        }
        rect
    }

    /// Encodes a single solid-fill SWF `DefineShape3` body for `paths` using fill
    /// style 0 (clockwise outer boundaries, counter-clockwise holes).
    ///
    /// Returns `None` if any contour is open or empty, or if any coordinate or edge
    /// delta overflows the SWF field limits.
    #[must_use = "returns the encoded DefineShape3 body if valid"]
    pub fn shape(shape_id: u16, fill_rgba: [u8; 4], paths: &[SwfContour]) -> Option<SwfShapeBody> {
        for path in paths {
            if !path.is_closed() {
                return None;
            }
        }

        let bounds = compute_bounds(paths);
        let rect_vals = [bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max];
        let rect_bits = min_signed_bits(&rect_vals);
        if rect_bits > MAX_RECT_FIELD_BITS {
            return None;
        }

        let mut writer = BitWriter::with_prefix(&shape_id.to_le_bytes());
        writer.write_unsigned(rect_bits, 5);
        for coord in rect_vals {
            writer.write_signed(coord, rect_bits);
        }

        writer.write_raw_bytes(&[
            1,
            0,
            fill_rgba[0],
            fill_rgba[1],
            fill_rgba[2],
            fill_rgba[3],
            0,
            0x10,
        ]);

        for (idx, path) in paths.iter().enumerate() {
            let is_first = idx == 0;
            let move_bits = min_signed_bits(&[path.start.x, path.start.y]);
            if move_bits > MAX_RECT_FIELD_BITS {
                return None;
            }
            let style_flags = if is_first {
                STYLE_FLAG_FILL0 | STYLE_FLAG_MOVE_TO
            } else {
                STYLE_FLAG_MOVE_TO
            };
            writer.write_unsigned(0, 1);
            writer.write_unsigned(style_flags, 5);
            writer.write_unsigned(move_bits, 5);
            writer.write_signed(path.start.x, move_bits);
            writer.write_signed(path.start.y, move_bits);
            if is_first {
                writer.write_unsigned(1, 1);
            }

            let mut pen = path.start;
            for &seg in &path.edges {
                match seg {
                    SwfEdge::Line(target) => {
                        let delta_x = target.x.checked_sub(pen.x)?;
                        let delta_y = target.y.checked_sub(pen.y)?;
                        if delta_x == 0 && delta_y == 0 {
                            continue;
                        }
                        let bits = min_signed_bits(&[delta_x, delta_y]).max(2);
                        if bits > MAX_EDGE_DELTA_BITS {
                            return None;
                        }
                        writer.write_unsigned(0b11, 2);
                        writer.write_unsigned(bits - 2, 4);
                        writer.write_unsigned(1, 1);
                        writer.write_signed(delta_x, bits);
                        writer.write_signed(delta_y, bits);
                        pen = target;
                    }
                    SwfEdge::Curve {
                        control: ctrl,
                        to: anchor,
                    } => {
                        let cdx = ctrl.x.checked_sub(pen.x)?;
                        let cdy = ctrl.y.checked_sub(pen.y)?;
                        let adx = anchor.x.checked_sub(ctrl.x)?;
                        let ady = anchor.y.checked_sub(ctrl.y)?;
                        let bits = min_signed_bits(&[cdx, cdy, adx, ady]).max(2);
                        if bits > MAX_EDGE_DELTA_BITS {
                            return None;
                        }
                        writer.write_unsigned(0b10, 2);
                        writer.write_unsigned(bits - 2, 4);
                        writer.write_signed(cdx, bits);
                        writer.write_signed(cdy, bits);
                        writer.write_signed(adx, bits);
                        writer.write_signed(ady, bits);
                        pen = anchor;
                    }
                }
            }
        }

        writer.write_unsigned(0, 6);
        let built = SwfShapeBody {
            char_id: shape_id,
            payload: writer.finish(),
        };
        Some(built)
    }
}

mod timeline {
    use super::geometry::SwfPoint;

    /// Timeline display-list operation executed at a depth layer.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum TimelineOp {
        /// Places a character at an unoccupied depth.
        Place(u16),
        /// Places a character as a clip mask covering deeper layers.
        Mask(u16),
        /// Replaces the existing character occupying this depth.
        Replace(u16),
        /// Modifies transform or color properties of the current depth occupant.
        Modify,
        /// Removes the occupant at this depth.
        Remove,
        /// Placement tag variant (`PlaceObject3`) whose full semantics are not decoded.
        Unread,
    }

    /// Z-order layer index inside a timeline (lower depths render behind higher depths).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct LayerDepth(pub u16);

    /// Single display-list event recorded on a root or sprite timeline.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct TimelineEvent {
        /// Zero-based frame number in which the tag occurs.
        pub frame: u16,
        /// Target timeline depth slot.
        pub depth: LayerDepth,
        /// Display-list mutation performed at `depth`.
        pub change: TimelineOp,
    }

    /// Decoded `DefineSprite` character and its frame-by-frame placement list.
    #[derive(PartialEq, Eq, Clone, Debug)]
    pub struct SpriteTimeline {
        /// Sprite character identifier.
        pub id: u16,
        /// Display-list mutations inside this sprite's timeline.
        pub placements: std::vec::Vec<TimelineEvent>,
    }

    /// External visual summary of a `DefineShape3` record: its twip bounding box
    /// and primary solid fill RGBA (if the first fill style is solid).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct ShapeSummary {
        /// Minimum corner `(x_min, y_min)` in twips.
        pub low: SwfPoint,
        /// Maximum corner `(x_max, y_max)` in twips.
        pub high: SwfPoint,
        /// Solid RGBA of fill style 1, or `None` if empty or non-solid (gradient/bitmap).
        pub rgba: std::option::Option<[u8; 4]>,
    }
}

mod container {
    use std::collections::HashMap;
    use std::ops::Range;

    use super::geometry::{SwfPoint, SwfShapeBody};
    use super::timeline::{LayerDepth, ShapeSummary, SpriteTimeline, TimelineEvent, TimelineOp};
    use super::{
        ByteCursor, EXTENDED_TAG_LEN, SwfRect, TAG_DEFINE_BUTTON, TAG_DEFINE_BUTTON2,
        TAG_DEFINE_SHAPE3, TAG_DEFINE_SPRITE, TAG_END, TAG_PLACE_OBJECT, TAG_PLACE_OBJECT2,
        TAG_PLACE_OBJECT3, TAG_REMOVE_OBJECT, TAG_REMOVE_OBJECT2, TAG_SHOW_FRAME, TAG_SYMBOL_CLASS,
        decode_rect_from_cursor,
    };

    /// Size in bytes of the fixed `GFX` prefix (`b"GFX"`, version byte, LE `u32` length).
    pub const HEADER_BYTES: usize = 8usize;

    const PO2_HAS_MOVE: u8 = 0x01;
    const PO2_HAS_CHARACTER: u8 = 0x02;
    const PO2_HAS_CLIP_DEPTH: u8 = 0x40;

    /// Indexed SWF tag inside a movie or sprite byte buffer.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct TagEntry {
        pub(super) tag_id: u16,
        pub(super) header_pos: usize,
        pub(super) payload_range: Range<usize>,
    }

    /// Checks whether the 8-byte header identifies an uncompressed `GFX` movie
    /// whose recorded total size equals `expected_len`.
    #[must_use = "checks whether bytes begin with a valid GFX header"]
    pub fn names_movie(prefix: &[u8; HEADER_BYTES], expected_len: usize) -> bool {
        if prefix[0] != b'G' || prefix[1] != b'F' || prefix[2] != b'X' {
            return false;
        }
        let declared = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]);
        usize::try_from(declared).is_ok_and(|sz| sz == expected_len)
    }

    /// Parses sequential SWF tags within `region` of `buffer`, stopping after the
    /// first `TAG_END` record. Returns `None` on any truncated header or payload.
    pub(super) fn parse_tag_stream(buffer: &[u8], region: Range<usize>) -> Option<Vec<TagEntry>> {
        if region.start > region.end || region.end > buffer.len() {
            return None;
        }
        let slice = &buffer[region.start..region.end];
        let mut cursor = ByteCursor::new(slice);
        let mut out = Vec::new();
        while !cursor.is_eof() {
            let rel_header = cursor.pos();
            let header_word = cursor.read_u16_le()?;
            let tag_id = header_word >> 6;
            let short_len = header_word & EXTENDED_TAG_LEN;
            let payload_len = if short_len == EXTENDED_TAG_LEN {
                usize::try_from(cursor.read_u32_le()?).ok()?
            } else {
                usize::from(short_len)
            };
            let rel_body_start = cursor.pos();
            cursor.take_slice(payload_len)?;
            let abs_header = region.start + rel_header;
            let abs_body_start = region.start + rel_body_start;
            let abs_body_end = abs_body_start + payload_len;
            out.push(TagEntry {
                tag_id,
                header_pos: abs_header,
                payload_range: abs_body_start..abs_body_end,
            });
            if tag_id == TAG_END {
                break;
            }
        }
        Some(out)
    }

    fn extract_timeline(buffer: &[u8], stream: &[TagEntry]) -> Option<Vec<TimelineEvent>> {
        let mut events = Vec::new();
        let mut current_frame = 0u16;
        for entry in stream {
            let payload = buffer.get(entry.payload_range.clone())?;
            let mut cursor = ByteCursor::new(payload);
            let (layer_depth, op) = match entry.tag_id {
                TAG_SHOW_FRAME => {
                    current_frame = current_frame.saturating_add(1);
                    continue;
                }
                TAG_PLACE_OBJECT => {
                    let char_id = cursor.read_u16_le()?;
                    let layer_depth = cursor.read_u16_le()?;
                    (layer_depth, TimelineOp::Place(char_id))
                }
                TAG_PLACE_OBJECT2 => {
                    let flags = cursor.read_u8()?;
                    let layer_depth = cursor.read_u16_le()?;
                    let has_move = (flags & PO2_HAS_MOVE) != 0;
                    let has_char = (flags & PO2_HAS_CHARACTER) != 0;
                    let has_clip = (flags & PO2_HAS_CLIP_DEPTH) != 0;
                    let op = if !has_char {
                        TimelineOp::Modify
                    } else {
                        let char_id = cursor.read_u16_le()?;
                        if has_move {
                            TimelineOp::Replace(char_id)
                        } else if has_clip {
                            TimelineOp::Mask(char_id)
                        } else {
                            TimelineOp::Place(char_id)
                        }
                    };
                    (layer_depth, op)
                }
                TAG_PLACE_OBJECT3 => {
                    let _flags = cursor.read_u16_le()?;
                    let layer_depth = cursor.read_u16_le()?;
                    (layer_depth, TimelineOp::Unread)
                }
                TAG_REMOVE_OBJECT => {
                    let _char_id = cursor.read_u16_le()?;
                    let layer_depth = cursor.read_u16_le()?;
                    (layer_depth, TimelineOp::Remove)
                }
                TAG_REMOVE_OBJECT2 => {
                    let layer_depth = cursor.read_u16_le()?;
                    (layer_depth, TimelineOp::Remove)
                }
                _ => continue,
            };
            events.push(TimelineEvent {
                frame: current_frame,
                depth: LayerDepth(layer_depth),
                change: op,
            });
        }
        Some(events)
    }

    fn inspect_shape_payload(after_id: &[u8]) -> Option<ShapeSummary> {
        let mut cursor = ByteCursor::new(after_id);
        let rect = decode_rect_from_cursor(&mut cursor)?;
        let short_count = cursor.read_u8()?;
        let fill_count = if short_count == 0xff {
            cursor.read_u16_le()?
        } else {
            u16::from(short_count)
        };
        let rgba = if fill_count > 0 {
            match cursor.read_u8() {
                Some(0) => Some(cursor.read_array::<4>()?),
                _ => None,
            }
        } else {
            None
        };
        let low = SwfPoint {
            x: rect.x_min,
            y: rect.y_min,
        };
        let high = SwfPoint {
            x: rect.x_max,
            y: rect.y_max,
        };
        Some(ShapeSummary { low, high, rgba })
    }

    /// Parsed index over an uncompressed Scaleform `GFX` byte buffer.
    pub struct GfxMovie<'buf> {
        buffer: &'buf [u8],
        pub(super) tags_start: usize,
        pub(super) tag_list: Vec<TagEntry>,
        shape_defs: HashMap<u16, usize>,
    }

    impl<'buf> GfxMovie<'buf> {
        /// Validates the `GFX` header and indexes every top-level SWF tag up to `End`.
        #[must_use = "returns the parsed movie if valid"]
        pub fn parse(raw_bytes: &'buf [u8]) -> Option<Self> {
            let prefix: &[u8; HEADER_BYTES] = raw_bytes.get(..HEADER_BYTES)?.try_into().ok()?;
            if !names_movie(prefix, raw_bytes.len()) {
                return None;
            }
            let rect_first = *raw_bytes.get(HEADER_BYTES)?;
            let rect_size = SwfRect::byte_len_from_first_byte(rect_first);
            let tags_start = HEADER_BYTES.checked_add(rect_size)?.checked_add(4)?;
            let tag_list = parse_tag_stream(raw_bytes, tags_start..raw_bytes.len())?;

            let mut shape_defs: HashMap<u16, usize> = HashMap::new();
            for entry in &tag_list {
                if entry.tag_id == TAG_DEFINE_SHAPE3
                    && let Some(payload) = raw_bytes.get(entry.payload_range.clone())
                    && let Some(id_bytes) = payload.get(..2)
                {
                    let id = u16::from_le_bytes([id_bytes[0], id_bytes[1]]);
                    *shape_defs.entry(id).or_insert(0) += 1;
                }
            }

            Some(Self {
                buffer: raw_bytes,
                tags_start,
                tag_list,
                shape_defs,
            })
        }

        fn payloads_for(&self, tag_id: u16) -> impl Iterator<Item = &'buf [u8]> + '_ {
            self.tag_list
                .iter()
                .filter(move |entry| entry.tag_id == tag_id)
                .filter_map(|entry| self.buffer.get(entry.payload_range.clone()))
        }

        /// Returns a map from character ID to the number of `DefineShape3` tags defining it.
        #[must_use = "returns the shape definition frequency map"]
        pub fn shape_counts(&self) -> &std::collections::HashMap<u16, usize> {
            &self.shape_defs
        }

        /// Returns the bounding box and primary solid fill color of `shape_id` when
        /// it is defined by exactly one `DefineShape3` tag.
        #[must_use = "returns the shape's bounds and primary fill"]
        pub fn shape_look(&self, shape_id: u16) -> Option<ShapeSummary> {
            if self.shape_defs.get(&shape_id).copied() != Some(1) {
                return None;
            }
            for payload in self.payloads_for(TAG_DEFINE_SHAPE3) {
                let mut cursor = ByteCursor::new(payload);
                if cursor.read_u16_le() == Some(shape_id) {
                    return inspect_shape_payload(cursor.rest());
                }
            }
            None
        }

        /// Reports whether the movie contains any `DefineButton` or `DefineButton2` tags.
        #[must_use = "reports whether button tags are present"]
        pub fn defines_buttons(&self) -> bool // true if button tags exist
        {
            self.tag_list.iter().any(|entry| {
                entry.tag_id == TAG_DEFINE_BUTTON || entry.tag_id == TAG_DEFINE_BUTTON2
            })
        }

        /// Returns all placement operations on the root movie timeline.
        #[must_use = "returns the parsed timeline placements"]
        pub fn timeline(&self) -> Option<Vec<TimelineEvent>> {
            extract_timeline(self.buffer, &self.tag_list)
        }

        /// Decodes every `DefineSprite` character and its nested timeline placements.
        #[must_use = "returns parsed sprites"]
        pub fn sprites(&self) -> Option<Vec<SpriteTimeline>> {
            let mut result = Vec::new();
            for payload in self.payloads_for(TAG_DEFINE_SPRITE) {
                let mut cursor = ByteCursor::new(payload);
                let sprite_id = cursor.read_u16_le()?;
                let _frame_count = cursor.read_u16_le()?;
                let inner_tags = parse_tag_stream(payload, 4..payload.len())?;
                let events = extract_timeline(payload, &inner_tags)?;
                result.push(SpriteTimeline {
                    id: sprite_id,
                    placements: events,
                });
            }
            Some(result)
        }

        /// Decodes all `SymbolClass` mappings `(character_id, exported_name_without_nul)`.
        #[must_use = "returns exported class symbol mappings"]
        pub fn classes(&self) -> Option<Vec<(u16, &'buf [u8])>> {
            let mut symbols = Vec::new();
            for payload in self.payloads_for(TAG_SYMBOL_CLASS) {
                let mut cursor = ByteCursor::new(payload);
                let count = cursor.read_u16_le()?;
                for _ in 0..count {
                    let char_id = cursor.read_u16_le()?;
                    let name = cursor.read_nul_terminated()?;
                    symbols.push((char_id, name));
                }
            }
            Some(symbols)
        }

        /// Serializes a modified copy of the movie with each `DefineShape3` matching
        /// an entry in `updates` replaced and the header length updated accordingly.
        ///
        /// Returns `None` if `updates` contains duplicate IDs or references any ID
        /// that is not defined by exactly one `DefineShape3` tag in this movie.
        #[must_use = "returns the patched movie bytes"]
        pub fn replace_shapes(&self, updates: &[SwfShapeBody]) -> Option<Vec<u8>> {
            let mut replacements: HashMap<u16, &[u8]> = HashMap::with_capacity(updates.len());
            for item in updates {
                if self.shape_defs.get(&item.char_id).copied() != Some(1) {
                    return None;
                }
                if replacements.insert(item.char_id, &item.payload).is_some() {
                    return None;
                }
            }

            let mut output = Vec::with_capacity(self.buffer.len());
            output.extend_from_slice(self.buffer.get(..self.tags_start)?);

            for entry in &self.tag_list {
                let maybe_new_payload = if entry.tag_id == TAG_DEFINE_SHAPE3 {
                    self.buffer
                        .get(entry.payload_range.clone())
                        .and_then(|p| p.get(..2))
                        .map(|id_bytes| u16::from_le_bytes([id_bytes[0], id_bytes[1]]))
                        .and_then(|id| replacements.get(&id).copied())
                } else {
                    None
                };

                if let Some(new_payload) = maybe_new_payload {
                    let hdr_word = (TAG_DEFINE_SHAPE3 << 6) | EXTENDED_TAG_LEN;
                    let byte_len = u32::try_from(new_payload.len()).ok()?;
                    output.extend_from_slice(&hdr_word.to_le_bytes());
                    output.extend_from_slice(&byte_len.to_le_bytes());
                    output.extend_from_slice(new_payload);
                } else {
                    let raw_tag = self.buffer.get(entry.header_pos..entry.payload_range.end)?;
                    output.extend_from_slice(raw_tag);
                }
            }

            let total_len = u32::try_from(output.len()).ok()?;
            output
                .get_mut(4..8)?
                .copy_from_slice(&total_len.to_le_bytes());
            Some(output)
        }
    }
}

// Unit tests covering header checks, tag streaming, timelines, and shape encoding.
#[cfg(test)]
mod unit_tests {
    use std::collections::HashMap;

    use super::container::{TagEntry, parse_tag_stream};
    use super::{
        BitReader, Change, Contour, Depth, EXTENDED_TAG_LEN, Edge, Movie, Placement, Point,
        ShapeBody, Sprite, TAG_DEFINE_BUTTON2, TAG_DEFINE_SHAPE3, TAG_DEFINE_SPRITE, TAG_END,
        TAG_PLACE_OBJECT2, TAG_PLACE_OBJECT3, TAG_REMOVE_OBJECT2, TAG_SHOW_FRAME, TAG_SYMBOL_CLASS,
        names_movie, shape,
    };

    fn encode_short_tag(tag_id: u16, body: &[u8]) -> Vec<u8> {
        let len = u16::try_from(body.len()).expect("short tag body length");
        assert!(len < EXTENDED_TAG_LEN);
        let mut buf = ((tag_id << 6) | len).to_le_bytes().to_vec();
        buf.extend_from_slice(body);
        buf
    }

    fn encode_long_tag(tag_id: u16, body: &[u8]) -> Vec<u8> {
        let len = u32::try_from(body.len()).expect("long tag body length");
        let mut buf = ((tag_id << 6) | EXTENDED_TAG_LEN).to_le_bytes().to_vec();
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(body);
        buf
    }

    /// Synthesizes a minimal uncompressed `GFX` v11 container with a 7-byte (11-bit)
    /// frame RECT, 30 fps rate, 1 frame count, and the provided raw tags.
    fn assemble_gfx(raw_tags: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GFX\x0b\x00\x00\x00\x00");
        out.extend_from_slice(&[11 << 3, 0, 0, 0, 0, 0, 0, 0, 30, 1, 0]);
        for raw in raw_tags {
            out.extend_from_slice(raw);
        }
        let total = u32::try_from(out.len()).unwrap().to_le_bytes();
        out[4..8].copy_from_slice(&total);
        out
    }

    fn raw_shape(char_id: u16, payload: &[u8]) -> ShapeBody {
        ShapeBody {
            char_id,
            payload: payload.to_vec(),
        }
    }

    fn pt(x: i32, y: i32) -> Point {
        Point { x, y }
    }

    fn poly_contour(start: Point, vertices: &[Point]) -> Contour {
        Contour {
            start,
            edges: vertices.iter().copied().map(Edge::Line).collect(),
        }
    }

    fn decode_style_flags(body: &ShapeBody, rect_byte_count: usize) -> Vec<u32> {
        let start_byte = 2 + rect_byte_count + 8;
        let mut reader = BitReader::new(&body.payload[start_byte..]);
        let mut flag_list = Vec::new();
        loop {
            let is_edge = reader.read_unsigned(1).unwrap();
            if is_edge == 0 {
                let flags = reader.read_unsigned(5).unwrap();
                if flags == 0 {
                    return flag_list;
                }
                flag_list.push(flags);
                if (flags & 0x01) != 0 {
                    let mb = reader.read_unsigned(5).unwrap();
                    let _ = reader.read_signed(mb).unwrap();
                    let _ = reader.read_signed(mb).unwrap();
                }
                if (flags & 0x02) != 0 {
                    let _ = reader.read_unsigned(1).unwrap();
                }
                if (flags & 0x04) != 0 {
                    let _ = reader.read_unsigned(1).unwrap();
                }
            } else {
                let straight = reader.read_unsigned(1).unwrap();
                let width = reader.read_unsigned(4).unwrap() + 2;
                if straight == 1 {
                    let general = reader.read_unsigned(1).unwrap();
                    if general == 1 {
                        let _ = reader.read_signed(width).unwrap();
                        let _ = reader.read_signed(width).unwrap();
                    } else {
                        let _ = reader.read_unsigned(1).unwrap();
                        let _ = reader.read_signed(width).unwrap();
                    }
                } else {
                    for _ in 0..4 {
                        let _ = reader.read_signed(width).unwrap();
                    }
                }
            }
        }
    }

    /// Checks `GFX` magic and total length matching.
    #[test]
    fn header_validation_requires_uncompressed_magic_and_exact_length() {
        let valid_hdr = *b"GFX\x0b\x20\x00\x00\x00";
        assert!(names_movie(&valid_hdr, 32));
        assert!(!names_movie(&valid_hdr, 31));
        assert!(!names_movie(b"CFX\x0b\x20\x00\x00\x00", 32));
    }

    #[test]
    fn parse_indexes_short_and_long_tags_and_stops_at_end() {
        let data = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_SPRITE, &[1, 2, 3, 4]),
            encode_long_tag(TAG_DEFINE_SHAPE3, &[4, 5]),
            encode_short_tag(TAG_END, &[]),
            encode_short_tag(TAG_DEFINE_SPRITE, &[9]),
        ]);

        let parsed = Movie::parse(&data).unwrap();
        assert_eq!(parsed.tags_start, 19);
        assert_eq!(parsed.tag_list.len(), 3);
        assert_eq!(
            parsed.tag_list[0],
            TagEntry {
                tag_id: TAG_DEFINE_SPRITE,
                header_pos: 19,
                payload_range: 21..25,
            }
        );
        assert_eq!(
            parsed.tag_list[1],
            TagEntry {
                tag_id: TAG_DEFINE_SHAPE3,
                header_pos: 25,
                payload_range: 31..33,
            }
        );
        assert_eq!(
            parsed.tag_list[2],
            TagEntry {
                tag_id: TAG_END,
                header_pos: 33,
                payload_range: 35..35,
            }
        );
    }

    #[test]
    fn truncated_or_overflowing_tags_are_rejected() {
        let sample = encode_short_tag(TAG_DEFINE_SPRITE, &[1, 2, 3]);
        assert!(parse_tag_stream(&sample, 0..4).is_none());
        assert!(parse_tag_stream(&sample, 0..1).is_none());

        let overflowing_long = [0xff, 0x09, 0xff, 0xff, 0xff, 0xff];
        assert!(parse_tag_stream(&overflowing_long, 0..overflowing_long.len()).is_none());
    }

    #[test]
    fn invalid_headers_fail_movie_parse() {
        let ok = assemble_gfx(&[encode_short_tag(TAG_END, &[])]);
        let mut cfx = ok.clone();
        cfx[0..3].copy_from_slice(b"CFX");
        let mut bad_len = ok.clone();
        bad_len[4] = bad_len[4].wrapping_add(1);

        assert!(Movie::parse(&ok).is_some());
        for rejected in [cfx.as_slice(), bad_len.as_slice(), b"GFX".as_slice(), &[]] {
            assert!(Movie::parse(rejected).is_none());
        }
    }

    #[test]
    fn replace_shapes_rewrites_target_and_updates_container_length() {
        let sprite_tag = encode_short_tag(TAG_DEFINE_SPRITE, &[1, 0, 1, 0]);
        let untouched = encode_short_tag(TAG_DEFINE_SHAPE3, &[8, 0, 0xaa]);
        let src = assemble_gfx(&[
            sprite_tag.clone(),
            encode_short_tag(TAG_DEFINE_SHAPE3, &[7, 0, 0xaa]),
            untouched.clone(),
            encode_short_tag(TAG_END, &[]),
        ]);
        let updated_payload = [7, 0, 1, 2, 3, 4, 5];

        let patched = Movie::parse(&src)
            .unwrap()
            .replace_shapes(&[raw_shape(7, &updated_payload)])
            .unwrap();
        let expected = assemble_gfx(&[
            sprite_tag,
            encode_long_tag(TAG_DEFINE_SHAPE3, &updated_payload),
            untouched,
            encode_short_tag(TAG_END, &[]),
        ]);
        assert_eq!(patched, expected);
    }

    #[test]
    fn replace_shapes_rejects_missing_duplicate_or_ambiguous_ids() {
        let dup_buf = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_SHAPE3, &[7, 0]),
            encode_short_tag(TAG_DEFINE_SHAPE3, &[7, 0]),
            encode_short_tag(TAG_END, &[]),
        ]);
        let single_buf = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_SHAPE3, &[7, 0]),
            encode_short_tag(TAG_END, &[]),
        ]);

        let dup_movie = Movie::parse(&dup_buf).unwrap();
        let single_movie = Movie::parse(&single_buf).unwrap();

        assert_eq!(dup_movie.shape_counts(), &HashMap::from([(7, 2)]));
        assert!(dup_movie.replace_shapes(&[raw_shape(7, &[7, 0])]).is_none());
        assert!(
            single_movie
                .replace_shapes(&[raw_shape(8, &[8, 0])])
                .is_none()
        );
        assert!(
            single_movie
                .replace_shapes(&[raw_shape(7, &[7, 0, 1]), raw_shape(7, &[7, 0, 2])])
                .is_none()
        );
    }

    #[test]
    fn shape_look_decodes_bounds_solid_rgba_gradient_and_extended_fill_counts() {
        let tri = poly_contour(pt(-40, 10), &[pt(300, 10), pt(300, 700), pt(-40, 10)]);
        let encoded_tri = shape(7, [1, 2, 3, 4], &[tri]).unwrap();
        let grad_body = [8, 0, 0x08, 0, 0xff, 1, 0, 0x10];
        let ext_solid = [9, 0, 0x08, 0, 0xff, 1, 0, 0, 9, 8, 7, 6];
        let buf = assemble_gfx(&[
            encode_long_tag(TAG_DEFINE_SHAPE3, &encoded_tri.payload),
            encode_short_tag(TAG_DEFINE_SHAPE3, &grad_body),
            encode_short_tag(TAG_DEFINE_SHAPE3, &ext_solid),
            encode_short_tag(TAG_END, &[]),
        ]);

        let movie = Movie::parse(&buf).unwrap();
        let look7 = movie.shape_look(7).unwrap();
        assert_eq!(look7.low, pt(-40, 10));
        assert_eq!(look7.high, pt(300, 700));
        assert_eq!(look7.rgba, Some([1, 2, 3, 4]));
        assert!(movie.shape_look(8).unwrap().rgba.is_none());
        assert_eq!(movie.shape_look(9).unwrap().rgba, Some([9, 8, 7, 6]));
        assert!(movie.shape_look(10).is_none());
    }

    #[test]
    fn empty_define_shape_tag_does_not_overread_next_tag_header() {
        let buf = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_SHAPE3, &[]),
            encode_short_tag(TAG_END, &[0; 7]),
        ]);
        let movie = Movie::parse(&buf).unwrap();
        assert_eq!(movie.shape_counts().len(), 0);
        assert!(movie.replace_shapes(&[raw_shape(7, &[7, 0])]).is_none());
    }

    #[test]
    fn sprite_timeline_decodes_all_placement_variants_across_frames() {
        let mut inner = Vec::new();
        inner.extend_from_slice(&encode_short_tag(
            TAG_PLACE_OBJECT2,
            &[0b110, 1, 0, 2, 1, 0],
        ));
        inner.extend_from_slice(&encode_short_tag(TAG_PLACE_OBJECT2, &[0b011, 1, 0, 3, 0]));
        inner.extend_from_slice(&encode_short_tag(TAG_PLACE_OBJECT2, &[0x46, 2, 0, 9, 0]));
        inner.extend_from_slice(&encode_short_tag(TAG_SHOW_FRAME, &[]));
        inner.extend_from_slice(&encode_short_tag(TAG_PLACE_OBJECT2, &[0b101, 1, 0, 0]));
        inner.extend_from_slice(&encode_short_tag(TAG_REMOVE_OBJECT2, &[1, 0]));
        inner.extend_from_slice(&encode_short_tag(TAG_PLACE_OBJECT3, &[0, 0, 4, 0]));
        inner.extend_from_slice(&encode_short_tag(TAG_END, &[]));

        let mut sprite_body = vec![5, 0, 2, 0];
        sprite_body.extend_from_slice(&inner);
        let buf = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_SPRITE, &sprite_body),
            encode_short_tag(TAG_END, &[]),
        ]);

        let decoded = Movie::parse(&buf).unwrap().sprites().unwrap();
        let make_ev = |f, d, c| Placement {
            frame: f,
            depth: Depth(d),
            change: c,
        };
        let expected_events = vec![
            make_ev(0, 1, Change::Place(0x0102)),
            make_ev(0, 1, Change::Replace(3)),
            make_ev(0, 2, Change::Mask(9)),
            make_ev(1, 1, Change::Modify),
            make_ev(1, 1, Change::Remove),
            make_ev(1, 4, Change::Unread),
        ];
        assert_eq!(
            decoded,
            vec![Sprite {
                id: 5,
                placements: expected_events,
            }]
        );
    }

    #[test]
    fn truncated_placement_records_fail_timeline_and_sprite_decoding() {
        let mut inner = encode_short_tag(TAG_PLACE_OBJECT2, &[0b10, 1, 0]);
        inner.extend_from_slice(&encode_short_tag(TAG_END, &[]));
        let mut sprite_body = vec![5, 0, 1, 0];
        sprite_body.extend_from_slice(&inner);
        let buf = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_SPRITE, &sprite_body),
            encode_short_tag(TAG_PLACE_OBJECT2, &[0b10, 1]),
            encode_short_tag(TAG_END, &[]),
        ]);

        let movie = Movie::parse(&buf).unwrap();
        assert!(movie.sprites().is_none());
        assert!(movie.timeline().is_none());
    }

    #[test]
    fn symbol_class_decodes_pairs_and_rejects_truncated_tables() {
        let mut sym_bytes = Vec::new();
        sym_bytes.extend_from_slice(&[2, 0, 5, 0]);
        sym_bytes.extend_from_slice(b"first\0");
        sym_bytes.extend_from_slice(&[6, 0]);
        sym_bytes.extend_from_slice(b"second\0");

        let valid = assemble_gfx(&[
            encode_short_tag(TAG_SYMBOL_CLASS, &sym_bytes),
            encode_short_tag(TAG_END, &[]),
        ]);
        let truncated = assemble_gfx(&[
            encode_short_tag(TAG_SYMBOL_CLASS, &sym_bytes[..sym_bytes.len() - 1]),
            encode_short_tag(TAG_END, &[]),
        ]);

        let expected: Vec<(u16, &[u8])> = vec![(5, b"first"), (6, b"second")];
        assert_eq!(Movie::parse(&valid).unwrap().classes(), Some(expected));
        assert!(Movie::parse(&truncated).unwrap().classes().is_none());
    }

    #[test]
    fn encoded_triangle_and_curve_match_exact_swf_bitstream() {
        let tri = poly_contour(pt(0, 0), &[pt(20, 0), pt(0, 20), pt(0, 0)]);
        let tri_body = shape(7, [0xff; 4], &[tri]).unwrap();
        assert_eq!(tri_body.id(), 7);
        let expected_tri: [u8; 24] = [
            0x07, 0x00, 0x30, 0x0a, 0x00, 0xa0, 0x01, 0x00, 0xff, 0xff, 0xff, 0xff, 0x00, 0x10,
            0x0c, 0x27, 0x4a, 0x80, 0x69, 0xb1, 0x4d, 0x20, 0x58, 0x00,
        ];
        assert_eq!(tri_body.payload.as_slice(), &expected_tri);

        let curved = Contour {
            start: pt(10, 10),
            edges: vec![
                Edge::Curve {
                    control: pt(30, 10),
                    to: pt(30, 30),
                },
                Edge::Line(pt(10, 10)),
            ],
        };
        let curve_body = shape(1, [0, 0, 0, 0xff], &[curved]).unwrap();
        let expected_curve: [u8; 24] = [
            0x01, 0x00, 0x31, 0x4f, 0x14, 0xf0, 0x01, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x10,
            0x0c, 0xaa, 0x56, 0x45, 0x00, 0x01, 0x4d, 0x36, 0x58, 0x00,
        ];
        assert_eq!(curve_body.payload.as_slice(), &expected_curve);
    }

    #[test]
    fn style_change_records_set_fill_only_on_initial_contour() {
        let tri = poly_contour(pt(0, 0), &[pt(0, 20), pt(20, 0), pt(0, 0)]);
        let outer = poly_contour(pt(0, 0), &[pt(0, 40), pt(40, 40), pt(40, 0), pt(0, 0)]);
        let inner = poly_contour(
            pt(10, 10),
            &[pt(30, 10), pt(30, 30), pt(10, 30), pt(10, 10)],
        );

        let single = shape(1, [0; 4], &[tri]).unwrap();
        let donut = shape(2, [0; 4], &[inner, outer]).unwrap();
        assert_eq!(decode_style_flags(&single, 4), [0b00011]);
        assert_eq!(decode_style_flags(&donut, 5), [0b00011, 0b00001]);
    }

    #[test]
    fn defines_buttons_detects_button_tags() {
        let none_buf = assemble_gfx(&[encode_short_tag(TAG_END, &[])]);
        let btn_buf = assemble_gfx(&[
            encode_short_tag(TAG_DEFINE_BUTTON2, &[1, 0, 0, 0, 0, 0]),
            encode_short_tag(TAG_END, &[]),
        ]);
        assert!(!Movie::parse(&none_buf).unwrap().defines_buttons());
        assert!(Movie::parse(&btn_buf).unwrap().defines_buttons());
    }

    #[test]
    fn contour_map_and_points_transform_all_vertices() {
        let src = poly_contour(pt(1, 2), &[pt(3, 4), pt(1, 2)]);
        let dst = src.map(|p| [f64::from(p.x) * 0.5, f64::from(p.y)]);
        assert_eq!(dst.start, [0.5, 2.0]);
        assert_eq!(dst.edges, [Edge::Line([1.5, 4.0]), Edge::Line([0.5, 2.0])]);
        assert_eq!(
            dst.points().collect::<Vec<_>>(),
            vec![[0.5, 2.0], [1.5, 4.0], [1.5, 4.0], [0.5, 2.0], [0.5, 2.0]]
        );
    }

    #[test]
    fn empty_shape_and_solid_parts_roundtrip() {
        let empty = shape(0x0102, [0, 0, 0, 0xff], &[]).unwrap();
        let expected_empty: [u8; 13] = [
            0x02, 0x01, 0x08, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x10, 0x00,
        ];
        assert_eq!(empty.payload.as_slice(), &expected_empty);
        let parts = empty.solid_parts().unwrap();
        assert_eq!(parts.id, 0x0102);
        assert_eq!(parts.bounds_twips, [0, 0, 0, 0]);
        assert_eq!(parts.rgba, [0, 0, 0, 0xff]);
        assert_eq!(parts.path_bytes, [0x10, 0x00]);

        let box_c = poly_contour(
            pt(50, 100),
            &[pt(1230, 100), pt(1230, 1180), pt(50, 1180), pt(50, 100)],
        );
        let box_body = shape(42, [0x12, 0x34, 0x56, 0xfe], &[box_c]).unwrap();
        let box_parts = box_body.solid_parts().unwrap();
        assert_eq!(box_parts.id, 42);
        assert_eq!(box_parts.bounds_twips, [50, 100, 1230, 1180]);
        assert_eq!(box_parts.rgba, [0x12, 0x34, 0x56, 0xfe]);
        assert_eq!(box_parts.path_bytes.first(), Some(&0x10));
        assert!(box_parts.path_bytes.len() > 4);
    }

    #[test]
    fn shape_rejects_oversized_deltas_and_unclosed_or_empty_contours() {
        let huge_delta = poly_contour(pt(0, 0), &[pt(1 << 16, 0), pt(0, 0)]);
        let overflow_delta = poly_contour(pt(i32::MAX, 0), &[pt(i32::MIN, 0), pt(i32::MAX, 0)]);
        let unclosed = poly_contour(pt(0, 0), &[pt(20, 0), pt(0, 20)]);
        let degenerate = poly_contour(pt(0, 0), &[]);

        for bad in [&huge_delta, &overflow_delta, &unclosed, &degenerate] {
            assert!(shape(1, [0; 4], std::slice::from_ref(bad)).is_none());
        }
    }
}
