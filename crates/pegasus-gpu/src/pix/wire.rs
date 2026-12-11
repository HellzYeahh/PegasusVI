//! PegasusVI PIX3 binary wire protocol decoder.
//!
//! Decodes `WINPIX_EVENT_PIX3BLOB_VERSION` (V1/V2), `D3D12_EVENT_METADATA`,
//! plain UTF-16LE/ANSI marker strings, and Xbox `InsertGpuMarker` payloads into
//! bounded [`DecodedMarker`] values without ever panicking on malformed input.

use std::ffi::c_void;

use super::format::render_pix_format;

/// D3D12 / PIX metadata format discriminators.
pub(crate) const META_UTF16: u32 = 0;
pub(crate) const META_ANSI: u32 = 1;
pub(crate) const META_BLOB: u32 = 2;
pub(crate) const META_BLOB_V2: u32 = 6_345_127;

/// Xbox `PIXEventType` wire opcodes.
pub(crate) const OPCODE_END: u8 = 0x00;
pub(crate) const OPCODE_BEGIN: u8 = 0x01;
pub(crate) const OPCODE_MARKER: u8 = 0x02;

/// `PIXEncodeEventInfo` 64-bit header bit layout.
const HDR_QWORD_COUNT_MASK: u64 = 0x7F;
const HDR_TYPE_SHIFT: u32 = 7;
const HDR_TYPE_MASK: u64 = 0x1F;
const HDR_META_SHIFT: u32 = 12;
const HDR_META_MASK: u64 = 0xFF;
const HDR_TS_SHIFT: u32 = 20;
const HDR_TS_MASK: u64 = 0x0000_0FFF_FFFF_FFFF;

/// `PIX_EVENT_METADATA_*` header byte flags.
const FLAG_ON_CONTEXT: u8 = 0x01;
const FLAG_ANSI_FORMAT: u8 = 0x02;
const FLAG_EXPLICIT_ARGB: u8 = 0xF0;

/// `PIXEncodeStringInfo` descriptor word layout.
pub(super) const STR_ALIGN_SHIFT: u32 = 60;
pub(super) const STR_ALIGN_MASK: u64 = 0x0F;
pub(super) const STR_CHUNK_SHIFT: u32 = 55;
pub(super) const STR_CHUNK_MASK: u64 = 0x1F;
pub(super) const STR_ANSI_FLAG: u64 = 1u64 << 54;
pub(super) const STR_SHORTCUT_FLAG: u64 = 1u64 << 53;

/// Defensive decode limits against corrupted or adversarial guest payloads.
pub(crate) const MAX_PAYLOAD_BYTES: usize = 16 * 1024;
pub(super) const OUTPUT_CHAR_LIMIT: usize = 1024;

/// Decoded PIX event classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixEventKind {
    EndEvent = 0,
    BeginEvent = 1,
    SetMarker = 2,
}

/// Color attribute attached to a PIX3 event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PixColor {
    None,
    Indexed(u8), // palette index 1..=7
    Argb(u64),   // explicit 64-bit ARGB word
}

/// Fully decoded PIX marker ready for host forwarding or tracing output.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct DecodedPixMarker {
    pub(crate) kind: PixEventKind,
    pub(crate) name: String,
    pub(crate) color: PixColor,
    pub(crate) timestamp: u64, // raw 44-bit PIX3 timestamp
}

impl DecodedPixMarker {
    /// Creates an empty `EndEvent` marker.
    pub(crate) fn closing() -> Self {
        Self::empty(PixEventKind::EndEvent, 0)
    }

    fn empty(kind: PixEventKind, timestamp: u64) -> Self {
        Self::bare(kind, String::new(), timestamp)
    }

    /// A marker with a name and no colour.
    fn bare(kind: PixEventKind, name: String, timestamp: u64) -> Self {
        Self {
            kind,
            name,
            color: PixColor::None,
            timestamp,
        }
    }
}

/// Converts a guest `(pData, Size)` pair into a bounded byte slice.
///
/// # Safety
/// If `ptr` is non-null and `byte_len > 0`, `ptr` must be valid for reads of
/// `min(byte_len as usize, MAX_PAYLOAD_BYTES)` bytes.
pub(crate) unsafe fn wire_bytes<'a>(ptr: *const c_void, byte_len: u32) -> &'a [u8] {
    let clamped = (byte_len as usize).min(MAX_PAYLOAD_BYTES);
    if ptr.is_null() || clamped == 0 {
        return &[];
    }
    // SAFETY: caller guarantees readable memory over `clamped` bytes.
    unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), clamped) }
}

/// Little-endian 64-bit word stream cursor over a bounded PIX3 blob slice.
pub(super) struct BlobCursor<'a> {
    raw: &'a [u8],
    byte_cap: usize,
    qword_cap: usize,
    pos: usize,
}

impl<'a> BlobCursor<'a> {
    pub(super) fn new(raw: &'a [u8], byte_cap: usize) -> Self {
        let clamped_bytes = byte_cap.min(raw.len());
        Self {
            raw,
            byte_cap: clamped_bytes,
            qword_cap: clamped_bytes / 8,
            pos: 0,
        }
    }

    pub(super) fn has_bytes(&self) -> bool {
        self.pos.saturating_mul(8) < self.byte_cap
    }

    pub(super) fn next_qword(&mut self) -> Option<u64> {
        if self.pos >= self.qword_cap {
            return None;
        }
        let off = self.pos.checked_mul(8)?;
        let chunk: [u8; 8] = self.raw.get(off..off.checked_add(8)?)?.try_into().ok()?;
        self.pos += 1;
        Some(u64::from_le_bytes(chunk))
    }

    /// Reads an inline NUL-terminated ANSI or UTF-16LE string and advances across aligned chunks.
    pub(super) fn read_string(
        &mut self,
        ansi: bool,
        lead_align: usize,
        chunk_granularity: usize,
    ) -> String {
        let start_byte = self.pos.saturating_mul(8);
        if start_byte >= self.byte_cap {
            self.pos = self.pos.min(self.qword_cap);
            return String::new();
        }
        let window = &self.raw[start_byte..self.byte_cap];
        if lead_align >= window.len() {
            self.pos = self.qword_cap;
            return String::new();
        }
        let body = &window[lead_align..];

        let (decoded, consumed_bytes) = if ansi {
            let nul_idx = body.iter().position(|&b| b == 0);
            let str_end = nul_idx.unwrap_or(body.len());
            let step = nul_idx.map_or(body.len(), |idx| idx + 1);
            (decode_ansi_bounded(&body[..str_end]), step)
        } else {
            let mut units = Vec::with_capacity((body.len() / 2).min(OUTPUT_CHAR_LIMIT));
            let mut step = body.len();
            for (idx, pair) in body.chunks_exact(2).enumerate() {
                let cu = u16::from_le_bytes([pair[0], pair[1]]);
                if cu == 0 {
                    step = (idx + 1) * 2;
                    break;
                }
                if units.len() < OUTPUT_CHAR_LIMIT {
                    units.push(cu);
                }
            }
            (String::from_utf16_lossy(&units), step)
        };

        let span = lead_align.saturating_add(consumed_bytes);
        let step_chunk = chunk_granularity.max(8);
        let padded = span.div_ceil(step_chunk).saturating_mul(step_chunk);
        let qwords_advanced = padded.div_ceil(8).max(1);
        self.pos = self.pos.saturating_add(qwords_advanced).min(self.qword_cap);
        decoded
    }
}

fn read_header_u64(raw: &[u8]) -> Option<u64> {
    let head: [u8; 8] = raw.get(0..8)?.try_into().ok()?;
    Some(u64::from_le_bytes(head))
}

/// Decodes a `SetMarker` or `BeginEvent` payload; `entry_kind` always wins over internal blob kind.
pub(crate) fn decode_payload(
    entry_kind: PixEventKind,
    meta_ver: u32,
    raw: &[u8],
) -> Option<DecodedPixMarker> {
    if raw.is_empty() {
        return (entry_kind != PixEventKind::SetMarker)
            .then(|| DecodedPixMarker::empty(entry_kind, 0));
    }
    match meta_ver {
        META_BLOB | META_BLOB_V2 => {
            if let Some(mut parsed) = parse_pix3_blob(raw) {
                parsed.kind = entry_kind;
                return Some(parsed);
            }
            (entry_kind == PixEventKind::BeginEvent)
                .then(|| DecodedPixMarker::empty(PixEventKind::BeginEvent, 0))
        }
        META_ANSI => Some(DecodedPixMarker::bare(
            entry_kind,
            decode_ansi_bounded(raw),
            0,
        )),
        _ => {
            if is_probable_gpu_pix3_blob(raw)
                && let Some(mut parsed) = parse_pix3_blob(raw)
            {
                parsed.kind = entry_kind;
                return Some(parsed);
            }
            Some(DecodedPixMarker::bare(
                entry_kind,
                decode_unicode_or_ansi(raw),
                0,
            ))
        }
    }
}

/// Decodes a guest `InsertGpuMarker(opcode, pData, Size)` command packet.
pub(crate) fn decode_gpu_marker(opcode: u8, raw: &[u8]) -> Option<DecodedPixMarker> {
    let forced_kind = match opcode {
        OPCODE_END => {
            let ts = parse_pix3_blob(raw).map_or(0, |m| m.timestamp);
            return Some(DecodedPixMarker::empty(PixEventKind::EndEvent, ts));
        }
        OPCODE_BEGIN => PixEventKind::BeginEvent,
        OPCODE_MARKER => PixEventKind::SetMarker,
        _ => return None,
    };

    if let Some(mut parsed) = parse_pix3_blob(raw) {
        parsed.kind = forced_kind;
        return Some(parsed);
    }
    if !raw.is_empty() {
        return Some(DecodedPixMarker::bare(
            forced_kind,
            decode_unicode_or_ansi(raw),
            0,
        ));
    }
    (forced_kind == PixEventKind::BeginEvent)
        .then(|| DecodedPixMarker::empty(PixEventKind::BeginEvent, 0))
}

fn is_probable_gpu_pix3_blob(raw: &[u8]) -> bool {
    if raw.len() < 8 || !raw.len().is_multiple_of(8) {
        return false;
    }
    let Some(hdr) = read_header_u64(raw) else {
        return false;
    };
    let qwords_declared = (hdr & HDR_QWORD_COUNT_MASK) as usize;
    let op_type = ((hdr >> HDR_TYPE_SHIFT) & HDR_TYPE_MASK) as u8;
    let meta = ((hdr >> HDR_META_SHIFT) & HDR_META_MASK) as u8;
    let ts = (hdr >> HDR_TS_SHIFT) & HDR_TS_MASK;

    let actual_qwords = raw.len() / 8;
    let valid_color_bits = (meta & FLAG_EXPLICIT_ARGB) == FLAG_EXPLICIT_ARGB || (meta & 0x80) == 0;
    qwords_declared == actual_qwords
        && qwords_declared >= 1
        && op_type <= OPCODE_MARKER
        && (meta & 0x0C) == 0
        && valid_color_bits
        && ts == 0
}

fn decode_ansi_bounded(raw: &[u8]) -> String {
    let stop = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let slice = &raw[..stop.min(OUTPUT_CHAR_LIMIT * 4)];
    let mut text = String::new();
    let mut char_count = 0usize;
    for ch in String::from_utf8_lossy(slice).chars() {
        if char_count >= OUTPUT_CHAR_LIMIT {
            break;
        }
        if ch > '\0' {
            text.push(ch);
            char_count += 1;
        }
    }
    text
}

fn decode_utf16le_bounded(raw: &[u8]) -> String {
    let mut units = Vec::with_capacity((raw.len() / 2).min(OUTPUT_CHAR_LIMIT));
    for pair in raw.chunks_exact(2) {
        let cu = u16::from_le_bytes([pair[0], pair[1]]);
        if cu == 0 || units.len() >= OUTPUT_CHAR_LIMIT {
            break;
        }
        units.push(cu);
    }
    String::from_utf16_lossy(units.as_slice())
}

fn decode_unicode_or_ansi(raw: &[u8]) -> String {
    if raw.len() >= 2 && raw.len().is_multiple_of(2) {
        let zero_hi = raw.chunks_exact(2).any(|pair| pair[1] == 0);
        let pure_ascii = raw
            .iter()
            .all(|&b| b == 0 || b == b'\t' || (0x20..=0x7E).contains(&b));
        if zero_hi || !pure_ascii {
            return decode_utf16le_bounded(raw);
        }
    }
    decode_ansi_bounded(raw)
}

/// Parses a binary PIX3 event blob header, color, format string, and varargs.
pub(crate) fn parse_pix3_blob(raw: &[u8]) -> Option<DecodedPixMarker> {
    let hdr = read_header_u64(raw)?;
    let declared_qwords = (hdr & HDR_QWORD_COUNT_MASK) as usize;
    let raw_op = ((hdr >> HDR_TYPE_SHIFT) & HDR_TYPE_MASK) as u8;
    let meta = ((hdr >> HDR_META_SHIFT) & HDR_META_MASK) as u8;
    let timestamp = (hdr >> HDR_TS_SHIFT) & HDR_TS_MASK;

    let kind = match raw_op {
        OPCODE_END => PixEventKind::EndEvent,
        OPCODE_BEGIN => PixEventKind::BeginEvent,
        OPCODE_MARKER => PixEventKind::SetMarker,
        _ => return None,
    };
    if declared_qwords == 0 {
        return None;
    }
    if kind == PixEventKind::EndEvent {
        return Some(DecodedPixMarker::empty(kind, timestamp));
    }

    let byte_cap = declared_qwords.saturating_mul(8).min(raw.len());
    let mut cursor = BlobCursor::new(raw, byte_cap);
    let _hdr_consumed = cursor.next_qword()?;

    let shade = if (meta & FLAG_EXPLICIT_ARGB) == FLAG_EXPLICIT_ARGB {
        PixColor::Argb(cursor.next_qword()?)
    } else {
        let idx = (meta >> 4) & 0x07;
        if idx == 0 {
            PixColor::None
        } else {
            PixColor::Indexed(idx)
        }
    };

    let _on_context = (meta & FLAG_ON_CONTEXT) != 0;
    let ansi_fmt = (meta & FLAG_ANSI_FORMAT) != 0;
    if !cursor.has_bytes() {
        return None;
    }

    let fmt_str = cursor.read_string(ansi_fmt, 0, 8);
    let rendered = render_pix_format(&fmt_str, &mut cursor);
    Some(DecodedPixMarker {
        kind,
        name: rendered,
        color: shade,
        timestamp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_event_hdr(ts: u64, op: u8, qwords: u8, meta: u8) -> u64 {
        ((ts & HDR_TS_MASK) << HDR_TS_SHIFT)
            | ((u64::from(meta) & HDR_META_MASK) << HDR_META_SHIFT)
            | ((u64::from(op) & HDR_TYPE_MASK) << HDR_TYPE_SHIFT)
            | (u64::from(qwords) & HDR_QWORD_COUNT_MASK)
    }

    fn pack_str_info(ansi: bool, chunk_sz: u8, align: u8) -> u64 {
        ((u64::from(align) & STR_ALIGN_MASK) << STR_ALIGN_SHIFT)
            | ((u64::from(chunk_sz) & STR_CHUNK_MASK) << STR_CHUNK_SHIFT)
            | if ansi { STR_ANSI_FLAG } else { 0 }
    }

    fn append_padded_bytes(words: &mut Vec<u64>, payload: &[u8]) {
        let mut padded = payload.to_vec();
        let rem = padded.len() % 8;
        if rem > 0 {
            padded.resize(padded.len() + (8 - rem), 0u8);
        }
        for c in padded.chunks_exact(8) {
            words.push(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ]));
        }
    }

    fn append_ansi_str(words: &mut Vec<u64>, s: &str) {
        let mut b = s.as_bytes().to_vec();
        b.push(0u8);
        append_padded_bytes(words, &b);
    }

    fn append_wide_str(words: &mut Vec<u64>, s: &str) {
        let b: Vec<u8> = s
            .encode_utf16()
            .chain(Some(0))
            .flat_map(|unit| unit.to_le_bytes())
            .collect();
        append_padded_bytes(words, &b);
    }

    fn words_to_bytes(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Hand-assembled V2 BeginEvent: timestamp 0x0123_4567_89AB, 9 QWORDs, metadata 0xF3
    /// (explicit ARGB, ANSI format, on-context), format "Pass %s #%d %.1f" with "Sky", -7, 2.5.
    fn golden_begin_ansi() -> Vec<u8> {
        words_to_bytes(&[
            0x1234_5678_9ABF_3089u64,
            0x0000_0000_FF11_2233u64,
            u64::from_le_bytes(*b"Pass %s "),
            u64::from_le_bytes(*b"#%d %.1f"),
            0u64,
            0x0440_0000_0000_0000u64,
            u64::from_le_bytes(*b"Sky\0\0\0\0\0"),
            (-7i64) as u64,
            2.5f64.to_bits(),
        ])
    }

    /// Hand-assembled GPU-context SetMarker: 5 QWORDs, metadata 0x31 (palette colour 3,
    /// on-context), UTF-16 format "Cue:%ls" with the wide argument "Sun".
    fn golden_marker_utf16() -> Vec<u8> {
        words_to_bytes(&[
            0x0000_0000_0003_1105u64,
            u64::from_le_bytes([b'C', 0, b'u', 0, b'e', 0, b':', 0]),
            u64::from_le_bytes([b'%', 0, b'l', 0, b's', 0, 0, 0]),
            0x0400_0000_0000_0000u64,
            u64::from_le_bytes([b'S', 0, b'u', 0, b'n', 0, 0, 0]),
        ])
    }

    /// One-QWORD EndEvent carrying timestamp 0x42.
    fn golden_end_ts42() -> [u8; 8] {
        0x0000_0000_0420_0001u64.to_le_bytes()
    }

    /// One-QWORD EndEvent with a zero timestamp, as a GPU context writes it.
    fn gpu_end_ts0() -> [u8; 8] {
        1u64.to_le_bytes()
    }

    /// Block-end marker followed by junk, the bytes that may sit behind an event in a buffer.
    const LONG_TAIL: [u8; 15] = [
        0x80, 0xFF, 0x0F, 0, 0, 0, 0, 0, 0xFF, 0xDE, 0xAD, 0xBE, 0xEF, 0x13, 0x37,
    ];

    #[test]
    fn golden_pix3_v2_wire_vectors_and_trailing_garbage() {
        // The two blob metadata discriminators are wire facts the title writes.
        assert_eq!(META_BLOB, 2);
        assert_eq!(META_BLOB_V2, 6_345_127);

        let begin_ansi = golden_begin_ansi();
        let parsed = decode_payload(PixEventKind::BeginEvent, META_BLOB_V2, &begin_ansi).unwrap();
        assert_eq!(parsed.kind, PixEventKind::BeginEvent);
        assert_eq!(parsed.name, "Pass Sky #-7 2.5");
        assert_eq!(parsed.color, PixColor::Argb(0xFF11_2233));
        assert_eq!(parsed.timestamp, 0x0123_4567_89AB);

        // Bytes past the declared QWORD count must be ignored by both entry points.
        let mut extended = begin_ansi.clone();
        extended.extend_from_slice(&[0x80, 0xFF, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0xDE, 0xAD]);
        assert_eq!(decode_gpu_marker(OPCODE_BEGIN, &extended).unwrap(), parsed);
        assert_eq!(
            decode_payload(PixEventKind::BeginEvent, META_BLOB_V2, &extended).unwrap(),
            parsed
        );
        let mut long_tailed = begin_ansi.clone();
        long_tailed.extend_from_slice(&LONG_TAIL);
        assert_eq!(
            decode_payload(PixEventKind::BeginEvent, META_BLOB_V2, &long_tailed).unwrap(),
            parsed
        );
        assert_eq!(
            decode_gpu_marker(OPCODE_BEGIN, &long_tailed).unwrap(),
            parsed
        );

        let marker_utf16 = golden_marker_utf16();
        let m_v1 = decode_payload(PixEventKind::SetMarker, META_BLOB, &marker_utf16).unwrap();
        assert_eq!(m_v1.kind, PixEventKind::SetMarker);
        assert_eq!(m_v1.name, "Cue:Sun");
        assert_eq!(m_v1.color, PixColor::Indexed(3));
        assert_eq!(m_v1.timestamp, 0);
        assert_eq!(
            decode_payload(PixEventKind::SetMarker, META_UTF16, &marker_utf16).unwrap(),
            m_v1
        );

        let end_ev = decode_gpu_marker(OPCODE_END, &golden_end_ts42()).unwrap();
        assert_eq!(end_ev.kind, PixEventKind::EndEvent);
        assert!(end_ev.name.is_empty());
        assert_eq!(end_ev.timestamp, 0x42);
    }

    #[test]
    fn entrypoint_overrides_blob_kind_and_rejects_unknown_gpu_opcodes() {
        let end_blob = gpu_end_ts0();
        let metas = [META_BLOB, META_BLOB_V2, META_UTF16, 42, 999];

        // A SetMarker call carrying an END blob stays a marker; it must never close a scope.
        for meta in metas {
            let m = decode_payload(PixEventKind::SetMarker, meta, &end_blob).unwrap();
            assert_eq!(m.kind, PixEventKind::SetMarker, "meta={meta}");
        }
        let gpu_marker_end = decode_gpu_marker(OPCODE_MARKER, &golden_end_ts42()).unwrap();
        assert_eq!(gpu_marker_end.kind, PixEventKind::SetMarker);
        assert_eq!(gpu_marker_end.timestamp, 0x42);

        // A BeginEvent call carrying a MARKER blob still opens a scope, with the blob's text.
        let marker = golden_marker_utf16();
        for meta in metas {
            let opened = decode_payload(PixEventKind::BeginEvent, meta, &marker).unwrap();
            assert_eq!(opened.kind, PixEventKind::BeginEvent, "meta={meta}");
            assert_eq!(opened.name, "Cue:Sun", "meta={meta}");
            assert_eq!(opened.color, PixColor::Indexed(3), "meta={meta}");
        }
        let gpu_begin_marker = decode_gpu_marker(OPCODE_BEGIN, &marker).unwrap();
        assert_eq!(gpu_begin_marker.kind, PixEventKind::BeginEvent);
        assert_eq!(gpu_begin_marker.name, "Cue:Sun");

        // Opcodes outside END/BEGIN/MARKER are refused whatever the payload holds.
        let begin = golden_begin_ansi();
        let end42 = golden_end_ts42();
        let payloads: [&[u8]; 7] = [
            &begin,
            &marker,
            &end42,
            &end_blob,
            b"PlainLabel\0",
            b"Label\0",
            &[],
        ];
        for invalid_op in [3u8, 4, 5, 7, 0x7F, 0xFF] {
            for (i, payload) in payloads.iter().enumerate() {
                assert!(
                    decode_gpu_marker(invalid_op, payload).is_none(),
                    "op={invalid_op:#x} payload #{i}"
                );
            }
        }
    }

    #[test]
    fn plain_strings_keep_entry_kind_and_carry_no_colour() {
        let shadow: Vec<u8> = "ShadowPass\0"
            .encode_utf16()
            .flat_map(|unit| unit.to_le_bytes())
            .collect();
        let wide = decode_payload(PixEventKind::BeginEvent, META_UTF16, &shadow).unwrap();
        assert_eq!(wide.kind, PixEventKind::BeginEvent);
        assert_eq!(wide.name, "ShadowPass");
        assert_eq!(wide.color, PixColor::None);

        let narrow = decode_payload(
            PixEventKind::SetMarker,
            META_ANSI,
            b"GBufferResolve\0garbage",
        )
        .unwrap();
        assert_eq!(narrow.kind, PixEventKind::SetMarker);
        assert_eq!(narrow.name, "GBufferResolve");
    }

    #[test]
    fn pix3_blobs_carry_explicit_and_palette_colours() {
        // ANSI format with an explicit ARGB word and a non-zero timestamp.
        let mut argb = vec![0u64, 0xFF11_2233];
        append_ansi_str(&mut argb, "OpaquePass");
        argb[0] = pack_event_hdr(
            0x1234,
            OPCODE_BEGIN,
            argb.len() as u8,
            FLAG_ON_CONTEXT | FLAG_ANSI_FORMAT | FLAG_EXPLICIT_ARGB,
        );
        let got =
            decode_payload(PixEventKind::BeginEvent, META_BLOB, &words_to_bytes(&argb)).unwrap();
        assert_eq!(got.kind, PixEventKind::BeginEvent);
        assert_eq!(got.name, "OpaquePass");
        assert_eq!(got.color, PixColor::Argb(0xFF11_2233));
        assert_eq!(got.timestamp, 0x1234);

        // UTF-16 format with palette entry 5, sent once as V2 and once under metadata 0,
        // where the decoder has to recognise the blob by its shape.
        let mut palette = vec![0u64];
        append_wide_str(&mut palette, "LightingPass");
        palette[0] = pack_event_hdr(
            0,
            OPCODE_MARKER,
            palette.len() as u8,
            FLAG_ON_CONTEXT | (5 << 4),
        );
        let bytes = words_to_bytes(&palette);
        let v2 = decode_payload(PixEventKind::SetMarker, META_BLOB_V2, &bytes).unwrap();
        assert_eq!(v2.kind, PixEventKind::SetMarker);
        assert_eq!(v2.name, "LightingPass");
        assert_eq!(v2.color, PixColor::Indexed(5));
        let sniffed = decode_payload(PixEventKind::SetMarker, META_UTF16, &bytes).unwrap();
        assert_eq!(sniffed.name, "LightingPass");
        assert_eq!(sniffed.color, PixColor::Indexed(5));
    }

    #[test]
    fn format_string_stops_at_nul_even_with_junk_in_the_same_qword() {
        // The title's fast string copy writes whole QWORDs, so bytes after the NUL are junk.
        let ansi = vec![
            pack_event_hdr(0, OPCODE_MARKER, 2, FLAG_ANSI_FORMAT),
            u64::from_le_bytes(*b"Hi\0TRASH"),
        ];
        let got =
            decode_payload(PixEventKind::SetMarker, META_BLOB, &words_to_bytes(&ansi)).unwrap();
        assert_eq!(got.name, "Hi");

        let mut wide_word = [0u8; 8];
        for (slot, unit) in wide_word
            .chunks_exact_mut(2)
            .zip([u16::from(b'A'), 0, 0xBEEF, 0xCAFE])
        {
            slot.copy_from_slice(&unit.to_le_bytes());
        }
        let wide = vec![
            pack_event_hdr(0, OPCODE_BEGIN, 2, 0),
            u64::from_le_bytes(wide_word),
        ];
        let got =
            decode_payload(PixEventKind::BeginEvent, META_BLOB, &words_to_bytes(&wide)).unwrap();
        assert_eq!(got.name, "A");
    }

    #[test]
    fn gpu_end_from_encoder_and_blob_at_odd_address() {
        let end = words_to_bytes(&[pack_event_hdr(0, OPCODE_END, 1, 0)]);
        assert_eq!(
            decode_gpu_marker(OPCODE_END, &end).unwrap().kind,
            PixEventKind::EndEvent
        );

        // The blob starts one byte into the buffer, so it is not 8-byte aligned in memory.
        let mut words = vec![0u64];
        append_ansi_str(&mut words, "Unaligned");
        words[0] = pack_event_hdr(0, OPCODE_MARKER, words.len() as u8, FLAG_ANSI_FORMAT);
        let mut shifted = vec![0xAAu8];
        shifted.extend_from_slice(&words_to_bytes(&words));
        let got = decode_gpu_marker(OPCODE_MARKER, &shifted[1..]).unwrap();
        assert_eq!(got.name, "Unaligned");
    }

    #[test]
    fn formats_varargs_positional_alignment_and_plain_strings() {
        let wide: Vec<u8> = "GBuffer\0"
            .encode_utf16()
            .flat_map(|unit| unit.to_le_bytes())
            .collect();
        let plain_wide = decode_payload(PixEventKind::BeginEvent, META_UTF16, &wide).unwrap();
        assert_eq!(plain_wide.name, "GBuffer");
        assert_eq!(plain_wide.kind, PixEventKind::BeginEvent);
        assert_eq!(plain_wide.color, PixColor::None);
        let plain_ansi = decode_payload(PixEventKind::SetMarker, META_ANSI, b"Sky\0junk").unwrap();
        assert_eq!(plain_ansi.name, "Sky");
        assert_eq!(plain_ansi.kind, PixEventKind::SetMarker);

        let mut w = vec![0u64, 0xFFAA_BBCC];
        append_ansi_str(
            &mut w,
            "Draw %s %S %ls d=%d u=%u hex=%#06x ptr=%p f=%.2f c=%c %%",
        );
        w.push(pack_str_info(true, 8, 0));
        append_ansi_str(&mut w, "Mesh");
        w.push(pack_str_info(false, 8, 0));
        append_wide_str(&mut w, "LOD0");
        w.push(0);
        w.push((-42i64) as u64);
        w.push(99u64);
        w.push(0x2au64);
        w.push(0x0000_0001_4000_1000u64);
        w.push(3.5f64.to_bits());
        w.push(u64::from(b'Z'));
        w[0] = pack_event_hdr(
            0,
            OPCODE_BEGIN,
            w.len() as u8,
            FLAG_ON_CONTEXT | FLAG_ANSI_FORMAT | FLAG_EXPLICIT_ARGB,
        );
        let decoded_ev = decode_gpu_marker(OPCODE_BEGIN, &words_to_bytes(&w)).unwrap();
        assert_eq!(
            decoded_ev.name,
            "Draw Mesh LOD0 (null) d=-42 u=99 hex=0x002a ptr=0x0000000140001000 f=3.50 c=Z %"
        );

        // The same pass with `%i` (a 64-bit 17) and upper-case `%X` (0xDEADBEEF) in the mix.
        let mut x = vec![0u64, 0xFFAA_BBCC];
        append_ansi_str(
            &mut x,
            "Draw %s %S %ls d=%d i=%i u=%u hex=%#06x HEX=%X ptr=%p f=%.2f c=%c %%",
        );
        x.push(pack_str_info(true, 8, 0));
        append_ansi_str(&mut x, "Mesh");
        x.push(pack_str_info(false, 8, 0));
        append_wide_str(&mut x, "LOD0");
        x.extend([
            0,
            (-42i64) as u64,
            17,
            99,
            0x2a,
            0xDEAD_BEEF,
            0x0000_0001_4000_1000,
            3.5f64.to_bits(),
            u64::from(b'Z'),
        ]);
        x[0] = pack_event_hdr(
            0,
            OPCODE_BEGIN,
            x.len() as u8,
            FLAG_ON_CONTEXT | FLAG_ANSI_FORMAT | FLAG_EXPLICIT_ARGB,
        );
        let full = decode_gpu_marker(OPCODE_BEGIN, &words_to_bytes(&x)).unwrap();
        assert_eq!(full.kind, PixEventKind::BeginEvent);
        assert_eq!(
            full.name,
            "Draw Mesh LOD0 (null) d=-42 i=17 u=99 hex=0x002a HEX=DEADBEEF \
             ptr=0x0000000140001000 f=3.50 c=Z %"
        );

        let mut p = vec![0u64];
        append_wide_str(&mut p, "P %2$04d: %1$.4s (%3$lld)");
        p.push(pack_str_info(true, 16, 3));
        let mut blk = [0xEEu8; 16];
        blk[3..10].copy_from_slice(b"Shadows");
        blk[10] = 0;
        p.push(u64::from_le_bytes(blk[0..8].try_into().unwrap()));
        p.push(u64::from_le_bytes(blk[8..16].try_into().unwrap()));
        p.push(7);
        p.push(5_000_000_000);
        p[0] = pack_event_hdr(0, OPCODE_MARKER, p.len() as u8, FLAG_ON_CONTEXT);
        let pos_dec =
            decode_payload(PixEventKind::SetMarker, META_BLOB_V2, &words_to_bytes(&p)).unwrap();
        assert_eq!(pos_dec.name, "P 0007: Shad (5000000000)");
    }

    #[test]
    fn fuzz_and_adversarial_payloads_stay_bounded_and_never_panic() {
        assert!(decode_payload(PixEventKind::SetMarker, META_UTF16, &[]).is_none());
        let opened = decode_payload(PixEventKind::BeginEvent, META_UTF16, &[]).unwrap();
        assert_eq!(opened.kind, PixEventKind::BeginEvent);
        assert_eq!(
            decode_gpu_marker(OPCODE_END, &[]).unwrap().kind,
            PixEventKind::EndEvent
        );

        // Short all-ones buffers: every path must cope with fewer bytes than a header.
        for short in 0..16 {
            let ones = vec![0xFFu8; short];
            let _ = decode_payload(PixEventKind::SetMarker, META_BLOB, &ones);
            let _ = decode_payload(PixEventKind::BeginEvent, META_BLOB_V2, &ones);
            let _ = decode_payload(PixEventKind::SetMarker, META_UTF16, &ones);
            let _ = decode_payload(PixEventKind::SetMarker, META_ANSI, &ones);
            let _ = decode_gpu_marker(OPCODE_BEGIN, &ones);
        }

        let mut bad_fmt = vec![0u64];
        append_ansi_str(&mut bad_fmt, "%99999999d %n %s %d %q %");
        bad_fmt[0] = pack_event_hdr(0, OPCODE_MARKER, bad_fmt.len() as u8, FLAG_ANSI_FORMAT);
        let res = decode_payload(
            PixEventKind::SetMarker,
            META_BLOB,
            &words_to_bytes(&bad_fmt),
        )
        .unwrap();
        assert!(res.name.chars().count() <= OUTPUT_CHAR_LIMIT);
        assert!(res.name.contains("<missing>"));

        let marker = golden_marker_utf16();
        // Two independent xorshift streams, 2000 payloads each.
        for seed in [0x9E37_79B9_7F4A_7C15u64, 0xDEAD_BEEF_CAFE_BABE] {
            let mut word = seed;
            let mut next_word = || {
                word ^= word << 13;
                word ^= word >> 7;
                word ^= word << 17;
                word
            };
            for round in 0..2000 {
                let len = (next_word() % 160) as usize;
                let mut buf = Vec::with_capacity(len);
                while buf.len() < len {
                    buf.extend_from_slice(&next_word().to_le_bytes());
                }
                buf.truncate(len);
                for discriminator in [META_UTF16, META_ANSI, META_BLOB, META_BLOB_V2, 777, 999] {
                    if let Some(m) = decode_payload(PixEventKind::SetMarker, discriminator, &buf) {
                        assert_eq!(m.kind, PixEventKind::SetMarker);
                        assert!(m.name.chars().count() <= OUTPUT_CHAR_LIMIT);
                    }
                }
                for op in [OPCODE_END, OPCODE_BEGIN, OPCODE_MARKER] {
                    if let Some(m) = decode_gpu_marker(op, &buf) {
                        assert!(m.name.chars().count() <= OUTPUT_CHAR_LIMIT);
                    }
                }
                assert!(decode_gpu_marker(7, &buf).is_none());

                // Every 32nd payload rides behind a valid blob; the blob must still decode.
                if round % 32 == 0 {
                    let mut valid_then_noise = marker.clone();
                    valid_then_noise.extend_from_slice(&buf);
                    let decoded =
                        decode_payload(PixEventKind::SetMarker, META_BLOB_V2, &valid_then_noise)
                            .unwrap();
                    assert_eq!(decoded.kind, PixEventKind::SetMarker);
                    assert_eq!(decoded.name, "Cue:Sun");
                    assert_eq!(decoded.color, PixColor::Indexed(3));
                }
            }
        }
    }
}
