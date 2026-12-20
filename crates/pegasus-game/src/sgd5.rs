//! `SGD5` shader container scanner and raw-DEFLATE record extractor.
//!
//! Engine shader bundles store individual shader containers inside framed
//! records marked by `0x000D_DCE7`:
//!
//! ```text
//! [u8 name_len_incl_nul] [ascii_graphic_name] [0x00] [u8 kind]
//! [u32 frame_len] [u32 0x000DDCE7] [u32 frame_len] [u32 unpacked_len]
//! [raw deflate payload: frame_len - 12 bytes]
//! ```

use memchr::memmem;

/// Four-byte file signature marking an `SGD5` shader package.
pub const MAGIC: &[u8; 4] = b"SGD5";

/// Little-endian record sync marker inside `SGD5` streams.
const RECORD_SYNC_BYTES: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();

/// Minimum valid `frame_len`: 4-byte sync + 4-byte length echo + 4-byte unpacked size.
const HEADER_TAIL_BYTES: usize = 12;

/// Upper bound on a single decompressed shader container (64 MiB).
const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Initial output allocation floor when incrementally inflating a record.
const INITIAL_INFLATE_FLOOR: usize = 4096;

/// One validated `SGD5` shader container entry located inside a byte buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Record<'a> {
    /// Engine shader family tag byte preceding the frame length.
    pub kind: u8,
    /// Byte offset of the `0x000D_DCE7` sync marker within the input buffer.
    pub offset: usize,
    /// Optional length-prefixed ASCII name immediately preceding the record kind.
    pub name: Option<&'a str>,
    compressed: &'a [u8],
    expected_len: usize,
}

impl Record<'_> {
    /// Decompresses the raw DEFLATE payload into a freshly allocated container buffer.
    ///
    /// Returns `None` if the stream is corrupt, stalls, or finishes with a byte
    /// count different from the header's declared unpacked length.
    pub fn unpack(&self) -> Option<Vec<u8>> {
        inflate_raw_exact(self.compressed, self.expected_len)
    }
}

/// Returns `true` if `file` contains an `SGD5` signature anywhere in its bytes.
pub fn is_sgd5(file: &[u8]) -> bool {
    memmem::find(file, MAGIC).is_some()
}

/// Iterates over every structurally valid `SGD5` record in `file`, in file order.
pub fn records(file: &[u8]) -> impl Iterator<Item = Record<'_>> {
    memmem::find_iter(file, &RECORD_SYNC_BYTES)
        .filter_map(|sync_pos| decode_record_at(file, sync_pos))
}

fn read_u32_le(buf: &[u8], pos: usize) -> Option<usize> {
    let slice = buf.get(pos..pos.checked_add(4)?)?;
    let bytes: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(bytes) as usize)
}

fn decode_record_at(buf: &[u8], sync_pos: usize) -> Option<Record<'_>> {
    let len_before = read_u32_le(buf, sync_pos.checked_sub(4)?)?;
    let len_after = read_u32_le(buf, sync_pos.checked_add(4)?)?;
    let expected_len = read_u32_le(buf, sync_pos.checked_add(8)?)?;

    if len_before != len_after
        || len_before < HEADER_TAIL_BYTES
        || expected_len > MAX_DECOMPRESSED_BYTES
    {
        return None;
    }

    let payload_start = sync_pos.checked_add(HEADER_TAIL_BYTES)?;
    let payload_end = sync_pos.checked_add(len_before)?;
    let compressed = buf.get(payload_start..payload_end)?;

    let nul_pos = sync_pos.checked_sub(6)?;
    let kind = *buf.get(sync_pos.checked_sub(5)?)?;
    let name = if buf[nul_pos] == 0 {
        extract_length_prefixed_name(buf, nul_pos)
    } else {
        None
    };

    Some(Record {
        offset: sync_pos,
        name,
        kind,
        compressed,
        expected_len,
    })
}

/// Recovers a length-prefixed ASCII graphic string ending at `nul_pos`.
///
/// The prefix byte stores `name.len() + 1` (including the trailing NUL). For names
/// of 32+ characters the length byte itself falls in the printable ASCII range, so
/// we scan the candidate window `[run_start.saturating_sub(1)..nul_pos]`.
fn extract_length_prefixed_name(buf: &[u8], nul_pos: usize) -> Option<&str> {
    let run_start = buf[..nul_pos]
        .iter()
        .rposition(|byte| !byte.is_ascii_graphic())
        .map_or(0, |idx| idx + 1);

    let search_lo = run_start.saturating_sub(1);
    for len_pos in search_lo..nul_pos {
        if usize::from(buf[len_pos]) == nul_pos - len_pos {
            return std::str::from_utf8(&buf[len_pos + 1..nul_pos]).ok();
        }
    }
    None
}

fn inflate_raw_exact(compressed: &[u8], expected_len: usize) -> Option<Vec<u8>> {
    let mut inflater = zlib_rs::Inflate::new(false, 15);
    let mut output = Vec::new();
    let mut src_cursor = 0usize;
    let mut dst_cursor = 0usize;

    loop {
        if dst_cursor == expected_len {
            let mut probe = [0u8; 1];
            let status = inflater
                .decompress(
                    &compressed[src_cursor..],
                    &mut probe,
                    zlib_rs::InflateFlush::NoFlush,
                )
                .ok()?;
            let exact_end = status == zlib_rs::Status::StreamEnd
                && (inflater.total_out() as usize) == expected_len;
            return exact_end.then_some(output);
        }

        if dst_cursor == output.len() {
            let next_cap = if output.is_empty() {
                let estimate = compressed
                    .len()
                    .saturating_mul(4)
                    .max(INITIAL_INFLATE_FLOOR);
                expected_len.min(estimate)
            } else {
                output.len().saturating_mul(2).min(expected_len)
            };
            output.resize(next_cap, 0);
        }

        let status = inflater
            .decompress(
                &compressed[src_cursor..],
                &mut output[dst_cursor..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let consumed = inflater.total_in() as usize;
        let produced = inflater.total_out() as usize;

        match status {
            zlib_rs::Status::StreamEnd => {
                output.truncate(produced);
                return (produced == expected_len).then_some(output);
            }
            zlib_rs::Status::Ok => {
                if consumed == src_cursor && produced == dst_cursor {
                    return None;
                }
                src_cursor = consumed;
                dst_cursor = produced;
            }
            zlib_rs::Status::BufError => return None,
        }
    }
}

// Unit coverage for SGD5 framing, name extraction, and raw DEFLATE inflation.
#[cfg(test)]
mod sgd5_tests {
    use super::*;

    /// Encodes a payload <= 65535 bytes as a valid RFC 1951 raw DEFLATE stored block.
    fn raw_deflate_stored(data: &[u8]) -> Vec<u8> {
        assert!(data.len() <= u16::MAX as usize);
        let len = data.len() as u16;
        let nlen = !len;
        let mut out = Vec::with_capacity(5 + data.len());
        out.push(0x01); // BFINAL=1, BTYPE=00 (uncompressed stored block)
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    fn append_record(buf: &mut Vec<u8>, name: Option<&str>, kind: u8, payload: &[u8]) {
        if let Some(label) = name {
            buf.push((label.len() + 1) as u8);
            buf.extend_from_slice(label.as_bytes());
            buf.push(0);
        } else {
            buf.push(0xFF); // non-NUL separator so name resolves to None
        }
        buf.push(kind);
        let compressed = raw_deflate_stored(payload);
        let frame_len = (HEADER_TAIL_BYTES + compressed.len()) as u32;
        buf.extend_from_slice(&frame_len.to_le_bytes());
        buf.extend_from_slice(&RECORD_SYNC_BYTES);
        buf.extend_from_slice(&frame_len.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&compressed);
    }

    #[test]
    fn scans_and_unpacks_short_long_and_anonymous_records() {
        let mut blob = b"prefix-SGD5-header".to_vec();
        let long_name = "PS_ExtremelyLongShaderEntryName_0123456789ABCDEF_Wrapped";
        assert!(long_name.len() > 32);

        append_record(&mut blob, Some("CS_Short"), 0x3c, b"compute-shader-bytes");
        append_record(
            &mut blob,
            Some(long_name),
            0x32,
            b"pixel-shader-payload-123",
        );
        append_record(&mut blob, None, 0x41, b"mesh-shader");

        assert!(is_sgd5(&blob));
        let found: Vec<_> = records(&blob).collect();
        assert_eq!(found.len(), 3);

        assert_eq!(found[0].name, Some("CS_Short"));
        assert_eq!(found[0].kind, 0x3c);
        assert_eq!(
            found[0].unpack().as_deref(),
            Some(b"compute-shader-bytes".as_slice())
        );

        assert_eq!(found[1].name, Some(long_name));
        assert_eq!(found[1].kind, 0x32);
        assert_eq!(
            found[1].unpack().as_deref(),
            Some(b"pixel-shader-payload-123".as_slice())
        );

        assert_eq!(found[2].name, None);
        assert_eq!(found[2].kind, 0x41);
        assert_eq!(
            found[2].unpack().as_deref(),
            Some(b"mesh-shader".as_slice())
        );
    }

    #[test]
    fn rejects_mismatched_lengths_and_corrupt_streams() {
        assert!(!is_sgd5(b"not an archive"));

        // Mismatched echoed frame length must be ignored by scanner.
        let mut bad_frame = vec![0u8; 8];
        bad_frame.extend_from_slice(&20u32.to_le_bytes());
        bad_frame.extend_from_slice(&RECORD_SYNC_BYTES);
        bad_frame.extend_from_slice(&24u32.to_le_bytes());
        bad_frame.extend_from_slice(&4u32.to_le_bytes());
        bad_frame.extend_from_slice(&[0u8; 16]);
        assert_eq!(records(&bad_frame).count(), 0);

        // Declared unpacked size larger than actual deflate output must fail unpack().
        let mut mismatch = Vec::new();
        mismatch.extend_from_slice(&[0u8; 6]);
        let compressed = raw_deflate_stored(b"abc");
        let frame_len = (HEADER_TAIL_BYTES + compressed.len()) as u32;
        mismatch.extend_from_slice(&frame_len.to_le_bytes());
        mismatch.extend_from_slice(&RECORD_SYNC_BYTES);
        mismatch.extend_from_slice(&frame_len.to_le_bytes());
        mismatch.extend_from_slice(&99u32.to_le_bytes());
        mismatch.extend_from_slice(&compressed);
        let rec = records(&mismatch).next().expect("frame header parses");
        assert!(rec.unpack().is_none());
    }
}
