//! Read the title's plain shader containers without loading the executable.
//!
//! Scan only the two known sources. SGD5 records carry deflated DXBC, and
//! the executable also embeds raw DXBC followed by unrelated title data.
//! No archive extraction, cache lookup, or on-disk intermediate is needed.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use memchr::memmem;

use crate::sgd5;

enum Source {
    Archive,
    Executable,
}

// One block of lookahead covers a whole record starting at the last
// byte of the current block. Keep the NUL, kind and length before it.
const BLOCK: usize = 2 << 20;
const PREFIX: usize = 6;

/// Counts before deduplication. Incidental strings and markers without
/// a record header are not containers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    pub packed: usize,
    pub raw: usize,
    /// Framed records that failed inflation or container validation.
    pub rejected: usize,
}

/// Visit exact DXBC slices from the directory containing the title.
/// A missing executable leaves only the archive's subset. Other read
/// errors and errors from the callback (including cancellation) propagate.
/// The caller matches full digests against its recipes and checks coverage.
/// Counts alone cannot establish that any particular shader was found.
pub fn visit(
    install: &Path,
    mut on_container: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<Report> {
    let mut report = Report::default();
    let archive = File::open(install.join("shaders.rpf"))?;
    scan(archive, Source::Archive, &mut report, &mut on_container)?;
    match File::open(install.join("game_scarlett_master.exe")) {
        Ok(file) => scan(file, Source::Executable, &mut report, &mut on_container)?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    Ok(report)
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn scan(
    mut file: File,
    source: Source,
    report: &mut Report,
    emit: &mut impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let (magic, limit): (&[u8], u64) = match source {
        Source::Archive => (b"9FPR", 1 << 30),
        Source::Executable => (b"MZ", 256 << 20),
    };
    let info = file.metadata()?;
    if !info.is_file() || info.len() > limit {
        return Err(invalid("invalid shader source type or length"));
    }
    let mut remaining = info.len() as usize;
    let mut window = vec![0; remaining.min(2 * BLOCK + PREFIX)];
    let (mut prefix, mut retained) = (0, 0);
    let mut seen_sgd5 = false;
    // Charge both compressed input and declared output before inflating.
    // The minimum charge also bounds the number of tiny records attempted.
    let mut budget = 1usize << 30;
    loop {
        let end = prefix + remaining.min(BLOCK);
        let len = prefix + remaining.min(2 * BLOCK);
        file.read_exact(&mut window[retained..len])?;
        let data = &window[..len];
        if prefix == 0 && !data.starts_with(magic) {
            return Err(invalid("unexpected shader source header"));
        }

        let sgd_start = if seen_sgd5 {
            Some(0)
        } else {
            memmem::find(data, sgd5::MAGIC)
        };
        if let Some(start) = sgd_start.filter(|&start| start < end) {
            seen_sgd5 = true;
            for record in sgd5::records(data).take_while(|r| r.offset < end) {
                if record.offset < start.max(prefix) {
                    continue;
                }
                // records() has already checked the duplicated length and
                // the bounds of these fields and the deflate stream.
                let at = record.offset;
                let packed = word(data, at + 4).expect("SGD5 length");
                let unpacked = word(data, at + 8).expect("SGD5 output size");
                if packed > BLOCK || !(32..=BLOCK).contains(&unpacked) {
                    report.rejected += 1;
                    continue;
                }
                charge(&mut budget, packed + unpacked)?;
                let Some(bytes) = record.unpack() else {
                    report.rejected += 1;
                    continue;
                };
                if container(&bytes).is_none_or(|dxbc| dxbc.len() != bytes.len()) {
                    report.rejected += 1;
                    continue;
                }
                emit(&bytes)?;
                report.packed += 1;
            }
        }

        if matches!(source, Source::Executable) {
            // Include any magic that straddles the block boundary.
            let search = &data[prefix..len.min(end + 3)];
            for pos in memmem::find_iter(search, b"DXBC") {
                let rest = &data[prefix + pos..];
                // Ignore incidental string literals in code.
                if word(rest, 20) != Some(1) {
                    continue;
                }
                let bytes = container(rest);
                charge(&mut budget, bytes.map_or(0, <[u8]>::len))?;
                if let Some(bytes) = bytes {
                    emit(bytes)?;
                    report.raw += 1;
                } else {
                    report.rejected += 1;
                }
            }
        }

        if remaining <= BLOCK {
            return Ok(());
        }
        window.copy_within(end - PREFIX..len, 0);
        retained = len - end + PREFIX;
        prefix = PREFIX;
        remaining -= BLOCK;
    }
}

fn charge(budget: &mut usize, bytes: usize) -> io::Result<()> {
    *budget = budget
        .checked_sub(bytes.max(4096))
        .ok_or_else(|| invalid("shader source exceeds scan budget"))?;
    Ok(())
}

fn word(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize)
}

/// The title's DXBC v1 layout has a contiguous, ordered part table and
/// exactly one DXIL program. Bound every read by the declared container
/// extent, even when the following bytes would make a truncated part fit.
/// The program payload is opaque here. Translation belongs to the caller.
fn container(bytes: &[u8]) -> Option<&[u8]> {
    if !bytes.starts_with(b"DXBC") || word(bytes, 20)? != 1 {
        return None;
    }
    let size = word(bytes, 24)?;
    if !(32..=BLOCK).contains(&size) {
        return None;
    }
    let raw = bytes.get(..size)?;
    let count = word(raw, 28)?;
    if !(1..=256).contains(&count) {
        return None;
    }
    let mut next = 32 + count * 4;
    let mut program = false;
    for i in 0..count {
        let offset = word(raw, 32 + 4 * i)?;
        if offset != next {
            return None;
        }
        let length = word(raw, offset + 4)?;
        next = (offset + 8).checked_add(length)?;
        let part = raw.get(offset + 8..next)?;
        if &raw[offset..offset + 4] == b"DXIL" {
            if program || part.get(8..12)? != b"DXIL" || word(part, 4)?.checked_mul(4)? != length {
                return None;
            }
            let start = 8usize.checked_add(word(part, 16)?)?;
            let len = word(part, 20)?;
            if start < 24 || len == 0 || start.checked_add(len)? > part.len() {
                return None;
            }
            program = true;
        }
    }
    (program && next == size).then_some(raw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Install(PathBuf);

    impl Install {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("prepare-sources-{}-{id}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn archive(&self, bytes: &[u8]) {
            fs::write(self.0.join("shaders.rpf"), bytes).unwrap();
        }

        fn exe(&self, bytes: &[u8]) {
            fs::write(self.0.join("game_scarlett_master.exe"), bytes).unwrap();
        }
    }

    impl Drop for Install {
        fn drop(&mut self) {
            for name in ["shaders.rpf", "game_scarlett_master.exe"] {
                let _ = fs::remove_file(self.0.join(name));
            }
            fs::remove_dir(&self.0).unwrap();
        }
    }

    fn set(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    // Synthetic framing, including a four-byte opaque program.
    fn dxbc() -> Vec<u8> {
        let mut data = vec![0; 72];
        data[..4].copy_from_slice(b"DXBC");
        data[36..40].copy_from_slice(b"DXIL");
        data[52..56].copy_from_slice(b"DXIL");
        for (at, n) in [
            (20, 1),
            (24, 72),
            (28, 1),
            (32, 36),
            (40, 28),
            (48, 7),
            (60, 16),
            (64, 4),
        ] {
            set(&mut data, at, n);
        }
        data
    }

    // One final, uncompressed DEFLATE block.
    fn packed(data: &[u8]) -> Vec<u8> {
        let len = u16::try_from(data.len()).unwrap();
        let size = u32::from(len) + 17;
        let mut bytes = vec![0, 0x32];
        for value in [size, 0x000d_dce7, size, u32::from(len)] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.push(1);
        bytes.extend(len.to_le_bytes());
        bytes.extend((!len).to_le_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn crosses_windows_without_duplicates_or_trailing_bytes() {
        let dir = Install::new();
        let one = dxbc();
        let mut two = dxbc();
        two[4] = 2;
        let mut archive = b"9FPRSGD5".to_vec();
        archive.resize(BLOCK - PREFIX, 0);
        archive.extend(packed(&one));
        dir.archive(&archive);
        let mut exe = b"MZ".to_vec();
        exe.resize(2 * BLOCK - 1, 0);
        exe.extend(&two);
        exe.extend(b"ignored");
        dir.exe(&exe);
        let mut found = Vec::new();
        let report = visit(&dir.0, |bytes| {
            found.push(bytes.to_vec());
            Ok(())
        })
        .unwrap();
        assert_eq!(found, [one, two]);
        assert_eq!((report.packed, report.raw, report.rejected), (1, 1, 0));
    }

    #[test]
    fn rejects_truncation_overflows_and_bad_part_or_program_extents() {
        let good = dxbc();
        for end in 0..good.len() {
            assert_eq!(container(&good[..end]), None);
        }
        for (offset, value) in [
            (0, 0),
            (20, 2),
            (24, 71),
            (24, u32::MAX),
            (28, 0),
            (28, 257),
            (32, 32),
            (32, u32::MAX),
            (36, 0),
            (40, 29),
            (40, u32::MAX),
            (48, 8),
            (52, 0),
            (60, 0),
            (60, u32::MAX),
            (64, 0),
            (64, 5),
        ] {
            let mut bad = good.clone();
            set(&mut bad, offset, value);
            bad.extend([0; 64]);
            assert!(container(&bad).is_none(), "offset {offset} value {value}");
        }
    }

    #[test]
    fn corrupt_records_do_not_hide_later_valid_sources() {
        let dir = Install::new();
        let good = dxbc();
        let mut archive = b"9FPRSGD5".to_vec();
        let mut broken = packed(&good);
        broken[18] = 7; // reserved deflate block type
        archive.extend(&broken);
        set(&mut broken, 14, BLOCK as u32 + 1);
        archive.extend(&broken);
        archive.extend(packed(&[0; 80]));
        archive.extend(packed(&good));
        dir.archive(&archive);
        let mut raw = good.clone();
        set(&mut raw, 32, u32::MAX);
        let mut exe = b"MZ".to_vec();
        exe.extend(raw);
        exe.extend(&good);
        dir.exe(&exe);
        let report = visit(&dir.0, |bytes| {
            assert_eq!(bytes, good);
            Ok(())
        })
        .unwrap();
        assert_eq!((report.packed, report.raw, report.rejected), (1, 1, 4));
    }

    #[test]
    fn missing_and_invalid_sources_and_exhausted_budget_fail_closed() {
        let dir = Install::new();
        let check = || visit(&dir.0, |_| panic!("unexpected container"));
        assert_eq!(check().unwrap_err().kind(), io::ErrorKind::NotFound);
        dir.archive(b"bad");
        assert_eq!(check().unwrap_err().kind(), io::ErrorKind::InvalidData);
        let mut data = b"9FPR".to_vec();
        data.extend(packed(&dxbc())); // no SGD5 section
        dir.archive(&data);
        assert_eq!(check().unwrap(), Report::default());
        dir.exe(b"wrong");
        assert_eq!(check().unwrap_err().kind(), io::ErrorKind::InvalidData);
        let mut budget = 4096;
        charge(&mut budget, 1).unwrap();
        assert!(charge(&mut budget, 1).is_err());
    }

    #[test]
    fn archive_only_can_be_partial_and_cancellation_is_immediate() {
        let dir = Install::new();
        let mut bytes = b"9FPRSGD5".to_vec();
        bytes.extend(packed(&dxbc()));
        bytes.extend(packed(&dxbc()));
        dir.archive(&bytes);
        assert_eq!(visit(&dir.0, |_| Ok(())).unwrap().packed, 2);
        let mut calls = 0;
        let err = visit(&dir.0, |_| {
            calls += 1;
            Err(io::ErrorKind::Interrupted.into())
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    }
}
