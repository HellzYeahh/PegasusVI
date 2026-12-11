//! The layout both binary files share: an 8-byte tag, then frames, each a
//! u32 length (little endian) and that many bytes. A file is only appended
//! to, at the end of its last whole frame: a frame a kill cut short is
//! written over by the next append.

use std::{
    collections::HashSet,
    fs::{File, OpenOptions},
    io::{self, BufReader, BufWriter, Read as _, Seek as _, SeekFrom, Write},
    path::Path,
};

/// Buffer size for reading and writing the files: 64 KiB.
pub(super) const IO_BUFFER: usize = 64 << 10;

/// `None` for a file that is not there; any other error stays an error.
pub(super) fn unless_missing<T>(outcome: io::Result<T>) -> io::Result<Option<T>> {
    match outcome {
        Ok(found) => Ok(Some(found)),
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(failure) => Err(failure),
    }
}

/// The frames of `bytes` with the offset each ends at; `None` if the file
/// does not begin with `tag`. Ends at the first frame cut short.
pub(super) fn frames<'a>(
    file: &'a [u8],
    magic: &[u8; 8],
) -> Option<impl Iterator<Item = (&'a [u8], usize)> + 'a> {
    let mut rest = file.strip_prefix(magic.as_slice())?;
    let mut ends_at = magic.len();
    Some(std::iter::from_fn(move || {
        let length = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?) as usize;
        let frame = rest.get(4..4 + length)?;
        rest = &rest[4 + length..];
        ends_at += 4 + length;
        Some((frame, ends_at))
    }))
}

/// Opens the file at `path` for writing at `end`, cutting off whatever
/// lies past it (a torn frame); made if missing.
pub(super) fn open_at(path: &Path, end: u64) -> io::Result<File> {
    let mut target = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    target.set_len(end)?;
    target.seek(SeekFrom::Start(end)).map(|_| target)
}

pub(super) fn buffered<W: Write>(inner: W) -> BufWriter<W> {
    BufWriter::with_capacity(IO_BUFFER, inner)
}

/// Writes `frames` to `sink`, which stands at `end` of its file; the tag
/// first if the file is empty. Where the file ends then.
pub(super) fn put_frames<'a>(
    sink: &mut impl Write,
    end: u64,
    head: &[u8; 8],
    frames: impl Iterator<Item = &'a [u8]>,
) -> io::Result<u64> {
    let mut at = end;
    if at == 0 {
        sink.write_all(head)?;
        at = head.len() as u64;
    }
    for frame in frames {
        let Ok(length) = u32::try_from(frame.len()) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a list frame is longer than a u32 can say",
            ));
        };
        sink.write_all(&length.to_le_bytes())?;
        sink.write_all(frame)?;
        at += 4 + u64::from(length);
    }
    Ok(at)
}

/// Appends `frames` to the file at `path` at `end`, and syncs it; where
/// it ends then. After an error nothing buffered is written: the next
/// append starts again from `end`.
pub(super) fn append<'a>(
    path: &Path,
    end: u64,
    magic: &[u8; 8],
    frames: impl Iterator<Item = &'a [u8]>,
) -> io::Result<u64> {
    let mut out = buffered(open_at(path, end)?);
    let flushed = put_frames(&mut out, end, magic, frames).and_then(|at| out.flush().map(|()| at));
    let (target, _unwritten) = out.into_parts();
    flushed.and_then(|at| target.sync_data().map(|()| at))
}

/// The short name of a container: the first 16 hex digits of its BLAKE3.
pub(super) fn short_name(full: &blake3::Hash) -> String {
    full.to_hex()[..16].to_owned()
}

/// The short names of the containers in the file at `path` and where its
/// last whole frame ends, read in a stream (the file can be large): no
/// names for a missing file or another tag. Errors other than a missing
/// file are returned.
pub(super) fn index_containers(path: &Path, tag: &[u8; 8]) -> io::Result<(HashSet<String>, u64)> {
    let mut names = HashSet::new();
    let Some(opened) = unless_missing(File::open(path))? else {
        return Ok((names, 0));
    };
    let mut input = BufReader::with_capacity(IO_BUFFER, opened);
    let mut head = [0u8; 8];
    if !fill(&mut input, &mut head)? || head != *tag {
        return Ok((names, 0));
    }
    let mut end = tag.len() as u64;
    let mut length = [0u8; 4];
    while fill(&mut input, &mut length)? {
        let length = u64::from(u32::from_le_bytes(length));
        let mut running = blake3::Hasher::new();
        if io::copy(&mut (&mut input).take(length), &mut running)? < length {
            break;
        }
        names.insert(short_name(&running.finalize()));
        end += 4 + length;
    }
    Ok((names, end))
}

/// Fills `into` from `input`: false if the input ends first.
fn fill(input: &mut impl io::Read, into: &mut [u8]) -> io::Result<bool> {
    input
        .read_exact(into)
        .map(|()| true)
        .or_else(|failure| match failure.kind() {
            io::ErrorKind::UnexpectedEof => Ok(false),
            _ => Err(failure),
        })
}

/// A file as it was read: `None` if it was missing, else its length and
/// the BLAKE3 of its bytes. Telling a change by content rather than by
/// times also catches a rewrite of the same length within one tick of a
/// coarse file clock.
pub(super) type Snapshot = Option<(u64, blake3::Hash)>;

/// The bytes of the file at `path` and their snapshot, from one open: no
/// bytes for a missing file; any other error returned.
pub(super) fn read_with_snapshot(path: &Path) -> io::Result<(Vec<u8>, Snapshot)> {
    let Some(mut source) = unless_missing(File::open(path))? else {
        return Ok((Vec::new(), None));
    };
    let expected = source
        .metadata()
        .map_or(0, |meta| usize::try_from(meta.len()).unwrap_or(0));
    let mut bytes = Vec::with_capacity(expected);
    source.read_to_end(&mut bytes)?;
    let snapshot = Some((bytes.len() as u64, blake3::hash(&bytes)));
    Ok((bytes, snapshot))
}

/// Whether the file at `path` still is what `snapshot` saw, and its last
/// whole frame ends at its end (`end`): grown, cut, missing, torn or
/// unreadable files fail, those whose length tells before any hashing.
pub(super) fn unchanged(path: &Path, snapshot: Snapshot, end: u64) -> bool {
    let Some((length, digest)) = snapshot else {
        return end == 0
            && File::open(path).is_err_and(|failure| failure.kind() == io::ErrorKind::NotFound);
    };
    if length != end {
        return false;
    }
    let sized = |candidate: &File| candidate.metadata().is_ok_and(|meta| meta.len() == length);
    let Some(source) = File::open(path).ok().filter(sized) else {
        return false;
    };
    // One byte past the length is read, so a file grown meanwhile shows.
    let mut running = blake3::Hasher::new();
    let input = BufReader::with_capacity(IO_BUFFER, source);
    match io::copy(&mut input.take(length + 1), &mut running) {
        Ok(copied) => copied == length && running.finalize() == digest,
        Err(_) => false,
    }
}
