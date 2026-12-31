//! The two text files: one pipeline key per line. The quad file names the
//! pipelines a draw asked a quad mask variant of; the drawn file the
//! graphics pipelines a draw used.

use std::{
    collections::HashSet,
    fs,
    io::{self, Read as _, Seek as _, SeekFrom, Write as _},
    path::Path,
};

use super::frames::unless_missing;

/// How many hex digits a key `make::key_of` gives has.
const KEY_DIGITS: usize = 32;

/// The keys in the file `name` of `dir`, lines trimmed and blank ones
/// skipped: none for a missing file; any other error returned (one that
/// is not UTF-8 too).
pub(super) fn read_keys(dir: &Path, name: &str) -> io::Result<HashSet<String>> {
    let text = unless_missing(fs::read_to_string(dir.join(name)))?.unwrap_or_default();
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(String::from)
        .collect())
}

/// The keys in a drawn file's `bytes`, and how far its whole lines go. A
/// last line without its newline that is a few hex digits is what a cut
/// write left of a key: dropped. A whole key without its newline, or text
/// of another kind, is kept.
pub(super) fn drawn_keys(bytes: &[u8]) -> (HashSet<String>, usize) {
    let last_line = bytes
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |newline| newline + 1);
    let tail = &bytes[last_line..];
    let cut_key = (1..KEY_DIGITS).contains(&tail.len()) && tail.iter().all(u8::is_ascii_hexdigit);
    let kept = if cut_key { last_line } else { bytes.len() };
    let lines = bytes[..kept]
        .split(|byte| *byte == b'\n')
        .flat_map(std::str::from_utf8);
    let found = lines
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(String::from)
        .collect();
    (found, kept)
}

/// `keys` as text, a line each.
fn as_lines<'a>(keys: impl IntoIterator<Item = &'a String>) -> String {
    keys.into_iter().fold(String::new(), |mut text, key| {
        text.push_str(key);
        text.push('\n');
        text
    })
}

/// Appends `keys` to the quad file at `path`, a line each; first a newline
/// if a failed write left the file's last key without one.
pub(super) fn append_quads(path: &Path, keys: &[String]) -> io::Result<()> {
    let mut quads = fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)?;
    let mut text = String::new();
    if quads.metadata()?.len() > 0 {
        let mut last = 0u8;
        quads.seek(SeekFrom::End(-1))?;
        quads.read_exact(std::slice::from_mut(&mut last))?;
        if last != b'\n' {
            text.push('\n');
        }
    }
    text += &as_lines(keys);
    quads.write_all(text.as_bytes())
}

/// The drawn file as the saves know it: its keys and the length they
/// reach. Empty until the run's first save of drawn keys reads the file.
#[derive(Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct DrawnLog {
    pub(super) keys: HashSet<String>,
    pub(super) end: u64,
}

impl DrawnLog {
    /// Appends the keys of `batch` the file lacks, a line each. The file is
    /// read again whenever its length is not the one known (the first save,
    /// or a write that failed): then a cut key at its end is trimmed off, or
    /// a newline added after a whole last line that has none. `batch` is
    /// left holding what was to be written.
    pub(super) fn append(&mut self, path: &Path, batch: &mut Vec<String>) -> io::Result<()> {
        let mut log = fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)?;
        if log.metadata()?.len() != self.end {
            let on_disk = fs::read(path)?;
            let (found_keys, kept) = drawn_keys(&on_disk);
            let mut known_end = kept as u64;
            if kept < on_disk.len() {
                // An append handle cannot cut its file: another handle does,
                // unless the file changed while it was read.
                let trim = fs::OpenOptions::new().write(true).open(path)?;
                if trim.metadata()?.len() != on_disk.len() as u64 {
                    return Err(io::Error::other(
                        "the drawn list changed while its cut key was being trimmed",
                    ));
                }
                trim.set_len(known_end)?;
            } else if on_disk.last().is_some_and(|&b| b != b'\n') {
                log.write_all(b"\n")?;
                known_end += 1;
            }
            *self = DrawnLog {
                keys: found_keys,
                end: known_end,
            };
        }
        batch.retain(|key| !self.keys.contains(key));
        let text = as_lines(batch.iter());
        log.write_all(text.as_bytes())?;
        self.end += text.len() as u64;
        Ok(())
    }
}

/// Maximum raw lines kept in `used.log` before compacting to unique MRU entries.
const USED_LOG_COMPACT_LINES: usize = 256_000;
/// Maximum unique keys retained when `used.log` compacts.
const USED_LOG_KEEP_UNIQUE: usize = 65_536;

/// Parses an append-only `used.log` byte buffer into unique pipeline keys ordered
/// **most-recently-drawn first** (the last occurrence of a key in the file wins, and
/// any truncated trailing hex fragment is ignored safely).
pub(super) fn parse_used_mru(bytes: &[u8]) -> Vec<String> {
    let last_line = bytes
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |newline| newline + 1);
    let tail = &bytes[last_line..];
    let cut_key = (1..KEY_DIGITS).contains(&tail.len()) && tail.iter().all(u8::is_ascii_hexdigit);
    let kept = if cut_key { last_line } else { bytes.len() };
    let mut seen = HashSet::new();
    let mut mru = Vec::new();
    for line in bytes[..kept].rsplit(|&b| b == b'\n') {
        let Ok(text) = std::str::from_utf8(line) else {
            continue;
        };
        let key = text.trim();
        if !key.is_empty() && seen.insert(key) {
            mru.push(key.to_owned());
        }
    }
    mru
}

/// Reads `used.log` from `dir` in most-recently-drawn-first order (empty if absent).
pub(super) fn read_used_mru(dir: &Path, name: &str) -> Vec<String> {
    let Ok(bytes) = fs::read(dir.join(name)) else {
        return Vec::new();
    };
    parse_used_mru(&bytes)
}

/// Appends chronologically drawn `keys` to `path` (`used.log`) so the tail always holds
/// the most-recently-drawn keys; compacts atomically if the file exceeds `USED_LOG_COMPACT_LINES`.
pub(super) fn append_used(path: &Path, keys: &[String]) -> io::Result<()> {
    if keys.is_empty() {
        return Ok(());
    }
    let existing = unless_missing(fs::read(path))?.unwrap_or_default();
    let existing_lines = existing.iter().filter(|&&b| b == b'\n').count();
    if existing_lines + keys.len() > USED_LOG_COMPACT_LINES {
        let mut combined = existing;
        if combined.last().is_some_and(|&b| b != b'\n') {
            combined.push(b'\n');
        }
        combined.extend_from_slice(as_lines(keys).as_bytes());
        let mut mru = parse_used_mru(&combined);
        mru.truncate(USED_LOG_KEEP_UNIQUE);
        mru.reverse(); // oldest -> newest on disk so tail stays most-recent.
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&tmp, as_lines(&mru).as_bytes())?;
        return fs::rename(&tmp, path).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        });
    }
    let mut file = fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    let mut text = String::new();
    if existing.last().is_some_and(|&b| b != b'\n') {
        text.push('\n');
    }
    text.push_str(&as_lines(keys));
    file.write_all(text.as_bytes())
}

#[cfg(test)]
mod used_log_tests {
    use super::*;

    #[test]
    fn parse_used_mru_orders_most_recently_drawn_first_and_ignores_cut_tail() {
        let raw = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n\
                    bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n\
                    cccccccccccccccccccccccccccccccc\n\
                    aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n\
                    deadbeef";
        assert_eq!(
            parse_used_mru(raw),
            vec![
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "cccccccccccccccccccccccccccccccc",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ]
        );
    }
}
