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
