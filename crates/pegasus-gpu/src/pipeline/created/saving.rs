//! What waits to be written ([`Queue`]), what the files are known to hold
//! ([`Index`]), and the save that brings the two together.
//!
//! Locks: the creating and drawing threads take the queue's lock only to
//! put something aside. A save holds the index's lock over all its writes
//! (one save at a time) and takes the queue's lock twice, briefly, never
//! over I/O: to take the batch, and to give back what failed to write.

use std::{
    io,
    path::Path,
    sync::{Arc, Mutex, MutexGuard, TryLockError},
};

use super::super::Shader;
use super::KeySet;
use super::frames::{self, Snapshot};
use super::lines::{self, DrawnLog};
use super::record::PsoRecord;
use super::startup::{self, ListedCatalog};
use super::{PSO_LIST_FILE, PSO_LIST_MAGIC, QUAD_LIST_FILE, SHADER_STORE_FILE, SHADER_STORE_MAGIC};

/// Things of one kind put aside this run, each under a name, once.
pub(super) struct Waiting<T> {
    /// Every name offered this run, written or not.
    named: KeySet,
    /// What is not handed to a save yet, in the order offered.
    pub(super) items: Vec<T>,
}

impl<T> Default for Waiting<T> {
    fn default() -> Self {
        Waiting {
            named: KeySet::new(),
            items: Vec::new(),
        }
    }
}

impl<T> Waiting<T> {
    /// Queues `make()` under `name` unless the name was offered before;
    /// whether it was queued.
    fn offer(&mut self, name: &str, make: impl FnOnce() -> T) -> bool {
        if self.named.contains(name) {
            return false;
        }
        self.named.insert(name.to_owned());
        self.items.push(make());
        true
    }

    #[cfg(test)]
    pub(super) fn with_queued(names: &[&str], queued: Vec<T>) -> Self {
        Waiting {
            named: names.iter().map(|name| (*name).to_owned()).collect(),
            items: queued,
        }
    }
}

/// A stored record body under its pipeline's key.
pub(super) type Keyed = (String, Vec<u8>);

/// What this run put aside for the files.
#[derive(Default)]
pub(super) struct Queue {
    /// Creations by key.
    pub(super) records: Waiting<Keyed>,
    /// The containers of their shaders, by short name.
    pub(super) containers: Waiting<Arc<Shader>>,
    /// Keys of pipelines a draw asked a quad mask variant of.
    pub(super) quads: Waiting<String>,
    /// Keys of graphics pipelines a draw used.
    pub(super) drawn: Waiting<String>,
}

impl Queue {
    /// A creation the run has not seen, with the containers of its shaders
    /// the run has not seen either; nothing for a key seen before.
    pub(super) fn note(&mut self, key: &str, record: &PsoRecord, shaders: &[Arc<Shader>]) {
        if !self
            .records
            .offer(key, || (key.to_owned(), record.encode()))
        {
            return;
        }
        shaders.iter().for_each(|shader| {
            self.containers.offer(&shader.hash, || Arc::clone(shader));
        });
    }

    pub(super) fn note_quad(&mut self, key: &str) {
        self.quads.offer(key, || key.to_owned());
    }

    pub(super) fn note_drawn(&mut self, key: &str) {
        self.drawn.offer(key, || key.to_owned());
    }

    pub(super) fn has_queued(&self) -> bool {
        !(self.records.items.is_empty()
            && self.containers.items.is_empty()
            && self.quads.items.is_empty()
            && self.drawn.items.is_empty())
    }

    fn take(&mut self) -> Outgoing {
        Outgoing {
            records: std::mem::take(&mut self.records.items),
            containers: std::mem::take(&mut self.containers.items),
            quads: std::mem::take(&mut self.quads.items),
            drawn: std::mem::take(&mut self.drawn.items),
        }
    }

    /// Queues again what a save could not write, after what was put aside
    /// meanwhile.
    fn give_back(&mut self, batch: Outgoing) {
        self.records.items.extend(batch.records);
        self.containers.items.extend(batch.containers);
        self.quads.items.extend(batch.quads);
        self.drawn.items.extend(batch.drawn);
    }
}

/// What one save writes. Each part is emptied once it is on disk, so after
/// an error what is left is what goes back to the queue.
struct Outgoing {
    records: Vec<Keyed>,
    containers: Vec<Arc<Shader>>,
    quads: Vec<String>,
    drawn: Vec<String>,
}

/// What a save gives: how many records it wrote and how many the list
/// holds then.
pub(crate) type Saved = io::Result<(usize, usize)>;

/// What a binary file is known to hold: the names in it (keys of records,
/// short names of containers) and where its last whole frame ends.
#[derive(Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct Known {
    pub(super) keys: KeySet,
    pub(super) end: u64,
}

/// The two binary files as a seed read them.
#[derive(Clone, Copy, Default)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct Seen {
    pub(super) list: Snapshot,
    pub(super) store: Snapshot,
}

/// The files as this run's saves know them.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct Index {
    pub(super) list: Known,
    pub(super) store: Known,
    pub(super) quads: KeySet,
    pub(super) drawn: DrawnLog,
    /// Set for an index made from what the listed thread read at the start
    /// ([`Index::from_listed`]) until the first save has checked that the
    /// files are still what it read ([`Index::holds`]).
    pub(super) unchecked: Option<Seen>,
}

impl Index {
    /// Reads the files in `dir`: the list's records keyed, the store's
    /// containers named, the quad keys (an unreadable quad file counts as
    /// empty). The drawn file is left to the first save that writes to it.
    pub(super) fn read(dir: &Path) -> io::Result<Index> {
        let list = startup::key_list(&read_or_none(&dir.join(PSO_LIST_FILE))?);
        let (names, end) =
            frames::index_containers(&dir.join(SHADER_STORE_FILE), SHADER_STORE_MAGIC)?;
        Ok(Index {
            list,
            store: Known { keys: names, end },
            quads: lines::read_keys(dir, QUAD_LIST_FILE).unwrap_or_default(),
            drawn: DrawnLog::default(),
            unchecked: None,
        })
    }

    /// The index [`Index::read`] would make, from what the listed thread
    /// read of the files at the start; only the quad file is read here, and
    /// a quad file that does not read is an error, so that the first save
    /// reads everything itself.
    ///
    /// The ends are the files' at the start. A save writes at those ends,
    /// so the first save checks the files are still what was read (another
    /// instance sharing the cache folder may have appended, or a file been
    /// replaced) and reads them anew if not. Two instances writing the same
    /// folder after that can still lose each other's appends.
    fn from_listed(dir: &Path, read: ListedCatalog) -> io::Result<Index> {
        let ListedCatalog {
            list,
            store,
            seen: first_seen,
            missing_shader: _,
        } = read;
        Ok(Index {
            list,
            store,
            quads: lines::read_keys(dir, QUAD_LIST_FILE)?,
            drawn: DrawnLog::default(),
            unchecked: Some(first_seen),
        })
    }

    /// Whether the binary files still hold exactly what the seed read, each
    /// ending at its last whole frame; true once checked or if not seeded.
    pub(super) fn holds(&self, dir: &Path) -> bool {
        self.unchecked.is_none_or(|seen| {
            frames::unchanged(&dir.join(PSO_LIST_FILE), seen.list, self.list.end)
                && frames::unchanged(&dir.join(SHADER_STORE_FILE), seen.store, self.store.end)
        })
    }

    /// Writes `batch`, leaving in it what did not get written; how many
    /// records it wrote. Containers go first, so that the list never names
    /// one the store lacks; then the records, the quad keys, the drawn keys.
    fn write(
        &mut self,
        dir: &Path,
        out: &mut Outgoing,
        write_store: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
    ) -> io::Result<usize> {
        out.containers
            .retain(|shader| !self.store.keys.contains(&shader.hash));
        out.records.retain(|(key, _)| !self.list.keys.contains(key));
        out.quads.retain(|key| !self.quads.contains(key));
        if !out.containers.is_empty() {
            self.store.end = write_store(
                &dir.join(SHADER_STORE_FILE),
                self.store.end,
                &out.containers,
            )?;
            self.store
                .keys
                .extend(out.containers.drain(..).map(|shader| shader.hash.clone()));
        }
        if !out.records.is_empty() {
            let bodies = out.records.iter().map(|(_, body)| body.as_slice());
            self.list.end = frames::append(
                &dir.join(PSO_LIST_FILE),
                self.list.end,
                PSO_LIST_MAGIC,
                bodies,
            )?;
        }
        let written = out.records.len();
        self.list
            .keys
            .extend(out.records.drain(..).map(|(key, _)| key));
        if !out.quads.is_empty() {
            lines::append_quads(&dir.join(QUAD_LIST_FILE), &out.quads)?;
            self.quads.extend(out.quads.drain(..));
        }
        if out.drawn.iter().any(|key| !self.drawn.keys.contains(key)) {
            self.drawn
                .append(&dir.join(super::DRAWN_LIST_FILE), &mut out.drawn)?;
            self.drawn.keys.extend(out.drawn.drain(..));
        }
        out.drawn.clear();
        Ok(written)
    }
}

/// The bytes of the file at `path`: empty if it is missing; other errors
/// returned.
pub(super) fn read_or_none(path: &Path) -> io::Result<Vec<u8>> {
    Ok(frames::unless_missing(std::fs::read(path))?.unwrap_or_default())
}

/// Appends containers to the store at `path` at `end`; where it ends then.
pub(super) fn append_containers(path: &Path, end: u64, shaders: &[Arc<Shader>]) -> io::Result<u64> {
    frames::append(
        path,
        end,
        SHADER_STORE_MAGIC,
        shaders.iter().map(|shader| shader.console_code.as_slice()),
    )
}

/// Writes what `queue` holds into `dir`, through `index` (read from the
/// files when empty, or when a seed no longer matches them); containers
/// through `write_store`. `None` if nothing waits; else how many records
/// were written and how many the list holds then, or the error, with what
/// was not written queued again.
pub(super) fn save_queue(
    dir: &Path,
    index: &mut Option<Index>,
    queue: &Mutex<Option<Queue>>,
    write_store: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
) -> Option<Saved> {
    let mut batch = {
        let mut guard = queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let waiting = guard.as_mut()?;
        if !waiting.has_queued() {
            return None;
        }
        waiting.take()
    };
    if index.as_ref().is_some_and(|known| !known.holds(dir)) {
        *index = None;
    }
    let outcome = match index {
        Some(known) => {
            known.unchecked = None;
            Ok(known)
        }
        None => Index::read(dir).map(|read| index.insert(read)),
    };
    let outcome = outcome.and_then(|known| {
        let written = known.write(dir, &mut batch, write_store)?;
        Ok((written, known.list.keys.len()))
    });
    if outcome.is_err() {
        if let Some(waiting) = queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_mut()
        {
            waiting.give_back(batch);
        }
    }
    Some(outcome)
}

/// Makes `slot`'s index from what the listed thread read, if it holds
/// none: not over one a save made (that one is newer), and not while a
/// save holds the lock (that save reads the files itself). False if not
/// seeded, also when the quad file does not read.
pub(super) fn seed_slot(slot: &Mutex<Option<Index>>, dir: &Path, read: ListedCatalog) -> bool {
    match slot.try_lock() {
        Ok(held) => seed_empty(held, dir, read),
        Err(TryLockError::Poisoned(poisoned)) => seed_empty(poisoned.into_inner(), dir, read),
        Err(TryLockError::WouldBlock) => false,
    }
}

fn seed_empty(mut held: MutexGuard<'_, Option<Index>>, dir: &Path, read: ListedCatalog) -> bool {
    if held.is_some() {
        return false;
    }
    Index::from_listed(dir, read)
        .map(|index| *held = Some(index))
        .is_ok()
}
