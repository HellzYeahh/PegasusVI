//! The list of every pipeline the title created, kept on disk so that the
//! next start can build each host pipeline before the title asks for it
//! (`make::listed`).
//!
//! Why: the title creates its whole set of pipelines while it loads, the
//! same set every run. About 60,000 come in its first seconds, before its
//! menu (54,474 vertex and pixel, 2,682 compute, 2,829 with a mesh stage);
//! about 23,500 more after start is pressed, some 23 s before the world's
//! first frame (21,984 with a mesh stage: the world's materials); a few
//! dozen during play. Its own pipelines are precompiled, so it creates every
//! permutation and never says which ones a place will draw with. Compiling
//! the second batch from scratch takes minutes (3.5 on 32 threads) where the
//! title allows 23 s; from this list they are compiled while the menu shows.
//!
//! What is kept: a record per creation ([`record`]): its shaders by stage
//! and container hash, and the stream subobjects the graphics state reads
//! (`TitleGraphics::read`) as the title passed them, an input layout
//! written out instead of its pointers. A record is replayed through the
//! same reading as the title's call, so the list survives changes to that
//! reading and to the shader translator. A subobject type the reading
//! starts to take is missing from older records: runs after such a change
//! list those creations again, and the files should then be deleted.
//!
//! Four files beside the pipelines' blobs:
//! - [`PSO_LIST_FILE`]: [`PSO_LIST_MAGIC`], then each record as a frame ([`frames`]);
//! - [`SHADER_STORE_FILE`]: [`SHADER_STORE_MAGIC`], then the containers records name;
//! - [`QUAD_LIST_FILE`]: keys of pipelines a draw asked a quad mask variant of,
//!   which the title only reveals at the draw ([`note_quad`]);
//! - [`DRAWN_LIST_FILE`]: keys of graphics pipelines a draw used ([`note_drawn`]).
//!
//! A creation is told apart across runs by its pipeline's key
//! (`make::key_of`; the title's own bytes differ in their padding). The
//! creating thread only puts its record aside ([`note`]); the files are
//! read and appended to by whoever saves ([`save`]: the blobs' writer, and
//! the end), and only with what they lack. A run's first save learns what
//! the files hold, from what the listed thread read ([`seed`]) or by
//! reading them itself. Reading a file stops at the first frame that does
//! not read (one a kill cut short); the next append writes over it.

mod frames;
mod lines;
pub mod recipes;
mod record;
mod saving;
mod startup;

use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

use super::Shader;

pub(crate) use record::PsoRecord;
pub(crate) use saving::Saved;
pub(crate) use startup::{ListedCatalog, read_catalog};

/// Pipeline keys, as the text files hold them.
pub(crate) type KeySet = HashSet<String>;

// The four files' names and the binary files' tags: a start reads what an
// earlier one wrote, so these stay as they are.
const PSO_LIST_FILE: &str = "created-pipelines.bin";
const PSO_LIST_MAGIC: &[u8; 8] = b"VICPSOS1";
const SHADER_STORE_FILE: &str = "created-shaders.bin";
const SHADER_STORE_MAGIC: &[u8; 8] = b"VICPSHD1";
const QUAD_LIST_FILE: &str = "quad-pipelines.txt";
const DRAWN_LIST_FILE: &str = "drawn-pipelines.txt";
const USED_LOG_FILE: &str = "used.log";

/// What this run put aside; made by the first note.
static QUEUE: Mutex<Option<saving::Queue>> = Mutex::new(None);
/// Chronologically ordered graphics pipeline keys drawn in this session for `used.log`.
static USED_QUEUE: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// What the files hold, as this run's saves know it; held over a save.
static INDEX: Mutex<Option<saving::Index>> = Mutex::new(None);

/// Runs `put` on the queue, unless there is no cache folder to save to.
fn queue_up(put: impl FnOnce(&mut saving::Queue)) {
    let Some(_) = super::blobs::cache_root() else {
        return;
    };
    let mut queue = QUEUE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    put(queue.get_or_insert_with(saving::Queue::default));
}

/// Initializes `shader_replace`'s process-wide override catalog cleanly in unit tests before
/// `make::created` can spawn background pipeline worker threads (which assert that `load_overrides`
/// ran). Temporarily scopes `PEGASUS_SHADER_REPLACE=off` when unset so subsequent tests observe an
/// unmodified environment and zero background worker panics occur under `--test-threads=1`.
#[cfg(test)]
fn ensure_test_shader_catalog() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let had_env = std::env::var_os("PEGASUS_SHADER_REPLACE").is_some();
        if !had_env {
            // SAFETY: Test-only one-time init serialized before background worker spawn.
            unsafe { std::env::set_var("PEGASUS_SHADER_REPLACE", "off") };
        }
        let _ = crate::shader_replace::load_overrides();
        if !had_env {
            // SAFETY: Restores env immediately so unrelated tests see clean process state.
            unsafe { std::env::remove_var("PEGASUS_SHADER_REPLACE") };
        }
    });
}

/// The title created a pipeline: put its record aside for the next save,
/// with its shaders' containers, unless the run saw `pipeline` before.
pub(crate) fn note(pipeline: &str, taken: &PsoRecord, stages: &[Arc<Shader>]) {
    #[cfg(test)]
    ensure_test_shader_catalog();
    queue_up(|queue| queue.note(pipeline, taken, stages));
}

/// A draw asked for the quad mask variant of `pipeline`.
pub(crate) fn note_quad(pipeline: &str) {
    queue_up(|queue| queue.note_quad(pipeline));
}

/// A draw used the graphics pipeline `pipeline` (`make::ready` says so
/// once per pipeline and run).
pub(crate) fn note_drawn(pipeline: &str) {
    queue_up(|queue| queue.note_drawn(pipeline));
    if super::blobs::cache_root().is_some() {
        USED_QUEUE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(pipeline.to_owned());
    }
}

/// Whether anything is put aside for a save.
pub(crate) fn catalogs_pending() -> bool {
    let main_pending = QUEUE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .is_some_and(saving::Queue::has_queued);
    main_pending
        || !USED_QUEUE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
}

/// Appends what was put aside and the files lack, containers before the
/// records that name them. How many records it wrote and how many the
/// list holds then; `None` without a cache folder or with nothing put
/// aside. What a failed write left out is put aside again.
pub(crate) fn save() -> Option<Saved> {
    let folder = super::blobs::cache_root()?;
    let used_batch = {
        let mut guard = USED_QUEUE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *guard)
    };
    if !used_batch.is_empty()
        && let Err(err) = lines::append_used(&folder.join(USED_LOG_FILE), &used_batch)
    {
        tracing::warn!(reason = %err, "failed appending used.log MRU draw order");
        let mut guard = USED_QUEUE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let tail = std::mem::take(&mut *guard);
        *guard = used_batch;
        guard.extend(tail);
    }
    let mut index = INDEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    saving::save_queue(folder, &mut index, &QUEUE, saving::append_containers)
}

/// Gives the first save what the listed thread read of the files
/// (`make::listed`), so the blobs' writer need not read and key them again.
/// Only into an empty index, and never waiting for one being read; nothing
/// without a cache folder or if the quad file does not read. The first save
/// checks the files are still what was read ([`saving::Index::holds`]).
pub(crate) fn seed(listing: ListedCatalog) -> bool {
    super::blobs::cache_root().is_some_and(|folder| saving::seed_slot(&INDEX, folder, listing))
}

/// The container named `short` (the first 16 hex digits of its BLAKE3)
/// among those earlier runs stored. Reads the whole store: for the few
/// programs looked up by name (`crate::fullrt`'s twins).
pub(crate) fn listed_container(short: &str) -> Option<Vec<u8>> {
    let folder = super::blobs::cache_root()?;
    let bytes = saving::read_or_none(&folder.join(SHADER_STORE_FILE)).ok()?;
    startup::find_container(&bytes, short)
}

/// Keys of the pipelines a draw of an earlier run asked a quad mask
/// variant of.
pub(crate) fn quads() -> KeySet {
    super::blobs::cache_root()
        .and_then(|folder| lines::read_keys(folder, QUAD_LIST_FILE).ok())
        .unwrap_or_default()
}

/// Keys of the graphics pipelines draws of earlier runs used.
pub(crate) fn drawn() -> KeySet {
    let Some(folder) = super::blobs::cache_root() else {
        return KeySet::new();
    };
    let on_disk = std::fs::read(folder.join(DRAWN_LIST_FILE)).unwrap_or_default();
    lines::drawn_keys(&on_disk).0
}

/// Keys of graphics pipelines ordered most-recently-drawn first (`used.log`).
pub(crate) fn used_mru() -> Vec<String> {
    let Some(folder) = super::blobs::cache_root() else {
        return Vec::new();
    };
    lines::read_used_mru(folder, USED_LOG_FILE)
}

#[cfg(test)]
mod creation_tests;
#[cfg(test)]
mod failed_save_tests;
#[cfg(test)]
mod list_tests;
#[cfg(test)]
mod pinned_tests;
#[cfg(test)]
mod seed_tests;
