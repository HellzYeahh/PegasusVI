//! Reading the list back at the start: each record's shaders found in the
//! store, its graphics state replayed, its key worked out, and the
//! pipeline handed to `make` to build before the title asks for it.
//!
//! The list holds some 80,000 records but only about 1,600 distinct
//! graphics states, and many records name the same container. So records
//! are visited one at a time straight from the file's bytes, each distinct
//! state is replayed and described once ([`States`]), and each container
//! is hashed once and made into a shader once ([`Containers`]).

use std::collections::{HashMap, HashSet};
use std::io::{self, Write as _};
use std::path::Path;
use std::sync::Arc;

use super::super::Shader;
use super::super::host::TitleGraphics;
use super::super::make::{self, Pending};
use super::frames;
use super::record::{self, Body};
use super::saving::{Known, Seen};
use super::{PSO_LIST_FILE, PSO_LIST_MAGIC, SHADER_STORE_FILE, SHADER_STORE_MAGIC};

/// Visits each record of a list file's `bytes` in file order, ending at
/// the first one that does not read; where the last record visited ends
/// (0 for a file without the list's tag).
pub(super) fn each_record<'a>(bytes: &'a [u8], mut visit: impl FnMut(Body<'a>)) -> u64 {
    let Some(all) = frames::frames(bytes, PSO_LIST_MAGIC) else {
        return 0;
    };
    let mut end = PSO_LIST_MAGIC.len();
    for (frame, frame_end) in all {
        let Some(body) = Body::read(frame) else { break };
        end = frame_end;
        visit(body);
    }
    end as u64
}

/// The keys of the records in a list file's `bytes` and where the last
/// whole one ends: what a save needs to know of the list.
pub(super) fn key_list(bytes: &[u8]) -> Known {
    let mut states = States::default();
    let mut names = HashSet::new();
    let end = each_record(bytes, |body| {
        names.insert(key_of(&body, states.described(&body)));
    });
    Known { keys: names, end }
}

/// The first 8 bytes of a BLAKE3 digest as a big-endian number: the value
/// of the 16 hex digits that name a shader.
pub(super) fn short_value(full: &blake3::Hash) -> u64 {
    let mut leading = [0u8; 8];
    leading.copy_from_slice(&full.as_bytes()[..8]);
    u64::from_be_bytes(leading)
}

/// The stored containers, by short value, borrowed from the store's bytes.
/// A container becomes a shader the first time a record names it, under
/// that record's stage, and is shared from then on.
pub(super) struct Containers<'a> {
    pub(super) by_short: HashMap<u64, Stored<'a>>,
}

pub(super) struct Stored<'a> {
    full: blake3::Hash,
    pub(super) bytes: &'a [u8],
    made: Option<Arc<Shader>>,
}

impl<'a> Containers<'a> {
    /// The containers in a store file's `bytes`, and where its last whole
    /// one ends.
    pub(super) fn load(bytes: &'a [u8]) -> (Containers<'a>, u64) {
        let mut by_short = HashMap::new();
        let Some(all) = frames::frames(bytes, SHADER_STORE_MAGIC) else {
            return (Containers { by_short }, 0);
        };
        let mut end = SHADER_STORE_MAGIC.len();
        for (container, frame_end) in all {
            let full = blake3::hash(container);
            by_short.insert(
                short_value(&full),
                Stored {
                    full,
                    bytes: container,
                    made: None,
                },
            );
            end = frame_end;
        }
        (Containers { by_short }, end as u64)
    }

    /// The short names of the containers, as a save's index has them.
    pub(super) fn names(&self) -> HashSet<String> {
        self.by_short
            .values()
            .map(|stored| frames::short_name(&stored.full))
            .collect()
    }

    /// The shader of the container `short`, made under `stage` if no record
    /// asked for it before; `None` if the store lacks it.
    pub(super) fn shader(&mut self, stage: &'static str, short: u64) -> Option<Arc<Shader>> {
        let stored = self.by_short.get_mut(&short)?;
        let shader = stored
            .made
            .get_or_insert_with(|| super::super::shader_hashed(stage, stored.bytes, stored.full));
        Some(Arc::clone(shader))
    }
}

/// Graphics states replayed from stored subobjects, one per distinct run
/// of bytes, each with its description; dropped once the list is read, so
/// the descriptions do not outlive the start.
#[derive(Default)]
pub(super) struct States<'a> {
    pub(super) by_bytes: HashMap<&'a [u8], (Arc<TitleGraphics>, String)>,
}

impl<'a> States<'a> {
    /// The state of `body`'s stream and its description; `None` and an
    /// empty description for a creation that was no stream.
    pub(super) fn of(&mut self, body: &Body<'a>) -> (Option<Arc<TitleGraphics>>, &str) {
        let Some(stream) = body.stream() else {
            return (None, "");
        };
        let (state, text) = self.by_bytes.entry(stream).or_insert_with(|| {
            let state = record::replay_state(stream);
            let text = state.describe();
            (Arc::new(state), text)
        });
        (Some(Arc::clone(state)), text.as_str())
    }

    pub(super) fn described(&mut self, body: &Body<'a>) -> &str {
        self.of(body).1
    }
}

/// A short value as the 16 lowercase hex digits a shader's name has,
/// without a heap allocation.
pub(super) fn spell(short: u64) -> [u8; 16] {
    let mut digits = [0u8; 16];
    write!(&mut digits[..], "{short:016x}").expect("16 digits fit");
    digits
}

/// The key `make` gives the pipeline `body` describes (`make::key_of`),
/// with its state already described as `described`.
pub(super) fn key_of(body: &Body<'_>, described: &str) -> String {
    const ON_STACK: usize = 8;
    let shaders = body.stage_refs();
    let mut stack = [("", [0u8; 16]); ON_STACK];
    let spelled: Vec<(&'static str, [u8; 16])>;
    let names: &[(&'static str, [u8; 16])] = if shaders.len() <= ON_STACK {
        let count = shaders.len();
        for (slot, (stage, short)) in stack.iter_mut().zip(shaders) {
            *slot = (stage, spell(short));
        }
        &stack[..count]
    } else {
        spelled = shaders
            .map(|(stage, short)| (stage, spell(short)))
            .collect();
        &spelled
    };
    let texts = names
        .iter()
        .map(|(stage, digits)| (*stage, std::str::from_utf8(digits).expect("hex digits")));
    make::described_key(texts, described)
}

/// What [`read_catalog`] read of the files: the first save's index of the
/// list and the store, keyed as [`super::saving::Index::read`] keys them,
/// snapshots for that save to check them by, and how many records named a
/// container the store lacks.
pub(crate) struct ListedCatalog {
    pub(super) list: Known,
    pub(super) store: Known,
    pub(super) seen: Seen,
    pub(crate) missing_shader: u64,
}

/// Reads the store and the list in `dir` and hands each record whose
/// shaders are all stored to `hand` as a `Pending`; every record is keyed
/// for the first save. Errors other than a missing file are returned.
pub(crate) fn read_catalog(
    dir: &Path,
    mut hand: impl FnMut(Pending) -> Arc<Pending>,
) -> io::Result<ListedCatalog> {
    let (store_bytes, store_seen) = frames::read_with_snapshot(&dir.join(SHADER_STORE_FILE))?;
    let (mut containers, store_end) = Containers::load(&store_bytes);
    let (list_bytes, list_seen) = frames::read_with_snapshot(&dir.join(PSO_LIST_FILE))?;
    let mut states = States::default();
    let mut names = HashSet::new();
    let mut unstored = 0u64;
    let list_end = each_record(&list_bytes, |body| {
        let found: Option<Vec<Arc<Shader>>> = body
            .stage_refs()
            .map(|(stage, short)| containers.shader(stage, short))
            .collect();
        let (state, described) = states.of(&body);
        let Some(shaders) = found else {
            names.insert(key_of(&body, described));
            unstored += 1;
            return;
        };
        // A container made into a shader under another stage keeps that
        // stage, so the pipeline's key is not this record's: the record's
        // own key is the one the list holds.
        let stages_kept = shaders
            .iter()
            .zip(body.stage_refs())
            .all(|(shader, (stage, _))| shader.stage == stage);
        let pending = hand(Pending::from_description(shaders, state, described));
        names.insert(if stages_kept {
            pending.run_key().to_owned()
        } else {
            key_of(&body, described)
        });
    });
    Ok(ListedCatalog {
        list: Known {
            keys: names,
            end: list_end,
        },
        store: Known {
            keys: containers.names(),
            end: store_end,
        },
        seen: Seen {
            list: list_seen,
            store: store_seen,
        },
        missing_shader: unstored,
    })
}

/// The container whose short name is `short` in the store's `bytes`, the
/// first if more than one has it.
pub(super) fn find_container(bytes: &[u8], short: &str) -> Option<Vec<u8>> {
    let mut all = frames::frames(bytes, SHADER_STORE_MAGIC)?;
    all.find(|(container, _)| frames::short_name(&blake3::hash(container)) == short)
        .map(|(container, _)| container.to_vec())
}
