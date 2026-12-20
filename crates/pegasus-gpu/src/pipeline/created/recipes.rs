//! Optional offline input for a first install. Nothing here opens a device,
//! updates the live learned list, or supplies code to the translator. A
//! recipe needs exact containers from the local install to become a Pending.
//!
//! V1 carries a build ID, a sorted stage/full-container-ID dictionary,
//! canonical graphics streams, and sorted pipeline tuples with a quad bit.
//! No file paths, timestamps, original order, blob keys or shader payloads.
//! A content checksum detects damage. It does not authenticate the producer.

mod codec;
mod source;
mod state;

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, Read, Write},
    path::Path,
    sync::Arc,
};

use super::super::{
    Shader,
    host::TitleGraphics,
    make::{self, Pending},
    shader_hashed,
};
use super::record::{self, STAGES};

/// Supported title build (pegasus_game::KNOWN_BUILDS). The caller must
/// verify the installed executable. Legacy lists have no executable stamp.
pub const BUILD_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const MAX_SHADERS: usize = 65_536;
const MAX_STATES: usize = 8_192;
const MAX_RECORDS: usize = 262_144;
const MAX_FILE: u64 = 32 << 20;
const NONE: u32 = u32::MAX;

type Digest = [u8; 32];
type LocalShaders = HashMap<Digest, Vec<u8>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub records: usize,
    pub shaders: usize,
    pub states: usize,
    pub quads: usize,
}

/// Mutually exclusive counts of base pipelines. The caller builds the
/// requested variants of successfully submitted bases via quad_keys().
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Replay {
    pub submitted: usize,
    pub missing_shader: usize,
    pub mismatched_shader: usize,
}

#[derive(Clone, Copy)]
struct Id {
    stage: u8,
    digest: Digest,
}

impl Id {
    fn name(self) -> &'static str {
        STAGES[self.stage as usize]
    }

    fn short(self) -> u64 {
        u64::from_be_bytes(self.digest[..8].try_into().expect("eight bytes"))
    }
}

struct Graphics {
    stream: Vec<u8>,
    state: Arc<TitleGraphics>,
    text: String,
}

impl Graphics {
    /// V1 cannot carry a quad request keyed by an adapter's stand-in.
    /// Keep this list in sync with resource::layout::STAND_INS.
    fn adapter_sensitive(&self) -> bool {
        self.state
            .targets
            .RTFormats
            .iter()
            .any(|f| matches!(f.0, 86 | 115 | 67))
    }

    fn new(stream: Vec<u8>) -> Self {
        let state = Arc::new(state::offline(&stream));
        let text = state.describe();
        Self {
            stream,
            state,
            text,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Recipe {
    primary: u32,
    pixel: u32,
    state: u32,
}

impl Recipe {
    fn valid(self, shaders: &[Id], states: usize) -> bool {
        let primary = shaders.get(self.primary as usize).map(|id| id.stage);
        match primary {
            Some(5) => self.pixel == NONE && self.state == NONE,
            Some(0 | 7) => {
                (self.state as usize) < states
                    && (self.pixel == NONE
                        || shaders
                            .get(self.pixel as usize)
                            .is_some_and(|id| id.stage == 1))
            }
            _ => false,
        }
    }

    fn stages(self) -> impl Iterator<Item = usize> {
        [self.primary, self.pixel]
            .into_iter()
            .filter(|&i| i != NONE)
            .map(|i| i as usize)
    }
}

pub struct Catalog {
    shaders: Vec<Id>,
    states: Vec<Graphics>,
    records: Vec<(Recipe, bool)>,
    quads: HashSet<String>,
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn bounded(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() > limit {
        return Err(invalid("unexpected catalog file type or size"));
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != meta.len() {
        return Err(invalid("catalog file changed size while reading"));
    }
    Ok(bytes)
}

/// Export from an authorized local created pair for the supported build.
/// Refuse to overwrite any file, including an input. A short write leaves
/// an invalid file that cannot pass the reader's length and checksum checks.
pub fn export(dir: &Path, destination: &Path) -> io::Result<Stats> {
    let (catalog, _) = source::load(dir, false)?;
    let bytes = codec::encode(&catalog);
    let mut file = File::create_new(destination)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(catalog.stats())
}

impl Catalog {
    /// Strictly read an existing local pair. Shader bytes stay in the
    /// returned local map, separate from all serializable recipe state.
    pub fn from_created(dir: &Path) -> io::Result<(Self, LocalShaders)> {
        source::load(dir, true)
    }

    pub fn read(path: &Path) -> io::Result<Self> {
        codec::decode(&bounded(path, MAX_FILE)?)
    }

    pub fn stats(&self) -> Stats {
        Stats {
            records: self.records.len(),
            shaders: self.shaders.len(),
            states: self.states.len(),
            quads: self.quads.len(),
        }
    }

    pub fn shaders(&self) -> impl Iterator<Item = (&'static str, Digest)> + '_ {
        self.shaders.iter().map(|id| (id.name(), id.digest))
    }

    /// Only base keys verified against the canonical records.
    pub fn quad_keys(&self) -> &HashSet<String> {
        &self.quads
    }

    fn graphics(&self, recipe: Recipe) -> (Option<Arc<TitleGraphics>>, &str) {
        self.states
            .get(recipe.state as usize)
            .map_or((None, ""), |g| (Some(Arc::clone(&g.state)), &g.text))
    }

    fn quad_key(&self, recipe: Recipe) -> Option<String> {
        let graphics = self.states.get(recipe.state as usize)?;
        if graphics.adapter_sensitive() {
            return None;
        }
        let ids: Vec<_> = recipe
            .stages()
            .map(|index| {
                let id = self.shaders[index];
                (id.name(), super::startup::spell(id.short()))
            })
            .collect();
        Some(make::described_key(
            ids.iter()
                .map(|(name, hex)| (*name, std::str::from_utf8(hex).expect("hex"))),
            &graphics.text,
        ))
    }

    /// Follow the same graphics-state and Pending path as created::read_catalog.
    /// Hash and check the stage before interning. Missing or wrong inputs can
    /// never produce a partial pipeline. Shader IDs in the file are full width
    /// even though the runtime's existing pipeline keys use short names.
    pub(crate) fn replay<B: AsRef<[u8]>>(
        &self,
        mut resolve: impl FnMut(&Digest) -> Option<B>,
        mut hand: impl FnMut(Pending),
    ) -> Replay {
        enum Failure {
            Missing,
            Mismatch,
        }
        let shaders: Vec<Result<Arc<Shader>, Failure>> = self
            .shaders
            .iter()
            .map(|id| {
                let container = resolve(&id.digest).ok_or(Failure::Missing)?;
                let bytes = container.as_ref();
                let full = blake3::hash(bytes);
                if *full.as_bytes() != id.digest || source::stage(bytes) != Some(id.stage) {
                    return Err(Failure::Mismatch);
                }
                let shader = shader_hashed(id.name(), bytes, full);
                if shader.stage != id.name() {
                    return Err(Failure::Mismatch);
                }
                Ok(shader)
            })
            .collect();

        // Only an explicitly initialized host may select adapter-specific
        // substitutes. A CPU check must neither create a device nor cache
        // the answers to feature queries for a later real build.
        let mut adjusted = HashMap::new();
        if crate::host::host_if_made().is_some() {
            for (index, g) in self.states.iter().enumerate() {
                if g.adapter_sensitive() {
                    let state = Arc::new(record::replay_state(&g.stream));
                    let text = state.describe();
                    adjusted.insert(index as u32, (state, text));
                }
            }
        }

        let mut report = Replay::default();
        for &(recipe, _) in &self.records {
            let found: Result<Vec<_>, _> = recipe
                .stages()
                .map(|index| shaders[index].as_ref().map(Arc::clone))
                .collect();
            match found {
                Err(Failure::Missing) => report.missing_shader += 1,
                Err(Failure::Mismatch) => report.mismatched_shader += 1,
                Ok(stages) => {
                    let (state, text) = match adjusted.get(&recipe.state) {
                        Some((state, text)) => (Some(Arc::clone(state)), text.as_str()),
                        None => self.graphics(recipe),
                    };
                    hand(Pending::from_description(stages, state, text));
                    report.submitted += 1;
                }
            }
        }
        report
    }
}

#[cfg(test)]
mod tests;
