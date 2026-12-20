//! V1 wire order, all integers little endian. Sorted tables and exact EOF
//! are part of the format, including zeroed padding in rebuilt streams.
//! A shader's full ID is its local source identity, independent of path,
//! archive order, and whether discovery found it packed or standalone.

use std::{collections::HashSet, io};

use super::super::record::Cursor;
use super::{
    BUILD_BLAKE3, Catalog, Graphics, Id, MAX_RECORDS, MAX_SHADERS, MAX_STATES, NONE, Recipe,
    invalid, state,
};

const MAGIC: &[u8; 8] = b"PGRECP01";

fn build() -> blake3::Hash {
    blake3::Hash::from_hex(BUILD_BLAKE3).expect("constant title build")
}

pub(super) fn encode(catalog: &Catalog) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend(MAGIC);
    bytes.extend(build().as_bytes());
    for count in [
        catalog.shaders.len(),
        catalog.states.len(),
        catalog.records.len(),
    ] {
        bytes.extend((count as u32).to_le_bytes());
    }
    for id in &catalog.shaders {
        bytes.push(id.stage);
        bytes.extend(id.digest);
    }
    for graphics in &catalog.states {
        bytes.extend((graphics.stream.len() as u32).to_le_bytes());
        bytes.extend(&graphics.stream);
    }
    for (recipe, quad) in &catalog.records {
        bytes.extend(recipe.primary.to_le_bytes());
        bytes.extend(recipe.pixel.to_le_bytes());
        bytes.extend(recipe.state.to_le_bytes());
        bytes.push(u8::from(*quad));
    }
    bytes.extend(blake3::hash(&bytes).as_bytes());
    bytes
}

pub(super) fn decode(bytes: &[u8]) -> io::Result<Catalog> {
    let (contents, checksum) = bytes
        .split_last_chunk::<32>()
        .ok_or_else(|| invalid("missing recipe checksum"))?;
    if checksum != blake3::hash(contents).as_bytes() {
        return Err(invalid("damaged recipe file"));
    }
    parse(Cursor(contents)).ok_or_else(|| invalid("unsupported or malformed recipe file"))
}

fn parse(mut source: Cursor<'_>) -> Option<Catalog> {
    if source.take(8)? != MAGIC || source.take(32)? != build().as_bytes() {
        return None;
    }
    let shader_count = source.le_u32()? as usize;
    let state_count = source.le_u32()? as usize;
    let record_count = source.le_u32()? as usize;
    if !(1..=MAX_SHADERS).contains(&shader_count)
        || state_count > MAX_STATES
        || !(1..=MAX_RECORDS).contains(&record_count)
        || source.0.len() < 33 * shader_count + 4 * state_count + 13 * record_count
    {
        return None;
    }
    let mut shaders = Vec::with_capacity(shader_count);
    for _ in 0..shader_count {
        let id = Id {
            stage: source.byte()?,
            digest: source.take(32)?.try_into().ok()?,
        };
        if !matches!(id.stage, 0 | 1 | 5 | 7)
            || shaders
                .last()
                .is_some_and(|prev: &Id| prev.short() >= id.short())
        {
            return None;
        }
        shaders.push(id);
    }

    let mut states = Vec::with_capacity(state_count);
    for _ in 0..state_count {
        let length = source.le_u32()? as usize;
        let stream = source.take(length)?;
        let rebuilt = state::rebuild(stream)?;
        if rebuilt != stream
            || states
                .last()
                .is_some_and(|prev: &Graphics| prev.stream >= rebuilt)
        {
            return None;
        }
        states.push(Graphics::new(rebuilt));
    }

    let mut catalog = Catalog {
        shaders,
        states,
        records: Vec::with_capacity(record_count),
        quads: HashSet::new(),
    };
    let mut used_shaders = vec![false; shader_count];
    let mut used_states = vec![false; state_count];
    for _ in 0..record_count {
        let recipe = Recipe {
            primary: source.le_u32()?,
            pixel: source.le_u32()?,
            state: source.le_u32()?,
        };
        if !recipe.valid(&catalog.shaders, state_count)
            || catalog
                .records
                .last()
                .is_some_and(|(prev, _)| *prev >= recipe)
        {
            return None;
        }
        for index in recipe.stages() {
            used_shaders[index] = true;
        }
        if recipe.state != NONE {
            used_states[recipe.state as usize] = true;
        }
        let quad = match source.byte()? {
            0 => false,
            1 if recipe.state != NONE => {
                catalog.quads.insert(catalog.quad_key(recipe)?);
                true
            }
            _ => return None,
        };
        catalog.records.push((recipe, quad));
    }
    (source.is_empty() && !used_shaders.contains(&false) && !used_states.contains(&false))
        .then_some(catalog)
}
