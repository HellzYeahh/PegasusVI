//! Import only the learned list, its original shader store and optional quad
//! requests. Never enumerate a cache or follow a path from an input record.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    io,
    path::Path,
};

use pegasus_shader::{Container, FourCC};

use super::super::{
    PSO_LIST_FILE, PSO_LIST_MAGIC, QUAD_LIST_FILE, SHADER_STORE_FILE, SHADER_STORE_MAGIC, frames,
    record::Body,
};
use super::{
    Catalog, Graphics, Id, LocalShaders, MAX_RECORDS, MAX_SHADERS, MAX_STATES, NONE, Recipe,
    bounded, invalid, state,
};

/// Match the DXIL program kind, even for a console container with stripped
/// bitcode. The desktop bitcode parser cannot establish this for such files.
pub(super) fn stage(bytes: &[u8]) -> Option<u8> {
    let container = Container::parse(bytes).ok()?;
    if bytes.len() != container.size {
        return None;
    }
    let mut programs = container.parts.iter().filter(|p| p.fourcc == FourCC::DXIL);
    if let Some(dxil_part) = programs.next() {
        let part = dxil_part.data;
        if programs.next().is_some()
            || part.get(8..12)? != b"DXIL"
            || part.get(24..28)? != b"XDAT"
            || u32::from_le_bytes(part[4..8].try_into().ok()?) as usize * 4 != part.len()
        {
            return None;
        }
        return match u16::from_le_bytes([part[2], part[3]]) {
            0 => Some(1),  // pixel
            1 => Some(0),  // vertex
            5 => Some(5),  // compute
            13 => Some(7), // mesh
            _ => None,
        };
    }
    if container.part(FourCC::ACCC).is_some()
        && let Ok(native) = pegasus_shader::native_programs_from_container(&container)
        && native.len() == 1
    {
        return match native[0].stage {
            pegasus_shader::HwStage::Cs => Some(5),
            _ => None,
        };
    }
    None
}

fn quad_requests(dir: &Path) -> io::Result<HashSet<String>> {
    let bytes = match bounded(&dir.join(QUAD_LIST_FILE), 16 << 20) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(HashSet::new()),
        other => other?,
    };
    let text = std::str::from_utf8(&bytes).map_err(|_| invalid("invalid quad list"))?;
    let mut keys = HashSet::new();
    for line in text.lines().filter(|s| !s.is_empty()) {
        if line.len() != 32 || !line.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid("invalid quad key"));
        }
        keys.insert(line.to_ascii_lowercase());
        if keys.len() > MAX_RECORDS {
            return Err(invalid("too many quad requests"));
        }
    }
    Ok(keys)
}

pub(super) fn load(dir: &Path, keep: bool) -> io::Result<(Catalog, LocalShaders)> {
    let store = bounded(&dir.join(SHADER_STORE_FILE), 512 << 20)?;
    let list = bounded(&dir.join(PSO_LIST_FILE), 192 << 20)?;
    let requests = quad_requests(dir)?;
    import(&store, &list, requests, keep)
}

fn checked_frames<'a>(bytes: &'a [u8], magic: &[u8; 8], max: usize) -> io::Result<Vec<&'a [u8]>> {
    let frames = frames::frames(bytes, magic).ok_or_else(|| invalid("wrong created file tag"))?;
    let mut result = Vec::new();
    let mut end = 0;
    for (data, next) in frames {
        if data.is_empty() || result.len() >= max {
            return Err(invalid("empty or excessive created frames"));
        }
        result.push(data);
        end = next;
    }
    if result.is_empty() || end != bytes.len() {
        return Err(invalid("empty or torn created file"));
    }
    Ok(result)
}

pub(super) fn import(
    store: &[u8],
    list: &[u8],
    requests: HashSet<String>,
    keep: bool,
) -> io::Result<(Catalog, LocalShaders)> {
    let mut containers = BTreeMap::new();
    for bytes in checked_frames(store, SHADER_STORE_MAGIC, MAX_SHADERS)? {
        let id = Id {
            stage: stage(bytes).ok_or_else(|| invalid("unsupported shader container"))?,
            digest: *blake3::hash(bytes).as_bytes(),
        };
        if let Some((previous, _)) = containers.insert(id.short(), (id, bytes))
            && previous.digest != id.digest
        {
            return Err(invalid("ambiguous legacy shader ID"));
        }
    }

    // Discard store-only entries and any creation-order information. A
    // shader saved just before a torn list append can be unreferenced.
    let mut needed = HashSet::new();
    let mut bodies = Vec::new();
    let mut raw = HashMap::new();
    let mut groups: BTreeMap<Vec<u8>, Vec<&[u8]>> = BTreeMap::new();
    for bytes in checked_frames(list, PSO_LIST_MAGIC, MAX_RECORDS)? {
        let body = Body::read(bytes).ok_or_else(|| invalid("malformed created record"))?;
        let count = body.stage_refs().len();
        if !(1..=2).contains(&count)
            || bytes[1 + 9 * count] != u8::from(body.stream().is_some())
            || (body.stream().is_none() && bytes.len() != 2 + 9 * count)
        {
            return Err(invalid(
                "unsupported stage count, stream flag or trailing data",
            ));
        }
        for (name, short) in body.stage_refs() {
            let (id, _) = containers
                .get(&short)
                .ok_or_else(|| invalid("missing shader"))?;
            if id.name() != name {
                return Err(invalid("shader stage mismatch"));
            }
            needed.insert(short);
        }
        if let Some(stream) = body.stream()
            && !raw.contains_key(stream)
        {
            let rebuilt =
                state::rebuild(stream).ok_or_else(|| invalid("unsupported graphics state"))?;
            if groups.len() >= MAX_STATES && !groups.contains_key(&rebuilt) {
                return Err(invalid("too many graphics states"));
            }
            groups.entry(rebuilt).or_default().push(stream);
            raw.insert(stream, NONE);
        }
        bodies.push(body);
    }

    let mut local = HashMap::new();
    let mut shaders = Vec::new();
    let mut indices = HashMap::new();
    for (short, (id, bytes)) in containers {
        if needed.contains(&short) {
            indices.insert(short, shaders.len() as u32);
            shaders.push(id);
            if keep {
                local.insert(id.digest, bytes.to_vec());
            }
        }
    }

    let mut states = Vec::new();
    for (stream, originals) in groups {
        let graphics = Graphics::new(stream);
        for original in originals {
            // The allowlist has already validated the entire original
            // stream. Even padding removal must preserve the runtime key.
            if state::offline(original).describe() != graphics.text {
                return Err(invalid("sanitizing graphics state changed its description"));
            }
            raw.insert(original, states.len() as u32);
        }
        states.push(graphics);
    }

    let mut recipes = BTreeSet::new();
    for body in bodies {
        let mut stages = body.stage_refs().map(|(_, short)| indices[&short]);
        let recipe = Recipe {
            primary: stages.next().expect("checked nonempty"),
            pixel: stages.next().unwrap_or(NONE),
            state: body.stream().map_or(NONE, |stream| raw[stream]),
        };
        if !recipe.valid(&shaders, states.len()) {
            return Err(invalid("unsupported pipeline stage combination"));
        }
        recipes.insert(recipe);
    }
    let mut catalog = Catalog {
        shaders,
        states,
        records: Vec::new(),
        quads: HashSet::new(),
    };
    for recipe in recipes {
        let quad = !requests.is_empty()
            && catalog
                .quad_key(recipe)
                .is_some_and(|key| requests.contains(&key) && catalog.quads.insert(key));
        catalog.records.push((recipe, quad));
    }
    Ok((catalog, local))
}
