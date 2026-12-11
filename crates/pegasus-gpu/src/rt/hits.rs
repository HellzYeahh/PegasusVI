//! Diagnostics: what the layer remembers about the structures it built, so the report can
//! explain the samples of committed hits that the translated sites record, and the checks that
//! read title memory again on the CPU (rehydrated leaves' opaque bits, geometry transforms, a hit
//! triangle intersected in double precision).
//!
//! Every read here goes through [`peek`] (`crate::host::read_title`): these are the report's
//! reads, not the layer's, and are not counted as reads of memory the card owns.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use pegasus_shader::emit::sites;

use super::build::Job;
use super::inputs::{
    INDEX_NONE, INDEX_PACKED, INDEX_R16, INDEX_R32, QUANTISED_HEADER, VERTEX_QUANTISED, component,
    vertex_bytes,
};
use super::pool::NONE;
use super::tallies::{Bank, Counted, Positions};

/// One geometry of a host bottom level, as its build took it.
#[derive(Clone)]
pub(super) struct Geometry {
    pub(super) vertex_format: u32,
    pub(super) stride: u64,
    pub(super) vertices: u32,
    /// The host's index format (R16 for decoded packed indices).
    pub(super) index_format: u32,
    pub(super) indices: u32,
    pub(super) transform: bool,
    /// Decoded from the console's packed indices.
    pub(super) packed: bool,
    /// Decoded from the console's quantised positions.
    pub(super) quantised: bool,
    pub(super) opaque: bool,
    pub(super) source: Source,
}

/// Where a geometry's triangles lie in title memory, as its build named them.
#[derive(Clone, Copy)]
pub(super) struct Source {
    pub(super) vertices_at: u64,
    pub(super) indices_at: u64,
    /// 0 for none.
    pub(super) transform_at: u64,
    /// The low 15 bits of the stride word.
    pub(super) stride: u64,
    pub(super) vertex_format: u32,
    /// The title's index format: none, R16, R32 or packed.
    pub(super) index_format: u32,
    /// Packed indices with corners 0 and 2 swapped.
    pub(super) swap: bool,
    pub(super) vertices: u32,
    pub(super) indices: u32,
}

type Map<K, V> = Mutex<Option<HashMap<K, V>>>;

/// Runs `f` on one of the maps here, made on first use (taken after the structure map's lock
/// where both are held).
pub(super) fn with<K, V, R>(map: &Map<K, V>, f: impl FnOnce(&mut HashMap<K, V>) -> R) -> R {
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(HashMap::new))
}

/// How each bottom level was last made, and its geometries, by name.
static BOTTOMS_MADE: Map<u64, (String, Vec<Geometry>)> = Mutex::new(None);
/// Names whose structure ended with its streamed memory and where nothing was made since.
static ENDED_WITH_MEMORY: Map<u64, ()> = Mutex::new(None);
/// Top levels by name: the instance descriptions of their last [`BUILDS_KEPT`] builds, newest
/// first. A top level is rebuilt every frame from another list, and a sample reaches the report
/// about one report interval after its build, so a sample's instance is looked up by its ID.
static TOP_BUILDS: Map<u64, VecDeque<Arc<Vec<[u32; 16]>>>> = Mutex::new(None);
const BUILDS_KEPT: usize = 192;
/// By (listed program, structure view), the top level bound there last.
static LAST_BOUND: Map<(usize, u32), u64> = Mutex::new(None);

/// A structure was mapped at `name` again.
pub(super) fn mapped_again(name: u64) {
    with(&ENDED_WITH_MEMORY, |names| names.remove(&name));
}

/// The structure at `name` ended.
pub(super) fn forget(name: u64) {
    with(&BOTTOMS_MADE, |made| made.remove(&name));
    with(&TOP_BUILDS, |builds| builds.remove(&name));
}

/// The structure at `name` ended because its streamed memory was taken back.
pub(super) fn ended_with_memory(name: u64) {
    with(&ENDED_WITH_MEMORY, |names| names.insert(name, ()));
}

/// Top level `top` was bound to structure view `view` of listed program `program`.
pub(super) fn bound(program: usize, view: u32, top: u64) {
    with(&LAST_BOUND, |last| last.insert((program, view), top));
}

/// A structure copy from `source` to `dest` carries what is remembered of the source.
pub(super) fn copied(source: u64, dest: u64, top_level: bool) {
    if top_level {
        with(&TOP_BUILDS, |builds| {
            if let Some(kept) = builds.get(&source).cloned() {
                builds.insert(dest, kept);
            }
        });
    } else {
        with(&BOTTOMS_MADE, |made| {
            let geometries = made
                .get(&source)
                .map(|(_, g)| g.clone())
                .unwrap_or_default();
            made.insert(dest, (format!("copied from {source:#x}"), geometries));
        });
    }
}

/// A build of top level `name` read these instance descriptions.
pub(super) fn top_built(name: u64, described: Vec<[u32; 16]>) {
    let described = Arc::new(described);
    with(&TOP_BUILDS, |builds| {
        let kept = builds.entry(name).or_default();
        kept.push_front(described);
        kept.truncate(BUILDS_KEPT);
    });
}

/// Bottom level `name` was made (`how`) from `geometries`.
pub(super) fn bottom_built(name: u64, how: &str, geometries: Vec<Geometry>) {
    with(&BOTTOMS_MADE, |made| {
        made.insert(name, (how.to_owned(), geometries))
    });
}

/// What a top-level build's instances name, counted against the instance pass's table of
/// (title, host) pairs sorted by title address and the copies' offsets beside it: instances
/// whose bottom level has a copy, has a host structure without one, or names a structure that
/// ended with its memory.
pub(super) fn count_instances(described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    let titles: Vec<u64> = table.chunks_exact(2).map(|pair| pair[0]).collect();
    let mut unknown = Vec::new();
    let (mut with_copy, mut without_copy) = (0u64, 0u64);
    for instance in described {
        let named = u64::from(instance[14]) | u64::from(instance[15]) << 32;
        match titles.binary_search(&named) {
            _ if named == 0 => {}
            Ok(entry) if offsets.get(entry).is_some_and(|&o| o != NONE) => with_copy += 1,
            Ok(entry) if entry < offsets.len() => without_copy += 1,
            _ => unknown.push(named),
        }
    }
    Positions::InstancesWithCopy.note_n(with_copy);
    Positions::InstancesWithoutCopy.note_n(without_copy);
    if !unknown.is_empty() {
        let named = with(&ENDED_WITH_MEMORY, |names| {
            unknown.iter().filter(|n| names.contains_key(n)).count()
        });
        Counted::NamedEnded.note_n(named as u64);
    }
}

/// Counts of rehydrated leaves' opaque bits.
#[derive(Clone, Copy)]
pub(super) enum Leaf {
    StructuresRead,
    Leaves,
    Opaque,
    OpaqueLeafOnly,
    OpaqueGeometryOnly,
    NoGeometry,
    NotReadable,
    InCardMemory,
}

/// Since the last report, and since the start.
pub(super) static LEAVES_SINCE: Bank<8> = Bank::new();
pub(super) static LEAVES_TOTAL: Bank<8> = Bank::new();

fn leaf_note(what: Leaf, n: u64) {
    LEAVES_SINCE.add(what as usize, n);
    LEAVES_TOTAL.add(what as usize, n);
}

/// The first few structures whose leaves disagree with their geometries' opaque flags, and how
/// many of the lines the report has said.
pub(super) static MISMATCHED: Mutex<(Vec<String>, usize)> = Mutex::new((Vec::new(), 0));
pub(super) const MISMATCHED_KEPT: usize = 8;
/// A leaf count above this is a misread header.
const LEAF_LIMIT: u32 = 1 << 22;

/// Compares the opaque bits of the leaves of the dehydrated source of the rehydrate description
/// at `desc` (entry `entry` of its call; `cpu` the call's array of header addresses, or 0) with
/// `job`'s geometries' opaque flags as the host builds them. The console's leaf rehydration
/// keeps each leaf's flags byte as its node flags, with bit 0 the opaque bit.
///
/// The header is at `cpu[entry]`, else at the source (desc + 0x20): +0xC the leaf count, +0x34
/// the leaf arrays' offset from the source. Leaves come in groups of 2048, group g at source +
/// offset + g * 0x20000; for n leaves, leaf l's 24-bit geometry index is at 3l and its flags
/// byte at 3n + l.
pub(super) fn leaf_flags(job: &Job, desc: u64, cpu: u64, entry: u64) {
    let in_card_memory = |at: u64, len: usize| crate::regions::touches_taken(at as usize, len);
    let opaque_geometry: Vec<bool> = job
        .host_geometries
        .iter()
        .map(|g| g.Flags.0 & 1 == 1)
        .collect();
    let dehydrated = peek::<u64>(desc + 0x20).unwrap_or(0);
    let header_at = if cpu == 0 {
        dehydrated
    } else {
        peek::<u64>(cpu + 8 * entry).unwrap_or(0)
    };
    if header_at != 0 && in_card_memory(header_at, 0x38) {
        return leaf_note(Leaf::InCardMemory, 1);
    }
    let Some(header) = peek::<[u32; 14]>(header_at) else {
        return leaf_note(Leaf::NotReadable, 1);
    };
    let (leaves, arrays) = (header[3], u64::from(header[13]));
    if dehydrated == 0 || leaves > LEAF_LIMIT {
        return leaf_note(Leaf::NotReadable, 1);
    }
    let mut tally = [0u64; 4]; // opaque, leaf only, geometry only, no geometry
    let mut group_bytes = Vec::new();
    let mut done = 0u32;
    while done < leaves {
        let n = (leaves - done).min(2048) as usize;
        let at = dehydrated + arrays + u64::from(done / 2048) * 0x20000;
        if in_card_memory(at, 4 * n) {
            return leaf_note(Leaf::InCardMemory, 1);
        }
        group_bytes.resize(4 * n, 0);
        if !crate::host::read_title(at as *const u8, &mut group_bytes) {
            return leaf_note(Leaf::NotReadable, 1);
        }
        for leaf in 0..n {
            let index = &group_bytes[3 * leaf..3 * leaf + 3];
            let geometry =
                u32::from(index[0]) | u32::from(index[1]) << 8 | u32::from(index[2]) << 16;
            let opaque_leaf = group_bytes[3 * n + leaf] & 1 == 1;
            tally[0] += u64::from(opaque_leaf);
            match opaque_geometry.get(geometry as usize) {
                None => tally[3] += 1,
                Some(&opaque) if opaque != opaque_leaf => {
                    tally[if opaque_leaf { 1 } else { 2 }] += 1
                }
                Some(_) => {}
            }
        }
        done += n as u32;
    }
    leaf_note(Leaf::StructuresRead, 1);
    leaf_note(Leaf::Leaves, u64::from(leaves));
    leaf_note(Leaf::Opaque, tally[0]);
    leaf_note(Leaf::OpaqueLeafOnly, tally[1]);
    leaf_note(Leaf::OpaqueGeometryOnly, tally[2]);
    leaf_note(Leaf::NoGeometry, tally[3]);
    let differing = tally[1] + tally[2];
    if differing == 0 {
        return;
    }
    let mut kept = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if kept.0.len() < MISMATCHED_KEPT {
        let opaque_geometries = opaque_geometry.iter().filter(|&&o| o).count();
        let (name, geometries) = (job.target_name, opaque_geometry.len());
        kept.0.push(format!(
            "    structure {name:#x}: {geometries} geometries ({opaque_geometries} opaque), {leaves} leaves ({} opaque); \
             {differing} disagree with their geometry: {} leaf opaque only, {} geometry opaque only; {} name no geometry",
            tally[0],
            tally[1],
            tally[2],
            tally[3],
        ));
    }
}

/// The transform check: the title's 48 bytes at each transform's address when the list is
/// submitted, against those read at the call.
#[derive(Clone, Copy)]
pub(super) enum TransformCheck {
    Unchanged,
    Changed,
    NotReadable,
}

pub(super) static TRANSFORM_CHECKS: Bank<3> = Bank::new();

/// Runs at the submission of the list a call's builds were recorded on.
pub(super) fn transforms_checked(read_at_call: &[(u64, [u32; 12])]) {
    for (address, then) in read_at_call {
        let outcome = match peek::<[u32; 12]>(*address) {
            None => TransformCheck::NotReadable,
            Some(now) if now == *then => TransformCheck::Unchanged,
            Some(_) => {
                static WARNED: AtomicU32 = AtomicU32::new(0);
                if WARNED.fetch_add(1, Relaxed) < 8 {
                    tracing::warn!(
                        address = format_args!("{address:#x}"),
                        "host ray tracing: a geometry transform changed in title memory between the build call and its \
                         list's submission; the build used the bytes at the call (said for the first 8)"
                    );
                }
                TransformCheck::Changed
            }
        };
        TRANSFORM_CHECKS.add(outcome as usize, 1);
    }
}

/// A plain-data value of title memory at `at`, read for the report.
fn peek<T: Copy + Default>(address: u64) -> Option<T> {
    let mut value = T::default();
    // SAFETY: `value` is plain data; the slice covers exactly its bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut((&raw mut value).cast::<u8>(), size_of::<T>()) };
    (address != 0 && crate::host::read_title(address as *const u8, bytes)).then_some(value)
}

/// One committed-hit sample as a site records it.
struct Sample {
    origin: [f64; 3],
    direction: [f64; 3],
    t_range: (f64, f64),
    query_t: f32,
    instance_index: u32,
    instance_id: u32,
    geometry: u32,
    primitive: u32,
    front: bool,
}

impl Sample {
    fn parse(record: &[u32]) -> Sample {
        let wide = |i: usize| f64::from(f32::from_bits(record[i]));
        Sample {
            origin: [wide(0), wide(1), wide(2)],
            direction: [wide(3), wide(4), wide(5)],
            t_range: (wide(6), wide(7)),
            query_t: f32::from_bits(record[8]),
            instance_index: record[9],
            instance_id: record[10],
            geometry: record[11],
            primitive: record[12],
            front: record[13] != 0,
        }
    }

    fn face(&self) -> &'static str {
        if self.front { "front" } else { "back" }
    }
}

/// A sample's instance as one of the kept top-level builds describes it.
struct Located {
    top_name: u64,
    /// Builds before the top level's newest (0: the newest).
    back: usize,
    /// Of the kept builds, how many have the sample's ID at that index.
    id_matches: usize,
    /// Whether every one of those describes the instance the same way.
    all_alike: bool,
    builds_kept: usize,
    slot: u32,
    /// Whether the top level is the one last bound to the sample's view.
    is_bound: bool,
    desc: [u32; 16],
}

impl Located {
    /// A description of the build, for the report.
    fn describe(&self) -> String {
        let build = match self.back {
            0 => "the newest build".to_owned(),
            n => format!("{n} builds before the newest"),
        };
        let binding = if self.is_bound {
            ""
        } else {
            ", not the one last bound to this view"
        };
        let agreement = match (self.id_matches, self.all_alike) {
            (0 | 1, _) => "",
            (_, true) => ", all describing it the same",
            (_, false) => ", not all describing it the same",
        };
        let (top, matches, kept) = (self.top_name, self.id_matches, self.builds_kept);
        format!(
            "{build} of top level {top:#x}{binding} ({matches} of its {kept} kept builds have that ID there{agreement})"
        )
    }

    fn bottom(&self) -> u64 {
        u64::from(self.desc[14]) | u64::from(self.desc[15]) << 32
    }
}

/// The newest kept build with instance `instance_id` at `slot`: the top level last bound to the
/// view first, then the others by name.
fn locate(last_bound: Option<u64>, slot: u32, instance_id: u32) -> Option<Located> {
    with(&TOP_BUILDS, |builds| {
        let mut order: Vec<u64> = builds
            .keys()
            .copied()
            .filter(|&t| Some(t) != last_bound)
            .collect();
        order.sort_unstable();
        order.splice(0..0, last_bound);
        order.into_iter().find_map(|top_name| {
            let kept = builds.get(&top_name)?;
            let instance = |build: &Arc<Vec<[u32; 16]>>| {
                build
                    .get(slot as usize)
                    .filter(|d| d[12] & 0xFF_FFFF == instance_id)
                    .copied()
            };
            let (back, desc) = kept
                .iter()
                .enumerate()
                .find_map(|(i, b)| instance(b).map(|d| (i, d)))?;
            let matching: Vec<[u32; 16]> = kept.iter().filter_map(instance).collect();
            Some(Located {
                top_name,
                back,
                id_matches: matching.len(),
                all_alike: matching.iter().all(|d| *d == desc),
                builds_kept: kept.len(),
                slot,
                is_bound: Some(top_name) == last_bound,
                desc,
            })
        })
    })
}

/// Report lines for the committed-hit samples of site `site` (an ordinal of the sites with a
/// candidate body; `view` its structure view in listed program `program`, `label` its name),
/// from the counters buffer's mapping `counts`, whose sample count is reset. Each hit is matched
/// to a kept top-level build and its triangle checked against title memory; then what is known
/// of each instance found.
pub(super) fn samples(
    counts: *mut u32,
    program: usize,
    program_hash: u64,
    site: usize,
    view: usize,
    label: &str,
) -> Vec<String> {
    if site as u32 >= sites::SAMPLE_SITES {
        return Vec::new();
    }
    let area = (sites::SAMPLES_AT + site as u32 * sites::SITE_SAMPLES) as usize;
    let record_len = sites::SAMPLE_DWORDS as usize;
    // SAFETY: the mapping holds every site's sample area.
    let read_dword = |offset: usize| unsafe { std::ptr::read_volatile(counts.add(offset)) };
    let last_bound = with(&LAST_BOUND, |last| {
        last.get(&(program, view as u32)).copied()
    });
    let lanes = read_dword(area);
    let kept = lanes.min(sites::SAMPLES_KEPT) as usize;
    let mut out = Vec::new();
    if lanes > 0 {
        out.push(format!(
            "    {program_hash:016x} {label}, committed hits: {lanes} lanes, the first {kept}:"
        ));
    }
    let mut instances: Vec<(Located, u32)> = Vec::new();
    for record in 0..kept {
        let start = area + 1 + record * record_len;
        let raw: Vec<u32> = (start..start + record_len).map(read_dword).collect();
        let sample = Sample::parse(&raw);
        let ([ox, oy, oz], [dx, dy, dz], (t_min, t_max)) =
            (sample.origin, sample.direction, sample.t_range);
        let (index, id, geometry, primitive) = (
            sample.instance_index,
            sample.instance_id,
            sample.geometry,
            sample.primitive,
        );
        out.push(format!(
            "      ray origin ({ox}, {oy}, {oz}) direction ({dx}, {dy}, {dz}) t {t_min}..{t_max}; query t {} instance index \
             {index} ID {id} geometry {geometry} primitive {primitive} {} face",
            sample.query_t,
            sample.face()
        ));
        let Some(located) = locate(last_bound, index, id) else {
            out.push(format!(
                "        instance index {index} ID {id}: no kept top-level build has that ID there"
            ));
            continue;
        };
        out.push(format!(
            "        instance index {index} ID {id}: {}; {}",
            located.describe(),
            recheck(&located, &sample)
        ));
        let already = instances.iter().any(|(l, g)| {
            (l.top_name, l.back, l.slot, *g) == (located.top_name, located.back, index, geometry)
        });
        if !already {
            instances.push((located, geometry));
        }
    }
    // Reset the count so the next lanes are kept.
    // SAFETY: as above.
    unsafe { std::ptr::write_volatile(counts.add(area), 0) };
    if instances.is_empty() {
        return out;
    }
    out.push(if let Some(name) = last_bound {
        format!("      top level last bound to this view: {name:#x}")
    } else {
        "      (the top level bound to this site's view is not known)".to_owned()
    });
    let float = |w: u32| f32::from_bits(w);
    for (located, geometry) in instances {
        let d = located.desc;
        let bottom = located.bottom();
        let transform = d[..12]
            .chunks_exact(4)
            .map(|r| {
                format!(
                    "({}, {}, {}, {})",
                    float(r[0]),
                    float(r[1]),
                    float(r[2]),
                    float(r[3])
                )
            })
            .fold(String::new(), |row, next| {
                if row.is_empty() {
                    next
                } else {
                    row + " " + &next
                }
            });
        let (id, mask) = (d[12] & 0xFF_FFFF, d[12] >> 24);
        let (contribution, flags) = (d[13] & 0xFF_FFFF, d[13] >> 24);
        out.push(format!(
            "      instance {} ({}): transform {}; ID {id} mask {mask:#x} contribution {contribution} flags {flags:#x}; \
             bottom level {bottom:#x}",
            located.slot,
            located.describe(),
            transform,
        ));
        let Some((how, geometries)) = with(&BOTTOMS_MADE, |made| made.get(&bottom).cloned()) else {
            out.push("        bottom level: the layer knows no host structure there".to_owned());
            continue;
        };
        let detail = geometries.get(geometry as usize).map_or_else(
            || format!("geometry {geometry} is not one of them"),
            |g| geometry_line(geometry, g),
        );
        out.push(format!(
            "        bottom level: {how}, {} geometries; {detail}",
            geometries.len()
        ));
    }
    out
}

/// One geometry of a bottom level, for the report.
fn geometry_line(number: u32, g: &Geometry) -> String {
    let Geometry {
        vertex_format: vertex_dxgi,
        stride,
        vertices: vertex_total,
        index_format: index_dxgi,
        indices,
        transform,
        packed,
        quantised,
        opaque,
        source,
    } = g;
    let decoded_vertices = if *quantised {
        " (decoded from quantised format 16)"
    } else {
        ""
    };
    let decoded_indices = if *packed {
        " (decoded from packed indices)"
    } else {
        ""
    };
    let transform = if *transform {
        "with a Transform3x4"
    } else {
        "no transform"
    };
    let opacity = if *opaque { "opaque" } else { "not opaque" };
    let Source {
        vertices_at,
        indices_at,
        transform_at,
        index_format: title_index_format,
        swap: corners_swapped,
        ..
    } = source;
    let swapped = if *corners_swapped {
        ", corners 0 and 2 swapped"
    } else {
        ""
    };
    let title_transform = if *transform_at == 0 {
        String::from("none")
    } else {
        format!("at {transform_at:#x}")
    };
    format!(
        "geometry {number}: vertex format {vertex_dxgi}{decoded_vertices} stride {stride} vertices {vertex_total}, index \
         format {index_dxgi}{decoded_indices} indices {indices}, {transform}, {opacity}; in title memory: vertices at \
         {vertices_at:#x}, indices at {indices_at:#x} (format {title_index_format}{swapped}), transform {title_transform}"
    )
}

/// The hit triangle of `sample` read from title memory, placed by its geometry's transform and
/// the located instance's, and the sample's ray intersected with it on the CPU in double
/// precision, beside the query's own t and face. Title memory may have changed since the build.
fn recheck(located: &Located, sample: &Sample) -> String {
    let (geometry, primitive) = (sample.geometry, sample.primitive);
    let bottom = located.bottom();
    let known = with(&BOTTOMS_MADE, |made| {
        made.get(&bottom)
            .map(|(_, g)| g.get(geometry as usize).map(|g| g.source))
    });
    let title_side = match known {
        None => {
            let line =
                format!("triangle: the layer knows no host structure at bottom level {bottom:#x}");
            return line;
        }
        Some(None) => return format!("triangle: the bottom level has no geometry {geometry}"),
        Some(Some(found)) => found,
    };
    let (indices, corners) = match triangle(&title_side, primitive) {
        Ok(read) => read,
        Err(why) => return format!("triangle (geometry {geometry} primitive {primitive}): {why}"),
    };
    let instance: [f64; 12] = std::array::from_fn(|i| f64::from(f32::from_bits(located.desc[i])));
    let world = corners.map(|p| apply(&instance, p));
    let (t_min, t_max) = sample.t_range;
    let cpu = match intersect(sample.origin, sample.direction, world) {
        None => String::from("the ray misses it"),
        Some((distance, u, v, clockwise)) => {
            // D3D12 decides the face in object space: a mirroring instance transform does not
            // flip it, the instance flag TRIANGLE_FRONT_COUNTERCLOCKWISE (0x2) does.
            let counterclockwise_front = (located.desc[13] >> 24) & 2 != 0;
            let front = clockwise ^ (det3(&instance) < 0.0) ^ counterclockwise_front;
            let outside = if (t_min..=t_max).contains(&distance) {
                ""
            } else {
                ", outside the ray's t range"
            };
            let face = if front { "front" } else { "back" };
            format!("t {distance:.6}{outside} (barycentrics {u:.4}, {v:.4}) {face} face")
        }
    };
    let point = |p: [f64; 3]| format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]);
    let [i0, i1, i2] = indices;
    let [c0, c1, c2] = world.map(point);
    format!(
        "triangle (geometry {geometry} primitive {primitive}, indices {i0} {i1} {i2}; world-space corners from title memory \
         as it is now) {c0} {c1} {c2}; CPU: {cpu}; query: t {} {} face",
        sample.query_t,
        sample.face(),
    )
}

/// Triangle `primitive` of a geometry from title memory: its indices and its corners in the
/// bottom level's space (the geometry's transform applied), or why it could not be read.
fn triangle(s: &Source, primitive: u32) -> Result<([u32; 3], [[f64; 3]; 3]), String> {
    let count = if s.index_format == INDEX_NONE {
        s.vertices / 3
    } else {
        s.indices / 3
    };
    if primitive >= count {
        return Err(format!(
            "primitive {primitive} is past the geometry's {count} triangles"
        ));
    }
    let p = u64::from(primitive);
    let unreadable = |address: u64| format!("cannot read indices at {address:#x}");
    let indices: [u32; 3] = match s.index_format {
        INDEX_NONE => [3 * primitive, 3 * primitive + 1, 3 * primitive + 2],
        INDEX_R16 => peek::<[u16; 3]>(s.indices_at + 6 * p)
            .ok_or_else(|| unreadable(s.indices_at + 6 * p))?
            .map(u32::from),
        INDEX_R32 => peek::<[u32; 3]>(s.indices_at + 12 * p)
            .ok_or_else(|| unreadable(s.indices_at + 12 * p))?,
        INDEX_PACKED => packed(s, primitive)?,
        other => return Err(format!("index format {other} is not decoded")),
    };
    let Some(_) = component(s.vertex_format) else {
        return Err(format!("vertex format {} is not decoded", s.vertex_format));
    };
    let quantised_header = if s.vertex_format == VERTEX_QUANTISED {
        let at = s.vertices_at.saturating_sub(QUANTISED_HEADER);
        let header = peek::<[u32; 8]>(at)
            .ok_or_else(|| format!("the format 16 header at {at:#x} is not readable"))?;
        Some(header)
    } else {
        None
    };
    let mut corners = [[0.0; 3]; 3];
    for (corner, &vertex) in corners.iter_mut().zip(&indices) {
        if vertex >= s.vertices {
            return Err(format!(
                "indices {indices:?}: {vertex} is past the geometry's {} vertices",
                s.vertices
            ));
        }
        let at = s.vertices_at + s.stride * u64::from(vertex);
        let mut bytes = [0u8; 12];
        let len = vertex_bytes(s.vertex_format) as usize;
        if at == 0 || !crate::host::read_title(at as *const u8, &mut bytes[..len]) {
            return Err(format!(
                "indices {indices:?}: vertex {vertex} at {at:#x} is not readable"
            ));
        }
        *corner = match &quantised_header {
            Some(header) => {
                let [d0, d1] = [0, 4].map(|o| {
                    u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                });
                quantised(header, d0, d1)
            }
            None => position(s.vertex_format, &bytes)
                .ok_or_else(|| format!("vertex format {} is not decoded", s.vertex_format))?,
        };
    }
    match s.transform_at {
        0 => {}
        at => {
            let rows = peek::<[f32; 12]>(at)
                .ok_or_else(|| format!("the Transform3x4 at {at:#x} is not readable"))?;
            let rows = rows.map(f64::from);
            corners = corners.map(|c| apply(&rows, c));
        }
    }
    Ok((indices, corners))
}

/// Triangle `primitive` of a packed index stream from title memory, decoded as the decode pass
/// does, corner swap included.
fn packed(s: &Source, primitive: u32) -> Result<[u32; 3], String> {
    let stream = s.indices_at;
    let unreadable = |address: u64| format!("packed indices: cannot read {address:#x}");
    let [records, triangle_words] = peek::<[u32; 2]>(stream).ok_or_else(|| unreadable(stream))?;
    if primitive >= triangle_words {
        return Err(format!(
            "primitive {primitive} is past the stream's {triangle_words} triangle dwords (it decodes as 0 0 0, an inactive triangle)"
        ));
    }
    let words_at = stream + 12 + 16 * u64::from(records & 0x1_FFFF);
    let word_at = words_at + 4 * u64::from(primitive);
    let word = peek::<u32>(word_at).ok_or_else(|| unreadable(word_at))?;
    let record_at = stream + 12 + 16 * u64::from(word >> 21);
    let [first, second] = peek::<[u32; 2]>(record_at).ok_or_else(|| unreadable(record_at))?;
    let block_start = u64::from((first >> 14 & 1) << 16 | second & 0xFFFF);
    let indices_at = words_at + 4 * u64::from(triangle_words);
    let mut corners = [word & 0x7F, word >> 7 & 0x7F, word >> 14 & 0x7F];
    corners.swap(0, if s.swap { 2 } else { 0 });
    let mut out = [0u32; 3];
    for (slot, corner) in out.iter_mut().zip(corners) {
        let at = indices_at + 2 * (block_start + u64::from(corner));
        *slot = u32::from(peek::<u16>(at).ok_or_else(|| unreadable(at))?);
    }
    Ok(out)
}

/// One vertex of quantised format 16 (dwords `d0`, `d1`) with its geometry's 8-dword header,
/// as the positions pass decodes it.
pub(super) fn quantised(header: &[u32; 8], d0: u32, d1: u32) -> [f64; 3] {
    let raw = [d0 >> 8, (d1 & 0xFFFF) << 8 | (d0 & 0xFF), d1 >> 16];
    let p: [f64; 3] = std::array::from_fn(|k| {
        let (scale, offset) = (f32::from_bits(header[4 + k]), f32::from_bits(header[k]));
        f64::from(raw[k] as f32 * scale + offset)
    });
    let [x, y, z] = p;
    let mode = header[3];
    match mode {
        0 => [z, y, x],
        1 => [y, z, x],
        _ => [x, y, z],
    }
}

/// A position of a vertex format the host builds, other than 16, from its bytes as D3D12 reads
/// it: a two-component format has z = 0 and a fourth component is ignored.
pub(super) fn position(format: u32, bytes: &[u8; 12]) -> Option<[f64; 3]> {
    let half_at = |i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
    let decode = |i: usize| -> Option<f64> {
        Some(match format {
            6 => f64::from(f32::from_le_bytes([
                bytes[4 * i],
                bytes[4 * i + 1],
                bytes[4 * i + 2],
                bytes[4 * i + 3],
            ])),
            10 | 34 => half(half_at(i)),
            13 | 37 => (f64::from(half_at(i) as i16) / 32767.0).max(-1.0),
            11 | 35 => f64::from(half_at(i)) / 65535.0,
            28 | 49 => f64::from(bytes[i]) / 255.0,
            31 | 51 => (f64::from(bytes[i] as i8) / 127.0).max(-1.0),
            _ => return None,
        })
    };
    if format == 24 {
        let packed = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        return Some([0, 10, 20].map(|shift| f64::from(packed >> shift & 0x3FF) / 1023.0));
    }
    let components = if matches!(format, 34 | 37 | 35 | 49 | 51) {
        2
    } else {
        3
    };
    let mut out = [0.0; 3];
    for (i, slot) in out.iter_mut().enumerate().take(components) {
        *slot = decode(i)?;
    }
    Some(out)
}

/// An IEEE 754 half-precision value.
pub(super) fn half(bits: u16) -> f64 {
    let magnitude = {
        let exponent = i32::from(bits >> 10 & 0x1F);
        let fraction = f64::from(bits & 0x3FF);
        match exponent {
            0 => fraction * 2f64.powi(-24),
            31 => {
                if fraction == 0.0 {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            }
            e => (1.0 + fraction / 1024.0) * 2f64.powi(e - 15),
        }
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// A row-major 3x4 affine transform applied to `point`.
pub(super) fn apply(rows: &[f64; 12], point: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| {
        let row = &rows[4 * r..4 * r + 4];
        row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3]
    })
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

fn inner(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

fn outer(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        a[i] * b[j] - a[j] * b[i]
    })
}

/// The determinant of a 3x4 transform's linear part.
pub(super) fn det3(rows: &[f64; 12]) -> f64 {
    let row = |r: usize| [rows[4 * r], rows[4 * r + 1], rows[4 * r + 2]];
    inner(row(0), outer(row(1), row(2)))
}

/// The ray `origin + t direction` against `triangle` (Moller-Trumbore): t, the barycentrics of
/// corners 1 and 2, and whether the corners run clockwise seen along the ray (D3D12's front
/// face before instance flags); `None` when the ray's line misses or runs in the plane.
pub(super) fn intersect(
    origin: [f64; 3],
    direction: [f64; 3],
    triangle: [[f64; 3]; 3],
) -> Option<(f64, f64, f64, bool)> {
    let edge1 = minus(triangle[1], triangle[0]);
    let edge2 = minus(triangle[2], triangle[0]);
    let p = outer(direction, edge2);
    let determinant = inner(edge1, p);
    if determinant == 0.0 {
        return None;
    }
    let det = determinant;
    let from_corner = minus(origin, triangle[0]);
    let b1 = inner(from_corner, p) / det;
    let q = outer(from_corner, edge1);
    let b2 = inner(direction, q) / det;
    let inside = (0.0..=1.0).contains(&b1) && b2 >= 0.0 && b1 + b2 <= 1.0;
    // det = -direction . (edge1 x edge2), positive when the corners run clockwise along the ray.
    inside.then(|| (inner(edge2, q) / det, b1, b2, det > 0.0))
}
