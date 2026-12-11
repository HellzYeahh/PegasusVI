//! Diagnostics: the memory line's count of the title textures alive and
//! their host copies, in one walk of the table of textures.

use std::sync::atomic::Ordering::Relaxed;

use super::*;

/// The kinds [`TextureCensus::by_place`] sorts title textures into, by the bind flags
/// the title gave them: depth first, then render target, then unordered
/// access, then none of these.
pub(crate) const KINDS: [&str; 4] = [
    "depth",
    "render target",
    "unordered access only",
    "none of these",
];

/// The size classes [`TextureCensus::by_place`] sorts host copies into, by their bytes.
pub(crate) const SIZES: [&str; 5] = [
    "under 1 MiB",
    "1 to 4 MiB",
    "4 to 16 MiB",
    "16 to 64 MiB",
    "64 MiB and over",
];

/// The result of [`texture_census`].
#[derive(Default)]
pub(crate) struct TextureCensus {
    /// Ten numbers, in pairs where they are a count and its bytes:
    /// 0, 1: copies of textures the host renders to or writes, with their
    /// bytes (colour twins included); 2, 3: textures still without a copy,
    /// with the bytes of title memory they take; 4, 5: copies of textures
    /// the title fills, with their bytes; 6: placed textures that have a
    /// copy; 7: the bytes of the colour twins alone (the layer's own; the
    /// console needs no second texture for depth that shaders write);
    /// 8, 9: of the copies of placed textures the title fills, the bytes of
    /// those whose title memory is no longer mapped, and of those still
    /// shown by a descriptor slot (the card keeps a texture the title gave
    /// up for as long as a slot shows it). 8 and 9 are estimated from every
    /// 16th such texture, as asking Windows about the memory of all 16,000
    /// takes too long.
    pub(crate) totals: [u64; 10],
    /// Textures with a copy, sorted by where the title's object lies (0:
    /// inside the alias pool's reservation, `crate::regions::alias_pool_ranges`;
    /// 1: anywhere else), by [`KINDS`] and by the copy's [`SIZES`]: a count
    /// and the copies' bytes, twins left out.
    pub(crate) by_place: [[[[u64; 2]; SIZES.len()]; KINDS.len()]; 2],
    /// Textures still without a copy, sorted by the same place: a count and
    /// the bytes of title memory they take.
    pub(crate) without_copy: [[u64; 2]; 2],
    /// The biggest copies, biggest first, as their bytes and a description.
    pub(crate) biggest: Vec<(u64, String)>,
    /// Depth textures' twins ([`Twin`]), in count-and-bytes pairs: 0 to 5,
    /// all colour twins, depth plane twins and through buffers; 6 to 9, the
    /// colour and plane twins that were ever asked for ([`Twin::asked`]);
    /// 10, 11, the depth textures none of whose twins was ever asked for,
    /// with the bytes of all their twins and through buffers.
    pub(crate) twin_totals: [u64; 12],
    /// For each texture with a copy whose object lies in the alias pool:
    /// its title memory as (start, end), and the copy's bytes.
    pub(crate) pool_copies: Vec<(usize, usize, u64)>,
    /// For each texture whose object lies in the alias pool, copy or not:
    /// its title memory as (start, end), its copy's bytes (0 for none yet)
    /// and its kind (an index into [`KINDS`]).
    pub(crate) pool_objects: Vec<(usize, usize, u64, usize)>,
}

/// Where [`TextureCensus::totals`] keeps what. A host copy's count and bytes go
/// to `GPU_WRITTEN` and the slot after it, or `FILLED` and the slot after.
const GPU_WRITTEN: usize = 0;
const UNMADE: usize = 2;
const FILLED: usize = 4;
const PLACED_MADE: usize = 6;
const TWIN_BYTES: usize = 7;
const UNMAPPED_BYTES: usize = 8;
const SHOWN_BYTES: usize = 9;

/// The index of [`KINDS`] for a texture of `flags`.
fn kind_of(flags: u32) -> usize {
    const TARGET: u32 = 0x1;
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    [DEPTH, TARGET, UNORDERED]
        .iter()
        .position(|&flag| flags & flag != 0)
        .unwrap_or(KINDS.len() - 1)
}

/// The index of [`SIZES`] for a copy of `copy_bytes`.
fn size_class(copy_bytes: u64) -> usize {
    const MIB: u64 = 1 << 20;
    let bounds = [MIB, 4 * MIB, 16 * MIB, 64 * MIB];
    bounds
        .iter()
        .position(|&bound| copy_bytes < bound)
        .unwrap_or(SIZES.len() - 1)
}

/// A texture's title memory in bytes.
fn title_bytes(d: &ResourceDesc) -> u64 {
    footprint(d).map_or(0, |f| f.size)
}

/// For the memory lines: the title textures alive and their copies
/// ([`TextureCensus`]), counted in one walk of the table of textures.
pub(crate) fn texture_census() -> TextureCensus {
    // Every 16th placed texture the title fills is asked about its memory.
    const SAMPLED: u64 = 16;
    const LISTED: usize = 10;
    const MIB: f64 = (1u64 << 20) as f64;
    let mut found = TextureCensus::default();
    let mut placed_filled = 0u64;
    // The pool's ranges are fetched before the table is locked, so no lock
    // of the reservations is held together with it.
    let pool_spans = crate::regions::alias_pool_ranges();
    let in_pool = |r: &Resource| {
        let begins = r.data() as usize;
        matches!(r.backing, Backing::Address(_))
            && pool_spans
                .iter()
                .any(|&(from, to)| from <= begins && begins < to)
    };
    let mut by_bytes: Vec<(u64, usize)> = Vec::new();
    let alive = textures();
    for &key in alive.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`by_address::leave`).
        let r = unsafe { &*(key as *const Resource) };
        let begins = r.data() as usize;
        let place = usize::from(!in_pool(r));
        let pooled = place == 0;
        let kind = kind_of(r.desc.flags);
        let side = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        if pooled {
            let made_bytes = side.as_ref().map_or(0, |(copy, _)| copy.bytes);
            found.pool_objects.push((
                begins,
                begins + title_bytes(&r.desc) as usize,
                made_bytes,
                kind,
            ));
        }
        let Some((copy, twin)) = side.as_ref() else {
            let memory = title_bytes(&r.desc);
            found.totals[UNMADE] += 1;
            found.totals[UNMADE + 1] += memory;
            let [count, bytes] = &mut found.without_copy[place];
            *count += 1;
            *bytes += memory;
            continue;
        };
        let colour_bytes = twin.as_ref().map_or(0, |t| t.colour.bytes);
        let slot = if copy.filled { FILLED } else { GPU_WRITTEN };
        found.totals[slot] += 1;
        found.totals[slot + 1] += copy.bytes + colour_bytes;
        found.totals[TWIN_BYTES] += colour_bytes;
        let placed = r.host.placed();
        if placed {
            found.totals[PLACED_MADE] += 1;
        }
        if placed && copy.filled {
            placed_filled += 1;
            // Its first page: a texture's smallest mips lie there, and are
            // mapped first and unmapped last.
            if placed_filled.is_multiple_of(SAMPLED)
                && !crate::texture::committed(r.data().cast_const(), 1)
            {
                found.totals[UNMAPPED_BYTES] += copy.bytes * SAMPLED;
                if crate::host::references(&copy.texture) > 1 {
                    found.totals[SHOWN_BYTES] += copy.bytes * SAMPLED;
                }
            }
        }
        let [count, bytes] = &mut found.by_place[place][kind][size_class(copy.bytes)];
        *count += 1;
        *bytes += copy.bytes;
        by_bytes.push((copy.bytes, key));
        if pooled {
            found
                .pool_copies
                .push((begins, begins + title_bytes(&r.desc) as usize, copy.bytes));
        }
        if let Some(t) = twin {
            count_twins(&mut found.twin_totals, t);
        }
    }
    by_bytes.sort_unstable_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
    for &(bytes, key) in by_bytes.iter().take(LISTED) {
        // SAFETY: still under the table's lock, as in the walk above.
        let r = unsafe { &*(key as *const Resource) };
        let (wide, tall, layers, levels, format) = r.desc.brief();
        let begins = r.data() as usize;
        let twins = r
            .host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|(_, twin)| {
                twin.as_ref()
                    .map(|t| t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes))
            });
        let samples = match r.desc.sample_count {
            many if many > 1 => format!(" {many} samples"),
            _ => String::new(),
        };
        let twins = twins.map_or(String::new(), |t| {
            format!(" and twins {:.1} MiB", t as f64 / MIB)
        });
        let pool_place = if in_pool(r) {
            "in the alias pool"
        } else {
            "outside the alias pool"
        };
        let flags = r.desc.flags;
        let came = creation(key as This).words();
        let (copy_mib, title_mib) = (bytes as f64 / MIB, title_bytes(&r.desc) as f64 / MIB);
        found.biggest.push((
            bytes,
            format!(
                "{wide}x{tall}x{layers} {levels} mips f{format}{samples} flags {flags:#x}, {copy_mib:.1} MiB{twins} \
                 ({title_mib:.1} MiB of title memory), {came}, {pool_place} at {begins:#x}"
            ),
        ));
    }
    found
}

/// Adds depth texture twin `t` to the [`TextureCensus::twin_totals`] counts.
fn count_twins(twins: &mut [u64; 12], t: &Twin) {
    let colour_wanted = t.asked[0].load(Relaxed);
    let mut every_byte = t.colour.bytes;
    twins[0] += 1;
    twins[1] += t.colour.bytes;
    if colour_wanted {
        twins[6] += 1;
        twins[7] += t.colour.bytes;
    }
    let plane_wanted = t.plane.as_ref().is_some_and(|plane| {
        every_byte += plane.bytes;
        twins[2] += 1;
        twins[3] += plane.bytes;
        let asked_for = t.asked[1].load(Relaxed);
        if asked_for {
            twins[8] += 1;
            twins[9] += plane.bytes;
        }
        asked_for
    });
    if let Some(buffer) = &t.through {
        // Rounded up to 64 KiB, the way `crate::hostmem` counts a buffer.
        // SAFETY: asking a live resource for its description.
        let bytes = unsafe { buffer.GetDesc() }.Width.next_multiple_of(KIB_64);
        every_byte += bytes;
        twins[4] += 1;
        twins[5] += bytes;
    }
    if !colour_wanted && !plane_wanted {
        twins[10] += 1;
        twins[11] += every_byte;
    }
}
