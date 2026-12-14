//! The diagnostics report's ray tracing lines (`crate::copystat` calls [`report`] with the
//! frames since the last report). Every count is shown per frame unless it says otherwise.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pegasus_shader::emit::sites;

use super::POSITION_COUNTS_AT;
use super::device::{COUNTS_DWORDS, made};
use super::hits::{
    LEAVES_SINCE, LEAVES_TOTAL, Leaf, MISMATCHED, MISMATCHED_KEPT, TRANSFORM_CHECKS,
    TransformCheck, samples,
};
use super::memory::{block_counts, slab_counts};
use super::pool::pool_book;
use super::slots::heap_counts;
use super::tallies::{
    Bound, Counted, CountedSince, MET_AT_OPEN, Positions, Rejection, SCRATCH_PEAK, TABLES_MADE,
    TIER, take_unbuilt,
};
use crate::sparse::Purpose;

/// The counters buffer as it was at the last report.
static PREVIOUS_COUNTS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// The title's failed structure allocations at the last report.
static FAILURES_BEFORE: AtomicU64 = AtomicU64::new(0);

const MB: f64 = (1 << 20) as f64;

/// "none" for an empty list, else the items joined by `separator`.
fn listing(items: &[String], separator: &str) -> String {
    if items.is_empty() {
        String::from("none")
    } else {
        items.join(separator)
    }
}

pub(crate) fn report(frame_count: f64) {
    let events = CountedSince::drain();
    let (refused, zeroed) = Rejection::drain();
    let (by_program, declared) = Bound::drain();
    let rate = |event: Counted| events.of(event) as f64 / frame_count;
    let tier = TIER.load(Relaxed);
    let tier_text = format!("{}.{}", tier / 10, tier % 10);
    let Some(setup) = made() else {
        let hooked = crate::bvh::hooked();
        let console = rate(Counted::PrebuildConsole);
        tracing::debug!(
            "  host ray tracing: not running (builder hooked {hooked}, tier {tier_text}); prebuilds the console library answered {console:.2}"
        );
        return;
    };
    let (alive, alive_bytes, alive_tops) =
        super::records::map_read()
            .as_ref()
            .map_or((0, 0, 0), |records| {
                records
                    .values()
                    .fold((0usize, 0u64, 0usize), |(n, bytes, tops), s| {
                        (n + 1, bytes + s.bytes, tops + usize::from(s.is_top))
                    })
            });
    let refusals: Vec<String> = Rejection::ALL
        .iter()
        .filter(|r| refused[r.index()] != 0)
        .map(|r| {
            format!(
                "{} {:.2}",
                r.name(),
                refused[r.index()] as f64 / frame_count
            )
        })
        .collect();

    // SAFETY: the counters buffer's persistent mapping of COUNTS_DWORDS dwords; shaders may add
    // to it while it is copied, so a count can be one behind.
    let current: Vec<u32> = unsafe {
        std::slice::from_raw_parts(setup.counts_map as *const u32, COUNTS_DWORDS as usize)
    }
    .to_vec();
    let delta: Vec<u32> = {
        let mut previous = PREVIOUS_COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        previous.resize(current.len(), 0);
        let delta = current
            .iter()
            .zip(previous.iter())
            .map(|(n, p)| n.wrapping_sub(*p))
            .collect();
        *previous = current;
        delta
    };
    let unnamed_instances = f64::from(delta[sites::RT_COUNTS as usize]) / frame_count;
    let leaves_since = LEAVES_SINCE.drain();
    let leaves_total = LEAVES_TOTAL.peek();
    let leaf = |what: Leaf| {
        let (since, total) = (
            leaves_since[what as usize] as f64 / frame_count,
            leaves_total[what as usize],
        );
        format!("{since:.1} ({total})")
    };
    let differing = |counts: &[u64; 8]| {
        counts[Leaf::OpaqueLeafOnly as usize] + counts[Leaf::OpaqueGeometryOnly as usize]
    };
    tracing::debug!(
        "  host ray tracing (tier {tier_text}): builds {:.2}, updates {:.2}, top-level builds {:.2} (bottom-level tables made \
         {:.2}), rehydrates {:.2}, copies {:.2}, rehydrates into the range of the structure they replace {:.2}, packed \
         index buffers decoded {:.2}, quantised geometries decoded {:.2} ({:.0} vertices); updates without a structure \
         (built in full) {:.2}, copies without a source {:.2}; refused: {}; instances naming no host structure {:.1}; \
         structures alive {alive} ({alive_tops} top levels, {:.1} MB); the layer's own scratch at most {:.1} MB a call; \
         frees of a structure {:.2}, of other memory {:.2}; no buffer {:.2}, no host list {:.2}; rehydrated leaves' \
         opaque bit against their geometry (per frame, total since the start): structures read {}, leaves {}, opaque {}, \
         differing {:.1} ({}), of which opaque only as a leaf {} and only as a geometry {}, naming no geometry {}; \
         structures not read: unreadable {}, in memory the card owns {}",
        rate(Counted::Built),
        rate(Counted::Updated),
        rate(Counted::TopBuilt),
        TABLES_MADE.swap(0, Relaxed) as f64 / frame_count,
        rate(Counted::Rehydrated),
        rate(Counted::StructureCopied),
        rate(Counted::RehydrateInPlace),
        rate(Counted::IndicesDecoded),
        rate(Counted::PositionsDecoded),
        rate(Counted::PositionVertices),
        rate(Counted::UpdateWithoutSource),
        rate(Counted::CopyWithoutSource),
        listing(&refusals, ", "),
        unnamed_instances,
        alive_bytes as f64 / MB,
        SCRATCH_PEAK.load(Relaxed) as f64 / MB,
        rate(Counted::FreedStructure),
        rate(Counted::FreedOther),
        rate(Counted::OutOfMemory),
        rate(Counted::NoList),
        leaf(Leaf::StructuresRead),
        leaf(Leaf::Leaves),
        leaf(Leaf::Opaque),
        differing(&leaves_since) as f64 / frame_count,
        differing(&leaves_total),
        leaf(Leaf::OpaqueLeafOnly),
        leaf(Leaf::OpaqueGeometryOnly),
        leaf(Leaf::NoGeometry),
        leaf(Leaf::NotReadable),
        leaf(Leaf::InCardMemory),
    );

    let (leases, leased, slabs, slab_bytes, single) = slab_counts();
    tracing::debug!(
        "  host ray tracing, prebuilt structures: {leases} ranges held ({:.1} MB) in {slabs} slabs ({:.1} MB, {single} of \
         one structure); slabs made {:.2}, released {:.2}; structures ended with their streamed memory {:.2} (outside any \
         slab {:.2}); rehydrates where a structure stands {:.2}; top-level instances naming a structure that ended with \
         its memory {:.2} (expected 0)",
        leased as f64 / MB,
        slab_bytes as f64 / MB,
        rate(Counted::SlabsMade),
        rate(Counted::SlabsReleased),
        rate(Counted::EndedWithMemory),
        rate(Counted::EndedOutsideSlab),
        rate(Counted::RehydrateOver),
        rate(Counted::NamedEnded),
    );

    let checks = TRANSFORM_CHECKS.drain();
    let check = |c: TransformCheck| checks[c as usize] as f64 / frame_count;
    tracing::debug!(
        "  host ray tracing, geometry transforms: {:.1} placed in upload memory from the title's bytes at the call \
         ({:.1} KB); at the list's submission the same {:.1}, changed {:.1} (expected 0), unreadable {:.1}",
        rate(Counted::Transforms),
        rate(Counted::Transforms) * 48.0 / 1024.0,
        check(TransformCheck::Unchanged),
        check(TransformCheck::Changed),
        check(TransformCheck::NotReadable),
    );

    let [
        host_slots,
        empty_slots,
        remakes_queued,
        ran,
        unready,
        dispatches,
        none_shown,
    ] = heap_counts();
    tracing::debug!(
        "  host ray tracing, view-heap slots (totals since the start): showing a host top level {host_slots}, the empty \
         one {empty_slots}; written before the host side was ready {unready}; remakes remakes_queued {remakes_queued}, run {ran}; \
         dispatches of programs reading structures from the heap {dispatches}, with no slot showing one {none_shown}"
    );

    let mut unbuilt = take_unbuilt();
    unbuilt.sort_by_key(|(hash, dispatches)| (std::cmp::Reverse(*dispatches), hash.clone()));
    let walks: Vec<String> = unbuilt
        .iter()
        .map(|(hash, n)| format!("{hash} {:.2}", *n as f64 / frame_count))
        .collect();
    let megabytes = |event: Counted| events.of(event) as f64 / MB;
    let asked = events.of(Counted::SizeAsked);
    let answered = [
        Counted::SizeGiven,
        Counted::SizeUnflagged,
        Counted::SizeNoBuffer,
        Counted::SizeNoCopy,
    ]
    .map(|e| events.of(e));
    tracing::debug!(
        "  host ray tracing, the title's calls: builds {:.2}, rehydrates {:.2}, copies {:.2}; compactions {:.2} ({:.2} MB \
         to {:.2} MB over these frame_count), compacting copies made as clones because the source lacks ALLOW_COMPACTION {:.2} \
         or its size was not written yet {:.2}; updates whose previous update left another compacted size {:.2} (taken \
         as 0); copies of another mode {:.2}; compacted-size asks {:.2}: answered {:.2}, not answered because the \
         structure lacks ALLOW_COMPACTION {:.2}, no post-build buffer {:.2}, no readable destination {:.2}, no host \
         structure {:.2}; asks of another type {:.2}; dispatches of programs walking structures nothing builds: {}",
        rate(Counted::BuildCalls),
        rate(Counted::RehydrateCalls),
        rate(Counted::CopyCalls),
        rate(Counted::Compacted),
        megabytes(Counted::CompactedFromBytes),
        megabytes(Counted::CompactedToBytes),
        rate(Counted::CompactUnflagged),
        rate(Counted::CompactUnread),
        rate(Counted::UpdateResized),
        rate(Counted::CopyOtherMode),
        rate(Counted::SizeAsked),
        rate(Counted::SizeGiven),
        rate(Counted::SizeUnflagged),
        rate(Counted::SizeNoBuffer),
        rate(Counted::SizeNoCopy),
        asked.saturating_sub(answered.iter().sum()) as f64 / frame_count,
        rate(Counted::SizeOtherType),
        listing(&walks, ", "),
    );

    let zero_answers: Vec<String> = Rejection::ALL
        .iter()
        .filter(|r| zeroed[r.index()] != 0)
        .map(|r| format!("{} {:.2}", r.name(), zeroed[r.index()] as f64 / frame_count))
        .collect();
    tracing::debug!(
        "  host ray tracing, the title's prebuilds: answered with host sizes for bottom levels {:.2} and top levels {:.2}; \
         answered 0 (nothing is allocated or built): {}; by the console library {:.2}; with a stream description {:.2}",
        rate(Counted::PrebuildBottom),
        rate(Counted::PrebuildTop),
        listing(&zero_answers, ", "),
        rate(Counted::PrebuildConsole),
        rate(Counted::PrebuildStream),
    );

    let (arena_blocks, arena_bytes, other_blocks, other_bytes) = block_counts();
    let failures = crate::bvh::alloc_failures().map(|total| {
        let since = total.saturating_sub(FAILURES_BEFORE.swap(total, Relaxed));
        format!(
            "{:.2} ({total} since the start)",
            since as f64 / frame_count
        )
    });
    tracing::debug!(
        "  host ray tracing, the title's structure memory (host buffers named by card address): arena blocks \
         {arena_blocks} ({:.1} MB), other blocks (top levels, cube, quad) {other_blocks} ({:.1} MB); blocks made {:.2}, \
         released {:.2}, left to the title's function for want of a buffer {:.2}; builds and copies refused as larger \
         than the title's range {:.2} (expected 0) or outside any handed-out range {:.2}; frees of neither an arena \
         range nor a block {:.2}; buffers set aside for overlapping streamed memory {:.2}, overlapping it when it was \
         reserved {} (expected 0); the title's failed allocations {}; builds refused for their scratch: none named \
         {:.2}, not card memory {:.2}, shorter than the host needs {:.2}, not on 256 bytes {:.2} (all expected 0)",
        arena_bytes as f64 / MB,
        other_bytes as f64 / MB,
        rate(Counted::BlocksMade),
        rate(Counted::BlocksReleased),
        rate(Counted::BlocksByTitle),
        rate(Counted::TooLarge),
        rate(Counted::Unplaced),
        rate(Counted::FreedNeither),
        rate(Counted::SetAside),
        MET_AT_OPEN.load(Relaxed),
        failures.unwrap_or_else(|| "not known for this build".to_owned()),
        rate(Counted::ScratchNone),
        rate(Counted::ScratchNotOwned),
        rate(Counted::ScratchShort),
        rate(Counted::ScratchUnaligned),
    );

    let reserved_kinds = [
        (Purpose::Positions, "the positions' pool"),
        (Purpose::Structures, "the title's structure memory blocks"),
    ];
    for (class, what) in reserved_kinds {
        let mapped = crate::sparse::counts(class);
        tracing::debug!(
            "  host ray tracing, {what} as reserved buffers mapped where used (tiled resources tier {}): {} buffers \
             ({:.1} MB reserved, {:.1} MB backed, {} chunks mapped); chunks mapped {:.2}, unmapped {:.2}; since the start, \
             spans refused for want of heap memory {} (expected 0), buffers made whole instead {}",
            mapped.tiled_tier,
            mapped.live_buffers,
            mapped.reserved_bytes as f64 / MB,
            mapped.held_bytes as f64 / MB,
            mapped.mapped_chunks,
            mapped.chunk_maps as f64 / frame_count,
            mapped.chunk_unmaps as f64 / frame_count,
            mapped.refused_spans,
            mapped.whole_buffers,
        );
    }

    positions_line(frame_count, &delta);

    let omm = super::omm::telemetry();
    tracing::debug!(
        "  host ray tracing, DXR 1.2 OMM & Tier-0 FORCE_OPAQUE (totals): omm_arrays_built {}, \
         omm_tris_baked {}, omm_reused_refits {}, omm_special_opaque {}, omm_special_transparent {}, \
         omm_unknown_fallback {}, omm_skipped_nonalpha {}, omm_skipped_shadowcard {}, \
         omm_skipped_multimat {}, omm_skipped_lowmip {}, force_opaque_promoted {}, \
         static_upgrades {}, plain_reverts {}, evictions {}, omm_vram_mb {:.1}",
        omm.omm_arrays_built,
        omm.omm_tris_baked,
        omm.omm_reused_refits,
        omm.omm_special_opaque,
        omm.omm_special_transparent,
        omm.omm_unknown_fallback,
        omm.omm_skipped_nonalpha,
        omm.omm_skipped_shadowcard,
        omm.omm_skipped_multimat,
        omm.omm_skipped_lowmip,
        omm.force_opaque_promoted,
        omm.static_upgrades,
        omm.plain_reverts,
        omm.evictions,
        omm.omm_vram_bytes as f64 / MB,
    );

    {
        let mut mismatched = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let (lines, said) = &mut *mismatched;
        if lines.len() > *said {
            tracing::debug!(
                "  host ray tracing, rehydrated structures whose leaves' opaque bit disagrees with their geometry (the \
                 first {MISMATCHED_KEPT}):\n{}",
                lines[*said..].join("\n")
            );
            *said = lines.len();
        }
    }

    let mut program_lines = Vec::new();
    let mut sample_lines = Vec::new();
    for (program_index, bindings) in by_program.iter().enumerate() {
        let Some(hash) = sites::program_hash(program_index) else {
            break;
        };
        let mut site_lines = Vec::new();
        for s in 0..sites::sites_listed() {
            let Some((owner, site, of, entry)) = sites::counter_site(s) else {
                break;
            };
            if owner != hash || !sites::has_body(s) {
                continue;
            }
            // A site's four counters: lanes traced, candidates, commits, committed hits.
            let count = |which: usize| delta.get(4 * s + which).copied().unwrap_or(0);
            let Some(lanes) = Some(count(0)).filter(|&n| n != 0) else {
                continue;
            };
            // Numbered from 1 as the design numbers them.
            let number = site + 1;
            let label = format!("site {number} of {of} (E {entry:#x})");
            let share = |which: usize| f64::from(count(which)) / f64::from(lanes);
            site_lines.push(format!(
                "{label} (candidate body): {lanes} lanes traced, {} candidates ({:.2} a lane), {} commits ({:.2} a lane), \
                 committed hits {:.2}%",
                count(1),
                share(1),
                count(2),
                share(2),
                100.0 * share(3)
            ));
            let view = sites::view_slot(s as u32).unwrap_or(0) as usize;
            sample_lines.extend(samples(
                setup.counts_map as *mut u32,
                program_index,
                hash,
                s,
                view,
                &label,
            ));
        }
        if bindings.iter().all(|&n| n == 0) && site_lines.is_empty() {
            continue;
        }
        let bound = |b: Bound| bindings[b as usize] as f64 / frame_count;
        program_lines.push(format!(
            "{hash:016x}: views bound to a host top level {:.2}, to the empty one {:.2}, dispatches dropped before the host \
             side was ready {:.2}, bound with its walks {:.2}; sites with a candidate body (lanes over these frame_count): {}",
            bound(Bound::Host),
            bound(Bound::Empty),
            bound(Bound::DroppedUnready),
            bound(Bound::Walks),
            listing(&site_lines, "; ")
        ));
    }
    for (hash, bindings) in &declared {
        let bound = |b: Bound| bindings[b as usize] as f64 / frame_count;
        program_lines.push(format!(
            "{hash}: (replacement with declared structure views) views bound to a host top level {:.2}, to the empty one \
             {:.2}, dispatches dropped before the host side was ready {:.2}",
            bound(Bound::Host),
            bound(Bound::Empty),
            bound(Bound::DroppedUnready),
        ));
    }
    tracing::debug!(
        "  host ray tracing, query programs: {}",
        listing(&program_lines, " | ")
    );
    if !sample_lines.is_empty() {
        tracing::debug!(
            "  host ray tracing, committed hits' samples (lanes since the last report):\n{}",
            sample_lines.join("\n")
        );
    }
}

/// The positions' line: the pool, the copies and arrays in it, what was written, and what a
/// replacement reading positions counted (`delta`: the counters buffer since the last report).
fn positions_line(frame_count: f64, delta: &[u32]) {
    let written = Positions::drain();
    let rate = |p: Positions| written[p as usize] as f64 / frame_count;
    let pool = pool_book().as_ref().map(|p| {
        (
            p.size,
            p.used,
            p.most,
            p.copies,
            p.copy_bytes,
            p.triangles,
            p.arrays,
            p.array_bytes,
        )
    });
    let Some((size, used, most, copies, copy_bytes, triangles, arrays, array_bytes)) = pool else {
        return;
    };
    let counted = |i: u32| {
        f64::from(
            delta
                .get((POSITION_COUNTS_AT + i) as usize)
                .copied()
                .unwrap_or(0),
        ) / frame_count
    };
    let per_block: Vec<String> = ["site 1", "sites 2 and 5", "site 3", "sites 4 and 6"]
        .iter()
        .zip((0u32..).step_by(3))
        .map(|(name, at)| {
            format!(
                "{name}: lanes {:.0}, with positions {:.0}, zero-length normals {:.0}",
                counted(at),
                counted(at + 1),
                counted(at + 2)
            )
        })
        .collect();
    tracing::debug!(
        "  host ray tracing, vertex positions: pool {:.0} MB, {:.1} MB in use, at most {:.1} MB; copies alive {copies} \
         ({:.1} MB, {triangles} triangles), instance arrays alive {arrays} ({:.2} MB); copies written {:.2} (into their \
         own range again {:.2}) with {:.0} triangles, copies of a copy {:.2}, copies refused for room {:.2}, instance \
         arrays written {:.2}, arrays refused for room (no host top level) {:.2}, arrays moved for a top level that had \
         one {:.2} (expected 0); instances whose bottom level has a copy {:.1}, whose bottom level has none {:.1}; read \
         by replacements, lanes: {}; at the facing test {:.0}, passing it {:.0}",
        size as f64 / MB,
        used as f64 / MB,
        most as f64 / MB,
        copy_bytes as f64 / MB,
        array_bytes as f64 / MB,
        rate(Positions::CopiesWritten),
        rate(Positions::CopiesInPlace),
        rate(Positions::CopiedTriangles),
        rate(Positions::CopiesCopied),
        rate(Positions::CopiesRefused),
        rate(Positions::ArraysWritten),
        rate(Positions::ArraysRefused),
        rate(Positions::ArraysMoved),
        rate(Positions::InstancesWithCopy),
        rate(Positions::InstancesWithoutCopy),
        per_block.join("; "),
        counted(12),
        counted(13),
    );
}
