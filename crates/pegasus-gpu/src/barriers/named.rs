//! A hook for the D3D12 debug layer's message 1417: "cannot be accessed
//! after a previous barrier specifies D3D12_BARRIER_SYNC_NONE as SyncAfter
//! in the same ExecuteCommandLists scope". `crate::host` reads the layer's
//! messages and passes on the textures it names; from then on the barriers
//! of each are logged, so that the sequence behind the next message can be
//! read beside it.
//!
//! (What it found: with `global_illumination_quality = ultra` the title
//! leaves seven trace-size textures UNDEFINED with SyncAfter NONE in one
//! list and takes them from UNDEFINED into unordered access in another,
//! both lists in one `ExecuteCommandLists` call of the host's.)

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use super::TextureBarrier;
use super::title::TextureEntry;

/// The textures named so far, each with the barriers logged of it.
pub(super) static NAMED: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
/// Whether any is named: until then a barrier costs one relaxed load here.
static FOLLOWING: AtomicBool = AtomicBool::new(false);
/// The most textures followed, and the most barriers logged of each.
const MOST_TEXTURES: usize = 64;
const NOTES_EACH: u32 = 48;

/// Returns `true` iff D3D12 debug message 1417 has named at least one texture to follow.
#[inline]
pub(super) fn is_following() -> bool {
    FOLLOWING.load(Ordering::Relaxed)
}

/// The debug layer's message 1417 names the host resource at `object`.
pub(crate) fn named_by_debug_layer(object: usize) {
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    let new = object != 0
        && named.len() < MOST_TEXTURES
        && !named.iter().any(|&(known, _)| known == object);
    if new {
        named.push((object, 0));
        FOLLOWING.store(true, Ordering::Relaxed);
        tracing::info!(
            resource = format_args!("{object:#018X}"),
            "barriers: debug message 1417 named this texture; its barriers from here on are logged"
        );
    }
}

/// Logs `barrier` if its texture is one message 1417 named and has notes
/// left. `whose` says where it comes from: "title" for an entry as the
/// title states it (the title's values in `entry`), "recorded" for each
/// texture barrier going into list `list_id`, the title's and the layer's.
pub(super) fn note(
    whose: &str,
    barrier: &TextureBarrier,
    entry: Option<&TextureEntry>,
    list_id: usize,
) {
    if !FOLLOWING.load(Ordering::Relaxed) {
        return;
    }
    let object = barrier.texture as usize;
    let counted = {
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        match named.iter_mut().find(|(known, _)| *known == object) {
            Some((_, notes)) if *notes < NOTES_EACH => {
                *notes += 1;
                true
            }
            _ => false,
        }
    };
    if !counted {
        return;
    }
    let title = entry.map(|e| (e.layouts, e.accesses, e.stages));
    let layouts = [barrier.layout_before, barrier.layout_after].map(|l| l as i32);
    tracing::info!(
        whose,
        resource = format_args!("{object:#018X}"),
        list = format_args!("{list_id:#x}"),
        sub = format_args!("{:x?}", barrier.range),
        layout = format_args!("{layouts:?}"),
        access = format_args!("{:x?}", [barrier.access_before, barrier.access_after]),
        sync = format_args!("{:x?}", [barrier.sync_before, barrier.sync_after]),
        title = format_args!("{title:x?}"),
        "barriers: a barrier of a texture message 1417 named"
    );
}
