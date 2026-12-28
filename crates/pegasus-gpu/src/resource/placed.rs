//! Textures the title places in its own memory and views without making a
//! resource object (device method 0x230: its streamed and interface
//! textures). They are known by address and description; the first draw that
//! reads one makes a resource at that address, kept for the run. This module
//! also answers what such a description means: its layout, bytes and host
//! description, and the first level a view of it shows.

use std::collections::BTreeMap;
#[cfg(feature = "diagnostics")]
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering::Relaxed;

use pegasus_formats::texture;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, ID3D12Resource};

use super::{
    BUFFER, MadeBy, RESOURCE_IIDS, ResourceDesc, ResourceDescV1, footprint, resource,
    texture_layout,
};
use crate::object::{S_OK, This};

/// A description given as the title's 14 words, read as one.
fn read_words(raw: &[u32; 14]) -> ResourceDesc {
    // SAFETY: the 14 words are the description's 56 bytes.
    unsafe { std::ptr::read_unaligned(raw.as_ptr().cast()) }
}

/// A texture description as words, `None` for a buffer's.
fn texture_words(raw: &[u32; 14]) -> Option<ResourceDesc> {
    Some(read_words(raw)).filter(|d| d.dimension != BUFFER)
}

/// The words of `raw` (a texture of `levels` levels) with its levels from
/// `first` on as a whole texture: width and height halved `first` times (to
/// 1 at least) and `first` fewer levels (1 at least).
pub(crate) fn placed_desc_from(raw: &[u32; 14], first: u32, levels: u32) -> [u32; 14] {
    let mut d = read_words(raw);
    d.width = 1.max(d.width >> first.min(63));
    d.height = 1.max(d.height >> first.min(31));
    d.mip_levels = levels.saturating_sub(first).clamp(1, 0xffff) as u16;
    let mut back: [u32; 14] = [0; 14];
    // SAFETY: 56 bytes written into the 14 words.
    unsafe { std::ptr::write_unaligned(back.as_mut_ptr().cast(), d) };
    back
}

/// The console layout of plane 0 of the texture `raw` describes; `None` for
/// a buffer or a description the layout library does not know.
pub(crate) fn placed_layout(raw: &[u32; 14]) -> Option<texture::Layout> {
    let laid = texture_layout(&texture_words(raw)?)?;
    laid.planes.first().map(|plane| plane.layout.clone())
}

/// The description [`placed_host_texture`] makes the host texture of `raw`
/// with; `None` for a buffer. The host texture's subresources and their
/// footprints follow from it alone.
pub(crate) fn placed_host_desc(raw: &[u32; 14]) -> Option<D3D12_RESOURCE_DESC> {
    let for_host = super::host_desc(&texture_words(raw)?);
    // SAFETY: our description is laid out as `D3D12_RESOURCE_DESC` (same
    // fields, checked size).
    Some(unsafe { std::ptr::read(std::ptr::from_ref(&for_host).cast()) })
}

/// A host texture in the copy destination state for a texture the title
/// placed in its memory, described by `raw`.
pub(crate) fn placed_host_texture(raw: &[u32; 14]) -> Option<ID3D12Resource> {
    const COPY_DEST: u32 = 0x400;
    super::host_texture(&read_words(raw), COPY_DEST, std::ptr::null(), None, 0).map(|made| made.0)
}

/// A host texture in `D3D12_RESOURCE_STATE_COMMON` (`0`) for DirectStorage GPU DMA
/// (`DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION` requires `COMMON` initial state).
pub(crate) fn placed_host_texture_common(raw: &[u32; 14]) -> Option<ID3D12Resource> {
    const COMMON: u32 = 0;
    super::host_texture(&read_words(raw), COMMON, std::ptr::null(), None, 0).map(|made| made.0)
}

/// The bytes of title memory the texture `raw` describes takes where the
/// title placed it; `None` for a buffer and for a description of no size.
pub(crate) fn placed_bytes(raw: &[u32; 14]) -> Option<u64> {
    footprint(&texture_words(raw)?).map(|taken| taken.size)
}

/// `raw` as a key: words 1 and 13 are padding (after the dimension, and at
/// the end) where the title leaves whatever its stack held, so two views of
/// one texture may differ there alone.
pub(crate) fn placed_desc_key(raw: &[u32; 14]) -> [u32; 14] {
    let mut key = *raw;
    for padding in [1, 13] {
        key[padding] = 0;
    }
    key
}

/// The bytes of title memory the levels from `first` on of the texture `raw`
/// describes take where the title placed it. A title that streams textures
/// describes every level and has memory only for those streamed in, which a
/// view shows: the title puts the next texture right behind a 1024x1024 one
/// of which 128x128 is there. (Taken at the whole description's size, such a
/// texture lay over its neighbours: 109,638 views were taken for stale in 8
/// minutes and showed nothing from then on, and 700 KB were read for the
/// 12 KB there.)
pub(crate) fn placed_bytes_from(raw: &[u32; 14], first: u32) -> Option<u64> {
    let all = placed_bytes(raw);
    let Some(d) = texture_words(raw).filter(|_| first > 0) else {
        return all;
    };
    let all = all?;
    match texture_layout(&d).filter(|laid| laid.planes.len() == 1) {
        Some(laid) => Some(
            laid.planes[0]
                .layout
                .bytes_from(first)
                .next_multiple_of(laid.alignment.max(1))
                .min(all),
        ),
        None => Some(all),
    }
}

/// The first level a view of a placed texture shows. Every view kind with
/// levels keeps it in word 4 (2D, 2D array, 3D, cube, cube array: kinds 4, 5,
/// 8, 9 and 10), and the title's rewrite after a level swap
/// (`desc_rewrite_texture_srv_mip_range`, 0x144ECC510) writes it into each,
/// a 2D array view also for a texture of one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    let has_levels = |kind: u32| matches!(kind, 4 | 5 | 8..=10);
    match view.get(1..5) {
        Some(&[kind, _, _, level]) if has_levels(kind) => level.min(15),
        _ => 0,
    }
}

/// The placed textures made so far, by address and keyed description
/// ([`placed_desc_key`]): the resource made for each. Entries stay for the
/// run (views and lists name the address), so a resource found here stays
/// valid.
static PLACED: Mutex<BTreeMap<(u64, [u32; 14]), usize>> = Mutex::new(BTreeMap::new());

/// The resources made for textures placed at `at`, in the order of their
/// keyed descriptions.
pub(super) fn placed_at(at: u64) -> Vec<usize> {
    let placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    placed
        .range((at, [0; 14])..=(at, [u32::MAX; 14]))
        .map(|(_, &made)| made)
        .collect()
}

/// How many placed textures have a resource of ours (never released), for
/// the memory lines.
pub(crate) fn placed_textures() -> u64 {
    PLACED.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Diagnostics: the descriptions asked for with padding set, as asked, and
/// per keyed description how many different paddings came with it. Every
/// value the title's stack ever held there gets an entry that never leaves;
/// only the memory line reads [`PADDING_TWINS`].
#[cfg(feature = "diagnostics")]
static PADDINGS: Mutex<Option<(HashSet<(u64, [u32; 14])>, HashMap<(u64, [u32; 14]), u32>)>> =
    Mutex::new(None);

/// Diagnostics: placed textures asked for again with other padding: each was
/// a second resource and host copy while the padding was part of the key.
#[cfg(feature = "diagnostics")]
static PADDING_TWINS: AtomicU64 = AtomicU64::new(0);

/// See [`PADDING_TWINS`]; read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PADDING_TWINS.load(Relaxed)
}

/// Diagnostics: counts `raw`'s padding if it is new for its texture.
#[cfg(feature = "diagnostics")]
fn count_padding(at: u64, raw: &[u32; 14], key: [u32; 14]) {
    if *raw == key {
        return;
    }
    let mut guard = PADDINGS.lock().unwrap_or_else(|e| e.into_inner());
    let (asked, per_texture) = guard.get_or_insert_with(Default::default);
    if !asked.insert((at, *raw)) {
        return;
    }
    let kinds = per_texture.entry((at, key)).or_default();
    *kinds += 1;
    if *kinds > 1 {
        PADDING_TWINS.fetch_add(1, Relaxed);
    }
}

/// `PEGASUS_TEXTURE_AT_CACHE`: whether a value turns the per-thread cache
/// of [`texture_at`] on (`1`, `on`, `true`, `yes`, in any case, spaces
/// around ignored). Off by default.
fn cache_wanted(value: Option<&str>) -> bool {
    let Some(value) = value.map(str::trim) else {
        return false;
    };
    ["1", "on", "true", "yes"]
        .iter()
        .any(|on| on.eq_ignore_ascii_case(value))
}

fn cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cache_wanted(std::env::var("PEGASUS_TEXTURE_AT_CACHE").ok().as_deref());
        if on {
            tracing::info!("resource: PEGASUS_TEXTURE_AT_CACHE=1, each recording thread keeps its own texture_at answers");
        }
        on
    })
}

/// Entries a thread's cache holds before it starts again empty.
const CACHE_LIMIT: usize = 16_384;

/// What [`RecentPlaced::find_or`] gives: the resource made, as a number.
type Found = Option<usize>;

/// A thread's recent answers of [`texture_at`], by address and keyed
/// description. Safe to keep because [`PLACED`] never drops an entry.
struct RecentPlaced {
    answers: crate::host::FastMap<(u64, [u32; 14]), usize>,
    cap: usize,
}

impl RecentPlaced {
    fn new(limit: usize) -> Self {
        Self {
            answers: Default::default(),
            cap: limit,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.answers.len()
    }

    /// The answer for (`at`, `key`): a kept one, else what `make` finds,
    /// kept when it found one. A full cache starts again empty.
    fn find_or(
        &mut self,
        at: u64,
        keyed: [u32; 14],
        make: impl FnOnce(u64, &[u32; 14]) -> Option<usize>,
    ) -> Found {
        let key = keyed;
        if let Some(&kept) = self.answers.get(&(at, key)) {
            return Some(kept);
        }
        let found = make(at, &key)?;
        if self.answers.len() >= self.cap {
            self.answers.clear();
        }
        self.answers.insert((at, key), found);
        Some(found)
    }
}

/// The resource for the texture placed at `at` that `raw` describes, made
/// on first use. With `PEGASUS_TEXTURE_AT_CACHE=1` each recording thread
/// keeps its answers, so repeated draws need not lock [`PLACED`] and search
/// its keys of 15 words.
pub(crate) fn texture_at(at: u64, raw: &[u32; 14]) -> Option<This> {
    let key = placed_desc_key(raw);
    #[cfg(feature = "diagnostics")]
    count_padding(at, raw, key);
    if !cache_on() {
        return made_at(at, &key);
    }
    thread_local! {
        static RECENT: std::cell::RefCell<RecentPlaced> = std::cell::RefCell::new(RecentPlaced::new(CACHE_LIMIT));
    }
    let found = RECENT.with(|recent| {
        recent
            .borrow_mut()
            .find_or(at, key, |a, k| made_at(a, k).map(|r| r as usize))
    });
    found.map(|r| r as This)
}

/// [`texture_at`] from [`PLACED`], for a keyed description.
fn made_at(at: u64, key: &[u32; 14]) -> Option<This> {
    let mut placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&known) = placed.get(&(at, *key)) {
        return Some(known as This);
    }
    let d = texture_words(key)?;
    let mut placed_one: This = std::ptr::null();
    let asked = ResourceDescV1::from_desc(d);
    if super::create_at_address(
        std::ptr::null(),
        at,
        &asked,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut placed_one,
    ) != S_OK
    {
        return None;
    }
    placed.insert((at, *key), placed_one as usize);
    crate::texture::placed_in_host_written(at, key);
    let host_side = &resource(placed_one).host;
    host_side.mark_placed();
    // A view placed over the memory of the title's own texture placed_one there
    // shows what that placed_one's events put there, and so does this texture's
    // host copy.
    if super::fills(&d) && over_evented_object(at, placed_one) {
        host_side.mark_evented();
        crate::texevents::object_created(placed_one, MadeBy::PlacedView);
    }
    Some(placed_one)
}

/// Whether a texture placed_one of the title's at `at`, whose events are
/// followed, takes at least the memory of `placed_one`.
fn over_evented_object(at: u64, made: This) -> bool {
    super::any_addressed_at(at, |obj| {
        let o = obj as This;
        super::evented(o)
            && footprint(&resource(o).desc).is_some_and(|taken| super::within(made, taken.size))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_switch_reads_the_environment_value() {
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("FALSE"),
            Some(" no "),
            Some("invalid"),
        ] {
            assert!(!cache_wanted(off), "{off:?}");
        }
        for on in ["1", "on", "TRUE", " yes "] {
            assert!(cache_wanted(Some(on)), "{on}");
        }
    }

    #[test]
    fn thread_cache_keys_without_padding_keeps_no_misses_and_stays_bounded() {
        let mut recent = RecentPlaced::new(2);
        let mut asked = [0u32; 14];
        asked[0] = 3;
        // Padding, which the key drops.
        (asked[1], asked[13]) = (0xDEAD_BEEF, 0xCAFE_BABE);
        let mut padded_otherwise = asked;
        (padded_otherwise[1], padded_otherwise[13]) = (0x1111_2222, 0x3333_4444);
        let first = placed_desc_key(&asked);
        assert_eq!(first, placed_desc_key(&padded_otherwise));
        let (mut second, mut third) = (first, first);
        second[2] = 1024;
        third[2] = 2048;

        let made = std::cell::Cell::new(0u32);
        let ask = |recent: &mut RecentPlaced, at: u64, key: [u32; 14], answer: Option<usize>| {
            recent.find_or(at, key, |_, _| {
                made.set(made.get() + 1);
                answer
            })
        };
        assert_eq!(ask(&mut recent, 0x1000, first, Some(0xA001)), Some(0xA001));
        assert_eq!(made.get(), 1);
        // The same key with other padding: kept, nothing made.
        let same_key = placed_desc_key(&padded_otherwise);
        let still_first = ask(&mut recent, 0x1000, same_key, Some(0xBAD0));
        assert_eq!(still_first, Some(0xA001));
        assert_eq!(made.get(), 1);
        // Nothing found is never kept.
        assert_eq!(ask(&mut recent, 0x2000, first, None), None);
        assert_eq!(ask(&mut recent, 0x2000, first, None), None);
        assert_eq!(made.get(), 3);
        // A second entry fills it; a third starts it again.
        assert_eq!(ask(&mut recent, 0x1000, second, Some(0xB002)), Some(0xB002));
        assert_eq!(recent.len(), 2);
        assert_eq!(ask(&mut recent, 0x1000, third, Some(0xC003)), Some(0xC003));
        assert_eq!(recent.len(), 1);
        assert_eq!(made.get(), 5);
    }
}
