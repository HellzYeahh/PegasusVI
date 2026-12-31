//! The two words of a record that name a view, and the table of views
//! behind them.
//!
//! A record's words are `i` and `generation` (the host keeps them as one
//! 64-bit key per slot). The top two bits of `generation` say what the
//! other 62 bits are: 0, entry `i` of the table at that generation;
//! [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a view of placed
//! memory, its address and its shape's number; [`MIP`], a view of a mip
//! handle (`crate::mips`), the handle's generation and index
//! ([`crate::mips::RECORD_BITS`], where the address would be) and its
//! shape's number.
//!
//! The table holds every distinct view in use that is not named whole. A
//! record names an entry and its generation, which survive titles copying
//! descriptors as bytes. A view of a resource lives as long as the resource:
//! at its release its entries are freed for reuse under a new generation,
//! so that records (and host slots made from them) naming the old one go
//! stale instead of naming whatever is made at that address next.
//!
//! Views of no resource object have nothing that releases them, and since
//! the title copies descriptors as bytes nothing says when the last record
//! naming one is gone: they were kept for the run. The title writes some
//! 14,000 constant buffer views a frame, each at the address its constants
//! have that frame: 2,450,139 entries after four minutes of play, 1,047 MB
//! with the index, and 11,000 more every second. So the two kinds that
//! carry an address are named whole ([`constant_words`], [`placed_words`])
//! and the table holds only what is bounded: views of resource objects
//! (freed with the resource), samplers (as many as there are sampler
//! states), and the shapes of placed views (their descriptions without the
//! address: as many as the title has kinds of textures and sizes of
//! buffers, however often it moves them).

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::View;

/// Where a record's kind begins in its generation word.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
pub(super) const CONSTANT: u32 = 1;
pub(super) const PLACED: u32 = 2;
pub(super) const MIP: u32 = 3;
/// The address bits of a constant buffer view named whole: any address a
/// program can have. Its size takes the 15 bits above.
pub(super) const CONSTANT_ADDRESS_BITS: u32 = 47;
/// The address bits of a placed view named whole: placed memory is title
/// memory, which lies below 1 TiB. Its shape's number takes the 22 bits
/// above.
pub(super) const PLACED_ADDRESS_BITS: u32 = 40;
/// How many shapes the numbers can name.
pub(super) const SHAPES: usize = 1 << (2 * 32 - 2 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered,
/// the resource description, and the view's words but the two that hold
/// the address (10 and 11).
pub(super) type Shape = (bool, [u32; 14], [u32; 14]);

/// Shapes per page of [`PAGES`].
pub(super) const SHAPE_PAGE: usize = 1024;

/// Shape storage indexed by shape number, split into pages that are created
/// when numbering first reaches them. Each shape is written exactly once,
/// with [`VIEWS`] locked, before any record can carry its number, and is
/// never modified afterwards, so readers look it up without a lock
/// ([`shape_at`]).
static PAGES: [OnceLock<Box<[OnceLock<Shape>]>>; SHAPES / SHAPE_PAGE] =
    [const { OnceLock::new() }; SHAPES / SHAPE_PAGE];

/// Looks up the shape stored under `number`.
fn shape_at(number: usize) -> Option<&'static Shape> {
    let (page_no, within) = (number / SHAPE_PAGE, number % SHAPE_PAGE);
    PAGES.get(page_no)?.get()?.get(within)?.get()
}

/// The places of [`NUMBERS`]: twice as many as shapes, so that a search
/// always meets an empty one.
const PLACES: usize = SHAPES * 2;

/// The shapes' numbers by the hash of their words ([`shape_hash`]), read
/// with no lock: from the place a hash begins at onwards, a shape's number
/// plus one, and 0 where the search ends. A place is stored once, under
/// [`VIEWS`]' lock, after its shape is in its page. (The shapes are as many
/// as the title has sizes of buffers bound by address, hundreds of
/// thousands in a session, and a thread's own list holds few: what it lacks
/// is found here, without a lock every recording thread would wait for.)
static NUMBERS: [AtomicU32; PLACES] = [const { AtomicU32::new(0) }; PLACES];

/// A shape's hash: its low bits place it in a thread's [`RECENT`], its high
/// bits in [`NUMBERS`].
#[inline]
pub(super) fn shape_hash(shape: &Shape) -> u64 {
    const ODD_A: u64 = 0x9E37_79B9_7F4A_7C15;
    const ODD_B: u64 = 0xBF58_476D_1CE4_E5B9;
    const ODD_C: u64 = 0x94D0_49BB_1331_11EB;
    let (unordered, resource, rest) = shape;
    let pair =
        |words: &[u32; 14], k: usize| u64::from(words[2 * k + 1]) << 32 | u64::from(words[2 * k]);
    let (mut left, mut right) = (ODD_A.wrapping_mul(u64::from(*unordered)), ODD_C);
    for k in 0..7 {
        left = ODD_A.wrapping_mul(left ^ pair(resource, k));
        right = ODD_B.wrapping_mul(right ^ pair(rest, k));
    }
    // A finishing mix of the two lanes.
    let mut mixed = right.rotate_left(31) ^ left;
    mixed = ODD_B.wrapping_mul(mixed ^ mixed >> 30);
    mixed = ODD_C.wrapping_mul(mixed ^ mixed >> 27);
    mixed ^ mixed >> 31
}

/// The number of `shape`, whose hash is `hash`, from [`NUMBERS`]; when it
/// has none, the empty place where its number goes.
fn number_indexed(shape: &Shape, hash: u64) -> Result<u32, usize> {
    const _: () = assert!(PLACES.is_power_of_two());
    let mut place = (hash >> (64 - PLACES.trailing_zeros())) as usize;
    loop {
        let held = NUMBERS[place].load(Ordering::Acquire);
        if held == 0 {
            return Err(place);
        }
        if shape_at(held as usize - 1) == Some(shape) {
            return Ok(held - 1);
        }
        place = (place + 1) & (PLACES - 1);
    }
}

/// Places of a thread's [`RECENT`].
pub(super) const SHAPE_NUMBERS_KEPT: usize = 512;

thread_local! {
    /// A small per-thread cache of recently numbered shapes, indexed by
    /// hash (storing the full 64-bit hash first so collisions reject in 1 compare
    /// without scanning 112 bytes of `Shape`).
    static RECENT: RefCell<Vec<Option<(u64, Shape, u32)>>> = const { RefCell::new(Vec::new()) };
}

/// Diagnostics: shapes numbered, by where the number came from: the
/// thread's own list, [`NUMBERS`], [`VIEWS`]' lock.
#[cfg(feature = "diagnostics")]
static NUMBERED_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics: the report's line of [`NUMBERED_BY`].
#[cfg(feature = "diagnostics")]
pub(crate) fn shapes_line(frame_count: f64) {
    let [recent, indexed, locked] = NUMBERED_BY
        .each_ref()
        .map(|n| n.swap(0, Ordering::Relaxed) as f64 / frame_count);
    tracing::debug!(
        "  shapes of placed views numbered per frame: {recent:.0} by the thread's recent ones, {indexed:.0} by the \
         index, {locked:.1} under the table's lock"
    );
}

/// The number of `shape` ([`Views::number`]): from the thread's recent ones
/// when there, else from [`NUMBERS`], and under [`VIEWS`]' lock only for a
/// shape that has none yet. `None` when the numbers are used up.
#[inline]
fn number_for(shape: Shape) -> Option<u32> {
    #[cfg(feature = "diagnostics")]
    let came = |from: usize| NUMBERED_BY[from].fetch_add(1, Ordering::Relaxed);
    let hash = shape_hash(&shape);
    let near = hash as usize % SHAPE_NUMBERS_KEPT;
    let recent = RECENT.with_borrow(|kept| match kept.get(near) {
        Some(Some((known_hash, known, number))) if *known_hash == hash && *known == shape => {
            Some(*number)
        }
        _ => None,
    });
    if let Some(number) = recent {
        #[cfg(feature = "diagnostics")]
        came(0);
        return Some(number);
    }
    let number = if let Ok(number) = number_indexed(&shape, hash) {
        #[cfg(feature = "diagnostics")]
        came(1);
        number
    } else {
        #[cfg(feature = "diagnostics")]
        came(2);
        lock_views().number(shape, hash)?
    };
    RECENT.with_borrow_mut(|cache| {
        // The cache is sized on a thread's first miss.
        if cache.is_empty() {
            cache.resize(SHAPE_NUMBERS_KEPT, None);
        }
        cache[near] = Some((hash, shape, number));
    });
    Some(number)
}

/// Diagnostics: views named whole since the start, constant buffer views
/// then views of placed memory (for the memory line; the recording threads
/// name tens of thousands a frame, so the counts are not shared by all of
/// them in release builds).
#[cfg(feature = "diagnostics")]
static NAMED_WHOLE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The two record words of `payload`, 62 bits, of kind `kind`.
pub(super) fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    let high = (payload >> 32) as u32;
    [payload as u32, high | kind << KIND_SHIFT]
}

/// The 62 bits two record words carry beside their kind.
pub(super) fn payload(i: u32, generation: u32) -> u64 {
    u64::from(i) | u64::from(generation & GENERATIONS) << 32
}

/// The size code a constant buffer view of `size` bytes is named with: the
/// bytes below 16 KiB, else a flag and units of 256 bytes below 4 MiB.
fn size_code(size: u32) -> Option<u64> {
    const SMALL: u32 = 1 << 14;
    if size < SMALL {
        return Some(u64::from(size));
    }
    let units = size / 256;
    (size.is_multiple_of(256) && units < SMALL).then(|| u64::from(SMALL | units))
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` when they cannot (an address past 47 bits, a
/// size that has no code): such a view is a table entry.
pub(super) fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >= 1 << CONSTANT_ADDRESS_BITS {
        return None;
    }
    let code = size_code(size)?;
    Some(kind_words(
        CONSTANT,
        address | code << CONSTANT_ADDRESS_BITS,
    ))
}

/// The constant buffer view [`constant_words`] named.
pub(super) fn constant_of(i: u32, generation: u32) -> View {
    let bits = payload(i, generation);
    let code = (bits >> CONSTANT_ADDRESS_BITS) as u32;
    let size = match code >> 14 {
        0 => code,
        _ => (code & 0x3fff) << 8,
    };
    View::Constant(bits & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// How many of a placed view's first ten words its dimension uses (the
/// rest are padding or the union's unused tail, which may hold whatever
/// the title's stack held and would make one view several shapes).
#[inline(always)]
fn used_words(unordered: bool, dimension: u32) -> usize {
    match (unordered, dimension) {
        // Unordered: buffer (word 9 is the tail's padding), 1D, 1D array,
        // 2D, 2D array, 3D.
        (true, 1) => 9,
        (true, 2) => 3,
        (true, 3) => 5,
        (true, 4) => 4,
        (true, 5) => 6,
        (true, 8) => 5,
        // Shader: buffer, 1D, 1D array, 2D, 2D array, 2D multisampled and
        // its array, 3D, cube, cube array, acceleration structure.
        (false, 1 | 3 | 10) => 9,
        (false, 2 | 8 | 9) => 7,
        (false, 4) => 8,
        (false, 6) => 4,
        (false, 7 | 11) => 6,
        // Any other: all ten.
        _ => 10,
    }
}

/// A placed view description with the words it does not use zeroed, so
/// that identical views are one [`Shape`]: past what its dimension uses,
/// the shader view's padding before its union (word 3), and the console's
/// trailing words (12 to 15), which the host never reads. The address
/// (words 10 and 11) is kept.
#[inline]
pub(super) fn normalize_placed_desc(is_uav: bool, desc: &[u32; 16]) -> [u32; 16] {
    let used = used_words(is_uav, desc[1]);
    let mut clean = [0u32; 16];
    clean[..used].copy_from_slice(&desc[..used]);
    // Only shader views have the pad word before the union.
    let pad_word = if is_uav { None } else { Some(3) };
    if let Some(pad) = pad_word {
        clean[pad] = 0;
    }
    clean[10..12].copy_from_slice(&desc[10..12]);
    clean
}

/// A placed view's shape and its address, for a `resource` and `desc` made
/// alike already (`crate::resource::placed_desc_key`, [`normalize_placed_desc`]).
#[inline]
fn split_normalized(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    let address = u64::from(desc[11]) << 32 | u64::from(desc[10]);
    ((unordered, *resource, rest), address)
}

/// A placed view's shape and its address.
pub(super) fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let keyed = crate::resource::placed_desc_key(resource);
    let cleaned = normalize_placed_desc(unordered, desc);
    split_normalized(unordered, &keyed, &cleaned)
}

/// The record words that name the view of placed memory at `address` of
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, address | u64::from(shape) << PLACED_ADDRESS_BITS)
}

/// The record words for a view of mip handle `mip` with shape number
/// `number`. The handle's [`crate::mips::RECORD_BITS`] bits take the place
/// a placed view's address would have.
fn mip_words(number: u32, mip: u64) -> [u32; 2] {
    const _: () = assert!(
        PLACED_ADDRESS_BITS == crate::mips::RECORD_BITS,
        "a mip handle's record bits must fill exactly the address field"
    );
    let payload_bits = crate::mips::to_record(mip) | u64::from(number) << PLACED_ADDRESS_BITS;
    kind_words(MIP, payload_bits)
}

/// Decodes record words written by [`placed_words`] or [`mip_words`] back
/// into the placed view they stand for.
fn placed_of(index: u32, generation_word: u32) -> Option<View> {
    let bits = payload(index, generation_word);
    let low = bits & ((1 << PLACED_ADDRESS_BITS) - 1);
    let address = match generation_word >> KIND_SHIFT {
        MIP => crate::mips::from_record(low),
        _ => low,
    };
    let (unordered, resource, rest) = *shape_at((bits >> PLACED_ADDRESS_BITS) as usize)?;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    desc[12..].copy_from_slice(&rest[10..]);
    Some(View::Placed(unordered, resource, desc))
}

/// The address in record words `i` and `generation`, if they name a view
/// of placed memory whole ([`placed_words`]).
pub(crate) fn placed_address(index: u32, generation_word: u32) -> Option<u64> {
    let whole_placed = generation_word >> KIND_SHIFT == PLACED;
    whole_placed.then(|| payload(index, generation_word) & ((1 << PLACED_ADDRESS_BITS) - 1))
}

/// How many table entries of views with no resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are used up,
/// every placed view written becomes such an entry: the oldest go first, so
/// that long sessions do not grow without bound.
/// `PEGASUS_OWNERLESS_VIEWS=<n>` keeps `n` (`0`: all).
fn ownerless_limit() -> usize {
    const DEFAULT_LIMIT: usize = 1 << 20;
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let asked = pegasus_core::env::var("PEGASUS_OWNERLESS_VIEWS").ok();
        asked
            .and_then(|text| text.trim().parse().ok())
            .unwrap_or(DEFAULT_LIMIT)
    })
}

/// The table of views (see the module's text).
pub(super) struct Views {
    /// Each entry's view and generation.
    pub(super) list: Vec<(View, u32)>,
    pub(super) index: BTreeMap<View, u32>,
    /// The entries naming each resource.
    pub(super) by_resource: BTreeMap<usize, Vec<u32>>,
    pub(super) free: Vec<u32>,
    /// Entries of views with no resource, oldest first ([`Views::entry`]): a
    /// placed view that does not fit a record becomes one, and nothing else
    /// ever frees it.
    pub(super) ownerless: VecDeque<(u32, u32)>,
    /// How many shapes of placed views are numbered ([`PAGES`], [`NUMBERS`]).
    pub(super) shapes_numbered: usize,
}

pub(super) static VIEWS: Mutex<Views> = Mutex::new(Views {
    list: Vec::new(),
    index: BTreeMap::new(),
    by_resource: BTreeMap::new(),
    free: Vec::new(),
    ownerless: VecDeque::new(),
    shapes_numbered: 0,
});

/// The table, locked.
fn lock_views() -> std::sync::MutexGuard<'static, Views> {
    VIEWS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// An entry's next generation, past `generation`: below the kind bits and
/// never 0.
fn next_generation(generation: u32) -> u32 {
    match (generation + 1) & GENERATIONS {
        0 => 1,
        next => next,
    }
}

/// Lock-free paged mirror of each global `VIEWS` table entry's current generation
/// (`4096` entries per page, up to `4,194,304` entries). Written exclusively under
/// the `VIEWS` mutex so `native_desc` direct copies can verify table-entry liveness
/// in one `AtomicU32::load(Acquire)` with zero lock contention.
const LIVE_GEN_PAGE_LEN: usize = 4096;
const LIVE_GEN_PAGES: usize = 1024;
static LIVE_GEN: [OnceLock<Box<[AtomicU32]>>; LIVE_GEN_PAGES] =
    [const { OnceLock::new() }; LIVE_GEN_PAGES];

#[inline]
fn set_live_gen(entry: u32, generation: u32) {
    let idx = entry as usize;
    let Some(slot) = LIVE_GEN.get(idx / LIVE_GEN_PAGE_LEN) else {
        return;
    };
    let page = slot.get_or_init(|| (0..LIVE_GEN_PAGE_LEN).map(|_| AtomicU32::new(0)).collect());
    page[idx & (LIVE_GEN_PAGE_LEN - 1)].store(generation, Ordering::Release);
}

/// Lock-free check that global view-table entry `index` still holds `generation_word`
/// (never ended by `forget` or ownerless eviction).
#[inline]
pub(crate) fn entry_generation_matches(index: u32, generation_word: u32) -> bool {
    if generation_word == 0 || (generation_word >> KIND_SHIFT) != 0 {
        return false;
    }
    let idx = index as usize;
    let Some(page) = LIVE_GEN
        .get(idx / LIVE_GEN_PAGE_LEN)
        .and_then(OnceLock::get)
    else {
        return false;
    };
    page[idx & (LIVE_GEN_PAGE_LEN - 1)].load(Ordering::Acquire) == generation_word
}

impl Views {
    /// The number of `shape`, numbered now if it has none; `None` when the
    /// numbers are used up (the view is a table entry then).
    fn number(&mut self, shape: Shape, hash: u64) -> Option<u32> {
        // Check again under the lock: another thread may have numbered this
        // shape after the caller's lock-free lookup.
        let empty = match number_indexed(&shape, hash) {
            Ok(number) => return Some(number),
            Err(empty) => empty,
        };
        if self.shapes_numbered == SHAPES {
            return None;
        }
        let number = self.shapes_numbered;
        let page = PAGES[number / SHAPE_PAGE].get_or_init(|| {
            std::iter::repeat_with(OnceLock::new)
                .take(SHAPE_PAGE)
                .collect()
        });
        let _ = page[number % SHAPE_PAGE].set(shape);
        self.shapes_numbered = number + 1;
        NUMBERS[empty].store(number as u32 + 1, Ordering::Release);
        Some(number as u32)
    }

    /// The record words of `view` as a table entry: its entry (new, or one
    /// freed, when the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept_with(view, ownerless_limit(), true)
    }

    /// [`Views::entry`], keeping at most `cap` entries of views with no
    /// resource (0: all of them).
    #[cfg(test)]
    pub(super) fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        self.entry_kept_with(view, cap, false)
    }

    fn entry_kept_with(&mut self, view: View, cap: usize, sync_global: bool) -> [u32; 2] {
        let no_owner =
            matches!(view, View::Constant(..) | View::Placed(..)) && view.resources() == [0; 2];
        let new = !self.index.contains_key(&view);
        let words = self.find_or_add(view);
        if sync_global {
            set_live_gen(words[0], words[1]);
        }
        if no_owner && new {
            let [entry, generation] = words;
            self.ownerless.push_back((entry, generation));
            while cap > 0 && self.ownerless.len() > cap {
                if let Some((oldest, generation)) = self.ownerless.pop_front() {
                    self.let_go(oldest, generation, sync_global);
                }
            }
        }
        words
    }

    /// Frees entry `i` if it still holds the view it held at `generation`
    /// (it may have been freed and given to another view since). A record
    /// naming that generation reads as no view from here on.
    fn let_go(&mut self, entry: u32, generation: u32, sync_global: bool) {
        let Some((view, now)) = self.list.get(entry as usize) else {
            return;
        };
        if *now != generation || self.index.get(view).copied() != Some(entry) {
            return;
        }
        let gone = view.clone();
        self.index.remove(&gone);
        let next = next_generation(generation);
        self.list[entry as usize].1 = next;
        if sync_global {
            set_live_gen(entry, 0);
        }
        self.free.push(entry);
    }

    /// `view`'s entry and generation, the view given an entry if it has
    /// none.
    fn find_or_add(&mut self, view: View) -> [u32; 2] {
        if let Some(&i) = self.index.get(&view) {
            return [i, self.list[i as usize].1];
        }
        let i = if let Some(reused) = self.free.pop() {
            self.list[reused as usize].0 = view.clone();
            reused
        } else {
            self.list.push((view.clone(), 1));
            (self.list.len() - 1) as u32
        };
        for owner in view.resources() {
            if owner != 0 {
                self.by_resource.entry(owner).or_default().push(i);
            }
        }
        self.index.insert(view, i);
        [i, self.list[i as usize].1]
    }
}

/// The record words of a placed view whole when it can be named so (a mip
/// handle or an address below 40 bits, with a shape number to spare).
fn placed_whole(shape: Shape, start: u64) -> Option<[u32; 2]> {
    if crate::mips::is_handle(start)
        && let Some(number) = number_for(shape)
    {
        return Some(mip_words(number, start));
    }
    if start >> PLACED_ADDRESS_BITS != 0 {
        return None;
    }
    let number = number_for(shape)?;
    #[cfg(feature = "diagnostics")]
    NAMED_WHOLE[1].fetch_add(1, Ordering::Relaxed);
    Some(placed_words(number, start))
}

/// The record words of a [`View::Placed`] whose resource and description
/// are normalized already (no second normalization, and no clone of the
/// view on the way through the shapes).
pub(super) fn words_for_placed_normalized(view: &View) -> [u32; 2] {
    if let View::Placed(unordered, resource, desc) = view {
        let (shape, address) = split_normalized(*unordered, resource, desc);
        if let Some(words) = placed_whole(shape, address) {
            return words;
        }
    }
    lock_views().entry(view.clone())
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows, else its table entry.
pub(super) fn words_for(view: View) -> [u32; 2] {
    let whole = match &view {
        View::Constant(address, size) => {
            let words = constant_words(*address, *size);
            #[cfg(feature = "diagnostics")]
            if words.is_some() {
                NAMED_WHOLE[0].fetch_add(1, Ordering::Relaxed);
            }
            words
        }
        View::Placed(unordered, resource, desc) => {
            let (shape, address) = shape_of(*unordered, resource, desc);
            placed_whole(shape, address)
        }
        _ => None,
    };
    whole.unwrap_or_else(|| lock_views().entry(view))
}

/// Diagnostics, for the memory line: the distinct views kept, those of them
/// free for reuse, an estimate of the bytes the table, its index and the
/// shapes hold (an entry of the table, one of the index with its share of
/// a tree node, the shapes' pages and the pages of their index), the
/// entries that are constant buffer views and placed views (those that did
/// not fit a record), the shapes numbered, and the views named whole since
/// the start, constant buffer views then placed views.
#[cfg(feature = "diagnostics")]
pub(crate) fn views_kept() -> [u64; 8] {
    let views = lock_views();
    let entry = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let constants = views
        .list
        .iter()
        .filter(|(view, _)| matches!(view, View::Constant(..)))
        .count() as u64;
    let placed = views
        .list
        .iter()
        .filter(|(view, _)| matches!(view, View::Placed(..)))
        .count() as u64;
    let shapes = views.shapes_numbered as u64;
    let bytes = entry * views.list.capacity() as u64
        + entry * views.index.len() as u64 * 3 / 2
        + shape * views.shapes_numbered.next_multiple_of(SHAPE_PAGE) as u64
        // The index: a page touched for each shape until all are.
        + (shapes * 4096).min(SHAPES as u64 * 8);
    [
        views.list.len() as u64,
        views.free.len() as u64,
        bytes,
        constants,
        placed,
        shapes,
        NAMED_WHOLE[0].load(Ordering::Relaxed),
        NAMED_WHOLE[1].load(Ordering::Relaxed),
    ]
}

/// The view that record words `index` and `generation_word` stand for:
/// decoded directly when the view is stored whole, otherwise table entry
/// `index`, provided it is still at that generation.
pub(super) fn view_at(index: u32, generation_word: u32) -> Option<View> {
    match generation_word >> KIND_SHIFT {
        CONSTANT => Some(constant_of(index, generation_word)),
        PLACED | MIP => placed_of(index, generation_word),
        0 => {
            let views = lock_views();
            let (view, current) = views.list.get(index as usize)?;
            (*current == generation_word).then(|| view.clone())
        }
        _ => None,
    }
}

/// Table entries a release ended ([`forget`]): the last [`ENDED_LOG`] as
/// (the count after it, the entry), and in [`ENDED_COUNT`] how many there
/// were. For what keeps, from frame to frame, what a slot's view reads with
/// no draw naming the slot (`crate::draw`'s pass over the buffer views
/// shaders pick by index), which hears of a release here; a table's entry
/// hears of it at once (`stage::forgot`).
static ENDED: Mutex<VecDeque<(u64, u32)>> = Mutex::new(VecDeque::new());
static ENDED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Entries [`ENDED`] keeps: an asker more releases than this behind is told
/// it cannot have them all.
pub(super) const ENDED_LOG: usize = 16_384;

/// The running total of table entries ended by releases. Any release that
/// ends the view a record names after this value was read is counted with
/// a larger total.
pub(crate) fn views_ended() -> u64 {
    ENDED_COUNT.load(Ordering::SeqCst)
}

/// Entries ended by releases whose running total fell in `(since,
/// through]`, newest first. `None` when the log has already dropped some of
/// them.
pub(crate) fn ended_in(since: u64, through: u64) -> Option<Vec<u32>> {
    let mut ended = Vec::new();
    if since < through {
        let log = ENDED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let log_covers_range = log.front().is_some_and(|&(oldest, _)| oldest <= since + 1);
        if !log_covers_range {
            return None;
        }
        let in_range = log.iter().rev().filter(|&&(count, _)| count <= through);
        ended.extend(
            in_range
                .take_while(|&&(count, _)| count > since)
                .map(|&(_, entry)| entry),
        );
    }
    Some(ended)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    super::waiting::forget_waiting(resource);
    let mut views = lock_views();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // Under the table's lock, after the generation changes: a record read
    // after a count names no view a release ended at or before it.
    let mut ended_log = ENDED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut any_ended = false;
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // An entry freed through the view's other resource may hold another
        // view by now.
        let still_its = views.index.get(&view) == Some(&i) && view.resources().contains(&resource);
        if !still_its {
            continue;
        }
        views.index.remove(&view);
        // (A generation below the bits that mark a record as no entry.)
        let next = next_generation(generation);
        views.list[i as usize].1 = next;
        set_live_gen(i, 0);
        any_ended = true;
        // The view's other resource (a counter) keeps a stale entry, which
        // its own release skips.
        views.free.push(i);
        if ended_log.len() == ENDED_LOG {
            ended_log.pop_front();
        }
        // (Counted under the log's lock: the log stays in order.)
        let count = ENDED_COUNT.fetch_add(1, Ordering::SeqCst) + 1;
        ended_log.push_back((count, i));
        // Under the lock: a staged view made of the entry after this asks for
        // its generation and finds the new one.
        super::stage::forgot(i, generation);
    }
    if any_ended {
        crate::native_desc::on_views_forgotten();
    }
}

#[cfg(test)]
mod live_gen_tests {
    use super::*;

    fn live_gen_raw(index: u32) -> u32 {
        let idx = index as usize;
        LIVE_GEN
            .get(idx / LIVE_GEN_PAGE_LEN)
            .and_then(OnceLock::get)
            .map_or(0, |page| {
                page[idx & (LIVE_GEN_PAGE_LEN - 1)].load(Ordering::Acquire)
            })
    }

    #[test]
    fn entry_generation_matches_tracks_live_and_forgotten_resource_views() {
        const FAKE_RES: usize = 0x0000_743B_0000_1234;
        const FAKE_RES_NEXT: usize = 0x0000_743B_0000_5678;
        let view = View::Shader(FAKE_RES, None);
        let [idx, gen_word] = words_for(view);
        assert_eq!(gen_word >> KIND_SHIFT, 0);
        assert_eq!(live_gen_raw(idx), gen_word);
        assert!(entry_generation_matches(idx, gen_word));
        assert!(!entry_generation_matches(idx, gen_word + 1));
        assert!(!entry_generation_matches(idx, 0));

        forget(FAKE_RES);
        assert_eq!(
            live_gen_raw(idx),
            0,
            "forget() must immediately zero LIVE_GEN so freed slots read inactive"
        );
        assert!(
            !entry_generation_matches(idx, gen_word),
            "forget() must immediately invalidate lock-free LIVE_GEN"
        );
        assert!(!entry_generation_matches(idx, next_generation(gen_word)));

        // Re-allocating a fresh view must publish its non-zero generation into LIVE_GEN.
        let [idx2, gen2] = words_for(View::Shader(FAKE_RES_NEXT, None));
        assert_eq!(live_gen_raw(idx2), gen2);
        assert!(entry_generation_matches(idx2, gen2));
        if idx2 == idx {
            assert_ne!(gen2, gen_word);
        }
        forget(FAKE_RES_NEXT);
        assert_eq!(live_gen_raw(idx2), 0);
    }
}
