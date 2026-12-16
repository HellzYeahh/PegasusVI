//! Hands the redrawn icon movie to the title with dynamic style switching
//! (`Auto` / `PC` / `Xbox` / `PlayStation`).
//!
//! The UI runtime asks one title function, through a pointer, for the address
//! of every movie it loads. [`install`] / [`install_dynamic`] places [`movie_address`]
//! in that pointer. When the streaming store hands over the icon movie, its original
//! bytes are recorded and the active prompt style is eagerly redrawn. Whenever any
//! UI movie loads the icon movie by name, [`serve`] checks the active prompt style
//! (tracking live KBM vs Gamepad input in `Auto` mode and live `controls.ini`
//! keybind revisions for `KeyCaps`) and answers with the matching redrawn copy, or
//! leaves the title's original stock Xbox movie untouched when Xbox prompts are active.

use atom::Ordering;
use std::cell::OnceCell;
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic as atom;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use pegasus_formats::gfx;
use pegasus_loader::{LoadedImage, SlotError};

use super::{
    HookOffsets, PromptContext, PromptPreference, Refusal, Style, bound_keys_revision,
    is_icon_movie, live, sys_font::Fonts,
};

/// The size of the buffer a string's text is read into: text of 511 bytes
/// and its NUL at most.
const TEXT_BUFFER_BYTES: usize = 512;
/// The largest movie copied: the icon movie is 28 KB (Series 1.0.2.1), and
/// a larger one costs a copy and a parse on the loading thread for nothing.
const LARGEST_MOVIE_BYTES: usize = 256 << 10;
/// Maximum distinct redrawn copies kept alive (never freed while title runs; ~28 KB each).
const MOST_DRAWN: usize = 32;
/// The most places in the store remembered at once; oldest go first.
const MOST_STORED: usize = 64;
/// A UI runtime string is a pointer to a block, with flags in these bits.
const STRING_FLAG_MASK: usize = 3;
/// Where the text starts in a string's block, after a size and a count.
const STRING_TEXT_OFFSET_BYTES: usize = 12;

/// A UI runtime string: a pointer to a block, with flags in its low bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct UiString(usize);

/// The start of what the UI runtime passes to describe the movie it wants.
#[repr(C)]
struct Location {
    kind: u32,
    name: UiString,
}

const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// Kind 0: the streaming store has just read the movie into memory.
    HandedOver,
    /// Kind 3: a movie loads another movie by name.
    LoadedByAMovie,
}

impl TryFrom<u32> for Request {
    type Error = u32;

    fn try_from(kind: u32) -> Result<Self, u32> {
        match kind {
            0 => Ok(Self::HandedOver),
            3 => Ok(Self::LoadedByAMovie),
            other => Err(other),
        }
    }
}

type BuildAddress = unsafe extern "system" fn(*mut c_void, *mut UiString, *const Location);
type AssignString = unsafe extern "system" fn(*mut UiString, *const c_char);

struct Title {
    build_address: BuildAddress,
    assign_string: AssignString,
}

static TITLE_FNS: OnceLock<Title> = OnceLock::new();

/// Active prompt preference (`Auto` / `Pc` / `Xbox` / `PlayStation`).
static PREFERENCE: atom::AtomicU8 = atom::AtomicU8::new(PromptPreference::Auto as u8);
/// Active gameplay/UI context for PC key-cap glyphs (`OnFoot`, `Menu`, `Wheel`, `LockOn`, `Vehicle`, `Aircraft`).
static PROMPT_CONTEXT: atom::AtomicU8 = atom::AtomicU8::new(PromptContext::OnFoot as u8);
/// Last active input device for `Auto` mode: `0 = KB+M`, `1 = Xbox pad`, `2 = PlayStation pad`.
static ACTIVE_DEVICE: atom::AtomicU8 = atom::AtomicU8::new(0);
const DEVICE_KBM: u8 = 0;
const DEVICE_XBOX: u8 = 1;
const DEVICE_PLAYSTATION: u8 = 2;

/// Whether a movie has been answered with a copy yet (logged once per style).
static SERVED_KEYCAPS: atom::AtomicBool = atom::AtomicBool::new(false);
static SERVED_PLAYSTATION: atom::AtomicBool = atom::AtomicBool::new(false);

/// Warnings logged once each, however often their cause comes back.
#[derive(Clone, Copy, Debug)]
enum Warning {
    UnreadableStructure,
    NothingDrawn,
    TooManyMovies,
}

static WARNED: atom::AtomicU8 = atom::AtomicU8::new(0);

fn warn_once(warning: Warning) {
    let bit = 1 << warning as u8;
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::warn!(
            ?warning,
            "prompts: the icon movie keeps its gamepad pictures"
        );
    }
}

/// Updates the active prompt preference (`Auto`, `PC`, `Xbox`, or `PlayStation`).
pub fn set_preference(pref: PromptPreference) {
    let prev = PREFERENCE.swap(pref as u8, Ordering::Release);
    if prev != pref as u8 {
        live::mark_dirty();
    }
}

/// Returns the active prompt preference.
pub fn preference() -> PromptPreference {
    PromptPreference::from_u8(PREFERENCE.load(Ordering::Acquire))
}

/// Updates the live gameplay/UI context used for context-aware PC key-cap prompts.
pub fn set_prompt_context(ctx: PromptContext) {
    let prev = PROMPT_CONTEXT.swap(ctx as u8, Ordering::Release);
    if prev != ctx as u8 {
        live::mark_dirty();
        tracing::debug!(
            context = ctx.as_str(),
            "prompts: active prompt context switched"
        );
    }
}

/// Returns the current live gameplay/UI prompt context.
pub fn prompt_context() -> PromptContext {
    PromptContext::from_u8(PROMPT_CONTEXT.load(Ordering::Acquire))
}

/// Signals the live prompt swap engine that underlying keybind tables changed.
pub(crate) fn notify_live_state_changed() {
    live::mark_dirty();
}

/// Returns `true` if live zero-restart Scaleform prompt hot-swapping is installed and active.
pub fn live_refresh_active() -> bool {
    live::is_active()
}

/// Returns the total number of live prompt hot-swaps executed so far.
pub fn live_swap_count() -> u64 {
    live::swap_count()
}

/// Updates the live active input device used when `preference() == PromptPreference::Auto`.
pub fn set_active_input(is_pad: bool, is_playstation: bool) {
    let dev = if !is_pad {
        DEVICE_KBM
    } else if is_playstation {
        DEVICE_PLAYSTATION
    } else {
        DEVICE_XBOX
    };
    let prev = ACTIVE_DEVICE.swap(dev, Ordering::Release);
    if prev != dev {
        if preference() == PromptPreference::Auto {
            live::mark_dirty();
            tracing::debug!(
                device = match dev {
                    DEVICE_KBM => "pc_keycaps",
                    DEVICE_PLAYSTATION => "playstation",
                    _ => "xbox",
                },
                "prompts: auto input device switched"
            );
        }
    }
}

/// Returns the live active input device label (`keyboard_mouse`, `xbox`, or `playstation`).
pub fn active_device_label() -> &'static str {
    match ACTIVE_DEVICE.load(Ordering::Acquire) {
        DEVICE_PLAYSTATION => "playstation",
        DEVICE_XBOX => "xbox",
        _ => "keyboard_mouse",
    }
}

/// Resolves the icon movie style to serve right now (`None` = keep stock Xbox icons).
pub fn active_style() -> Option<Style> {
    match preference() {
        PromptPreference::Pc => Some(Style::KeyCaps),
        PromptPreference::Xbox => None,
        PromptPreference::PlayStation => Some(Style::PlayStation),
        PromptPreference::Auto => match ACTIVE_DEVICE.load(Ordering::Acquire) {
            DEVICE_KBM => Some(Style::KeyCaps),
            DEVICE_PLAYSTATION => Some(Style::PlayStation),
            _ => None,
        },
    }
}

/// Returns whether the prompt hook has been installed in the title image.
pub fn is_installed() -> bool {
    TITLE_FNS.get().is_some()
}

/// A movie the store handed over and one redrawn copy of it (for a given style & keybind rev).
struct DrawnMovie {
    original: Box<[u8]>,
    style: Style,
    keys_rev: u64,
    redrawn: &'static [u8],
}

/// Where the store keeps an icon movie we recognised.
struct StoredMovie {
    tag: String,
    address: usize,
    len: usize,
    original: Box<[u8]>,
}

/// The redrawn movies, refused originals, and where the store holds each icon movie.
/// A redrawn movie is never freed: the title may read it for as long as it runs.
struct MovieCache {
    drawn: Vec<DrawnMovie>,
    refused: Vec<(Box<[u8]>, Style, u64)>,
    stored: Vec<StoredMovie>,
}

/// Held only to look up or change an entry: never across a call into the
/// title, a redraw, or a log line.
static KEPT: Mutex<MovieCache> = Mutex::new(MovieCache {
    drawn: Vec::new(),
    refused: Vec::new(), // refused (original, style, keybind_rev) entries
    stored: Vec::new(),
});

fn kept() -> MutexGuard<'static, MovieCache> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Why the hook was not placed.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error("the pointer does not lead to code of the image")]
    NotATitlePointer,
    #[error("the hook is already placed")]
    AlreadyPlaced,
    #[error(transparent)]
    Slot(#[from] SlotError),
}

/// Installs the prompt hook with a fixed [`Style`].
///
/// # Safety
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install(
    image: &LoadedImage,
    offsets: HookOffsets,
    style: Style,
) -> Result<(), Refused> {
    let pref = match style {
        Style::KeyCaps => PromptPreference::Pc,
        Style::PlayStation => PromptPreference::PlayStation,
    };
    // SAFETY: forwarded from caller.
    unsafe { install_dynamic(image, offsets, pref, false, style == Style::PlayStation) }
}

/// Installs the prompt hook with dynamic [`PromptPreference`] (`Auto` / `PC` / `Xbox` / `PlayStation`)
/// and initial device detection state (`initial_is_pad`, `initial_is_ps`).
///
/// # Safety
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install_dynamic(
    image: &LoadedImage,
    offsets: HookOffsets,
    pref: PromptPreference,
    initial_is_pad: bool,
    initial_is_ps: bool,
) -> Result<(), Refused> {
    let assign_string = image.code_address(offsets.string_assign.0)?;
    let slot = offsets.movie_address_builder.0;
    // SAFETY: no title thread runs, per the caller.
    let build_address = unsafe { image.read_pointer(slot) }?;
    let builder_offset = build_address
        .checked_sub(image.base())
        .and_then(|offset| u32::try_from(offset).ok())
        .ok_or(Refused::NotATitlePointer)?;
    if image.code_address(builder_offset).is_err() {
        return Err(Refused::NotATitlePointer);
    }
    // SAFETY: both addresses lie in the image's code sections.
    let title = unsafe {
        Title {
            build_address: std::mem::transmute::<usize, BuildAddress>(build_address),
            assign_string: std::mem::transmute::<usize, AssignString>(assign_string),
        }
    };
    TITLE_FNS.set(title).map_err(|_| Refused::AlreadyPlaced)?;
    set_preference(pref);
    set_active_input(initial_is_pad, initial_is_ps);
    let hook: BuildAddress = movie_address;
    // SAFETY: no title thread runs, per the caller.
    unsafe { image.write_pointer(slot, hook as usize) }?;
    if let Some(live_offsets) = offsets.live {
        // SAFETY: no title thread runs yet; `live::install` atomically byte-verifies all
        // sites before patching and falls back cleanly to boot-time mode if any site differs.
        if let Err(err) = unsafe { live::install(image, live_offsets) } {
            tracing::warn!(
                reason = %err,
                "prompts: live zero-restart Scaleform hooks refused; falling back to boot-time prompts"
            );
        }
    }
    Ok(())
}

/// A movie in memory, as the title's address text names it:
/// `memory:$<address, hex>,<length>,<number>:<tag>`.
#[derive(Debug, PartialEq, Eq)]
struct InMemory<'a> {
    address: usize,
    len: usize,
    tag: &'a str,
}

impl<'a> InMemory<'a> {
    /// `None` when the text names no movie, or one shorter than a movie's
    /// header or larger than this module copies.
    fn parse(text: &'a str) -> Option<Self> {
        let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
        let mut fields = fields.split(',');
        let address = usize::from_str_radix(fields.next()?, 16).ok()?;
        let len: usize = fields.next()?.parse().ok()?;
        (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len)).then_some(Self {
            address,
            len,
            tag,
        })
    }
}

/// The address text for one of our redrawn movies, keeping an explicit tag.
fn address_text_with_tag(movie: &[u8], tag: &str) -> Option<CString> {
    CString::new(format!(
        "memory:${:016X},{},0:{tag}",
        movie.as_ptr().addr(),
        movie.len()
    ))
    .ok()
}

/// The address text for one of our redrawn movies, tagged with the requested movie name.
fn address_text(movie: &[u8], name: &str) -> Option<CString> {
    address_text_with_tag(movie, &format!("pegasus:{name}"))
}

/// The text of a UI runtime string, read into a stack buffer.
struct UiText {
    bytes: [u8; TEXT_BUFFER_BYTES],
    len: usize,
}

impl UiText {
    fn as_text(&self) -> &str {
        self.bytes
            .get(..self.len)
            .and_then(|text| std::str::from_utf8(text).ok())
            .unwrap_or_default()
    }

    /// # Safety
    /// `string` is a live UI runtime string that no other thread mutates.
    unsafe fn read(string: UiString) -> Option<Self> {
        let block_va = string.0 & !STRING_FLAG_MASK;
        if block_va == 0 {
            return None;
        }
        let from = block_va.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
        let mut text = Self {
            bytes: [0; TEXT_BUFFER_BYTES],
            len: 0,
        };
        for at in 0..TEXT_BUFFER_BYTES {
            // SAFETY: the text ends in NUL, and the read stops at it.
            let byte = unsafe { from.add(at).read() };
            if byte == 0 {
                text.len = at;
                let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                return (valid && at > 0).then_some(text);
            }
            *text.bytes.get_mut(at)? = byte;
        }
        None
    }
}

/// Copies the movie at `memory`; `None` if its header does not name an uncompressed movie.
///
/// # Safety
/// `memory` names bytes the title holds readable for this call.
unsafe fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
    let from = memory.address as *const u8;
    // SAFETY: `InMemory` guarantees at least `HEADER_BYTES`.
    let header = unsafe { from.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
    if !gfx::names_movie(&header, memory.len) {
        return None;
    }
    let mut copy = Vec::with_capacity(memory.len);
    // SAFETY: title holds these bytes readable for this call.
    unsafe {
        from.copy_to_nonoverlapping(copy.as_mut_ptr(), memory.len);
        copy.set_len(memory.len);
    }
    Some(copy.into_boxed_slice())
}

/// Returns or lazily draws the copy of `original` in `style` (respecting current keybind rev for `KeyCaps`).
fn redrawn_for(original: &[u8], style: Style) -> Option<&'static [u8]> {
    let keys_rev = match style {
        Style::KeyCaps => bound_keys_revision(),
        Style::PlayStation => 0,
    };
    let drawn_before = |kept: &MovieCache| {
        kept.drawn
            .iter()
            .find(|d| d.style == style && d.keys_rev == keys_rev && d.original.as_ref() == original)
            .map(|d| d.redrawn)
    };
    {
        let kept = kept();
        if let Some(redrawn) = drawn_before(&kept) {
            return Some(redrawn);
        }
        if kept
            .refused
            .iter()
            .any(|(orig, st, rev)| *st == style && *rev == keys_rev && orig.as_ref() == original)
        {
            return None;
        }
        if kept.drawn.len() >= MOST_DRAWN {
            drop(kept);
            warn_once(Warning::TooManyMovies);
            return None;
        }
    }
    let fonts = OnceCell::new();
    let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
    let warning = match style.redraw(original, &glyph) {
        Ok(drawn) => {
            let drawn = drawn.into_boxed_slice();
            let mut kept = kept();
            if let Some(redrawn) = drawn_before(&kept) {
                return Some(redrawn);
            }
            let redrawn: &'static [u8] = Box::leak(drawn);
            kept.drawn.push(DrawnMovie {
                original: original.to_vec().into_boxed_slice(),
                style,
                keys_rev,
                redrawn,
            });
            drop(kept);
            match style {
                Style::KeyCaps => tracing::info!(
                    bytes = redrawn.len(),
                    keys_rev,
                    "prompts: PC key caps drawn into the icon movie"
                ),
                Style::PlayStation => tracing::info!(
                    bytes = redrawn.len(),
                    "prompts: PlayStation symbols drawn into the icon movie"
                ),
            }
            return Some(redrawn);
        }
        Err(Refusal::NotIconMovie) => return None,
        Err(Refusal::UnreadableStructure) => Warning::UnreadableStructure,
        Err(Refusal::NothingDrawn) => Warning::NothingDrawn,
    };
    let mut kept = kept();
    if kept.refused.len() < MOST_DRAWN
        && !kept
            .refused
            .iter()
            .any(|(orig, st, rev)| *st == style && *rev == keys_rev && orig.as_ref() == original)
    {
        kept.refused
            .push((original.to_vec().into_boxed_slice(), style, keys_rev));
    }
    drop(kept);
    warn_once(warning);
    None
}

/// Records the icon movie handed over by the streaming store.
///
/// When live Scaleform hot-swap is active, we register the untouched stock Xbox icon movie
/// with [`live`] and let Scaleform load the stock shapes natively (so Xbox icons cost zero
/// extra allocations and all variants swap live on the render thread). Otherwise we fall
/// back to eagerly redrawing and redirecting the boot-time `HandedOver` load.
///
/// # Safety
/// `memory` names bytes the title holds readable for this call.
unsafe fn keep(title: &Title, out: *mut UiString, full_url: &str, memory: &InMemory) {
    // SAFETY: forwarded from caller.
    let copy = unsafe { copy_of(memory) };
    let icon_original = copy.filter(|bytes| is_icon_movie(bytes));
    let live_mode = live::is_active();
    if live_mode && let Some(original) = icon_original.as_ref() {
        live::register_stock_movie(original.clone(), full_url, memory.tag);
    }
    let redrawn = if live_mode {
        None
    } else {
        icon_original
            .as_ref()
            .and_then(|original| active_style().and_then(|style| redrawn_for(original, style)))
    };
    {
        let mut kept = kept();
        kept.stored.retain(|stored| stored.tag != memory.tag);
        if let Some(original) = icon_original {
            if kept.stored.len() >= MOST_STORED {
                kept.stored.remove(0);
            }
            kept.stored.push(StoredMovie {
                tag: memory.tag.to_owned(),
                address: memory.address,
                len: memory.len,
                original,
            });
        }
    }
    if let Some(movie) = redrawn
        && let Some(text) = address_text_with_tag(movie, memory.tag)
    {
        // SAFETY: assigns into the caller's output string via the title's own assign helper.
        unsafe { (title.assign_string)(out, text.as_ptr()) };
    }
}

/// Finds the stored original bytes matching `memory`, cloned so redraw happens outside the lock.
fn stored_original(memory: &InMemory) -> Option<Box<[u8]>> {
    kept()
        .stored
        .iter()
        .find(|stored| {
            stored.tag == memory.tag && stored.address == memory.address && stored.len == memory.len
        })
        .map(|stored| stored.original.clone())
}

/// Answers a movie that loads the icon movie by name with the active style's copy
/// (or registers URL hints when live Scaleform hot-swap owns icon rendering).
fn serve(title: &Title, out: *mut UiString, name: UiString, full_url: &str, memory: &InMemory) {
    if live::is_active() {
        if stored_original(memory).is_some() {
            live::register_icon_url_hint(full_url);
            live::register_icon_url_hint(memory.tag);
            // SAFETY: `name` belongs to the caller's `Location`.
            if let Some(name_txt) = unsafe { UiText::read(name) } {
                live::register_icon_url_hint(name_txt.as_text());
            }
        }
        return;
    }
    let Some(style) = active_style() else {
        return;
    };
    let Some(original) = stored_original(memory) else {
        return;
    };
    let Some(movie) = redrawn_for(&original, style) else {
        return;
    };
    // SAFETY: `name` belongs to the caller's `Location`.
    let Some(text) =
        unsafe { UiText::read(name) }.and_then(|name| address_text(movie, name.as_text()))
    else {
        return;
    };
    // SAFETY: assigns into the caller's output string via the title's own assign helper.
    unsafe { (title.assign_string)(out, text.as_ptr()) };
    match style {
        Style::KeyCaps if !SERVED_KEYCAPS.swap(true, Ordering::Relaxed) => {
            tracing::info!("prompts: title loaded the icon movie with PC key caps");
        }
        Style::PlayStation if !SERVED_PLAYSTATION.swap(true, Ordering::Relaxed) => {
            tracing::info!("prompts: title loaded the icon movie with PlayStation symbols");
        }
        _ => {}
    }
}

extern "system" fn movie_address(this: *mut c_void, out: *mut UiString, location: *const Location) {
    let Some(title) = TITLE_FNS.get() else {
        return;
    };
    // SAFETY: the title's own function with the title's own arguments.
    unsafe { (title.build_address)(this, out, location) };
    if out.is_null() || location.is_null() {
        return;
    }
    // SAFETY: caller owns `location` and `out` for this call.
    let (Location { kind, name }, answer) =
        unsafe { (location.read_unaligned(), out.read_unaligned()) };
    let Ok(request) = Request::try_from(kind) else {
        return;
    };
    // SAFETY: `answer` was just written by `build_address`.
    let Some(answer) = (unsafe { UiText::read(answer) }) else {
        return;
    };
    let full_url = answer.as_text();
    let Some(memory) = InMemory::parse(full_url) else {
        return;
    };
    match request {
        // SAFETY: the store has just read the movie into the bytes it names.
        Request::HandedOver => unsafe { keep(title, out, full_url, &memory) },
        Request::LoadedByAMovie => serve(title, out, name, full_url, &memory),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::Mutex;

    use super::{
        InMemory, LARGEST_MOVIE_BYTES, Location, PromptPreference, Request, Style,
        TEXT_BUFFER_BYTES, TITLE_FNS, Title, UiString, UiText, active_style, address_text,
        movie_address, set_active_input, set_preference,
    };

    fn block(text: &[u8]) -> Vec<u64> {
        let mut bytes = vec![0u8; 12];
        bytes.extend(text);
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let (words, _) = bytes.as_chunks::<8>();
        words.iter().map(|word| u64::from_le_bytes(*word)).collect()
    }

    fn string(block: &[u64]) -> UiString {
        UiString(block.as_ptr().addr())
    }

    #[test]
    fn an_address_in_memory_gives_its_address_length_and_tag() {
        assert_eq!(
            InMemory::parse("memory:$00000000DEADBEEF,300,0:tag-one"),
            Some(InMemory {
                address: 0xDEAD_BEEF,
                len: 300,
                tag: "tag-one",
            })
        );
    }

    #[test]
    fn other_addresses_are_not_in_memory() {
        for text in [
            "disk:/our/movie",
            "memory:$0000000000000000,10,0:tag",
            "memory:$00000000DEADBEEF,0,0:tag",
            "memory:$00000000DEADBEEF,7,0:tag",
            "memory:$00000000DEADBEEF,ten,0:tag",
            "memory:$00000000DEADBEEF,10,0",
            "memory:$XYZ,10,0:tag",
        ] {
            assert_eq!(InMemory::parse(text), None, "{text}");
        }
        let too_large = format!("memory:$00000000DEADBEEF,{},0:tag", LARGEST_MOVIE_BYTES + 1);
        assert_eq!(InMemory::parse(&too_large), None);
        assert!(InMemory::parse("memory:$00000000DEADBEEF,8,0:tag").is_some());
    }

    #[test]
    fn our_address_text_parses_back_to_our_movie() {
        let movie = [1u8; 9];

        let text = address_text(&movie, "our.movie").unwrap();

        assert_eq!(
            InMemory::parse(text.to_str().unwrap()),
            Some(InMemory {
                address: movie.as_ptr().addr(),
                len: 9,
                tag: "pegasus:our.movie",
            })
        );
    }

    #[test]
    fn a_string_gives_its_text_whatever_its_flag_bits() {
        let block = block(b"memory:$1,2,0:tag");

        // SAFETY: the block is ours and ends in a NUL.
        let read = unsafe { UiText::read(UiString(block.as_ptr().addr() | 2)) };

        assert_eq!(
            read.as_ref().map(UiText::as_text),
            Some("memory:$1,2,0:tag")
        );
    }

    #[test]
    fn a_null_an_empty_an_overlong_or_a_wrapping_string_gives_nothing() {
        let empty = block(b"");
        let longest = block(&[b'a'; TEXT_BUFFER_BYTES - 1]);
        let overlong = block(&[b'a'; TEXT_BUFFER_BYTES]);

        let read = unsafe {
            [
                UiText::read(UiString(1)).is_some(),
                UiText::read(UiString(usize::MAX)).is_some(),
                UiText::read(string(&empty)).is_some(),
                UiText::read(string(&longest)).is_some(),
                UiText::read(string(&overlong)).is_some(),
            ]
        };

        assert_eq!(read, [false, false, false, true, false]);
    }

    #[test]
    fn only_two_kinds_of_request_are_acted_on() {
        assert_eq!(Request::try_from(0), Ok(Request::HandedOver));
        assert_eq!(Request::try_from(3), Ok(Request::LoadedByAMovie));
        for kind in [1, 2, 4, u32::MAX] {
            assert_eq!(Request::try_from(kind), Err(kind));
        }
    }

    unsafe extern "system" fn build_address(
        this: *mut c_void,
        out: *mut UiString,
        _: *const Location,
    ) {
        unsafe { out.write(UiString(this.addr())) };
    }

    static ASSIGNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    unsafe extern "system" fn assign_string(_: *mut UiString, text: *const c_char) {
        let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
        ASSIGNED.lock().unwrap().push(text);
    }

    fn ask(kind: u32, name: &[u64], answer: &[u64]) -> Vec<String> {
        let location = Location {
            kind,
            name: string(name),
        };
        let mut out = UiString(0);
        movie_address(
            answer.as_ptr().cast_mut().cast(),
            &raw mut out,
            &raw const location,
        );
        assert_eq!(out.0, answer.as_ptr().addr());
        std::mem::take(&mut *ASSIGNED.lock().unwrap())
    }

    fn in_memory(movie: &[u8], tag: &str) -> Vec<u64> {
        block(
            format!(
                "memory:${:016X},{},0:{tag}",
                movie.as_ptr().addr(),
                movie.len()
            )
            .as_bytes(),
        )
    }

    static HOOK_TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn a_movie_loaded_by_name_is_answered_with_the_redrawn_copy_and_switches_dynamically() {
        let _serial = HOOK_TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = TITLE_FNS.set(Title {
            build_address,
            assign_string,
        });
        set_preference(PromptPreference::Auto);
        set_active_input(false, false);

        let name = block(b"our.movie");
        let icons = super::super::playstation::tests::title_like();
        let again = icons.clone();
        let other = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
        let (one, two) = (in_memory(&icons, "tag-one"), in_memory(&again, "tag-two"));

        // Nothing is kept yet: the title's answer stands.
        assert_eq!(ask(3, &name, &one), [""; 0]);

        // HandedOver also receives the active redrawn copy while preserving its original store tag.
        let handed = ask(0, &name, &one);
        assert_eq!(handed.len(), 1);
        let handed_mem = InMemory::parse(&handed[0]).unwrap();
        assert_eq!(handed_mem.tag, "tag-one");
        assert_ne!(handed_mem.address, icons.as_ptr().addr());

        let served = ask(3, &name, &one);
        assert_eq!(served.len(), 1);
        let ours = InMemory::parse(&served[0]).unwrap();
        assert_eq!(ours.tag, "pegasus:our.movie");
        assert_eq!(ours.address, handed_mem.address);
        // Only HandedOver (0) and LoadedByAMovie (3) are acted on.
        assert_eq!(ask(2, &name, &one), [""; 0]);

        // Switching to Xbox pad in Auto mode keeps the stock Xbox movie untouched.
        set_active_input(true, false);
        assert_eq!(active_style(), None);
        assert_eq!(ask(3, &name, &one), [""; 0]);

        // Switching to PlayStation pad in Auto mode serves a PlayStation redrawn movie.
        set_active_input(true, true);
        assert_eq!(active_style(), Some(Style::PlayStation));
        let ps_served = ask(3, &name, &one);
        assert_eq!(ps_served.len(), 1);
        assert_ne!(ps_served, served);

        // Switching back to KBM restores the cached PC key-cap movie.
        set_active_input(false, false);
        assert_eq!(active_style(), Some(Style::KeyCaps));
        assert_eq!(ask(3, &name, &one), served);

        // Explicit preferences override active device.
        set_preference(PromptPreference::Xbox);
        assert_eq!(active_style(), None);
        set_preference(PromptPreference::Pc);
        assert_eq!(active_style(), Some(Style::KeyCaps));
        set_preference(PromptPreference::PlayStation);
        assert_eq!(active_style(), Some(Style::PlayStation));
        set_preference(PromptPreference::Auto);

        // The same movie under another tag shares the redrawn copy.
        let handed_two = ask(0, &name, &two);
        assert_eq!(handed_two.len(), 1);
        let handed_two_mem = InMemory::parse(&handed_two[0]).unwrap();
        assert_eq!(handed_two_mem.tag, "tag-two");
        assert_eq!(handed_two_mem.address, ours.address);
        assert_eq!(ask(3, &name, &two), served);

        // The tag at another address is not the movie the copy was made of.
        let moved = in_memory(&again, "tag-one");
        assert_eq!(ask(3, &name, &moved), [""; 0]);

        // Another movie handed over under the tag ends the copy's use there.
        let replaced = in_memory(&other, "tag-one");
        assert_eq!(ask(0, &name, &replaced), [""; 0]);
        assert_eq!(ask(3, &name, &one), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);
    }

    #[test]
    fn prompt_context_switches_atomically_across_all_six_states() {
        let _serial = HOOK_TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        for ctx in super::PromptContext::ALL {
            super::set_prompt_context(ctx);
            assert_eq!(super::prompt_context(), ctx);
        }
        super::set_prompt_context(super::PromptContext::OnFoot);
        assert_eq!(super::prompt_context(), super::PromptContext::OnFoot);
        assert!(!super::live_refresh_active());
    }
}
