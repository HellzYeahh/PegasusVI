//! Scaleform movie-address interception hook for dynamic button-prompt rewriting
//! (`Auto` / `PC` / `Xbox` / `PlayStation`) and live render-tree bridge.
//!
//! Replaces the title's UI movie-address resolver function pointer with
//! [`intercept_movie_address`]. When the streaming store registers an uncompressed
//! `GFX` movie matching the button-icon sheet signature, its stock bytes are
//! captured; either the live zero-restart Scaleform render-tree engine ([`live`])
//! takes ownership of shape swapping, or boot-time fallback mode lazily rewrites
//! and caches style-specific copies in persistent process memory.

use std::cell;
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic;
use std::sync::{Mutex, MutexGuard, OnceLock};

use pegasus_formats::gfx;
use pegasus_loader::{LoadedImage, SlotError};

use super::{
    HookOffsets, PromptContext, PromptError, PromptPreference, Style, bound_keys_revision,
    is_icon_movie, live, sys_font::Fonts,
};

/// Maximum stack buffer for reading Scaleform UTF-8 string payloads (511 chars + NUL).
const SF_STR_MAX_BYTES: usize = 512;
/// Upper bound on movie buffers copied from the streaming store (icon movie is ~28 KB).
const MAX_MOVIE_COPY_BYTES: usize = 256 * 1024;
/// Ceiling on leaked redrawn movie copies and cached refusals.
const MAX_CACHED_VARIANTS: usize = 32;
/// Ceiling on tracked store-resident icon movie slots (oldest evicted first).
const MAX_TRACKED_SLOTS: usize = 64;
/// Low two flag bits masked off Scaleform `String::DataDesc*` handles.
const SF_STR_FLAG_BITS: usize = 0x3;
/// Byte offset of NUL-terminated UTF-8 text inside Scaleform `String::DataDesc`.
const SF_STR_DATA_OFFSET: usize = 0x0c;

/// Tagged pointer to a Scaleform `String::DataDesc` heap record.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct SfStringHandle(usize);

/// Prefix of the title's movie-load descriptor passed to `movie_address_builder`.
#[repr(C)]
struct MovieLoadDesc {
    request_kind: u32,
    movie_name: SfStringHandle,
}

const _: () = assert!(
    offset_of!(MovieLoadDesc, request_kind) == 0 && offset_of!(MovieLoadDesc, movie_name) == 8
);

/// Movie-address request categories acted on by the prompt hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadKind {
    /// Streaming store finished loading a movie buffer into memory (`kind == 0`).
    StoreHandover,
    /// Existing UI movie requests another movie by logical name (`kind == 3`).
    MovieSubload,
}

impl LoadKind {
    fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::StoreHandover),
            3 => Some(Self::MovieSubload),
            _ => None,
        }
    }
}

type MovieAddrFn =
    unsafe extern "system" fn(*mut c_void, *mut SfStringHandle, *const MovieLoadDesc);
type SfAssignFn = unsafe extern "system" fn(*mut SfStringHandle, *const c_char);

struct TitleCallbacks {
    original_builder: MovieAddrFn,
    sf_assign: SfAssignFn,
}

static INSTALLED_CALLBACKS: OnceLock<TitleCallbacks> = OnceLock::new();

/// Most recently observed input hardware class for [`PromptPreference::Auto`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputHardware {
    KeyboardMouse = 0,
    Xbox = 1,
    PlayStation = 2,
}

impl InputHardware {
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Xbox,
            2 => Self::PlayStation,
            _ => Self::KeyboardMouse,
        }
    }

    const fn diagnostic_label(self) -> &'static str {
        match self {
            Self::KeyboardMouse => "keyboard_mouse",
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
        }
    }
}

static ACTIVE_PREF: atomic::AtomicU8 = atomic::AtomicU8::new(PromptPreference::Auto as u8);
static ACTIVE_CONTEXT: atomic::AtomicU8 = atomic::AtomicU8::new(PromptContext::OnFoot as u8);
static ACTIVE_HARDWARE: atomic::AtomicU8 =
    atomic::AtomicU8::new(InputHardware::KeyboardMouse as u8);

static LOGGED_PC_SERVE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static LOGGED_PS_SERVE: atomic::AtomicBool = atomic::AtomicBool::new(false);

#[repr(u8)]
#[derive(Clone, Copy, Debug)]
enum DiagWarning {
    Unreadable = 0,
    EmptyDraw = 1,
    CacheFull = 2,
}

static WARNED_MASK: atomic::AtomicU8 = atomic::AtomicU8::new(0);

fn emit_warning_once(kind: DiagWarning) {
    let flag = 1u8 << (kind as u8);
    if (WARNED_MASK.fetch_or(flag, atomic::Ordering::Relaxed) & flag) == 0 {
        tracing::warn!(
            reason = ?kind,
            "prompts: retaining stock gamepad icon movie"
        );
    }
}

/// Updates the active user prompt preference (`Auto`, `Pc`, `Xbox`, or `PlayStation`).
pub fn set_preference(pref: PromptPreference) {
    let old = ACTIVE_PREF.swap(pref as u8, atomic::Ordering::Release);
    if old != pref as u8 {
        live::mark_dirty();
    }
}

/// Returns the currently configured prompt preference.
pub fn preference() -> PromptPreference {
    PromptPreference::from_u8(ACTIVE_PREF.load(atomic::Ordering::Acquire))
}

/// Updates the live gameplay/UI context for PC key-cap selection.
pub fn set_prompt_context(ctx: PromptContext) {
    let old = ACTIVE_CONTEXT.swap(ctx as u8, atomic::Ordering::Release);
    if old != ctx as u8 {
        live::mark_dirty();
        tracing::debug!(context = ctx.as_str(), "prompts: context switched");
    }
}

/// Returns the active gameplay/UI prompt context.
pub fn prompt_context() -> PromptContext {
    PromptContext::from_u8(ACTIVE_CONTEXT.load(atomic::Ordering::Acquire))
}

/// Notifies the live Scaleform render-tree hook that bound key tables were updated.
pub(crate) fn notify_live_state_changed() {
    live::mark_dirty();
}

/// Reports whether zero-restart live Scaleform icon swapping is active.
pub fn live_refresh_active() -> bool {
    live::is_active()
}

/// Returns the cumulative count of completed live prompt hot-swaps.
pub fn live_swap_count() -> u64 {
    live::swap_count()
}

/// Updates the active input hardware class used when `preference() == PromptPreference::Auto`.
pub fn set_active_input(is_pad: bool, is_playstation: bool) {
    let next = if !is_pad {
        InputHardware::KeyboardMouse
    } else if is_playstation {
        InputHardware::PlayStation
    } else {
        InputHardware::Xbox
    };
    let old = ACTIVE_HARDWARE.swap(next as u8, atomic::Ordering::Release);
    if old != next as u8 && preference() == PromptPreference::Auto {
        live::mark_dirty();
        let mode = match next {
            InputHardware::KeyboardMouse => "pc_keycaps",
            InputHardware::PlayStation => "playstation",
            InputHardware::Xbox => "xbox",
        };
        tracing::debug!(device = mode, "prompts: auto input device updated");
    }
}

/// Returns the diagnostic label of the most recently active input device.
pub fn active_device_label() -> &'static str {
    InputHardware::from_u8(ACTIVE_HARDWARE.load(atomic::Ordering::Acquire)).diagnostic_label()
}

/// Resolves the prompt style currently in effect (`None` = untouched retail Xbox icons).
pub fn active_style() -> Option<Style> {
    match preference() {
        PromptPreference::Pc => Some(Style::KeyCaps),
        PromptPreference::Xbox => None,
        PromptPreference::PlayStation => Some(Style::PlayStation),
        PromptPreference::Auto => {
            match InputHardware::from_u8(ACTIVE_HARDWARE.load(atomic::Ordering::Acquire)) {
                InputHardware::KeyboardMouse => Some(Style::KeyCaps),
                InputHardware::PlayStation => Some(Style::PlayStation),
                InputHardware::Xbox => None,
            }
        }
    }
}

/// Reports whether the prompt movie interception hook is installed in the title image.
pub fn is_installed() -> bool {
    INSTALLED_CALLBACKS.get().is_some()
}

/// Cached leaked redrawn copy keyed by stock movie bytes, style, and keybind revision.
struct CachedVariant {
    stock_bytes: Box<[u8]>,
    style: Style,
    keys_rev: u64,
    leaked_copy: &'static [u8],
}

/// Snapshot of an icon movie currently held in the title's streaming store.
struct StoreSlot {
    tag: String,
    addr: usize,
    byte_len: usize,
    stock_bytes: Box<[u8]>,
}

/// Thread-safe cache of store-resident icon movies, leaked redrawn copies, and refusals.
struct MovieVault {
    variants: Vec<CachedVariant>,
    rejected: Vec<(Box<[u8]>, Style, u64)>,
    slots: Vec<StoreSlot>,
}

impl MovieVault {
    const fn empty() -> Self {
        Self {
            variants: Vec::new(),
            rejected: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn find_variant(&self, stock: &[u8], style: Style, keys_rev: u64) -> Option<&'static [u8]> {
        for entry in &self.variants {
            if entry.style == style
                && entry.keys_rev == keys_rev
                && entry.stock_bytes.as_ref() == stock
            {
                return Some(entry.leaked_copy);
            }
        }
        None
    }

    fn is_rejected(&self, stock: &[u8], style: Style, keys_rev: u64) -> bool {
        self.rejected
            .iter()
            .any(|(bytes, st, rev)| *st == style && *rev == keys_rev && bytes.as_ref() == stock)
    }

    fn record_rejection(&mut self, stock: &[u8], style: Style, keys_rev: u64) {
        if self.rejected.len() < MAX_CACHED_VARIANTS && !self.is_rejected(stock, style, keys_rev) {
            self.rejected
                .push((stock.to_vec().into_boxed_slice(), style, keys_rev));
        }
    }

    fn update_slot(&mut self, tag: &str, addr: usize, byte_len: usize, stock: Option<Box<[u8]>>) {
        self.slots.retain(|slot| slot.tag != tag);
        if let Some(stock_bytes) = stock {
            if self.slots.len() >= MAX_TRACKED_SLOTS {
                self.slots.remove(0);
            }
            self.slots.push(StoreSlot {
                tag: tag.to_owned(),
                addr,
                byte_len,
                stock_bytes,
            });
        }
    }

    fn lookup_slot(&self, tag: &str, addr: usize, byte_len: usize) -> Option<Box<[u8]>> {
        self.slots
            .iter()
            .find(|s| s.tag == tag && s.addr == addr && s.byte_len == byte_len)
            .map(|s| s.stock_bytes.clone())
    }
}

static VAULT: Mutex<MovieVault> = Mutex::new(MovieVault::empty());

fn lock_vault() -> MutexGuard<'static, MovieVault> {
    VAULT.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Errors returned if installing the prompt movie hook fails validation.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    /// Target pointer slot does not reference executable title code.
    #[error("movie address builder pointer does not target title code")]
    NotATitlePointer,
    /// Hook was already installed in this process.
    #[error("prompt hook was already installed")]
    AlreadyPlaced,
    /// Underlying PE image slot read/write error.
    #[error(transparent)]
    Slot(#[from] SlotError),
}

type InstallResult = Result<(), Refused>;

fn verify_builder_in_code(loaded_img: &LoadedImage, target_va: usize) -> Result<usize, Refused> {
    let base_va = loaded_img.base();
    let rel_rva = target_va
        .checked_sub(base_va)
        .and_then(|delta| u32::try_from(delta).ok());
    match rel_rva {
        Some(rva) if loaded_img.code_address(rva).is_ok() => Ok(target_va),
        _ => Err(Refused::NotATitlePointer),
    }
}

/// Installs the prompt hook locked to a single [`Style`].
///
/// # Safety
/// `loaded_img` must be the mapped title executable matching `hook_cfg` with no title threads running.
pub unsafe fn install(loaded_img: &LoadedImage, cfg: HookOffsets, mode: Style) -> InstallResult {
    let (pref, init_ps) = match mode {
        Style::KeyCaps => (PromptPreference::Pc, false),
        Style::PlayStation => (PromptPreference::PlayStation, true),
    };
    // SAFETY: Preconditions forwarded verbatim from caller.
    unsafe { install_dynamic(loaded_img, cfg, pref, false, init_ps) }
}

/// Installs the prompt hook with dynamic preference switching and initial device state.
///
/// # Safety
/// `loaded_img` must be the mapped title executable matching `hook_cfg` with no title threads running.
pub unsafe fn install_dynamic(
    loaded_img: &LoadedImage,
    hook_cfg: HookOffsets,
    pref: PromptPreference,
    initial_is_pad: bool,
    initial_is_ps: bool,
) -> InstallResult {
    let assign_va = loaded_img.code_address(hook_cfg.string_assign.0)?;
    let builder_slot = hook_cfg.movie_address_builder.0;
    // SAFETY: Caller guarantees image is idle and mapped.
    let raw_builder_va = unsafe { loaded_img.read_pointer(builder_slot) }?;
    let orig_builder_va = verify_builder_in_code(loaded_img, raw_builder_va)?;

    // SAFETY: Both virtual addresses were verified inside mapped title code sections.
    let callbacks = unsafe {
        TitleCallbacks {
            original_builder: std::mem::transmute::<usize, MovieAddrFn>(orig_builder_va),
            sf_assign: std::mem::transmute::<usize, SfAssignFn>(assign_va),
        }
    };
    INSTALLED_CALLBACKS
        .set(callbacks)
        .map_err(|_| Refused::AlreadyPlaced)?;

    set_preference(pref);
    set_active_input(initial_is_pad, initial_is_ps);

    let detour: MovieAddrFn = intercept_movie_address;
    // SAFETY: Caller guarantees no title threads are executing while patching the slot.
    unsafe { loaded_img.write_pointer(builder_slot, detour as usize) }?;

    if let Some(live_offsets) = hook_cfg.live {
        // SAFETY: Title image is idle; `live::install` verifies all 7 sites before patching.
        if let Err(reason) = unsafe { live::install(loaded_img, live_offsets) } {
            tracing::warn!(
                %reason,
                "prompts: live Scaleform hooks declined; using boot-time movie redirect"
            );
        }
    }
    Ok(())
}

/// Parsed Scaleform in-memory movie URL: `memory:$<hex_addr>,<len>,<idx>:<tag>`.
#[derive(PartialEq, Eq, Debug)]
struct MemMovieUrl<'src> {
    addr: usize,
    byte_len: usize,
    label: &'src str,
}

impl<'src> MemMovieUrl<'src> {
    fn parse(raw: &'src str) -> Option<Self> {
        let after_prefix = raw.strip_prefix("memory:$")?;
        let (meta, label) = after_prefix.split_once(':')?;
        let mut parts = meta.split(',');
        let hex_addr = parts.next()?;
        let dec_len = parts.next()?;
        let addr = usize::from_str_radix(hex_addr, 16).ok()?;
        let byte_len = dec_len.parse::<usize>().ok()?;
        if addr == 0 || !(gfx::HEADER_BYTES..=MAX_MOVIE_COPY_BYTES).contains(&byte_len) {
            return None;
        }
        Some(Self {
            addr,
            byte_len,
            label,
        })
    }
}

fn format_mem_url(movie_bytes: &[u8], label: &str) -> Option<CString> {
    let ptr_val = movie_bytes.as_ptr().addr();
    let byte_len = movie_bytes.len();
    let text = format!("memory:${ptr_val:016X},{byte_len},0:{label}");
    CString::new(text).ok()
}

fn format_pegasus_url(movie_bytes: &[u8], logical_name: &str) -> Option<CString> {
    let label = format!("pegasus:{logical_name}");
    format_mem_url(movie_bytes, &label)
}

/// Stack-allocated UTF-8 copy of a Scaleform `String::DataDesc` payload.
struct StackSfString {
    storage: [u8; SF_STR_MAX_BYTES],
    len: usize,
}

impl StackSfString {
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.storage[..self.len]).unwrap_or("")
    }

    /// Reads a NUL-terminated UTF-8 Scaleform string without heap allocation.
    ///
    /// # Safety
    /// `handle` must point to a valid, immutable Scaleform string block for this call.
    unsafe fn read_from(handle: SfStringHandle) -> Option<Self> {
        let base_va = handle.0 & !SF_STR_FLAG_BITS;
        if base_va == 0 {
            return None;
        }
        let text_va = base_va.checked_add(SF_STR_DATA_OFFSET)?;
        let ptr = text_va as *const u8;
        let mut storage = [0u8; SF_STR_MAX_BYTES];
        for idx in 0..SF_STR_MAX_BYTES {
            // SAFETY: Stops strictly at the terminating NUL within `SF_STR_MAX_BYTES`.
            let ch = unsafe { ptr.add(idx).read() };
            if ch == 0 {
                if idx == 0 {
                    return None;
                }
                std::str::from_utf8(&storage[..idx]).ok()?;
                return Some(Self { storage, len: idx });
            }
            storage[idx] = ch;
        }
        None
    }
}

/// Snapshots an uncompressed `GFX` movie from memory referenced by `url`.
///
/// # Safety
/// `url.addr` must remain readable for `url.byte_len` bytes during this call.
unsafe fn snapshot_movie(url: &MemMovieUrl<'_>) -> Option<Box<[u8]>> {
    let src = url.addr as *const u8;
    // SAFETY: `MemMovieUrl::parse` enforces `byte_len >= gfx::HEADER_BYTES`.
    let hdr = unsafe { src.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
    if !gfx::names_movie(&hdr, url.byte_len) {
        return None;
    }
    let mut buf = vec![0u8; url.byte_len];
    // SAFETY: Caller guarantees `url.byte_len` readable bytes at `src`.
    unsafe {
        std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), url.byte_len);
    }
    Some(buf.into_boxed_slice())
}

/// Fetches or lazily synthesizes a leaked redrawn copy of `stock` for `style`.
fn get_or_build_variant(stock: &[u8], style: Style) -> Option<&'static [u8]> {
    let keys_rev = match style {
        Style::KeyCaps => bound_keys_revision(),
        Style::PlayStation => 0,
    };

    {
        let vault = lock_vault();
        if let Some(existing) = vault.find_variant(stock, style, keys_rev) {
            return Some(existing);
        }
        if vault.is_rejected(stock, style, keys_rev) {
            return None;
        }
        if vault.variants.len() >= MAX_CACHED_VARIANTS {
            drop(vault);
            emit_warning_once(DiagWarning::CacheFull);
            return None;
        }
    }

    let font_cell = cell::OnceCell::new();
    let lookup_glyph = |ch: char| font_cell.get_or_init(Fonts::open).glyph(ch);
    let diag_warn = match style.render_movie(stock, &lookup_glyph) {
        Ok(rendered) => {
            let leaked: &'static [u8] = Box::leak(rendered.into_boxed_slice());
            let mut vault = lock_vault();
            if let Some(winner) = vault.find_variant(stock, style, keys_rev) {
                return Some(winner);
            }
            vault.variants.push(CachedVariant {
                stock_bytes: stock.to_vec().into_boxed_slice(),
                style,
                keys_rev,
                leaked_copy: leaked,
            });
            drop(vault);
            let style_name = match style {
                Style::KeyCaps => "PC key-cap",
                Style::PlayStation => "PlayStation",
            };
            tracing::info!(
                bytes = leaked.len(),
                keys_rev,
                style = style_name,
                "prompts: synthesized rewritten icon movie"
            );
            return Some(leaked);
        }
        Err(PromptError::NotPromptSheet) => return None,
        Err(PromptError::UnsupportedLayout) => DiagWarning::Unreadable,
        Err(PromptError::NoShapesGenerated) => DiagWarning::EmptyDraw,
    };

    lock_vault().record_rejection(stock, style, keys_rev);
    emit_warning_once(diag_warn);
    None
}

/// Handles streaming store handover (`kind == 0`), capturing the stock icon sheet.
///
/// # Safety
/// `url` must point to readable movie memory for the duration of this call.
unsafe fn handle_store_handover(
    cbs: &TitleCallbacks,
    out_str: *mut SfStringHandle,
    full_url: &str,
    url: &MemMovieUrl<'_>,
) {
    // SAFETY: Caller guarantees `url` memory is readable.
    let stock_icon = unsafe { snapshot_movie(url) }.filter(|buf| is_icon_movie(buf));
    let live_enabled = live::is_active();

    if live_enabled && let Some(ref stock) = stock_icon {
        live::register_stock_movie(stock.clone(), full_url, url.label);
    }

    let redirect_bytes = if live_enabled {
        None
    } else {
        stock_icon
            .as_ref()
            .and_then(|stock| active_style().and_then(|st| get_or_build_variant(stock, st)))
    };

    lock_vault().update_slot(url.label, url.addr, url.byte_len, stock_icon);

    if let Some(redrawn) = redirect_bytes
        && let Some(c_url) = format_mem_url(redrawn, url.label)
    {
        // SAFETY: Invokes title's own string-assign helper on caller's output handle.
        unsafe { (cbs.sf_assign)(out_str, c_url.as_ptr()) };
    }
}

/// Handles cross-movie loads (`kind == 3`), serving the active style or registering live hints.
fn handle_movie_subload(
    cbs: &TitleCallbacks,
    out_str: *mut SfStringHandle,
    req_name: SfStringHandle,
    full_url: &str,
    url: &MemMovieUrl<'_>,
) {
    let Some(stock) = lock_vault().lookup_slot(url.label, url.addr, url.byte_len) else {
        return;
    };

    if live::is_active() {
        live::register_icon_url_hint(full_url);
        live::register_icon_url_hint(url.label);
        // SAFETY: `req_name` is a valid Scaleform string inside the caller's `MovieLoadDesc`.
        if let Some(name_str) = unsafe { StackSfString::read_from(req_name) } {
            live::register_icon_url_hint(name_str.as_str());
        }
        return;
    }

    let Some(style) = active_style() else {
        return;
    };
    let Some(redrawn) = get_or_build_variant(&stock, style) else {
        return;
    };
    // SAFETY: `req_name` belongs to the caller's load descriptor.
    let Some(name_str) = (unsafe { StackSfString::read_from(req_name) }) else {
        return;
    };
    let Some(c_url) = format_pegasus_url(redrawn, name_str.as_str()) else {
        return;
    };

    // SAFETY: Writes redirected `memory:$...` URL into caller's output string via title helper.
    unsafe { (cbs.sf_assign)(out_str, c_url.as_ptr()) };

    match style {
        Style::KeyCaps if !LOGGED_PC_SERVE.swap(true, atomic::Ordering::Relaxed) => {
            tracing::info!("prompts: served PC key-cap icon movie to UI runtime");
        }
        Style::PlayStation if !LOGGED_PS_SERVE.swap(true, atomic::Ordering::Relaxed) => {
            tracing::info!("prompts: served PlayStation icon movie to UI runtime");
        }
        _ => {}
    }
}

extern "system" fn intercept_movie_address(
    receiver: *mut c_void,
    out_str: *mut SfStringHandle,
    desc: *const MovieLoadDesc,
) {
    let Some(cbs) = INSTALLED_CALLBACKS.get() else {
        return;
    };
    // SAFETY: Forwards exact ABI arguments to the title's original movie address builder.
    unsafe { (cbs.original_builder)(receiver, out_str, desc) };
    if out_str.is_null() || desc.is_null() {
        return;
    }

    // SAFETY: Both pointers are non-null and owned by the caller across this invocation.
    let (load_desc, result_handle) = unsafe { (desc.read_unaligned(), out_str.read_unaligned()) };
    let Some(kind) = LoadKind::from_raw(load_desc.request_kind) else {
        return;
    };
    // SAFETY: `result_handle` was initialized by `original_builder`.
    let Some(url_str) = (unsafe { StackSfString::read_from(result_handle) }) else {
        return;
    };
    let full_url = url_str.as_str();
    let Some(parsed) = MemMovieUrl::parse(full_url) else {
        return;
    };

    match kind {
        // SAFETY: Store handover guarantees the buffer described by `parsed` is readable.
        LoadKind::StoreHandover => unsafe {
            handle_store_handover(cbs, out_str, full_url, &parsed);
        },
        LoadKind::MovieSubload => {
            handle_movie_subload(cbs, out_str, load_desc.movie_name, full_url, &parsed);
        }
    }
}

// Unit tests for URL parsing, Scaleform string reads, and dynamic style switching.
#[cfg(test)]
mod unit_tests {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::Mutex;

    use super::{
        INSTALLED_CALLBACKS, LoadKind, MAX_MOVIE_COPY_BYTES, MemMovieUrl, MovieLoadDesc,
        PromptContext, PromptPreference, SF_STR_MAX_BYTES, SfStringHandle, StackSfString, Style,
        TitleCallbacks, active_style, format_pegasus_url, intercept_movie_address,
        live_refresh_active, prompt_context, set_active_input, set_preference, set_prompt_context,
    };

    fn make_sf_block(text: &[u8]) -> Vec<u64> {
        let mut raw = vec![0u8; 12];
        raw.extend_from_slice(text);
        raw.push(0);
        raw.resize(raw.len().next_multiple_of(8), 0);
        raw.chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn handle_for(block: &[u64]) -> SfStringHandle {
        SfStringHandle(block.as_ptr().addr())
    }

    fn mem_url_block(buf: &[u8], slot_tag: &str) -> Vec<u64> {
        let ptr_va = buf.as_ptr().addr();
        let nbytes = buf.len();
        let formatted = format!("memory:${ptr_va:016X},{nbytes},0:{slot_tag}");
        make_sf_block(formatted.as_bytes())
    }

    static CAPTURED_ASSIGNS: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static SERIAL_HOOK_TESTS: Mutex<()> = Mutex::new(());

    unsafe extern "system" fn mock_builder(
        receiver: *mut c_void,
        out: *mut SfStringHandle,
        _: *const MovieLoadDesc,
    ) {
        // SAFETY: `out` is a valid stack pointer in tests.
        unsafe { out.write(SfStringHandle(receiver.addr())) };
    }

    unsafe extern "system" fn mock_assign(_: *mut SfStringHandle, text: *const c_char) {
        // SAFETY: Hook passes a valid NUL-terminated `CString` pointer.
        let s = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
        CAPTURED_ASSIGNS.lock().unwrap().push(s);
    }

    fn invoke_hook(kind: u32, name_blk: &[u64], answer_blk: &[u64]) -> Vec<String> {
        let desc = MovieLoadDesc {
            request_kind: kind,
            movie_name: handle_for(name_blk),
        };
        let mut out = SfStringHandle(0);
        intercept_movie_address(
            answer_blk.as_ptr().cast_mut().cast(),
            &raw mut out,
            &raw const desc,
        );
        assert_eq!(out.0, answer_blk.as_ptr().addr());
        std::mem::take(&mut *CAPTURED_ASSIGNS.lock().unwrap())
    }

    #[test]
    fn memory_url_parser_validates_bounds_hex_and_tag_roundtrip() {
        let parsed = MemMovieUrl::parse("memory:$00000000DEADBEEF,300,0:slot-a").unwrap();
        assert_eq!(parsed.addr, 0xdead_beef);
        assert_eq!(parsed.byte_len, 300);
        assert_eq!(parsed.label, "slot-a");

        let malformed = [
            "file:/ui/icons",
            "memory:$0,12,0:slot",
            "memory:$CAFEBABE,0,0:slot",
            "memory:$CAFEBABE,7,0:slot",
            "memory:$CAFEBABE,abc,0:slot",
            "memory:$CAFEBABE,12,0",
            "memory:$NOTHEX,12,0:slot",
        ];
        for bad in malformed {
            assert!(MemMovieUrl::parse(bad).is_none(), "{bad}");
        }
        let oversized = format!("memory:$CAFEBABE,{},0:slot", MAX_MOVIE_COPY_BYTES + 1);
        assert!(MemMovieUrl::parse(&oversized).is_none());
        assert!(MemMovieUrl::parse("memory:$CAFEBABE,8,0:slot").is_some());

        let sample = [1u8; 9];
        let encoded = format_pegasus_url(&sample, "hud.icons").unwrap();
        let rt = MemMovieUrl::parse(encoded.to_str().unwrap()).unwrap();
        assert_eq!(rt.addr, sample.as_ptr().addr());
        assert_eq!(rt.byte_len, 9);
        assert_eq!(rt.label, "pegasus:hud.icons");
    }

    #[test]
    fn scaleform_string_reader_strips_flags_and_rejects_edge_cases() {
        let valid_blk = make_sf_block(b"memory:$1,2,0:tag");
        // SAFETY: Valid NUL-terminated test block.
        let parsed =
            unsafe { StackSfString::read_from(SfStringHandle(valid_blk.as_ptr().addr() | 2)) };
        assert_eq!(
            parsed.as_ref().map(StackSfString::as_str),
            Some("memory:$1,2,0:tag")
        );

        let empty_blk = make_sf_block(b"");
        let max_blk = make_sf_block(&[b'a'; SF_STR_MAX_BYTES - 1]);
        let too_long_blk = make_sf_block(&[b'a'; SF_STR_MAX_BYTES]);

        // SAFETY: Null/wrapping handles are rejected before dereference; test blocks are valid.
        let checks = unsafe {
            [
                StackSfString::read_from(SfStringHandle(1)).is_some(),
                StackSfString::read_from(SfStringHandle(usize::MAX)).is_some(),
                StackSfString::read_from(handle_for(&empty_blk)).is_some(),
                StackSfString::read_from(handle_for(&max_blk)).is_some(),
                StackSfString::read_from(handle_for(&too_long_blk)).is_some(),
            ]
        };
        assert_eq!(checks, [false, false, false, true, false]);
    }

    #[test]
    fn load_kind_only_accepts_store_handover_and_movie_subload() {
        assert_eq!(LoadKind::from_raw(0), Some(LoadKind::StoreHandover));
        assert_eq!(LoadKind::from_raw(3), Some(LoadKind::MovieSubload));
        for ignored in [1, 2, 4, u32::MAX] {
            assert_eq!(LoadKind::from_raw(ignored), None);
        }
    }

    #[test]
    fn dynamic_hook_serves_cached_variants_switches_styles_and_evicts_overwritten_tags() {
        let _guard = SERIAL_HOOK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _ = INSTALLED_CALLBACKS.set(TitleCallbacks {
            original_builder: mock_builder,
            sf_assign: mock_assign,
        });
        set_preference(PromptPreference::Auto);
        set_active_input(false, false);

        let name_blk = make_sf_block(b"our.movie");
        let sheet = super::super::playstation::tests::build_title_like_sheet();
        let sheet_clone = sheet.clone();
        let non_icon = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
        let slot_one = mem_url_block(&sheet, "tag-one");
        let slot_two = mem_url_block(&sheet_clone, "tag-two");

        // Subload before store handover leaves original URL untouched.
        assert!(invoke_hook(3, &name_blk, &slot_one).is_empty());

        // Handover rewrites active PC key caps while preserving original store tag.
        let handed = invoke_hook(0, &name_blk, &slot_one);
        assert_eq!(handed.len(), 1);
        let handed_url = MemMovieUrl::parse(&handed[0]).unwrap();
        assert_eq!(handed_url.label, "tag-one");
        assert_ne!(handed_url.addr, sheet.as_ptr().addr());

        // Subload returns the same cached PC buffer tagged with `pegasus:<name>`.
        let pc_served = invoke_hook(3, &name_blk, &slot_one);
        assert_eq!(pc_served.len(), 1);
        let pc_url = MemMovieUrl::parse(&pc_served[0]).unwrap();
        assert_eq!(pc_url.label, "pegasus:our.movie");
        assert_eq!(pc_url.addr, handed_url.addr);
        assert!(invoke_hook(2, &name_blk, &slot_one).is_empty());

        // Switching to Xbox pad under Auto keeps the stock movie unmodified.
        set_active_input(true, false);
        assert_eq!(active_style(), None);
        assert!(invoke_hook(3, &name_blk, &slot_one).is_empty());

        // Switching to PlayStation pad serves a distinct PlayStation buffer.
        set_active_input(true, true);
        assert_eq!(active_style(), Some(Style::PlayStation));
        let ps_served = invoke_hook(3, &name_blk, &slot_one);
        assert_eq!(ps_served.len(), 1);
        assert_ne!(ps_served, pc_served);

        // Returning to KBM serves the previously cached PC buffer.
        set_active_input(false, false);
        assert_eq!(active_style(), Some(Style::KeyCaps));
        assert_eq!(invoke_hook(3, &name_blk, &slot_one), pc_served);

        // Explicit preferences override Auto device tracking.
        set_preference(PromptPreference::Xbox);
        assert_eq!(active_style(), None);
        set_preference(PromptPreference::Pc);
        assert_eq!(active_style(), Some(Style::KeyCaps));
        set_preference(PromptPreference::PlayStation);
        assert_eq!(active_style(), Some(Style::PlayStation));
        set_preference(PromptPreference::Auto);

        // Identical bytes under a second tag reuse the cached leaked allocation.
        let handed_two = invoke_hook(0, &name_blk, &slot_two);
        assert_eq!(handed_two.len(), 1);
        let handed_two_url = MemMovieUrl::parse(&handed_two[0]).unwrap();
        assert_eq!(handed_two_url.label, "tag-two");
        assert_eq!(handed_two_url.addr, pc_url.addr);
        assert_eq!(invoke_hook(3, &name_blk, &slot_two), pc_served);

        // Same tag at a mismatched address is not treated as the tracked movie.
        let moved_blk = mem_url_block(&sheet_clone, "tag-one");
        assert!(invoke_hook(3, &name_blk, &moved_blk).is_empty());

        // Overwriting `tag-one` with a non-icon movie clears `tag-one` while keeping `tag-two`.
        let other_blk = mem_url_block(&non_icon, "tag-one");
        assert!(invoke_hook(0, &name_blk, &other_blk).is_empty());
        assert!(invoke_hook(3, &name_blk, &slot_one).is_empty());
        assert_eq!(invoke_hook(3, &name_blk, &slot_two), pc_served);
    }

    #[test]
    fn prompt_context_atomic_roundtrip_covers_all_six_variants() {
        let _guard = SERIAL_HOOK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        for ctx in PromptContext::ALL {
            set_prompt_context(ctx);
            assert_eq!(prompt_context(), ctx);
        }
        set_prompt_context(PromptContext::OnFoot);
        assert_eq!(prompt_context(), PromptContext::OnFoot);
        assert!(!live_refresh_active());
    }
}
