//! Clean-room live zero-restart Scaleform GFx 4 button-prompt hot-swap engine.
//!
//! Instead of freezing one boot-time `~28 KB` rewritten icon movie in RAM for the
//! entire session, this module lets the title load its stock Xbox icon movie natively
//! and redirects icon `Render::ShapeMeshProvider` instances on the Scaleform render
//! thread across:
//! - Prompt style (`Xbox`, `PlayStation`, `PC KeyCaps`),
//! - Live gameplay/UI context (`OnFoot`, `Menu`, `Wheel`, `LockOn`, `Vehicle`, `Aircraft`),
//! - Live `controls.ini` rebinding revisions (`keys_rev`).
//!
//! Safety & thread-ownership invariants:
//! 1. All 7 Scaleform hook sites are byte-verified before patching any byte; any mismatch
//!    refuses live installation atomically and leaves the boot-time movie redirect active.
//! 2. Main-thread `Render::TreeShape::NodeData` and `GFx::ConstShapeCharacterDef` objects
//!    are never mutated; every variant uses its own immutable native `Render::ShapeMeshProvider`.
//! 3. Every live icon `TreeShape` is backed by a `TreeCacheShape` container (`0..N` child
//!    `TreeCacheShapeLayer`s), so `0 <-> 1 <-> N` layer-count transitions work identically
//!    and `TreeCacheShape::~TreeCacheShape` untracks nodes immediately (zero UAF).
//! 4. Custom-rebind variants retired on `keys_rev` bumps are held for `RETIRE_DELAY_FRAMES`
//!    render frames before invoking Scaleform's native `RefCountImpl::Release` (which calls
//!    `MeshKeySet::DestroyAllKeys` and frees `ShapeMeshProvider` + `ShapeDataDefs`), preventing
//!    both GPU in-flight hazards and unbounded memory growth.

use std::cell::{Cell, OnceCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use pegasus_formats::gfx::{ShapeBody, SolidShapeParts};
use pegasus_loader::LoadedImage;
use pegasus_loader::callhook::{self, Regs};

use super::sys_font::Fonts;
use super::{LiveHookOffsets, PromptContext, Style, bound_keys_revision, icon_shape_ids};

/// Expected x86-64 prologues verified before installing live Scaleform hooks (1.0.2.1).
const PROLOGUE_PUSH8: [u8; 12] = [
    0x41, 0x57, // push r15
    0x41, 0x56, // push r14
    0x41, 0x55, // push r13
    0x41, 0x54, // push r12
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
];
const PROLOGUE_TCS_DTOR: [u8; 6] = [
    0x56, // push rsi
    0x57, // push rdi
    0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
];

/// Scaleform `GFx::ShapeDataDefs` struct size (`0x50` B) and `WithStyle` flag (`0x10`).
const SHAPE_DATA_DEFS_BYTES: usize = 0x50;
const SHAPE_FLAG_WITH_STYLE: u8 = 0x10;
/// Scaleform `Render::FillStyleType` size (`0x10` B: `u32 BGRA` + `u64 pFill`).
const FILL_STYLE_BYTES: usize = 0x10;
/// Scaleform `Render::ShapeMeshProvider` size (`0x90` B).
const SHAPE_MESH_PROVIDER_BYTES: usize = 0x90;
/// Scaleform `Render::TreeCacheShape` size (`0xa0` B) and allocation stat id (`0x47`).
const TREE_CACHE_SHAPE_BYTES: usize = 0xa0;
const TREE_CACHE_STAT_ID: u32 = 0x47;
/// Scaleform `Render::TreeShape::NodeData` size (`0xa0` B).
const TREE_SHAPE_NODE_DATA_BYTES: usize = 0xa0;
/// Scaleform `String::DataDesc` text offset (`0x0c`) and low flag mask (`3`).
const SF_STRING_FLAG_MASK: usize = 3;
const SF_STRING_TEXT_OFFSET: usize = 0x0c;

/// Display frames to retain a retired keybind revision before calling `RefCountImpl::Release`.
const RETIRE_DELAY_FRAMES: u64 = 8;
/// Hard ceiling on queued retired revisions to guarantee bounded memory.
const MAX_RETIRED_VARIANTS: usize = 16;

/// Resolved runtime addresses of all verified Scaleform functions and globals.
#[derive(Clone, Copy)]
struct LiveAddrs {
    global_heap_ptr: usize,
    shape_data_defs_vtable: usize,
    shape_mesh_provider_ctor: usize,
    refcount_add_ref: usize,
    refcount_release: usize,
    tree_cache_shape_ctor: usize,
    tree_cache_shape_update_subtree: usize,
    tree_node_get_data: usize,
    state_bag_get_state: usize,
    tree_cache_root_add_to_update: usize,
    tree_cache_root_flush_updates: usize,
    tree_cache_root_update_tree_data: usize,
}

static LIVE_ADDRS: OnceLock<LiveAddrs> = OnceLock::new();
static LIVE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Monotonic target-state counter incremented whenever style, device, context, or keybinds change.
static DESIRED_GEN: AtomicU64 = AtomicU64::new(1);
/// Last `DESIRED_GEN` applied by the render thread.
static APPLIED_GEN: AtomicU64 = AtomicU64::new(0);
/// Diagnostic counter of completed live icon swaps.
static SWAP_COUNT: AtomicU64 = AtomicU64::new(0);

/// Fast lock-free address-range filter for captured icon `ShapeMeshProvider*` pointers.
/// Non-icon shapes fail these two integer compares in ~1 ns without touching any mutex.
static MIN_ORIG_PROVIDER: AtomicUsize = AtomicUsize::new(usize::MAX);
static MAX_ORIG_PROVIDER: AtomicUsize = AtomicUsize::new(0);

/// Desired icon variant key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum VariantKey {
    /// Stock untouched Xbox shapes (zero extra allocations; uses original `p_orig` directly).
    Xbox,
    /// PlayStation DualSense / DualShock glyphs.
    PlayStation,
    /// Context-aware PC keyboard & mouse key caps for a specific `controls.ini` revision.
    Pc {
        context: PromptContext,
        keys_rev: u64,
    },
}

impl VariantKey {
    /// Packs the current desired style, context, and keybind revision into a [`VariantKey`].
    #[must_use]
    pub(crate) fn resolve(style: Option<Style>, context: PromptContext, keys_rev: u64) -> Self {
        match style {
            None => Self::Xbox,
            Some(Style::PlayStation) => Self::PlayStation,
            Some(Style::KeyCaps) => Self::Pc { context, keys_rev },
        }
    }

    /// Compact 64-bit signature uniquely identifying `(kind, context, keys_rev)`.
    #[must_use]
    pub(crate) const fn signature(self) -> u64 {
        match self {
            Self::Xbox => 1,
            Self::PlayStation => 2,
            Self::Pc { context, keys_rev } => {
                // Bit 0..2 = tag (3), bits 3..7 = context (0..5), upper 56 bits = keys_rev + 1.
                3 | ((context as u64) << 3) | (keys_rev.wrapping_add(1) << 8)
            }
        }
    }

    /// Short diagnostic label for logs.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
            Self::Pc { context, .. } => context.as_str(),
        }
    }
}

/// Pure-Rust retirement queue tracking aged custom-keybind variants for safe deferred release.
#[derive(Debug)]
struct RetireQueue<T> {
    items: VecDeque<(u64, T)>,
}

impl<T> RetireQueue<T> {
    fn new() -> Self {
        Self {
            items: VecDeque::new(),
        }
    }
    fn push(&mut self, current_frame: u64, item: T) -> Option<T> {
        let evicted = if self.items.len() >= MAX_RETIRED_VARIANTS {
            self.items.pop_front().map(|(_, old)| old)
        } else {
            None
        };
        self.items.push_back((current_frame, item));
        evicted
    }

    fn drain_ready(&mut self, current_frame: u64) -> Vec<T> {
        let mut ready = Vec::new();
        while let Some(&(retired_frame, _)) = self.items.front() {
            if current_frame.saturating_sub(retired_frame) >= RETIRE_DELAY_FRAMES {
                if let Some((_, item)) = self.items.pop_front() {
                    ready.push(item);
                }
            } else {
                break;
            }
        }
        ready
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.items.len()
    }
}

/// Shared stock icon movie registry written by `movie_address_builder` and `GFx_DefineShapeLoader`.
#[derive(Default)]
struct IconRegistry {
    /// Original untouched stock Xbox `.gfx` bytes of the recognised icon movie.
    stock_movie: Option<Box<[u8]>>,
    /// Shape character IDs belonging to recognised icons in `stock_movie`.
    icon_shapes: HashSet<u16>,
    /// URL substrings / tags identifying loads of the icon movie (for `LoadTaskData::FileURL`).
    url_tags: Vec<String>,
    /// Map from captured stock `ShapeMeshProvider*` (`p_orig`) -> `shape_id`.
    orig_to_shape: HashMap<usize, u16>,
}

static ICON_REGISTRY: Mutex<Option<IconRegistry>> = Mutex::new(None);

fn lock_registry() -> std::sync::MutexGuard<'static, Option<IconRegistry>> {
    ICON_REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// One native Scaleform `Render::ShapeMeshProvider*` backed by our Rust-owned SWF path bytes.
///
/// Drop order invariant: Scaleform's `RefCountImpl::Release(provider)` MUST execute before
/// `_path_bytes` is deallocated so `ShapeMeshProvider::~ShapeMeshProvider` and
/// `ShapeDataDefs::~ShapeDataDefs` never see dangling path memory.
struct OwnedShapeProvider {
    provider: usize,
    /// Kept alive until after `RefCountImpl::Release(provider)` finishes.
    _path_bytes: Box<[u8]>,
}

impl Drop for OwnedShapeProvider {
    fn drop(&mut self) {
        if self.provider != 0
            && let Some(addrs) = LIVE_ADDRS.get()
        {
            // SAFETY: `self.provider` is a live native `ShapeMeshProvider` allocated on
            // `Memory::pGlobalHeap` with refcount owned by us; releasing it runs
            // `MeshKeySet::DestroyAllKeys` and frees `ShapeMeshProvider` + `ShapeDataDefs`
            // before `_path_bytes` is dropped immediately afterward.
            unsafe {
                let release: unsafe extern "system" fn(*mut u8) =
                    std::mem::transmute(addrs.refcount_release);
                release(self.provider as *mut u8);
            }
            self.provider = 0;
        }
    }
}

/// All built replacement `ShapeMeshProvider*` instances for one [`VariantKey`].
struct BuiltVariant {
    shapes: HashMap<u16, OwnedShapeProvider>,
}

/// Render-thread-managed cache of built prompt variants and live icon `TreeCacheShape*` nodes.
struct RenderState {
    /// Cached PlayStation variant (built lazily once).
    playstation: Option<BuiltVariant>,
    /// Cached PC key-cap variants per [`PromptContext`], tagged with `keys_rev`.
    pc: [Option<(u64, BuiltVariant)>; PromptContext::COUNT],
    /// Retired older `keys_rev` PC variants awaiting frame-delayed release.
    retired: RetireQueue<BuiltVariant>,
    /// Currently active variant key on the render thread.
    active_key: VariantKey,
    /// Currently active variant signature (`VariantKey::signature`).
    active_sig: u64,
    /// Fast lookup map from `p_orig` -> replacement `ShapeMeshProvider*` for `active_key`.
    /// Only entries whose replacement differs from `p_orig` are present (empty for `Xbox`).
    active_map: HashMap<usize, usize>,
    /// Number of captured `orig_to_shape` entries reflected in `active_map`.
    synced_orig_count: usize,
    /// Currently live icon `TreeCacheShape*` nodes -> last applied variant signature.
    live_nodes: HashMap<usize, u64>,
    /// Monotonic count of `Renderer2DImpl::Display` calls observed.
    display_frame: u64,
}

impl RenderState {
    fn new() -> Self {
        Self {
            playstation: None,
            pc: std::array::from_fn(|_| None),
            retired: RetireQueue::new(),
            active_key: VariantKey::Xbox,
            active_sig: 0,
            active_map: HashMap::new(),
            synced_orig_count: 0,
            live_nodes: HashMap::new(),
            display_frame: 0,
        }
    }
}

static RENDER_STATE: Mutex<Option<RenderState>> = Mutex::new(None);

fn lock_render_state() -> std::sync::MutexGuard<'static, Option<RenderState>> {
    RENDER_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returns `true` when the Scaleform GFx 4 live prompt hot-swap hooks are installed.
pub(crate) fn is_active() -> bool {
    LIVE_ACTIVE.load(Ordering::Acquire)
}

/// Returns the total number of live prompt swaps completed so far (for diagnostics/proofs).
pub(crate) fn swap_count() -> u64 {
    SWAP_COUNT.load(Ordering::Relaxed)
}

/// Signals the render thread that style, device, prompt context, or key bindings changed.
pub(crate) fn mark_dirty() {
    DESIRED_GEN.fetch_add(1, Ordering::Release);
}

/// Records the untouched stock Xbox icon movie and its streaming URL/tag when `live` is active.
pub(crate) fn register_stock_movie(stock_movie: Box<[u8]>, full_url: &str, tag: &str) {
    let Some(shapes) = icon_shape_ids(&stock_movie) else {
        return;
    };
    let shape_count = shapes.len();
    let movie_len = stock_movie.len();
    let mut guard = lock_registry();
    let reg = guard.get_or_insert_with(IconRegistry::default);
    if reg.stock_movie.is_none() {
        reg.stock_movie = Some(stock_movie);
        reg.icon_shapes = shapes;
        tracing::info!(
            bytes = movie_len,
            icon_shapes = shape_count,
            tag,
            "prompts(live): captured stock Xbox icon movie for zero-restart live hot-swap"
        );
    }
    for hint in [full_url, tag] {
        if !hint.is_empty() && !reg.url_tags.iter().any(|t| t == hint) {
            reg.url_tags.push(hint.to_owned());
        }
    }
    drop(guard);
    mark_dirty();
}

/// Records an additional movie name / URL tag seen during `LoadedByAMovie` icon movie loads.
pub(crate) fn register_icon_url_hint(tag: &str) {
    if tag.is_empty() {
        return;
    }
    let mut guard = lock_registry();
    let reg = guard.get_or_insert_with(IconRegistry::default);
    if !reg.url_tags.iter().any(|t| t == tag) {
        reg.url_tags.push(tag.to_owned());
    }
}

/// Installs all 7 byte-verified Scaleform GFx 4 live hot-swap hooks.
///
/// Atomic all-or-nothing pre-verification: if ANY target address or expected byte sequence
/// does not match the loaded title image, zero patches are written and `Err` is returned so
/// callers fall back cleanly to boot-time prompt redirection.
///
/// # Safety
/// `image` must be the mapped and bound title image with no title threads executing yet.
pub(crate) unsafe fn install(image: &LoadedImage, offsets: LiveHookOffsets) -> Result<(), String> {
    if LIVE_ACTIVE.load(Ordering::Acquire) {
        return Ok(());
    }

    let base = image.base();
    let code_va = |off: super::CodeOffset, name: &str| -> Result<usize, String> {
        image
            .code_address(off.0)
            .map_err(|e| format!("{name} ({:#x}): {e}", off.0))
    };
    let ptr_va = |off: super::PointerOffset| -> usize { base.wrapping_add(off.0 as usize) };

    let define_call_va = code_va(
        offsets.define_shape_register_call,
        "define_shape_register_call",
    )?;
    let define_callee_va = code_va(
        offsets.define_shape_register_callee,
        "define_shape_register_callee",
    )?;
    let update_cache_va = code_va(offsets.tree_shape_update_cache, "tree_shape_update_cache")?;
    let update_subtree_va = code_va(
        offsets.tree_cache_shape_update_subtree,
        "tree_cache_shape_update_subtree",
    )?;
    let tcs_dtor_va = code_va(offsets.tree_cache_shape_dtor, "tree_cache_shape_dtor")?;
    let sort_key_va = code_va(offsets.build_shape_sort_key, "build_shape_sort_key")?;
    let mesh_key_va = code_va(offsets.create_mesh_key, "create_mesh_key")?;
    let display_va = code_va(offsets.renderer2d_display, "renderer2d_display")?;

    let addrs = LiveAddrs {
        global_heap_ptr: ptr_va(offsets.global_heap_ptr),
        shape_data_defs_vtable: ptr_va(offsets.shape_data_defs_vtable),
        shape_mesh_provider_ctor: code_va(
            offsets.shape_mesh_provider_ctor,
            "shape_mesh_provider_ctor",
        )?,
        refcount_add_ref: code_va(offsets.refcount_add_ref, "refcount_add_ref")?,
        refcount_release: code_va(offsets.refcount_release, "refcount_release")?,
        tree_cache_shape_ctor: code_va(offsets.tree_cache_shape_ctor, "tree_cache_shape_ctor")?,
        tree_cache_shape_update_subtree: update_subtree_va,
        tree_node_get_data: code_va(offsets.tree_node_get_data, "tree_node_get_data")?,
        state_bag_get_state: code_va(offsets.state_bag_get_state, "state_bag_get_state")?,
        tree_cache_root_add_to_update: code_va(
            offsets.tree_cache_root_add_to_update,
            "tree_cache_root_add_to_update",
        )?,
        tree_cache_root_flush_updates: code_va(
            offsets.tree_cache_root_flush_updates,
            "tree_cache_root_flush_updates",
        )?,
        tree_cache_root_update_tree_data: code_va(
            offsets.tree_cache_root_update_tree_data,
            "tree_cache_root_update_tree_data",
        )?,
    };

    // Pre-verify ALL 7 hook sites before patching a single byte.
    // SAFETY: every VA was validated inside mapped code sections by `image.code_address`.
    unsafe {
        let call_bytes = std::slice::from_raw_parts(define_call_va as *const u8, 5);
        if !callhook::is_call_to(call_bytes, define_call_va, define_callee_va) {
            return Err(format!(
                "define_shape_register_call at {define_call_va:#x} ({call_bytes:02x?}) does not call {define_callee_va:#x}"
            ));
        }
        for (name, va, expected) in [
            (
                "tree_shape_update_cache",
                update_cache_va,
                &PROLOGUE_PUSH8[..],
            ),
            (
                "tree_cache_shape_update_subtree",
                update_subtree_va,
                &PROLOGUE_PUSH8[..],
            ),
            ("tree_cache_shape_dtor", tcs_dtor_va, &PROLOGUE_TCS_DTOR[..]),
            ("build_shape_sort_key", sort_key_va, &PROLOGUE_PUSH8[..]),
            ("create_mesh_key", mesh_key_va, &PROLOGUE_PUSH8[..]),
            ("renderer2d_display", display_va, &PROLOGUE_PUSH8[..]),
        ] {
            let actual = std::slice::from_raw_parts(va as *const u8, expected.len());
            if actual != expected {
                return Err(format!(
                    "{name} at {va:#x} bytes {actual:02x?} != expected {expected:02x?}"
                ));
            }
        }
    }

    let _ = LIVE_ADDRS.set(addrs);

    // SAFETY: all 7 sites passed exact byte verification and no title thread is running yet.
    unsafe {
        callhook::redirect_call(define_call_va, define_callee_va, on_define_shape_register)
            .map_err(|e| format!("hook define_shape_register: {e}"))?;
        callhook::hook_entry(update_cache_va, &PROLOGUE_PUSH8, on_tree_shape_update_cache)
            .map_err(|e| format!("hook tree_shape_update_cache: {e}"))?;
        callhook::hook_entry(
            update_subtree_va,
            &PROLOGUE_PUSH8,
            on_tree_cache_shape_update_subtree,
        )
        .map_err(|e| format!("hook tree_cache_shape_update_subtree: {e}"))?;
        callhook::hook_entry(tcs_dtor_va, &PROLOGUE_TCS_DTOR, on_tree_cache_shape_dtor)
            .map_err(|e| format!("hook tree_cache_shape_dtor: {e}"))?;
        callhook::hook_entry(sort_key_va, &PROLOGUE_PUSH8, on_build_shape_sort_key)
            .map_err(|e| format!("hook build_shape_sort_key: {e}"))?;
        callhook::hook_entry(mesh_key_va, &PROLOGUE_PUSH8, on_create_mesh_key)
            .map_err(|e| format!("hook create_mesh_key: {e}"))?;
        callhook::hook_entry(display_va, &PROLOGUE_PUSH8, on_renderer2d_display)
            .map_err(|e| format!("hook renderer2d_display: {e}"))?;
    }

    LIVE_ACTIVE.store(true, Ordering::Release);
    tracing::info!(
        "prompts(live): installed 7 byte-verified Scaleform GFx 4 live prompt hot-swap hooks"
    );
    Ok(())
}

/// Fast lock-free check whether `ptr` falls inside the range of captured icon providers.
#[inline]
fn maybe_icon_provider(ptr: usize) -> bool {
    let min = MIN_ORIG_PROVIDER.load(Ordering::Acquire);
    let max = MAX_ORIG_PROVIDER.load(Ordering::Acquire);
    ptr >= min && ptr <= max && min <= max
}

/// Reads a Scaleform `String` (`(ptr & !3) + 0x0c`) into a stack UTF-8 buffer.
unsafe fn read_sf_string(raw_desc: usize) -> Option<String> {
    let desc = raw_desc & !SF_STRING_FLAG_MASK;
    if desc < 0x10000 {
        return None;
    }
    let ptr = desc.checked_add(SF_STRING_TEXT_OFFSET)? as *const u8;
    let mut buf = [0u8; 512];
    for (i, slot) in buf.iter_mut().enumerate() {
        // SAFETY: Scaleform `String::DataDesc` stores NUL-terminated UTF-8 at `+0x0c`.
        let b = unsafe { ptr.add(i).read() };
        if b == 0 {
            return std::str::from_utf8(&buf[..i]).ok().map(str::to_owned);
        }
        *slot = b;
    }
    None
}

/// Allocates `size` bytes from Scaleform's global `Memory::pGlobalHeap` (`vtable + 0x50`).
unsafe fn sf_global_alloc(addrs: &LiveAddrs, size: usize) -> *mut u8 {
    // SAFETY: `global_heap_ptr` holds `Memory::pGlobalHeap*`; `vtable + 0x50` is `Alloc(heap, size, stat)`.
    unsafe {
        let heap = *(addrs.global_heap_ptr as *const *mut u8);
        if heap.is_null() {
            return std::ptr::null_mut();
        }
        let vtable = *(heap as *const *const usize);
        let alloc_fn: unsafe extern "system" fn(*mut u8, usize, *const u32) -> *mut u8 =
            std::mem::transmute(*vtable.add(0x50 / 8));
        alloc_fn(heap, size, std::ptr::null())
    }
}

/// Allocates `size` bytes on the same heap as `near_obj` (`vtable + 0x70`, `AllocAutoHeap`).
unsafe fn sf_alloc_auto_heap(
    addrs: &LiveAddrs,
    near_obj: *const u8,
    size: usize,
    stat: u32,
) -> *mut u8 {
    // SAFETY: mirrors `TreeShape::NodeData::updateCache` (`0x140182af9..0x140182b18`).
    unsafe {
        let heap = *(addrs.global_heap_ptr as *const *mut u8);
        if heap.is_null() {
            return std::ptr::null_mut();
        }
        let vtable = *(heap as *const *const usize);
        let alloc_fn: unsafe extern "system" fn(*mut u8, *const u8, usize, *const u32) -> *mut u8 =
            std::mem::transmute(*vtable.add(0x70 / 8));
        let stat_id = stat;
        alloc_fn(heap, near_obj, size, &raw const stat_id)
    }
}

/// Constructs a native Scaleform `Render::ShapeMeshProvider*` from decoded [`SolidShapeParts`].
///
/// Allocates `GFx::ShapeDataDefs` (`0x50` B), one `Render::FillStyleType` (`0x10` B, BGRA
/// `0xAARRGGBB` solid color), and `Render::ShapeMeshProvider` (`0x90` B) via `Memory::pGlobalHeap`,
/// then initializes `ShapeMeshProvider` with Scaleform's own constructor (`0x140773210`).
unsafe fn build_native_shape_provider(
    addrs: &LiveAddrs,
    parts: SolidShapeParts,
) -> Option<OwnedShapeProvider> {
    let path_bytes = parts.path_bytes.into_boxed_slice();
    let path_ptr = path_bytes.as_ptr();

    // SAFETY: allocates native Scaleform structs on `Memory::pGlobalHeap` and initializes them
    // with the exact field layout verified in `GFx_DefineShapeLoader` (`0x144596260`) and
    // `ShapeDataDefs::Read` (`0x1407d6180`).
    unsafe {
        let fill_mem = sf_global_alloc(addrs, FILL_STYLE_BYTES);
        if fill_mem.is_null() {
            return None;
        }
        let [r, g, b, a] = parts.rgba;
        let bgra = u32::from_le_bytes([b, g, r, a]);
        fill_mem.cast::<u32>().write(bgra);
        fill_mem.add(8).cast::<u64>().write(0);

        let data_mem = sf_global_alloc(addrs, SHAPE_DATA_DEFS_BYTES);
        if data_mem.is_null() {
            let heap = *(addrs.global_heap_ptr as *const *mut u8);
            let vtable = *(heap as *const *const usize);
            let free_fn: unsafe extern "system" fn(*mut u8, *mut u8) =
                std::mem::transmute(*vtable.add(0x60 / 8));
            free_fn(heap, fill_mem);
            return None;
        }
        std::ptr::write_bytes(data_mem, 0, SHAPE_DATA_DEFS_BYTES);
        data_mem.cast::<usize>().write(addrs.shape_data_defs_vtable);
        data_mem.add(0x08).cast::<u32>().write(1); // RefCount = 1
        data_mem.add(0x10).cast::<*const u8>().write(path_ptr);
        data_mem.add(0x18).write(SHAPE_FLAG_WITH_STYLE);
        data_mem.add(0x20).cast::<*mut u8>().write(fill_mem);
        data_mem.add(0x28).cast::<u32>().write(1); // FillStylesNum = 1
        data_mem.add(0x2c).cast::<u32>().write(0); // StrokeStylesNum = 0
        let rect: [f32; 4] = [
            parts.bounds_twips[0] as f32,
            parts.bounds_twips[1] as f32,
            parts.bounds_twips[2] as f32,
            parts.bounds_twips[3] as f32,
        ];
        data_mem.add(0x30).cast::<[f32; 4]>().write(rect); // Bounds
        data_mem.add(0x40).cast::<[f32; 4]>().write(rect); // RectBounds

        let provider_mem = sf_global_alloc(addrs, SHAPE_MESH_PROVIDER_BYTES);
        if provider_mem.is_null() {
            let release: unsafe extern "system" fn(*mut u8) =
                std::mem::transmute(addrs.refcount_release);
            release(data_mem);
            return None;
        }

        let ctor: unsafe extern "system" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
            std::mem::transmute(addrs.shape_mesh_provider_ctor);
        ctor(provider_mem, data_mem, std::ptr::null_mut());

        // `ShapeMeshProvider::ctor` called `AddRef(data_mem)`, so drop our creation ref
        // leaving `ShapeMeshProvider` as sole owner (`refcount == 1`).
        let release: unsafe extern "system" fn(*mut u8) =
            std::mem::transmute(addrs.refcount_release);
        release(data_mem);

        Some(OwnedShapeProvider {
            provider: provider_mem as usize,
            _path_bytes: path_bytes,
        })
    }
}

/// Builds a [`BuiltVariant`] for `PlayStation` or `Pc(context)` from the captured stock movie.
fn build_variant(addrs: &LiveAddrs, stock_movie: &[u8], key: VariantKey) -> Option<BuiltVariant> {
    let fonts = OnceCell::new();
    let glyph = |ch: char| fonts.get_or_init(Fonts::open).glyph(ch);
    let bodies: Vec<ShapeBody> = match key {
        VariantKey::Xbox => {
            return Some(BuiltVariant {
                shapes: HashMap::new(),
            });
        }
        VariantKey::PlayStation => {
            super::playstation::playstation_shapes(stock_movie, &glyph).ok()?
        }
        VariantKey::Pc { context, .. } => {
            super::key_cap_shapes_for_context(stock_movie, context, &glyph).ok()?
        }
    };
    let mut shapes = HashMap::with_capacity(bodies.len());
    for body in bodies {
        let Some(parts) = body.solid_parts() else {
            continue;
        };
        let id = parts.id;
        // SAFETY: called on the Scaleform render thread with verified `LiveAddrs`.
        if let Some(owned) = unsafe { build_native_shape_provider(addrs, parts) } {
            shapes.insert(id, owned);
        }
    }
    if shapes.is_empty() {
        return None;
    }
    Some(BuiltVariant { shapes })
}

/// Computes the current desired [`VariantKey`] from `prompts::hook` atomics.
fn desired_variant_key() -> VariantKey {
    VariantKey::resolve(
        super::hook::active_style(),
        super::hook::prompt_context(),
        bound_keys_revision(),
    )
}

/// Ensures `RenderState::active_map` reflects `target_key`, building & caching native
/// `ShapeMeshProvider*` instances lazily and retiring stale `keys_rev` variants.
///
/// Returns `(changed, retired_to_drop_outside_lock)`.
fn sync_active_variant(
    rs: &mut RenderState,
    addrs: &LiveAddrs,
    stock_movie: &[u8],
    orig_to_shape: &HashMap<usize, u16>,
    target_key: VariantKey,
) -> (bool, Vec<BuiltVariant>) {
    let target_sig = target_key.signature();
    let needs_rebuild = rs.active_sig != target_sig || rs.synced_orig_count != orig_to_shape.len();
    if !needs_rebuild {
        return (false, Vec::new());
    }

    let mut drop_now = Vec::new();
    match target_key {
        VariantKey::Xbox => {}
        VariantKey::PlayStation => {
            if rs.playstation.is_none() {
                rs.playstation = build_variant(addrs, stock_movie, target_key);
            }
        }
        VariantKey::Pc { context, keys_rev } => {
            let slot = &mut rs.pc[context.index()];
            let stale = slot.as_ref().is_none_or(|(rev, _)| *rev != keys_rev);
            if stale {
                if let Some((_, old)) = slot.take()
                    && let Some(evicted) = rs.retired.push(rs.display_frame, old)
                {
                    drop_now.push(evicted);
                }
                if let Some(built) = build_variant(addrs, stock_movie, target_key) {
                    *slot = Some((keys_rev, built));
                }
            }
        }
    }

    rs.active_map.clear();
    let variant_shapes: Option<&HashMap<u16, OwnedShapeProvider>> = match target_key {
        VariantKey::Xbox => None,
        VariantKey::PlayStation => rs.playstation.as_ref().map(|v| &v.shapes),
        VariantKey::Pc { context, .. } => rs.pc[context.index()].as_ref().map(|(_, v)| &v.shapes),
    };
    if let Some(shapes) = variant_shapes {
        for (&orig_ptr, &shape_id) in orig_to_shape {
            if let Some(owned) = shapes.get(&shape_id) {
                rs.active_map.insert(orig_ptr, owned.provider);
            }
        }
    }

    let changed = rs.active_sig != target_sig;
    rs.active_key = target_key;
    rs.active_sig = target_sig;
    rs.synced_orig_count = orig_to_shape.len();
    (changed, drop_now)
}

/// Looks up the active replacement `ShapeMeshProvider*` for `orig_provider`, if any.
#[inline]
fn resolve_active_provider(orig_provider: usize) -> Option<usize> {
    if !maybe_icon_provider(orig_provider) {
        return None;
    }
    let guard = lock_render_state();
    let rs = guard.as_ref()?;
    rs.active_map.get(&orig_provider).copied()
}

/// Destroys all child `TreeCacheShapeLayer`s of a `TreeCacheShape` container using the exact
/// unlink + scalar deleting destructor sequence from `TreeCacheShape::~TreeCacheShape` (`0x140182508`).
unsafe fn destroy_tree_cache_shape_children(tcs: *mut u8) {
    // SAFETY: `tcs` is a live `Render::TreeCacheShape` owned by the render thread;
    // `tcs + 0x60` is the intrusive `List<TreeCacheNode>` sentinel, and `tcs + 0x78` is `GetFirst()`.
    unsafe {
        let sentinel = tcs.add(0x60) as usize;
        loop {
            let child = *(tcs.add(0x78) as *const *mut u8);
            if child.is_null() || (child as usize) == sentinel {
                break;
            }
            let prev = *(child.add(0x10) as *const *mut u8);
            let next = *(child.add(0x18) as *const *mut u8);
            *(prev.add(0x18) as *mut *mut u8) = next;
            *(next.add(0x10) as *mut *mut u8) = prev;
            *(child.add(0x18) as *mut usize) = usize::MAX;
            *(child.add(0x10) as *mut usize) = 0;
            *(child.add(0x30) as *mut usize) = 0;
            let vtable = *(child as *const *const usize);
            let dtor: unsafe extern "system" fn(*mut u8, u32) = std::mem::transmute(*vtable);
            dtor(child, 1);
        }
    }
}

/// Computes the exact `TreeCacheShape` constructor flags matching `TreeShape::NodeData::updateCache`
/// (`0x140182a0c..0x140182a78`).
unsafe fn compute_tcs_flags(addrs: &LiveAddrs, node_data: *const u8, parent: *const u8) -> u32 {
    // SAFETY: `node_data` is a live `TreeShape::NodeData`, `parent` is a `TreeCacheNode*` or null.
    unsafe {
        let nd_flags = u32::from(*(node_data.add(0x0a) as *const u16));
        let mut flags = (nd_flags & 0x21) | ((nd_flags << 1) & 0x40);
        let (parent_4a, parent_edge_aa) = if !parent.is_null() {
            let p4a = u32::from(*(parent.add(0x4a) as *const u16));
            (p4a, p4a & 0x0c)
        } else {
            (0, 4)
        };
        let edge_aa = if parent_edge_aa == 0x0c {
            0x0c
        } else {
            let own = nd_flags & 0x0c;
            if own != 0 { own } else { parent_edge_aa }
        };
        flags |= (nd_flags & 0x200) | (parent_4a & 0xc0) | edge_aa;
        let get_state: unsafe extern "system" fn(*const u8, u32) -> *const u8 =
            std::mem::transmute(addrs.state_bag_get_state);
        if !get_state(node_data.add(0x40), 2).is_null() {
            flags |= 0x80;
        }
        flags
    }
}

/// Hook 1: Intercepts `LoadTaskData::AddResource` inside `GFx_DefineShapeLoader` (`0x144596321`)
/// to map every stock icon `ShapeMeshProvider*` (`p_orig`) to its `shape_id`.
unsafe extern "C" fn on_define_shape_register(regs: *mut Regs) {
    let Some(addrs) = LIVE_ADDRS.get() else {
        return;
    };
    // SAFETY: `regs` is the saved Win64 frame right before `call 0x1407d4e40(rcx=LoadTaskData, rdx=&ResId, r8=ConstShapeCharacterDef)`.
    let (load_task_data, res_id_ptr, shape_def) = unsafe {
        let f = &*regs;
        (f.rcx as *const u8, f.rdx as *const u32, f.r8 as *const u8)
    };
    if load_task_data.is_null() || res_id_ptr.is_null() || shape_def.is_null() {
        return;
    }

    // SAFETY: `[LoadTaskData + 0x48]` is the Scaleform `String` URL of the loading movie.
    let url_desc = unsafe { *(load_task_data.add(0x48) as *const usize) };
    let Some(url) = (unsafe { read_sf_string(url_desc) }) else {
        return;
    };

    let shape_id_raw = unsafe { *res_id_ptr };
    let Ok(shape_id) = u16::try_from(shape_id_raw) else {
        return;
    };

    let mut guard = lock_registry();
    let Some(reg) = guard.as_mut() else {
        return;
    };
    if !reg.icon_shapes.contains(&shape_id) {
        return;
    }
    let url_matches = reg.url_tags.iter().any(|tag| url.contains(tag.as_str()));
    if !url_matches {
        return;
    }

    // SAFETY: `[ConstShapeCharacterDef + 0x20]` is `Ptr<Render::ShapeMeshProvider>`.
    let orig_provider = unsafe { *(shape_def.add(0x20) as *const usize) };
    if orig_provider == 0 {
        return;
    }
    if reg.orig_to_shape.insert(orig_provider, shape_id).is_none() {
        // Hold one strong reference to `orig_provider` for process lifetime so tracked
        // pointers can never be reused by unrelated heap allocations.
        unsafe {
            let add_ref: unsafe extern "system" fn(*mut u8) =
                std::mem::transmute(addrs.refcount_add_ref);
            add_ref(orig_provider as *mut u8);
        }
        let _ = MIN_ORIG_PROVIDER.fetch_min(orig_provider, Ordering::AcqRel);
        let _ = MAX_ORIG_PROVIDER.fetch_max(orig_provider, Ordering::AcqRel);
        let captured = reg.orig_to_shape.len();
        let total = reg.icon_shapes.len();
        if captured == 1 || captured == total {
            tracing::info!(
                captured,
                total,
                "prompts(live): captured icon ShapeMeshProvider table from stock movie"
            );
        }
        drop(guard);
        mark_dirty();
    }
}

/// Hook 2: Intercepts `TreeShape::NodeData::updateCache` (`0x1401829c0`) so every icon `TreeShape`
/// is backed by a `TreeCacheShape` container (supporting `0 <-> 1 <-> N` layers seamlessly) and
/// primes the active variant before Frame 0 draws.
unsafe extern "C" fn on_tree_shape_update_cache(regs: *mut Regs) {
    let Some(addrs) = LIVE_ADDRS.get() else {
        return;
    };
    // SAFETY: `regs` is the saved Win64 frame at `TreeShape::NodeData::updateCache` entry:
    // rcx=node_data, rdx=hal, r8=parent, r9=prev_sibling, [entry_rsp+0x28]=p_node.
    let (node_data, parent, p_node) = unsafe {
        let f = &*regs;
        let entry_rsp = std::ptr::addr_of!(f.ret) as usize;
        let p_node = *((entry_rsp + 0x28) as *const *mut u8);
        (f.rcx as *const u8, f.r8 as *const u8, p_node)
    };
    if node_data.is_null() || p_node.is_null() {
        return;
    }
    // If a cache node already exists, let original `updateCache` call `UpdateInsert`.
    let existing = unsafe { *(p_node.add(0x28) as *const usize) };
    if existing != 0 {
        return;
    }

    let orig_provider = unsafe { *(node_data.add(0x90) as *const usize) };
    if !maybe_icon_provider(orig_provider) {
        return;
    }

    // Confirm `orig_provider` is a tracked icon shape and snapshot stock movie if needed.
    let (stock_clone, orig_map) = {
        let guard = lock_registry();
        let Some(reg) = guard.as_ref() else {
            return;
        };
        if !reg.orig_to_shape.contains_key(&orig_provider) {
            return;
        }
        let Some(stock) = reg.stock_movie.as_ref() else {
            return;
        };
        (stock.clone(), reg.orig_to_shape.clone())
    };

    // Ensure the active variant is ready BEFORE the first icon builds its layers (zero Xbox flash).
    let target_key = desired_variant_key();
    let (current_sig, drop_later) = {
        let mut guard = lock_render_state();
        let rs = guard.get_or_insert_with(RenderState::new);
        let (_, dropped) = sync_active_variant(rs, addrs, &stock_clone, &orig_map, target_key);
        (rs.active_sig, dropped)
    };
    drop(drop_later);

    // Pre-allocate `TreeCacheShape` (`0xa0` B) and write `[p_node + 0x28] = tcs` so original
    // `updateCache` takes its `existing != 0` branch straight into `UpdateInsert -> UpdateChildSubtree`.
    let tcs = unsafe {
        let flags = compute_tcs_flags(addrs, node_data, parent);
        let mem = sf_alloc_auto_heap(addrs, parent, TREE_CACHE_SHAPE_BYTES, TREE_CACHE_STAT_ID);
        if mem.is_null() {
            return;
        }
        let ctor: unsafe extern "system" fn(*mut u8, *mut u8, u32) -> *mut u8 =
            std::mem::transmute(addrs.tree_cache_shape_ctor);
        ctor(mem, p_node, flags);
        *(p_node.add(0x28) as *mut *mut u8) = mem;
        mem as usize
    };

    let mut guard = lock_render_state();
    let rs = guard.get_or_insert_with(RenderState::new);
    rs.live_nodes.insert(tcs, current_sig);
}

/// Aligned 8-slot thread-local ring of temporary `TreeShape::NodeData` copies (`0xa0` B each)
/// so `UpdateChildSubtree` reads our active `ShapeMeshProvider*` without mutating the title's
/// shared `NodeData` and safely tolerates re-entrant mask updates.
#[repr(C, align(16))]
struct AlignedNodeData([u8; TREE_SHAPE_NODE_DATA_BYTES]);

thread_local! {
    static TEMP_NODE_DATA_RING: std::cell::UnsafeCell<[AlignedNodeData; 8]> =
        const { std::cell::UnsafeCell::new([const { AlignedNodeData([0; TREE_SHAPE_NODE_DATA_BYTES]) }; 8]) };
    static TEMP_NODE_DATA_IDX: Cell<usize> = const { Cell::new(0) };
}

/// Hook 3: Intercepts `TreeCacheShape::UpdateChildSubtree` (`0x140184850`) to:
/// 1. Clear stale children if a previously detached icon `TreeCacheShape` re-attaches after a swap.
/// 2. Substitute `[node_data + 0x90]` with the active variant's `ShapeMeshProvider*` via a
///    thread-local copy (never mutating the title's snapshot `NodeData`).
unsafe extern "C" fn on_tree_cache_shape_update_subtree(regs: *mut Regs) {
    // SAFETY: rcx=tcs, r8=node_data.
    let (tcs, node_data) = unsafe {
        let f = &*regs;
        (f.rcx as usize, f.r8 as *const u8)
    };
    if tcs == 0 || node_data.is_null() {
        return;
    }
    let orig_provider = unsafe { *(node_data.add(0x90) as *const usize) };
    if !maybe_icon_provider(orig_provider) {
        return;
    }

    let (stale_children, active_provider) = {
        let mut guard = lock_render_state();
        let Some(rs) = guard.as_mut() else {
            return;
        };
        let active_sig = rs.active_sig;
        let stale = if let Some(slot_sig) = rs.live_nodes.get_mut(&tcs) {
            if *slot_sig != active_sig {
                *slot_sig = active_sig;
                true
            } else {
                false
            }
        } else {
            false
        };
        (stale, rs.active_map.get(&orig_provider).copied())
    };

    if stale_children {
        // SAFETY: `tcs` is a live `TreeCacheShape` on the render thread; clearing its stale
        // children lets `UpdateChildSubtree` immediately recreate children for `active_provider`.
        unsafe { destroy_tree_cache_shape_children(tcs as *mut u8) };
    }

    let Some(replacement) = active_provider else {
        return;
    };
    if replacement == orig_provider {
        return;
    }

    // Copy `NodeData` into a thread-local scratch slot with `+0x90 = replacement`.
    let temp_ptr = TEMP_NODE_DATA_RING.with(|cell| {
        let idx = TEMP_NODE_DATA_IDX.with(|c| {
            let cur = c.get();
            c.set(cur.wrapping_add(1));
            cur & 7
        });
        // SAFETY: single-threaded TLS ring buffer, 8-deep to tolerate nested mask updates.
        unsafe {
            let slot = &mut (*cell.get())[idx].0;
            std::ptr::copy_nonoverlapping(node_data, slot.as_mut_ptr(), TREE_SHAPE_NODE_DATA_BYTES);
            slot.as_mut_ptr()
                .add(0x90)
                .cast::<usize>()
                .write(replacement);
            slot.as_mut_ptr() as u64
        }
    });
    // SAFETY: `regs` is a valid mutable register frame.
    unsafe { (*regs).r8 = temp_ptr };
}

/// Hook 4: Intercepts `TreeCacheShape::~TreeCacheShape` (`0x1401821b0`) to untrack destroyed
/// icon cache nodes immediately (zero UAF guarantee).
unsafe extern "C" fn on_tree_cache_shape_dtor(regs: *mut Regs) {
    // SAFETY: rcx = `TreeCacheShape*` being destroyed.
    let tcs = unsafe { (*regs).rcx as usize };
    if tcs == 0 {
        return;
    }
    let mut guard = lock_render_state();
    if let Some(rs) = guard.as_mut() {
        rs.live_nodes.remove(&tcs);
    }
}

/// Hook 5: Intercepts `BuildShapeSortKey` (`0x140182d90`, stack arg 5 = `pMeshProvider`)
/// so `Create`, `UpdateSortKey`, and `ForceUpdateImages` all build sort keys from the active provider.
unsafe extern "C" fn on_build_shape_sort_key(regs: *mut Regs) {
    // SAFETY: Win64 stack arg 5 lives at `[entry_rsp + 0x28]`, where `entry_rsp = &(*regs).ret`.
    let arg5_ptr = unsafe {
        let entry_rsp = std::ptr::addr_of!((*regs).ret) as usize;
        (entry_rsp + 0x28) as *mut usize
    };
    let orig_provider = unsafe { *arg5_ptr };
    if let Some(replacement) = resolve_active_provider(orig_provider) {
        unsafe { *arg5_ptr = replacement };
    }
}

/// Hook 6: Intercepts `CreateMeshKey` (`0x145183eb0`, `r8 = pMeshProvider`) so
/// `TreeCacheShapeLayer::GetMesh` caches and fetches GPU meshes keyed by the active provider.
unsafe extern "C" fn on_create_mesh_key(regs: *mut Regs) {
    // SAFETY: `r8` is `pMeshProvider`.
    let orig_provider = unsafe { (*regs).r8 as usize };
    if let Some(replacement) = resolve_active_provider(orig_provider) {
        unsafe { (*regs).r8 = replacement as u64 };
    }
}

/// Hook 7: Intercepts `Renderer2DImpl::Display` (`0x1453896f0`) to hot-swap all live on-screen
/// icon `TreeCacheShape`s at a clean render-thread frame boundary before `TreeCacheRoot::Draw`.
unsafe extern "C" fn on_renderer2d_display(regs: *mut Regs) {
    let Some(addrs) = LIVE_ADDRS.get() else {
        return;
    };

    // Fast path (99.99% of frames): single lock-free atomic compare (~0.5 ns).
    let desired_gen = DESIRED_GEN.load(Ordering::Acquire);
    let applied_gen = APPLIED_GEN.load(Ordering::Acquire);

    // SAFETY: rcx = `Renderer2DImpl*` (`HAL*`).
    let renderer = unsafe { (*regs).rcx as *mut u8 };
    if renderer.is_null() {
        return;
    }

    if desired_gen == applied_gen {
        // Still advance frame counter & drain any aged retired variants if queue is non-empty.
        let ready_to_drop = {
            let mut guard = lock_render_state();
            if let Some(rs) = guard.as_mut() {
                rs.display_frame = rs.display_frame.wrapping_add(1);
                rs.retired.drain_ready(rs.display_frame)
            } else {
                Vec::new()
            }
        };
        drop(ready_to_drop);
        return;
    }

    let started = Instant::now();
    let (stock_movie, orig_map) = {
        let guard = lock_registry();
        let Some(reg) = guard.as_ref() else {
            return;
        };
        let Some(stock) = reg.stock_movie.as_ref() else {
            return;
        };
        if reg.orig_to_shape.is_empty() {
            return;
        }
        (stock.clone(), reg.orig_to_shape.clone())
    };

    let target_key = desired_variant_key();
    let (changed, target_sig, stale_nodes, mut to_drop) = {
        let mut guard = lock_render_state();
        let rs = guard.get_or_insert_with(RenderState::new);
        rs.display_frame = rs.display_frame.wrapping_add(1);
        let (changed, mut dropped) =
            sync_active_variant(rs, addrs, &stock_movie, &orig_map, target_key);
        dropped.extend(rs.retired.drain_ready(rs.display_frame));
        let cur_sig = rs.active_sig;
        let mut nodes = Vec::new();
        for (&tcs, sig) in &mut rs.live_nodes {
            if *sig != cur_sig {
                *sig = cur_sig;
                nodes.push(tcs);
            }
        }
        (changed, cur_sig, nodes, dropped)
    };

    APPLIED_GEN.store(desired_gen, Ordering::Release);

    if !stale_nodes.is_empty() {
        // SAFETY: we are on the Scaleform render thread before `TreeCacheRoot::Draw`, and
        // `RENDER_STATE` is unlocked so re-entrant calls to `UpdateChildSubtree` and
        // `BuildShapeSortKey` execute cleanly without deadlocking.
        let mut dirty_roots: Vec<usize> = Vec::new();
        let mut updated_count = 0usize;
        unsafe {
            let get_node_data: unsafe extern "system" fn(*mut u8) -> *const u8 =
                std::mem::transmute(addrs.tree_node_get_data);
            let update_subtree: unsafe extern "system" fn(*mut u8, *mut u8, *const u8, u16) =
                std::mem::transmute(addrs.tree_cache_shape_update_subtree);
            let add_to_update: unsafe extern "system" fn(*mut u8, *mut u8, u32) =
                std::mem::transmute(addrs.tree_cache_root_add_to_update);
            let flush_updates: unsafe extern "system" fn(*mut u8) =
                std::mem::transmute(addrs.tree_cache_root_flush_updates);
            let update_tree_data: unsafe extern "system" fn(*mut u8, *mut u8) =
                std::mem::transmute(addrs.tree_cache_root_update_tree_data);

            // Pre-drain any pending update lists on roots that own live icon nodes so no child
            // `TreeCacheShapeLayer` is sitting in an update list when we destroy it.
            for &tcs_addr in &stale_nodes {
                let tcs = tcs_addr as *mut u8;
                let p_root = *(tcs.add(0x20) as *const usize);
                if p_root != 0 && !dirty_roots.contains(&p_root) {
                    dirty_roots.push(p_root);
                }
            }
            for &root_addr in &dirty_roots {
                let root = root_addr as *mut u8;
                if *(root.add(0xb0) as *const usize) != 0 {
                    flush_updates(root);
                    update_tree_data(root, renderer);
                }
            }

            // Rebuild each stale icon `TreeCacheShape`'s `0..N` child layers for the new variant.
            for &tcs_addr in &stale_nodes {
                let tcs = tcs_addr as *mut u8;
                let p_root = *(tcs.add(0x20) as *const *mut u8);
                let p_node = *(tcs.add(0x28) as *const *mut u8);
                let p_parent = *(tcs.add(0x30) as *const *mut u8);
                let depth = *(tcs.add(0x48) as *const u16);

                destroy_tree_cache_shape_children(tcs);
                if p_root.is_null() || p_node.is_null() {
                    // Mark detached node stale so it rebuilds automatically if re-attached later.
                    if let Some(rs) = lock_render_state().as_mut()
                        && let Some(sig) = rs.live_nodes.get_mut(&tcs_addr)
                    {
                        *sig = 0;
                    }
                    continue;
                }

                let node_data = get_node_data(p_node);
                if node_data.is_null() {
                    continue;
                }
                update_subtree(tcs, renderer, node_data, depth.saturating_add(1));
                add_to_update(p_root, tcs, 0x100_0003);
                if !p_parent.is_null() {
                    add_to_update(p_root, p_parent, 0x100_0001);
                }
                updated_count += 1;
            }

            // Flush bundle and transform updates immediately so this very frame draws new glyphs.
            for &root_addr in &dirty_roots {
                let root = root_addr as *mut u8;
                flush_updates(root);
                update_tree_data(root, renderer);
            }
        }

        let swaps = SWAP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            swaps,
            variant = target_key.label(),
            sig = target_sig,
            live_icons = updated_count,
            roots = dirty_roots.len(),
            elapsed_us = started.elapsed().as_micros() as u64,
            "prompts(live): hot-swapped Scaleform button prompts live"
        );
    } else if changed {
        let swaps = SWAP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            swaps,
            variant = target_key.label(),
            sig = target_sig,
            live_icons = 0,
            elapsed_us = started.elapsed().as_micros() as u64,
            "prompts(live): switched active prompt variant"
        );
    }

    // Release aged retired variants outside `RENDER_STATE`.
    to_drop.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_signatures_are_distinct_across_all_styles_contexts_and_revs() {
        let mut seen = HashSet::new();
        assert!(seen.insert(VariantKey::Xbox.signature()));
        assert!(seen.insert(VariantKey::PlayStation.signature()));
        for ctx in PromptContext::ALL {
            for rev in 0..=4u64 {
                let sig = VariantKey::Pc {
                    context: ctx,
                    keys_rev: rev,
                }
                .signature();
                assert!(
                    seen.insert(sig),
                    "duplicate signature {sig:#x} for {ctx:?} rev {rev}"
                );
            }
        }
    }

    #[test]
    fn variant_key_resolution_tracks_style_context_and_revision() {
        assert_eq!(
            VariantKey::resolve(None, PromptContext::Menu, 7),
            VariantKey::Xbox
        );
        assert_eq!(
            VariantKey::resolve(Some(Style::PlayStation), PromptContext::Wheel, 7),
            VariantKey::PlayStation
        );
        assert_eq!(
            VariantKey::resolve(Some(Style::KeyCaps), PromptContext::Wheel, 7),
            VariantKey::Pc {
                context: PromptContext::Wheel,
                keys_rev: 7,
            }
        );
    }

    #[test]
    fn retire_queue_delays_release_and_caps_memory_under_repeated_rebinds() {
        let mut q: RetireQueue<u32> = RetireQueue::new();
        assert!(q.push(10, 1).is_none());
        assert!(q.drain_ready(10).is_empty());
        assert!(q.drain_ready(17).is_empty());
        assert_eq!(q.drain_ready(18), vec![1]);
        assert_eq!(q.len(), 0);

        // Flooding more than MAX_RETIRED_VARIANTS on one frame evicts oldest immediately
        // instead of letting memory grow unboundedly.
        let mut evicted_count = 0usize;
        for i in 0..(MAX_RETIRED_VARIANTS as u32 + 5) {
            if q.push(100, i).is_some() {
                evicted_count += 1;
            }
        }
        assert_eq!(evicted_count, 5);
        assert_eq!(q.len(), MAX_RETIRED_VARIANTS);
        let drained = q.drain_ready(100 + RETIRE_DELAY_FRAMES);
        assert_eq!(drained.len(), MAX_RETIRED_VARIANTS);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn prologues_match_expected_x64_lengths_for_hook_entry() {
        assert!(PROLOGUE_PUSH8.len() >= 5);
        assert!(PROLOGUE_TCS_DTOR.len() >= 5);
    }
}
