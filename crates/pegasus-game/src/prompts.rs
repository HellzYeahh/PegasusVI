//! Keyboard key caps or PlayStation symbols in place of the title's Xbox
//! button pictures.
//!
//! The title draws a control's prompt as an icon of one UI movie, picked by
//! an icon number, and has icons for gamepad controls only. [`key_caps`]
//! redraws that movie: each icon becomes the key that the keyboard's stand-in
//! gamepad binds to the icon's control. [`playstation`] redraws the letters
//! of the buttons as a PlayStation pad's symbols. [`hook`] hands the redrawn
//! movie to the title. The movie is recognised by its structure, and nothing
//! of it is kept here. Prompts do not follow rebinding or a device change,
//! and the title's animated prompts keep their own pictures.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use pegasus_core::pad::{
    PadControl, VK_BACK, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_MOUSE_DOWN, VK_MOUSE_LEFT, VK_MOUSE_RIGHT,
    VK_MOUSE_UP, VK_RETURN, VK_RIGHT, VK_TAB, VK_UP, fallback_key,
};
use pegasus_formats::gfx::{
    self, Change, Contour, Depth, Edge, Movie, Placement, Point, ShapeBody, Sprite,
};

#[cfg(windows)]
pub mod hook;
#[cfg(windows)]
pub(crate) mod live;
mod playstation;
#[cfg(windows)]
#[path = "prompts/font.rs"]
mod sys_font;

/// Active gameplay or UI input context used for live context-aware PC key-cap prompts.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PromptContext {
    /// On-foot exploration and combat.
    #[default]
    OnFoot = 0,
    /// Pause, frontend, shop, dialogue, and world map screens.
    Menu = 1,
    /// `Tab` radial weapon and item wheel (`HUD_QUICK_SELECT`).
    Wheel = 2,
    /// Unarmed `RMB` (`LT`) lock-on interaction prompts.
    LockOn = 3,
    /// Ground or water vehicle driver seat.
    Vehicle = 4,
    /// Aircraft pilot seat.
    Aircraft = 5,
}

impl PromptContext {
    /// Total number of distinct prompt contexts.
    pub const COUNT: usize = 6;

    /// All prompt contexts in discriminant order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::OnFoot,
        Self::Menu,
        Self::Wheel,
        Self::LockOn,
        Self::Vehicle,
        Self::Aircraft,
    ];

    /// Converts a raw atomic discriminant back to a [`PromptContext`].
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Menu,
            2 => Self::Wheel,
            3 => Self::LockOn,
            4 => Self::Vehicle,
            5 => Self::Aircraft,
            _ => Self::OnFoot,
        }
    }

    /// Short diagnostic name for logs and tests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnFoot => "on_foot",
            Self::Menu => "menu",
            Self::Wheel => "wheel",
            Self::LockOn => "lock_on",
            Self::Vehicle => "vehicle",
            Self::Aircraft => "aircraft",
        }
    }

    /// Array index (`0..COUNT`).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// What the icon movie's button pictures become.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    /// Key caps of the keys the keyboard's stand-in gamepad binds.
    KeyCaps,
    /// A PlayStation pad's symbols, in the title's own button frames.
    PlayStation,
}

/// User prompt preference (`PEGASUS_PROMPTS=auto|pc|xbox|playstation` and `F1 -> Controls`).
#[repr(u8)] // stored in AtomicU8 by prompts::hook
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PromptPreference {
    /// Automatically swap to PC key caps on KB+M input and Xbox / PlayStation on gamepad input.
    #[default]
    Auto = 0,
    /// Force PC keyboard & mouse key caps.
    Pc = 1u8,
    /// Keep stock Xbox button icons.
    Xbox = 2,
    /// Force PlayStation button symbols.
    PlayStation = 3,
}

impl PromptPreference {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Pc, Self::Xbox, Self::PlayStation];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Pc => "pc",
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Pc,
            2 => Self::Xbox,
            3 => Self::PlayStation,
            _ => Self::Auto,
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Some(Self::Auto),
            "pc" | "keys" | "keycaps" | "keyboard" | "kb" | "kbm" | "mnk" => Some(Self::Pc),
            "xbox" => Some(Self::Xbox),
            "playstation" | "ps" | "dualsense" => Some(Self::PlayStation),
            _ => None,
        }
    }
}

impl Style {
    /// `movie` redrawn in this style, its lettering from `glyph`.
    #[cfg_attr(
        not(any(windows, test)),
        expect(dead_code, reason = "only the Windows hook redraws the movie")
    )]
    pub(crate) fn redraw(
        self,
        movie: &[u8],
        glyph: &dyn Fn(char) -> Option<Glyph>,
    ) -> Result<Vec<u8>, Refusal> {
        match self {
            Self::KeyCaps => key_caps(movie, glyph),
            Self::PlayStation => playstation::playstation(movie, glyph),
        }
    }
}

/// An offset from an image's base to an 8-byte pointer.
#[derive(Debug, Clone, Copy)]
pub struct PointerOffset(pub u32);

/// An offset from an image's base to a function's first instruction.
#[derive(Debug, Clone, Copy)]
pub struct CodeOffset(pub u32);

/// Verified Scaleform GFx 4 offsets required for live, zero-restart icon hot-swapping.
///
/// Every hook site is byte-verified against its expected prologue or call target before
/// patching; if any site disagrees on an unknown title build, live hot-swapping refuses
/// cleanly and the boot-time [`HookOffsets`] movie redirect remains active.
#[derive(Debug, Clone, Copy)]
pub struct LiveHookOffsets {
    /// `call` instruction inside `GFx_DefineShapeLoader` that registers a `ConstShapeCharacterDef`
    /// into `MovieDataDef::LoadTaskData`.
    pub define_shape_register_call: CodeOffset,
    /// Callee of [`Self::define_shape_register_call`].
    pub define_shape_register_callee: CodeOffset,
    /// `Render::TreeShape::NodeData::updateCache` entry.
    pub tree_shape_update_cache: CodeOffset,
    /// `Render::TreeCacheShape::UpdateChildSubtree` entry.
    pub tree_cache_shape_update_subtree: CodeOffset,
    /// `Render::TreeCacheShape::~TreeCacheShape` (scalar deleting dtor) entry.
    pub tree_cache_shape_dtor: CodeOffset,
    /// `Render::TreeCacheShapeLayer` sort-key builder (`BuildShapeSortKey`) entry.
    pub build_shape_sort_key: CodeOffset,
    /// `Render::TreeCacheShapeLayer` mesh-key creator (`CreateMeshKey`) entry.
    pub create_mesh_key: CodeOffset,
    /// `Render::Renderer2DImpl::Display` entry.
    pub renderer2d_display: CodeOffset,
    /// Global `Memory::pGlobalHeap` pointer slot.
    pub global_heap_ptr: PointerOffset,
    /// `GFx::ShapeDataDefs` vtable address in `.rdata`.
    pub shape_data_defs_vtable: PointerOffset,
    /// `Render::ShapeMeshProvider::ShapeMeshProvider` constructor.
    pub shape_mesh_provider_ctor: CodeOffset,
    /// `RefCountImpl::AddRef` helper.
    pub refcount_add_ref: CodeOffset,
    /// `RefCountImpl::Release` helper.
    pub refcount_release: CodeOffset,
    /// `Render::TreeCacheShape::TreeCacheShape` constructor.
    pub tree_cache_shape_ctor: CodeOffset,
    /// `Render::Context::Entry::GetReadOnlyData` helper.
    pub tree_node_get_data: CodeOffset,
    /// `Render::StateBag::GetState` helper.
    pub state_bag_get_state: CodeOffset,
    /// `Render::TreeCacheRoot::AddToUpdate` helper.
    pub tree_cache_root_add_to_update: CodeOffset,
    /// `Render::TreeCacheRoot` pending update-list drain phase 1.
    pub tree_cache_root_flush_updates: CodeOffset,
    /// `Render::TreeCacheRoot::UpdateTreeData` phase 2.
    pub tree_cache_root_update_tree_data: CodeOffset,
}

/// Where a build keeps what the hook needs.
#[derive(Debug, Clone, Copy)]
pub struct HookOffsets {
    /// The pointer through which the UI runtime calls the function that
    /// builds a movie's address from a request.
    pub movie_address_builder: PointerOffset,
    /// The function that assigns C text to a UI runtime string.
    pub string_assign: CodeOffset,
    /// Optional Scaleform GFx 4 render-tree offsets for live zero-restart prompt swapping.
    pub live: Option<LiveHookOffsets>,
}

/// The icon numbers and the gamepad controls each one pictures: the
/// numbers in the class names of the icon movie's sprites (Series 1.0.2.1),
/// matched to the pictures the title's own icons show.
const ICONS: &[(u32, &[PadControl])] = {
    use PadControl as C;
    const LEFT: &[PadControl] = &[
        C::LeftStickUp,
        C::LeftStickLeft,
        C::LeftStickDown,
        C::LeftStickRight,
    ];
    const RIGHT: &[PadControl] = &[
        C::RightStickUp,
        C::RightStickLeft,
        C::RightStickDown,
        C::RightStickRight,
    ];
    const PAD: &[PadControl] = &[C::Up, C::Down, C::Left, C::Right];
    &[
        (4, &[C::Up]),
        (5, &[C::Down]),
        (6, &[C::Left]),
        (7, &[C::Right]),
        (8, PAD),
        (9, PAD),
        (10, &[C::Up, C::Down]),
        (11, &[C::Left, C::Right]),
        (12, &[C::LeftStickUp]),
        (13, &[C::LeftStickDown]),
        (14, &[C::LeftStickLeft]),
        (15, &[C::LeftStickRight]),
        (16, &[C::LeftStick]),
        (17, LEFT),
        (18, &[C::LeftStickUp, C::LeftStickDown]),
        (19, &[C::LeftStickLeft, C::LeftStickRight]),
        (20, LEFT),
        (21, &[C::RightStickUp]),
        (22, &[C::RightStickDown]),
        (23, &[C::RightStickLeft]),
        (24, &[C::RightStickRight]),
        (25, &[C::RightStick]),
        (26, RIGHT),
        (27, &[C::RightStickUp, C::RightStickDown]),
        (28, &[C::RightStickLeft, C::RightStickRight]),
        (29, RIGHT),
        (30, &[C::A]),
        (31, &[C::B]),
        (32, &[C::X]),
        (33, &[C::Y]),
        (34, &[C::LeftShoulder]),
        (35, &[C::LeftTrigger]),
        (36, &[C::RightShoulder]),
        (37, &[C::RightTrigger]),
        (38, &[C::Menu]),
        (39, &[C::View]),
        (58, LEFT),
        (59, RIGHT),
    ]
};

/// A movie with fewer icons than this is not the icon movie.
const FEWEST_ICONS: usize = 20;
/// Controls whose icons the icon movie has besides.
const FACE_BUTTONS: [PadControl; 4] = [PadControl::A, PadControl::B, PadControl::X, PadControl::Y];

/// One icon cell: 64 pixels of 20 twips, the size of the title's own icon
/// pictures (Series 1.0.2.1).
const CELL_TWIPS: i32 = 1280;
/// The cap's distance from the cell's edge and its corner radius.
const CAP_MARGIN_TWIPS: i32 = 50;
const CAP_RADIUS_TWIPS: i32 = 220;
/// The label's distance from the cell's edge.
const LABEL_MARGIN_TWIPS: i32 = 250;
/// The tallest a row of a label is drawn: half the cell, so that a letter
/// and a sign of one key are drawn the same height.
const TALLEST_ROW_TWIPS: f64 = 640.0;
/// The distance between a label's two rows, in ems.
const ROW_EMS: f64 = 1.05;

const WHITE: [u8; 4] = [0xFF; 4];
const BLACK: [u8; 4] = [0, 0, 0, 0xFF];

/// A position in ems, x right; y up from the baseline in a glyph, down from
/// the first row's baseline once placed in a label.
pub(crate) type EmPoint = [f64; 2];

/// A character's outline, outer contours clockwise, and how far the pen
/// moves after it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Glyph {
    pub(crate) contours: Vec<Contour<EmPoint>>,
    pub(crate) advance_ems: f64,
}

/// What a key cap shows for a virtual key; `None` for a key without one.
/// Mouse buttons (virtual keys 1, 2, 4, 5 and 6) and the modifiers are there
/// for the mouse and keyboard bindings ([`use_bound_keys`]); the stand-in
/// pad binds none of them.
fn key_label(virtual_key: u8) -> Option<&'static str> {
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const DIGITS: &str = "0123456789";
    Some(match virtual_key {
        0x01 => "LMB",
        0x02 => "RMB",
        0x04 => "MMB",
        0x05 => "M4",
        0x06 => "M5",
        VK_BACK => "\u{232B}",
        VK_TAB => "Tab",
        VK_RETURN => "\u{21B5}",
        0x10 | 0xA0 | 0xA1 => "Shift",
        0x11 | 0xA2 | 0xA3 => "Ctrl",
        0x12 | 0xA4 | 0xA5 => "Alt",
        0x14 => "Caps",
        VK_ESCAPE => "Esc",
        0x20 => "Space",
        0x21 => "PgUp",
        0x22 => "PgDn",
        0x23 => "End",
        0x24 => "Home",
        VK_LEFT => "\u{2190}",
        VK_UP => "\u{2191}",
        VK_RIGHT => "\u{2192}",
        VK_DOWN => "\u{2193}",
        0x2D => "Ins",
        0x2E => "Del",
        0x70 => "F1",
        0x71 => "F2",
        0x72 => "F3",
        0x73 => "F4",
        0x74 => "F5",
        0x75 => "F6",
        0x76 => "F7",
        0x77 => "F8",
        0x78 => "F9",
        0x79 => "F10",
        0x7A => "F11",
        0x7B => "F12",
        0x60 => "N0",
        0x61 => "N1",
        0x62 => "N2",
        0x63 => "N3",
        0x64 => "N4",
        0x65 => "N5",
        0x66 => "N6",
        0x67 => "N7",
        0x68 => "N8",
        0x69 => "N9",
        0x6A => "N*",
        0x6B => "N+",
        0x6D => "N-",
        0x6E => "N.",
        0x6F => "N/",
        0xBA => ";",
        0xBB => "=",
        0xBC => ",",
        0xBD => "-",
        0xBE => ".",
        0xBF => "/",
        0xC0 => "`",
        0xDB => "[",
        0xDC => "\\",
        0xDD => "]",
        0xDE => "'",
        VK_MOUSE_UP => "M\u{2191}",
        VK_MOUSE_DOWN => "M\u{2193}",
        VK_MOUSE_LEFT => "M\u{2190}",
        VK_MOUSE_RIGHT => "M\u{2192}",
        b'0'..=b'9' => {
            let at = usize::from(virtual_key - b'0');
            DIGITS.get(at..=at)?
        }
        b'A'..=b'Z' => {
            // As the player's keyboard prints it ([`use_printed_letters`]).
            let letter = PRINTED
                .get()
                .map_or(virtual_key, |p| p[usize::from(virtual_key - b'A')]);
            let at = usize::from(letter.wrapping_sub(b'A'));
            LETTERS.get(at..=at)?
        }
        _ => return None,
    })
}

/// The letter the player's keyboard prints where the US layout has each of A to Z, for
/// the letters read by their place (`pegasus_core::pad::LETTER_POSITIONS`): on AZERTY the
/// prompt for forward shows Z, the key pressed, not W. Unset: the US letters.
static PRINTED: OnceLock<[u8; 26]> = OnceLock::new();

/// Has the prompts name letters as `printed` gives them (`gameinput::printed_letters`).
/// Called before the hook is placed; `false` when given already.
pub fn use_printed_letters(printed: [u8; 26]) -> bool {
    PRINTED.set(printed).is_ok()
}

/// Context-specific bound keys (`OnFoot`, `Menu`, `Wheel`, `LockOn`, `Vehicle`, `Aircraft`),
/// updated live whenever bindings, profiles, or driving options change in `F1 -> Controls`.
type BoundKeyTable = Vec<(PadControl, Vec<u8>)>;
static BOUND_KEYS: Mutex<Option<[BoundKeyTable; PromptContext::COUNT]>> = Mutex::new(None);
static BOUND_KEYS_REV: AtomicU64 = AtomicU64::new(0);

/// Sets or updates the bound keys shown on key-cap prompts across all contexts.
/// May be called before the hook is placed and again whenever `controls.ini` is edited live.
pub fn use_bound_keys(keys: BoundKeyTable) -> bool {
    let tables = std::array::from_fn(|_| keys.clone());
    use_context_bound_keys(tables)
}

/// Sets or updates all six context-specific PC key-cap binding tables atomically.
/// Returns `true` if any context table changed and notifies the live prompt hook.
pub fn use_context_bound_keys(tables: [BoundKeyTable; PromptContext::COUNT]) -> bool {
    let mut guard = BOUND_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref() == Some(&tables) {
        return false;
    }
    *guard = Some(tables);
    BOUND_KEYS_REV.fetch_add(1, Ordering::Release);
    drop(guard);
    #[cfg(windows)]
    hook::notify_live_state_changed();
    true
}

/// Monotonic revision of [`BOUND_KEYS`] so the prompt hook knows when to redraw key caps.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook caches redrawn movies")
)]
pub(crate) fn bound_keys_revision() -> u64 {
    BOUND_KEYS_REV.load(Ordering::Acquire)
}

/// Quick structural check for whether `movie` is the title's prompt icon movie.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook inspects incoming movies")
)]
pub(crate) fn is_icon_movie(movie: &[u8]) -> bool {
    read_icons(movie).is_ok()
}

/// Returns the set of shape character IDs belonging to recognised icons in `movie`.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows live hook tracks icon shape ids")
)]
pub(crate) fn icon_shape_ids(movie: &[u8]) -> Option<HashSet<u16>> {
    let Icons { icons, .. } = read_icons(movie).ok()?;
    Some(
        icons
            .into_iter()
            .flat_map(|(_, shapes)| shapes.into_iter())
            .collect(),
    )
}

#[cfg(test)]
fn input_labels(controls: &[PadControl]) -> Option<Vec<&'static str>> {
    input_labels_for_context(PromptContext::OnFoot, controls)
}

#[cfg(test)]
pub(crate) fn input_labels_for_context(
    ctx: PromptContext,
    controls: &[PadControl],
) -> Option<Vec<&'static str>> {
    let guard = BOUND_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    labels_for(
        guard.as_ref().map(|all| all[ctx.index()].as_slice()),
        controls,
    )
}

/// [`input_labels`] with the bound keys given: with them, a control shows
/// the first of its keys that has a label; mouse-axis combos collapse into
/// concise `Mouse` / `M↑↓` / `M←→` caps; explicitly unbound controls show `-`
/// so no stray gamepad picture remains in PC key-cap mode. Without bound keys,
/// the stand-in pad's key is used.
fn labels_for(
    bound: Option<&[(PadControl, Vec<u8>)]>,
    controls: &[PadControl],
) -> Option<Vec<&'static str>> {
    let Some(bound) = bound else {
        return controls
            .iter()
            .map(|&control| key_label(fallback_key(control)))
            .collect();
    };
    // The first key bound to `control` that has a printable cap.
    let first_vk = |control: PadControl| -> Option<u8> {
        let rows = bound.iter().filter(|(to, _)| *to == control);
        rows.flat_map(|(_, keys)| keys.iter().copied())
            .find(|&key| key_label(key).is_some())
    };
    // Collapse multi-direction mouse-axis right-stick icons into crisp single caps.
    if controls.len() == 4
        && controls.iter().all(|&c| {
            matches!(
                first_vk(c),
                Some(VK_MOUSE_UP | VK_MOUSE_DOWN | VK_MOUSE_LEFT | VK_MOUSE_RIGHT)
            )
        })
    {
        return Some(vec!["Mouse"]);
    }
    if controls.len() == 2 {
        match (first_vk(controls[0]), first_vk(controls[1])) {
            (Some(VK_MOUSE_UP), Some(VK_MOUSE_DOWN)) | (Some(VK_MOUSE_DOWN), Some(VK_MOUSE_UP)) => {
                return Some(vec!["M\u{2191}\u{2193}"]);
            }
            (Some(VK_MOUSE_LEFT), Some(VK_MOUSE_RIGHT))
            | (Some(VK_MOUSE_RIGHT), Some(VK_MOUSE_LEFT)) => {
                return Some(vec!["M\u{2190}\u{2192}"]);
            }
            _ => {}
        }
    }
    controls
        .iter()
        .map(|&control| {
            let mut has_entry = false;
            let found = bound
                .iter()
                .filter(|(bound_to, _)| *bound_to == control)
                .inspect(|_| has_entry = true)
                .flat_map(|(_, keys)| keys)
                .find_map(|&key| key_label(key));
            found.or_else(|| {
                if has_entry {
                    Some("-")
                } else {
                    key_label(fallback_key(control))
                }
            })
        })
        .collect()
}

/// The key cap: a rounded square, clockwise.
fn cap() -> Contour {
    let (low, high) = (CAP_MARGIN_TWIPS, CELL_TWIPS - CAP_MARGIN_TWIPS);
    let (near, far) = (low + CAP_RADIUS_TWIPS, high - CAP_RADIUS_TWIPS);
    let point = |x, y| Point { x, y };
    let corner = |cx, cy, x, y| Edge::Curve {
        control: point(cx, cy),
        to: point(x, y),
    };
    Contour {
        start: point(near, low),
        edges: vec![
            Edge::Line(point(far, low)),
            corner(high, low, high, near),
            Edge::Line(point(high, far)),
            corner(high, high, far, high),
            Edge::Line(point(near, high)),
            corner(low, high, low, far),
            Edge::Line(point(low, near)),
            corner(low, low, near, low),
        ],
    }
}

/// The labels of `keys` placed in the cell, from `glyphs`: in one row, or
/// in two rows of two keys for four. `None` when a character has no glyph.
fn label(keys: &[&str], glyphs: &HashMap<char, Glyph>) -> Option<Vec<Contour>> {
    let rows: Vec<String> = if keys.len() == 4 {
        keys.chunks(2).map(<[&str]>::concat).collect()
    } else {
        vec![keys.concat()]
    };
    // Each row's contours, x from the row's start, y down from the first
    // row's baseline.
    let mut placed: Vec<Vec<Contour<EmPoint>>> = Vec::new();
    let mut down = 0.0;
    for row in rows {
        let mut contours = Vec::new();
        let mut pen = 0.0;
        for character in row.chars() {
            let glyph = glyphs.get(&character)?;
            let place = |[x, y]: EmPoint| [x + pen, down - y];
            contours.extend(glyph.contours.iter().map(|contour| contour.map(place)));
            pen += glyph.advance_ems;
        }
        placed.push(contours);
        down += ROW_EMS;
    }
    let extent = |contours: &[Contour<EmPoint>], axis: usize| {
        contours
            .iter()
            .flat_map(Contour::points)
            .fold((f64::MAX, f64::MIN), |(low, high), point| {
                (low.min(point[axis]), high.max(point[axis]))
            })
    };
    let widths: Vec<(f64, f64)> = placed.iter().map(|row| extent(row, 0)).collect();
    let heights: Vec<(f64, f64)> = placed.iter().map(|row| extent(row, 1)).collect();
    let widest = widths
        .iter()
        .map(|(low, high)| high - low)
        .fold(0.0, f64::max);
    let tallest_row = heights
        .iter()
        .map(|(low, high)| high - low)
        .fold(0.0, f64::max);
    let (top, bottom) = heights
        .iter()
        .fold((f64::MAX, f64::MIN), |(low, high), &(a, b)| {
            (low.min(a), high.max(b))
        });
    if !(widest > 0.0 && tallest_row > 0.0) {
        return None;
    }
    let room = f64::from(CELL_TWIPS - 2 * LABEL_MARGIN_TWIPS);
    let scale = (room / widest)
        .min(room / (bottom - top))
        .min(TALLEST_ROW_TWIPS / tallest_row);
    let middle = f64::from(CELL_TWIPS) / 2.0;
    let mut contours = Vec::new();
    for (row, (low, high)) in placed.iter().zip(&widths) {
        // Inside the cell by construction, so the conversion keeps the value.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a position inside one icon cell"
        )]
        let twips = |[x, y]: EmPoint| Point {
            x: (middle + (x - (low + high) / 2.0) * scale).round() as i32,
            y: (middle + (y - (top + bottom) / 2.0) * scale).round() as i32,
        };
        contours.extend(row.iter().map(|contour| contour.map(twips)));
    }
    Some(contours)
}

/// The icon number a class name ends in, after its last `_`.
fn icon_number(name: &[u8]) -> Option<u32> {
    let digits = name.get(name.iter().rposition(|&byte| byte == b'_')? + 1..)?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// The shapes a sprite places, back to front, when it is one still frame of
/// placements; `None` when it changes over time or masks.
fn still_shapes(sprite: &Sprite) -> Option<Vec<u16>> {
    let mut placed: Vec<(Depth, u16)> = sprite
        .placements
        .iter()
        .map(|placement| match placement.change {
            Change::Place(character) if placement.frame == 0 => Some((placement.depth, character)),
            Change::Place(_)
            | Change::Mask(_)
            | Change::Replace(_)
            | Change::Modify
            | Change::Remove
            | Change::Unread => None,
        })
        .collect::<Option<_>>()?;
    placed.sort_unstable();
    if placed.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return None;
    }
    Some(placed.into_iter().map(|(_, shape)| shape).collect())
}

/// The controls an icon number pictures.
fn controls(number: u32) -> Option<&'static [PadControl]> {
    ICONS
        .iter()
        .find(|(known, _)| *known == number)
        .map(|(_, controls)| *controls)
}

/// How many times each character is placed, anywhere in a movie. `None`
/// when a placement does not say what it places.
fn uses(sprites: &[Sprite], timeline: &[Placement]) -> Option<HashMap<u16, u32>> {
    let mut uses = HashMap::new();
    let placements = sprites
        .iter()
        .flat_map(|sprite| &sprite.placements)
        .chain(timeline);
    for placement in placements {
        match placement.change {
            Change::Place(character) | Change::Mask(character) | Change::Replace(character) => {
                *uses.entry(character).or_insert(0) += 1;
            }
            Change::Modify | Change::Remove => {}
            Change::Unread => return None,
        }
    }
    Some(uses)
}

/// Why a movie was not redrawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// It is not the icon movie.
    NotIconMovie,
    /// It is the icon movie, but it places something this module cannot read.
    UnreadableStructure,
    /// It is the icon movie, but no icon of it could be drawn: a glyph is
    /// missing, or a shape is drawn elsewhere too.
    NothingDrawn,
}

/// The icon movie, read: the movie, and each icon that may be drawn anew,
/// as its number and its shapes back to front. An icon is left out when a
/// shape of it is drawn elsewhere too, or is not a supported shape type.
struct Icons<'a> {
    movie: Movie<'a>,
    icons: Vec<(u32, Vec<u16>)>,
}

/// Reads `movie` as the icon movie.
fn read_icons(movie: &[u8]) -> Result<Icons<'_>, Refusal> {
    let movie = Movie::parse(movie).ok_or(Refusal::NotIconMovie)?;
    // The class table first: it alone tells most movies apart. The first
    // class of each known number names that icon's sprite.
    let mut numbers = HashSet::new();
    let mut wanted: HashMap<u16, u32> = HashMap::new();
    for (sprite, name) in movie.classes().ok_or(Refusal::NotIconMovie)? {
        let Some(number) = icon_number(name).filter(|&n| controls(n).is_some()) else {
            continue;
        };
        if numbers.insert(number) {
            wanted.entry(sprite).or_insert(number);
        }
    }
    let has_icon = |button: PadControl| {
        ICONS
            .iter()
            .any(|&(number, controls)| controls == [button] && numbers.contains(&number))
    };
    if numbers.len() < FEWEST_ICONS || !FACE_BUTTONS.into_iter().all(has_icon) {
        return Err(Refusal::NotIconMovie);
    }
    if movie.defines_buttons() {
        return Err(Refusal::UnreadableStructure);
    }
    let sprites = movie.sprites().ok_or(Refusal::UnreadableStructure)?;
    let timeline = movie.timeline().ok_or(Refusal::UnreadableStructure)?;
    let uses = uses(&sprites, &timeline).ok_or(Refusal::UnreadableStructure)?;
    let mut icons: Vec<(u32, Vec<u16>)> = sprites
        .iter()
        .filter_map(|sprite| Some((wanted.remove(&sprite.id)?, still_shapes(sprite)?)))
        .collect();
    if icons.iter().filter(|(_, shapes)| shapes.len() >= 2).count() < FEWEST_ICONS {
        return Err(Refusal::NotIconMovie);
    }
    let definitions = movie.shape_counts();
    icons.retain(|(_, shapes)| {
        shapes
            .iter()
            .all(|shape| uses.get(shape) == Some(&1) && definitions.get(shape) == Some(&1))
    });
    Ok(Icons { movie, icons })
}

/// Builds the redrawn `DefineShape3` bodies for every recognised icon in `movie`
/// using the bindings of `ctx`.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws key caps")
)]
pub(crate) fn key_cap_shapes_for_context(
    movie: &[u8],
    ctx: PromptContext,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<ShapeBody>, Refusal> {
    let bound = BOUND_KEYS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|all| all[ctx.index()].clone());
    key_cap_shapes_with_bound(movie, bound.as_deref(), glyph)
}

/// Builds the redrawn `DefineShape3` bodies for every recognised icon in `movie`
/// using an explicit optional binding table (`None` = stand-in pad defaults).
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws key caps")
)]
fn key_cap_shapes_with_bound(
    movie: &[u8],
    bound: Option<&[(PadControl, Vec<u8>)]>,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<ShapeBody>, Refusal> {
    let Icons { icons, .. } = read_icons(movie)?;
    // The font is asked for each character once.
    let mut asked = HashSet::new();
    let mut glyphs: HashMap<char, Glyph> = HashMap::new();
    for character in icons
        .iter()
        .filter_map(|&(number, _)| labels_for(bound, controls(number)?))
        .flatten()
        .flat_map(str::chars)
    {
        if asked.insert(character)
            && let Some(found) = glyph(character)
        {
            glyphs.insert(character, found);
        }
    }
    let mut bodies: Vec<ShapeBody> = Vec::new();
    for (number, shapes) in &icons {
        // The back shape becomes the cap, the next one the label, and any
        // further ones nothing.
        let [back, front, rest @ ..] = shapes.as_slice() else {
            continue;
        };
        let Some(keys) = controls(*number).and_then(|c| labels_for(bound, c)) else {
            continue;
        };
        let Some(label) = label(&keys, &glyphs).and_then(|label| gfx::shape(*front, BLACK, &label))
        else {
            continue;
        };
        // Fill style 0, as the title's own shapes have it: with the cap's
        // colour as style 1, the first screen stayed black in one run.
        bodies.push(gfx::shape(*back, WHITE, &[cap()]).ok_or(Refusal::UnreadableStructure)?);
        bodies.push(label);
        for &shape in rest {
            bodies.push(gfx::shape(shape, BLACK, &[]).ok_or(Refusal::UnreadableStructure)?);
        }
    }
    if bodies.is_empty() {
        return Err(Refusal::NothingDrawn);
    }
    Ok(bodies)
}

/// `movie` with each known icon drawn as a key cap for `ctx`, labelled with `glyph`'s outlines.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws key caps")
)]
pub(crate) fn key_caps_for_context(
    movie: &[u8],
    ctx: PromptContext,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<u8>, Refusal> {
    let bodies = key_cap_shapes_for_context(movie, ctx, glyph)?;
    let Icons { movie, .. } = read_icons(movie)?;
    movie
        .replace_shapes(&bodies)
        .ok_or(Refusal::UnreadableStructure)
}

/// `movie` with each known icon drawn as a key cap, labelled with `glyph`'s
/// outlines.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws key caps")
)]
pub(crate) fn key_caps(
    movie: &[u8],
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<u8>, Refusal> {
    key_caps_for_context(movie, PromptContext::OnFoot, glyph)
}

/// Hand-built movies for the tests of this module and of [`hook`].
#[cfg(test)]
pub(crate) mod fixtures {
    use super::ICONS;

    pub(crate) const END: u16 = 0;
    pub(crate) const SHOW_FRAME: u16 = 1;
    pub(crate) const PLACE_OBJECT_2: u16 = 26;
    pub(crate) const DEFINE_SHAPE_3: u16 = 32;
    pub(crate) const DEFINE_SPRITE: u16 = 39;
    pub(crate) const PLACE_OBJECT_3: u16 = 70;
    pub(crate) const SYMBOL_CLASS: u16 = 76;

    /// The first sprite id the fixtures give.
    pub(crate) const FIRST_SPRITE: u16 = 60_000;

    pub(crate) fn tag(code: u16, body: &[u8]) -> Vec<u8> {
        let mut bytes = ((code << 6) | 0x3F).to_le_bytes().to_vec();
        bytes.extend(u32::try_from(body.len()).unwrap().to_le_bytes());
        bytes.extend(body);
        bytes
    }

    /// A placement of `shape` at `depth`, with a matrix.
    pub(crate) fn place(depth: u16, shape: u16) -> Vec<u8> {
        let mut body = vec![0b110];
        body.extend(depth.to_le_bytes());
        body.extend(shape.to_le_bytes());
        tag(PLACE_OBJECT_2, &body)
    }

    /// A placement of `shape` at `depth` as a mask over deeper ones.
    pub(crate) fn mask(depth: u16, shape: u16) -> Vec<u8> {
        let mut body = vec![0x46];
        body.extend(depth.to_le_bytes());
        body.extend(shape.to_le_bytes());
        tag(PLACE_OBJECT_2, &body)
    }

    /// The body a hand-built movie gives the shape `id`.
    pub(crate) fn picture(id: u16) -> Vec<u8> {
        [id.to_le_bytes(), [0xAB, 0xCD]].concat()
    }

    /// A movie of `shapes`, then sprites of their own tags, then a class
    /// table naming characters.
    pub(crate) fn movie(
        shapes: &[u16],
        sprites: &[(u16, Vec<Vec<u8>>)],
        classes: &[(u16, String)],
    ) -> Vec<u8> {
        let mut bytes = b"GFX\x0b\0\0\0\0\0\0\x1e\x01\0".to_vec();
        for &shape in shapes {
            bytes.extend(tag(DEFINE_SHAPE_3, &picture(shape)));
        }
        for (id, own) in sprites {
            let mut body = [id.to_le_bytes(), [0, 0]].concat();
            body.extend(own.concat());
            body.extend(tag(END, &[]));
            bytes.extend(tag(DEFINE_SPRITE, &body));
        }
        let mut table = u16::try_from(classes.len()).unwrap().to_le_bytes().to_vec();
        for (id, name) in classes {
            table.extend(id.to_le_bytes());
            table.extend(name.bytes());
            table.push(0);
        }
        bytes.extend(tag(SYMBOL_CLASS, &table));
        bytes.extend(tag(END, &[]));
        let len = u32::try_from(bytes.len()).unwrap().to_le_bytes();
        bytes[4..8].copy_from_slice(&len);
        bytes
    }

    /// Every known icon with three shapes of its own, placed back to
    /// front: 100 times its number, and the two after it.
    pub(crate) fn known_icons() -> Vec<(u32, Vec<u16>)> {
        ICONS
            .iter()
            .map(|&(number, _)| {
                let first = 100 * u16::try_from(number).unwrap();
                (number, vec![first, first + 1, first + 2])
            })
            .collect()
    }

    /// The parts of a movie, for a test to change before it is built.
    pub(crate) struct MovieParts {
        pub(crate) shapes: Vec<u16>,
        pub(crate) sprites: Vec<(u16, Vec<Vec<u8>>)>,
        pub(crate) classes: Vec<(u16, String)>,
    }

    impl MovieParts {
        pub(crate) fn movie(&self) -> Vec<u8> {
            movie(&self.shapes, &self.sprites, &self.classes)
        }
    }

    /// The parts of a movie of `icons`, each a sprite placing its shapes at
    /// depths 1, 2 and so on, with a class named for its number.
    pub(crate) fn parts(icons: &[(u32, Vec<u16>)]) -> MovieParts {
        let mut shapes: Vec<u16> = icons
            .iter()
            .flat_map(|(_, shapes)| shapes.clone())
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        let sprite = |index: usize| FIRST_SPRITE + u16::try_from(index).unwrap();
        let sprites = icons
            .iter()
            .enumerate()
            .map(|(index, (_, shapes))| {
                let placed = (1..).zip(shapes).map(|(depth, &shape)| place(depth, shape));
                (sprite(index), placed.collect())
            })
            .collect();
        let classes = icons
            .iter()
            .enumerate()
            .map(|(index, (number, _))| (sprite(index), format!("icon_{number}")))
            .collect();
        MovieParts {
            shapes,
            sprites,
            classes,
        }
    }

    pub(crate) fn icon_movie(icons: &[(u32, Vec<u16>)]) -> Vec<u8> {
        parts(icons).movie()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use pegasus_core::pad::{PadControl, VK_BACK, VK_RETURN, fallback_key};
    use pegasus_formats::gfx::{Contour, Edge, Point};

    use super::fixtures::{
        DEFINE_SHAPE_3, PLACE_OBJECT_3, SHOW_FRAME, icon_movie, known_icons, mask, parts, picture,
        place, tag,
    };
    use super::{
        Glyph, ICONS, Refusal, controls, icon_number, input_labels, key_caps, key_label, label,
    };

    #[test]
    fn look_prompts_match_the_stock_controls() {
        use PadControl as C;
        let move_right_stick = [C::RightStickUp, C::RightStickLeft];
        assert_eq!(input_labels(&move_right_stick), Some(vec!["I", "J"]));
        assert_eq!(input_labels(&[C::RightStick]), Some(vec!["H"]));
    }

    /// A square half an em wide on the baseline, clockwise with y up.
    fn square(_: char) -> Option<Glyph> {
        Some(Glyph {
            contours: vec![Contour {
                start: [0.0, 0.0],
                edges: [[0.0, 0.5], [0.5, 0.5], [0.5, 0.0], [0.0, 0.0]]
                    .map(Edge::Line)
                    .to_vec(),
            }],
            advance_ems: 0.6,
        })
    }

    /// A square glyph for each character of `text`.
    fn squares(text: &str) -> HashMap<char, Glyph> {
        text.chars()
            .filter_map(|character| Some((character, square(character)?)))
            .collect()
    }

    /// `movie` with `tag` as its first tag, after its 13-byte header.
    fn with_first_tag(movie: &[u8], tag: &[u8]) -> Vec<u8> {
        let mut bytes = [&movie[..13], tag, &movie[13..]].concat();
        let len = u32::try_from(bytes.len()).unwrap().to_le_bytes();
        bytes[4..8].copy_from_slice(&len);
        bytes
    }

    /// The tags of a fixture movie (all with long headers) after its
    /// 13-byte header: code and body.
    fn fixture_tags(movie: &[u8]) -> Vec<(u16, &[u8])> {
        let mut found = Vec::new();
        let mut at = 13;
        while at < movie.len() {
            let code = u16::from_le_bytes([movie[at], movie[at + 1]]) >> 6;
            let len = u32::from_le_bytes(movie[at + 2..at + 6].try_into().unwrap());
            let end = at + 6 + usize::try_from(len).unwrap();
            found.push((code, &movie[at + 6..end]));
            at = end;
        }
        found
    }

    /// The body of each shape tag of a fixture movie, by the shape's id.
    fn shape_bodies(movie: &[u8]) -> Vec<(u16, &[u8])> {
        fixture_tags(movie)
            .into_iter()
            .filter(|&(code, _)| code == DEFINE_SHAPE_3)
            .map(|(_, body)| (u16::from_le_bytes([body[0], body[1]]), body))
            .collect()
    }

    /// The fill a written shape has, after its id and 7 bytes of bounds.
    fn fill(body: &[u8]) -> &[u8] {
        &body[9..17]
    }

    const WHITE_FILL: [u8; 8] = [1, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0x10];
    const BLACK_FILL: [u8; 8] = [1, 0, 0, 0, 0, 0xFF, 0, 0x10];

    /// Checks that the shapes `redrawn` names were drawn anew and every
    /// other shape kept the fixtures' picture.
    fn redrawn_only(movie: &[u8], redrawn: impl Fn(u16) -> bool) {
        for (id, body) in shape_bodies(movie) {
            assert_eq!(body != picture(id), redrawn(id), "{id}");
        }
    }

    #[test]
    fn every_known_icon_becomes_a_white_cap_under_a_black_label() {
        let mut icons = known_icons();
        // An icon whose number is not a gamepad control keeps its picture.
        icons.push((3, vec![1, 2]));
        let original = icon_movie(&icons);

        let redrawn = key_caps(&original, &square).unwrap();

        let bodies = shape_bodies(&redrawn);
        assert_eq!(bodies.len(), 3 * ICONS.len() + 2);
        for (id, body) in bodies {
            let empty = [
                &id.to_le_bytes()[..],
                &[0x08, 0x00, 1, 0, 0, 0, 0, 0xFF, 0, 0x10, 0x00],
            ]
            .concat();
            match (id < 100, id % 100) {
                (true, _) => assert_eq!(body, picture(id), "{id}"),
                (false, 0) => assert_eq!(fill(body), WHITE_FILL, "{id}"),
                (false, 1) => assert_eq!(fill(body), BLACK_FILL, "{id}"),
                (false, _) => assert_eq!(body, empty, "{id}"),
            }
        }
        assert_eq!(
            redrawn[4..8],
            u32::try_from(redrawn.len()).unwrap().to_le_bytes()
        );
        // Sprites, classes and the end tag are as they were.
        let others = |movie| {
            fixture_tags(movie)
                .into_iter()
                .filter(|&(code, _)| code != DEFINE_SHAPE_3)
                .map(|(code, body)| (code, body.to_vec()))
                .collect::<Vec<_>>()
        };
        assert_eq!(others(&redrawn), others(&original));
    }

    #[test]
    fn a_movie_with_few_known_icons_is_not_the_icon_movie() {
        // 19 known numbers, the face buttons among them.
        let mut icons = known_icons();
        icons.retain(|&(number, _)| number >= 21);
        icons.truncate(19);
        icons.push((3, vec![1, 2]));

        assert_eq!(
            key_caps(&icon_movie(&icons), &square),
            Err(Refusal::NotIconMovie)
        );
        assert_eq!(key_caps(b"GFX", &square), Err(Refusal::NotIconMovie));
    }

    #[test]
    fn a_movie_with_few_icons_of_two_shapes_is_not_the_icon_movie() {
        // Every number is known, but each icon is a single shape.
        let icons: Vec<(u32, Vec<u16>)> = known_icons()
            .into_iter()
            .map(|(number, shapes)| (number, shapes[..1].to_vec()))
            .collect();

        assert_eq!(
            key_caps(&icon_movie(&icons), &square),
            Err(Refusal::NotIconMovie)
        );
    }

    #[test]
    fn a_movie_with_a_button_leaves_its_icons_alone() {
        // A button's records name characters too.
        let button = tag(34, &[1, 0, 0, 0, 0, 0]);
        let movie = with_first_tag(&icon_movie(&known_icons()), &button);

        assert_eq!(key_caps(&movie, &square), Err(Refusal::UnreadableStructure));
    }

    #[test]
    fn a_movie_without_the_face_buttons_is_not_the_icon_movie() {
        let mut icons = known_icons();
        icons.retain(|&(number, _)| number != 33);

        assert_eq!(
            key_caps(&icon_movie(&icons), &square),
            Err(Refusal::NotIconMovie)
        );
    }

    #[test]
    fn a_movie_where_no_icon_can_be_drawn_is_left_alone() {
        assert_eq!(
            key_caps(&icon_movie(&known_icons()), &|_| None),
            Err(Refusal::NothingDrawn)
        );
    }

    #[test]
    fn many_classes_and_sprites_are_looked_up_once_each() {
        // Classes that each named every sprite would take minutes here.
        let mut parts = parts(&known_icons());
        for id in 1..=59_999u16 {
            parts.classes.push((id, "extra_4".to_owned()));
            parts.sprites.push((id, Vec::new()));
        }

        let movie = parts.movie();

        let started = Instant::now();
        let redrawn = key_caps(&movie, &square);

        assert!(redrawn.is_ok());
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
    }

    #[test]
    fn an_icon_that_shares_a_shape_with_any_sprite_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        // A sprite with no class draws icon 4's back shape too.
        parts.sprites.push((100, vec![place(1, 400)]));

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn an_icon_placing_something_other_than_a_shape_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        // Icon 4's label is no shape of the movie.
        parts.shapes.retain(|&shape| shape != 401);

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn an_icon_whose_shape_is_defined_twice_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        parts.shapes.push(400);

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn an_icon_with_a_mask_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        parts.sprites[0].1[2] = mask(3, 402);

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn the_back_shape_is_found_by_depth_not_by_tag_order_or_id() {
        let icons = known_icons();
        let mut parts = parts(&icons);
        // Every icon places its shapes in id order, at depths 3, 2 and 1.
        for ((_, own), (_, shapes)) in parts.sprites.iter_mut().zip(&icons) {
            *own = (1..=3)
                .rev()
                .zip(shapes)
                .map(|(depth, &shape)| place(depth, shape))
                .collect();
        }

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        for (id, body) in shape_bodies(&redrawn) {
            match id % 100 {
                2 => assert_eq!(fill(body), WHITE_FILL, "{id}"),
                1 => assert_eq!(fill(body), BLACK_FILL, "{id}"),
                _ => assert_eq!(body.len(), 13, "{id}"),
            }
        }
    }

    #[test]
    fn an_icon_that_changes_over_frames_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        // Icon 4 places its last shape in a second frame.
        parts.sprites[0].1.insert(2, tag(SHOW_FRAME, &[]));

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn a_placement_that_cannot_be_read_leaves_the_movie_alone() {
        let mut parts = parts(&known_icons());
        parts
            .sprites
            .push((100, vec![tag(PLACE_OBJECT_3, &[0, 0, 1, 0])]));

        assert_eq!(
            key_caps(&parts.movie(), &square),
            Err(Refusal::UnreadableStructure)
        );
    }

    #[test]
    fn a_second_icon_with_a_number_keeps_its_picture() {
        let mut icons = known_icons();
        icons.push((30, vec![1, 2]));

        let redrawn = key_caps(&icon_movie(&icons), &square).unwrap();

        redrawn_only(&redrawn, |id| id >= 100);
    }

    #[test]
    fn an_icon_whose_key_has_no_glyph_keeps_its_picture() {
        let no_arrows = |character: char| {
            if ('\u{2190}'..='\u{2193}').contains(&character) {
                None
            } else {
                square(character)
            }
        };

        let redrawn = key_caps(&icon_movie(&known_icons()), &no_arrows).unwrap();

        // Icons 4 to 11 are the direction pad's, on the arrow keys.
        redrawn_only(&redrawn, |id| !(4..=11).contains(&(id / 100)));
    }

    #[test]
    fn the_enter_key_labels_the_a_button_and_backspace_the_b_button() {
        let only = |wanted: char| {
            move |character: char| {
                if character == wanted {
                    square(character)
                } else {
                    None
                }
            }
        };

        let enter = key_caps(&icon_movie(&known_icons()), &only('\u{21B5}')).unwrap();
        let backspace = key_caps(&icon_movie(&known_icons()), &only('\u{232B}')).unwrap();

        redrawn_only(&enter, |id| id / 100 == 30);
        redrawn_only(&backspace, |id| id / 100 == 31);
        assert_eq!(key_label(VK_RETURN), Some("\u{21B5}"));
        assert_eq!(key_label(VK_BACK), Some("\u{232B}"));
        assert_eq!(controls(30), Some(&[PadControl::A][..]));
        assert_eq!(controls(31), Some(&[PadControl::B][..]));
    }

    #[test]
    fn each_character_is_asked_for_once() {
        let asked = Cell::new(0);
        let counting = |character| {
            asked.set(asked.get() + 1);
            square(character)
        };

        key_caps(&icon_movie(&known_icons()), &counting).unwrap();

        // Arrows 4, letters 16, "Esc" and "Tab" 5 more, Enter and Backspace 2.
        assert_eq!(asked.get(), 27);
    }

    #[test]
    fn every_key_of_the_stand_in_pad_has_a_label() {
        for control in ICONS.iter().flat_map(|(_, controls)| controls.iter()) {
            assert!(key_label(fallback_key(*control)).is_some(), "{control:?}");
        }
        assert_eq!(key_label(0x1B), Some("Esc"));
        assert_eq!(key_label(b'Q'), Some("Q"));
        assert_eq!(key_label(0x14), Some("Caps"));
        assert_eq!(key_label(0x21), Some("PgUp"));
        assert_eq!(key_label(0x2E), Some("Del"));
        assert_eq!(key_label(0x70), Some("F1"));
        assert_eq!(key_label(0x7B), Some("F12"));
        assert_eq!(key_label(0xFF), None);
    }

    #[test]
    fn bound_keys_name_each_control_by_its_first_key_with_a_label() {
        use super::labels_for;
        use pegasus_core::pad::{VK_MOUSE_DOWN, VK_MOUSE_LEFT, VK_MOUSE_RIGHT, VK_MOUSE_UP};
        let bound = vec![
            (PadControl::A, vec![0x0E, 0x10, 0x0D]),
            (PadControl::RightTrigger, vec![0x01]),
            (PadControl::X, vec![0x20]),
            (PadControl::Y, vec![b'5']),
            (PadControl::B, vec![]),
            (PadControl::RightStickUp, vec![VK_MOUSE_UP]),
            (PadControl::RightStickDown, vec![VK_MOUSE_DOWN]),
            (PadControl::RightStickLeft, vec![VK_MOUSE_LEFT]),
            (PadControl::RightStickRight, vec![VK_MOUSE_RIGHT]),
        ];
        assert_eq!(
            labels_for(Some(&bound), &[PadControl::A]),
            Some(vec!["Shift"])
        );
        assert_eq!(
            labels_for(Some(&bound), &[PadControl::RightTrigger]),
            Some(vec!["LMB"])
        );
        assert_eq!(
            labels_for(Some(&bound), &[PadControl::X, PadControl::Y]),
            Some(vec!["Space", "5"])
        );
        // Explicitly unbound controls render `-` so no stray Xbox icon stays in PC mode.
        assert_eq!(labels_for(Some(&bound), &[PadControl::B]), Some(vec!["-"]));
        // Mouse-axis right-stick directions collapse cleanly into Mouse / M↑↓ / M←→ / M↑.
        assert_eq!(
            labels_for(Some(&bound), &[PadControl::RightStickUp]),
            Some(vec!["M\u{2191}"])
        );
        assert_eq!(
            labels_for(
                Some(&bound),
                &[PadControl::RightStickUp, PadControl::RightStickDown]
            ),
            Some(vec!["M\u{2191}\u{2193}"])
        );
        assert_eq!(
            labels_for(
                Some(&bound),
                &[PadControl::RightStickLeft, PadControl::RightStickRight]
            ),
            Some(vec!["M\u{2190}\u{2192}"])
        );
        assert_eq!(
            labels_for(
                Some(&bound),
                &[
                    PadControl::RightStickUp,
                    PadControl::RightStickLeft,
                    PadControl::RightStickDown,
                    PadControl::RightStickRight,
                ]
            ),
            Some(vec!["Mouse"])
        );
        // Every icon in the title's 38-icon sheet produces a non-empty PC key-cap label when
        // bound keys cover every PadControl (including synthetic mouse-axis right-stick VKs).
        let full_bound: Vec<(PadControl, Vec<u8>)> = PadControl::ALL
            .iter()
            .map(|&control| {
                let vk = match control {
                    PadControl::RightStickUp => VK_MOUSE_UP,
                    PadControl::RightStickDown => VK_MOUSE_DOWN,
                    PadControl::RightStickLeft => VK_MOUSE_LEFT,
                    PadControl::RightStickRight => VK_MOUSE_RIGHT,
                    other => fallback_key(other),
                };
                (control, vec![vk])
            })
            .collect();
        assert_eq!(ICONS.len(), 38);
        for &(icon_id, icon_controls) in ICONS {
            let labels = labels_for(Some(&full_bound), icon_controls)
                .unwrap_or_else(|| panic!("icon {icon_id} produced no PC key-cap label"));
            assert!(
                !labels.is_empty(),
                "icon {icon_id} produced empty label list"
            );
            assert!(
                labels.iter().all(|l| !l.is_empty()),
                "icon {icon_id} produced empty label"
            );
        }
        // Every numpad (including operators) and punctuation VK has a label so rebinds never leak Xbox icons.
        for vk in [
            0x60, 0x69, 0x6A, 0x6B, 0x6D, 0x6E, 0x6F, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xC0,
            0xDB, 0xDC, 0xDD, 0xDE,
        ] {
            assert!(key_label(vk).is_some(), "missing label for VK {vk:#x}");
        }
        // Without bindings, the stand-in pad's keys.
        assert_eq!(labels_for(None, &[PadControl::A]), Some(vec!["\u{21B5}"]));
    }

    #[test]
    fn pc_native_prompt_table_shows_m_for_map_enter_for_confirm_and_backspace_for_back() {
        use super::labels_for;
        use pegasus_core::pad::{VK_MOUSE_DOWN, VK_MOUSE_LEFT, VK_MOUSE_RIGHT, VK_MOUSE_UP};
        let pc_native = vec![
            (PadControl::Menu, vec![0x1B, b'P']),
            (PadControl::View, vec![b'M']),
            (PadControl::A, vec![VK_RETURN, 0x10]),
            (PadControl::B, vec![VK_BACK, b'R']),
            (PadControl::X, vec![0x20]),
            (PadControl::Y, vec![b'F']),
            (PadControl::Up, vec![0x26]),
            (PadControl::Down, vec![0x28]),
            (PadControl::Left, vec![0x25]),
            (PadControl::Right, vec![b'E', 0x27]),
            (PadControl::LeftShoulder, vec![0x09, 0x05]),
            (PadControl::RightShoulder, vec![b'Q', 0x06]),
            (PadControl::LeftStick, vec![0x11]),
            (PadControl::RightStick, vec![b'C']),
            (PadControl::LeftTrigger, vec![0x02, b'Z']),
            (PadControl::RightTrigger, vec![0x01, b'X']),
            (PadControl::LeftStickUp, vec![b'W']),
            (PadControl::LeftStickDown, vec![b'S']),
            (PadControl::LeftStickLeft, vec![b'A']),
            (PadControl::LeftStickRight, vec![b'D']),
            (PadControl::RightStickUp, vec![VK_MOUSE_UP]),
            (PadControl::RightStickDown, vec![VK_MOUSE_DOWN]),
            (PadControl::RightStickLeft, vec![VK_MOUSE_LEFT]),
            (PadControl::RightStickRight, vec![VK_MOUSE_RIGHT]),
        ];
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::View]),
            Some(vec!["M"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::Menu]),
            Some(vec!["Esc"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::A]),
            Some(vec!["\u{21B5}"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::B]),
            Some(vec!["\u{232B}"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::X]),
            Some(vec!["Space"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::Y]),
            Some(vec!["F"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::LeftShoulder]),
            Some(vec!["Tab"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::RightShoulder]),
            Some(vec!["Q"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::LeftStick]),
            Some(vec!["Ctrl"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::RightStick]),
            Some(vec!["C"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::LeftTrigger]),
            Some(vec!["RMB"])
        );
        assert_eq!(
            labels_for(Some(&pc_native), &[PadControl::RightTrigger]),
            Some(vec!["LMB"])
        );
        for &(icon_id, icon_controls) in ICONS {
            let labels = labels_for(Some(&pc_native), icon_controls)
                .unwrap_or_else(|| panic!("icon {icon_id} missing PC Native label"));
            assert!(!labels.is_empty() && labels.iter().all(|l| !l.is_empty()));
        }
    }

    fn line(x: i32, y: i32) -> Edge {
        Edge::Line(Point { x, y })
    }

    #[test]
    fn one_character_is_centred_at_the_tallest_size() {
        // Half an em drawn 640 twips tall, around the middle of a 1280-twip
        // cell.
        assert_eq!(
            label(&["A"], &squares("A")),
            Some(vec![Contour {
                start: Point { x: 320, y: 960 },
                edges: vec![
                    line(320, 320),
                    line(960, 320),
                    line(960, 960),
                    line(320, 960)
                ],
            }])
        );
    }

    #[test]
    fn four_keys_are_set_in_two_rows_inside_the_margin() {
        let contours = label(&["A", "B", "C", "D"], &squares("ABCD")).unwrap();

        // 1.55 ems of height fill the 780 twips between the margins.
        let starts: Vec<Point> = contours.iter().map(|contour| contour.start).collect();
        assert_eq!(
            starts,
            [
                Point { x: 363, y: 502 },
                Point { x: 665, y: 502 },
                Point { x: 363, y: 1030 },
                Point { x: 665, y: 1030 },
            ]
        );
        assert_eq!(
            contours[0].edges,
            [
                line(363, 250),
                line(615, 250),
                line(615, 502),
                line(363, 502)
            ]
        );
    }

    #[test]
    fn two_keys_of_four_characters_stay_in_one_row() {
        let contours = label(&["Esc", "\u{21B5}"], &squares("Esc\u{21B5}")).unwrap();

        assert_eq!(contours.len(), 4);
        assert!(
            contours
                .iter()
                .all(|contour| contour.start.y == contours[0].start.y)
        );
    }

    #[test]
    fn a_label_with_a_character_without_a_glyph_is_not_drawn() {
        assert_eq!(label(&["A", "B"], &squares("A")), None);
        assert_eq!(label(&[], &squares("A")), None);
    }

    #[test]
    fn a_class_name_gives_the_number_after_its_last_underscore() {
        assert_eq!(icon_number(b"icon_12"), Some(12));
        assert_eq!(icon_number(b"a_b_7"), Some(7));
        assert_eq!(icon_number(b"7"), None);
        assert_eq!(icon_number(b"icon_"), None);
        assert_eq!(icon_number(b"icon_1a"), None);
        assert_eq!(icon_number(b""), None);
        assert_eq!(icon_number(b"icon_99999999999"), None);
    }

    #[test]
    fn context_bound_keys_produce_distinct_glyphs_for_on_foot_menu_and_wheel() {
        use super::{PromptContext, VK_TAB, key_cap_shapes_with_bound};
        use PadControl as C;

        let movie = icon_movie(&known_icons());
        let mut tables: [Vec<(PadControl, Vec<u8>)>; PromptContext::COUNT] =
            std::array::from_fn(|_| {
                vec![
                    (C::LeftShoulder, vec![VK_TAB]),
                    (C::RightShoulder, vec![b'Q']),
                    (C::A, vec![0x10]),
                    (C::B, vec![b'R']),
                ]
            });
        tables[PromptContext::Menu.index()] = vec![
            (C::LeftShoulder, vec![b'Q']),
            (C::RightShoulder, vec![b'E']),
            (C::A, vec![VK_RETURN]),
            (C::B, vec![0x1B]),
        ];
        tables[PromptContext::Wheel.index()] = vec![
            (C::LeftShoulder, vec![VK_TAB]),
            (C::RightShoulder, vec![b'R']),
            (C::Left, vec![b'Q']),
            (C::Right, vec![b'E']),
            (C::A, vec![0x01]),
        ];

        // Give every character a distinct outline width so shapes differ visibly across labels.
        let distinct_glyph = |ch: char| {
            let w = 0.25 + (f64::from(u32::from(ch) % 17) * 0.03);
            Some(Glyph {
                contours: vec![Contour {
                    start: [0.0, 0.0],
                    edges: [[0.0, 0.5], [w, 0.5], [w, 0.0], [0.0, 0.0]]
                        .map(Edge::Line)
                        .to_vec(),
                }],
                advance_ems: w + 0.05,
            })
        };

        let on_foot = key_cap_shapes_with_bound(
            &movie,
            Some(&tables[PromptContext::OnFoot.index()]),
            &distinct_glyph,
        )
        .unwrap();
        let menu = key_cap_shapes_with_bound(
            &movie,
            Some(&tables[PromptContext::Menu.index()]),
            &distinct_glyph,
        )
        .unwrap();
        let wheel = key_cap_shapes_with_bound(
            &movie,
            Some(&tables[PromptContext::Wheel.index()]),
            &distinct_glyph,
        )
        .unwrap();

        // Icon 36 is RightShoulder (front label shape = 3601): OnFoot=Q, Menu=E, Wheel=R.
        let find = |bodies: &[pegasus_formats::gfx::ShapeBody], id: u16| {
            bodies.iter().find(|b| b.id() == id).unwrap().clone()
        };
        let rb_foot = find(&on_foot, 3601);
        let rb_menu = find(&menu, 3601);
        let rb_wheel = find(&wheel, 3601);
        assert_ne!(rb_foot, rb_menu);
        assert_ne!(rb_foot, rb_wheel);
        assert_ne!(rb_menu, rb_wheel);
        // Every redrawn shape decodes cleanly into SolidShapeParts for native Scaleform upload.
        assert!(rb_wheel.solid_parts().is_some());
    }
}
