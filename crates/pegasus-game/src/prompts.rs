//! Context-aware PC keyboard/mouse key caps and PlayStation DualSense/DualShock
//! button glyphs synthesized directly into the title's Scaleform button-icon movie.
//!
//! Recognizes the title's button-icon sheet structurally via its exported symbol
//! class numbering and static sprite layer stacks, rewrites icon vector shapes
//! into rounded key caps or PlayStation button symbols, and provides shared
//! live-context state and hook offset definitions for [`hook`] and [`live`].

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use pegasus_core::pad::{
    PadControl, VK_BACK, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_MOUSE_DOWN, VK_MOUSE_LEFT, VK_MOUSE_RIGHT,
    VK_MOUSE_UP, VK_RETURN, VK_RIGHT, VK_TAB, VK_UP, fallback_key,
};
use pegasus_formats::gfx;

#[cfg(windows)]
pub mod hook;
#[cfg(windows)]
pub(crate) mod live;
#[path = "prompts/playstation.rs"]
mod ps_prompts;
use ps_prompts as playstation;
#[cfg(windows)]
#[path = "prompts/font.rs"]
mod sys_font;

/// Active gameplay or UI input context driving live PC key-cap prompt selection.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PromptContext {
    /// On-foot exploration and combat.
    #[default]
    OnFoot = 0,
    /// Pause, frontend, shop, dialogue, and world map screens.
    Menu = 1,
    /// Radial weapon and item wheel (`HUD_QUICK_SELECT`).
    Wheel = 2,
    /// Unarmed lock-on interaction prompts.
    LockOn = 3,
    /// Ground or watercraft driver seat.
    Vehicle = 4,
    /// Fixed-wing or rotary aircraft pilot seat.
    Aircraft = 5,
}

impl PromptContext {
    /// Number of distinct prompt contexts supported.
    pub const COUNT: usize = 6;

    /// Ordered array of all prompt contexts indexed by discriminant.
    pub const ALL: [Self; Self::COUNT] = [
        Self::OnFoot,
        Self::Menu,
        Self::Wheel,
        Self::LockOn,
        Self::Vehicle,
        Self::Aircraft,
    ];

    /// Decodes a raw discriminant byte back into a [`PromptContext`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Menu,
            2 => Self::Wheel,
            3 => Self::LockOn,
            4 => Self::Vehicle,
            5 => Self::Aircraft,
            _ => Self::OnFoot,
        }
    }

    /// Stable identifier string for telemetry, logs, and diagnostics.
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

    /// Zero-based table index (`0..Self::COUNT`).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Replacement visual glyph family rendered into the icon movie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Rounded white PC key caps with black host-font key labels.
    KeyCaps,
    /// PlayStation DualSense/DualShock button symbols and shoulder tags.
    PlayStation,
}

impl Style {
    /// Rewrites `movie` into this prompt style using `lookup_glyph` for character outlines.
    #[cfg(any(windows, test))]
    pub(crate) fn render_movie(
        self,
        movie: &[u8],
        lookup_glyph: &dyn Fn(char) -> Option<GlyphOutline>,
    ) -> Result<Vec<u8>, PromptError> {
        match self {
            Style::KeyCaps => key_caps(movie, lookup_glyph),
            Style::PlayStation => playstation::playstation(movie, lookup_glyph),
        }
    }
}

/// User prompt style preference (`PEGASUS_PROMPTS=auto|pc|xbox|playstation` and `F1 -> Controls`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PromptPreference {
    /// Dynamically tracks the most recently active input device.
    #[default]
    Auto = 0,
    /// Always display PC keyboard & mouse key caps.
    Pc = 1,
    /// Keep unmodified retail Xbox button icons.
    Xbox = 2,
    /// Always display PlayStation button symbols.
    PlayStation = 3,
}

impl PromptPreference {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Pc, Self::Xbox, Self::PlayStation];

    pub const fn as_str(self) -> &'static str {
        match self {
            PromptPreference::Auto => "auto",
            PromptPreference::Pc => "pc",
            PromptPreference::Xbox => "xbox",
            PromptPreference::PlayStation => "playstation",
        }
    }

    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Pc,
            2 => Self::Xbox,
            3 => Self::PlayStation,
            _ => Self::Auto,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Some(Self::Auto),
            "pc" | "keys" | "keycaps" | "keyboard" | "kb" | "kbm" | "mnk" => Some(Self::Pc),
            "xbox" => Some(Self::Xbox),
            "playstation" | "ps" | "dualsense" => Some(Self::PlayStation),
            _ => None,
        }
    }
}

/// RVA from the title image base to an 8-byte data/function pointer slot.
#[derive(Clone, Copy, Debug)]
pub struct PointerOffset(pub u32); // image-relative pointer slot RVA

/// RVA from the title image base to the entry instruction of a function or call site.
#[derive(Clone, Copy, Debug)]
pub struct CodeOffset(pub u32); // image-relative code RVA

/// Verified Scaleform GFx 4 render-tree offsets enabling live zero-restart prompt swapping.
#[derive(Debug, Clone, Copy)]
pub struct LiveHookOffsets {
    /// `call` site inside `GFx_DefineShapeLoader` registering `ConstShapeCharacterDef`.
    pub define_shape_register_call: CodeOffset,
    /// Target function of `define_shape_register_call`.
    pub define_shape_register_callee: CodeOffset,
    /// `Render::TreeShape::NodeData::updateCache` entry.
    pub tree_shape_update_cache: CodeOffset,
    /// `Render::TreeCacheShape::UpdateChildSubtree` entry.
    pub tree_cache_shape_update_subtree: CodeOffset,
    /// `Render::TreeCacheShape::~TreeCacheShape` entry.
    pub tree_cache_shape_dtor: CodeOffset,
    /// `Render::TreeCacheShapeLayer` sort-key builder entry.
    pub build_shape_sort_key: CodeOffset,
    /// `Render::TreeCacheShapeLayer` mesh-key creator entry.
    pub create_mesh_key: CodeOffset,
    /// `Render::Renderer2DImpl::Display` entry.
    pub renderer2d_display: CodeOffset,
    /// Global `Memory::pGlobalHeap` pointer slot.
    pub global_heap_ptr: PointerOffset,
    /// `GFx::ShapeDataDefs` vtable RVA in `.rdata`.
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

/// Verified title build offsets consumed by the prompt movie redirection hook.
#[derive(Clone, Copy, Debug)]
pub struct HookOffsets {
    /// Function pointer slot invoked by the UI runtime to resolve movie memory addresses.
    pub movie_address_builder: crate::prompts::PointerOffset,
    /// Scaleform string assignment helper (`Assign(UiString*, const char*)`).
    pub string_assign: crate::prompts::CodeOffset,
    /// Optional Scaleform GFx 4 render-tree hooks for zero-restart live hot-swapping.
    pub live: Option<LiveHookOffsets>,
}

/// 2D coordinates in em units (X right; Y up in source glyphs, Y down once laid out).
pub(super) type EmCoord = [f64; 2];

/// Vector outline of a single Unicode character in em units.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct GlyphOutline {
    pub(super) contours: Vec<gfx::Contour<EmCoord>>,
    pub(super) advance_em: f64,
}

/// Standard icon cell extent in SWF twips (64 px * 20 twips/px).
pub(super) const CELL_SIZE_TWIPS: i32 = 1280;

/// Key-cap outer margin and quadratic corner radius in twips.
const KEYCAP_INSET_TWIPS: i32 = 50;
const KEYCAP_CORNER_TWIPS: i32 = 220;
/// Inner horizontal/vertical label safe margin in twips.
const LABEL_PADDING_TWIPS: i32 = 250;
/// Maximum single-row glyph height in twips (half cell height for visual uniformity).
const MAX_SINGLE_ROW_TWIPS: f64 = 640.0;
/// Baseline-to-baseline spacing for stacked two-row labels, in ems.
const MULTI_ROW_PITCH_EMS: f64 = 1.05;

const RGBA_WHITE: [u8; 4] = [0xff, 0xff, 0xff, 0xff];
const RGBA_BLACK: [u8; 4] = [0x00, 0x00, 0x00, 0xff];

/// Minimum recognized icon sprites required to positively identify the prompt icon sheet.
const MIN_RECOGNIZED_ICONS: usize = 20;

const REQUIRED_FACE_CONTROLS: [PadControl; 4] =
    [PadControl::A, PadControl::B, PadControl::X, PadControl::Y];

const DPAD_ALL: &[PadControl] = {
    use PadControl as P;
    &[P::Up, P::Down, P::Left, P::Right]
};
const LEFT_STICK_QUAD: &[PadControl] = {
    use PadControl as P;
    &[
        P::LeftStickUp,
        P::LeftStickLeft,
        P::LeftStickDown,
        P::LeftStickRight,
    ]
};
const RIGHT_STICK_QUAD: &[PadControl] = {
    use PadControl as P;
    &[
        P::RightStickUp,
        P::RightStickLeft,
        P::RightStickDown,
        P::RightStickRight,
    ]
};

/// Mapping from retail Xbox Series 1.0.2.1 icon-sheet symbol IDs to logical gamepad controls.
pub(super) const ICON_CATALOG: &[(u32, &[PadControl])] = {
    use PadControl as P;
    &[
        (4, &[P::Up]),
        (5, &[P::Down]),
        (6, &[P::Left]),
        (7, &[P::Right]),
        (8, DPAD_ALL),
        (9, DPAD_ALL),
        (10, &[P::Up, P::Down]),
        (11, &[P::Left, P::Right]),
        (12, &[P::LeftStickUp]),
        (13, &[P::LeftStickDown]),
        (14, &[P::LeftStickLeft]),
        (15, &[P::LeftStickRight]),
        (16, &[P::LeftStick]),
        (17, LEFT_STICK_QUAD),
        (18, &[P::LeftStickUp, P::LeftStickDown]),
        (19, &[P::LeftStickLeft, P::LeftStickRight]),
        (20, LEFT_STICK_QUAD),
        (21, &[P::RightStickUp]),
        (22, &[P::RightStickDown]),
        (23, &[P::RightStickLeft]),
        (24, &[P::RightStickRight]),
        (25, &[P::RightStick]),
        (26, RIGHT_STICK_QUAD),
        (27, &[P::RightStickUp, P::RightStickDown]),
        (28, &[P::RightStickLeft, P::RightStickRight]),
        (29, RIGHT_STICK_QUAD),
        (30, &[P::A]),
        (31, &[P::B]),
        (32, &[P::X]),
        (33, &[P::Y]),
        (34, &[P::LeftShoulder]),
        (35, &[P::LeftTrigger]),
        (36, &[P::RightShoulder]),
        (37, &[P::RightTrigger]),
        (38, &[P::Menu]),
        (39, &[P::View]),
        (58, LEFT_STICK_QUAD),
        (59, RIGHT_STICK_QUAD),
    ]
};

/// Looks up the logical gamepad controls depicted by a prompt sheet icon number.
pub(super) fn lookup_controls(icon_id: u32) -> Option<&'static [PadControl]> {
    for &(id, ctrls) in ICON_CATALOG {
        if id == icon_id {
            return Some(ctrls);
        }
    }
    None
}

/// Optional host-layout remapping table from US-QWERTY `A..=Z` to printed ASCII uppercase.
static LAYOUT_PRINTED_ALPHA: OnceLock<[u8; 26]> = OnceLock::new();

/// Registers the host keyboard's printed ASCII letters for US `A..=Z` key positions.
/// Returns `false` if already registered.
pub fn use_printed_letters(layout_map: [u8; 26]) -> bool {
    LAYOUT_PRINTED_ALPHA.set(layout_map).is_ok()
}

/// Binding table pairing each logical [`PadControl`] with one or more Win32 virtual keys.
type ContextKeyBindings = Vec<(PadControl, Vec<u8>)>;
static ACTIVE_KEY_BINDINGS: Mutex<Option<[ContextKeyBindings; PromptContext::COUNT]>> =
    Mutex::new(None);
static KEY_BINDINGS_REVISION: AtomicU64 = AtomicU64::new(0);

/// Applies a single binding table uniformly across all six prompt contexts.
pub fn use_bound_keys(keys: ContextKeyBindings) -> bool {
    let replicated = std::array::from_fn(|_| keys.clone());
    use_context_bound_keys(replicated)
}

/// Atomically replaces all six context-specific PC key-cap binding tables.
/// Returns `true` when any context table changed and wakes the live render hook.
pub fn use_context_bound_keys(tables: [ContextKeyBindings; PromptContext::COUNT]) -> bool {
    let mut locked = ACTIVE_KEY_BINDINGS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if locked.as_ref() == Some(&tables) {
        return false;
    }
    *locked = Some(tables);
    KEY_BINDINGS_REVISION.fetch_add(1, Ordering::Release);
    drop(locked);
    #[cfg(windows)]
    hook::notify_live_state_changed();
    true
}

/// Monotonic revision bumped whenever [`ACTIVE_KEY_BINDINGS`] changes.
#[cfg(any(windows, test))]
pub(crate) fn bound_keys_revision() -> u64 {
    KEY_BINDINGS_REVISION.load(Ordering::Acquire)
}

const ASCII_ALPHA_LABELS: [&str; 26] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y", "Z",
];
const ASCII_DIGIT_LABELS: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
const NUMPAD_DIGIT_LABELS: [&str; 10] =
    ["N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"];
const FUNCTION_KEY_LABELS: [&str; 12] = [
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
];

/// Converts a Win32 virtual-key code (or synthetic mouse-axis VK) into its
/// short printable key-cap caption.
pub(super) fn resolve_vk_label(vk: u8) -> Option<&'static str> {
    if vk.is_ascii_digit() {
        return Some(ASCII_DIGIT_LABELS[usize::from(vk - b'0')]);
    }
    if vk.is_ascii_uppercase() {
        let printed = match LAYOUT_PRINTED_ALPHA.get() {
            Some(map) => map[usize::from(vk - b'A')],
            None => vk,
        };
        let idx = usize::from(printed.checked_sub(b'A')?);
        return ASCII_ALPHA_LABELS.get(idx).copied();
    }
    match vk {
        // Mouse buttons and synthetic mouse movement axes
        0x01 => Some("LMB"),
        0x02 => Some("RMB"),
        0x04 => Some("MMB"),
        0x05 => Some("M4"),
        0x06 => Some("M5"),
        VK_MOUSE_UP => Some("M\u{2191}"),
        VK_MOUSE_DOWN => Some("M\u{2193}"),
        VK_MOUSE_LEFT => Some("M\u{2190}"),
        VK_MOUSE_RIGHT => Some("M\u{2192}"),

        // Editing, modifier, and navigation keys
        VK_BACK => Some("\u{232b}"),
        VK_TAB => Some("Tab"),
        VK_RETURN => Some("\u{21b5}"),
        0x10 | 0xa0 | 0xa1 => Some("Shift"),
        0x11 | 0xa2 | 0xa3 => Some("Ctrl"),
        0x12 | 0xa4 | 0xa5 => Some("Alt"),
        0x14 => Some("Caps"),
        VK_ESCAPE => Some("Esc"),
        0x20 => Some("Space"),
        0x21 => Some("PgUp"),
        0x22 => Some("PgDn"),
        0x23 => Some("End"),
        0x24 => Some("Home"),
        VK_LEFT => Some("\u{2190}"),
        VK_UP => Some("\u{2191}"),
        VK_RIGHT => Some("\u{2192}"),
        VK_DOWN => Some("\u{2193}"),
        0x2d => Some("Ins"),
        0x2e => Some("Del"),

        // Function and numpad keys
        0x70..=0x7b => Some(FUNCTION_KEY_LABELS[usize::from(vk - 0x70)]),
        0x60..=0x69 => Some(NUMPAD_DIGIT_LABELS[usize::from(vk - 0x60)]),
        0x6a => Some("N*"),
        0x6b => Some("N+"),
        0x6d => Some("N-"),
        0x6e => Some("N."),
        0x6f => Some("N/"),

        // US OEM punctuation keys
        0xba => Some(";"),
        0xbb => Some("="),
        0xbc => Some(","),
        0xbd => Some("-"),
        0xbe => Some("."),
        0xbf => Some("/"),
        0xc0 => Some("`"),
        0xdb => Some("["),
        0xdc => Some("\\"),
        0xdd => Some("]"),
        0xde => Some("'"),
        _ => None,
    }
}

fn is_mouse_axis_vk(vk: u8) -> bool {
    matches!(
        vk,
        VK_MOUSE_UP | VK_MOUSE_DOWN | VK_MOUSE_LEFT | VK_MOUSE_RIGHT
    )
}

type CaptionList = Vec<&'static str>;

/// Resolves printable key-cap captions for a prompt's control list given an optional
/// custom binding table (`None` uses the default keyboard-pad fallback keys).
fn resolve_prompt_captions(
    bindings: Option<&[(PadControl, Vec<u8>)]>,
    ctrls: &[PadControl],
) -> Option<CaptionList> {
    let Some(table) = bindings else {
        let mut defaults = Vec::with_capacity(ctrls.len());
        for &ctrl in ctrls {
            defaults.push(resolve_vk_label(fallback_key(ctrl))?);
        }
        return Some(defaults);
    };

    let first_printable_vk = |target: PadControl| -> Option<u8> {
        for (bound_ctrl, vks) in table {
            if *bound_ctrl == target {
                for &vk in vks {
                    if resolve_vk_label(vk).is_some() {
                        return Some(vk);
                    }
                }
            }
        }
        None
    };

    // Collapse multi-direction mouse-axis stick prompts into concise labels.
    if ctrls.len() == 4
        && ctrls
            .iter()
            .all(|&c| first_printable_vk(c).is_some_and(is_mouse_axis_vk))
    {
        return Some(vec!["Mouse"]);
    }
    if ctrls.len() == 2 {
        match (first_printable_vk(ctrls[0]), first_printable_vk(ctrls[1])) {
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

    let mut captions = Vec::with_capacity(ctrls.len());
    for &ctrl in ctrls {
        let mut mentioned = false;
        let mut chosen: Option<&'static str> = None;
        for (bound_ctrl, vks) in table {
            if *bound_ctrl != ctrl {
                continue;
            }
            mentioned = true;
            if chosen.is_none() {
                for &vk in vks {
                    if let Some(lbl) = resolve_vk_label(vk) {
                        chosen = Some(lbl);
                        break;
                    }
                }
            }
        }
        let text = match chosen {
            Some(lbl) => lbl,
            // Explicitly unbound entries show "-" so no stock console glyph leaks through.
            None if mentioned => "-",
            None => resolve_vk_label(fallback_key(ctrl))?,
        };
        captions.push(text);
    }
    Some(captions)
}

/// Constructs a clockwise rounded-square key-cap background contour filling the icon cell.
fn build_keycap_frame() -> gfx::Contour {
    let min = KEYCAP_INSET_TWIPS;
    let max = CELL_SIZE_TWIPS - KEYCAP_INSET_TWIPS;
    let r = KEYCAP_CORNER_TWIPS;
    let pt = |x, y| gfx::Point { x, y };
    let arc = |cx, cy, tx, ty| gfx::Edge::Curve {
        control: pt(cx, cy),
        to: pt(tx, ty),
    };

    gfx::Contour {
        start: pt(min + r, min),
        edges: vec![
            gfx::Edge::Line(pt(max - r, min)),
            arc(max, min, max, min + r),
            gfx::Edge::Line(pt(max, max - r)),
            arc(max, max, max - r, max),
            gfx::Edge::Line(pt(min + r, max)),
            arc(min, max, min, max - r),
            gfx::Edge::Line(pt(min, min + r)),
            arc(min, min, min + r, min),
        ],
    }
}

/// Laid-out single row of glyph contours in em coordinates alongside its bounding box.
struct TypesetRow {
    paths: Vec<gfx::Contour<EmCoord>>,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

fn measure_em_bounds(paths: &[gfx::Contour<EmCoord>]) -> Option<(f64, f64, f64, f64)> {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for path in paths {
        for [px, py] in path.points() {
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
        }
    }
    (max_x > min_x && max_y > min_y).then_some((min_x, max_x, min_y, max_y))
}

fn layout_em_row(
    text: &str,
    baseline_y: f64,
    glyph_cache: &HashMap<char, GlyphOutline>,
) -> Option<TypesetRow> {
    let mut pen_x = 0.0;
    let mut row_paths = Vec::new();
    for ch in text.chars() {
        let glyph = glyph_cache.get(&ch)?;
        let shift_x = pen_x;
        for src in &glyph.contours {
            row_paths.push(src.map(|[gx, gy]| [gx + shift_x, baseline_y - gy]));
        }
        pen_x += glyph.advance_em;
    }
    let (min_x, max_x, min_y, max_y) = measure_em_bounds(&row_paths)?;
    Some(TypesetRow {
        paths: row_paths,
        min_x,
        max_x,
        min_y,
        max_y,
    })
}

fn round_twip(coord: f64) -> i32 {
    coord.round() as i32
}

/// Typesets one or more key captions into centered integer twip contours inside the icon cell.
/// Four captions split cleanly into two 2-key rows; all other counts render on one row.
fn typeset_keycap_label(
    captions: &[&str],
    glyph_cache: &HashMap<char, GlyphOutline>,
) -> Option<Vec<gfx::Contour>> {
    if captions.is_empty() {
        return None;
    }

    let line_strings: Vec<String> = if captions.len() == 4 {
        vec![
            format!("{}{}", captions[0], captions[1]),
            format!("{}{}", captions[2], captions[3]),
        ]
    } else {
        vec![captions.concat()]
    };

    let mut laid_rows = Vec::with_capacity(line_strings.len());
    let mut max_row_w = 0.0f64;
    let mut max_row_h = 0.0f64;
    let mut stack_top = f64::INFINITY;
    let mut stack_bottom = f64::NEG_INFINITY;

    for (idx, line) in line_strings.iter().enumerate() {
        let row = layout_em_row(line, idx as f64 * MULTI_ROW_PITCH_EMS, glyph_cache)?;
        max_row_w = max_row_w.max(row.max_x - row.min_x);
        max_row_h = max_row_h.max(row.max_y - row.min_y);
        stack_top = stack_top.min(row.min_y);
        stack_bottom = stack_bottom.max(row.max_y);
        laid_rows.push(row);
    }

    let total_h = stack_bottom - stack_top;
    if !(max_row_w > 0.0 && max_row_h > 0.0 && total_h > 0.0) {
        return None;
    }

    let inner_box = f64::from(CELL_SIZE_TWIPS - 2 * LABEL_PADDING_TWIPS);
    let scale = (inner_box / max_row_w)
        .min(inner_box / total_h)
        .min(MAX_SINGLE_ROW_TWIPS / max_row_h);
    let cell_mid = f64::from(CELL_SIZE_TWIPS) * 0.5;
    let stack_mid_y = (stack_top + stack_bottom) * 0.5;

    let mut out = Vec::new();
    for line_row in laid_rows {
        let row_mid_x = (line_row.min_x + line_row.max_x) * 0.5;
        for path in line_row.paths {
            let mapped = path.map(|[x, y]| gfx::Point {
                x: round_twip(cell_mid + (x - row_mid_x) * scale),
                y: round_twip(cell_mid + (y - stack_mid_y) * scale),
            });
            out.push(mapped);
        }
    }
    Some(out)
}

/// Extracts the trailing decimal icon number after the final `_` in an exported class name.
fn parse_trailing_icon_id(symbol: &[u8]) -> Option<u32> {
    let sep = symbol.iter().rposition(|&b| b == b'_')?;
    let suffix = symbol.get(sep + 1..)?;
    if suffix.is_empty() || !suffix.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(suffix).ok()?.parse::<u32>().ok()
}

/// Extracts a sprite's back-to-front shape layer IDs if and only if the sprite is a
/// static single-frame stack of non-mask placements at distinct depths.
fn extract_static_layers(sprite: &gfx::Sprite) -> Option<Vec<u16>> {
    let mut by_depth: Vec<(gfx::Depth, u16)> = Vec::with_capacity(sprite.placements.len());
    for ev in &sprite.placements {
        if ev.frame != 0 {
            return None;
        }
        let gfx::Change::Place(char_id) = ev.change else {
            return None;
        };
        by_depth.push((ev.depth, char_id));
    }
    by_depth.sort_unstable_by_key(|&(depth, _)| depth);
    for pair in by_depth.windows(2) {
        if pair[0].0 == pair[1].0 {
            return None;
        }
    }
    Some(by_depth.into_iter().map(|(_, id)| id).collect())
}

/// Tallies total references to every character ID across all sprites and the root timeline.
/// Fails with `None` if any `Change::Unread` tag prevents exact reference tracking.
fn tally_character_uses(
    sprites: &[gfx::Sprite],
    root_timeline: &[gfx::Placement],
) -> Option<HashMap<u16, u32>> {
    let mut counts: HashMap<u16, u32> = HashMap::new();
    let all_events = sprites
        .iter()
        .flat_map(|sp| sp.placements.iter())
        .chain(root_timeline.iter());
    for ev in all_events {
        match ev.change {
            gfx::Change::Place(id) | gfx::Change::Mask(id) | gfx::Change::Replace(id) => {
                *counts.entry(id).or_insert(0) += 1;
            }
            gfx::Change::Modify | gfx::Change::Remove => continue,
            gfx::Change::Unread => return None,
        }
    }
    Some(counts)
}

/// Reasons a candidate GFx movie cannot be rewritten as the prompt icon sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PromptError {
    /// Movie does not match the prompt icon sheet's symbol and sprite signature.
    NotPromptSheet,
    /// Movie is the icon sheet, but contains unsupported tags preventing safe editing.
    UnsupportedLayout,
    /// Movie is valid, but zero replacement shapes could be synthesized (e.g. missing glyphs).
    NoShapesGenerated,
}

/// Recognized prompt icon entry and its depth-ordered shape character IDs (back to front).
pub(super) struct IconSprite {
    pub(super) icon_id: u32,
    pub(super) layers: Vec<u16>,
}

/// Verified button-icon movie alongside all safely rewritable icon sprites.
pub(super) struct ParsedIconSheet<'buf> {
    pub(super) movie: gfx::Movie<'buf>,
    pub(super) entries: Vec<IconSprite>,
}

/// Parses and structurally validates a Scaleform GFx movie as the prompt icon sheet.
pub(super) fn parse_icon_sheet(raw_movie: &[u8]) -> Result<ParsedIconSheet<'_>, PromptError> {
    let movie = gfx::Movie::parse(raw_movie).ok_or(PromptError::NotPromptSheet)?;
    let classes = movie.classes().ok_or(PromptError::NotPromptSheet)?;

    let mut claimed_icons: HashSet<u32> = HashSet::new();
    let mut sprite_to_icon: HashMap<u16, u32> = HashMap::new();
    for (sprite_id, symbol_name) in classes {
        let Some(icon_id) = parse_trailing_icon_id(symbol_name) else {
            continue;
        };
        if lookup_controls(icon_id).is_none() {
            continue;
        }
        if claimed_icons.insert(icon_id) {
            sprite_to_icon.entry(sprite_id).or_insert(icon_id);
        }
    }

    let has_all_faces = REQUIRED_FACE_CONTROLS.iter().all(|&face| {
        ICON_CATALOG
            .iter()
            .any(|&(id, ctrls)| ctrls == [face] && claimed_icons.contains(&id))
    });
    if claimed_icons.len() < MIN_RECOGNIZED_ICONS || !has_all_faces {
        return Err(PromptError::NotPromptSheet);
    }

    let has_buttons = movie.defines_buttons();
    if has_buttons {
        return Err(PromptError::UnsupportedLayout);
    }
    let sprites = movie.sprites().ok_or(PromptError::UnsupportedLayout)?;
    let timeline = movie.timeline().ok_or(PromptError::UnsupportedLayout)?;
    let use_counts =
        tally_character_uses(&sprites, &timeline).ok_or(PromptError::UnsupportedLayout)?;

    let mut entries = Vec::new();
    for sprite in &sprites {
        if let Some(icon_id) = sprite_to_icon.remove(&sprite.id)
            && let Some(layers) = extract_static_layers(sprite)
        {
            entries.push(IconSprite { icon_id, layers });
        }
    }

    let multi_layer_count = entries.iter().filter(|e| e.layers.len() >= 2).count();
    if multi_layer_count < MIN_RECOGNIZED_ICONS {
        return Err(PromptError::NotPromptSheet);
    }

    let def_counts = movie.shape_counts();
    entries.retain(|entry| {
        entry.layers.iter().all(|shape_id| {
            use_counts.get(shape_id).copied() == Some(1)
                && def_counts.get(shape_id).copied() == Some(1)
        })
    });

    Ok(ParsedIconSheet { movie, entries })
}

/// Checks whether `movie` structurally matches the title's button-icon movie.
#[cfg(any(windows, test))]
pub(crate) fn is_icon_movie(movie: &[u8]) -> bool {
    parse_icon_sheet(movie).is_ok()
}

/// Collects every shape character ID belonging to a safely rewritable icon in `movie`.
#[cfg(any(windows, test))]
pub(crate) fn icon_shape_ids(movie: &[u8]) -> Option<HashSet<u16>> {
    let sheet = parse_icon_sheet(movie).ok()?;
    let mut ids = HashSet::new();
    for entry in sheet.entries {
        ids.extend(entry.layers);
    }
    Some(ids)
}

/// Synthesizes PC key-cap `DefineShape3` replacement bodies for `ctx` using the
/// currently configured context binding tables.
#[cfg(any(windows, test))]
pub(crate) fn key_cap_shapes_for_context(
    movie: &[u8],
    ctx: PromptContext,
    lookup_glyph: &dyn Fn(char) -> Option<GlyphOutline>,
) -> Result<Vec<gfx::ShapeBody>, PromptError> {
    let snapshot = {
        let locked = ACTIVE_KEY_BINDINGS
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        locked.as_ref().map(|all| all[ctx.index()].clone())
    };
    synthesize_keycap_bodies(movie, snapshot.as_deref(), lookup_glyph)
}

#[cfg(any(windows, test))]
fn synthesize_keycap_bodies(
    raw_movie: &[u8],
    bindings: Option<&[(PadControl, Vec<u8>)]>,
    lookup_glyph: &dyn Fn(char) -> Option<GlyphOutline>,
) -> Result<Vec<gfx::ShapeBody>, PromptError> {
    let sheet = parse_icon_sheet(raw_movie)?;

    // Resolve captions up front and query each unique glyph at most once.
    let mut resolved_entries: Vec<(&IconSprite, CaptionList)> = Vec::new();
    let mut queried_chars: HashSet<char> = HashSet::new();
    let mut glyph_cache: HashMap<char, GlyphOutline> = HashMap::new();

    for entry in &sheet.entries {
        let Some(ctrls) = lookup_controls(entry.icon_id) else {
            continue;
        };
        let Some(captions) = resolve_prompt_captions(bindings, ctrls) else {
            continue;
        };
        for &cap_str in &captions {
            for ch in cap_str.chars() {
                if queried_chars.insert(ch)
                    && let Some(g) = lookup_glyph(ch)
                {
                    glyph_cache.insert(ch, g);
                }
            }
        }
        resolved_entries.push((entry, captions));
    }

    let cap_contour = [build_keycap_frame()];
    let mut replacements: Vec<gfx::ShapeBody> = Vec::new();

    for (entry, captions) in resolved_entries {
        if entry.layers.len() < 2 {
            continue;
        }
        let back_id = entry.layers[0];
        let label_id = entry.layers[1];
        let extra_ids = &entry.layers[2..];

        let Some(label_contours) = typeset_keycap_label(&captions, &glyph_cache) else {
            continue;
        };
        let Some(label_shape) = gfx::shape(label_id, RGBA_BLACK, &label_contours) else {
            continue;
        };
        // Fill style 0 matches the title's own vector shapes and avoids black first-frame fills.
        let back_shape =
            gfx::shape(back_id, RGBA_WHITE, &cap_contour).ok_or(PromptError::UnsupportedLayout)?;
        replacements.push(back_shape);
        replacements.push(label_shape);
        for &unused_id in extra_ids {
            let cleared =
                gfx::shape(unused_id, RGBA_BLACK, &[]).ok_or(PromptError::UnsupportedLayout)?;
            replacements.push(cleared);
        }
    }

    if replacements.is_empty() {
        return Err(PromptError::NoShapesGenerated);
    }
    Ok(replacements)
}

/// Rewrites `movie` with PC key caps for `ctx` and returns the complete patched `GFX` buffer.
#[cfg(any(windows, test))]
pub(crate) fn key_caps_for_context(
    movie: &[u8],
    ctx: PromptContext,
    lookup_glyph: &dyn Fn(char) -> Option<GlyphOutline>,
) -> Result<Vec<u8>, PromptError> {
    let updates = key_cap_shapes_for_context(movie, ctx, lookup_glyph)?;
    let sheet = parse_icon_sheet(movie)?;
    sheet
        .movie
        .replace_shapes(&updates)
        .ok_or(PromptError::UnsupportedLayout)
}

pub(super) type GlyphLookup<'a> = &'a dyn Fn(char) -> Option<GlyphOutline>;

/// Rewrites `movie` with on-foot PC key caps and returns the complete patched `GFX` buffer.
#[cfg(any(windows, test))]
pub(crate) fn key_caps(raw: &[u8], glyph_fn: GlyphLookup<'_>) -> Result<Vec<u8>, PromptError> {
    key_caps_for_context(raw, PromptContext::OnFoot, glyph_fn)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::ICON_CATALOG;

    pub(crate) const SWF_END: u16 = 0;
    pub(crate) const SWF_SHOW_FRAME: u16 = 1;
    pub(crate) const SWF_PLACE_OBJECT2: u16 = 26;
    pub(crate) const SWF_DEFINE_SHAPE3: u16 = 32;
    pub(crate) const SWF_DEFINE_SPRITE: u16 = 39;
    pub(crate) const SWF_PLACE_OBJECT3: u16 = 70;
    pub(crate) const SWF_SYMBOL_CLASS: u16 = 76;

    pub(crate) const SPRITE_ID_BASE: u16 = 60_000;

    pub(crate) type SpriteRecord = (u16, Vec<Vec<u8>>);

    pub(crate) fn long_swf_tag(tag_id: u16, payload: &[u8]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(6 + payload.len());
        raw.extend_from_slice(&((tag_id << 6) | 0x3f).to_le_bytes());
        raw.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        raw.extend_from_slice(payload);
        raw
    }

    pub(crate) fn place_layer(depth: u16, char_id: u16) -> Vec<u8> {
        let mut body = Vec::with_capacity(5);
        body.push(0b0000_0110); // HasCharacter | HasMatrix
        body.extend_from_slice(&depth.to_le_bytes());
        body.extend_from_slice(&char_id.to_le_bytes());
        long_swf_tag(SWF_PLACE_OBJECT2, &body)
    }

    pub(crate) fn place_mask_layer(depth: u16, char_id: u16) -> Vec<u8> {
        let mut body = Vec::with_capacity(5);
        body.push(0x46); // HasClipDepth | HasCharacter | HasMatrix
        body.extend_from_slice(&depth.to_le_bytes());
        body.extend_from_slice(&char_id.to_le_bytes());
        long_swf_tag(SWF_PLACE_OBJECT2, &body)
    }

    pub(crate) fn stub_shape_payload(id: u16) -> Vec<u8> {
        let [lo, hi] = id.to_le_bytes();
        vec![lo, hi, 0xab, 0xcd]
    }

    pub(crate) fn build_gfx_container(
        shape_ids: &[u16],
        sprite_list: &[SpriteRecord],
        exports: &[(u16, String)],
    ) -> Vec<u8> {
        // 8-byte GFX header + 1-byte zero RECT + 2-byte rate + 2-byte frame count = 13 bytes.
        let mut out = vec![
            b'G', b'F', b'X', 0x0b, 0, 0, 0, 0, 0x00, 0x00, 0x1e, 0x01, 0x00,
        ];
        for &sid in shape_ids {
            out.extend_from_slice(&long_swf_tag(SWF_DEFINE_SHAPE3, &stub_shape_payload(sid)));
        }
        for (sprite_id, tags) in sprite_list {
            let mut sp_body = Vec::new();
            sp_body.extend_from_slice(&sprite_id.to_le_bytes());
            sp_body.extend_from_slice(&0u16.to_le_bytes());
            for t in tags {
                sp_body.extend_from_slice(t);
            }
            sp_body.extend_from_slice(&long_swf_tag(SWF_END, &[]));
            out.extend_from_slice(&long_swf_tag(SWF_DEFINE_SPRITE, &sp_body));
        }
        let mut sym_body = Vec::new();
        sym_body.extend_from_slice(&u16::try_from(exports.len()).unwrap().to_le_bytes());
        for (char_id, name) in exports {
            sym_body.extend_from_slice(&char_id.to_le_bytes());
            sym_body.extend_from_slice(name.as_bytes());
            sym_body.push(0);
        }
        out.extend_from_slice(&long_swf_tag(SWF_SYMBOL_CLASS, &sym_body));
        out.extend_from_slice(&long_swf_tag(SWF_END, &[]));

        let total = u32::try_from(out.len()).unwrap().to_le_bytes();
        out[4..8].copy_from_slice(&total);
        out
    }

    /// Standard 3-layer icon definition per catalog entry: `[100*id, 100*id+1, 100*id+2]`.
    pub(crate) fn catalog_three_layer_specs() -> Vec<(u32, Vec<u16>)> {
        ICON_CATALOG
            .iter()
            .map(|&(id, _)| {
                let base = u16::try_from(id).unwrap() * 100;
                (id, vec![base, base + 1, base + 2])
            })
            .collect()
    }

    pub(crate) struct SheetBuilder {
        pub(crate) shape_ids: Vec<u16>,
        pub(crate) sprite_list: Vec<SpriteRecord>,
        pub(crate) exports: Vec<(u16, String)>,
    }

    impl SheetBuilder {
        pub(crate) fn from_specs(specs: &[(u32, Vec<u16>)]) -> Self {
            let mut shape_ids: Vec<u16> = specs
                .iter()
                .flat_map(|(_, layers)| layers.iter().copied())
                .collect();
            shape_ids.sort_unstable();
            shape_ids.dedup();

            let mut sprite_list = Vec::with_capacity(specs.len());
            let mut exports = Vec::with_capacity(specs.len());
            for (idx, (icon_id, layers)) in specs.iter().enumerate() {
                let sprite_id = SPRITE_ID_BASE + u16::try_from(idx).unwrap();
                let tags = layers
                    .iter()
                    .enumerate()
                    .map(|(depth_idx, &shape_id)| place_layer((depth_idx + 1) as u16, shape_id))
                    .collect();
                sprite_list.push((sprite_id, tags));
                exports.push((sprite_id, format!("icon_{icon_id}")));
            }
            Self {
                shape_ids,
                sprite_list,
                exports,
            }
        }

        pub(crate) fn finish(&self) -> Vec<u8> {
            build_gfx_container(&self.shape_ids, &self.sprite_list, &self.exports)
        }
    }

    pub(crate) fn build_icon_sheet(specs: &[(u32, Vec<u16>)]) -> Vec<u8> {
        SheetBuilder::from_specs(specs).finish()
    }
}

#[cfg(test)]
mod unit_tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use pegasus_core::pad::{
        PadControl as P, VK_BACK, VK_MOUSE_DOWN, VK_MOUSE_LEFT, VK_MOUSE_RIGHT, VK_MOUSE_UP,
        VK_RETURN, VK_TAB, fallback_key,
    };
    use pegasus_formats::gfx::{Contour, Edge, Point, ShapeBody};

    use super::test_support::{
        SWF_DEFINE_SHAPE3, SWF_PLACE_OBJECT3, SWF_SHOW_FRAME, SheetBuilder, build_icon_sheet,
        catalog_three_layer_specs, long_swf_tag, place_layer, place_mask_layer, stub_shape_payload,
    };
    use super::{
        GlyphOutline, ICON_CATALOG, PromptContext, PromptError, key_caps, lookup_controls,
        parse_trailing_icon_id, resolve_prompt_captions, resolve_vk_label,
        synthesize_keycap_bodies, typeset_keycap_label,
    };

    const WHITE_FILL_HDR: [u8; 8] = [1, 0, 0xff, 0xff, 0xff, 0xff, 0, 0x10];
    const BLACK_FILL_HDR: [u8; 8] = [1, 0, 0x00, 0x00, 0x00, 0xff, 0, 0x10];

    fn rect_glyph(width: f64, advance_em: f64) -> GlyphOutline {
        let origin = [0.0, 0.0];
        let path = Contour {
            start: origin,
            edges: vec![
                Edge::Line([0.0, 0.5]),
                Edge::Line([width, 0.5]),
                Edge::Line([width, 0.0]),
                Edge::Line(origin),
            ],
        };
        GlyphOutline {
            contours: vec![path],
            advance_em,
        }
    }

    fn unit_square_glyph(_: char) -> Option<GlyphOutline> {
        Some(rect_glyph(0.5, 0.6))
    }

    fn unit_square_map(chars: &str) -> HashMap<char, GlyphOutline> {
        chars
            .chars()
            .filter_map(|c| Some((c, unit_square_glyph(c)?)))
            .collect()
    }

    fn prepend_raw_tag(movie: &[u8], tag: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(movie.len() + tag.len());
        out.extend_from_slice(&movie[..13]);
        out.extend_from_slice(tag);
        out.extend_from_slice(&movie[13..]);
        let len = u32::try_from(out.len()).unwrap().to_le_bytes();
        out[4..8].copy_from_slice(&len);
        out
    }

    fn scan_long_tags(movie: &[u8]) -> Vec<(u16, &[u8])> {
        let mut tags = Vec::new();
        let mut off = 13usize;
        while off < movie.len() {
            let code = u16::from_le_bytes([movie[off], movie[off + 1]]) >> 6;
            let len = usize::try_from(u32::from_le_bytes(
                movie[off + 2..off + 6].try_into().unwrap(),
            ))
            .unwrap();
            let start = off + 6;
            let end = start + len;
            tags.push((code, &movie[start..end]));
            off = end;
        }
        tags
    }

    fn extract_shape_payloads(movie: &[u8]) -> Vec<(u16, &[u8])> {
        let mut out = Vec::new();
        for (tag_code, payload) in scan_long_tags(movie) {
            if tag_code == SWF_DEFINE_SHAPE3 {
                let char_id = u16::from_le_bytes([payload[0], payload[1]]);
                out.push((char_id, payload));
            }
        }
        out
    }

    fn assert_rewritten_set(movie: &[u8], should_change: impl Fn(u16) -> bool) {
        for (id, body) in extract_shape_payloads(movie) {
            let modified = body != stub_shape_payload(id).as_slice();
            assert_eq!(modified, should_change(id), "shape id {id}");
        }
    }

    #[test]
    fn fallback_right_stick_labels_match_default_keyboard_pad() {
        let active = resolve_prompt_captions(None, &[P::RightStickUp, P::RightStickLeft]);
        assert_eq!(active, Some(vec!["I", "J"]));
        assert_eq!(
            resolve_prompt_captions(None, &[P::RightStick]),
            Some(vec!["H"])
        );
    }

    #[test]
    fn key_caps_rewrites_every_known_icon_and_preserves_unknown_and_metadata_tags() {
        let mut specs = catalog_three_layer_specs();
        specs.push((3, vec![1, 2])); // unrecognized icon id stays untouched
        let original = build_icon_sheet(&specs);

        let patched = key_caps(&original, &unit_square_glyph).unwrap();
        let shapes = extract_shape_payloads(&patched);
        assert_eq!(shapes.len(), ICON_CATALOG.len() * 3 + 2);

        for (id, payload) in shapes {
            let mut expected_empty = id.to_le_bytes().to_vec();
            expected_empty.extend_from_slice(&[0x08, 0x00, 1, 0, 0, 0, 0, 0xff, 0, 0x10, 0x00]);
            if id < 100 {
                assert_eq!(payload, stub_shape_payload(id).as_slice(), "id {id}");
            } else {
                let slot = id % 100;
                if slot == 0 {
                    assert_eq!(&payload[9..17], WHITE_FILL_HDR, "back cap {id}");
                } else if slot == 1 {
                    assert_eq!(&payload[9..17], BLACK_FILL_HDR, "label {id}");
                } else {
                    assert_eq!(payload, expected_empty.as_slice(), "cleared {id}");
                }
            }
        }

        let expected_len = u32::try_from(patched.len()).unwrap().to_le_bytes();
        assert_eq!(&patched[4..8], &expected_len);

        let non_shapes = |buf: &[u8]| -> Vec<(u16, Vec<u8>)> {
            scan_long_tags(buf)
                .into_iter()
                .filter(|&(c, _)| c != SWF_DEFINE_SHAPE3)
                .map(|(c, b)| (c, b.to_vec()))
                .collect()
        };
        assert_eq!(non_shapes(&patched), non_shapes(&original));
    }

    #[test]
    fn structural_validation_rejects_non_icon_sheets_and_unsupported_tags() {
        let mut too_few = catalog_three_layer_specs();
        too_few.retain(|&(id, _)| id >= 21);
        too_few.truncate(19);
        too_few.push((3, vec![1, 2]));
        assert_eq!(
            key_caps(&build_icon_sheet(&too_few), &unit_square_glyph),
            Err(PromptError::NotPromptSheet)
        );
        assert_eq!(
            key_caps(b"GFX", &unit_square_glyph),
            Err(PromptError::NotPromptSheet)
        );

        let single_layer: Vec<(u32, Vec<u16>)> = catalog_three_layer_specs()
            .into_iter()
            .map(|(id, layers)| (id, vec![layers[0]]))
            .collect();
        assert_eq!(
            key_caps(&build_icon_sheet(&single_layer), &unit_square_glyph),
            Err(PromptError::NotPromptSheet)
        );

        let mut no_y = catalog_three_layer_specs();
        no_y.retain(|&(id, _)| id != 33);
        assert_eq!(
            key_caps(&build_icon_sheet(&no_y), &unit_square_glyph),
            Err(PromptError::NotPromptSheet)
        );

        let btn_tag = long_swf_tag(34, &[1, 0, 0, 0, 0, 0]);
        let with_btn = prepend_raw_tag(&build_icon_sheet(&catalog_three_layer_specs()), &btn_tag);
        assert_eq!(
            key_caps(&with_btn, &unit_square_glyph),
            Err(PromptError::UnsupportedLayout)
        );

        let mut with_po3 = SheetBuilder::from_specs(&catalog_three_layer_specs());
        with_po3
            .sprite_list
            .push((100, vec![long_swf_tag(SWF_PLACE_OBJECT3, &[0, 0, 1, 0])]));
        assert_eq!(
            key_caps(&with_po3.finish(), &unit_square_glyph),
            Err(PromptError::UnsupportedLayout)
        );

        assert_eq!(
            key_caps(&build_icon_sheet(&catalog_three_layer_specs()), &|_| None),
            Err(PromptError::NoShapesGenerated)
        );
    }

    #[test]
    fn symbol_and_sprite_indexing_scales_linearly_on_large_movies() {
        let mut builder = SheetBuilder::from_specs(&catalog_three_layer_specs());
        for extra_id in 1..=59_999u16 {
            builder.exports.push((extra_id, "extra_4".to_owned()));
            builder.sprite_list.push((extra_id, Vec::new()));
        }
        let huge_movie = builder.finish();
        let start_time = Instant::now();
        let result = key_caps(&huge_movie, &unit_square_glyph);
        assert!(result.is_ok());
        assert!(start_time.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn shared_missing_duplicate_masked_or_animated_icons_stay_untouched() {
        let mut shared = SheetBuilder::from_specs(&catalog_three_layer_specs());
        shared.sprite_list.push((100, vec![place_layer(1, 400)]));
        assert_rewritten_set(
            &key_caps(&shared.finish(), &unit_square_glyph).unwrap(),
            |id| id / 100 != 4,
        );

        let mut missing_def = SheetBuilder::from_specs(&catalog_three_layer_specs());
        missing_def.shape_ids.retain(|&id| id != 401);
        assert_rewritten_set(
            &key_caps(&missing_def.finish(), &unit_square_glyph).unwrap(),
            |id| id / 100 != 4,
        );

        let mut dup_def = SheetBuilder::from_specs(&catalog_three_layer_specs());
        dup_def.shape_ids.push(400);
        assert_rewritten_set(
            &key_caps(&dup_def.finish(), &unit_square_glyph).unwrap(),
            |id| id / 100 != 4,
        );

        let mut masked = SheetBuilder::from_specs(&catalog_three_layer_specs());
        masked.sprite_list[0].1[2] = place_mask_layer(3, 402);
        assert_rewritten_set(
            &key_caps(&masked.finish(), &unit_square_glyph).unwrap(),
            |id| id / 100 != 4,
        );

        let mut animated = SheetBuilder::from_specs(&catalog_three_layer_specs());
        animated.sprite_list[0]
            .1
            .insert(2, long_swf_tag(SWF_SHOW_FRAME, &[]));
        assert_rewritten_set(
            &key_caps(&animated.finish(), &unit_square_glyph).unwrap(),
            |id| id / 100 != 4,
        );

        let mut duplicate_export = catalog_three_layer_specs();
        duplicate_export.push((30, vec![1, 2]));
        assert_rewritten_set(
            &key_caps(&build_icon_sheet(&duplicate_export), &unit_square_glyph).unwrap(),
            |id| id >= 100,
        );
    }

    #[test]
    fn layer_roles_follow_depth_order_regardless_of_tag_order() {
        let specs = catalog_three_layer_specs();
        let mut builder = SheetBuilder::from_specs(&specs);
        for ((_, tags), (_, layers)) in builder.sprite_list.iter_mut().zip(&specs) {
            *tags = [3u16, 2, 1]
                .into_iter()
                .zip(layers)
                .map(|(depth, &shape_id)| place_layer(depth, shape_id))
                .collect();
        }
        let patched = key_caps(&builder.finish(), &unit_square_glyph).unwrap();
        for (id, body) in extract_shape_payloads(&patched) {
            let slot = id % 100;
            if slot == 2 {
                assert_eq!(&body[9..17], WHITE_FILL_HDR, "deepest {id}");
            } else if slot == 1 {
                assert_eq!(&body[9..17], BLACK_FILL_HDR, "middle label {id}");
            } else {
                assert_eq!(body.len(), 13, "cleared front {id}");
            }
        }
    }

    /// Verifies that glyph queries are deduplicated and partial glyph sets degrade cleanly.
    #[test]
    fn glyph_caching_and_partial_glyph_availability_behave_cleanly() {
        let skip_arrows = |ch: char| {
            if ('\u{2190}'..='\u{2193}').contains(&ch) {
                None
            } else {
                unit_square_glyph(ch)
            }
        };
        let partial = key_caps(
            &build_icon_sheet(&catalog_three_layer_specs()),
            &skip_arrows,
        )
        .unwrap();
        assert_rewritten_set(&partial, |id| !(4..=11).contains(&(id / 100)));

        let single_char =
            |wanted: char| move |ch: char| (ch == wanted).then(|| unit_square_glyph(ch)).flatten();
        let enter_only = key_caps(
            &build_icon_sheet(&catalog_three_layer_specs()),
            &single_char('\u{21b5}'),
        )
        .unwrap();
        let back_only = key_caps(
            &build_icon_sheet(&catalog_three_layer_specs()),
            &single_char('\u{232b}'),
        )
        .unwrap();
        assert_rewritten_set(&enter_only, |id| id / 100 == 30);
        assert_rewritten_set(&back_only, |id| id / 100 == 31);
        assert_eq!(resolve_vk_label(VK_RETURN), Some("\u{21b5}"));
        assert_eq!(resolve_vk_label(VK_BACK), Some("\u{232b}"));
        assert_eq!(lookup_controls(30), Some(&[P::A][..]));
        assert_eq!(lookup_controls(31), Some(&[P::B][..]));

        let calls = Cell::new(0usize);
        let spy = |ch: char| {
            calls.set(calls.get() + 1);
            unit_square_glyph(ch)
        };
        key_caps(&build_icon_sheet(&catalog_three_layer_specs()), &spy).unwrap();
        assert_eq!(calls.get(), 27);
    }

    #[test]
    fn vk_labels_and_bound_tables_cover_all_38_icons_mouse_axes_and_punctuation() {
        assert_eq!(ICON_CATALOG.len(), 38);
        for &(_, ctrls) in ICON_CATALOG {
            for &ctrl in ctrls {
                assert!(resolve_vk_label(fallback_key(ctrl)).is_some(), "{ctrl:?}");
            }
        }
        for (vk, expected) in [
            (0x1b, Some("Esc")),
            (b'Q', Some("Q")),
            (0x14, Some("Caps")),
            (0x21, Some("PgUp")),
            (0x2e, Some("Del")),
            (0x70, Some("F1")),
            (0x7b, Some("F12")),
            (0xff, None),
        ] {
            assert_eq!(resolve_vk_label(vk), expected, "vk {vk:#x}");
        }
        for vk in [
            0x60, 0x69, 0x6a, 0x6b, 0x6d, 0x6e, 0x6f, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0,
            0xdb, 0xdc, 0xdd, 0xde,
        ] {
            assert!(resolve_vk_label(vk).is_some(), "missing label for {vk:#x}");
        }

        let sample = vec![
            (P::A, vec![0x0e, 0x10, 0x0d]),
            (P::RightTrigger, vec![0x01]),
            (P::X, vec![0x20]),
            (P::Y, vec![b'5']),
            (P::B, vec![]),
            (P::RightStickUp, vec![VK_MOUSE_UP]),
            (P::RightStickDown, vec![VK_MOUSE_DOWN]),
            (P::RightStickLeft, vec![VK_MOUSE_LEFT]),
            (P::RightStickRight, vec![VK_MOUSE_RIGHT]),
        ];
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::A]),
            Some(vec!["Shift"])
        );
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::RightTrigger]),
            Some(vec!["LMB"])
        );
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::X, P::Y]),
            Some(vec!["Space", "5"])
        );
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::B]),
            Some(vec!["-"])
        );
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::RightStickUp]),
            Some(vec!["M\u{2191}"])
        );
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::RightStickUp, P::RightStickDown]),
            Some(vec!["M\u{2191}\u{2193}"])
        );
        assert_eq!(
            resolve_prompt_captions(Some(&sample), &[P::RightStickLeft, P::RightStickRight]),
            Some(vec!["M\u{2190}\u{2192}"])
        );
        assert_eq!(
            resolve_prompt_captions(
                Some(&sample),
                &[
                    P::RightStickUp,
                    P::RightStickLeft,
                    P::RightStickDown,
                    P::RightStickRight,
                ]
            ),
            Some(vec!["Mouse"])
        );
        assert_eq!(
            resolve_prompt_captions(None, &[P::A]),
            Some(vec!["\u{21b5}"])
        );

        let full_pc: Vec<(P, Vec<u8>)> = P::ALL
            .iter()
            .map(|&ctrl| {
                let vk = match ctrl {
                    P::RightStickUp => VK_MOUSE_UP,
                    P::RightStickDown => VK_MOUSE_DOWN,
                    P::RightStickLeft => VK_MOUSE_LEFT,
                    P::RightStickRight => VK_MOUSE_RIGHT,
                    other => fallback_key(other),
                };
                (ctrl, vec![vk])
            })
            .collect();
        for &(icon_id, ctrls) in ICON_CATALOG {
            let caps = resolve_prompt_captions(Some(&full_pc), ctrls)
                .unwrap_or_else(|| panic!("icon {icon_id} failed"));
            assert!(!caps.is_empty() && caps.iter().all(|s| !s.is_empty()));
        }
    }

    #[test]
    fn pc_native_profile_maps_expected_primary_keys() {
        let profile = vec![
            (P::Menu, vec![0x1b, b'P']),
            (P::View, vec![b'M']),
            (P::A, vec![VK_RETURN, 0x10]),
            (P::B, vec![VK_BACK, b'R']),
            (P::X, vec![0x20]),
            (P::Y, vec![b'F']),
            (P::Up, vec![0x26]),
            (P::Down, vec![0x28]),
            (P::Left, vec![0x25]),
            (P::Right, vec![b'E', 0x27]),
            (P::LeftShoulder, vec![0x09, 0x05]),
            (P::RightShoulder, vec![b'Q', 0x06]),
            (P::LeftStick, vec![0x11]),
            (P::RightStick, vec![b'C']),
            (P::LeftTrigger, vec![0x02, b'Z']),
            (P::RightTrigger, vec![0x01, b'X']),
            (P::LeftStickUp, vec![b'W']),
            (P::LeftStickDown, vec![b'S']),
            (P::LeftStickLeft, vec![b'A']),
            (P::LeftStickRight, vec![b'D']),
            (P::RightStickUp, vec![VK_MOUSE_UP]),
            (P::RightStickDown, vec![VK_MOUSE_DOWN]),
            (P::RightStickLeft, vec![VK_MOUSE_LEFT]),
            (P::RightStickRight, vec![VK_MOUSE_RIGHT]),
        ];
        for (ctrl, expected) in [
            (P::View, "M"),
            (P::Menu, "Esc"),
            (P::A, "\u{21b5}"),
            (P::B, "\u{232b}"),
            (P::X, "Space"),
            (P::Y, "F"),
            (P::LeftShoulder, "Tab"),
            (P::RightShoulder, "Q"),
            (P::LeftStick, "Ctrl"),
            (P::RightStick, "C"),
            (P::LeftTrigger, "RMB"),
            (P::RightTrigger, "LMB"),
        ] {
            assert_eq!(
                resolve_prompt_captions(Some(&profile), &[ctrl]),
                Some(vec![expected])
            );
        }
        for &(icon_id, ctrls) in ICON_CATALOG {
            let caps = resolve_prompt_captions(Some(&profile), ctrls)
                .unwrap_or_else(|| panic!("icon {icon_id} missing PC Native caption"));
            assert!(!caps.is_empty() && caps.iter().all(|s| !s.is_empty()));
        }
    }

    #[test]
    fn keycap_typesetter_centers_single_double_and_quad_labels_accurately() {
        let pt = |x, y| Point { x, y };
        let seg = |x, y| Edge::Line(pt(x, y));

        let single = typeset_keycap_label(&["A"], &unit_square_map("A")).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].start, pt(320, 960));
        assert_eq!(
            single[0].edges,
            [seg(320, 320), seg(960, 320), seg(960, 960), seg(320, 960)]
        );

        let quad = typeset_keycap_label(&["A", "B", "C", "D"], &unit_square_map("ABCD")).unwrap();
        let origins: Vec<(i32, i32)> = quad.iter().map(|c| (c.start.x, c.start.y)).collect();
        assert_eq!(origins, [(363, 502), (665, 502), (363, 1030), (665, 1030)]);
        assert_eq!(
            quad[0].edges,
            [seg(363, 250), seg(615, 250), seg(615, 502), seg(363, 502)]
        );

        let two =
            typeset_keycap_label(&["Esc", "\u{21b5}"], &unit_square_map("Esc\u{21b5}")).unwrap();
        assert_eq!(two.len(), 4);
        assert!(two.iter().all(|c| c.start.y == two[0].start.y));

        assert!(typeset_keycap_label(&["A", "B"], &unit_square_map("A")).is_none());
        assert!(typeset_keycap_label(&[], &unit_square_map("A")).is_none());
    }

    #[test]
    fn trailing_icon_id_parser_handles_valid_and_malformed_symbol_names() {
        assert_eq!(parse_trailing_icon_id(b"icon_12"), Some(12));
        assert_eq!(parse_trailing_icon_id(b"a_b_7"), Some(7));
        assert_eq!(parse_trailing_icon_id(b"7"), None);
        assert_eq!(parse_trailing_icon_id(b"icon_"), None);
        assert_eq!(parse_trailing_icon_id(b"icon_1a"), None);
        assert_eq!(parse_trailing_icon_id(b""), None);
        assert_eq!(parse_trailing_icon_id(b"icon_99999999999"), None);
    }

    #[test]
    fn context_tables_produce_distinct_solid_shapes_for_on_foot_menu_and_wheel() {
        let movie = build_icon_sheet(&catalog_three_layer_specs());
        let mut tables: [Vec<(P, Vec<u8>)>; PromptContext::COUNT] = std::array::from_fn(|_| {
            vec![
                (P::LeftShoulder, vec![VK_TAB]),
                (P::RightShoulder, vec![b'Q']),
                (P::A, vec![0x10]),
                (P::B, vec![b'R']),
            ]
        });
        tables[PromptContext::Menu.index()] = vec![
            (P::LeftShoulder, vec![b'Q']),
            (P::RightShoulder, vec![b'E']),
            (P::A, vec![VK_RETURN]),
            (P::B, vec![0x1b]),
        ];
        tables[PromptContext::Wheel.index()] = vec![
            (P::LeftShoulder, vec![VK_TAB]),
            (P::RightShoulder, vec![b'R']),
            (P::Left, vec![b'Q']),
            (P::Right, vec![b'E']),
            (P::A, vec![0x01]),
        ];

        let varied_glyph = |ch: char| {
            let w = 0.25 + f64::from(u32::from(ch) % 17) * 0.03;
            Some(rect_glyph(w, w + 0.05))
        };

        let foot = synthesize_keycap_bodies(
            &movie,
            Some(&tables[PromptContext::OnFoot.index()]),
            &varied_glyph,
        )
        .unwrap();
        let menu = synthesize_keycap_bodies(
            &movie,
            Some(&tables[PromptContext::Menu.index()]),
            &varied_glyph,
        )
        .unwrap();
        let wheel = synthesize_keycap_bodies(
            &movie,
            Some(&tables[PromptContext::Wheel.index()]),
            &varied_glyph,
        )
        .unwrap();

        let pick =
            |list: &[ShapeBody], id: u16| list.iter().find(|b| b.id() == id).unwrap().clone();
        let rb_foot = pick(&foot, 3601);
        let rb_menu = pick(&menu, 3601);
        let rb_wheel = pick(&wheel, 3601);
        assert_ne!(rb_foot, rb_menu);
        assert_ne!(rb_foot, rb_wheel);
        assert_ne!(rb_menu, rb_wheel);
        assert!(rb_wheel.solid_parts().is_some());
    }
}
