//! Interactive `F1` Settings Menu controller (mouse, keyboard, and gamepad).
//!
//! Renders through `pegasus_gpu::overlay::show_menu` using the Obsidian & Gold Glass
//! modal layout (`Display`, `Overlay`, `Graphics`, `Advanced` category tabs) with real
//! floating dropdown popups, single-click boolean toggles, scrollbar dragging, and
//! live `settings.ini` persistence.
//!
//! While open (and until buttons/keys release after closing), all title input is
//! swallowed and the Windows mouse cursor is unlocked and visible.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use pegasus_game::settings::{Choice, Kind, Page, Setting, Target, When};
use pegasus_gpu::overlay::{
    self, BadgeKind, ControlKind, DropdownPopupView, MenuHit, MenuRowView, MenuView, compute_layout,
};
use pegasus_gpu::overlay::menu_ui::{MAX_DROPDOWN_VISIBLE, VISIBLE_ROWS};

use super::{Pick, QUEUED, State, file, save, state};

/// Keyboard and gamepad action bits forwarded from `gameinput`.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

const TABS: [Page; 4] = Page::ALL;

/// Lock-free open flag checked on Win32 window messages.
static MENU_OPEN: AtomicBool = AtomicBool::new(false);
/// Lock-free hover hint for switching between `IDC_ARROW` and `IDC_HAND`.
static CURSOR_HAND: AtomicBool = AtomicBool::new(false);

/// Returns `true` while the `F1` Settings Menu is open.
pub fn is_open() -> bool {
    MENU_OPEN.load(Ordering::Acquire)
}

/// Returns `true` when the mouse cursor is hovering a clickable menu element.
pub fn cursor_is_hand() -> bool {
    CURSOR_HAND.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OpenDropdown {
    /// Index into `State::opts`.
    opt_idx: usize,
    /// Visible slot (`0..VISIBLE_ROWS`) that anchors the floating popup.
    row_slot: usize,
    /// Highlighted item index inside `[0..=choices.len()]` (`0` = Default).
    highlighted: usize,
    /// First visible item index when the list exceeds `MAX_DROPDOWN_VISIBLE`.
    scroll_offset: usize,
}

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    tab: usize,
    cursor: [usize; 4],
    top: [usize; 4],
    hovered_tab: Option<usize>,
    hovered_slot: Option<usize>,
    close_hovered: bool,
    reset_hovered: bool,
    footer_close_hovered: bool,
    dragging_scrollbar: bool,
    dropdown: Option<OpenDropdown>,
    held: u32,
    repeat: Option<(u32, Instant)>,
    swallow: bool,
    note: Option<String>,
}

fn on_tab(s: &State, tab: usize) -> Vec<usize> {
    let page = TABS[tab.min(TABS.len() - 1)];
    (0..s.opts.len())
        .filter(|&i| s.opts[i].def.page == page)
        .collect()
}

fn index_of(pick: Pick) -> usize {
    pick.map_or(0, |i| i + 1)
}

fn pick_of(index: usize) -> Pick {
    index.checked_sub(1)
}

/// Returns `true` for simple binary on/off switch settings rendered as a single-click toggle pill.
fn is_toggle_setting(def: &Setting) -> bool {
    let is_switch_choices = def.choices.len() == 2
        && def.choices[0].text == "off"
        && def.choices[1].text == "on";
    if !is_switch_choices {
        return false;
    }
    matches!(
        def.target,
        Target::PerfOverlay | Target::Field { kind: Kind::Bool, .. }
    )
}

fn toggle_is_on(opt: &super::Opt) -> bool {
    match opt.def.target {
        Target::PerfOverlay => pegasus_gpu::overlay::perf::is_shown(),
        _ => match opt.wanted {
            Some(i) => opt.def.choices[i].value != 0.0,
            None => opt.title.is_some_and(|v| v != 0.0),
        },
    }
}

fn selected_dropdown_index(opt: &super::Opt) -> usize {
    match opt.def.target {
        Target::PerfOverlay => usize::from(pegasus_gpu::overlay::perf::is_shown()) + 1,
        Target::OverlayStyle => pegasus_gpu::overlay::perf::style() as usize + 1,
        _ => index_of(opt.wanted),
    }
}

fn dropdown_items(opt: &super::Opt) -> Vec<String> {
    let mut items = Vec::with_capacity(opt.def.choices.len() + 1);
    items.push(opt.display_text(None));
    for i in 0..opt.def.choices.len() {
        items.push(opt.display_text(Some(i)));
    }
    items
}

fn open_menu(s: &mut State) {
    s.menu.open = true;
    s.menu.swallow = false;
    s.menu.dragging_scrollbar = false;
    MENU_OPEN.store(true, Ordering::Release);
    show(s);
    crate::modules::gameinput::mouse::notify_menu_state_changed(true);
}

fn close_menu(s: &mut State) {
    s.menu.open = false;
    s.menu.dropdown = None;
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.hovered_tab = None;
    s.menu.hovered_slot = None;
    s.menu.close_hovered = false;
    s.menu.reset_hovered = false;
    s.menu.footer_close_hovered = false;
    s.menu.dragging_scrollbar = false;
    s.menu.swallow = true;
    CURSOR_HAND.store(false, Ordering::Relaxed);
    MENU_OPEN.store(false, Ordering::Release);
    overlay::hide();
    crate::modules::gameinput::mouse::notify_menu_state_changed(false);
}

/// Optional automated startup open hook for headless/live visual verification (`PEGASUS_START_MENU=1|dropdown`).
pub(super) fn maybe_auto_open(s: &mut State) {
    let Ok(val) = pegasus_core::env::var("PEGASUS_START_MENU") else {
        return;
    };
    let mode = val.trim().to_ascii_lowercase();
    if mode.is_empty() || mode == "0" || mode == "false" || mode == "off" {
        return;
    }
    s.menu.open = true;
    s.menu.tab = 0;
    MENU_OPEN.store(true, Ordering::Release);
    if mode == "dropdown" {
        // Focus Upscaler mode (row 3) and open its floating dropdown with an item highlighted.
        let list = on_tab(s, 0);
        if let Some(pos) = list.iter().position(|&i| s.opts[i].def.key == "upscaler_mode") {
            s.menu.cursor[0] = pos;
            s.menu.top[0] = 0;
            let opt_idx = list[pos];
            s.menu.dropdown = Some(OpenDropdown {
                opt_idx,
                row_slot: pos,
                highlighted: 1,
                scroll_offset: 0,
            });
        }
    }
    show(s);
}

/// Polled keyboard + gamepad input handler from `gameinput`. Returns `true` when title input must be swallowed.
pub fn input(held: u32, anything: bool) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let pressed = held & !s.menu.held;
    s.menu.held = held;
    if pressed & TOGGLE != 0 {
        if s.menu.open {
            close_menu(s);
        } else {
            open_menu(s);
        }
        return true;
    }
    if !s.menu.open {
        if s.menu.swallow && anything {
            return true;
        }
        s.menu.swallow = false;
        return false;
    }
    let now = Instant::now();
    let mut act = pressed;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            s.menu.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    if act != 0 {
        act_on(s, act);
        if s.menu.open {
            show(s);
        }
    }
    true
}

/// Mouse pointer move in logical modal coordinates `(lx, ly)`.
pub fn on_mouse_move(lx: i32, ly: i32) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if !s.menu.open {
        return;
    }
    if apply_mouse_move(s, lx, ly) && s.menu.open {
        show(s);
    }
}

/// Mouse left-button press in logical modal coordinates `(lx, ly)`.
pub fn on_mouse_down(lx: i32, ly: i32) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if !s.menu.open {
        return;
    }
    if apply_mouse_down(s, lx, ly) && s.menu.open {
        show(s);
    }
}

/// Mouse left-button release.
pub fn on_mouse_up() {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    s.menu.dragging_scrollbar = false;
}

/// Mouse right-button press: dismisses an open dropdown cleanly without closing the menu.
pub fn on_right_click() {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if s.menu.open && s.menu.dropdown.take().is_some() {
        show(s);
    }
}

/// Mouse wheel scroll in logical modal coordinates `(lx, ly)` with Win32 wheel `delta` (`+120` = up).
pub fn on_mouse_wheel(lx: i32, ly: i32, delta: i16) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if !s.menu.open || delta == 0 {
        return;
    }
    if apply_mouse_wheel(s, lx, ly, delta) && s.menu.open {
        show(s);
    }
}

fn scroll_from_track_y(s: &mut State, track_h: i32, rel_y: i32) -> bool {
    let tab = s.menu.tab;
    let total = on_tab(s, tab).len();
    let max_scroll = total.saturating_sub(VISIBLE_ROWS);
    if max_scroll == 0 || track_h <= 1 {
        return false;
    }
    let ratio = (rel_y as f32 / track_h as f32).clamp(0.0, 1.0);
    let next_top = (ratio * max_scroll as f32).round() as usize;
    if s.menu.top[tab] != next_top {
        s.menu.top[tab] = next_top;
        s.menu.dropdown = None;
        return true;
    }
    false
}

fn apply_mouse_move(s: &mut State, lx: i32, ly: i32) -> bool {
    let view = build_view(s);
    let layout = compute_layout(&view);

    if s.menu.dragging_scrollbar
        && let Some(track) = layout.scrollbar_track
    {
        CURSOR_HAND.store(true, Ordering::Relaxed);
        return scroll_from_track_y(s, track.h, ly - track.y);
    }

    let hit = layout.hit_test(lx, ly);
    CURSOR_HAND.store(layout.is_interactive(lx, ly), Ordering::Relaxed);

    let mut changed = false;

    if let Some(dd) = s.menu.dropdown.as_mut() {
        if let MenuHit::DropdownItem(idx) = hit
            && dd.highlighted != idx
        {
            dd.highlighted = idx;
            changed = true;
        }
        return changed;
    }

    let next_close = hit == MenuHit::HeaderClose;
    let next_reset = hit == MenuHit::ResetTab;
    let next_fclose = hit == MenuHit::FooterClose;
    let next_tab = match hit {
        MenuHit::Tab(i) => Some(i),
        _ => None,
    };
    let next_slot = match hit {
        MenuHit::Row(slot) | MenuHit::RowControl(slot) => Some(slot),
        _ => None,
    };

    if s.menu.close_hovered != next_close {
        s.menu.close_hovered = next_close;
        changed = true;
    }
    if s.menu.reset_hovered != next_reset {
        s.menu.reset_hovered = next_reset;
        changed = true;
    }
    if s.menu.footer_close_hovered != next_fclose {
        s.menu.footer_close_hovered = next_fclose;
        changed = true;
    }
    if s.menu.hovered_tab != next_tab {
        s.menu.hovered_tab = next_tab;
        changed = true;
    }
    if s.menu.hovered_slot != next_slot {
        s.menu.hovered_slot = next_slot;
        changed = true;
    }
    changed
}

fn apply_mouse_down(s: &mut State, lx: i32, ly: i32) -> bool {
    let view = build_view(s);
    let layout = compute_layout(&view);
    let hit = layout.hit_test(lx, ly);

    // Clicking while a floating dropdown is open either selects an item or dismisses the popup.
    if let Some(dd) = s.menu.dropdown {
        return match hit {
            MenuHit::DropdownItem(idx) => {
                s.menu.dropdown = None;
                s.menu.note = None;
                change(s, dd.opt_idx, pick_of(idx));
                true
            }
            MenuHit::DropdownBackground => false,
            _ => {
                s.menu.dropdown = None;
                true
            }
        };
    }

    s.menu.note = None;
    match hit {
        MenuHit::HeaderClose | MenuHit::FooterClose => {
            close_menu(s);
            false
        }
        MenuHit::Tab(i) => {
            if i < TABS.len() && s.menu.tab != i {
                s.menu.tab = i;
                s.menu.hovered_slot = None;
                s.menu.dropdown = None;
                return true;
            }
            false
        }
        MenuHit::ResetTab => {
            reset_active_tab(s);
            true
        }
        MenuHit::ScrollbarTrack(rel_y) => {
            s.menu.dragging_scrollbar = true;
            if let Some(track) = layout.scrollbar_track {
                scroll_from_track_y(s, track.h, rel_y)
            } else {
                false
            }
        }
        MenuHit::Row(slot) | MenuHit::RowControl(slot) => {
            let tab = s.menu.tab;
            let list = on_tab(s, tab);
            let idx = s.menu.top[tab] + slot;
            let Some(&opt_idx) = list.get(idx) else {
                return false;
            };
            s.menu.cursor[tab] = idx;
            activate_option(s, opt_idx, slot);
            true
        }
        MenuHit::DropdownItem(_) | MenuHit::DropdownBackground | MenuHit::ModalBody | MenuHit::Outside => false,
    }
}

fn apply_mouse_wheel(s: &mut State, _lx: i32, _ly: i32, delta: i16) -> bool {
    let up = delta > 0;
    if let Some(dd) = s.menu.dropdown.as_mut() {
        let total = s.opts[dd.opt_idx].def.choices.len() + 1;
        let max_scroll = total.saturating_sub(MAX_DROPDOWN_VISIBLE);
        if max_scroll == 0 {
            return false;
        }
        let step = if total > 16 { 2 } else { 1 };
        let next = if up {
            dd.scroll_offset.saturating_sub(step)
        } else {
            (dd.scroll_offset + step).min(max_scroll)
        };
        if next != dd.scroll_offset {
            dd.scroll_offset = next;
            if dd.highlighted < next {
                dd.highlighted = next;
            } else if dd.highlighted >= next + MAX_DROPDOWN_VISIBLE {
                dd.highlighted = next + MAX_DROPDOWN_VISIBLE - 1;
            }
            return true;
        }
        return false;
    }

    let tab = s.menu.tab;
    let total = on_tab(s, tab).len();
    let max_scroll = total.saturating_sub(VISIBLE_ROWS);
    if max_scroll == 0 {
        return false;
    }
    let next = if up {
        s.menu.top[tab].saturating_sub(2)
    } else {
        (s.menu.top[tab] + 2).min(max_scroll)
    };
    if next != s.menu.top[tab] {
        s.menu.top[tab] = next;
        return true;
    }
    false
}

fn activate_option(s: &mut State, opt_idx: usize, row_slot: usize) {
    if let Some(var) = s.opts[opt_idx].def.env.filter(|_| s.opts[opt_idx].env.is_some()) {
        s.menu.note = Some(pegasus_core::i18n::format("menu.note.fixed_by_env", &[&var]));
        return;
    }
    if is_toggle_setting(s.opts[opt_idx].def) {
        let now_on = toggle_is_on(&s.opts[opt_idx]);
        let next_choice = usize::from(!now_on); // 0 = off, 1 = on
        change(s, opt_idx, Some(next_choice));
        return;
    }
    let sel = selected_dropdown_index(&s.opts[opt_idx]);
    let total = s.opts[opt_idx].def.choices.len() + 1;
    let max_scroll = total.saturating_sub(MAX_DROPDOWN_VISIBLE);
    let scroll_offset = sel.saturating_sub(MAX_DROPDOWN_VISIBLE / 2).min(max_scroll);
    s.menu.dropdown = Some(OpenDropdown {
        opt_idx,
        row_slot,
        highlighted: sel,
        scroll_offset,
    });
}

fn reset_active_tab(s: &mut State) {
    let tab = s.menu.tab;
    let list = on_tab(s, tab);
    let mut reset_count = 0usize;
    for opt_idx in list {
        if s.opts[opt_idx].env.is_some() {
            continue;
        }
        if s.opts[opt_idx].wanted.is_some()
            || (s.opts[opt_idx].def.target == Target::PerfOverlay && pegasus_gpu::overlay::perf::is_shown())
            || (s.opts[opt_idx].def.target == Target::OverlayStyle
                && pegasus_gpu::overlay::perf::style() != pegasus_gpu::overlay::perf::OverlayStyle::Extended)
        {
            change(s, opt_idx, None);
            reset_count += 1;
        }
    }
    s.menu.dropdown = None;
    if reset_count > 0 {
        s.menu.note = Some(format!("Reset {reset_count} option(s) to default."));
    }
}

fn act_on(s: &mut State, act: u32) {
    let tab = s.menu.tab;
    let list = on_tab(s, tab);
    let at = s.menu.cursor[tab].min(list.len().saturating_sub(1));
    let Some(&opt_idx) = list.get(at) else { return };
    s.menu.note = None;

    if let Some(mut dd) = s.menu.dropdown {
        let total = s.opts[dd.opt_idx].def.choices.len() + 1;
        if act & (UP | LEFT) != 0 {
            dd.highlighted = (dd.highlighted + total - 1) % total;
        } else if act & (DOWN | RIGHT) != 0 {
            dd.highlighted = (dd.highlighted + 1) % total;
        } else if act & CONFIRM != 0 {
            s.menu.dropdown = None;
            change(s, dd.opt_idx, pick_of(dd.highlighted));
            return;
        } else if act & BACK != 0 {
            s.menu.dropdown = None;
            return;
        }
        if dd.highlighted < dd.scroll_offset {
            dd.scroll_offset = dd.highlighted;
        } else if dd.highlighted >= dd.scroll_offset + MAX_DROPDOWN_VISIBLE {
            dd.scroll_offset = dd.highlighted + 1 - MAX_DROPDOWN_VISIBLE;
        }
        s.menu.dropdown = Some(dd);
        return;
    }

    if act & UP != 0 {
        s.menu.cursor[tab] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[tab] = (at + 1) % list.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.tab = (tab + TABS.len() - 1) % TABS.len();
        s.menu.hovered_slot = None;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.tab = (tab + 1) % TABS.len();
        s.menu.hovered_slot = None;
    } else if act & CONFIRM != 0 {
        let slot = at.saturating_sub(s.menu.top[tab]).min(VISIBLE_ROWS - 1);
        activate_option(s, opt_idx, slot);
    } else if act & BACK != 0 {
        close_menu(s);
        return;
    }

    let tab = s.menu.tab;
    let at = s.menu.cursor[tab];
    let top = &mut s.menu.top[tab];
    if at < *top {
        *top = at;
    } else if at >= *top + VISIBLE_ROWS {
        *top = at + 1 - VISIBLE_ROWS;
    }
}

fn change(s: &mut State, o: usize, to: Pick) {
    let opt = &mut s.opts[o];
    let live_override = matches!(opt.def.target, Target::PerfOverlay | Target::OverlayStyle);
    if opt.wanted == to && !live_override {
        return;
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    opt.wanted = to;
    let text = to.map_or("default", |i| def.choices[i].text);
    s.file.set(def.key, text, def.page);
    let saved = match save(&s.path, &s.file.text()) {
        Ok(()) => format!("written to {}", s.path.display()),
        Err(e) => format!("not written to {} ({e})", s.path.display()),
    };
    let opt = &mut s.opts[o];
    let when = match opt.when(s.live) {
        w @ (When::Now | When::Reset) if !def.target.in_block() => {
            opt.running = to;
            let val = match (def.target, to) {
                (Target::PerfOverlay, None) => Some(0.0),
                (Target::OverlayStyle, None) => Some(2.0),
                (_, pick) => pick.map(|i| def.choices[i].value),
            };
            super::ours(def.target, val);
            if w == When::Now {
                "at once, by the layer"
            } else {
                "at the title's frame reset, which the layer asks for"
            }
            .to_owned()
        }
        w @ (When::Now | When::Reset) => {
            opt.queued = Some(to);
            QUEUED.store(true, Ordering::Release);
            if w == When::Now {
                "at once"
            } else {
                "at once, by the title's frame reset"
            }
            .to_owned()
        }
        When::Start(why) => format!("at the next start ({why})"),
    };
    println!(
        "settings       menu: {} {} -> {}, {when}; {saved}",
        def.key,
        was,
        opt.text(to)
    );
}

fn setting_label(def: &Setting) -> &str {
    let key = format!("setting.{}.label", def.key);
    pegasus_core::i18n::lookup(&key).unwrap_or(def.label)
}

fn setting_about(def: &Setting) -> &str {
    let key = format!("setting.{}.about", def.key);
    pegasus_core::i18n::lookup(&key).unwrap_or(def.about)
}

fn live_display_text(opt: &super::Opt) -> String {
    match opt.def.target {
        Target::PerfOverlay => {
            let live = pegasus_gpu::overlay::perf::is_shown();
            super::display_choice(Target::PerfOverlay, if live { "on" } else { "off" })
        }
        Target::OverlayStyle => {
            use pegasus_gpu::overlay::perf::OverlayStyle;
            let live = pegasus_gpu::overlay::perf::style();
            let wanted_style = opt
                .wanted
                .map_or(OverlayStyle::Extended, |i| OverlayStyle::from_u8(opt.def.choices[i].value as u8));
            if live == wanted_style {
                opt.display_text(opt.wanted)
            } else {
                super::display_choice(Target::OverlayStyle, live.as_str())
            }
        }
        _ => opt.display_text(opt.wanted),
    }
}

fn tab_name(page: Page) -> &'static str {
    match page {
        Page::Display => pegasus_core::i18n::text("menu.tab.display"),
        Page::Overlay => pegasus_core::i18n::text("menu.tab.overlay"),
        Page::Graphics => pegasus_core::i18n::text("menu.tab.graphics"),
        Page::Advanced => pegasus_core::i18n::text("menu.tab.advanced"),
    }
}

fn badge_for(opt: &super::Opt, live: bool) -> (BadgeKind, String) {
    if opt.env.is_some() {
        (BadgeKind::Locked, pegasus_core::i18n::text("menu.badge.locked").to_owned())
    } else {
        match opt.when(live) {
            When::Now | When::Reset => (BadgeKind::Live, pegasus_core::i18n::text("menu.badge.live").to_owned()),
            When::Start(_) => (BadgeKind::Restart, pegasus_core::i18n::text("menu.badge.restart").to_owned()),
        }
    }
}

fn show(s: &State) {
    overlay::show_menu(build_view(s));
}

fn build_view(s: &State) -> MenuView {
    let tab = s.menu.tab.min(TABS.len() - 1);
    let list = on_tab(s, tab);
    let total_rows = list.len();
    let top = s.menu.top[tab].min(total_rows.saturating_sub(VISIBLE_ROWS));
    let cursor = s.menu.cursor[tab].min(total_rows.saturating_sub(1));

    let tabs: Vec<String> = TABS.iter().map(|&p| tab_name(p).to_owned()).collect();
    let mut rows = Vec::with_capacity(VISIBLE_ROWS);

    for slot in 0..VISIBLE_ROWS {
        let Some(&opt_idx) = list.get(top + slot) else {
            break;
        };
        let opt = &s.opts[opt_idx];
        let focused = top + slot == cursor;
        let hovered = s.menu.hovered_slot == Some(slot);
        let (badge, badge_text) = badge_for(opt, s.live);
        let dd_open = s.menu.dropdown.is_some_and(|dd| dd.opt_idx == opt_idx);

        let control = if let Some((env_text, _)) = &opt.env {
            ControlKind::Locked {
                value: env_text.clone(),
            }
        } else if is_toggle_setting(opt.def) {
            let on = toggle_is_on(opt);
            let label = super::display_choice(opt.def.target, if on { "on" } else { "off" });
            ControlKind::Toggle { on, label }
        } else {
            ControlKind::Dropdown {
                value: live_display_text(opt),
                open: dd_open,
            }
        };

        rows.push(MenuRowView {
            label: setting_label(opt.def).to_owned(),
            badge,
            badge_text,
            control,
            focused,
            hovered,
        });
    }

    let dropdown = s.menu.dropdown.map(|dd| {
        let opt = &s.opts[dd.opt_idx];
        DropdownPopupView {
            row_slot: dd.row_slot,
            items: dropdown_items(opt),
            selected_index: selected_dropdown_index(opt),
            highlighted_index: dd.highlighted,
            scroll_offset: dd.scroll_offset,
        }
    });

    // Describe hovered row if present, else focused row.
    let inspected_idx = s
        .menu
        .hovered_slot
        .and_then(|slot| list.get(top + slot).copied())
        .or_else(|| list.get(cursor).copied());
    let inspected = inspected_idx.map(|i| &s.opts[i]);

    let footer_description = inspected.map_or_else(String::new, |o| setting_about(o.def).to_owned());
    let (footer_effect, footer_effect_is_live, mut status) = match inspected {
        Some(o) => match (&o.env, o.def.env) {
            (Some((text, _)), Some(var)) => (
                pegasus_core::i18n::format("menu.effect.env", &[&var, text]),
                false,
                None,
            ),
            _ => {
                let when = o.when(s.live);
                let is_live = matches!(when, When::Now | When::Reset);
                let st = if o.wanted != o.running && !is_live {
                    pegasus_core::i18n::format("menu.status.this_run", &[&o.display_text(o.running)])
                } else {
                    super::ours_status(o.def.target)
                };
                (
                    file::when_localized(when),
                    is_live,
                    (!st.is_empty()).then_some(st),
                )
            }
        },
        None => (String::new(), true, None),
    };

    if let Some(note) = &s.menu.note {
        status = Some(note.clone());
    } else if s.manager.is_none() && inspected.is_some_and(|o| o.def.target.in_block()) {
        status = Some(pegasus_core::i18n::text("menu.status.no_hooks").to_owned());
    }

    let footer_hint = if s.menu.dropdown.is_some() {
        pegasus_core::i18n::text("menu.hints.edit").to_owned()
    } else {
        pegasus_core::i18n::text("menu.hints.browse").to_owned()
    };

    let _unused: Option<&Choice> = None;

    MenuView {
        title: "PegasusVI".to_owned(),
        subtitle: pegasus_core::i18n::text("menu.title").to_owned(),
        version_badge: "v2.0".to_owned(),
        tabs,
        active_tab: tab,
        hovered_tab: s.menu.hovered_tab,
        close_hovered: s.menu.close_hovered,
        rows,
        scroll_offset: top,
        total_rows,
        dropdown,
        footer_description,
        footer_effect,
        footer_effect_is_live,
        footer_status: status,
        footer_hint,
        reset_label: pegasus_core::i18n::text("menu.btn.reset_tab").to_owned(),
        close_label: pegasus_core::i18n::text("menu.btn.close").to_owned(),
        reset_hovered: s.menu.reset_hovered,
        footer_close_hovered: s.menu.footer_close_hovered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn test_state() -> State {
        let tmp = std::env::temp_dir().join(format!(
            "pegasus_menu_test_{}_{}.ini",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        State {
            path: tmp,
            file: file::File::parse(""),
            opts: pegasus_game::settings::SETTINGS
                .iter()
                .map(|def| super::super::Opt {
                    def,
                    wanted: None,
                    running: None,
                    queued: None,
                    title: None,
                    env: None,
                })
                .collect(),
            menu: Menu {
                open: true,
                tab: 0,
                ..Default::default()
            },
            manager: None,
            live: true,
            applied: true,
        }
    }

    #[test]
    fn mouse_switches_tabs_opens_dropdown_scrolls_selects_and_dismisses() {
        let mut s = test_state();

        // 1. Click the Overlay tab (index 1).
        let layout = compute_layout(&build_view(&s));
        let tab1 = layout.tabs[1];
        assert!(apply_mouse_down(&mut s, tab1.x + tab1.w / 2, tab1.y + tab1.h / 2));
        assert_eq!(s.menu.tab, 1, "Overlay tab selected");

        // 2. Single-click Performance HUD toggle (slot 0 on Overlay tab).
        let layout = compute_layout(&build_view(&s));
        let toggle_ctrl = layout.control_rects[0];
        let before = pegasus_gpu::overlay::perf::is_shown();
        assert!(apply_mouse_down(&mut s, toggle_ctrl.x + toggle_ctrl.w / 2, toggle_ctrl.y + toggle_ctrl.h / 2));
        assert_ne!(pegasus_gpu::overlay::perf::is_shown(), before);
        // Restore HUD visibility after test.
        pegasus_gpu::overlay::perf::set_shown(before);

        // 3. Switch back to Display tab (index 0) and open Upscaler mode dropdown (slot 3).
        let tab0 = layout.tabs[0];
        assert!(apply_mouse_down(&mut s, tab0.x + tab0.w / 2, tab0.y + tab0.h / 2));
        assert_eq!(s.menu.tab, 0);
        let layout = compute_layout(&build_view(&s));
        let ctrl3 = layout.control_rects[3];
        assert!(apply_mouse_down(&mut s, ctrl3.x + ctrl3.w / 2, ctrl3.y + ctrl3.h / 2));
        let dd = s.menu.dropdown.expect("dropdown opened for upscaler_mode");
        assert_eq!(s.opts[dd.opt_idx].def.key, "upscaler_mode");

        // 4. Hover item 1 ("quality") and click it.
        let layout = compute_layout(&build_view(&s));
        let (_, item1_rect) = layout
            .dropdown_items
            .iter()
            .copied()
            .find(|&(idx, _)| idx == 1)
            .expect("item 1 visible");
        assert!(apply_mouse_move(&mut s, item1_rect.x + 12, item1_rect.y + 10));
        assert_eq!(s.menu.dropdown.unwrap().highlighted, 1);
        assert!(apply_mouse_down(&mut s, item1_rect.x + 12, item1_rect.y + 10));
        assert!(s.menu.dropdown.is_none(), "dropdown closes on selection");
        assert_eq!(s.opts[dd.opt_idx].wanted, Some(0), "first choice (`quality`) applied");

        // 5. Scroll Display tab to reach Gamma (31 choices), open its dropdown, wheel-scroll, and dismiss via outside click.
        assert!(apply_mouse_wheel(&mut s, 300, 300, -120));
        assert!(s.menu.top[0] > 0);
        let list = on_tab(&s, 0);
        let gamma_pos = list.iter().position(|&i| s.opts[i].def.key == "gamma").unwrap();
        s.menu.top[0] = gamma_pos.saturating_sub(4);
        let slot = gamma_pos - s.menu.top[0];
        let layout = compute_layout(&build_view(&s));
        let gamma_ctrl = layout.control_rects[slot];
        assert!(apply_mouse_down(&mut s, gamma_ctrl.x + 10, gamma_ctrl.y + 10));
        let dd_gamma = s.menu.dropdown.expect("gamma dropdown opened");
        let before_scroll = dd_gamma.scroll_offset;
        assert!(apply_mouse_wheel(&mut s, gamma_ctrl.x + 10, gamma_ctrl.y + 10, -120));
        assert!(s.menu.dropdown.unwrap().scroll_offset > before_scroll);

        // Clicking outside dropdown dismisses dropdown without closing the menu.
        assert!(apply_mouse_down(&mut s, 30, 30));
        assert!(s.menu.dropdown.is_none());
        assert!(s.menu.open, "menu stays open after dismissing dropdown");

        // 6. Clicking header [ x ] closes the menu cleanly.
        let layout = compute_layout(&build_view(&s));
        let hc = layout.header_close;
        apply_mouse_down(&mut s, hc.x + hc.w / 2, hc.y + hc.h / 2);
        assert!(!s.menu.open);
        let _ = std::fs::remove_file(&s.path);
    }

    #[test]
    fn f1_menu_renders_clean_truetype_png_proofs_with_open_dropdown() {
        let mut s = test_state();
        let list = on_tab(&s, 0);
        let pos = list
            .iter()
            .position(|&i| s.opts[i].def.key == "upscaler_mode")
            .expect("upscaler_mode on Display tab");
        s.menu.cursor[0] = pos;
        s.menu.dropdown = Some(OpenDropdown {
            opt_idx: list[pos],
            row_slot: pos,
            highlighted: 1,
            scroll_offset: 0,
        });
        let view_dd = build_view(&s);
        let png_dd = overlay::encode_menu_png(&view_dd, 1.25);
        assert!(png_dd.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Also render Overlay tab & Graphics tab.
        s.menu.dropdown = None;
        s.menu.tab = 1;
        let png_overlay = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_overlay.starts_with(b"\x89PNG\r\n\x1a\n"));

        s.menu.tab = 2;
        let png_graphics = overlay::encode_menu_png(&build_view(&s), 1.25);
        assert!(png_graphics.starts_with(b"\x89PNG\r\n\x1a\n"));

        if let Some(dir) = std::env::var_os("PEGASUS_VISUAL_PROOF_DIR") {
            let dir = Path::new(&dir);
            std::fs::create_dir_all(dir).expect("create visual proof dir");
            std::fs::write(dir.join("menu_f1_display_dropdown.png"), &png_dd).expect("write dropdown png");
            std::fs::write(dir.join("menu_f1_overlay.png"), &png_overlay).expect("write overlay tab png");
            std::fs::write(dir.join("menu_f1_graphics.png"), &png_graphics).expect("write graphics tab png");
        }
        let _ = std::fs::remove_file(&s.path);
    }
}
