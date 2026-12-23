//! Synthetic offscreen exercises: never construct the live controller or install the host.
use super::*;

fn fixture(tab: usize, size: (u32, u32)) -> TrainerUi {
    let mut ui = TrainerUi::with_state(
        TrainerPrefs::default(),
        Vec::new(),
        HashSet::new(),
        tab,
        false,
    );
    ui.open = true;
    ui.last_output_size = size;
    ui
}

fn synthetic() -> TelemetrySnapshot {
    TelemetrySnapshot {
        player_pos: [121.0, -450.0, 18.5],
        ..Default::default()
    }
}

fn refresh(ui: &mut TrainerUi, tel: &TelemetrySnapshot, now: Instant) -> bool {
    let entries = ui.build_entries(&CheatToggles::default(), tel);
    ui.update_view(&entries, tel, now)
}

#[test]
#[ignore = "Set TRAINER_PREVIEW_DIR to a dedicated scratch directory to export RGB24"]
fn synthetic_previews() {
    let dir = std::path::PathBuf::from(std::env::var_os("TRAINER_PREVIEW_DIR").unwrap());
    let now = Instant::now();
    for (name, tab, output, theme, selected) in [
        ("player", 0, (1920, 1080), 0, 1),
        ("teleports", 1, (1920, 1080), 0, 8),
        ("settings", 5, (1280, 720), 0, 3),
        ("vehicles", 2, (1280, 720), 1, 2),
        ("world", 4, (2560, 1440), 2, 7),
    ] {
        let mut tel = synthetic();
        let mut ui = fixture(tab, output);
        ui.prefs.theme = ThemeKind::from_index(theme);
        ui.cursor[tab] = selected;
        if tab == 2 {
            ui.search_active = true;
            ui.search_queries[tab] = "sport".into();
        }
        if tab == 4 {
            tel.status_toast = "Weather updated".into();
            tel.status_seq = 1;
        }
        let t = CheatToggles {
            fast_regen: true,
            ..Default::default()
        };
        let entries = ui.build_entries(&t, &tel);
        assert!(ui.update_view(&entries, &tel, now));
        let (s, x, y) = ui.paint(now + Duration::from_millis(250), true).unwrap();
        assert_eq!((x, y), (0, 0));
        assert_eq!(s.rgb.len(), (s.width * s.height * 3) as usize);
        assert!(s.rgb.iter().any(|&b| b >= 225));
        std::fs::write(
            dir.join(format!("{name}-{}x{}.rgb", s.width, s.height)),
            s.rgb,
        )
        .unwrap();
    }
}

fn navigate(ui: &mut TrainerUi, key: u8, pad: u32, click: Option<HitTarget>, wheel: i32) {
    let tel = synthetic();
    let toggles = CheatToggles::default();
    let entries = ui.build_entries(&toggles, &tel);
    let mut snap = ModInputSnapshot {
        flags: 4,
        pad_buttons: pad,
        key_count: u32::from(key != 0),
        mouse_wheel_accum: wheel,
        mouse_lclick_seq: u32::from(click.is_some()),
        ..Default::default()
    };
    snap.keys[0] = key;
    ui.hover = click.unwrap_or_default();
    ui.handle_navigation(&snap, &entries, &toggles, &tel);
}

#[test]
fn f1_preempts_an_open_trainer_and_consumes_held_inputs() {
    let mut ui = fixture(5, (1920, 1080));
    ui.cursor[5] = 3;
    ui.scroll[5] = 2;
    let now = Instant::now();
    refresh(&mut ui, &synthetic(), now);
    assert!(ui.paint(now, true).is_some());
    ui.hover = HitTarget::Row(1, 1);
    ui.motion.press = Some(now);
    let mut snap = ModInputSnapshot {
        flags: 5, // F1 visible, suppress asynchronous key polling in this fixture
        key_count: 1,
        pad_buttons: PAD_A | PAD_DOWN,
        mouse_lclick_seq: 7,
        mouse_rclick_seq: 8,
        mouse_wheel_accum: -120,
        ..Default::default()
    };
    snap.keys[0] = 0x0d;
    ui.tick_input(snap);
    assert!(!ui.open && !ui.motion.active());
    assert!(ui.view.is_none() && ui.geometry.is_none());
    assert_eq!(ui.hover, HitTarget::None);
    assert_eq!((ui.tab, ui.cursor[5], ui.scroll[5]), (5, 3, 2));
    assert_eq!(ui.prefs.theme, ThemeKind::ObsidianGold);
    assert!(!ui.key_pressed(&snap, 0x0d) && !ui.pad_pressed(&snap, PAD_A));
    snap.pad_buttons = PAD_RB | PAD_LEFT;
    snap.keys[0] = ui.prefs.hotkey_vk();
    snap.mouse_lclick_seq += 1;
    ui.tick_input(snap);
    assert_eq!(
        (ui.prev_lclick_seq, ui.prev_rclick_seq, ui.prev_wheel_accum),
        (8, 8, -120)
    );
    snap.flags = 4;
    ui.tick_input(snap);
    assert!(!ui.open, "held F1 inputs must not reopen F5");
    ui.tick_input(ModInputSnapshot {
        flags: 4,
        ..Default::default()
    });
    ui.tick_input(snap);
    assert!(ui.open);
    assert_eq!((ui.tab, ui.cursor[5], ui.scroll[5]), (5, 3, 2));
    assert_eq!(ui.prefs.theme, ThemeKind::ObsidianGold);
}

#[test]
fn positions_and_compositor_limit() {
    let prefs = TrainerPrefs::default();
    assert_eq!(prefs.position, PositionMode::TopLeft);
    assert_eq!(render::MENU_MODE, 4);
    let out = (1920, 1080);
    let layout = Layout::new(out, prefs.scale_override());
    assert_eq!(layout.origin(out, prefs.position), (0, 0));
    for (i, origin) in [(696, 0), (0, 0), (1392, 0)].into_iter().enumerate() {
        assert_eq!(layout.origin(out, PositionMode::from_index(i)), origin);
    }
    for (w, h, expected) in [
        (1280, 720, 352),
        (1920, 1080, 528),
        (3440, 1440, 704),
        (3840, 2160, 1056),
        (5120, 2880, 1056),
    ] {
        let l = Layout::new((w, h), 0.0);
        assert_eq!((l.width, l.height), (expected, h.min(2160)));
        assert_eq!(l.capacity(true), 9);
        assert_eq!(l.capacity(false), 9);
    }
    let now = Instant::now();
    for size in [(0, 0), (1, 1), (1, 2160), (320, 200), (u32::MAX, u32::MAX)] {
        let mut ui = fixture(0, size);
        refresh(&mut ui, &synthetic(), now);
        let (s, _, _) = ui.paint(now, true).unwrap();
        assert!(s.width <= 1056 && s.height <= 2160);
        assert_eq!(s.rgb.len(), (s.width * s.height * 3) as usize);
    }
}

#[test]
fn every_height_and_scale_uses_whole_rows() {
    let mut ui = fixture(0, (1920, 1080));
    let tel = synthetic();
    for tab in [0, 2] {
        ui.tab = tab;
        let entries = ui.build_entries(&CheatToggles::default(), &tel);
        let now = Instant::now();
        let frame = ui.motion.sample(now, tab);
        for scale in 0..SCALE_CHOICES.len() {
            ui.prefs.scale_idx = scale;
            for h in 690..=2160 {
                ui.last_output_size = (3840, h);
                let l = ui.layout();
                let vm = ui.build_view_model(&entries, &tel);
                let geo = render::compute_geometry(&vm, l, frame);
                assert_eq!(geo.rows.len(), ui.visible());
                let mut end = geo.search_box.unwrap_or(geo.tabs[5]).bottom();
                for (i, &(row, c)) in geo.rows.iter().enumerate() {
                    assert!(row.y >= end && row.bottom() < l.footer());
                    assert!(c.y >= row.y && c.bottom() <= row.bottom() && c.right() <= row.right());
                    let expected = if matches!(vm.rows[i].control, RowControl::SectionHeader) {
                        HitTarget::None
                    } else {
                        HitTarget::Row(i, 0)
                    };
                    assert_eq!(
                        render::hit_test(&vm, &geo, row.x + 2, row.bottom() - 1),
                        expected
                    );
                    end = row.bottom();
                }
                assert_eq!(render::hit_test(&vm, &geo, 50, end), HitTarget::None);
                let (track, thumb) = geo.scrollbar.unwrap();
                assert_eq!(track.bottom(), end);
                assert!(thumb.y >= track.y && thumb.bottom() <= end);
            }
        }
    }
}

#[test]
fn keyboard_pad_wheel_and_page_buttons_reach_every_tab_and_edge() {
    let now = Instant::now();
    let mut ui = fixture(0, (1920, 1080));
    let tel = synthetic();
    refresh(&mut ui, &tel, now);
    assert_eq!(ui.cursor[0], 1);
    navigate(&mut ui, 0, PAD_UP, None, 0);
    assert_eq!(ui.cursor[0], 1);
    navigate(&mut ui, 0, PAD_DOWN, None, 0);
    assert_eq!(ui.cursor[0], 2);
    navigate(&mut ui, b'W', 0, None, 0);
    navigate(&mut ui, 0x22, 0, None, 0);
    assert_eq!(ui.cursor[0], 1 + ui.visible());
    navigate(&mut ui, 0, 0, Some(HitTarget::Page(-1)), 0);
    assert_eq!((ui.cursor[0], ui.scroll[0]), (1, 0));
    navigate(&mut ui, 0, 0, None, -120);
    assert_eq!(ui.cursor[0], 3);
    navigate(&mut ui, b'Q', 0, None, 0);
    assert_eq!(ui.tab, 5);
    navigate(&mut ui, 0, PAD_RB, None, 0);
    assert_eq!(ui.tab, 0);
    navigate(&mut ui, 0x09, 0, None, 0);
    navigate(&mut ui, b'E', 0, None, 0);
    assert_eq!(ui.tab, 2);
    navigate(&mut ui, 0, PAD_LB, None, 0);
    assert_eq!(ui.tab, 1);
    for tab in 0..TABS.len() {
        navigate(&mut ui, 0, 0, Some(HitTarget::Tab(tab)), 0);
        assert_eq!(ui.tab, tab);
        let entries = ui.build_entries(&CheatToggles::default(), &tel);
        ui.move_cursor(&entries, isize::MAX);
        assert_eq!(ui.scroll[tab], entries.len().saturating_sub(ui.visible()));
        ui.prefs.scale_idx = 4;
        ui.last_output_size = (1280, 720);
        ui.move_cursor(&entries, 0);
        assert!(ui.cursor[tab] < ui.scroll[tab] + ui.visible());
        ui.move_cursor(&entries, isize::MIN);
        assert_eq!((ui.cursor[tab], ui.scroll[tab]), (1, 0));
    }
    navigate(&mut ui, 0, PAD_B, None, 0);
    assert!(ui.paint(now, true).is_none());
}

#[test]
fn projected_pointer_and_selector_round_trip() {
    let now = Instant::now();
    let out = (3440, 1440);
    let mut ui = fixture(5, out);
    ui.prefs.position = PositionMode::TopRight;
    refresh(&mut ui, &synthetic(), now);
    let (s, x, y) = ui.paint(now, true).unwrap();
    let geo = ui.geometry.as_ref().unwrap();
    let hit = |px, py| {
        ui.pointer(
            &ModInputSnapshot {
                mouse_x: (px + x) / 2,
                mouse_y: (py + y) / 2,
                client_w: out.0 / 2,
                client_h: out.1 / 2,
                ..Default::default()
            },
            out,
            Some((x, y, s.width, s.height)),
        )
    };
    for (i, r) in geo.tabs.iter().enumerate() {
        assert_eq!(hit(r.x + r.w / 2, r.y + r.h / 2), HitTarget::Tab(i));
    }
    let (_, c) = geo.rows[3];
    let left = hit(c.x + 6, c.y + c.h / 2);
    let right = hit(c.right() - 6, c.y + c.h / 2);
    assert_eq!(left, HitTarget::Row(3, -1));
    assert_eq!(right, HitTarget::Row(3, 1));
    let close = geo.close_btn;
    assert_eq!(hit(close.x + 8, close.y + 8), HitTarget::Close);
    for (i, &r) in geo.buttons.iter().enumerate() {
        assert_eq!(
            hit(r.x + 6, r.y + 6),
            [HitTarget::Page(-1), HitTarget::Page(1), HitTarget::Close][i]
        );
    }
    let (track, _) = geo.scrollbar.unwrap();
    let bottom = hit(track.x + 1, track.bottom() - 2);
    assert_eq!(
        bottom,
        HitTarget::Scroll(ui.view.as_ref().unwrap().total_rows - ui.visible())
    );
    navigate(&mut ui, 0, 0, Some(right), 0);
    assert_eq!(ui.prefs.theme, ThemeKind::MidnightNeon);
    navigate(&mut ui, 0, PAD_LEFT, None, 0);
    assert_eq!(ui.prefs.theme, ThemeKind::ObsidianGold);
    navigate(&mut ui, 0, 0, Some(left), 0);
    assert_eq!(ui.prefs.theme, ThemeKind::ViceSunset);
    navigate(&mut ui, 0, 0, Some(bottom), 0);
    refresh(&mut ui, &synthetic(), now);
    let vm = ui.view.as_ref().unwrap();
    assert_eq!(vm.scroll_offset + vm.rows.len(), vm.total_rows);
}

#[test]
fn filtered_list_reclamps_and_search_can_exit() {
    let mut ui = fixture(1, (1280, 720));
    let now = Instant::now();
    ui.tp_cat_idx = TELEPORT_CATEGORIES.len() - 1;
    let tel = synthetic();
    ui.scroll[1] = 9999;
    ui.cursor[1] = 9999;
    refresh(&mut ui, &tel, now);
    assert!(ui.scroll[1] > 1000);
    navigate(&mut ui, 0xbf, 0, None, 0);
    assert!(ui.search_active);
    for _ in 0..8 {
        navigate(&mut ui, b'Z', 0, None, 0);
    }
    refresh(&mut ui, &tel, now);
    assert_eq!(ui.scroll[1], 0);
    assert_eq!(ui.view.as_ref().unwrap().rows.len(), 1);
    navigate(&mut ui, 0x08, 0, None, 0);
    assert_eq!(ui.search_queries[1], "zzzzzzz");
    navigate(&mut ui, 0, PAD_B, None, 0);
    assert!(!ui.search_active && ui.open);
    navigate(&mut ui, 0, 0, Some(HitTarget::SearchBox), 0);
    assert!(ui.search_active);
    navigate(&mut ui, 0x1b, 0, None, 0);
    navigate(&mut ui, 0x1b, 0, None, 0);
    assert!(!ui.open);
}

#[test]
fn transitions_settle_and_skip_idle_submission() {
    let mut ui = fixture(0, (1280, 720));
    let mut tel = synthetic();
    let now = Instant::now();
    ui.motion.opened = Some(now);
    assert!(refresh(&mut ui, &tel, now));
    let start = ui.paint(now, true).unwrap().0;
    let t = now + Duration::from_millis(185);
    let end = ui.paint(t, false).unwrap().0;
    assert_ne!(start.rgb, end.rgb);
    assert!(!refresh(&mut ui, &tel, t));
    assert!(ui.paint(t, false).is_none());
    ui.tab = 1;
    tel.status_toast = "Preview".into();
    tel.status_seq += 1;
    assert!(refresh(&mut ui, &tel, t));
    let first = ui.paint(t, true).unwrap().0;
    let middle = ui.paint(t + Duration::from_millis(45), false).unwrap().0;
    let last = ui.paint(t + Duration::from_millis(180), false).unwrap().0;
    assert!(first.rgb != middle.rgb && middle.rgb != last.rgb);
    assert!(!ui.motion.active());
    assert!(ui.paint(t + Duration::from_secs(1), false).is_none());
    let mut m = motion::Motion {
        press: Some(now),
        focus: Some(now),
        search: Some(now),
        hover: Some(now),
        ..Default::default()
    };
    let f = m.sample(now + Duration::from_millis(50), 0);
    assert!(f.press > 0.0 && f.press < 1.0 && f.focus < 1.0 && f.search < 1.0 && f.hover < 1.0);
    m.sample(now + Duration::from_millis(126), 0);
    assert!(!m.active());
}

#[test]
fn last_row_text_and_control_ink_clear_the_footer() {
    let now = Instant::now();
    let tel = synthetic();
    for out in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
        let mut ui = fixture(0, out);
        refresh(&mut ui, &tel, now);
        let (s, _, _) = ui.paint(now, true).unwrap();
        let geo = ui.geometry.as_ref().unwrap();
        let &(r, c) = geo.rows.last().unwrap();
        let vm = ui.view.as_ref().unwrap();
        assert!(vm.rows.last().unwrap().label.starts_with("Unlimited Focus"));
        for (x0, x1) in [(r.x, c.x), (c.x, c.right())] {
            let ink = |y: i32| {
                let start = (y as usize * s.width as usize + x0 as usize) * 3;
                s.rgb[start..start + (x1 - x0) as usize * 3]
                    .iter()
                    .any(|&v| v > 100)
            };
            assert!((r.y..r.bottom()).any(ink));
            let pad = r.h / 5;
            assert!(!(r.y..r.y + pad).any(ink));
            assert!(!(r.bottom() - pad..geo.layout.footer()).any(ink));
        }
        assert_eq!(
            render::hit_test(vm, geo, c.x + c.w / 2, c.y + c.h / 2),
            HitTarget::Row(8, 0)
        );
    }
}

#[test]
fn swapchain_resize_across_ultrawide_and_1440p_recomputes_layout_and_pointer() {
    let now = Instant::now();
    let tel = synthetic();
    let mut ui = fixture(0, (1920, 1080));
    ui.prefs.position = PositionMode::TopRight;
    assert_eq!(render::MENU_MODE, 4);

    for (w, h, want_w) in [
        (1920u32, 1080u32, 528u32),
        (2560, 1440, 704),
        (3440, 1440, 704),
        (5120, 1440, 704),
        (3840, 2160, 1056),
        (1280, 720, 352),
    ] {
        ui.last_output_size = (w, h);
        refresh(&mut ui, &tel, now);
        let (surf, ox, oy) = ui.paint(now, true).unwrap();
        assert_eq!((surf.width, surf.height), (want_w, h));
        assert_eq!((ox, oy), ((w - want_w) as i32, 0));
        let geo = ui.geometry.as_ref().unwrap();
        let close = geo.close_btn;
        let hit = ui.pointer(
            &ModInputSnapshot {
                mouse_x: ox + close.x + close.w / 2,
                mouse_y: oy + close.y + close.h / 2,
                client_w: w,
                client_h: h,
                ..Default::default()
            },
            (w, h),
            Some((ox, oy, surf.width, surf.height)),
        );
        assert_eq!(hit, HitTarget::Close, "close button hit at {w}x{h}");
    }
}
