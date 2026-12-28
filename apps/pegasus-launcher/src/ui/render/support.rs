use super::*;

fn on_off(action: ActionId, on: bool) -> [(&'static str, ActionId, bool); 2] {
    [("Off", action.clone(), !on), ("On", action, on)]
}

// Allow for wrapping in 11.5 DIP captions and monospaced reports, including explicit line breaks.
fn detail_height(text: &str, width: f32) -> f32 {
    text.lines()
        .map(|line| {
            (line.chars().count() as f32 * 7.0 / width.max(1.0))
                .ceil()
                .max(1.0)
        })
        .sum::<f32>()
        * 17.0
}

pub(super) fn draw_health_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let health = &state.health;
    let hw = &state.hardware;
    let summary = format!(
        "{} of {} checks passed · {} warnings · {} missing",
        health.ok_count,
        health.items.len(),
        health.warn_count,
        health.missing_count
    );
    let hardware = format!(
        "{} ({:.1} GiB) · {}",
        hw.gpu_name,
        hw.vram_gib(),
        hw.cpu_brand
    );
    let r = setting_row(ctx, x, y, w, &summary, &hardware, 124.0);
    ctx.draw_accent_button(r, "Check again", ActionId::RescanHealth, true);
    y += 58.0;

    for item in &health.items {
        let color = match item.status {
            HealthStatus::Ok => theme::EMERALD,
            HealthStatus::Warn => theme::AMBER,
            HealthStatus::Missing => theme::CRIMSON,
            HealthStatus::Optional => theme::TEXT_SECONDARY,
        };
        let width = if item.action.is_some() { 232.0 } else { 80.0 };
        let r = setting_row(ctx, x, y, w, &item.title, &item.summary, width);
        ctx.draw_text(
            item.status.pill_label(),
            rect_wh(r.left, r.top, 80.0, 34.0),
            &ctx.text.body_right,
            color,
        );
        if let Some(act) = item.action {
            let button = rect_wh(r.right - 136.0, r.top, 136.0, 34.0);
            let action = ActionId::RunHealthAction(act);
            if matches!(item.status, HealthStatus::Missing | HealthStatus::Warn) {
                ctx.draw_accent_button(button, act.button_label(), action, true);
            } else {
                ctx.draw_button(button, act.button_label(), action, true, false);
            }
        }
        y += 28.0 + detail_height(&item.summary, r.left - x - 18.0);
        let h = detail_height(&item.detail, w);
        ctx.draw_text(
            &item.detail,
            rect_wh(x, y, w, h),
            &ctx.text.caption_wrap,
            theme::TEXT_MUTED,
        );
        y += h + 12.0;
    }

    // The file inventory is independent of the scored checks above.
    let dlss = health.dlss;
    let fsr = health.fsr;
    let xess = health.xess;
    let nvidia = if dlss.core_bundled_ready() && dlss.nr {
        ("SR + FG + RR + NR", theme::EMERALD)
    } else if dlss.core_bundled_ready() {
        ("SR + FG + RR ready", theme::EMERALD)
    } else if dlss.sr_fg_ready() {
        ("SR + FG ready", theme::TEXT_PRIMARY)
    } else if hw.gpu_vendor == GpuVendor::Nvidia {
        ("Missing", theme::AMBER)
    } else {
        ("Optional", theme::TEXT_SECONDARY)
    };
    let amd = if fsr.complete() {
        ("FSR 3.1/4 + FG", theme::EMERALD)
    } else if fsr.any_present() {
        ("Incomplete", theme::AMBER)
    } else {
        ("Not installed", theme::TEXT_SECONDARY)
    };
    let intel = if xess.complete() {
        ("SR + FG + XeLL", theme::EMERALD)
    } else if xess.sr && !xess.fg_files() {
        ("SR only", theme::TEXT_PRIMARY)
    } else if xess.any_present() {
        ("Incomplete", theme::AMBER)
    } else {
        ("Not installed", theme::TEXT_SECONDARY)
    };
    for (label, path, (status, color)) in [
        ("NVIDIA DLSS", "bin\\dlss\\", nvidia),
        ("AMD FSR", "bin\\fsr\\", amd),
        ("Intel XeSS", "bin\\xess\\", intel),
    ] {
        let r = setting_row(ctx, x, y, w, label, path, 165.0);
        ctx.draw_text(status, r, &ctx.text.body_right, color);
        y += 58.0;
    }
    y
}

pub(super) fn draw_mods_saves_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let saves = &state.saves;
    let summary = format!(
        "Current saves · {} files ({}) · Last changed {}",
        saves.file_count,
        format_bytes(saves.total_bytes),
        saves.last_modified.as_deref().unwrap_or("—")
    );
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        &summary,
        &saves.saves_dir.to_string_lossy(),
        144.0,
    );
    ctx.draw_button(
        r,
        "Open saves folder",
        ActionId::OpenSavesFolder,
        true,
        false,
    );
    y += 58.0;

    let backups = format!("Save backups · {}", saves.backup_count);
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        &backups,
        "Keep a verified copy of your current saves in backups\\saves_<timestamp>\\.",
        144.0,
    );
    ctx.draw_button(
        r,
        "Back up now",
        ActionId::BackupCurrentSaves,
        saves.file_count > 0,
        false,
    );
    y += 58.0;

    let can_review = state.can_open_setup();
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Import saves",
        "Review an older build or save folder before you confirm. Existing saves are backed up and verified with SHA-256 first.",
        144.0,
    );
    ctx.draw_accent_button(
        r,
        "Choose folder",
        ActionId::PickAndMigrateSaves,
        can_review,
    );
    y += 58.0;
    for (idx, path) in saves.detected_sources.iter().take(2).enumerate() {
        let r = setting_row(
            ctx,
            x,
            y,
            w,
            "Detected save folder",
            &path.to_string_lossy(),
            144.0,
        );
        ctx.draw_button(
            r,
            "Review import",
            ActionId::MigrateDetectedSource(idx),
            can_review,
            false,
        );
        y += 58.0;
    }

    let enabled = state.mods.iter().filter(|item| item.enabled).count();
    let mods = format!(
        "Mods · {enabled} enabled · {} disabled",
        state.mods.len() - enabled
    );
    let help = if state.mods.is_empty() {
        "No mods installed. Add .asi, .dll, .rpf files or folders to mods\\ and select Refresh."
    } else {
        "Turning a mod off moves it from mods\\ to mods_disabled\\ without deleting it."
    };
    let r = setting_row(ctx, x, y, w, &mods, help, 244.0);
    ctx.draw_button(
        rect_wh(r.left, r.top, 92.0, 34.0),
        "Refresh",
        ActionId::RefreshModsSaves,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(r.right - 144.0, r.top, 144.0, 34.0),
        "Open mods folder",
        ActionId::OpenModsFolder,
        true,
        false,
    );
    y += 58.0;

    for (idx, item) in state.mods.iter().enumerate() {
        let status = if item.enabled && item.builtin_trainer {
            "Built-in · F5 / RB+Left · Active in mods\\"
        } else if item.enabled {
            "Active in mods\\"
        } else if item.disabled_in_place {
            "Disabled (.disabled in mods\\)"
        } else {
            "Parked in mods_disabled\\"
        };
        let detail = format!(
            "{} · {} · {} file(s) · {status}",
            item.kind_tag,
            format_bytes(item.total_bytes),
            item.file_count
        );
        let r = setting_row(ctx, x, y, w, &item.display_name, &detail, 144.0);
        picker(ctx, r, &on_off(ActionId::ToggleMod(idx), item.enabled));
        y += 58.0;
    }
    y
}

pub(super) fn draw_diagnostics_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let qs = &state.quick_settings;
    let debug = state.config.d3d12_debug;
    let d = &state.diagnostics;
    let mut row = |ctx: &DrawCtx<'_>, label: &str, help: &str, width| {
        let r = setting_row(ctx, x, y, w, label, help, width);
        y += 58.0;
        r
    };

    let r = row(
        ctx,
        "Show performance · F2",
        "Display frame rate and how evenly frames arrive.",
        144.0,
    );
    let modes = HudMode::ALL.map(|mode| {
        (
            mode.label(),
            ActionId::SetHudMode(mode),
            qs.hud_mode == mode,
        )
    });
    picker(ctx, r, &modes);

    let r = row(
        ctx,
        "Track stutters",
        "Record clues when a frame takes too long.",
        144.0,
    );
    picker(
        ctx,
        r,
        &on_off(ActionId::ToggleInquisitorMode, qs.inquisitor_mode),
    );

    let pause = if qs.inquisitor_pause && !qs.inquisitor_mode {
        "Saved, but inactive. Turn on Track stutters to pause and collect a detailed report."
    } else {
        "Briefly pause the game to collect a detailed report, then resume automatically."
    };
    let r = row(ctx, "Pause on a stutter", pause, 144.0);
    picker(
        ctx,
        r,
        &on_off(ActionId::ToggleInquisitorPause, qs.inquisitor_pause),
    );

    let sensitivity = qs.inquisitor_sensitivity;
    let hint = format!(
        "Choose how easily a slow frame triggers a report. Current threshold {}.",
        sensitivity.threshold_hint()
    );
    let wide = w >= 1000.0;
    let r = row(
        ctx,
        "Stutter sensitivity",
        &hint,
        if wide { 186.0 } else { 144.0 },
    );
    let levels = InquisitorSensitivity::ALL.map(|level| {
        (
            if wide {
                level.label()
            } else {
                level.compact_label()
            },
            ActionId::SetInquisitorSensitivity(level),
            sensitivity == level,
        )
    });
    picker(ctx, r, &levels);

    let visuals = if qs.inquisitor_mode {
        "Stutter tracking also coordinates checks for flicker, flashes, missing shadows and pop-in."
    } else {
        "Collect evidence when the picture flickers, flashes or loses shadows."
    };
    let r = row(ctx, "Track visual glitches", visuals, 144.0);
    picker(
        ctx,
        r,
        &on_off(ActionId::ToggleVisualSentinel, qs.visual_sentinel),
    );

    let r = row(
        ctx,
        "Graphics debugging · D3D12",
        "Check graphics commands. This can slow the game substantially.",
        144.0,
    );
    picker(ctx, r, &on_off(ActionId::ToggleD3d12Debug, debug));

    let report = if d.verdict_file.is_some() {
        "Open the latest report. Related captures are listed below."
    } else {
        "No report file yet. Track stutters or visual glitches to collect one."
    };
    let r = row(ctx, "Last capture", report, 104.0);
    ctx.draw_accent_button(
        r,
        "View report",
        ActionId::OpenLatestVerdict,
        d.verdict_file.is_some(),
    );

    let r = row(
        ctx,
        "Turn off all tools",
        "Stop active diagnostics, including the performance display.",
        84.0,
    );
    ctx.draw_accent_button(
        r,
        "Turn off",
        ActionId::ResetAllDiagnostics,
        state.any_diagnostic_armed(),
    );

    if state.prepare.active() || state.hyperion.is_busy() || state.prewarm.running {
        ctx.fill_rounded(rect_wh(x, y + 6.0, w, 40.0), 7.0, theme::GOLD_WASH);
        ctx.draw_text(
            "These options unlock when preparation finishes. See Prepare game for progress.",
            rect_wh(x + 14.0, y + 6.0, w - 28.0, 40.0),
            &ctx.text.caption,
            theme::GOLD_BRIGHT,
        );
        y += 58.0;
    }

    let (cost, color) = if debug {
        ("D3D12 debug · Severe slowdown", theme::CRIMSON)
    } else if qs.inquisitor_mode {
        ("Inquisitor · Extra CPU and GPU use", theme::GOLD_BRIGHT)
    } else if qs.visual_sentinel {
        ("Sentinel · Extra CPU and GPU use", theme::AMBER)
    } else if qs.inquisitor_pause {
        ("Pause needs stutter tracking", theme::AMBER)
    } else if qs.hud_mode != HudMode::Off {
        ("F2 display · Low overhead", theme::GOLD_BRIGHT)
    } else {
        ("All off · 0.00 ms / 0 B VRAM", theme::EMERALD)
    };
    let active = [
        (qs.hud_mode != HudMode::Off, "F2 display"),
        (qs.inquisitor_mode, "Inquisitor"),
        (qs.inquisitor_pause, "Pause on a stutter"),
        (qs.visual_sentinel, "Augur Sentinel"),
        (debug, "D3D12 debug"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect::<Vec<_>>();
    let title = if active.is_empty() {
        "Performance impact".to_owned()
    } else {
        format!("Enabled · {}", active.join(" · "))
    };
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        &title,
        "Inquisitor checks for stalls every 2 ms and discards frames without problems. Pausing also captures GPU timings, targets and call stacks.",
        240.0,
    );
    ctx.draw_text(cost, r, &ctx.text.body_right, color);
    y += 66.0;

    let tally = format!(
        "{} Inquisitor sessions · {} Sentinel sessions · {} F10 snapshots",
        d.inquisitor_sessions, d.sentinel_sessions, d.diag_snapshot_count
    );
    let r = setting_row(ctx, x, y, w, "Capture history", &tally, 112.0);
    ctx.draw_button(r, "Refresh", ActionId::RefreshDiagnostics, true, false);
    y += 58.0;

    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Capture folder",
        &d.captures_dir.to_string_lossy(),
        112.0,
    );
    ctx.draw_button(r, "Open folder", ActionId::OpenCapturesFolder, true, false);
    y += 58.0;

    let session = d.session_name.as_deref().unwrap_or(d.kind.display_name());
    let counts = match d.kind {
        DossierKind::Inquisitor => format!(
            "{session} · {} incidents · {} unique causes",
            d.incident_count, d.unique_culprits
        ),
        DossierKind::Sentinel => format!(
            "{session} · {} anomalies · {} unique sources",
            d.incident_count, d.unique_culprits
        ),
        DossierKind::None => "Track stutters or visual glitches to create a report.".to_owned(),
    };
    let r = setting_row(ctx, x, y, w, d.kind.pill_label(), &counts, 112.0);
    ctx.draw_accent_button(
        r,
        "Copy report",
        ActionId::CopyLatestVerdict,
        d.has_dossier(),
    );
    let ink = match d.kind {
        DossierKind::None => theme::TEXT_SECONDARY,
        _ if d.incident_count == 0 => theme::EMERALD,
        DossierKind::Inquisitor => theme::GOLD_BRIGHT,
        DossierKind::Sentinel => theme::AMBER,
    };
    y += 58.0;
    let h = detail_height(&d.top_verdict, w);
    ctx.draw_text(
        &d.top_verdict,
        rect_wh(x, y, w, h),
        &ctx.text.mono_wrap,
        ink,
    );
    y += h + 6.0;
    let h = detail_height(&d.detail_line, w);
    ctx.draw_text(
        &d.detail_line,
        rect_wh(x, y, w, h),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );
    y += h + 12.0;

    setting_row(
        ctx,
        x,
        y,
        w,
        "In-game shortcuts",
        "F2 toggles the display. Shift+F2 cycles styles. F10 takes a snapshot. Shift+F10 also marks an anomaly.",
        0.0,
    );
    y += 58.0;
    setting_row(
        ctx,
        x,
        y,
        w,
        "Advanced settings",
        "Overlay settings are saved in settings.ini [overlay]. Launch overrides include PEGASUS_INQUISITOR=1 and PEGASUS_D3D12_DEBUG=1.",
        0.0,
    );
    y + 58.0
}

pub(super) fn draw_crash_doctor_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let doctor = &state.doctor;
    let diagnosis = &doctor.primary;
    let color = match diagnosis.severity {
        DiagnosisSeverity::Healthy => theme::EMERALD,
        DiagnosisSeverity::Historical | DiagnosisSeverity::Warning => theme::AMBER,
        DiagnosisSeverity::Critical => theme::CRIMSON,
    };
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        &diagnosis.title,
        "",
        if diagnosis.action.is_some() {
            204.0
        } else {
            0.0
        },
    );
    ctx.draw_text(
        &format!("{} · {}", diagnosis.severity.label(), diagnosis.code_tag),
        rect(x, y + 27.0, r.left - 12.0, y + 58.0),
        &ctx.text.caption_wrap,
        color,
    );
    if let Some(act) = diagnosis.action {
        ctx.draw_accent_button(r, act.button_label(), ActionId::RunDoctorAction(act), true);
    }
    y += 58.0;

    for (text, ink) in [
        (&diagnosis.plain_english, theme::TEXT_SECONDARY),
        (&diagnosis.recommendation, theme::GOLD_BRIGHT),
    ] {
        let h = detail_height(text, w);
        ctx.draw_text(text, rect_wh(x, y, w, h), &ctx.text.caption_wrap, ink);
        y += h + 6.0;
    }
    let evidence = if diagnosis.evidence.is_empty() {
        diagnosis.source_file.clone()
    } else {
        format!("[{}] {}", diagnosis.source_file, diagnosis.evidence)
    };
    let h = detail_height(&evidence, w);
    ctx.draw_text(
        &evidence,
        rect_wh(x, y, w, h),
        &ctx.text.mono_wrap,
        theme::TEXT_MUTED,
    );
    y += h + 12.0;

    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Safe diagnostic report",
        "Copy the diagnosis, hardware and settings with usernames and local paths removed.",
        152.0,
    );
    ctx.draw_accent_button(r, "Copy safe report", ActionId::CopySafeReport, true);
    y += 58.0;

    let stats = format!(
        "{} logs checked · {} minidumps (.dmp)",
        doctor.inspected_logs.len(),
        doctor.dmp_count
    );
    let r = setting_row(ctx, x, y, w, "Crash logs", &stats, 248.0);
    ctx.draw_button(
        rect_wh(r.left, r.top, 112.0, 34.0),
        "Check again",
        ActionId::RescanCrashLogs,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(r.right - 128.0, r.top, 128.0, 34.0),
        "Open logs folder",
        ActionId::OpenLogsFolder,
        true,
        false,
    );
    y += 58.0;

    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Clear crash history",
        "Immediately remove crashes.log from logs\\ and data\\7952987A\\. Your saves and minidumps stay in place.",
        152.0,
    );
    ctx.draw_button(r, "Clear history", ActionId::ClearCrashHistory, true, true);
    y += 58.0;

    for extra in doctor.additional.iter().take(2) {
        let r = setting_row(ctx, x, y, w, &extra.title, &extra.code_tag, 204.0);
        if let Some(act) = extra.action {
            ctx.draw_button(
                r,
                act.button_label(),
                ActionId::RunDoctorAction(act),
                true,
                false,
            );
        }
        let h = detail_height(&extra.recommendation, w);
        ctx.draw_text(
            &extra.recommendation,
            rect_wh(x, y + 52.0, w, h),
            &ctx.text.caption_wrap,
            theme::AMBER,
        );
        y += 64.0 + h;
    }

    setting_row(
        ctx,
        x,
        y,
        w,
        "Recent log excerpt",
        "Usernames and local paths are removed from this preview.",
        0.0,
    );
    y += 58.0;
    let excerpt = if doctor.raw_tail_sanitized.trim().is_empty() {
        "No logs yet. The first launch creates logs\\play.log."
    } else {
        &doctor.raw_tail_sanitized
    };
    let h = detail_height(excerpt, w);
    ctx.draw_text(
        excerpt,
        rect_wh(x, y, w, h),
        &ctx.text.mono_wrap,
        theme::TEXT_SECONDARY,
    );
    y + h
}
