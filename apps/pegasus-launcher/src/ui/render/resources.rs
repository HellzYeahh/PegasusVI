use super::*;
use crate::ui::{HyperionUiState, setup::path_label};

const ROW: f32 = 58.0;
const CONTROL: f32 = 188.0;
// Five fixed rows precede the texture controls, even during preparation.
pub(super) const BAKE_OFFSET: f32 = 5.0 * ROW;

fn progress(ctx: &DrawCtx<'_>, r: D2D_RECT_F, fraction: f32) {
    let fraction = fraction.clamp(0.0, 1.0);
    ctx.draw_progress_bar(
        rect(r.left, r.top + 13.0, r.right - 48.0, r.bottom - 13.0),
        fraction,
    );
    ctx.draw_text(
        &format!("{}%", (fraction * 100.0).floor()),
        r,
        &ctx.text.body_right,
        theme::GOLD_BRIGHT,
    );
}

fn split(r: D2D_RECT_F, left_width: f32) -> [D2D_RECT_F; 2] {
    let edge = r.left + left_width;
    [
        rect(r.left, r.top, edge, r.bottom),
        rect(edge + 8.0, r.top, r.right, r.bottom),
    ]
}

pub(super) fn draw_shaders_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Prepare shaders",
        "Build known shaders without starting the game. New scenes may still need to compile shaders.",
        CONTROL,
    );
    prepare_controls(ctx, state, r);
    y += ROW;

    let legacy = &state.prewarm;
    let current = state.prepare.progress;
    let (status, detail, fraction) = if legacy.running {
        (
            "Legacy warm-up".to_owned(),
            format!(
                "{} / {} pipelines · Game running in the background",
                legacy.compiled, legacy.total
            ),
            Some(legacy.fraction()),
        )
    } else {
        let mut detail = if state.prepare.outcome.is_some() {
            current.map(|p| p.counts()).unwrap_or_default()
        } else if state.prepare.active() {
            "Pause and Cancel take effect after the current work finishes.".into()
        } else if !state.display_has_title() {
            "Choose Locate game on the Play tab first.".into()
        } else {
            "Preparing again reuses saved work. You can pause or cancel at any time.".into()
        };
        let status = if state.hyperion.is_busy()
            && state.prepare.outcome == Some(Outcome::Ready)
            && state.prefer_play()
        {
            if !detail.is_empty() {
                detail.push_str(" · ");
            }
            detail.push_str("Play unlocks when texture preparation stops.");
            "Shaders and pipelines ready".into()
        } else {
            state.prepare_status()
        };
        (status, detail, current.and_then(|p| p.fraction()))
    };
    let r = setting_row(ctx, x, y, w, &status, &detail, CONTROL);
    if let Some(f) = fraction {
        progress(ctx, r, f);
    }
    y += ROW;

    let cache = &state.shaders;
    let title = match cache.freshness {
        CacheFreshness::WarmAndFresh => "Shader cache · Matches this version",
        CacheFreshness::StaleExeNewer => "Shader cache · Prepare again after updating",
        CacheFreshness::ColdMissing => "Shader cache · No saved pipelines",
    };
    let stats = format!(
        "{} pipelines · Last prepared {}",
        format_thousands(cache.manifest_entries),
        cache.manifest_updated.as_deref().unwrap_or("never")
    );
    let r = setting_row(ctx, x, y, w, title, &stats, 114.0);
    ctx.draw_button(
        r,
        "Refresh stats",
        ActionId::RefreshShaderStats,
        !legacy.running,
        false,
    );
    y += ROW;

    let files = match cache.cache_file_count {
        1 => "1 file".to_owned(),
        n => format!("{} files", format_thousands(n)),
    };
    let help = format!(
        "{files} · {} on disk. Clearing the cache requires rebuilding shaders.",
        format_bytes(cache.cache_total_bytes)
    );
    let r = setting_row(ctx, x, y, w, "Shader cache files", &help, 242.0);
    let [open, clear] = split(r, 104.0);
    ctx.draw_button(open, "Open folder", ActionId::OpenCacheFolder, true, false);
    let label = if state.confirm_clear_cache {
        "Confirm clear?"
    } else {
        "Clear cache"
    };
    ctx.draw_button(
        clear,
        label,
        ActionId::ClearShaderCache,
        !legacy.running,
        true,
    );
    y += ROW;

    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Legacy warm-up",
        "Use this compatibility option only if needed. It starts the game in the background.",
        CONTROL,
    );
    if legacy.running {
        ctx.draw_button(r, "Cancel warm-up", ActionId::CancelPrewarm, true, true);
    } else {
        ctx.draw_button(
            r,
            "Start warm-up",
            ActionId::StartPrewarm,
            state.display_has_title(),
            false,
        );
    }
    draw_texture_packs(ctx, state, x, y + ROW, w)
}

// A resumed job already counts skipped packs. Only the idle view uses the disk scan.
fn pack_progress(hyp: &HyperionUiState) -> (String, Option<f32>) {
    if hyp.installing_ds {
        return ("Installing DirectStorage".into(), Some(hyp.ds_progress));
    }
    if hyp.verifying {
        return ("Verifying texture packs".into(), None);
    }
    if hyp.running {
        let phase = if hyp.paused { "Paused" } else { "Building" };
        return match &hyp.last_frame {
            Some(f) if f.archives_total > 0 => (
                format!(
                    "{phase} · {} of {} packs",
                    f.archives_done, f.archives_total
                ),
                f.fraction(),
            ),
            _ => (format!("{phase} · Starting…"), None),
        };
    }
    let hs = &hyp.status;
    let badge = match hs.badge {
        PackBadge::Absent => "Optional",
        PackBadge::Partial => "Incomplete",
        PackBadge::Ready => "Textures ready",
        PackBadge::Stale => "Refresh recommended",
        PackBadge::Corrupt => "Rebuild needed",
    };
    if hs.total_archives == 0 {
        return (badge.into(), None);
    }
    (
        format!(
            "{badge} · {} of {} packs",
            hs.ready_archives, hs.total_archives
        ),
        Some(hs.ready_archives as f32 / hs.total_archives as f32),
    )
}

fn draw_texture_packs(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let hyp = &state.hyperion;
    let hs = &hyp.status;
    let disk = &hs.disk;
    let (summary, fraction) = pack_progress(hyp);
    let title = format!("Native Render Bake · {summary}");
    let detail = if hyp.running
        && let Some(f) = &hyp.last_frame
        && f.archives_total > 0
        && !f.is_terminal()
        && f.paused == hyp.paused
    {
        let archive = f
            .current_archive
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default();
        let written = DiskSpaceEstimate::format_bytes(f.bytes_written);
        format!(
            "{} texture levels · {written} written  {archive}",
            format_thousands(f.textures_done)
        )
    } else {
        hyp.status_line.clone()
    };
    let r = setting_row(ctx, x, y, w, &title, &detail, CONTROL);
    if let Some(f) = fraction {
        progress(ctx, r, f);
    }
    y += ROW;

    let help = if hyp.installing_ds {
        "Downloading Microsoft DirectStorage 1.4.0 and checking SHA-256 hashes."
    } else if hyp.running {
        "Pause and Cancel take effect after the current pack. Completed packs stay available."
    } else if hyp.verifying {
        "Checking pack headers, texture entries and hashes against the game files."
    } else if !hs.sufficient_space_for(hyp.bake_mode) {
        "Not enough free space. Change folders, free space or choose a smaller format or scope."
    } else if hyp.selected_codec_needs_dstorage() && !hyp.selected_codec_supported() {
        if hs.ds_gdeflate_ready && hyp.selected_codec == PgtxCodec::Zstd {
            "Zstd is unavailable. Install DirectStorage 1.4.0 or choose GDeflate or Zlib."
        } else {
            "Install DirectStorage 1.4.0 for this format or choose Zlib without extra software."
        }
    } else if state.game_running {
        "Close the game before building or clearing texture packs."
    } else if !state.display_has_title() {
        "Choose Locate game on the Play tab to scan and build texture packs."
    } else {
        "Build packs for faster streaming. You can play without them and resume the build later."
    };
    let r = setting_row(ctx, x, y, w, "PC texture packs", help, CONTROL);
    if hyp.running || hyp.verifying {
        let [toggle, cancel] = split(r, 98.0);
        if hyp.verifying {
            ctx.draw_button(
                toggle,
                "Verifying…",
                ActionId::HyperionStartBake,
                false,
                false,
            );
        } else {
            let label = if hyp.paused { "Resume" } else { "Pause" };
            ctx.draw_button(toggle, label, ActionId::HyperionPauseResume, true, false);
        }
        ctx.draw_button(cancel, "Cancel", ActionId::HyperionCancel, true, true);
    } else {
        let label = if hyp.bake_mode.include_pieces() && hs.can_offer_learning() {
            "Start learning"
        } else if !hs.needs_native_preparation() {
            "Run bake"
        } else if hs.badge == PackBadge::Absent {
            "Bake texture packs"
        } else {
            "Resume bake"
        };
        let enabled = state.display_has_title()
            && hs.sufficient_space_for(hyp.bake_mode)
            && hyp.selected_codec_supported()
            && !hyp.installing_ds;
        if !hs.needs_native_preparation() {
            ctx.draw_button(r, label, ActionId::HyperionStartBake, enabled, false);
        } else {
            ctx.draw_gold_button(r, label, ActionId::HyperionStartBake, enabled, false);
        }
    }
    y += ROW;

    let help = match (hyp.selected_codec, hyp.selected_level) {
        (PgtxCodec::Uncompressed, _) => "Raw packs skip compression and use the most space.",
        (_, CompressionLevel::Fastest) => "Fastest compression saves time but uses more space.",
        (_, CompressionLevel::Default) => {
            "Default compression balances build time and size. GPU formats use DirectStorage."
        }
        (_, CompressionLevel::BestRatio) => "Best ratio uses less space but takes longer to build.",
    };
    let r = setting_row(ctx, x, y, w, "Texture format", help, CONTROL);
    let codecs = [
        ("GDeflate · GPU", PgtxCodec::GDeflate),
        ("Zstd · GPU", PgtxCodec::Zstd),
        ("Zlib · No extra DLL", PgtxCodec::Zlib),
        ("Raw DMA", PgtxCodec::Uncompressed),
    ];
    picker(
        ctx,
        r,
        &codecs.map(|(name, c)| (name, ActionId::HyperionSetCodec(c), hyp.selected_codec == c)),
    );
    y += ROW;

    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Pack scope",
        "City Core skips terrain. Hot Driving focuses on frequently used city and driving textures.",
        CONTROL,
    );
    let scopes = [
        ("All packs (57)", BakeScope::All),
        ("City Core (47)", BakeScope::CityCore),
        ("Hot Driving", BakeScope::HotDriving),
    ];
    picker(
        ctx,
        r,
        &scopes.map(|(name, s)| (name, ActionId::HyperionSetScope(s), hyp.selected_scope == s)),
    );
    y += ROW;

    let pieces = &hs.pieces;
    let mut detail = format!(
        "{} · {} entries · {} on disk",
        pieces.summary(),
        format_thousands(pieces.entry_count),
        DiskSpaceEstimate::format_bytes(pieces.existing_bytes)
    );
    if pieces.staged_capture_files > 0 {
        detail.push_str(&format!(
            " · {}/{} captures covered",
            pieces.covered_capture_files, pieces.staged_capture_files
        ));
    }
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        "Bake mode · Textures + Geometry enables learning",
        &detail,
        CONTROL,
    );
    let modes = [
        (
            HyperionBakeMode::TexturesOnly.label(),
            HyperionBakeMode::TexturesOnly,
        ),
        ("Textures + Geometry", HyperionBakeMode::TexturesAndPieces),
    ];
    picker(
        ctx,
        r,
        &modes.map(|(name, m)| (name, ActionId::HyperionSetBakeMode(m), hyp.bake_mode == m)),
    );
    y += ROW;

    let (title, action) = if pieces.learning_enabled {
        (
            "Geometry learning on · Stopping keeps existing packs",
            "Stop learning",
        )
    } else {
        (
            "Geometry learning off · Record static geometry during play",
            "Start learning",
        )
    };
    let r = setting_row(ctx, x, y, w, title, LEARNING_LIMITS, CONTROL);
    ctx.draw_button(
        r,
        action,
        ActionId::HyperionSetLearning(!pieces.learning_enabled),
        !hyp.is_busy(),
        false,
    );
    y += ROW;

    let custom = state.config.configured_hyperion_packs_dir().is_some();
    let label = if custom {
        "Texture folder · Custom"
    } else {
        "Texture folder"
    };
    let path = path_label(&state.displayed_hyperion_packs_dir(), w - 300.0);
    let r = setting_row(ctx, x, y, w, label, &path, 278.0);
    let [change, rest] = split(r, 86.0);
    let [reset, open] = split(rest, 76.0);
    ctx.draw_button(
        change,
        "Change…",
        ActionId::HyperionPickFolder,
        !hyp.is_busy(),
        false,
    );
    ctx.draw_button(
        reset,
        "Default",
        ActionId::HyperionResetFolder,
        custom && !hyp.is_busy(),
        false,
    );
    ctx.draw_button(
        open,
        "Open folder",
        ActionId::HyperionOpenFolder,
        true,
        false,
    );
    y += ROW;

    let mut label = if hyp.running {
        "Pack storage at last scan".to_owned()
    } else {
        "Pack storage".to_owned()
    };
    if !hyp.running && hs.total_entries > 0 {
        label.push_str(&format!(
            " · {} texture levels indexed",
            format_thousands(hs.total_entries)
        ));
    }
    let free = disk
        .available_disk_bytes
        .map(DiskSpaceEstimate::format_bytes)
        .unwrap_or_else(|| "Unknown".into());
    let needed = hs.effective_required_bytes(hyp.bake_mode);
    let used_total = disk
        .existing_pack_bytes
        .saturating_add(hs.pieces.existing_bytes);
    let space = format!(
        "{} used · About {} more needed · {free} free",
        DiskSpaceEstimate::format_bytes(used_total),
        DiskSpaceEstimate::format_bytes(needed)
    );
    let r = setting_row(ctx, x, y, w, &label, &space, 312.0);
    let [refresh, rest] = split(r, 82.0);
    let [verify, clear] = split(rest, 72.0);
    ctx.draw_button(refresh, "Refresh", ActionId::HyperionRefresh, true, false);
    ctx.draw_button(
        verify,
        "Verify",
        ActionId::HyperionVerify,
        state.display_has_title() && !hyp.is_busy(),
        false,
    );
    let label = if hyp.confirm_clear {
        "Confirm clear packs?"
    } else {
        "Clear packs"
    };
    ctx.draw_button(
        clear,
        label,
        ActionId::HyperionClearPacks,
        hyp.can_clear() && !hyp.is_busy(),
        true,
    );
    y += ROW;

    let ready = hs.is_ds_1_4_ready();
    let help = if ready && hs.dstorage_probed {
        "GPU decoding is available for GDeflate and Zstd."
    } else if ready {
        "DirectStorage is available for GPU streaming."
    } else if hs.dstorage_ready && hs.dstorage_probed && hs.ds_gdeflate_ready {
        "GDeflate is available. Update DirectStorage to add Zstd support."
    } else {
        "Using async streaming and ReBAR. Install DirectStorage to enable GPU decoding."
    };
    let r = setting_row(ctx, x, y, w, "DirectStorage 1.4.0", help, CONTROL);
    if hyp.installing_ds {
        ctx.draw_button(r, "Cancel install", ActionId::HyperionCancel, true, true);
    } else if ready {
        ctx.draw_text("Installed", r, &ctx.text.body_right, theme::EMERALD);
    } else {
        ctx.draw_accent_button(
            r,
            "Install DirectStorage",
            ActionId::HyperionInstallDirectStorage,
            !hyp.is_busy(),
        );
    }
    y + ROW
}

pub(super) fn draw_updates_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let updates = &state.updates;
    let busy = updates.checking || updates.downloading;
    let latest = state.latest_release();
    let newer =
        latest.is_some_and(|r| updater::is_newer_version(&r.tag_name, pegasus_core::VERSION));
    let title = format!("PegasusVI v{} · Installed", pegasus_core::VERSION);
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        &title,
        "GTAHub checks run only on request. No background telemetry.",
        CONTROL,
    );
    let check = if updates.checking {
        "Checking GTAHub…"
    } else {
        "Check for updates"
    };
    ctx.draw_gold_button(r, check, ActionId::CheckUpdates, !busy, false);
    y += ROW;

    let version = match latest {
        Some(r) if newer => {
            let date = r
                .published_at
                .get(..10)
                .map(|d| format!(" · {d}"))
                .unwrap_or_default();
            format!("Update available · {}{date} · {}", r.tag_name, r.title)
        }
        Some(r) => format!("Up to date · Latest on GTAHub is {}", r.tag_name),
        None => "Core update · PegasusVI releases".to_owned(),
    };
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        &version,
        "PegasusVI checks the SHA-256 hash of every update and graphics pack before installing it.",
        CONTROL,
    );
    let available = newer && latest.is_some_and(|r| r.core_zip_asset().is_some());
    ctx.draw_accent_button(
        r,
        "Install verified update",
        ActionId::InstallLatestRelease,
        !busy && available,
    );
    y += ROW;

    let mut title = if updates.last_error.is_some() {
        "Update failed"
    } else {
        "Update status"
    }
    .to_owned();
    if !busy && let Some(last) = &updates.latest_checked_display {
        title.push_str(&format!(" · Last checked {last}"));
    }
    let r = setting_row(ctx, x, y, w, &title, "", if busy { 288.0 } else { CONTROL });
    let col = if updates.last_error.is_some() {
        theme::CRIMSON
    } else {
        theme::TEXT_SECONDARY
    };
    let status = updates
        .last_error
        .as_deref()
        .unwrap_or(&updates.status_line);
    let text_w = r.left - x - 18.0;
    let h = text_height(status, text_w);
    ctx.draw_text(
        status,
        rect_wh(x, y + 27.0, text_w, h),
        &ctx.text.caption_wrap,
        col,
    );
    if busy {
        let [bar, cancel] = split(r, CONTROL);
        progress(ctx, bar, updates.progress);
        ctx.draw_button(cancel, "Cancel", ActionId::CancelUpdateJob, true, true);
    } else if updates.progress > 0.0 {
        progress(ctx, r, updates.progress);
    }
    y += (h + 32.0).max(ROW);

    let packs = match state.hardware.gpu_vendor {
        GpuVendor::Amd => [
            Pack::AmdFsr,
            Pack::IntelXess,
            Pack::SrFg,
            Pack::Rr,
            Pack::Nr,
        ],
        GpuVendor::Intel | GpuVendor::Other(_) => [
            Pack::IntelXess,
            Pack::AmdFsr,
            Pack::SrFg,
            Pack::Rr,
            Pack::Nr,
        ],
        GpuVendor::Nvidia => Pack::ALL,
    };
    for pack in packs {
        let (installed, action, description) = match pack {
            Pack::AmdFsr => (
                updates.has_amd_fsr,
                ActionId::InstallAmdFsr,
                "FidelityFX upscaling and frame generation",
            ),
            Pack::IntelXess => (
                updates.has_intel_xess,
                ActionId::InstallIntelXess,
                "Upscaling, frame generation and low latency",
            ),
            Pack::SrFg => (
                updates.has_dlss_srfg,
                ActionId::InstallDlssSrFg,
                "Super Resolution and frame generation",
            ),
            Pack::Rr => (
                updates.has_dlss_rr,
                ActionId::InstallDlssRr,
                "Ray reconstruction · nvngx_dlssd.dll",
            ),
            Pack::Nr => (
                updates.has_dlss_nr,
                ActionId::InstallDlssNr,
                "Neural rendering · nvngx_dlssnr.dll",
            ),
        };
        let asset = latest.and_then(|r| r.pack_asset(pack));
        let unavailable = latest.is_some() && asset.is_none();
        let status = if installed {
            "Installed"
        } else if unavailable {
            "Not published"
        } else if pack == packs[0] {
            "Recommended"
        } else {
            "Optional"
        };
        let title = format!("{} · {status}", pack.display_name());
        let mut help = format!(r"{description} · bin\{}", pack.subdir());
        if let Some(a) = asset {
            help.push_str(&format!(" · {}", format_bytes(a.size)));
        }
        let label = if unavailable {
            "Unavailable"
        } else if installed {
            "Update pack"
        } else {
            "Install pack"
        };
        let r = setting_row(ctx, x, y, w, &title, &help, 136.0);
        ctx.draw_button(r, label, action, !busy && !unavailable, false);
        y += ROW;
    }

    let label = if updates.snapshots.is_empty() {
        "Rollback · No snapshots yet"
    } else {
        "Rollback snapshots"
    };
    let r = setting_row(
        ctx,
        x,
        y,
        w,
        label,
        "Save this version now or use the automatic snapshot made before each core update.",
        270.0,
    );
    let [create, open] = split(r, 146.0);
    ctx.draw_button(
        create,
        "Create snapshot",
        ActionId::CreateRollbackSnapshot,
        !busy,
        false,
    );
    ctx.draw_button(
        open,
        "Open folder",
        ActionId::OpenRollbackFolder,
        true,
        false,
    );
    y += ROW;

    for (idx, snap) in updates.snapshots.iter().enumerate() {
        let help = format!(
            "{} files · {} · {}",
            snap.file_count,
            format_bytes(snap.total_bytes),
            snap.created_display
        );
        let r = setting_row(ctx, x, y, w, &snap.id, &help, 136.0);
        ctx.draw_button(r, "Roll back", ActionId::RestoreSnapshot(idx), !busy, false);
        y += ROW;
    }

    let notes = latest
        .map(|r| r.body.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("Check for updates to see release notes, download links and SHA-256 checksums.");
    setting_row(ctx, x, y, w, "Release notes", "", 0.0);
    let h = text_height(notes, w);
    ctx.draw_text(
        notes,
        rect_wh(x, y + 27.0, w, h),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );
    y + h + 40.0
}

// Let multiline release notes and errors scroll with the page at narrow widths.
fn text_height(text: &str, w: f32) -> f32 {
    let columns = (w / 7.0).max(1.0) as usize;
    let lines: usize = text
        .lines()
        .map(|line| line.len().div_ceil(columns).max(1))
        .sum();
    16.0 * lines.max(1) as f32
}
