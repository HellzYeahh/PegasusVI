//! Easy Setup and the shared save confirmation screen, in device-independent pixels.
use std::path::Path;

use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F;

use super::widgets::{DrawCtx, rect, rect_wh};
use super::{ActionId, LauncherState, ToastTone};
use crate::hardware::GpuVendor;
use crate::health::{DlssFiles, FsrFiles, XessFiles};
use crate::hyperion::{self, DiskSpaceEstimate};
use crate::runtime::format_bytes;
use crate::saves_mods::MigrationPreview;
use crate::theme;
use crate::updater::dlss_packs::Pack;

pub(super) struct UpscalerStepPlan {
    pub ready: bool,
    pub title: &'static str,
    pub detail: &'static str,
    pub note: &'static str,
    pub button_label: &'static str,
    pub packs: &'static [Pack],
}

pub(super) fn upscaler_step_plan(
    vendor: GpuVendor,
    dlss: DlssFiles,
    fsr: FsrFiles,
    xess: XessFiles,
    downloading: bool,
) -> UpscalerStepPlan {
    match vendor {
        GpuVendor::Nvidia => {
            if dlss.core_bundled_ready() && dlss.nr {
                UpscalerStepPlan {
                    ready: true,
                    title: "NVIDIA DLSS   ·   Ready",
                    detail: "NVIDIA DLSS (SR + FG + RR + DLSS 5 NR) Included — Ready",
                    note: "All NVIDIA NGX libraries verified in bin\\dlss\\. Click to update or repair.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Update / repair"
                    },
                    packs: &Pack::DLSS,
                }
            } else if dlss.core_bundled_ready() {
                UpscalerStepPlan {
                    ready: true,
                    title: "NVIDIA DLSS   ·   Included",
                    detail: "NVIDIA DLSS (SR + FG + RR) Included — Ready",
                    note: "Bundled with Core — no download needed. Optional: add DLSS 5 Neural Rendering.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Install DLSS 5 NR"
                    },
                    packs: &[Pack::Nr],
                }
            } else {
                UpscalerStepPlan {
                    ready: false,
                    title: "NVIDIA DLSS   ·   Optional",
                    detail: "Get the latest verified SR + FG, RR and DLSS 5 NR packs when available.",
                    note: "Installs SHA-256 verified NVIDIA NGX DLLs into bin\\dlss\\.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Install DLSS"
                    },
                    packs: &Pack::DLSS,
                }
            }
        }
        GpuVendor::Amd => {
            if fsr.complete() {
                UpscalerStepPlan {
                    ready: true,
                    title: "AMD FSR 3.1/4   ·   Ready",
                    detail: "AMD FSR 3.1/4 Ready",
                    note: "FidelityFX Loader, Upscaler & Frame Gen verified in bin\\fsr\\.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Reinstall FSR"
                    },
                    packs: &[Pack::AmdFsr],
                }
            } else {
                UpscalerStepPlan {
                    ready: false,
                    title: "AMD FSR 3.1/4 + FG   ·   Recommended",
                    detail: "1-click install official AMD FSR pack (optional-amd-fsr.zip).",
                    note: "Installs SHA-256 verified FidelityFX DX12 DLLs into bin\\fsr\\.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Install AMD FSR"
                    },
                    packs: &[Pack::AmdFsr],
                }
            }
        }
        GpuVendor::Intel | GpuVendor::Other(_) => {
            if xess.complete() {
                UpscalerStepPlan {
                    ready: true,
                    title: "Intel XeSS 3.0.2   ·   Ready",
                    detail: "Intel XeSS 3.0.2 Ready",
                    note: "XeSS Super Resolution, Frame Gen & XeLL verified in bin\\xess\\.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Reinstall XeSS"
                    },
                    packs: &[Pack::IntelXess],
                }
            } else {
                UpscalerStepPlan {
                    ready: false,
                    title: "Intel XeSS 3.0.2   ·   Recommended",
                    detail: "1-click install official Intel XeSS pack (optional-intel-xess.zip).",
                    note: "Installs SHA-256 verified XeSS SR + FG + XeLL DLLs into bin\\xess\\.",
                    button_label: if downloading {
                        "Cancel download"
                    } else {
                        "Install Intel XeSS"
                    },
                    packs: &[Pack::IntelXess],
                }
            }
        }
    }
}

const FILES_PER_PAGE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Skip,
    Finish,
    Prepare,
    Install,
    Cancel,
    Back,
    ViewFiles,
    Previous,
    Next,
    Confirm,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Job {
    Preview,
    Import,
    Download,
    Cancelling,
}

#[derive(Default)]
pub struct Setup {
    pub open: bool,
    pub preview: Option<MigrationPreview>,
    pub file_page: Option<usize>,
    pub job: Option<Job>,
    pub progress: f32,
    pub focus: Option<ActionId>,
}

impl Setup {
    pub fn visible(&self) -> bool {
        self.open || self.job.is_some() || self.preview.is_some()
    }

    /// Keep the selected, hashed preview alive until the player leaves the summary.
    pub fn browse_files(&mut self, action: Action) {
        if !self.allows(&ActionId::Setup(action)) {
            return;
        }
        self.file_page = match action {
            Action::ViewFiles => Some(0),
            Action::Next => self.file_page.map(|p| p + 1),
            Action::Previous => self.file_page.map(|p| p - 1),
            Action::Back => None,
            _ => return,
        };
    }

    /// Apply the same boundaries to keyboard input, delayed clicks and the visible controls.
    pub fn allows(&self, action: &ActionId) -> bool {
        if let Some(job) = self.job {
            return job == Job::Download && *action == ActionId::Setup(Action::Cancel);
        }
        if let Some(p) = &self.preview {
            if let Some(page) = self.file_page {
                return match action {
                    ActionId::Setup(Action::Back) => true,
                    ActionId::Setup(Action::Previous) => page > 0,
                    ActionId::Setup(Action::Next) => {
                        page + 1 < p.file_count.div_ceil(FILES_PER_PAGE)
                    }
                    _ => false,
                };
            }
            return matches!(
                action,
                ActionId::Setup(Action::Back | Action::ViewFiles | Action::Confirm)
            );
        }
        if self.open {
            return matches!(
                action,
                ActionId::LocateGame
                    | ActionId::PickAndMigrateSaves
                    | ActionId::PromptNativeRenderBake
                    | ActionId::Setup(
                        Action::Install | Action::Finish | Action::Skip | Action::Prepare
                    )
            );
        }
        !matches!(action, ActionId::Setup(_))
    }
}

// Consolas at 11.5 DIP, reserving two cells for wide fallback glyphs.
fn cells(c: char) -> usize {
    if c.is_ascii() { 1 } else { 2 }
}

// Preserve both the drive and the final directories when a long path would trim to a
// common prefix. DirectWrite also clips and trims unusually wide glyphs.
pub(super) fn path_label(path: &Path, width: f32) -> String {
    let value = path.to_string_lossy();
    let text = value.strip_prefix(r"\\?\").unwrap_or(&value);
    let limit = (width / 7.0) as usize;
    if text.chars().map(cells).sum::<usize>() <= limit || limit < 12 {
        return text.to_owned();
    }
    let mut head = (limit - 4) / 3;
    let mut tail = limit - 4 - head;
    let start: String = text
        .chars()
        .take_while(|c| {
            if head < cells(*c) {
                return false;
            }
            head -= cells(*c);
            true
        })
        .collect();
    let mut offset = text.len();
    for (i, c) in text.char_indices().rev() {
        if tail < cells(c) {
            break;
        }
        tail -= cells(c);
        offset = i;
    }
    format!("{start} … {}", &text[offset..])
}

fn draw_files(ctx: &mut DrawCtx<'_>, plan: &MigrationPreview, page: usize, area: D2D_RECT_F) {
    let left = area.left;
    let right = area.right;
    let button_y = area.bottom - 40.0;
    let table = rect(left, area.top, right, area.bottom - 104.0);
    let row_h = (table.bottom - table.top - 32.0) / FILES_PER_PAGE as f32;
    ctx.fill_rounded(table, 8.0, theme::CARD_INSET);
    ctx.draw_text(
        "FILE IN SOURCE FOLDER",
        rect_wh(left + 18.0, table.top, 232.0, 32.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_text(
        "SIZE",
        rect(right - 120.0, table.top, right - 18.0, table.top + 32.0),
        &ctx.text.body_right,
        theme::GOLD,
    );
    let entries = plan.file_list();
    let start = page * FILES_PER_PAGE;
    for (i, (path, bytes)) in entries.iter().skip(start).take(FILES_PER_PAGE).enumerate() {
        let top = table.top + 32.0 + i as f32 * row_h;
        ctx.line(
            left + 16.0,
            top,
            right - 16.0,
            top,
            theme::BORDER_SUBTLE,
            1.0,
        );
        let name = rect(left + 18.0, top, right - 236.0, top + row_h);
        // Wrap long relative names explicitly so even a single unbroken filename
        // can use both lines, with no collision with the size column.
        let width = name.right - name.left;
        let label = path_label(
            path,
            if row_h >= 36.0 {
                (width - 12.0) * 2.0
            } else {
                width
            },
        );
        let mut used = 0;
        let split = label.char_indices().find(|(_, c)| {
            used += cells(*c);
            used > (width / 7.0) as usize
        });
        if let Some((i, _)) = split {
            let mid = top + row_h / 2.0;
            ctx.draw_text(
                &label[..i],
                rect(name.left, mid - 17.0, name.right, mid),
                &ctx.text.mono_line,
                theme::TEXT_PRIMARY,
            );
            ctx.draw_text(
                &label[i..],
                rect(name.left, mid, name.right, mid + 17.0),
                &ctx.text.mono_line,
                theme::TEXT_PRIMARY,
            );
        } else {
            ctx.draw_text(&label, name, &ctx.text.mono_line, theme::TEXT_PRIMARY);
        }
        let size = if *bytes < 1024 {
            format_bytes(*bytes)
        } else {
            format!(
                "{}  ·  {} B",
                format_bytes(*bytes),
                super::render::format_thousands(*bytes)
            )
        };
        ctx.draw_text(
            &size,
            rect(right - 224.0, top, right - 18.0, top + row_h),
            &ctx.text.body_right,
            theme::TEXT_SECONDARY,
        );
    }
    ctx.draw_button(
        rect_wh(left, button_y, 148.0, 40.0),
        "Back to review",
        ActionId::Setup(Action::Back),
        true,
        false,
    );
    let pages = entries.len().div_ceil(FILES_PER_PAGE);
    if pages > 1 {
        ctx.draw_button(
            rect_wh(right - 366.0, button_y, 112.0, 40.0),
            "Previous",
            ActionId::Setup(Action::Previous),
            page > 0,
            false,
        );
        ctx.draw_text(
            &format!("Page {} of {pages}", page + 1),
            rect_wh(right - 254.0, button_y, 142.0, 40.0),
            &ctx.text.body_center,
            theme::TEXT_PRIMARY,
        );
        ctx.draw_button(
            rect_wh(right - 112.0, button_y, 112.0, 40.0),
            "Next",
            ActionId::Setup(Action::Next),
            page + 1 < pages,
            false,
        );
    }
}

pub(super) fn draw(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32, height: f32) {
    let setup = &state.setup;
    let review = setup.preview.is_some() || !setup.open;
    let idle = setup.job.is_none();
    let w = (width - 32.0).min(928.0);
    let h = (height - 24.0).min(620.0);
    let x = ((width - w) / 2.0).round();
    let y = ((height - h) / 2.0).round();
    let left = x + 24.0;
    let right = x + w - 24.0;
    let bottom = y + h - 20.0;

    ctx.draw_card(rect_wh(x, y, w, h), true);
    let heading_x = left + 68.0 + 10.0 * ctx.motion.remaining();
    ctx.draw_logo(left, y + 21.0, 52.0);
    ctx.draw_text(
        "PEGASUS VI",
        rect_wh(heading_x, y + 19.0, 165.0, 19.0),
        &ctx.text.section_hdr,
        theme::GOLD_BRIGHT,
    );
    ctx.draw_text(
        if setup.file_page.is_some() {
            "Files to import"
        } else if review {
            "Review save import"
        } else {
            "Easy Setup"
        },
        rect_wh(heading_x, y + 39.0, w - 320.0, 30.0),
        &ctx.text.page_title,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_pill(
        rect_wh(right - 138.0, y + 33.0, 138.0, 25.0),
        if review {
            "SAVE MIGRATION"
        } else {
            "GETTING STARTED"
        },
        theme::GOLD_WASH,
        theme::GOLD_DIM,
        theme::GOLD_BRIGHT,
    );

    ctx.line(left, y + 81.5, right, y + 81.5, theme::BORDER_SUBTLE, 1.0);
    let top = y + 92.0;
    let status_y = bottom - 94.0;
    let row_h = ((status_y - top - 24.0) / 3.0).floor();
    let button_y = bottom - 40.0;
    let mut notice = state.toast_text.clone();
    if let (Some(p), Some(page)) = (&setup.preview, setup.file_page) {
        draw_files(ctx, p, page, rect(left, top, right, bottom));
        notice = format!(
            "{} files  ·  {} total  ·  Return to review to confirm the import.",
            p.file_count,
            format_bytes(p.total_bytes)
        );
    } else if let Some(p) = setup.preview.as_ref() {
        let rows = [
            (
                "IMPORT FROM",
                Some(&p.source_dir),
                format!(
                    "{} files  ·  {}  ·  Source stays unchanged",
                    p.file_count,
                    format_bytes(p.total_bytes)
                ),
            ),
            (
                "DESTINATION",
                Some(&p.target_dir),
                "Matching save slots will be replaced. Other slots stay.".to_owned(),
            ),
            (
                "BACKUP",
                p.backup_dir.as_ref(),
                if p.backup_dir.is_some() {
                    "Current saves will be backed up and verified before import."
                } else {
                    "There are no current saves to back up."
                }
                .to_owned(),
            ),
        ];
        for (i, (label, path, description)) in rows.into_iter().enumerate() {
            let r = rect_wh(left, top + (row_h + 10.0) * i as f32, right - left, row_h);
            ctx.fill_rounded(r, 8.0, theme::CARD_INSET);
            let tx = left + 18.0;
            let tw = right - tx - 18.0;
            let cy = (r.top + r.bottom) / 2.0;
            ctx.draw_text(
                label,
                rect_wh(tx, cy - 30.0, tw, 17.0),
                &ctx.text.section_hdr,
                theme::GOLD,
            );
            ctx.draw_text(
                &description,
                rect_wh(tx, cy - 11.0, tw, 21.0),
                &ctx.text.body_semi,
                theme::TEXT_PRIMARY,
            );
            if let Some(path) = path {
                ctx.draw_text(
                    &path_label(path, tw),
                    rect_wh(tx, cy + 11.0, tw, 18.0),
                    &ctx.text.mono_line,
                    theme::TEXT_SECONDARY,
                );
            }
        }
        ctx.draw_button(
            rect_wh(left, button_y, 126.0, 40.0),
            "Back",
            ActionId::Setup(Action::Back),
            true,
            false,
        );
        ctx.draw_button(
            rect_wh(left + 138.0, button_y, 134.0, 40.0),
            "View files",
            ActionId::Setup(Action::ViewFiles),
            true,
            false,
        );
        ctx.draw_gold_button(
            rect_wh(right - 202.0, button_y, 202.0, 40.0),
            "CONFIRM IMPORT",
            ActionId::Setup(Action::Confirm),
            true,
            false,
        );
    } else if !review {
        let located = state.display_has_title();
        let download = matches!(setup.job, Some(Job::Download | Job::Cancelling));
        let game = state.displayed_game_dir().filter(|_| located);
        let save_note = if state.saves.file_count == 0 {
            "No local saves yet. Review the files before importing.".to_owned()
        } else {
            format!(
                "{} local files  ·  {}  ·  Backup before import",
                state.saves.file_count,
                format_bytes(state.saves.total_bytes)
            )
        };
        let upscaler_plan = upscaler_step_plan(
            state.hardware.gpu_vendor,
            state.health.dlss,
            state.health.fsr,
            state.health.xess,
            download,
        );
        let hs = &state.hyperion.status;
        let rec_codec = hyperion::default_native_bake_codec(hs);
        let rec_label = match rec_codec {
            pegasus_hyperion::PgtxCodec::Zstd => "DirectStorage 1.4.0 GPU Zstd",
            pegasus_hyperion::PgtxCodec::GDeflate => "DirectStorage GPU GDeflate",
            pegasus_hyperion::PgtxCodec::Zlib => "Zlib (No DLL)",
            pegasus_hyperion::PgtxCodec::Uncompressed => "Raw DMA",
        };
        let bake_ready = !hs.needs_native_preparation();
        let bake_est = hyperion::estimate_required_bytes(hs.disk.remaining_source_bytes, rec_codec);
        let native_summary = hs.native_summary();
        let bake_note = if hs.textures_ready() {
            "Textures + Geometry learns during play. Manage learning in Prepare Game.".to_owned()
        } else if bake_est > 0 {
            format!(
                "About {} ({rec_label}) · Optional geometry learning uses extra cache space.",
                DiskSpaceEstimate::format_bytes(bake_est),
            )
        } else {
            format!("{rec_label}  ·  Keeps your original game files intact. You can resume later.")
        };
        let step_gap = 8.0;
        let step_row_h = ((status_y - top - 8.0 - 3.0 * step_gap) / 4.0).floor();
        let rows = [
            (
                "01",
                "Game location",
                if located {
                    "Game found. Choose Prepare Game to finish setup and build shaders."
                } else {
                    "Select game_scarlett_master.exe to enable Play and Full Native Prepare."
                },
                "",
                if located {
                    "Change location"
                } else {
                    "Locate game"
                },
                ActionId::LocateGame,
                located,
                false,
            ),
            (
                "02",
                upscaler_plan.title,
                upscaler_plan.detail,
                upscaler_plan.note,
                upscaler_plan.button_label,
                ActionId::Setup(if download {
                    Action::Cancel
                } else {
                    Action::Install
                }),
                upscaler_plan.ready,
                false,
            ),
            (
                "03",
                "Bring your saves   ·   Optional",
                "Choose an older PegasusVI build or its saves folder.",
                &save_note,
                "Choose folder",
                ActionId::PickAndMigrateSaves,
                false,
                false,
            ),
            (
                "04",
                "Native preparation   ·   Optional",
                if hs.textures_ready() {
                    &native_summary
                } else {
                    "Build textures and optionally learn static geometry during play."
                },
                &bake_note,
                if bake_ready {
                    "Bake options"
                } else {
                    hs.native_label()
                },
                ActionId::PromptNativeRenderBake,
                bake_ready && !hs.pieces.failed(),
                true,
            ),
        ];
        for (i, (number, title, detail, note, label, action, ready, accent)) in
            rows.into_iter().enumerate()
        {
            let r = rect_wh(
                left,
                top + (step_row_h + step_gap) * i as f32,
                right - left,
                step_row_h,
            );
            let cy = (r.top + r.bottom) / 2.0;
            ctx.fill_rounded(r, 8.0, theme::CARD_INSET);
            if ready {
                ctx.draw_text(
                    number,
                    rect_wh(left + 18.0, cy - 22.0, 32.0, 24.0),
                    &ctx.text.cta_center,
                    theme::EMERALD,
                );
                let cx = left + 34.0;
                let chk_y = cy + 12.0;
                ctx.line(cx - 4.5, chk_y, cx - 1.0, chk_y + 3.5, theme::EMERALD, 1.8);
                ctx.line(
                    cx - 1.0,
                    chk_y + 3.5,
                    cx + 5.0,
                    chk_y - 3.5,
                    theme::EMERALD,
                    1.8,
                );
            } else {
                ctx.draw_text(
                    number,
                    rect_wh(left + 18.0, cy - 15.0, 32.0, 30.0),
                    &ctx.text.cta_center,
                    theme::GOLD_BRIGHT,
                );
            }
            ctx.line(
                left + 56.5,
                cy - 22.0,
                left + 56.5,
                cy + 22.0,
                theme::BORDER_SUBTLE,
                1.0,
            );
            let tx = left + 74.0;
            let tw = right - 198.0 - tx;
            ctx.draw_text(
                title,
                rect_wh(tx, cy - 31.0, tw, 21.0),
                &ctx.text.card_title,
                theme::TEXT_PRIMARY,
            );
            ctx.draw_text(
                detail,
                rect_wh(tx, cy - 7.0, tw, 18.0),
                &ctx.text.body_semi,
                if ready {
                    theme::EMERALD
                } else {
                    theme::TEXT_SECONDARY
                },
            );
            if i == 0 {
                if let Some(dir) = game {
                    ctx.draw_text(
                        &path_label(dir, tw),
                        rect_wh(tx, cy + 12.0, tw, 18.0),
                        &ctx.text.mono_line,
                        theme::TEXT_SECONDARY,
                    );
                }
            } else {
                ctx.draw_text(
                    note,
                    rect_wh(tx, cy + 12.0, tw, 18.0),
                    &ctx.text.caption,
                    theme::TEXT_SECONDARY,
                );
            }
            let enabled = setup.allows(&action);
            let btn_rect = rect_wh(right - 180.0, cy - 18.0, 162.0, 36.0);
            if accent && !bake_ready {
                ctx.draw_accent_button(btn_rect, label, action, enabled);
            } else {
                ctx.draw_button(btn_rect, label, action, enabled, false);
            }
        }
        ctx.draw_button(
            rect_wh(left, button_y, 126.0, 40.0),
            "Skip setup",
            ActionId::Setup(Action::Skip),
            idle,
            false,
        );
        ctx.draw_button(
            rect_wh(right - 344.0, button_y, 134.0, 40.0),
            "Finish",
            ActionId::Setup(Action::Finish),
            idle,
            false,
        );
        ctx.draw_gold_button(
            rect_wh(right - 198.0, button_y, 198.0, 40.0),
            "PREPARE GAME",
            ActionId::Setup(Action::Prepare),
            idle && located,
            false,
        );
    } else {
        ctx.draw_text(
            if setup.job == Some(Job::Import) {
                "Importing saves…"
            } else {
                "Checking save files…"
            },
            rect(left, top, right, status_y),
            &ctx.text.body_center,
            theme::TEXT_PRIMARY,
        );
    }

    let color = match state.toast_tone {
        ToastTone::Success => theme::EMERALD,
        ToastTone::Warning | ToastTone::Error => theme::AMBER,
        ToastTone::Info => theme::GOLD,
    };
    ctx.fill_circle(left + 6.0, status_y + 20.0, 4.0, color);
    ctx.draw_text(
        &notice,
        rect(left + 20.0, status_y + 8.0, right, status_y + 42.0),
        &ctx.text.body_wrap,
        theme::TEXT_PRIMARY,
    );
    let progress = rect(left, button_y - 10.0, right, button_y - 6.0);
    if matches!(setup.job, Some(Job::Download | Job::Cancelling)) {
        ctx.draw_progress_bar(progress, setup.progress);
    }
    if let Some(hit) = ctx
        .hits
        .iter()
        .find(|hit| hit.enabled && Some(&hit.action) == setup.focus.as_ref())
    {
        let r = hit.rect;
        ctx.stroke_rounded(
            rect(r.left - 3.0, r.top - 3.0, r.right + 3.0, r.bottom + 3.0),
            9.0,
            theme::GOLD,
            1.5,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modal_excludes_launch_and_stale_actions() {
        let mut setup = Setup::default();
        assert!(!setup.allows(&ActionId::Setup(Action::Install)));
        setup.open = true;
        assert!(setup.allows(&ActionId::Setup(Action::Install)));
        assert!(setup.allows(&ActionId::PromptNativeRenderBake));
        assert!(!setup.allows(&ActionId::Setup(Action::Confirm)));
        for job in [Job::Download, Job::Cancelling, Job::Import, Job::Preview] {
            setup.job = Some(job);
            for a in [
                ActionId::LaunchGame,
                ActionId::StartPrewarm,
                ActionId::CheckUpdates,
                ActionId::PickAndMigrateSaves,
                ActionId::PromptNativeRenderBake,
                ActionId::Setup(Action::Confirm),
                ActionId::Setup(Action::Skip),
                ActionId::Setup(Action::Install),
            ] {
                assert!(!setup.allows(&a));
            }
            assert_eq!(
                setup.allows(&ActionId::Setup(Action::Cancel)),
                job == Job::Download
            );
        }
    }

    #[test]
    fn path_keeps_drive_and_destination_for_long_unicode_names() {
        let path = format!(
            r"<drive>\Builds\{}\data\7952987A\saves",
            "日本語🎮".repeat(100)
        );
        let label = path_label(Path::new(&path), 490.0);
        assert!(label.starts_with(r"<drive>\Builds\"));
        assert!(label.ends_with(r"\7952987A\saves"));
        assert!(label.chars().count() < 70);
        assert!(label.contains(" … "));
    }

    #[test]
    fn step_two_routes_nvidia_bundled_amd_fsr_and_intel_xess_cleanly() {
        let empty_dlss = DlssFiles::default();
        let bundled_dlss = DlssFiles {
            sr: true,
            fg: true,
            rr: true,
            nr: false,
        };
        let full_dlss = DlssFiles {
            nr: true,
            ..bundled_dlss
        };
        let empty_fsr = FsrFiles::default();
        let full_fsr = FsrFiles {
            loader: true,
            upscaler: true,
            fg: true,
        };
        let empty_xess = XessFiles::default();
        let full_xess = XessFiles {
            sr: true,
            fg: true,
            xell: true,
        };

        // NVIDIA with Core-bundled DLSS SR + FG + RR: ready immediately, offers optional DLSS 5 NR.
        let nv_bundled = upscaler_step_plan(
            GpuVendor::Nvidia,
            bundled_dlss,
            empty_fsr,
            empty_xess,
            false,
        );
        assert!(nv_bundled.ready);
        assert_eq!(
            nv_bundled.detail,
            "NVIDIA DLSS (SR + FG + RR) Included — Ready"
        );
        assert_eq!(nv_bundled.button_label, "Install DLSS 5 NR");
        assert_eq!(nv_bundled.packs, &[Pack::Nr]);

        // NVIDIA with full DLSS + NR: ready, offers update/repair.
        let nv_full =
            upscaler_step_plan(GpuVendor::Nvidia, full_dlss, empty_fsr, empty_xess, false);
        assert!(nv_full.ready);
        assert!(nv_full.detail.contains("DLSS 5 NR"));

        // NVIDIA missing DLSS DLLs: offers full DLSS pack repair.
        let nv_missing =
            upscaler_step_plan(GpuVendor::Nvidia, empty_dlss, empty_fsr, empty_xess, false);
        assert!(!nv_missing.ready);
        assert!(nv_missing.detail.contains("DLSS 5 NR"));
        assert_eq!(nv_missing.packs, &Pack::DLSS);

        // AMD without FSR: recommends 1-click AMD FSR pack.
        let amd_missing =
            upscaler_step_plan(GpuVendor::Amd, bundled_dlss, empty_fsr, empty_xess, false);
        assert!(!amd_missing.ready);
        assert!(amd_missing.detail.contains("optional-amd-fsr.zip"));
        assert_eq!(amd_missing.button_label, "Install AMD FSR");
        assert_eq!(amd_missing.packs, &[Pack::AmdFsr]);

        // AMD with FSR installed: ready.
        let amd_ready = upscaler_step_plan(GpuVendor::Amd, empty_dlss, full_fsr, empty_xess, false);
        assert!(amd_ready.ready);
        assert_eq!(amd_ready.detail, "AMD FSR 3.1/4 Ready");

        // Intel & Other without XeSS: recommends 1-click Intel XeSS pack.
        for vendor in [GpuVendor::Intel, GpuVendor::Other(0)] {
            let intel_missing =
                upscaler_step_plan(vendor, bundled_dlss, empty_fsr, empty_xess, false);
            assert!(!intel_missing.ready);
            assert!(intel_missing.detail.contains("optional-intel-xess.zip"));
            assert_eq!(intel_missing.button_label, "Install Intel XeSS");
            assert_eq!(intel_missing.packs, &[Pack::IntelXess]);

            let intel_ready = upscaler_step_plan(vendor, empty_dlss, empty_fsr, full_xess, false);
            assert!(intel_ready.ready);
            assert_eq!(intel_ready.detail, "Intel XeSS 3.0.2 Ready");
        }
    }
}
