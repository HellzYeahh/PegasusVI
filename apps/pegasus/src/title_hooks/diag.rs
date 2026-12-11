//! Diagnostics-only title hooks for mip-streaming decision counters and speech
//! routing instrumentation (`--features diagnostics`).

use std::collections::HashMap;
use std::sync::Mutex;

use pegasus_game::hooks::Function as TitleFn;
use pegasus_hle::texevents::mips as hle_diag_mips;

use crate::title_mem::{TitleImage, TrampolineSlot, unpoison_mutex};

// === Mip Streaming Decision Counters ===

static MIP_ORIGS: [TrampolineSlot; 7] = [const { TrampolineSlot::empty() }; 7];

extern "system" fn diag_mip_add_entry(job: u64, texinfo: u64, target: u64, prio: u64) -> u64 {
    // SAFETY: Matches 4-arg `tex_mip_job_add_entry_q`.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { MIP_ORIGS[0].load_fn() };
    let was_queued = hle_diag_mips::queued(texinfo as usize);
    let ret_code = orig(job, texinfo, target, prio);
    hle_diag_mips::asked(texinfo as usize, target as u8, was_queued, ret_code as u32);
    ret_code
}

extern "system" fn diag_mip_eligible(
    class_id: u64,
    slot_id: u64,
    job_ptr: u64,
    target_lvl: u64,
    force: u64,
) -> u64 {
    // SAFETY: Matches 5-arg `tex_mip_request_eligible_q`.
    let orig: extern "system" fn(u64, u64, u64, u64, u64) -> u64 =
        unsafe { MIP_ORIGS[1].load_fn() };
    let ret_val = orig(class_id, slot_id, job_ptr, target_lvl, force);
    hle_diag_mips::eligible(
        class_id as u32,
        slot_id as u16,
        job_ptr as usize,
        target_lvl as u8,
        (force as u8) != 0,
        (ret_val as u8) != 0,
    );
    ret_val
}

extern "system" fn diag_mip_lower_caps(saved_ptr: u64, shortfall: u64, lo: u64, hi: u64) -> u64 {
    // SAFETY: Matches 4-arg `tex_stream_budget_lower_caps`.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { MIP_ORIGS[2].load_fn() };
    let read_saved = || -> i64 {
        if saved_ptr == 0 {
            0
        } else {
            // SAFETY: Title `i64` accumulator remains live across call.
            unsafe { TitleImage::read::<i64>(saved_ptr as usize) }
        }
    };
    let prev = read_saved();
    let ret_val = orig(saved_ptr, shortfall, lo, hi);
    hle_diag_mips::lowered(shortfall as i64, read_saved().wrapping_sub(prev));
    ret_val
}

extern "system" fn diag_mip_expire(map: u64) -> u64 {
    // SAFETY: Matches 1-arg `tex_stream_records_expire_q`.
    let orig: extern "system" fn(u64) -> u64 = unsafe { MIP_ORIGS[3].load_fn() };
    hle_diag_mips::expiring(true);
    let ret_val = orig(map);
    hle_diag_mips::expiring(false);
    ret_val
}

extern "system" fn diag_mip_handle_release(handle_ptr: u64) -> u64 {
    // SAFETY: Matches 1-arg `tex_stream_handle_release`.
    let orig: extern "system" fn(u64) -> u64 = unsafe { MIP_ORIGS[4].load_fn() };
    if handle_ptr != 0 {
        // SAFETY: Reads live handle dword before release clears it.
        if (unsafe { TitleImage::read::<u32>(handle_ptr as usize) } & 0x1FFF_FFFF) != 0 {
            hle_diag_mips::handle_released_seen();
        }
    }
    orig(handle_ptr)
}

extern "system" fn diag_mip_record_init(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
) -> u64 {
    // SAFETY: Matches 7-arg `tex_stream_record_init_q`.
    let orig: extern "system" fn(u64, u64, u64, u64, u64, u64, u64) -> u64 =
        unsafe { MIP_ORIGS[5].load_fn() };
    hle_diag_mips::stream_record_made();
    orig(a0, a1, a2, a3, a4, a5, a6)
}

extern "system" fn diag_mip_set_band(owner: u64, band: u64) -> u64 {
    // SAFETY: Matches 2-arg `tex_stream_owner_set_band`.
    let orig: extern "system" fn(u64, u64) -> u64 = unsafe { MIP_ORIGS[6].load_fn() };
    let prev_band = if owner != 0 {
        // SAFETY: Reads owner's current band bits at `+13`.
        (unsafe { TitleImage::read::<u8>(owner as usize + 13) } >> 4) & 7
    } else {
        4
    };
    hle_diag_mips::band_set(prev_band, band as u8);
    orig(owner, band)
}

/// Installs mip-streaming diagnostics counters when compiled with `diagnostics`.
pub fn mip_counts(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.mip_counts) else {
        tracing::debug!("title_hooks diag: no mip_counts table for this build");
        return;
    };
    hle_diag_mips::hooked(hle_diag_mips::StreamGlobals {
        mip_slots: img.rva(cfg.slots),
        class_table: img.rva(cfg.classes),
        job_limits: img.rva(cfg.limits),
        starved_flag: img.rva(cfg.starved),
        pressure_flag: img.rva(cfg.pressure),
        pressure_reserve: img.rva(cfg.reserve),
        pool_used: img.rva(cfg.used),
        pool_budget: img.rva(cfg.budget),
        frame_step: img.rva(cfg.step),
        viewport: img.rva(cfg.view),
        view_scales: img.rva(cfg.scales),
        sampler_bias: img.rva(cfg.mip_bias),
        motion_state: img.rva(cfg.motion),
    });

    let hook_table: [(&str, &TitleFn, usize); 7] = [
        (
            "tex_mip_job_add_entry_q",
            &cfg.add_entry,
            diag_mip_add_entry as *const () as usize,
        ),
        (
            "tex_mip_request_eligible_q",
            &cfg.eligible,
            diag_mip_eligible as *const () as usize,
        ),
        (
            "tex_stream_budget_lower_caps",
            &cfg.lower_caps,
            diag_mip_lower_caps as *const () as usize,
        ),
        (
            "tex_stream_records_expire_q",
            &cfg.expire,
            diag_mip_expire as *const () as usize,
        ),
        (
            "tex_stream_handle_release",
            &cfg.release,
            diag_mip_handle_release as *const () as usize,
        ),
        (
            "tex_stream_record_init_q",
            &cfg.record_init,
            diag_mip_record_init as *const () as usize,
        ),
        (
            "tex_stream_owner_set_band",
            &cfg.set_band,
            diag_mip_set_band as *const () as usize,
        ),
    ];
    for (idx, (label, func, hook_fn)) in hook_table.into_iter().enumerate() {
        // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
        let res = unsafe { img.install_detour(func, hook_fn, &MIP_ORIGS[idx]) };
        let at = func.rva;
        if let Err(err) = res {
            tracing::debug!("title_hooks diag: skipped {label} at title+{at:#x}: {err}");
        } else {
            tracing::debug!("title_hooks diag: detoured {label} at title+{at:#x}");
        }
    }
}

// === Speech Routing Diagnostics ===

static SPEECH_PLAY_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SPEECH_PREP_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SPEECH_PREP_DSP_ORIG: TrampolineSlot = TrampolineSlot::empty();

fn read_bounded_cstr(addr: usize) -> String {
    if addr == 0 {
        return "-".to_owned();
    }
    let mut raw = Vec::with_capacity(96);
    for off in 0..96 {
        // SAFETY: Bounded read of a title NUL-terminated ASCII/UTF-8 string.
        let ch = unsafe { TitleImage::read::<u8>(addr + off) };
        if ch == 0 {
            break;
        }
        raw.push(ch);
    }
    String::from_utf8_lossy(&raw).into_owned()
}

extern "system" fn diag_speech_line_play(line: usize, params: usize) -> u64 {
    // SAFETY: Matches 2-arg `aud_speech_line_play_q`.
    let orig: extern "system" fn(usize, usize) -> u64 = unsafe { SPEECH_PLAY_ORIG.load_fn() };
    // SAFETY: Reads live speech descriptor and parameter fields.
    let ((ctx_str, alt_str, vol_kind), route_id, player_id) = unsafe {
        let desc = TitleImage::read::<usize>(line + 48);
        let desc_meta = if desc == 0 {
            ("-".to_owned(), "-".to_owned(), u32::MAX)
        } else {
            (
                read_bounded_cstr(TitleImage::read::<usize>(desc)),
                read_bounded_cstr(TitleImage::read::<usize>(desc + 8)),
                TitleImage::read::<u32>(desc + 16),
            )
        };
        (
            desc_meta,
            TitleImage::read::<u32>(params + 96),
            TitleImage::read::<u8>(params + 404),
        )
    };
    let ret_val = orig(line, params);
    // SAFETY: Inspects resulting speech sound pointer stored on `line`.
    let (sound_ptr, owner_ptr) = unsafe {
        let snd = TitleImage::read::<usize>(line + 24);
        let live = snd != 0 && TitleImage::read::<u32>(snd + 532) != 6;
        // The owner is read only from a live sound; a dead one reports 0.
        let owner = live.then(|| TitleImage::read::<usize>(snd + 456));
        (snd, owner.unwrap_or(0))
    };
    tracing::debug!(
        context = %ctx_str,
        other = %alt_str,
        volume_type = vol_kind,
        route = format_args!("{route_id:#010x}"),
        player = player_id,
        played = ret_val as u8,
        sound = format_args!("{sound_ptr:#x}"),
        owner = format_args!("{owner_ptr:#x}"),
        "title speech line"
    );
    ret_val
}

fn log_speech_prepare_change(stage: &'static str, owner_ptr: usize, slot_ptr: usize, status: u32) {
    static LAST_STATUS: Mutex<Option<HashMap<(&'static str, usize), u32>>> = Mutex::new(None);
    let mut map_guard = unpoison_mutex(&LAST_STATUS);
    let prev = map_guard
        .get_or_insert_with(HashMap::new)
        .insert((stage, owner_ptr), status);
    if prev != Some(status) {
        tracing::debug!(
            owner_ptr = format_args!("{owner_ptr:#x}"),
            slot_ptr = format_args!("{slot_ptr:#x}"),
            before = ?prev,
            result = status,
            "speech {stage}: status transition"
        );
    }
}

extern "system" fn diag_speech_prepare_sound(owner: usize, slot: usize, extra: usize) -> u64 {
    // SAFETY: Matches 3-arg `aud_speech_prepare_sound_q`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { SPEECH_PREP_ORIG.load_fn() };
    let ret_val = orig(owner, slot, extra);
    log_speech_prepare_change("prepare", owner, slot, ret_val as u32);
    ret_val
}

extern "system" fn diag_speech_prepare_dsp(owner: usize, slot: usize, extra: usize) -> u64 {
    // SAFETY: Matches 3-arg `aud_speech_prepare_with_dsp_q`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { SPEECH_PREP_DSP_ORIG.load_fn() };
    let ret_val = orig(owner, slot, extra);
    log_speech_prepare_change("prepare with DSP presets", owner, slot, ret_val as u32);
    ret_val
}

/// Installs speech line and prepare instrumentation when built with `diagnostics`.
pub fn speech(build_hash: &str, img: TitleImage) {
    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.speech) else {
        tracing::warn!("title_hooks diag: no speech table for this build");
        return;
    };
    let hook_table: [(&str, TitleFn, usize, &TrampolineSlot); 3] = [
        (
            "aud_speech_line_play_q",
            cfg.line_play,
            diag_speech_line_play as *const () as usize,
            &SPEECH_PLAY_ORIG,
        ),
        (
            "aud_speech_prepare_sound_q",
            cfg.prepare_sound,
            diag_speech_prepare_sound as *const () as usize,
            &SPEECH_PREP_ORIG,
        ),
        (
            "aud_speech_prepare_with_dsp_q",
            cfg.prepare_with_dsp,
            diag_speech_prepare_dsp as *const () as usize,
            &SPEECH_PREP_DSP_ORIG,
        ),
    ];
    for (label, func, hook_fn, slot) in hook_table {
        // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
        let res = unsafe { img.install_detour(&func, hook_fn, slot) };
        let at = func.rva;
        if let Err(err) = res {
            tracing::warn!("title_hooks diag: {label} detour failed at title+{at:#x}: {err}");
        } else {
            tracing::debug!("title_hooks diag: detoured {label} at title+{at:#x}");
        }
    }
}
