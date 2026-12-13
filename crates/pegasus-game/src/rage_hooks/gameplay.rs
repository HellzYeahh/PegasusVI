//! Gameplay, settings, weather, and audio hook specifications.

use super::{DetourTarget, ImgRva, StructOff};
use crate::mip_catalog::DirectCallSite;

type JeRel32Code = [u8; 6];
type UnlockTailCode = [u8; 30];

/// Verified retail `g_SharpenStrength` global mirror (`CSettings + 0x2C8` -> `g_SharpenStrength`),
/// enabling live mid-frame updates of `sharpen_intensity` without patching title code.
#[derive(Debug, Clone, Copy)]
pub struct SharpenMirrorSpec {
    pub verify_rva: ImgRva,
    pub verify_bytes: &'static [u8],
    pub global_rva: ImgRva,
}

/// Native settings manager hook targets (`pegasus_hle::settings`).
#[derive(Debug, Clone, Copy)]
pub struct SettingsMgrSpec {
    pub apply: DetourTarget,
    pub update: DetourTarget,
    pub needs_update: DetourTarget,
    pub target_fps: DetourTarget,
    pub current_at: StructOff,
    pub pending_flag_at: StructOff,
    pub restart_flag_at: StructOff,
    pub set_slot: StructOff,
    pub sharpen_mirror: Option<SharpenMirrorSpec>,
}

/// Rain collision height-range snapshot hooks (`pegasus_hle::rainrange`).
#[derive(Debug, Clone, Copy)]
pub struct RainHeightSpec {
    pub prepare: DetourTarget,
    pub reads: [DirectCallSite; 2],
    pub range_at: StructOff,
}

/// Diagnostic speech playback and prepare hooks (enabled under `diagnostics` builds).
#[derive(Debug, Clone, Copy)]
pub struct SpeechDiagSpec {
    pub line_play: DetourTarget,
    pub prepare_sound: DetourTarget,
    pub prepare_with_dsp: DetourTarget,
}

/// Audio mixer early-return lock-leak fix and no-output mode hook.
#[derive(Debug, Clone, Copy)]
pub struct AudioMixUnlockSpec {
    pub rva: ImgRva,
    pub bytes: JeRel32Code,
    pub tail: ImgRva,
    pub tail_bytes: UnlockTailCode,
    pub no_output: DetourTarget,
}

impl AudioMixUnlockSpec {
    /// Builds the replacement `je rel32` instruction jumping to [`Self::tail`]
    /// instead of skipping the mutex unlock, or `None` if out of `i32` reach.
    pub fn patched(&self) -> Option<JeRel32Code> {
        let disp = i32::try_from(self.tail as i64 - (self.rva as i64 + 6)).ok()?;
        let le = disp.to_le_bytes();
        Some([0x0F, 0x84, le[0], le[1], le[2], le[3]])
    }
}
