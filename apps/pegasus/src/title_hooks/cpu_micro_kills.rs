//! Phase 2 (v4.1) — Byte-Verified Clean-Room CPU Micro-Kills (`game_scarlett_master.exe`).
//!
//! Independently reverse-engineered directly from retail `.text` (build BLAKE3
//! `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`):
//! 1. **`rage-render-main` Entry Registration (`+0x023C_EFB0`):** Byte-verifies the
//!    render coordinator entry prologue and registers it with `placement.rs` so
//!    `CreateThread`/`SetThreadPriority` equalizes retail's `-1` (`BELOW_NORMAL`)
//!    priority up to `+1` (`ABOVE_NORMAL`) matching `Subrender` and `JobPool(0|1)`.
//! 2. **`batch-list-fill` (`+0x025D_8888..+0x025D_8923`, 155 B):** Replaces RAGE's
//!    GPU batch-cull fill loop emitting AMD 42-µop `vpmaskmovd` into write-combined
//!    GPU memory with contiguous 256-bit `vmovdqu` stores + exact scalar tail.
//!    (NOTE: Leaves RAGE's `clwb` cache write-back loop `+0x04E4_B670` 100% untouched
//!    because `phoenix_clwb` / `ClwbDirtyRangeEngine` relies on it!)
//! 3. **`sound-commands` (`+0x01D1_B800`, `+0x04DC_BC10`, `+0x003E_1500`, `+0x043A_6B40`,
//!    `+0x043A_FC30`):** Cleanly expands RAGE's 2-slot `audCommandBufferClient` ring
//!    to 4 slots (`AudCommandBufferClientEx`, preserving original `+0xC0` `name_hash`
//!    and `+0x00..+0xD8` ABI layout) so >110 FPS update-thread frames never stall
//!    waiting on the 16 ms audio mixer.
//! 4. **`sound-flags` (`+0x043D_440E` & `+0x043D_491B`, 6 B each):** Replaces the
//!    retail binary's ONLY two cross-16-byte-boundary AMD-only SSE4a `insertq
//!    xmm0, xmm0, 0x8, 0x8` instructions (`f2 0f 78 c0 08 08`) with universal AVX1
//!    `vpunpcklbw xmm0, xmm0, xmm0; 66 nop` (`c5 f9 60 c0 66 90`), eliminating
//!    Intel `#UD` traps with bit-exact post-mask semantics (`vpand [0x14617d4f0]`).
//!
//! ## Fail-Closed Safety Law
//! Every single byte patch and function replacement asserts exact retail bytes via
//! [`verify_bytes`] before writing a single byte; any mismatch leaves title memory
//! untouched and emits a diagnostic warning.
//!
//! ## Kill-Switches
//! - `PEGASUS_CPU_MICRO_KILLS=0` disables all micro-kills (batch-list-fill,
//!   sound-commands, sound-flags).
//! - Per-kill opt-outs: `PEGASUS_KILL_BATCH_FILL=0`, `PEGASUS_KILL_SOUND_COMMANDS=0`,
//!   `PEGASUS_KILL_SOUND_FLAGS=0`.

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};

use pegasus_game::hooks::Function;

use crate::title_mem::{AlignedBuf, TitleImage, TrampolineSlot};

const RETAIL_TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

// ============================================================================
// Fail-closed byte verification helpers
// ============================================================================

/// Pure fail-closed byte-slice verifier. Returns `true` strictly when `actual`
/// equals `expected` byte-for-byte.
#[inline]
#[must_use]
pub(crate) fn verify_bytes(actual: &[u8], expected: &[u8]) -> bool {
    actual.len() == expected.len() && actual == expected
}

/// Applies `replacement` into a synthetic mutable byte buffer at `offset` ONLY if
/// `buf[offset..offset + expected.len()]` matches `expected` byte-for-byte.
/// Fail-closed: returns `false` and writes zero bytes on any mismatch or bounds error.
#[cfg(test)]
pub(crate) fn verify_and_patch_buf(
    buf: &mut [u8],
    offset: usize,
    expected: &[u8],
    replacement: &[u8],
) -> bool {
    if expected.len() != replacement.len() {
        return false;
    }
    let Some(end) = offset.checked_add(expected.len()) else {
        return false;
    };
    let Some(slot) = buf.get_mut(offset..end) else {
        return false;
    };
    if !verify_bytes(slot, expected) {
        return false;
    }
    slot.copy_from_slice(replacement);
    true
}

fn parse_env_default_on(raw: Option<&OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            let t = s.trim();
            !(t == "0"
                || t.eq_ignore_ascii_case("off")
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("no"))
        }
    }
}

// ============================================================================
// 1. `rage-render-main` Entry Registration (+0x023C_EFB0)
// ============================================================================

/// Verified retail entry point of `rage-render-main` (spawned at `+0x023C_EED0`
/// with retail priority `-1` / `BELOW_NORMAL`).
const RAGE_RENDER_MAIN_RVA: usize = 0x023C_EFB0;
const RAGE_RENDER_MAIN_PROLOGUE: [u8; 16] = [
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x31, 0xC9, 0xFF, 0x15, 0xF8, 0x55, 0x3C, 0x04,
];

// ============================================================================
// 2. Micro-Kill (a): `batch-list-fill` (+0x025D_8888..+0x025D_8923, 155 B)
// ============================================================================

/// Retail RVA of the `vpmaskmovd` GPU batch-cull fill loop (inside `+0x025D_8590`).
/// Live inputs: `r14 = dst (*mut u32 WC)`, `eax = batch_id (u32)`, `r12d = count (> 0)`.
/// Live outputs at `+0x025D_8925`: `rcx = r12d (zero-extended)`, `[r14..r14+4*r12d] = eax`.
const BATCH_LIST_FILL_RVA: usize = 0x025D_8888;
const BATCH_LIST_FILL_LEN: usize = 155;
/// Tail anchor immediately after the patched window (`+0x025D_8923: 31 c9` = `xor ecx, ecx`,
/// the `je` zero-count landing pad from `+0x025D_8872` — MUST stay untouched!).
const BATCH_LIST_FILL_TAIL_RVA: usize = 0x025D_8923;
const BATCH_LIST_FILL_TAIL_BYTES: [u8; 2] = [0x31, 0xC9];

const BATCH_LIST_FILL_EXPECTED: [u8; BATCH_LIST_FILL_LEN] = [
    0x44, 0x89, 0xE1, 0xC5, 0xFE, 0x6F, 0x7C, 0x24, 0x70, 0xC4, 0xE2, 0x7D, 0x22, 0x25, 0x66, 0xAF,
    0x96, 0x03, 0xC4, 0xE2, 0x7D, 0x22, 0x2D, 0x61, 0xAF, 0x96, 0x03, 0xC4, 0x41, 0x3D, 0x76, 0xC0,
    0x4C, 0x8D, 0x41, 0xFF, 0x48, 0x8D, 0x51, 0x07, 0xC4, 0xC1, 0xF9, 0x6E, 0xC0, 0x48, 0x83, 0xE2,
    0xF8, 0xC4, 0xE2, 0x7D, 0x59, 0xC8, 0xC5, 0xF9, 0x6E, 0xC0, 0x31, 0xC0, 0xC4, 0xE2, 0x7D, 0x58,
    0xC0, 0xC5, 0xF5, 0xEF, 0xCF, 0xC4, 0xE1, 0xF9, 0x6E, 0xD0, 0xC4, 0xE2, 0x7D, 0x59, 0xD2, 0xC5,
    0xED, 0xEB, 0xDC, 0xC5, 0xED, 0xEB, 0xD5, 0xC5, 0xED, 0xEF, 0xD7, 0xC5, 0xE5, 0xEF, 0xDF, 0xC4,
    0xE2, 0x6D, 0x37, 0xD1, 0xC4, 0xE2, 0x65, 0x37, 0xD9, 0xC5, 0xE5, 0x6B, 0xD2, 0xC5, 0xBD, 0xEF,
    0xD2, 0xC4, 0xE3, 0x7D, 0x39, 0xD3, 0x01, 0xC5, 0xE9, 0x6B, 0xD3, 0xC5, 0xF9, 0x70, 0xD2, 0xD8,
    0xC4, 0xE2, 0x7D, 0x33, 0xD2, 0xC5, 0xED, 0x72, 0xF2, 0x1F, 0xC4, 0xC2, 0x6D, 0x8E, 0x04, 0x86,
    0x48, 0x83, 0xC0, 0x08, 0x48, 0x39, 0xC2, 0x75, 0xAC, 0xEB, 0x02,
];

/// Builds the exact 155-byte contiguous `vmovdqu` + scalar tail fill patch replacing the
/// 42-µop `vpmaskmovd` loop:
/// ```text
///   00: 44 89 e1          mov ecx, r12d           ; live output rcx = count (zero-ext)
///   03: 4c 89 f2          mov rdx, r14            ; write cursor
///   06: 45 89 e0          mov r8d, r12d           ; remaining u32 elements
///   09: 41 83 f8 08       cmp r8d, 8
///   0d: 72 1b             jb  0x2a (.tail)
///   0f: c5 f9 6e c0       vmovd xmm0, eax
///   13: c4 e2 7d 58 c0    vpbroadcastd ymm0, xmm0
/// .vec_loop (0x18):
///   18: c5 fe 7f 02       vmovdqu ymmword ptr [rdx], ymm0
///   1c: 48 83 c2 20       add rdx, 0x20
///   20: 41 83 e8 08       sub r8d, 8
///   24: 41 83 f8 08       cmp r8d, 8
///   28: 73 ee             jae 0x18 (.vec_loop)
/// .tail (0x2a):
///   2a: 45 85 c0          test r8d, r8d
///   2d: 74 0b             je  0x3a (.done)
/// .tail_loop (0x2f):
///   2f: 89 02             mov dword ptr [rdx], eax
///   31: 48 83 c2 04       add rdx, 4
///   35: 41 ff c8          dec r8d
///   38: 75 f5             jne 0x2f (.tail_loop)
/// .done (0x3a):
///   3a: eb 61             jmp 0x9d (+0x025D_8925, skipping untouched 0x9b: xor ecx, ecx)
///   3c..9b: 95 x 0x90     NOP pad
/// ```
const fn build_batch_list_fill_replacement() -> [u8; BATCH_LIST_FILL_LEN] {
    const CODE: [u8; 60] = [
        0x44, 0x89, 0xE1, // mov ecx, r12d
        0x4C, 0x89, 0xF2, // mov rdx, r14
        0x45, 0x89, 0xE0, // mov r8d, r12d
        0x41, 0x83, 0xF8, 0x08, // cmp r8d, 8
        0x72, 0x1B, // jb .tail (+0x1B -> 0x2A)
        0xC5, 0xF9, 0x6E, 0xC0, // vmovd xmm0, eax
        0xC4, 0xE2, 0x7D, 0x58, 0xC0, // vpbroadcastd ymm0, xmm0
        0xC5, 0xFE, 0x7F, 0x02, // vmovdqu ymmword ptr [rdx], ymm0
        0x48, 0x83, 0xC2, 0x20, // add rdx, 0x20
        0x41, 0x83, 0xE8, 0x08, // sub r8d, 8
        0x41, 0x83, 0xF8, 0x08, // cmp r8d, 8
        0x73, 0xEE, // jae .vec_loop (-18 -> 0x18)
        0x45, 0x85, 0xC0, // test r8d, r8d
        0x74, 0x0B, // je .done (+11 -> 0x3A)
        0x89, 0x02, // mov dword ptr [rdx], eax
        0x48, 0x83, 0xC2, 0x04, // add rdx, 4
        0x41, 0xFF, 0xC8, // dec r8d
        0x75, 0xF5, // jne .tail_loop (-11 -> 0x2F)
        0xEB, 0x61, // jmp +97 -> 0x9D (+0x025D_8925)
    ];
    let mut out = [0x90u8; BATCH_LIST_FILL_LEN];
    let mut i = 0;
    while i < CODE.len() {
        out[i] = CODE[i];
        i += 1;
    }
    out
}

const BATCH_LIST_FILL_REPLACEMENT: [u8; BATCH_LIST_FILL_LEN] = build_batch_list_fill_replacement();

// ============================================================================
// 3. Micro-Kill (c): `sound-flags` (+0x043D_440E & +0x043D_491B)
// ============================================================================

/// Cross-16-byte-boundary AMD-only SSE4a `insertq xmm0, xmm0, 0x8, 0x8`.
const INSERTQ_XMM0_BYTES: [u8; 6] = [0xF2, 0x0F, 0x78, 0xC0, 0x08, 0x08];
/// Universal AVX1 6-byte replacement: `vpunpcklbw xmm0, xmm0, xmm0; 66 nop`.
/// Duplicates byte 0 into byte 1 identically to `insertq xmm0, xmm0, 0x8, 0x8` before
/// `vpand xmm1, xmm0, [0x14617d4f0]` (whose bytes `2..15` are all `0x00`) and immediate
/// overwrite of `xmm0` (`vmovd xmm0, [rdi + 0xa/0x7]`). Zero `#UD` on Intel & AMD.
const VPUNPCKLBW_NOP_BYTES: [u8; 6] = [0xC5, 0xF9, 0x60, 0xC0, 0x66, 0x90];

const SOUND_FLAGS_MASK_RVA: usize = 0x0617_D4F0;
const SOUND_FLAGS_MASK_EXPECTED: [u8; 16] = [
    0x02, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

const SOUND_FLAGS_SITE1_PREFIX_RVA: usize = 0x043D_4405;
const SOUND_FLAGS_SITE1_PREFIX_BYTES: [u8; 9] =
    [0xC4, 0xE2, 0x69, 0x00, 0x15, 0xF2, 0x90, 0xDA, 0x01];
const SOUND_FLAGS_SITE1_RVA: usize = 0x043D_440E; // mod16 = 14, len 6 -> crosses 16B!
const SOUND_FLAGS_SITE1_SUFFIX_RVA: usize = 0x043D_4414;
const SOUND_FLAGS_SITE1_SUFFIX_BYTES: [u8; 8] = [0xC5, 0xF9, 0xDB, 0x0D, 0xD4, 0x90, 0xDA, 0x01];

const SOUND_FLAGS_SITE2_PREFIX_RVA: usize = 0x043D_4912;
const SOUND_FLAGS_SITE2_PREFIX_BYTES: [u8; 9] =
    [0xC4, 0xE2, 0x69, 0x00, 0x15, 0xE5, 0x8B, 0xDA, 0x01];
const SOUND_FLAGS_SITE2_RVA: usize = 0x043D_491B; // mod16 = 11, len 6 -> crosses 16B!
const SOUND_FLAGS_SITE2_SUFFIX_RVA: usize = 0x043D_4921;
const SOUND_FLAGS_SITE2_SUFFIX_BYTES: [u8; 8] = [0xC5, 0xF9, 0xDB, 0x0D, 0xC7, 0x8B, 0xDA, 0x01];

// ============================================================================
// 4. Micro-Kill (b): `sound-commands` (2-slot -> 4-slot Audio Command Ring)
// ============================================================================

/// Magic sentinel stored in unused padding field `+0xC4` of extended 4-slot audio
/// command buffer clients (`"PV4S"`), preserving exact retail `+0x00..+0xD8` field
/// offsets including `name_hash` at `+0xC0`.
const AUD_CLIENT_4SLOT_MAGIC: u32 = 0x5056_3453;
const AUD_CLIENT_BASE_SIZE: usize = 0xD8;
const AUD_CLIENT_EXT_SIZE: usize = 0x198;
const AUD_SLOT_SIZE: usize = 0x28;
#[allow(dead_code)]
const AUD_META_SIZE: usize = 0x38;
const AUD_SLOT_COUNT_EXT: u32 = 4;
const AUD_SLOT_COUNT_LEGACY: u32 = 2;

/// Retail `audCommandBufferClient` global table RVAs (verified across all 37 RIP xrefs).
const AUDIO_CLIENTS_PTR_RVA: usize = 0x09AE_9950;
const AUDIO_CLIENTS_COUNT_RVA: usize = 0x09AE_9958;
const AUDIO_CLIENTS_CAP_RVA: usize = 0x09AE_9960;

/// Retail helper RVAs invoked by the 4-slot ring hooks.
const RAGE_ALLOC_CLIENT_RVA: usize = 0x04F9_7130;
const CLIENT_CTOR_2SLOT_RVA: usize = 0x05A5_8500;
const SLOT_ZERO_CTOR_RVA: usize = 0x04E5_2B50;
const META_PAIR_CTOR_RVA: usize = 0x05A5_8550;
const SLOT_ALLOC_INIT_RVA: usize = 0x05E1_3840;
const FIND_CLIENT_HASH_RVA: usize = 0x04E5_2B80;
const CLIENTS_LOCK_RVA: usize = 0x0559_45B0;
const CLIENTS_UNLOCK_RVA: usize = 0x0559_45C0;
const CLIENTS_GROW_RVA: usize = 0x05E1_3890;
const MIXER_READER_INIT_RVA: usize = 0x043A_A610;
const MIXER_READER_NEXT_RVA: usize = 0x055C_BE40;
const MIXER_EXEC_CMD_RVA: usize = 0x04EE_D290;
const SLOT_RESET_RVA: usize = 0x000B_C260;
const RELEASE_SEMA_RVA: usize = 0x04DA_A220;
const CLOSE_SEMA_RVA: usize = 0x0153_4710;
const SLOT_FREE_RVA: usize = 0x04E5_29F0;

/// Retail offset of `mixer_block: u32` inside RAGE's audio mixer object (`+0x1443A6BD1`).
const MIXER_BLOCK_OFFSET: usize = 0x1548;
/// Retail offset of `initialized: u8` inside RAGE's audio mixer object (`+0x1443AFC37`).
const MIXER_INIT_FLAG_OFFSET: usize = 0x1555;
/// Retail 3-block (~16 ms) mixer submission latency lead (`+0x1443A6BE6: add ecx, 0x3`).
const MIXER_BLOCK_DELAY: u32 = 3;

/// Exact byte-verified prologues of the 5 `sound-commands` hook targets.
const FN_REGISTER_CLIENT: Function = Function {
    rva: 0x01D1_B800,
    entry: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x89, 0xD3, 0x89, 0xCF, 0xE8, 0x6E,
        0x73, 0x13, 0x03,
    ],
    rip_fixups: &[],
};

const FN_GET_CURRENT_BUFFER: Function = Function {
    rva: 0x04DC_BC10,
    entry: &[
        0x85, 0xC9, 0x78, 0x1F, 0x48, 0x8B, 0x05, 0x35, 0xDD, 0xD1, 0x04, 0x89, 0xC9, 0x48, 0x8B,
        0x04, 0xC8,
    ],
    rip_fixups: &[],
};

const FN_SUBMIT_CURRENT_BUFFER: Function = Function {
    rva: 0x003E_1500,
    entry: &[
        0x83, 0xF9, 0xFF, 0x74, 0x66, 0x48, 0x8B, 0x05, 0x44, 0x84, 0x70, 0x09, 0x89, 0xC9, 0x48,
        0x8B, 0x04, 0xC8,
    ],
    rip_fixups: &[],
};

const FN_MIXER_PROCESS_CMDS: Function = Function {
    rva: 0x043A_6B40,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x66, 0x83, 0x3D, 0x05,
        0x2E, 0x74, 0x05, 0x00,
    ],
    rip_fixups: &[],
};

const FN_MIXER_SHUTDOWN: Function = Function {
    rva: 0x043A_FC30,
    entry: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x80, 0xB9, 0x55, 0x15, 0x00, 0x00, 0x01,
    ],
    rip_fixups: &[],
};

/// ABI-compatible 4-slot extension of RAGE's `0xD8`-byte `audCommandBufferClient`.
///
/// Offsets `+0x00..+0xD8` are byte-for-byte identical to retail so `FindClientByNameHash`
/// (`+0x04E5_2B80`, reading `[client + 0xC0]`) works completely unmodified.
#[repr(C)]
#[allow(dead_code)]
pub(crate) struct AudCommandBufferClientEx {
    pub slots_lo: [[u8; AUD_SLOT_SIZE]; 2], // +0x00..+0x50
    pub metas_lo: [[u8; AUD_META_SIZE]; 2], // +0x50..+0xC0
    pub name_hash: u32,                     // +0xC0 (read by FindClientByNameHash!)
    pub magic: u32,                         // +0xC4 (AUD_CLIENT_4SLOT_MAGIC when 4-slot)
    pub cur_slot: u32,                      // +0xC8 (0..slot_count)
    pub next_seq: u32,                      // +0xCC
    pub last_seq: u32,                      // +0xD0
    pub slot_count: u32,                    // +0xD4 (4 for extended, 0/2 for legacy)
    pub slots_hi: [[u8; AUD_SLOT_SIZE]; 2], // +0xD8..+0x128
    pub metas_hi: [[u8; AUD_META_SIZE]; 2], // +0x128..+0x198
}

const _AUD_CLIENT_ABI_CHECKS: () = {
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, slots_lo) == 0x00);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, metas_lo) == 0x50);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, name_hash) == 0xC0);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, magic) == 0xC4);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, cur_slot) == 0xC8);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, next_seq) == 0xCC);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, last_seq) == 0xD0);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, slot_count) == 0xD4);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, slots_hi) == AUD_CLIENT_BASE_SIZE);
    assert!(std::mem::offset_of!(AudCommandBufferClientEx, metas_hi) == 0x128);
    assert!(std::mem::size_of::<AudCommandBufferClientEx>() == AUD_CLIENT_EXT_SIZE);
};

/// Returns the slot count (`4` for extended `PV4S` clients, `2` for any legacy client).
#[inline]
pub(crate) const fn client_slot_count(magic: u32, stored_count: u32) -> u32 {
    if magic == AUD_CLIENT_4SLOT_MAGIC && stored_count == AUD_SLOT_COUNT_EXT {
        AUD_SLOT_COUNT_EXT
    } else {
        AUD_SLOT_COUNT_LEGACY
    }
}

/// Byte offset of slot `idx` (`0..4`) inside [`AudCommandBufferClientEx`].
#[inline]
pub(crate) const fn aud_slot_byte_offset(idx: u32) -> usize {
    match idx {
        0 => 0x00,
        1 => AUD_SLOT_SIZE,
        2 => AUD_CLIENT_BASE_SIZE,
        _ => AUD_CLIENT_BASE_SIZE + AUD_SLOT_SIZE,
    }
}

/// Advances `cur_slot` circularly modulo `slot_count` (`4` or `2`).
#[inline]
pub(crate) const fn aud_next_slot(cur_slot: u32, slot_count: u32) -> u32 {
    let n = if slot_count == AUD_SLOT_COUNT_EXT {
        AUD_SLOT_COUNT_EXT
    } else {
        AUD_SLOT_COUNT_LEGACY
    };
    (cur_slot + 1) % n
}

/// Returns `true` when `mixer_block` has reached retail's `submit_block + 3` threshold
/// (`1443a6be6: add ecx, 0x3; cmp eax, ecx; jb skip`).
#[inline]
pub(crate) const fn aud_slot_block_ready(mixer_block: u32, submit_block: u32) -> bool {
    mixer_block >= submit_block.wrapping_add(MIXER_BLOCK_DELAY)
}

/// Sorts up to 4 `(slot_idx, seq)` entries oldest-first in wrapping `u32` sequence order
/// so the audio mixer always processes submitted command buffers in exact producer order.
pub(crate) fn sort_aud_slots_by_seq(slots: &mut [(u32, u32)], count: usize) {
    let n = count.min(slots.len());
    // Insertion sort on <= 4 items using modular signed difference (`(a - b) as i32 < 0`).
    for i in 1..n {
        let key = slots[i];
        let mut j = i;
        while j > 0 {
            let prev = slots[j - 1];
            let key_older =
                (key.1.wrapping_sub(prev.1) as i32) < 0 || (key.1 == prev.1 && key.0 < prev.0);
            if key_older {
                slots[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        slots[j] = key;
    }
}

static SOUND_IMG_BASE: AtomicUsize = AtomicUsize::new(0);
static MIXER_SHUTDOWN_ORIG: TrampolineSlot = TrampolineSlot::empty();
static STAT_SOUND_CLIENTS_4SLOT: AtomicU64 = AtomicU64::new(0);

#[inline]
unsafe fn aud_slot_ptr(client: usize, idx: u32) -> usize {
    client + aud_slot_byte_offset(idx)
}

extern "system" fn hook_register_audio_client(name_hash: u32, buf_size: u32) -> i32 {
    let base = SOUND_IMG_BASE.load(Ordering::Acquire);
    if base == 0 {
        return -1;
    }
    let img = TitleImage::new(base);
    // SAFETY: Verified retail helper RVAs.
    unsafe {
        let find_client: extern "system" fn(u32) -> i32 = img.fn_at(FIND_CLIENT_HASH_RVA);
        let existing = find_client(name_hash);
        if existing != -1 {
            return existing;
        }

        let alloc_client: extern "system" fn(usize) -> usize = img.fn_at(RAGE_ALLOC_CLIENT_RVA);
        let ctor_2slot: extern "system" fn(usize) -> usize = img.fn_at(CLIENT_CTOR_2SLOT_RVA);
        let slot_zero: extern "system" fn(usize) -> usize = img.fn_at(SLOT_ZERO_CTOR_RVA);
        let meta_pair_ctor: extern "system" fn(usize) -> usize = img.fn_at(META_PAIR_CTOR_RVA);
        let slot_init: extern "system" fn(usize, u32, usize, u32) = img.fn_at(SLOT_ALLOC_INIT_RVA);
        let lock_clients: extern "system" fn() = img.fn_at(CLIENTS_LOCK_RVA);
        let unlock_clients: extern "system" fn() = img.fn_at(CLIENTS_UNLOCK_RVA);
        let grow_clients: extern "system" fn(u32, u32) = img.fn_at(CLIENTS_GROW_RVA);

        let client = alloc_client(AUD_CLIENT_EXT_SIZE);
        if client == 0 {
            return -1;
        }
        // Initialize base 2-slot prefix (`+0x00..+0xD8`) using RAGE's native constructors.
        ctor_2slot(client);
        slot_init(client, buf_size, client + 0x50, name_hash);
        slot_init(client + AUD_SLOT_SIZE, buf_size, client + 0x88, name_hash);

        // Initialize extended slots 2 & 3 (`+0xD8..+0x198`) with the exact same constructors
        // and initial-count-1 semaphores (`META_PAIR_CTOR_RVA` creates both semaphores).
        slot_zero(client + AUD_CLIENT_BASE_SIZE);
        slot_zero(client + AUD_CLIENT_BASE_SIZE + AUD_SLOT_SIZE);
        meta_pair_ctor(client + 0x128);
        slot_init(
            client + AUD_CLIENT_BASE_SIZE,
            buf_size,
            client + 0x128,
            name_hash,
        );
        slot_init(
            client + AUD_CLIENT_BASE_SIZE + AUD_SLOT_SIZE,
            buf_size,
            client + 0x160,
            name_hash,
        );

        // Populate header metadata preserving exact retail offsets (`+0xC0` = name_hash).
        TitleImage::write::<u32>(client + 0xC0, name_hash);
        TitleImage::write::<u32>(client + 0xC4, AUD_CLIENT_4SLOT_MAGIC);
        TitleImage::write::<u32>(client + 0xD4, AUD_SLOT_COUNT_EXT);

        lock_clients();
        let mut count = TitleImage::read_volatile::<u16>(img.rva(AUDIO_CLIENTS_COUNT_RVA));
        let cap = TitleImage::read_volatile::<u16>(img.rva(AUDIO_CLIENTS_CAP_RVA));
        if count == cap {
            grow_clients(u32::from(count) + 16, u32::from(count));
            count = TitleImage::read_volatile::<u16>(img.rva(AUDIO_CLIENTS_COUNT_RVA));
        }
        let table = TitleImage::read_volatile::<usize>(img.rva(AUDIO_CLIENTS_PTR_RVA));
        // Publish `table[count] = client` BEFORE incrementing `count` (with a Release fence)
        // so lock-free mixer readers (`hook_mixer_process_audio_cmds`) can never observe
        // `count + 1` before `table[count]` is initialized.
        TitleImage::write::<usize>(table + usize::from(count) * size_of::<usize>(), client);
        fence(Ordering::Release);
        TitleImage::write_volatile::<u16>(img.rva(AUDIO_CLIENTS_COUNT_RVA), count + 1);
        unlock_clients();

        STAT_SOUND_CLIENTS_4SLOT.fetch_add(1, Ordering::Relaxed);
        i32::from(count)
    }
}

extern "system" fn hook_get_current_audio_buffer(client_idx: i32) -> usize {
    if client_idx < 0 {
        return 0;
    }
    let base = SOUND_IMG_BASE.load(Ordering::Acquire);
    if base == 0 {
        return 0;
    }
    let img = TitleImage::new(base);
    // SAFETY: Validated `client_idx >= 0` indexing live RAGE audio client pointer array.
    unsafe {
        let table = TitleImage::read_volatile::<usize>(img.rva(AUDIO_CLIENTS_PTR_RVA));
        if table == 0 {
            return 0;
        }
        let client = TitleImage::read::<usize>(table + (client_idx as usize) * size_of::<usize>());
        if client == 0 {
            return 0;
        }
        let magic = TitleImage::read::<u32>(client + 0xC4);
        let stored_count = TitleImage::read::<u32>(client + 0xD4);
        let n_slots = client_slot_count(magic, stored_count);
        let cur = TitleImage::read::<u32>(client + 0xC8) % n_slots;
        aud_slot_ptr(client, cur)
    }
}

extern "system" fn hook_submit_current_audio_buffer(client_idx: i32, submit_block: u32) {
    if client_idx == -1 || client_idx < 0 {
        return;
    }
    let base = SOUND_IMG_BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let img = TitleImage::new(base);
    // SAFETY: Matches verified `+0x003E_1500` producer submission protocol with 4-slot wrap.
    unsafe {
        let table = TitleImage::read_volatile::<usize>(img.rva(AUDIO_CLIENTS_PTR_RVA));
        if table == 0 {
            return;
        }
        let client = TitleImage::read::<usize>(table + (client_idx as usize) * size_of::<usize>());
        if client == 0 {
            return;
        }
        let magic = TitleImage::read::<u32>(client + 0xC4);
        let stored_count = TitleImage::read::<u32>(client + 0xD4);
        let n_slots = client_slot_count(magic, stored_count);
        let cur = TitleImage::read::<u32>(client + 0xC8) % n_slots;
        let slot = aud_slot_ptr(client, cur);
        let meta = TitleImage::read::<usize>(slot);
        if meta != 0 {
            TitleImage::write::<u32>(meta + 0x2C, submit_block);
            let seq = TitleImage::read::<u32>(client + 0xCC);
            TitleImage::write::<u32>(client + 0xCC, seq.wrapping_add(1));
            TitleImage::write::<u32>(meta + 0x30, seq);
            fence(Ordering::SeqCst);
            TitleImage::write_volatile::<u8>(meta + 0x28, 1);
        }
        TitleImage::write::<u32>(client + 0xC8, aud_next_slot(cur, n_slots));
    }
}

extern "system" fn hook_mixer_process_audio_cmds(mixer: usize) {
    let base = SOUND_IMG_BASE.load(Ordering::Acquire);
    if base == 0 || mixer == 0 {
        return;
    }
    let img = TitleImage::new(base);
    // SAFETY: Matches verified `+0x043A_6B40` mixer drain loop generalized cleanly to 4 slots.
    unsafe {
        let init_count = TitleImage::read_volatile::<u16>(img.rva(AUDIO_CLIENTS_COUNT_RVA));
        if init_count == 0 {
            return;
        }
        let reader_init: extern "system" fn(usize, usize) -> usize =
            img.fn_at(MIXER_READER_INIT_RVA);
        let reader_next: extern "system" fn(usize) -> usize = img.fn_at(MIXER_READER_NEXT_RVA);
        let exec_cmd: extern "system" fn(usize, usize) = img.fn_at(MIXER_EXEC_CMD_RVA);
        let slot_reset: extern "system" fn(usize, u32) = img.fn_at(SLOT_RESET_RVA);
        let release_sema: extern "system" fn(usize, u32) = img.fn_at(RELEASE_SEMA_RVA);

        let mut reader = AlignedBuf::<32>::zeroed();
        let mut idx = 0usize;
        loop {
            let count = usize::from(TitleImage::read_volatile::<u16>(
                img.rva(AUDIO_CLIENTS_COUNT_RVA),
            ));
            // Pairs with `fence(Ordering::Release)` in `hook_register_audio_client` so
            // `table[idx]` is guaranteed visible whenever `idx < count`.
            fence(Ordering::Acquire);
            if idx >= count {
                break;
            }
            let table = TitleImage::read_volatile::<usize>(img.rva(AUDIO_CLIENTS_PTR_RVA));
            if table == 0 {
                break;
            }
            let client = TitleImage::read::<usize>(table + idx * size_of::<usize>());
            idx += 1;
            if client == 0 {
                continue;
            }

            let magic = TitleImage::read::<u32>(client + 0xC4);
            let stored_count = TitleImage::read::<u32>(client + 0xD4);
            let n_slots = client_slot_count(magic, stored_count) as usize;

            let mut order = [(0u32, 0u32); 4];
            for (slot_i, entry) in order.iter_mut().enumerate().take(n_slots) {
                let slot = aud_slot_ptr(client, slot_i as u32);
                let meta = TitleImage::read::<usize>(slot);
                let seq = if meta != 0 {
                    TitleImage::read::<u32>(meta + 0x30)
                } else {
                    0
                };
                *entry = (slot_i as u32, seq);
            }
            sort_aud_slots_by_seq(&mut order, n_slots);

            for &(slot_i, _) in &order[..n_slots] {
                let slot = aud_slot_ptr(client, slot_i);
                let meta = TitleImage::read::<usize>(slot);
                if meta == 0 {
                    continue;
                }
                let submitted = TitleImage::read_volatile::<u8>(meta + 0x28);
                if (submitted & 1) == 0 {
                    continue;
                }
                let mixer_block = TitleImage::read_volatile::<u32>(mixer + MIXER_BLOCK_OFFSET);
                let submit_block = TitleImage::read::<u32>(meta + 0x2C);
                if !aud_slot_block_ready(mixer_block, submit_block) {
                    continue;
                }

                let seq = TitleImage::read::<u32>(meta + 0x30);
                TitleImage::write::<u32>(client + 0xD0, seq);

                reader_init(reader.mut_addr(), slot);
                loop {
                    let cmd = reader_next(reader.addr());
                    if cmd == 0 {
                        break;
                    }
                    exec_cmd(mixer, cmd);
                }
                let reset_slot = reader.get_u64(0) as usize;
                let reset_flag = reader.get_u32(0x10);
                slot_reset(reset_slot, reset_flag);

                let meta_post = TitleImage::read::<usize>(slot);
                if meta_post != 0 {
                    TitleImage::write_volatile::<u8>(meta_post + 0x28, 0);
                    let sema = TitleImage::read::<usize>(meta_post);
                    release_sema(sema, 1);
                }
            }
        }
    }
}

extern "system" fn hook_mixer_shutdown(mixer: usize) {
    let base = SOUND_IMG_BASE.load(Ordering::Acquire);
    if base != 0 && mixer != 0 {
        let img = TitleImage::new(base);
        // SAFETY: Runs right before retail `Mixer::Shutdown` frees slots 0..1 and the client
        // block, closing extended semaphores 2..3 and freeing extended buffers 2..3 cleanly.
        unsafe {
            if TitleImage::read::<u8>(mixer + MIXER_INIT_FLAG_OFFSET) == 1 {
                let count = usize::from(TitleImage::read_volatile::<u16>(
                    img.rva(AUDIO_CLIENTS_COUNT_RVA),
                ));
                let table = TitleImage::read_volatile::<usize>(img.rva(AUDIO_CLIENTS_PTR_RVA));
                if count > 0 && table != 0 {
                    let close_sema: extern "system" fn(usize) = img.fn_at(CLOSE_SEMA_RVA);
                    let slot_free: extern "system" fn(usize) = img.fn_at(SLOT_FREE_RVA);
                    for i in 0..count {
                        let client = TitleImage::read::<usize>(table + i * size_of::<usize>());
                        if client == 0 {
                            continue;
                        }
                        if TitleImage::read::<u32>(client + 0xC4) == AUD_CLIENT_4SLOT_MAGIC {
                            TitleImage::write::<u32>(client + 0xC4, 0);
                            let sema3 = TitleImage::read::<usize>(client + 0x160);
                            if sema3 != 0 {
                                close_sema(sema3);
                            }
                            let sema2 = TitleImage::read::<usize>(client + 0x128);
                            if sema2 != 0 {
                                close_sema(sema2);
                            }
                            slot_free(client + AUD_CLIENT_BASE_SIZE + AUD_SLOT_SIZE);
                            slot_free(client + AUD_CLIENT_BASE_SIZE);
                        }
                    }
                }
            }
        }
    }
    // SAFETY: Verified 1-arg `Mixer::Shutdown` trampoline.
    let orig: extern "system" fn(usize) = unsafe { MIXER_SHUTDOWN_ORIG.load_fn() };
    orig(mixer);
}

fn verify_sound_commands_sites(img: TitleImage) -> bool {
    let funcs = [
        &FN_REGISTER_CLIENT,
        &FN_GET_CURRENT_BUFFER,
        &FN_SUBMIT_CURRENT_BUFFER,
        &FN_MIXER_PROCESS_CMDS,
        &FN_MIXER_SHUTDOWN,
    ];
    for func in funcs {
        // SAFETY: Mapped retail `.text` before title startup.
        let actual = unsafe { img.code_slice(func.rva, func.entry.len()) };
        if !verify_bytes(actual, func.entry) {
            tracing::warn!(
                rva = format_args!("{:#x}", func.rva),
                "cpu_micro_kills: sound-commands prologue mismatch; aborting 4-slot install"
            );
            return false;
        }
    }
    true
}

// ============================================================================
// Installer
// ============================================================================

/// Installs all byte-verified Phase 2 CPU micro-kills and registers `rage-render-main`
/// with `placement.rs`. Every patch is strictly fail-closed on any byte mismatch.
pub fn install(build_hash: &str, img: TitleImage) {
    if build_hash != RETAIL_TITLE_HASH {
        return;
    }

    // 1. Always verify and register `rage-render-main` (`+0x023C_EFB0`) for priority equalization.
    // SAFETY: Mapped retail `.text` before title threads launch.
    let rm_actual =
        unsafe { img.code_slice(RAGE_RENDER_MAIN_RVA, RAGE_RENDER_MAIN_PROLOGUE.len()) };
    if verify_bytes(rm_actual, &RAGE_RENDER_MAIN_PROLOGUE) {
        pegasus_hle::modules::placement::register_render_main_entry(img.rva(RAGE_RENDER_MAIN_RVA));
        tracing::info!(
            rva = format_args!("{RAGE_RENDER_MAIN_RVA:#x}"),
            "cpu_micro_kills: verified and registered rage-render-main entry for +1 priority equalization"
        );
    } else {
        tracing::warn!(
            rva = format_args!("{RAGE_RENDER_MAIN_RVA:#x}"),
            "cpu_micro_kills: rage-render-main prologue mismatch; skipping registration"
        );
    }

    let all_on =
        parse_env_default_on(pegasus_core::env::var_os("PEGASUS_CPU_MICRO_KILLS").as_deref());
    if !all_on {
        tracing::info!("cpu_micro_kills: disabled via PEGASUS_CPU_MICRO_KILLS=0");
        return;
    }

    let kill_batch_fill =
        parse_env_default_on(pegasus_core::env::var_os("PEGASUS_KILL_BATCH_FILL").as_deref());
    let kill_sound_cmds =
        parse_env_default_on(pegasus_core::env::var_os("PEGASUS_KILL_SOUND_COMMANDS").as_deref());
    let kill_sound_flags =
        parse_env_default_on(pegasus_core::env::var_os("PEGASUS_KILL_SOUND_FLAGS").as_deref());

    let mut installed = 0u32;

    // 2. Micro-kill (a): `batch-list-fill` (`vpmaskmovd` -> contiguous `vmovdqu` + scalar tail).
    if kill_batch_fill {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        if !has_avx2 {
            tracing::warn!("cpu_micro_kills: AVX2 absent; skipping batch-list-fill patch");
        } else {
            // SAFETY: Mapped retail `.text` before title startup.
            let body_ok = verify_bytes(
                unsafe { img.code_slice(BATCH_LIST_FILL_RVA, BATCH_LIST_FILL_EXPECTED.len()) },
                &BATCH_LIST_FILL_EXPECTED,
            );
            let tail_ok = verify_bytes(
                unsafe {
                    img.code_slice(BATCH_LIST_FILL_TAIL_RVA, BATCH_LIST_FILL_TAIL_BYTES.len())
                },
                &BATCH_LIST_FILL_TAIL_BYTES,
            );
            if !body_ok || !tail_ok {
                tracing::warn!(
                    rva = format_args!("{BATCH_LIST_FILL_RVA:#x}"),
                    body_ok,
                    tail_ok,
                    "cpu_micro_kills: batch-list-fill byte verification failed; keeping stock loop"
                );
            } else {
                // SAFETY: Exact 155 bytes + untouched tail anchor verified above before threads start.
                match unsafe {
                    img.install_patch(
                        BATCH_LIST_FILL_RVA,
                        &BATCH_LIST_FILL_EXPECTED,
                        &BATCH_LIST_FILL_REPLACEMENT,
                    )
                } {
                    Ok(()) => {
                        installed += 1;
                        tracing::info!(
                            rva = format_args!("{BATCH_LIST_FILL_RVA:#x}"),
                            bytes = BATCH_LIST_FILL_LEN,
                            "cpu_micro_kills: patched batch-list-fill (vpmaskmovd WC -> contiguous vmovdqu + scalar tail)"
                        );
                    }
                    Err(err) => tracing::warn!(
                        rva = format_args!("{BATCH_LIST_FILL_RVA:#x}"),
                        "cpu_micro_kills: batch-list-fill patch failed: {err}"
                    ),
                }
            }
        }
    }

    // 3. Micro-kill (b): `sound-commands` (2-slot -> 4-slot update-thread audio command ring).
    if kill_sound_cmds && verify_sound_commands_sites(img) {
        SOUND_IMG_BASE.store(img.base(), Ordering::Release);
        // SAFETY: All 5 prologues were byte-verified above before title startup.
        let res = unsafe {
            img.install_replace(
                &FN_REGISTER_CLIENT,
                hook_register_audio_client as *const () as usize,
            )
            .and_then(|()| {
                img.install_replace(
                    &FN_GET_CURRENT_BUFFER,
                    hook_get_current_audio_buffer as *const () as usize,
                )
            })
            .and_then(|()| {
                img.install_replace(
                    &FN_SUBMIT_CURRENT_BUFFER,
                    hook_submit_current_audio_buffer as *const () as usize,
                )
            })
            .and_then(|()| {
                img.install_replace(
                    &FN_MIXER_PROCESS_CMDS,
                    hook_mixer_process_audio_cmds as *const () as usize,
                )
            })
            .and_then(|()| {
                img.install_detour(
                    &FN_MIXER_SHUTDOWN,
                    hook_mixer_shutdown as *const () as usize,
                    &MIXER_SHUTDOWN_ORIG,
                )
            })
        };
        match res {
            Ok(()) => {
                installed += 1;
                tracing::info!(
                    slots = AUD_SLOT_COUNT_EXT,
                    "cpu_micro_kills: installed 4-slot sound-commands ring expansion (zero >110 FPS mixer stalls)"
                );
            }
            Err(err) => tracing::warn!(
                "cpu_micro_kills: sound-commands 4-slot hook installation failed: {err}"
            ),
        }
    }

    // 4. Micro-kill (c): `sound-flags` (2 cross-16B AMD-only SSE4a `insertq` -> universal AVX1 `vpunpcklbw`).
    if kill_sound_flags {
        // SAFETY: Mapped retail `.text` and `.rdata` before title startup.
        let mask_ok = verify_bytes(
            unsafe { img.code_slice(SOUND_FLAGS_MASK_RVA, SOUND_FLAGS_MASK_EXPECTED.len()) },
            &SOUND_FLAGS_MASK_EXPECTED,
        );
        let site1_ok = verify_bytes(
            unsafe {
                img.code_slice(
                    SOUND_FLAGS_SITE1_PREFIX_RVA,
                    SOUND_FLAGS_SITE1_PREFIX_BYTES.len(),
                )
            },
            &SOUND_FLAGS_SITE1_PREFIX_BYTES,
        ) && verify_bytes(
            unsafe { img.code_slice(SOUND_FLAGS_SITE1_RVA, INSERTQ_XMM0_BYTES.len()) },
            &INSERTQ_XMM0_BYTES,
        ) && verify_bytes(
            unsafe {
                img.code_slice(
                    SOUND_FLAGS_SITE1_SUFFIX_RVA,
                    SOUND_FLAGS_SITE1_SUFFIX_BYTES.len(),
                )
            },
            &SOUND_FLAGS_SITE1_SUFFIX_BYTES,
        );
        let site2_ok = verify_bytes(
            unsafe {
                img.code_slice(
                    SOUND_FLAGS_SITE2_PREFIX_RVA,
                    SOUND_FLAGS_SITE2_PREFIX_BYTES.len(),
                )
            },
            &SOUND_FLAGS_SITE2_PREFIX_BYTES,
        ) && verify_bytes(
            unsafe { img.code_slice(SOUND_FLAGS_SITE2_RVA, INSERTQ_XMM0_BYTES.len()) },
            &INSERTQ_XMM0_BYTES,
        ) && verify_bytes(
            unsafe {
                img.code_slice(
                    SOUND_FLAGS_SITE2_SUFFIX_RVA,
                    SOUND_FLAGS_SITE2_SUFFIX_BYTES.len(),
                )
            },
            &SOUND_FLAGS_SITE2_SUFFIX_BYTES,
        );

        if !mask_ok || !site1_ok || !site2_ok {
            tracing::warn!(
                mask_ok,
                site1_ok,
                site2_ok,
                "cpu_micro_kills: sound-flags byte verification failed; keeping stock instructions"
            );
        } else {
            // SAFETY: Both sites + surrounding instructions + `.rdata` mask verified above.
            let res = unsafe {
                img.install_patch(
                    SOUND_FLAGS_SITE1_RVA,
                    &INSERTQ_XMM0_BYTES,
                    &VPUNPCKLBW_NOP_BYTES,
                )
                .and_then(|()| {
                    img.install_patch(
                        SOUND_FLAGS_SITE2_RVA,
                        &INSERTQ_XMM0_BYTES,
                        &VPUNPCKLBW_NOP_BYTES,
                    )
                })
            };
            match res {
                Ok(()) => {
                    installed += 1;
                    tracing::info!(
                        site1 = format_args!("{SOUND_FLAGS_SITE1_RVA:#x}"),
                        site2 = format_args!("{SOUND_FLAGS_SITE2_RVA:#x}"),
                        "cpu_micro_kills: patched both cross-16B SSE4a insertq sites -> universal AVX1 vpunpcklbw"
                    );
                }
                Err(err) => {
                    tracing::warn!("cpu_micro_kills: sound-flags patch failed: {err}");
                }
            }
        }
    }

    tracing::debug!(installed, "cpu_micro_kills: initialization complete");
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;

    use super::*;

    #[test]
    fn verify_bytes_is_strictly_fail_closed_on_any_mismatch() {
        let mut buf = vec![0xAAu8; 200];
        buf[16..16 + BATCH_LIST_FILL_LEN].copy_from_slice(&BATCH_LIST_FILL_EXPECTED);
        let original_snapshot = buf.clone();

        // Corrupt 1 single bit inside expected region -> MUST fail closed and write 0 bytes!
        let mut corrupted = buf.clone();
        corrupted[16 + 77] ^= 0x01;
        let corrupted_snapshot = corrupted.clone();
        assert!(!verify_and_patch_buf(
            &mut corrupted,
            16,
            &BATCH_LIST_FILL_EXPECTED,
            &BATCH_LIST_FILL_REPLACEMENT
        ));
        assert_eq!(corrupted, corrupted_snapshot);

        // Exact match -> patches cleanly and touches ZERO bytes outside [16..16+155].
        assert!(verify_and_patch_buf(
            &mut buf,
            16,
            &BATCH_LIST_FILL_EXPECTED,
            &BATCH_LIST_FILL_REPLACEMENT
        ));
        assert_eq!(&buf[..16], &original_snapshot[..16]);
        assert_eq!(
            &buf[16..16 + BATCH_LIST_FILL_LEN],
            &BATCH_LIST_FILL_REPLACEMENT
        );
        assert_eq!(
            &buf[16 + BATCH_LIST_FILL_LEN..],
            &original_snapshot[16 + BATCH_LIST_FILL_LEN..]
        );
    }

    #[test]
    fn env_toggles_default_on_and_honor_opt_out() {
        assert!(parse_env_default_on(None));
        assert!(parse_env_default_on(Some(OsStr::new("1"))));
        assert!(!parse_env_default_on(Some(OsStr::new("0"))));
        assert!(!parse_env_default_on(Some(OsStr::new("off"))));
        assert!(!parse_env_default_on(Some(OsStr::new("FALSE"))));
        assert!(!parse_env_default_on(Some(OsStr::new("no"))));
    }

    #[test]
    fn sound_commands_4slot_ring_handles_4frame_bursts_and_wrapping_seq_order() {
        assert_eq!(client_slot_count(AUD_CLIENT_4SLOT_MAGIC, 4), 4);
        assert_eq!(client_slot_count(0, 0), 2);
        assert_eq!(client_slot_count(AUD_CLIENT_4SLOT_MAGIC, 2), 2);

        assert_eq!(aud_slot_byte_offset(0), 0x00);
        assert_eq!(aud_slot_byte_offset(1), 0x28);
        assert_eq!(aud_slot_byte_offset(2), 0xD8);
        assert_eq!(aud_slot_byte_offset(3), 0x100);

        // 4-slot ring cycles cleanly 1 -> 2 -> 3 -> 0 -> 1 (matching RAGE's cur_slot=1 init).
        let mut cur = 1u32;
        let mut visited = Vec::new();
        for _ in 0..4 {
            visited.push(cur);
            cur = aud_next_slot(cur, 4);
        }
        assert_eq!(visited, vec![1, 2, 3, 0]);
        assert_eq!(cur, 1);

        // Legacy 2-slot fallback cycles 1 -> 0 -> 1.
        assert_eq!(aud_next_slot(1, 2), 0);
        assert_eq!(aud_next_slot(0, 2), 1);

        // Block readiness matches exact `mixer_block >= submit_block + 3` rule.
        assert!(!aud_slot_block_ready(102, 100));
        assert!(aud_slot_block_ready(103, 100));
        assert!(aud_slot_block_ready(110, 100));

        // 4-slot sequence sort handles arbitrary ring wrap AND u32::MAX wraparound!
        let mut ring_normal = [(0, 104), (1, 101), (2, 102), (3, 103)];
        sort_aud_slots_by_seq(&mut ring_normal, 4);
        assert_eq!(ring_normal, [(1, 101), (2, 102), (3, 103), (0, 104)]);

        let mut ring_wrap = [(0, 1), (1, u32::MAX - 1), (2, u32::MAX), (3, 0)];
        sort_aud_slots_by_seq(&mut ring_wrap, 4);
        assert_eq!(
            ring_wrap,
            [(1, u32::MAX - 1), (2, u32::MAX), (3, 0), (0, 1)]
        );
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn batch_list_fill_patched_machine_code_executes_identically_on_live_cpu() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        // Synthetic Win64 wrapper around our exact 155-byte patched `batch-list-fill` +
        // untouched 2-byte `31 c9` (`xor ecx, ecx`) landing pad:
        //   extern "system" fn(dst: *mut u32 [rcx], val: u32 [edx], count: u32 [r8d]) -> u64
        // Saves r12 & r14, loads r14=rcx, eax=edx, r12d=r8d, executes exact 155-byte patch,
        // skips `31 c9` via `eb 61` -> lands on return stub returning `rax = rcx` (verifying
        // `rcx == count` was NOT zeroed by `31 c9`!), vzeroupper, restores r12 & r14, ret.
        const PROLOGUE: [u8; 16] = [
            0x41, 0x54, // push r12
            0x41, 0x56, // push r14
            0x49, 0x89, 0xCE, // mov r14, rcx (dst)
            0x89, 0xD0, // mov eax, edx (batch_id)
            0x45, 0x89, 0xC4, // mov r12d, r8d (count)
            0x90, 0x90, 0x90, 0x90, // pad
        ];
        const EPILOGUE: [u8; 11] = [
            0x48, 0x89, 0xC8, // mov rax, rcx (return live rcx!)
            0xC5, 0xF8, 0x77, // vzeroupper
            0x41, 0x5E, // pop r14
            0x41, 0x5C, // pop r12
            0xC3, // ret
        ];

        // Start with exact retail bytes in synthetic buffer, then patch through `verify_and_patch_buf`!
        let total = PROLOGUE.len()
            + BATCH_LIST_FILL_LEN
            + BATCH_LIST_FILL_TAIL_BYTES.len()
            + EPILOGUE.len();
        let mut image = vec![0x90u8; total];
        image[..PROLOGUE.len()].copy_from_slice(&PROLOGUE);
        let patch_off = PROLOGUE.len();
        image[patch_off..patch_off + BATCH_LIST_FILL_LEN]
            .copy_from_slice(&BATCH_LIST_FILL_EXPECTED);
        image[patch_off + BATCH_LIST_FILL_LEN
            ..patch_off + BATCH_LIST_FILL_LEN + BATCH_LIST_FILL_TAIL_BYTES.len()]
            .copy_from_slice(&BATCH_LIST_FILL_TAIL_BYTES);
        image[patch_off + BATCH_LIST_FILL_LEN + BATCH_LIST_FILL_TAIL_BYTES.len()..]
            .copy_from_slice(&EPILOGUE);

        assert!(verify_and_patch_buf(
            &mut image,
            patch_off,
            &BATCH_LIST_FILL_EXPECTED,
            &BATCH_LIST_FILL_REPLACEMENT
        ));

        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        assert!(!mem.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(image.as_ptr(), mem.cast::<u8>(), image.len());
            let run: extern "system" fn(*mut u32, u32, u32) -> u64 = std::mem::transmute(mem);

            for &count in &[1u32, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
                let canary = 0xDEAD_BEEFu32;
                let batch_id = 0xA500_0000u32 | count;
                let mut dst = vec![canary; count as usize + 16];
                let returned_rcx = run(dst.as_mut_ptr(), batch_id, count);
                assert_eq!(
                    returned_rcx,
                    u64::from(count),
                    "rcx must equal zero-extended count (count={count})"
                );
                assert!(
                    dst[..count as usize].iter().all(|&v| v == batch_id),
                    "every element 0..{count} must equal batch_id"
                );
                assert!(
                    dst[count as usize..].iter().all(|&v| v == canary),
                    "must never overwrite past count={count}"
                );
            }

            let _ = VirtualFree(mem, 0, MEM_RELEASE);
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn sound_flags_patched_vpunpcklbw_matches_insertq_across_all_256_bytes() {
        if !is_x86_feature_detected!("avx") {
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        // Synthetic Win64 function:
        //   extern "system" fn(input_u32: u32 [ecx], mask_ptr: *const [u8; 16] [rdx]) -> u32
        //   vmovd xmm0, ecx
        //   <6-byte patched slot: initially insertq, patched to vpunpcklbw xmm0, xmm0, xmm0; 66 nop>
        //   vpand xmm1, xmm0, xmmword ptr [rdx]
        //   vmovd eax, xmm1
        //   ret
        let mut code = vec![
            0xC5, 0xF9, 0x6E, 0xC1, // vmovd xmm0, ecx
        ];
        let patch_off = code.len();
        code.extend_from_slice(&INSERTQ_XMM0_BYTES);
        code.extend_from_slice(&[
            0xC5, 0xF9, 0xDB, 0x0A, // vpand xmm1, xmm0, xmmword ptr [rdx]
            0xC5, 0xF9, 0x7E, 0xC8, // vmovd eax, xmm1
            0xC3, // ret
        ]);

        assert!(verify_and_patch_buf(
            &mut code,
            patch_off,
            &INSERTQ_XMM0_BYTES,
            &VPUNPCKLBW_NOP_BYTES
        ));

        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        assert!(!mem.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), mem.cast::<u8>(), code.len());
            let run: extern "system" fn(u32, *const [u8; 16]) -> u32 = std::mem::transmute(mem);
            for byte_val in 0u32..=255 {
                // Reference semantics of `insertq xmm0, xmm0, 0x8, 0x8` followed by `vpand [0x02, 0x04, 0..]`:
                // byte 0 = byte_val & 0x02, byte 1 = byte_val & 0x04, bytes 2..15 = 0.
                let expected = (byte_val & 0x02) | ((byte_val & 0x04) << 8);
                // Mix junk in upper bytes of ecx to confirm upper bytes are completely masked off.
                let noisy_input = byte_val | 0xFFFF_FF00;
                let actual = run(noisy_input, &SOUND_FLAGS_MASK_EXPECTED);
                assert_eq!(
                    actual, expected,
                    "sound-flags mismatch for input byte {byte_val:#04x}"
                );
            }
            let _ = VirtualFree(mem, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn retail_binary_read_only_byte_verification() {
        let Ok(raw_path) = std::env::var("PEGASUS_RETAIL_EXE") else {
            return;
        };
        let retail_path = Path::new(&raw_path);
        if !retail_path.exists() {
            return;
        }
        let mut f = File::open(retail_path).expect("open retail PE read-only");
        // Parse PE sections cleanly so RVA -> file offset mapping is exact.
        let mut dos = [0u8; 64];
        f.read_exact(&mut dos).unwrap();
        let pe_off = u32::from_le_bytes([dos[60], dos[61], dos[62], dos[63]]) as u64;
        f.seek(SeekFrom::Start(pe_off + 6)).unwrap();
        let mut hdr = [0u8; 20];
        f.read_exact(&mut hdr).unwrap();
        let num_sections = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
        let opt_size = u16::from_le_bytes([hdr[14], hdr[15]]) as u64;
        f.seek(SeekFrom::Start(pe_off + 24 + opt_size)).unwrap();
        let mut sections = Vec::with_capacity(num_sections);
        for _ in 0..num_sections {
            let mut s = [0u8; 40];
            f.read_exact(&mut s).unwrap();
            let vsize = u32::from_le_bytes([s[8], s[9], s[10], s[11]]) as usize;
            let vaddr = u32::from_le_bytes([s[12], s[13], s[14], s[15]]) as usize;
            let rsize = u32::from_le_bytes([s[16], s[17], s[18], s[19]]) as usize;
            let roff = u32::from_le_bytes([s[20], s[21], s[22], s[23]]) as usize;
            sections.push((vaddr, vsize.max(rsize), roff));
        }

        let mut check = |label: &str, rva: usize, expected: &[u8]| {
            let off = sections
                .iter()
                .find_map(|&(va, sz, ro)| (rva >= va && rva < va + sz).then_some(ro + (rva - va)))
                .unwrap_or_else(|| panic!("RVA {rva:#x} ({label}) not mapped in PE"));
            let mut actual = vec![0u8; expected.len()];
            f.seek(SeekFrom::Start(off as u64)).unwrap();
            f.read_exact(&mut actual).unwrap();
            assert!(
                verify_bytes(&actual, expected),
                "retail PE byte mismatch at {label} ({rva:#x})"
            );
        };

        check(
            "rage-render-main",
            RAGE_RENDER_MAIN_RVA,
            &RAGE_RENDER_MAIN_PROLOGUE,
        );
        check(
            "batch-list-fill",
            BATCH_LIST_FILL_RVA,
            &BATCH_LIST_FILL_EXPECTED,
        );
        check(
            "batch-list-fill-tail",
            BATCH_LIST_FILL_TAIL_RVA,
            &BATCH_LIST_FILL_TAIL_BYTES,
        );
        check(
            "sound-flags-mask",
            SOUND_FLAGS_MASK_RVA,
            &SOUND_FLAGS_MASK_EXPECTED,
        );
        check(
            "sound-flags-1-prefix",
            SOUND_FLAGS_SITE1_PREFIX_RVA,
            &SOUND_FLAGS_SITE1_PREFIX_BYTES,
        );
        check("sound-flags-1", SOUND_FLAGS_SITE1_RVA, &INSERTQ_XMM0_BYTES);
        check(
            "sound-flags-1-suffix",
            SOUND_FLAGS_SITE1_SUFFIX_RVA,
            &SOUND_FLAGS_SITE1_SUFFIX_BYTES,
        );
        check(
            "sound-flags-2-prefix",
            SOUND_FLAGS_SITE2_PREFIX_RVA,
            &SOUND_FLAGS_SITE2_PREFIX_BYTES,
        );
        check("sound-flags-2", SOUND_FLAGS_SITE2_RVA, &INSERTQ_XMM0_BYTES);
        check(
            "sound-flags-2-suffix",
            SOUND_FLAGS_SITE2_SUFFIX_RVA,
            &SOUND_FLAGS_SITE2_SUFFIX_BYTES,
        );
        check(
            "sound-cmds-register",
            FN_REGISTER_CLIENT.rva,
            FN_REGISTER_CLIENT.entry,
        );
        check(
            "sound-cmds-get-cur",
            FN_GET_CURRENT_BUFFER.rva,
            FN_GET_CURRENT_BUFFER.entry,
        );
        check(
            "sound-cmds-submit",
            FN_SUBMIT_CURRENT_BUFFER.rva,
            FN_SUBMIT_CURRENT_BUFFER.entry,
        );
        check(
            "sound-cmds-mixer",
            FN_MIXER_PROCESS_CMDS.rva,
            FN_MIXER_PROCESS_CMDS.entry,
        );
        check(
            "sound-cmds-shutdown",
            FN_MIXER_SHUTDOWN.rva,
            FN_MIXER_SHUTDOWN.entry,
        );
    }
}
